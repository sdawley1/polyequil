"""
CPU-budgeted execution of independent tasks, yielded in index order.

Rewritten from heteromorph's ``execution.py`` with the chunked reduction
removed, and threadpoolctl made a required dependency. The ``inner`` mode and
the hybrid split (``outer`` with several threads per worker) give each task
threads through the observable's ``threads`` argument. This module decides
only how many processes and threads may run; it holds no statistics.

Sam Dawley
10/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import contextlib
import multiprocessing
import os
import signal
import sys
import threading
from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from types import FrameType
from typing import Any

# ----- third party -----
from threadpoolctl import threadpool_limits

# ----- local -----
from polyequil.errors import EnsembleError, ValidationError

# ============================================================
# CONSTANTS
# ============================================================

MODES: tuple[str, ...] = ("serial", "inner", "outer")
START_METHODS: tuple[str, ...] = ("forkserver", "spawn")
SUBMISSION_WINDOW_PER_WORKER: int = 2
# Signals that end a pool's workers before the parent acts on them (D-169).
POOL_SIGNALS: tuple[signal.Signals, ...] = (signal.SIGTERM, signal.SIGINT)
# Longest wait for a result before the main thread runs Python again, and with
# it a handler whose signal another thread took (macOS may pick any; D-345).
SIGNAL_POLL: float = 0.1  # s
THREAD_VARIABLES: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# ============================================================
# TYPES
# ============================================================


@dataclass(frozen=True, slots=True)
class ExecutionPolicy:
    """An explicit CPU budget for evaluating tasks.

    Pass one to :meth:`~polyequil.ensemble.TrajectoryEnsemble.evaluate` as
    ``execution=``. Every mode reduces results in the same order, so serial
    and parallel runs give bit-identical answers. Every field is resolved to a
    concrete value at construction, and
    ``ensemble_workers * threads_per_worker <= total_cpus`` is enforced.

    Threads per worker reach each observable call as its ``threads``
    argument; an observable that uses them (such as
    :func:`~polyequil.observables.pair_correlation`) must give the same
    answer for every thread count. Native pools (BLAS, OpenMP) stay at one
    thread in every mode, so a reduction inside one does not change with the
    split of the budget: numba's pool, which runs the threaded observables,
    is started before that limit is applied, so its OpenMP runtime is held
    to one thread too (D-281).

    Parameters
    ----------
    mode : str, optional
        ``"serial"`` (the default and the reference) runs every task in this
        process, single-threaded; ``"inner"`` runs them in this process too,
        one at a time, each with ``threads_per_worker`` threads; ``"outer"``
        runs ``ensemble_workers`` worker processes, single-threaded by
        default, or with ``threads_per_worker`` threads each (the hybrid,
        two-level split). Process start-up costs about a second, so
        ``"outer"`` pays off only for observables slower than that per
        worker.
    total_cpus : int or None, optional
        CPU budget. ``None`` takes ``SLURM_CPUS_PER_TASK``, else the process
        affinity mask, else ``os.cpu_count()``.
    ensemble_workers : int or None, optional
        Worker processes in ``outer`` mode; ``None`` uses
        ``total_cpus // threads_per_worker``. Must be ``None`` or 1 in the
        other modes.
    threads_per_worker : int or None, optional
        Threads given to each task. ``None`` means ``total_cpus`` in
        ``inner`` mode and 1 otherwise; must be ``None`` or 1 in ``serial``
        mode. More than numba can start (``NUMBA_NUM_THREADS``, the CPU
        count unless set) is refused by :func:`execute` before any task runs.
    start_method : str or None, optional
        ``"forkserver"`` or ``"spawn"``; ``None`` picks ``"forkserver"`` on
        Linux and ``"spawn"`` elsewhere. Plain ``fork`` is refused.

    Raises
    ------
    ValidationError
        If ``mode`` or ``start_method`` is unknown; if ``total_cpus``,
        ``ensemble_workers`` or ``threads_per_worker`` is not a positive int;
        if ``ensemble_workers * threads_per_worker`` exceeds the CPU budget;
        if ``ensemble_workers`` is not 1 in serial or inner mode; or if
        ``threads_per_worker`` is not 1 in serial mode.

    Examples
    --------
    >>> from polyequil.execution import ExecutionPolicy
    >>> ExecutionPolicy().ensemble_workers
    1
    >>> policy = ExecutionPolicy("outer", total_cpus=4)
    >>> policy.ensemble_workers, policy.worker_count(task_count=3)
    (4, 3)
    >>> ExecutionPolicy("inner", total_cpus=4).threads_per_worker
    4
    >>> hybrid = ExecutionPolicy("outer", total_cpus=8, threads_per_worker=2)
    >>> hybrid.ensemble_workers, hybrid.threads_per_worker
    (4, 2)
    >>> ExecutionPolicy("outer", total_cpus=2, ensemble_workers=3)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: ensemble_workers (3) x threads_per_worker (1) ...
    """

    mode: str = "serial"
    total_cpus: int | None = None
    ensemble_workers: int | None = None
    threads_per_worker: int | None = None
    start_method: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValidationError(f"mode must be one of {MODES}, not {self.mode!r}")
        total = _resolve_total_cpus(self.total_cpus)
        threads = _resolve_threads(self.mode, self.threads_per_worker, total)
        workers = _resolve_workers(self.mode, self.ensemble_workers, total, threads)
        if workers * threads > total:
            raise ValidationError(
                f"ensemble_workers ({workers}) x threads_per_worker ({threads}) "
                f"exceeds the CPU budget ({total})"
            )
        method = self.start_method
        if method is None:
            method = "forkserver" if sys.platform.startswith("linux") else "spawn"
        if method not in START_METHODS:
            raise ValidationError(
                f"start_method must be one of {START_METHODS}, not {method!r}; "
                "plain fork interacts badly with initialized native thread pools"
            )
        object.__setattr__(self, "total_cpus", total)
        object.__setattr__(self, "ensemble_workers", workers)
        object.__setattr__(self, "threads_per_worker", threads)
        object.__setattr__(self, "start_method", method)

    def worker_count(self, task_count: int) -> int:
        """Return the process count to use, never more than there is work for."""
        assert self.ensemble_workers is not None, "resolved at construction"
        return min(self.ensemble_workers, max(1, task_count))

    def describe(self) -> dict[str, object]:
        """Return the resolved budget for provenance metadata."""
        return {
            "mode": self.mode,
            "ensemble_workers": self.ensemble_workers,
            "threads_per_worker": self.threads_per_worker,
            "total_cpus": self.total_cpus,
            "start_method": self.start_method,
        }


# ============================================================
# PUBLIC API
# ============================================================


def execute(
    policy: ExecutionPolicy,
    worker_function: Callable[[Any], Any],
    payloads: Iterable[Any],
    *,
    label: Callable[[int], str] = lambda index: f"task {index}",
) -> Generator[tuple[int, Any], None, None]:
    """Yield ``(index, result)`` pairs in ascending index order.

    Index-ordered consumption fixes the reduction sequence, so every mode
    aggregates bit-identically. In ``outer`` mode the generator owns a process
    pool while suspended; a caller that may abandon it early must close it
    (``contextlib.closing``).

    While the pool exists (in the main thread), SIGTERM and SIGINT first end
    its workers, within SIGNAL_POLL s whichever thread the kernel delivered
    them to (D-345), then act as before: the handler that was installed is
    called (SIGINT raises KeyboardInterrupt), or the default kills the
    process; an ignored signal stays ignored. A worker also exits by itself
    as soon as the process that started the pool dies, so a SIGKILL of the
    parent, which no handler sees, leaves no worker behind either (D-169).
    Not covered: a worker stuck in native code that holds the GIL outlives
    its parent until that call returns.

    Parameters
    ----------
    policy : ExecutionPolicy
        Resolved CPU budget.
    worker_function : Callable[[Any], Any]
        Module-level (picklable) function applied to each payload.
    payloads : Iterable[Any]
        One payload per task.
    label : Callable[[int], str]
        Human-readable task name for error messages.

    Raises
    ------
    EnsembleError
        When a task raises (definitive index) or a worker dies (candidates).

    Examples
    --------
    >>> from polyequil.execution import ExecutionPolicy, execute
    >>> list(execute(ExecutionPolicy("serial"), abs, [-1, 2, -3]))
    [(0, 1), (1, 2), (2, 3)]
    """
    threaded = (policy.threads_per_worker or 1) > 1
    if threaded:
        _check_thread_limit(policy.threads_per_worker or 1)
    if policy.mode in ("serial", "inner"):
        if threaded:
            _start_numba_threads()  # before the limit, so it applies (D-281)
        # The parent limits native pools as the workers do (D-001); otherwise
        # BLAS calls inside observables reduce in a different order there.
        with threadpool_limits(limits=1):
            yield from _execute_serially(worker_function, payloads, label)
    else:
        yield from _execute_pooled(policy, worker_function, list(payloads), label)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _resolve_total_cpus(requested: int | None) -> int:
    """Resolve the CPU budget, preferring a scheduler allocation to the machine."""
    if requested is not None:
        if not isinstance(requested, int) or isinstance(requested, bool):
            raise ValidationError("total_cpus must be an int")
        if requested < 1:
            raise ValidationError("total_cpus must be at least one")
        return requested
    allocation = os.environ.get("SLURM_CPUS_PER_TASK", "").strip()
    if allocation.isdigit() and int(allocation) >= 1:
        return int(allocation)
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            count = len(affinity(0))
        except OSError:
            count = 0
        if count >= 1:
            return count
    return int(os.cpu_count() or 1)


def _check_count(value: object, name: str) -> int:
    """Return ``value`` if it is a positive int (not a bool), else raise."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValidationError(f"{name} must be a positive int, got {value!r}")
    return value


def _resolve_threads(mode: str, requested: int | None, total: int) -> int:
    """Resolve the threads per task: the budget in inner mode, else one."""
    if requested is None:
        return total if mode == "inner" else 1
    threads = _check_count(requested, "threads_per_worker")
    if mode == "serial" and threads != 1:
        raise ValidationError(
            f"serial mode runs one thread per task, not {threads}; "
            "use mode='inner' or a hybrid mode='outer'"
        )
    return threads


def _resolve_workers(mode: str, requested: int | None, total: int, threads: int) -> int:
    """Resolve the worker processes: what the budget leaves in outer mode."""
    if mode != "outer":
        if requested not in (None, 1):
            raise ValidationError(f"{mode} mode uses one worker; use mode='outer'")
        return 1
    if requested is None:
        return max(1, total // threads)
    return _check_count(requested, "ensemble_workers")


def _wait_done(
    future: Future[Any], between: Callable[[], object] | None = None
) -> None:
    """Wait until a task is done, at most SIGNAL_POLL s at a time.

    A Python signal handler runs in the main thread, and only when that
    thread runs Python. A signal the kernel delivered to another thread
    (macOS may deliver it to any thread that does not block it; Linux
    prefers the main one) only marks the handler pending, so an untimed
    wait would keep the pool's guard from ending the workers until the
    task ended (D-345). The loop is bounded by the task itself, as the
    untimed wait was. ``between``, if given, is called before each wait
    (polyequil._run.map_runs reaps stopped runs there, D-346). An exception
    from a handler or from ``between`` propagates unchanged.
    """
    while not future.done():
        if between is not None:
            between()
        wait((future,), timeout=SIGNAL_POLL)


def _result(future: Future[Any]) -> Any:
    """Return a task's result once it is done (:func:`_wait_done`)."""
    _wait_done(future)
    return future.result()


def _task_failure(index: int, exc: BaseException, label: str) -> EnsembleError:
    """Build the error for one task whose observable raised (both modes)."""
    return EnsembleError(f"{label} failed: {exc}", task_indices=(index,))


def _execute_serially(
    worker_function: Callable[[Any], Any],
    payloads: Iterable[Any],
    label: Callable[[int], str],
) -> Generator[tuple[int, Any], None, None]:
    """Run tasks in-process, one at a time."""
    for index, payload in enumerate(payloads):
        try:
            result = worker_function(payload)
        except Exception as exc:
            raise _task_failure(index, exc, label(index)) from exc
        yield index, result


def _check_thread_limit(threads: int) -> None:
    """Refuse more threads per task than numba can start, before any task."""
    from polyequil.observables._pair_kernels import check_thread_limit

    check_thread_limit(threads)


def _start_numba_threads() -> None:
    """Start numba's thread pool, loading its OpenMP runtime (D-281).

    A native-pool limit applied afterwards holds it to one thread; started
    by a later first threaded call, it would come up with every core.
    """
    from polyequil.observables._pair_kernels import start_threads

    start_threads()


def _initialize_worker(threads: int, task_threads: int = 1) -> None:
    """Pool initializer: die of SIGTERM, limit native pools, exit with the parent.

    SIGTERM, how the pool and its guard end a worker, gets its default
    action back: a handler in Python that the worker inherited or installed
    at start-up (coverage's, a sitecustomize) runs only when the worker's
    main thread runs Python, and a kernel that gives the signal to another
    thread (macOS may) left an idle worker alive and the pool's join
    waiting for it for good (D-361). With threaded tasks, numba's pool is
    started first, so the limit holds it too (D-281).
    """
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if task_threads > 1:
        _start_numba_threads()
    threadpool_limits(limits=int(threads))
    parent = multiprocessing.parent_process()
    if parent is not None:
        threading.Thread(
            target=_exit_with, args=(parent,), name="parent-watch", daemon=True
        ).start()


def _exit_with(parent: multiprocessing.process.BaseProcess) -> None:
    """Exit the worker as soon as the process that started the pool dies.

    ``join`` waits on the parent's sentinel, a pipe that closes when it dies
    under spawn and forkserver alike; the parent id cannot tell, because
    under forkserver the parent is the fork server, which lives as long as
    any worker does. ``os._exit`` skips the pool's cleanup, which needs the
    dead parent (D-169).
    """
    parent.join()
    os._exit(1)


class _EndWorkersOnSignal:
    """While a pool runs, end its workers on SIGTERM or SIGINT (D-169).

    The previous handler then runs as it would have: a callable is called,
    the default disposition is restored and the signal raised again; an
    ignored signal is left alone. Handlers can only be set from the main
    thread; elsewhere nothing is installed. On exit the previous handler is
    restored, or, when guards close out of order, unlinked from the chain;
    a guard that cannot be removed (closed from another thread) only passes
    the signal on (D-239). A worker the pool is starting at that moment is
    not yet in its process table and is ended by its parent watch instead.
    """

    def __init__(self, pool: ProcessPoolExecutor) -> None:
        self._pool: ProcessPoolExecutor | None = pool
        self._owner = os.getpid()
        self._previous: dict[int, Any] = {}
        self.received: int | None = None

    def __enter__(self) -> "_EndWorkersOnSignal":
        if threading.current_thread() is not threading.main_thread():
            return self
        for signum in POOL_SIGNALS:
            previous = signal.getsignal(signum)
            if previous in (signal.SIG_IGN, None):
                continue
            self._previous[signum] = previous
            signal.signal(signum, self._handle)
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._pool = None  # from here on the handler only passes signals on
        main = threading.current_thread() is threading.main_thread()
        for signum, previous in self._previous.items():
            current = signal.getsignal(signum)
            if current == self._handle:
                if main:
                    signal.signal(signum, previous)
                continue
            _unlink(current, signum, self._handle, previous)

    def _handle(self, signum: int, frame: FrameType | None) -> None:
        pool = self._pool
        if pool is not None and os.getpid() == self._owner:
            self.received = signum
            # Private, but lock-free: 3.14's terminate_workers() calls
            # shutdown(), whose lock submit() may hold in this very thread.
            processes = getattr(pool, "_processes", None) or {}
            for process in list(processes.values()):
                with contextlib.suppress(Exception):
                    process.terminate()
        previous = self._previous[signum]
        if callable(previous):
            previous(signum, frame)
            return
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)


def _unlink(handler: Any, signum: int, removed: Any, replacement: Any) -> None:
    """Make the guard whose previous handler is ``removed`` call ``replacement``."""
    for _ in range(sys.getrecursionlimit()):
        guard = getattr(handler, "__self__", None)
        if not isinstance(guard, _EndWorkersOnSignal) or signum not in guard._previous:
            return
        if guard._previous[signum] == removed:
            guard._previous[signum] = replacement
            return
        handler = guard._previous[signum]


class _ThreadEnvironment:
    """Temporarily publish a per-worker thread limit for children to inherit.

    A fallback only: under forkserver a worker inherits the forkserver's
    environment snapshot, so the threadpoolctl initializer is authoritative.
    """

    def __init__(self, threads: int) -> None:
        self._threads = threads
        self._previous: dict[str, str | None] = {}

    def __enter__(self) -> None:
        self._previous = {name: os.environ.get(name) for name in THREAD_VARIABLES}
        for name in THREAD_VARIABLES:
            os.environ[name] = str(self._threads)

    def __exit__(self, *exc_info: object) -> None:
        for name, value in self._previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _pool_failure(
    index: int,
    pending: dict[int, Future[Any]],
    label: Callable[[int], str],
    guard: _EndWorkersOnSignal,
) -> EnsembleError:
    """Build the error for a worker that died; in-flight tasks are candidates."""
    candidates = tuple(sorted({index, *pending}))
    names = ", ".join(label(i) for i in candidates)
    if guard.received is not None:  # D-237
        name = signal.Signals(guard.received).name
        return EnsembleError(
            f"the workers were ended on {name} and the handler installed for it "
            f"returned, so the run stops; the in-flight tasks were {candidates} "
            f"({names})",
            task_indices=candidates,
        )
    detail = (
        "a worker process terminated before returning; the candidate in-flight "
        f"tasks were {candidates} ({names}). Which one caused the termination "
        "cannot be determined from the parent process."
    )
    if index == 0:
        detail += (
            " No task completed first, which usually means the pool failed to "
            "start: check that the calling script guards its entry point with "
            'if __name__ == "__main__":.'
        )
    return EnsembleError(detail, task_indices=candidates)


def _execute_pooled(
    policy: ExecutionPolicy,
    worker_function: Callable[[Any], Any],
    payloads: Sequence[Any],
    label: Callable[[int], str],
) -> Generator[tuple[int, Any], None, None]:
    """Run tasks in a process pool with a bounded sliding submission window."""
    total = len(payloads)
    workers = policy.worker_count(total)
    window = SUBMISSION_WINDOW_PER_WORKER * workers
    threads = 1  # native pools; the task's own threads go to the observable
    context = multiprocessing.get_context(policy.start_method)
    with (
        _ThreadEnvironment(threads),
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_initialize_worker,
            initargs=(threads, policy.threads_per_worker or 1),
        ) as pool,
        _EndWorkersOnSignal(pool) as guard,
    ):
        pending: dict[int, Future[Any]] = {}
        submitted = 0
        try:
            for index in range(total):
                # Never Executor.map (it submits everything eagerly). submit()
                # sits inside the guard because a broken pool raises there too.
                try:
                    while submitted < total and len(pending) < window:
                        pending[submitted] = pool.submit(
                            worker_function, payloads[submitted]
                        )
                        submitted += 1
                except BrokenProcessPool as exc:
                    raise _pool_failure(index, pending, label, guard) from exc
                future = pending.pop(index)
                # Outside the try: what a signal handler raises during the
                # wait is not the task's failure (D-347).
                _wait_done(future)
                try:
                    result = future.result()
                except BrokenProcessPool as exc:
                    raise _pool_failure(index, pending, label, guard) from exc
                except Exception as exc:
                    raise _task_failure(index, exc, label(index)) from exc
                yield index, result
        finally:
            # The pool's own shutdown never cancels queued futures.
            for future in pending.values():
                future.cancel()
