import contextlib
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil.errors import EnsembleError, ValidationError
from polyequil.execution import ExecutionPolicy, _EndWorkersOnSignal, execute
from tests import observable_fixtures as fx
from tests.conftest import NUMBA_THREADS, needs_two_threads, process_alive


def _run(policy, worker, payloads):
    with contextlib.closing(execute(policy, worker, payloads)) as stream:
        return list(stream)


def test_policies_resolve_every_field():
    serial = ExecutionPolicy(total_cpus=4)
    assert (serial.ensemble_workers, serial.threads_per_worker) == (1, 1)
    outer = ExecutionPolicy("outer", total_cpus=4)
    assert outer.ensemble_workers == 4
    assert outer.start_method in ("forkserver", "spawn")
    assert outer.worker_count(2) == 2


def test_scheduler_allocation_outranks_the_machine(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "3")
    assert ExecutionPolicy("outer").total_cpus == 3


def test_inner_mode_gives_the_budget_to_one_task_at_a_time():
    inner = ExecutionPolicy("inner", total_cpus=4)
    assert (inner.ensemble_workers, inner.threads_per_worker) == (1, 4)
    three = ExecutionPolicy("inner", total_cpus=4, threads_per_worker=3)
    assert three.describe()["threads_per_worker"] == 3
    assert inner.worker_count(task_count=10) == 1


@settings(deadline=None)
@given(st.integers(1, 64), st.integers(1, 64), st.integers(1, 64))
@example(8, 3, 2)
def test_hybrid_mode_splits_the_budget_into_workers_times_threads(total, workers, k):
    """Two levels: w worker processes of k threads each, w * k <= total."""
    if workers * k <= total:
        policy = ExecutionPolicy(
            "outer", total_cpus=total, ensemble_workers=workers, threads_per_worker=k
        )
        assert (policy.ensemble_workers, policy.threads_per_worker) == (workers, k)
    else:
        with pytest.raises(ValidationError, match="exceeds the CPU budget"):
            ExecutionPolicy(
                "outer",
                total_cpus=total,
                ensemble_workers=workers,
                threads_per_worker=k,
            )
    if k <= total:
        default = ExecutionPolicy("outer", total_cpus=total, threads_per_worker=k)
        assert default.ensemble_workers == total // k
        assert default.threads_per_worker == k


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mode": "hybrid"}, "mode must be one of"),
        ({"mode": "outer", "total_cpus": 2, "ensemble_workers": 3}, "exceeds"),
        ({"mode": "serial", "ensemble_workers": 2}, "serial mode uses one worker"),
        ({"threads_per_worker": 2}, "serial mode runs one thread"),
        ({"mode": "inner", "ensemble_workers": 2}, "inner mode uses one worker"),
        ({"mode": "inner", "total_cpus": 2, "threads_per_worker": 3}, "exceeds"),
        ({"mode": "outer", "total_cpus": 2, "threads_per_worker": 3}, "exceeds"),
        ({"mode": "inner", "threads_per_worker": 0}, "threads_per_worker must be"),
        ({"mode": "inner", "threads_per_worker": True}, "threads_per_worker must be"),
        ({"mode": "outer", "threads_per_worker": 1.5}, "threads_per_worker must be"),
        ({"start_method": "fork"}, "start_method"),
        ({"total_cpus": 0}, "total_cpus"),
    ],
)
def test_invalid_policies_are_rejected(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        ExecutionPolicy(**kwargs)


@needs_two_threads
def test_every_mode_agrees_and_keeps_index_order():
    payloads = [float(i) for i in range(50)]
    serial = _run(ExecutionPolicy(), fx.square, payloads)
    inner = _run(ExecutionPolicy("inner", total_cpus=2), fx.square, payloads)
    outer = _run(ExecutionPolicy("outer", total_cpus=2), fx.square, payloads)
    hybrid = _run(
        ExecutionPolicy("outer", total_cpus=4, threads_per_worker=2),
        fx.square,
        payloads,
    )
    assert serial == inner == outer == hybrid == [(i, float(i) ** 2) for i in range(50)]


def test_failures_are_reported_identically_in_both_modes():
    messages = []
    for policy in (ExecutionPolicy(), ExecutionPolicy("outer", total_cpus=2)):
        with pytest.raises(EnsembleError) as info:
            _run(policy, fx.raise_on_three, list(range(6)))
        assert info.value.task_indices == (3,)
        messages.append(str(info.value))
    assert messages[0] == messages[1] == "task 3 failed: three is not allowed"


def test_worker_death_names_candidate_tasks():
    with pytest.raises(EnsembleError, match="terminated") as info:
        _run(ExecutionPolicy("outer", total_cpus=2), fx.exit_on_four, list(range(8)))
    assert 4 in info.value.task_indices


# ----- D-361: a worker with a Python SIGTERM handler outlives terminate() -----

# Installed in every process the script starts, before polyequil's pool
# initializer, as coverage's sigterm option is: a SIGTERM handler in Python.
PYTHON_SIGTERM_HANDLER = """import signal, sys
signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
"""
BROKEN_POOL_SCRIPT = """import sys
from polyequil.errors import EnsembleError
from polyequil.execution import ExecutionPolicy, execute
from tests import observable_fixtures as fx
if __name__ == "__main__":
    method, last = sys.argv[1], int(sys.argv[2])
    policy = ExecutionPolicy("outer", total_cpus=2, start_method=method)
    tasks = [(i, last) for i in range(8)]
    try:
        list(execute(policy, fx.mask_sigterm_then_exit_at, tasks))
    except EnsembleError as exc:
        print("EnsembleError", exc.task_indices, flush=True)
"""


def _break_a_pool(folder: Path, start_method: str, last: int) -> str | None:
    """Run BROKEN_POOL_SCRIPT with PYTHON_SIGTERM_HANDLER in every process;
    return its output, None if it did not end within 60 s (it is killed)."""
    (folder / "sitecustomize.py").write_text(PYTHON_SIGTERM_HANDLER)
    (folder / "broken_pool.py").write_text(BROKEN_POOL_SCRIPT)
    repo = Path(__file__).parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(folder), str(repo)])}
    child = subprocess.Popen(
        [sys.executable, str(folder / "broken_pool.py"), start_method, str(last)],
        cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        start_new_session=True,  # its workers are killed with it
    )  # fmt: skip
    try:
        out, _ = child.communicate(timeout=60)
        return out.decode()
    except subprocess.TimeoutExpired:
        return None
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.communicate(timeout=30)


def test_regression_D361_a_broken_pool_ends_a_worker_whose_main_thread_blocks_sigterm(
    tmp_path,
):
    """D-361: when a worker dies, the pool terminates the others and joins
    them. A worker with a SIGTERM handler in Python (coverage's, in CI) whose
    main thread did not get the signal (macOS may give it to the
    parent-watch thread) never ran the handler while idle, so the join, and
    the run, hung for good (CI on PR #74). Workers now die of SIGTERM."""
    out = _break_a_pool(tmp_path, "spawn", 7)
    assert out is not None, "the broken pool hung on a worker that outlived SIGTERM"
    assert out.startswith("EnsembleError"), out


@settings(max_examples=4, deadline=None)
@given(st.sampled_from(["spawn", "forkserver"]), st.integers(4, 7))
@example(start_method="spawn", last=7)  # the D-361 repro
def test_no_broken_pool_waits_for_a_worker_that_handles_sigterm_in_python(
    start_method, last
):
    """Generalizes D-361 over the start methods and the task that kills its
    worker."""
    with tempfile.TemporaryDirectory() as folder:
        out = _break_a_pool(Path(folder), start_method, last)
    assert out is not None and out.startswith("EnsembleError"), out


def test_regression_D001_serial_mode_limits_native_threads():
    """D-001: serial mode ran observables with the parent's full BLAS pool."""
    for policy in (
        ExecutionPolicy(total_cpus=4),
        ExecutionPolicy("outer", total_cpus=2),
    ):
        assert {r for _, r in _run(policy, fx.blas_thread_count, [0, 1])} == {1}


@needs_two_threads
def test_threads_go_to_the_observable_and_native_pools_stay_single():
    """Inner and hybrid threads are the observable's to use (``threads=``);
    BLAS and OpenMP pools stay at one thread, so a BLAS reduction inside an
    observable does not change with the split of the budget."""
    for policy in (
        ExecutionPolicy("inner", total_cpus=2),
        ExecutionPolicy("outer", total_cpus=4, threads_per_worker=2),
    ):
        assert {r for _, r in _run(policy, fx.blas_thread_count, [0, 1])} == {1}


@pytest.mark.parametrize("mode", ["inner", "outer"])
def test_more_threads_than_numba_can_start_are_refused_before_any_task(mode):
    """A policy may be built for a budget beyond this machine; execute
    refuses it before the first task, naming numba's pool."""
    threads = NUMBA_THREADS + 1
    policy = ExecutionPolicy(mode, total_cpus=threads, threads_per_worker=threads)
    with pytest.raises(ValidationError, match=f"threads {threads} exceeds the"):
        _run(policy, fx.raise_on_three, [3])


@settings(max_examples=5, deadline=None)
@given(st.integers(1, 6))
@example(2)
def test_every_mode_runs_tasks_single_threaded(task_count):
    results = _run(
        ExecutionPolicy(total_cpus=4), fx.blas_thread_count, range(task_count)
    )
    assert all(r == 1 for _, r in results)


@needs_two_threads
def test_regression_D281_native_pools_stay_single_after_a_threaded_g_r():
    """D-281: numba's OpenMP runtime loaded at the first threaded g(r), after
    the limit of one thread was applied, and came up with every core. Inner
    mode runs in a fresh interpreter, as the limit must hold on the first
    call of a process; hybrid workers are fresh processes anyway."""
    code = (
        "from polyequil.execution import ExecutionPolicy, execute\n"
        "from tests import observable_fixtures as fx\n"
        "policy = ExecutionPolicy('inner', total_cpus=2)\n"
        "print([r for _, r in execute(policy, fx.pools_after_threaded_g_r, [2, 2])])\n"
    )
    inner = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert inner.stdout.strip() == "[1, 1]"
    hybrid = ExecutionPolicy(
        "outer", total_cpus=4, ensemble_workers=2, threads_per_worker=2
    )
    assert {r for _, r in _run(hybrid, fx.pools_after_threaded_g_r, [2, 2, 2])} == {1}


# ----- D-169: workers left behind when the parent is signalled -----

POOL_SCRIPT = """
import os, signal, sys, time
from pathlib import Path
from polyequil.execution import ExecutionPolicy, execute


def work(payload):
    folder, seconds = payload
    (Path(folder) / f"{os.getpid()}.pid").touch()
    time.sleep(seconds)
    return seconds


if __name__ == "__main__":
    if sys.argv[3] == "returning":  # a graceful-shutdown flag, nothing more
        signal.signal(signal.SIGTERM, lambda signum, frame: None)
    policy = ExecutionPolicy("outer", total_cpus=2, start_method=sys.argv[2])
    for _ in execute(policy, work, [(sys.argv[1], 120.0)] * 4):
        pass
"""


def _signal_a_pooled_run(tmp_path, signum, start_method, handler="default"):
    """Run a two-worker pool in a child, signal the child once both workers
    run, and report what was left: the workers' pids, whether they all
    exited within 15 s, whether the child's captured output reached end of
    file (D-169: the workers held it open), its return code and stderr."""
    script = tmp_path / "pool.py"
    script.write_text(POOL_SCRIPT)
    folder = tmp_path / "pids"
    folder.mkdir()
    child = subprocess.Popen(
        [sys.executable, str(script), str(folder), start_method, handler],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=Path(__file__).parents[1],
    )
    workers: list[int] = []
    try:
        deadline = time.monotonic() + 60
        while len(list(folder.iterdir())) < 2 and time.monotonic() < deadline:
            time.sleep(0.1)
        workers = [int(p.stem) for p in folder.iterdir()]
        assert len(workers) == 2, child.stderr.read1() if child.poll() else workers
        child.send_signal(signum)
        try:
            _, stderr = child.communicate(timeout=15)
            closed = True
        except subprocess.TimeoutExpired:
            stderr, closed = b"", False
        deadline = time.monotonic() + 15
        while any(process_alive(w) for w in workers) and time.monotonic() < deadline:
            time.sleep(0.1)
        return {
            "workers": workers,
            "gone": not any(process_alive(w) for w in workers),
            "closed": closed,
            "returncode": child.returncode,
            "stderr": stderr.decode(errors="replace"),
        }
    finally:
        # Workers first: while one lives, the child's output never closes.
        # Only those still alive, so that a reused pid is never killed.
        for pid in [w for w in workers if process_alive(w)]:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        child.kill()
        child.communicate(timeout=30)


@pytest.mark.parametrize(
    ("signum", "returncode"),
    [(signal.SIGTERM, -signal.SIGTERM), (signal.SIGKILL, -signal.SIGKILL)],
)
def test_regression_D169_a_signalled_pooled_run_ends_its_workers(
    tmp_path, signum, returncode
):
    """D-169: after kill -TERM or -KILL the workers stayed alive and kept the
    output open. SIGTERM goes through the handler, SIGKILL through the
    workers' watch of their parent; the child still dies of the signal."""
    run = _signal_a_pooled_run(tmp_path, signum, "spawn")
    assert run["gone"], f"workers {run['workers']} outlived the parent"
    assert run["closed"], "the parent's captured output never reached end of file"
    assert run["returncode"] == returncode


def test_sigint_of_a_pooled_run_raises_keyboard_interrupt(tmp_path):
    run = _signal_a_pooled_run(tmp_path, signal.SIGINT, "spawn")
    assert run["gone"] and run["closed"]
    assert run["returncode"] == -signal.SIGINT
    assert "KeyboardInterrupt" in run["stderr"]


def test_regression_D237_a_returning_handler_gets_an_error_naming_the_signal(
    tmp_path,
):
    """D-237: with a SIGTERM handler that returns, the run stopped with an
    error that blamed the tasks and the __main__ guard."""
    run = _signal_a_pooled_run(tmp_path, signal.SIGTERM, "spawn", "returning")
    assert run["gone"] and run["closed"]
    assert "ended on SIGTERM" in run["stderr"], run["stderr"]
    assert "__main__" not in run["stderr"]


@pytest.mark.slow
@settings(max_examples=6, deadline=None)
@given(
    st.sampled_from([signal.SIGTERM, signal.SIGINT, signal.SIGKILL]),
    st.sampled_from(["spawn", "forkserver"]),
)
@example(signum=signal.SIGTERM, start_method="spawn")  # D-169 repro
@example(signum=signal.SIGKILL, start_method="forkserver")  # the fork server
def test_no_worker_outlives_a_signalled_parent(tmp_path_factory, signum, start_method):
    """SIGTERM and SIGINT end the workers at once; after SIGKILL, which no
    handler sees, they notice their parent is gone; the child dies of the
    signal in every case."""
    tmp = tmp_path_factory.mktemp("pool")
    run = _signal_a_pooled_run(tmp, signum, start_method)
    assert run["gone"], f"workers {run['workers']} outlived the parent ({signum!r})"
    assert run["closed"]
    assert run["returncode"] == -signum


# ----- D-345: a signal another thread takes is handled at once -----


class _Stopped(BaseException):
    """Raised by the test's handler for a stop signal (as SystemExit is: an
    Exception would be reported as the task's failure, D-347)."""


def _raise_stopped(signum: int, frame: object) -> None:
    raise _Stopped(signum)


def _interrupt_a_pool(
    folder: Path,
    signum: int,
    receiver: str,
    expected: type[BaseException] | tuple[type[BaseException], ...] = (
        _Stopped,
        KeyboardInterrupt,
    ),
) -> tuple[float, int, BaseException]:
    """Run two 20 s tasks in an in-process pool; once both run, send ``signum``
    to a thread that is not the main one (``receiver="other"``, as the macOS
    kernel may pick) or to the main thread. Return the seconds from the
    signal to its exception (one of ``expected``), the pid files' workers
    left alive, and the exception."""
    policy = ExecutionPolicy("outer", total_cpus=2, start_method="spawn")
    sent: list[float] = []

    def send() -> None:
        for _ in range(600):  # until both workers run a task (60 s)
            if len(list(folder.iterdir())) == 2:
                break
            time.sleep(0.1)
        time.sleep(0.2)  # the main thread is waiting for the first result
        sent.append(time.monotonic())
        target = threading.get_ident() if receiver == "other" else main
        signal.pthread_kill(target, signum)

    main = threading.main_thread().ident or 0
    sender = threading.Thread(target=send, name="signal-sender")
    sender.start()
    with pytest.raises(expected) as raised:
        list(execute(policy, fx.mark_and_sleep, [(str(folder), 20.0)] * 2))
    took = time.monotonic() - sent[0]
    sender.join(timeout=70)  # it has sent: at most a loop's 60 s
    assert not sender.is_alive()
    workers = [int(p.stem) for p in folder.iterdir()]
    deadline = time.monotonic() + 15
    while any(process_alive(w) for w in workers) and time.monotonic() < deadline:
        time.sleep(0.1)
    return took, sum(process_alive(w) for w in workers), raised.value


def test_regression_D345_sigint_taken_by_another_thread_stops_the_pool_at_once(
    tmp_path, sigterm_restored
):
    """D-345: a SIGINT the kernel gave to a thread other than the main one
    (macOS may) waited for the next result, here 20 s, as the main thread
    was blocked in an untimed wait; the pooled-SIGINT test then saw the
    workers alive after 15 s. It is handled within a second now."""
    signal.signal(signal.SIGINT, signal.default_int_handler)
    took, left, _ = _interrupt_a_pool(tmp_path, signal.SIGINT, "other")
    assert took < 5, f"the signal waited {took:.1f} s for the main thread"
    assert left == 0


@settings(max_examples=4, deadline=None)
@given(
    st.sampled_from([signal.SIGINT, signal.SIGTERM]),
    st.sampled_from(["other", "main"]),
)
@example(signum=signal.SIGINT, receiver="other")  # the D-345 repro
def test_a_stop_signal_reaches_the_pool_whichever_thread_takes_it(signum, receiver):
    """Generalizes D-345 to both pool signals and both receiving threads."""
    saved = {
        s: signal.signal(s, _raise_stopped) for s in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        with tempfile.TemporaryDirectory() as folder:
            took, left, _ = _interrupt_a_pool(Path(folder), signum, receiver)
    finally:
        for number, handler in saved.items():
            signal.signal(number, handler)
    assert took < 5, f"{signum!r} to the {receiver} thread waited {took:.1f} s"
    assert left == 0


# ----- D-347: a handler's exception is not a task's failure -----


class _HandlerError(Exception):
    """An Exception (not a BaseException) a test's signal handler raises."""


def _raising(error: type[Exception]):
    def handler(signum: int, frame: object) -> None:
        raise error("stop")

    return handler


def test_regression_D347_a_handlers_exception_is_not_reported_as_a_task_failure(
    tmp_path, sigterm_restored
):
    """D-347: a SIGTERM handler that raised RuntimeError("stop") while the main
    thread waited for task 0 came out as EnsembleError("task 0 failed: stop"),
    blaming a task that did not fail. It propagates unchanged now."""
    signal.signal(signal.SIGTERM, _raising(RuntimeError))
    _, left, raised = _interrupt_a_pool(
        tmp_path, signal.SIGTERM, "main", expected=Exception
    )
    assert type(raised) is RuntimeError, f"{type(raised).__name__}: {raised}"
    assert str(raised) == "stop"
    assert left == 0


@settings(max_examples=4, deadline=None)
@given(
    st.sampled_from([RuntimeError, TimeoutError, ValueError, _HandlerError]),
    st.sampled_from([signal.SIGINT, signal.SIGTERM]),
    st.sampled_from(["other", "main"]),
)
@example(error=RuntimeError, signum=signal.SIGTERM, receiver="main")  # the repro
def test_any_exception_from_a_stop_handler_propagates_unchanged(
    error, signum, receiver
):
    """Generalizes D-347 over the handler's exception, the pool signal and the
    thread the kernel gives it to: the caller gets the handler's exception,
    never an EnsembleError naming a task, and no worker is left."""
    saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    signal.signal(signum, _raising(error))
    try:
        with tempfile.TemporaryDirectory() as folder:
            _, left, raised = _interrupt_a_pool(
                Path(folder), signum, receiver, expected=Exception
            )
    finally:
        for number, handler in saved.items():
            signal.signal(number, handler)
    assert type(raised) is error, f"{type(raised).__name__}: {raised}"
    assert left == 0


# ----- the signal guard in-process (D-169, D-239) -----


class _StubProcess:
    def __init__(self):
        self.terminated = False

    def terminate(self):
        self.terminated = True


class _StubPool:
    def __init__(self):
        self._processes = {1: _StubProcess(), 2: _StubProcess()}

    def terminated(self):
        return all(p.terminated for p in self._processes.values())


@pytest.fixture
def sigterm_restored():
    """Put back the test process's SIGTERM and SIGINT handlers afterwards."""
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    yield
    for signum, handler in saved.items():
        signal.signal(signum, handler)


def test_the_guard_ends_workers_then_calls_the_previous_handler(sigterm_restored):
    calls = []
    previous = lambda signum, frame: calls.append(signum)  # noqa: E731
    signal.signal(signal.SIGTERM, previous)
    pool = _StubPool()
    with _EndWorkersOnSignal(pool) as guard:
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert pool.terminated()
        assert calls == [signal.SIGTERM]
        assert guard.received == signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) is previous


def test_the_guard_re_raises_a_signal_whose_previous_action_is_the_default(
    sigterm_restored, monkeypatch
):
    raised = []
    monkeypatch.setattr(os, "kill", lambda pid, signum: raised.append((pid, signum)))
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    with _EndWorkersOnSignal(_StubPool()):
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    assert raised == [(os.getpid(), signal.SIGTERM)]
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL


def test_the_guard_leaves_an_ignored_signal_ignored(sigterm_restored):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with _EndWorkersOnSignal(_StubPool()):
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN


def test_the_guard_installs_nothing_off_the_main_thread(sigterm_restored):
    before = signal.getsignal(signal.SIGTERM)
    seen = []

    def enter():
        with _EndWorkersOnSignal(_StubPool()):
            seen.append(signal.getsignal(signal.SIGTERM))

    thread = threading.Thread(target=enter)
    thread.start()
    thread.join()
    assert seen == [before]


def test_regression_D239_guards_closed_out_of_order_leave_the_first_handler(
    sigterm_restored,
):
    """D-239: two guards closed in the order they opened left the first one's
    handler installed for good."""
    calls = []
    previous = lambda signum, frame: calls.append(signum)  # noqa: E731
    signal.signal(signal.SIGTERM, previous)
    first, second = _EndWorkersOnSignal(_StubPool()), _EndWorkersOnSignal(_StubPool())
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    second.__exit__(None, None, None)
    assert signal.getsignal(signal.SIGTERM) is previous


def test_regression_D239_a_guard_closed_from_another_thread_raises_nothing(
    sigterm_restored,
):
    """D-239: closing a pooled generator from another thread raised
    ValueError('signal only works in main thread') out of the guard."""
    calls = []
    signal.signal(signal.SIGTERM, lambda signum, frame: calls.append(signum))
    pool = _StubPool()
    guard = _EndWorkersOnSignal(pool)
    guard.__enter__()
    errors = []

    def close():
        try:
            guard.__exit__(None, None, None)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=close)
    thread.start()
    thread.join()
    assert errors == []
    # the guard left installed only passes the signal on
    signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    assert calls == [signal.SIGTERM]
    assert not pool.terminated()
