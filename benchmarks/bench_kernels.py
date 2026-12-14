#!/usr/bin/env python3
"""
Time the package's kernels on synthetic melts and print a Markdown table.

The benchmark table of work package 6 (``docs/design.md`` section 6) and the
profiling example of ``docs/benchmarks.md``. Frames are random-walk chains of
20 beads (bond 0.97 sigma) at the melt number density 0.85 of the g(r)
benchmark of PR #68, built in code from a fixed seed by
``polyequil.melts.cell.build_melt.random_walks``, so nothing is read from
disk and no data file is committed. Timed: g(r), S(k) at three mode counts,
S_Q(k), the order tensor, R_g^2, MSID, the chain form factor P(q), the
aligning field in Python and in C++ through ctypes, S(k), S_Q(k) and the
order tensor on each GPU backend of ``--gpu``, and a ``TrajectoryEnsemble``
evaluation in serial, inner, outer and hybrid mode.

Every case is called once as a warm-up, reported as "first call" (it holds
numba compilation or cache loading, and building the C++ library is outside
it), then timed with ``time.perf_counter`` as the best of ``--repeats`` calls
with the garbage collector off; a case whose first call took more than
``SLOW_CALL`` seconds is timed best of three at most. The machine, its load
average at start and end, and the package versions head the table. A start
load above ``--max-load`` refuses the run (exit status 3) unless
``--allow-loaded`` is given, which records it under a loud warning.

Run from the repository root::

    uv run python benchmarks/bench_kernels.py --out bench.md
    uv run python benchmarks/bench_kernels.py --threads 1,2,4,8 --profile

``--quick`` runs every case once at a tiny size (the smoke test).

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import contextlib
import cProfile
import gc
import io
import logging
import math
import os
import platform
import pstats
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

# ----- third party -----
import numba
import numpy as np

# ----- local -----
import polyequil
from polyequil import ExecutionPolicy, TrajectoryEnsemble, cli
from polyequil.backends import BACKENDS, array_namespace
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.errors import BackendUnavailableError, ValidationError
from polyequil.io.hdf5 import TrajectoryWriter
from polyequil.melts.cell.build_melt import INITIAL_WALK_STEP_LENGTH, random_walks
from polyequil.observables import (
    chain_form_factor,
    msid,
    order_tensor,
    orientational_structure_factor,
    pair_correlation,
    radius_of_gyration,
    structure_factor,
)
from polyequil.orientational_susceptibility import native
from polyequil.orientational_susceptibility.field import field_forces
from polyequil.reciprocal import reciprocal_shells
from polyequil.topology import linear_chains

# ============================================================
# CONSTANTS
# ============================================================

DENSITY: float = 0.85  # beads per sigma^3, as in the g(r) benchmark of #68
CHAIN_LENGTH: int = 20
BOND: float = INITIAL_WALK_STEP_LENGTH  # 0.97 sigma
SEED: int = 20261213
SIZES: tuple[int, ...] = (2000, 20000)
QUICK_SIZE: int = 200
MODE_TARGETS: tuple[int, ...] = (100, 1000, 10000)  # N_q of the S(k) rows
SLOW_CALL: float = 1.0  # s; slower cases are timed best of three at most
REPLICAS: int = 4
FRAMES: int = 10
EXIT_LOADED: int = 3
GPU_BACKENDS: tuple[str, ...] = tuple(b for b in BACKENDS if b != "numpy")
K_FIT: float = 1.5  # 1/sigma, the S0 fit of the profiled diagnose
PROFILE_LINES: int = 15
COLUMNS: tuple[str, ...] = (
    "benchmark",
    "N",
    "parameters",
    "execution",
    "first call (ms)",
    "best (ms)",
    "calls",
)

# ============================================================
# TYPES
# ============================================================


@dataclass(frozen=True, slots=True)
class Case:
    """One timed call: a row of the table."""

    name: str
    n_beads: int
    parameters: str
    execution: str
    call: Callable[[], object]
    threads: int = 1


@dataclass(frozen=True, slots=True)
class Timing:
    """The first call and the best of the timed calls, in seconds."""

    first: float
    best: float
    calls: int


# ============================================================
# NUMERICAL HELPERS
# ============================================================


def amdahl_serial_fraction(threads: Sequence[int], speedups: Sequence[float]) -> float:
    """Return the serial fraction f of Amdahl's law fitted to measured speedups.

    ``1/S(k) = f + (1 - f)/k`` is linear in f: ``1/S - 1/k = f (1 - 1/k)``,
    fitted by least squares over the counts k > 1.

    Parameters
    ----------
    threads : Sequence[int]
        Thread counts k.
    speedups : Sequence[float]
        Measured speedups S(k) = t(1) / t(k), one per count.

    Returns
    -------
    float
        f, clipped to [0, 1]; NaN when no count is above 1.

    Raises
    ------
    ValidationError
        If the two sequences differ in length or are empty, a count is not a
        positive int, or a speedup is not positive and finite.

    Examples
    --------
    With f = 1/4, two threads give 1 / (1/4 + 3/8) = 1.6, four 1 / 0.4375:

    >>> round(amdahl_serial_fraction([1, 2, 4], [1.0, 1.6, 1 / 0.4375]), 12)
    0.25
    """
    k = np.asarray(threads, dtype=np.float64)
    s = np.asarray(speedups, dtype=np.float64)
    if k.ndim != 1 or k.shape != s.shape or k.size == 0:
        raise ValidationError(
            f"{k.size} thread counts but {s.size} speedups; give one per count"
        )
    if np.any(k < 1) or np.any(k != np.round(k)):
        raise ValidationError(f"thread counts must be positive ints, got {threads}")
    if not np.all(np.isfinite(s) & (s > 0)):
        raise ValidationError(f"speedups must be positive and finite, got {speedups}")
    keep = k > 1
    if not np.any(keep):
        return math.nan
    a = 1.0 / s[keep] - 1.0 / k[keep]
    b = 1.0 - 1.0 / k[keep]
    return float(np.clip(np.dot(a, b) / np.dot(b, b), 0.0, 1.0))


def k_max_for_modes(box: Box, target: int) -> float:
    """Return the smallest k_max at which S(k) sums at least ``target`` modes.

    Parameters
    ----------
    box : Box
        The periodic box; wavevectors ``2 pi n / L`` in the half space, k = 0
        excluded (``reciprocal_shells``).
    target : int
        Number of modes wanted, at least 1.

    Returns
    -------
    float
        ``|k|`` of the target-th mode in order of ``|k|``, in 1/sigma.

    Raises
    ------
    ValidationError
        If ``target`` is not a positive int.

    Examples
    --------
    >>> import numpy as np
    >>> cube = Box(lo=np.zeros(3), lengths=np.full(3, 2 * np.pi))
    >>> k_max_for_modes(cube, 4)
    1.4142135623730951
    """
    if isinstance(target, bool) or not isinstance(target, int) or target < 1:
        raise ValidationError(f"target must be a positive int, got {target!r}")
    # the half-space sphere holds about (2 pi / 3) (k L / 2 pi)^3 modes
    step = 2.0 * math.pi / float(np.max(box.lengths))
    k = step * (3.0 * target / (2.0 * math.pi)) ** (1.0 / 3.0) + 2.0 * step
    for _ in range(64):
        modes = reciprocal_shells(box, k, include_zero=False).modes
        if modes.shape[0] >= target:
            break
        k *= 1.5
    radii = np.sort(np.linalg.norm(modes * (2.0 * math.pi / box.lengths), axis=1))
    return float(radii[target - 1])


# ============================================================
# SYNTHETIC MELTS
# ============================================================


def melt_frame(n_beads: int, seed: int) -> ChainConfiguration:
    """Return random-walk chains of ``CHAIN_LENGTH`` at ``DENSITY``, wrapped."""
    rng = np.random.default_rng(seed)
    topology = linear_chains([CHAIN_LENGTH] * (n_beads // CHAIN_LENGTH))
    side = (topology.n_beads / DENSITY) ** (1.0 / 3.0)
    box = Box(lo=np.zeros(3), lengths=np.full(3, side))
    walks = random_walks(rng, topology.n_chains, CHAIN_LENGTH, side)
    unwrapped = walks.reshape(-1, 3)
    images = box.image_flags(unwrapped)
    wrapped = np.clip(unwrapped - images * side, 0.0, np.nextafter(side, 0.0))
    return ChainConfiguration(box, wrapped, images.astype(np.int32), topology, 0, 0.0)


def write_ensemble(
    folder: Path, n_beads: int, replicas: int, frames: int
) -> list[Path]:
    """Write ``replicas`` independent synthetic trajectories; return their paths."""
    paths = []
    for replica in range(replicas):
        path = folder / f"replica{replica}.h5"
        first = melt_frame(n_beads, SEED + 1000 * replica)
        attrs = {"dt": 0.005, "root_seed": SEED + replica}
        with TrajectoryWriter(path, first.topology, attrs) as writer:
            for index in range(frames):
                frame = melt_frame(n_beads, SEED + 1000 * replica + index)
                writer.append(_at_step(frame, 100 * index))
        paths.append(path)
    return paths


# ============================================================
# CASES
# ============================================================


def pair_cases(frame: ChainConfiguration, threads: Sequence[int]) -> list[Case]:
    """Return g(r) at a melt cutoff and at L/2, once per thread count."""
    n = frame.topology.n_beads
    half = float(np.min(frame.box.lengths)) / 2.0
    cases = []
    for r_max, bins, label in ((3.0, 150, "3.00"), (half, 200, f"L/2 = {half:.2f}")):
        for k in threads:
            call = _bind(
                pair_correlation, frame, r_max=r_max, n_bins=bins, **_thread_kw(k)
            )
            params = f"r_max = {label}, {bins} bins"
            cases.append(Case("g(r)", n, params, _threads(k), call, k))
    return cases


def frame_cases(frame: ChainConfiguration) -> list[Case]:
    """Return the single-threaded single-frame observables, timed on ``frame``."""
    n = frame.topology.n_beads
    one = _threads(1)
    cases = reciprocal_cases(frame, one)
    q_grid = [float(q) for q in np.linspace(0.1, 5.0, 50)]
    calls = {
        "R_g^2": (f"chains of {CHAIN_LENGTH}", _bind(radius_of_gyration, frame)),
        "MSID": (
            f"n = 1..{CHAIN_LENGTH - 1}",
            _bind(msid, frame, separations=list(range(1, CHAIN_LENGTH))),
        ),
        "P(q)": ("50 q in [0.1, 5]", _bind(chain_form_factor, frame, q=q_grid)),
    }
    cases += [
        Case(name, n, params, one, call) for name, (params, call) in calls.items()
    ]
    return cases


def gpu_cases(frame: ChainConfiguration, backend: str) -> list[Case]:
    """Return S(k), S_Q(k) and the order tensor on a GPU ``backend`` (#67).

    A backend that cannot run here gives rows marked "not run", with the
    reason; nothing falls back to the CPU.
    """
    try:
        array_namespace(backend)
        execution = f"GPU ({backend})"
    except BackendUnavailableError as exc:
        imported = "could not be imported" not in str(exc)
        execution = "not run: " + ("no CUDA device" if imported else "no CuPy")
    return reciprocal_cases(frame, execution, backend=backend)


def reciprocal_cases(
    frame: ChainConfiguration, execution: str, **backend: str
) -> list[Case]:
    """Return S(k) at each N_q target, S_Q(k) and the order tensor.

    ``backend`` is empty for the NumPy rows, so the default path is the one
    timed, or ``backend=name`` for a GPU row. Each label gives the real mode
    count, which degenerate shells put slightly above the target.
    """
    n = frame.topology.n_beads
    cases = []
    for target in MODE_TARGETS:
        k_max = k_max_for_modes(frame.box, target)
        call = _bind(structure_factor, frame, k_max=k_max, **backend)
        cases.append(Case("S(k)", n, _k_label(frame.box, k_max), execution, call))
    k_max = k_max_for_modes(frame.box, MODE_TARGETS[1])
    call = _bind(orientational_structure_factor, frame, k_max=k_max, **backend)
    cases.append(Case("S_Q(k)", n, _k_label(frame.box, k_max), execution, call))
    call = _bind(order_tensor, frame, **backend)
    cases.append(Case("order tensor", n, "bond segments", execution, call))
    return cases


def orient_cases(frame: ChainConfiguration, build_dir: Path) -> list[Case]:
    """Return the aligning field on every bond, in Python and in C++ (ctypes)."""
    n = frame.topology.n_beads
    first, last = frame.topology.pairs_at_separation(1)
    x, box = frame.positions, frame.box
    params = f"{first.size} bonds, h = 0.2"
    python = Case(
        "orient field, Python",
        n,
        params,
        _threads(1),
        _bind(
            field_forces,
            x,
            first,
            last,
            box.lengths,
            strength=0.2,
            direction=[0.0, 0.0, 1.0],
        ),
    )
    if native.default_compiler() is None:
        return [
            python,
            _not_run("orient field, C++ (ctypes)", n, params, "no C++ compiler"),
        ]
    kernel = native.load_kernel(native.build_kernel(build_dir))

    def cxx() -> object:
        spans = box.minimum_image(x[last] - x[first])
        return kernel.segment_forces(spans, [0.0, 0.0, 1.0], 0.2)

    return [python, Case("orient field, C++ (ctypes)", n, params, _threads(1), cxx)]


def ensemble_cases(paths: list[Path], n_beads: int, workers: int) -> list[Case]:
    """Return a ``TrajectoryEnsemble`` evaluation in every execution mode."""
    ensemble = TrajectoryEnsemble(paths)
    tasks = sum(len(t) for t in ensemble.trajectories)
    params = f"{len(paths)} replicas x {tasks // len(paths)} frames"
    policies = _policies(workers)
    cases = []
    for label, policy in policies.items():
        cases.append(
            Case(
                "ensemble g(r)",
                n_beads,
                params + ", r_max = 3.00",
                label,
                _bind(
                    ensemble.evaluate,
                    pair_correlation,
                    execution=policy,
                    r_max=3.0,
                    n_bins=150,
                ),
            )
        )
        cases.append(
            Case(
                "ensemble R_g^2",
                n_beads,
                params,
                label,
                _bind(ensemble.evaluate, radius_of_gyration, execution=policy),
            )
        )
    return cases


# ============================================================
# TIMING
# ============================================================


def time_case(case: Case, repeats: int) -> Timing:
    """Return the first call and the best of the timed calls of ``case``."""
    first = _timed(case.call)
    calls = min(repeats, 3) if first > SLOW_CALL else repeats
    best = min(_timed(case.call) for _ in range(calls))
    return Timing(first, best, calls)


def run_cases(cases: Sequence[Case], repeats: int) -> list[tuple[Case, Timing | None]]:
    """Time every runnable case, printing progress to stderr."""
    rows: list[tuple[Case, Timing | None]] = []
    for case in cases:
        timing = None if _is_not_run(case) else time_case(case, repeats)
        rows.append((case, timing))
        done = "not run" if timing is None else f"{timing.best * 1e3:.2f} ms"
        print(
            f"{case.name} N={case.n_beads} {case.parameters} "
            f"[{case.execution}]: {done}",
            file=sys.stderr,
            flush=True,
        )
    return rows


def profile_diagnose(paths: list[Path], folder: Path) -> str:
    """Return the cProfile top functions of one serial ``polyequil diagnose``.

    The command configures the ``polyequil`` logger, as every command does;
    its level, handlers and propagation are restored afterwards, so a caller
    in the same process (a test suite) keeps its own (D-360).

    The command runs on the synthetic replicas with ``--k-fit 1.5``, so it
    evaluates R_g^2, the end-to-end MSID, the density, S_Q(0) and S0 over the
    later half of the run; its own output goes to a file.
    """
    argv = ["diagnose", *map(str, paths), "--k-fit", str(K_FIT)]
    argv += ["--json", str(folder / "diagnose.json")]
    profiler = cProfile.Profile()
    with _package_logger_kept(), contextlib.redirect_stdout(io.StringIO()):
        profiler.enable()
        cli.main(argv)
        profiler.disable()
    text = io.StringIO()
    stats = pstats.Stats(profiler, stream=text).strip_dirs()
    stats.sort_stats("tottime").print_stats(PROFILE_LINES)
    lines = [line.rstrip() for line in text.getvalue().splitlines() if line.strip()]
    return "\n".join(
        [
            f"polyequil {' '.join(argv[:1])} of {len(paths)} replicas, --k-fit {K_FIT}",
            *lines,
        ]
    )


# ============================================================
# REPORT
# ============================================================


def machine_rows(load_start: float, load_end: float) -> list[tuple[str, str]]:
    """Return the machine block: hardware, versions, load averages."""
    return [
        ("date (UTC)", datetime.now(UTC).strftime("%Y-%m-%d %H:%M")),
        ("CPU", _cpu_name()),
        ("cores", _core_counts()),
        ("OS", f"{platform.system()} {platform.release()} {platform.machine()}"),
        ("Python", platform.python_version()),
        ("NumPy", np.__version__),
        (
            "numba",
            f"{numba.__version__} (NUMBA_NUM_THREADS = "
            f"{getattr(numba.config, 'NUMBA_NUM_THREADS', '?')})",
        ),
        ("polyequil", f"{polyequil.__version__} ({_git_commit()})"),
        ("load average at start", f"{load_start:.2f}"),
        ("load average at end", f"{load_end:.2f}"),
    ]


def markdown_report(
    machine: list[tuple[str, str]],
    rows: list[tuple[Case, Timing | None]],
    *,
    loaded: bool,
    profile: str | None,
) -> str:
    """Return the machine block, the timing table and the optional extras."""
    lines = []
    if loaded:
        lines += [
            "**WARNING: loaded machine** (start load average above "
            "--max-load): times are upper bounds and thread scaling is "
            "understated.",
            "",
        ]
    lines += ["| machine | value |", "|---|---|"]
    lines += [f"| {key} | {value} |" for key, value in machine]
    lines += [
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for case, timing in rows:
        lines.append(_table_row(case, timing))
    lines += _scaling_table(rows)
    if profile is not None:
        lines += ["", "```text", profile, "```"]
    return "\n".join(lines) + "\n"


# ============================================================
# COMMAND LINE
# ============================================================


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmarks; return 0, or ``EXIT_LOADED`` on a loaded machine."""
    args = _parser().parse_args(argv)
    load_start = os.getloadavg()[0]
    loaded = load_start > args.max_load
    if loaded and not args.allow_loaded:
        print(
            f"load average {load_start:.2f} exceeds --max-load {args.max_load:g}; "
            "refusing to record (wait, or pass --allow-loaded to record it "
            "flagged)",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_LOADED
    sizes = [QUICK_SIZE] if args.quick else args.sizes
    repeats = 1 if args.quick else args.repeats
    replicas, frames = (2, 2) if args.quick else (REPLICAS, FRAMES)
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        cases: list[Case] = []
        for n in sizes:
            frame = melt_frame(n, SEED)
            cases += pair_cases(frame, args.threads) + frame_cases(frame)
            for backend in args.gpu:
                cases += gpu_cases(frame, backend)
            cases += orient_cases(frame, folder / "kernel")
        paths = write_ensemble(folder, sizes[0], replicas, frames)
        cases += ensemble_cases(paths, sizes[0], args.workers)
        rows = run_cases(cases, repeats)
        profile = profile_diagnose(paths, folder) if args.profile else None
    machine = machine_rows(load_start, os.getloadavg()[0])
    report = markdown_report(machine, rows, loaded=loaded, profile=profile)
    print(report, end="", flush=True)
    if args.out is not None:
        args.out.write_text(report)
    return 0


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser; bad values are usage errors (exit 2)."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    cpus = os.cpu_count() or 1
    # ----- what to run -----
    parser.add_argument(
        "--sizes",
        type=_positive_ints("--sizes"),
        default=list(SIZES),
        help="bead counts, comma-separated",
    )
    parser.add_argument(
        "--threads",
        type=_positive_ints("--threads"),
        default=[1],
        help="thread counts for g(r), comma-separated (1)",
    )
    parser.add_argument(
        "--workers",
        type=_positive_int("--workers"),
        default=min(8, cpus),
        help="worker processes of the outer mode (min(8, cores))",
    )
    parser.add_argument(
        "--repeats",
        type=_positive_int("--repeats"),
        default=5,
        help="timed calls per case after the warm-up (5)",
    )
    parser.add_argument(
        "--gpu",
        type=_gpu_backends,
        default=list(GPU_BACKENDS),
        help="GPU backends of S(k), S_Q(k) and the order tensor, comma-separated, "
        "or 'none' (cupy); one that cannot run here is reported as not run",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"one call per case at N = {QUICK_SIZE} (smoke test)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="append a cProfile of one serial polyequil diagnose",
    )
    _add_output_arguments(parser, cpus)
    return parser


def _add_output_arguments(parser: argparse.ArgumentParser, cpus: int) -> None:
    """Add the load guard and the output options."""
    parser.add_argument(
        "--max-load",
        type=_load_limit,
        default=cpus / 4,
        help="refuse above this 1-min load average (cores / 4)",
    )
    parser.add_argument(
        "--allow-loaded",
        action="store_true",
        help="record a loaded run, flagged, instead of refusing",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="also write the Markdown report here"
    )


def _positive_ints(option: str) -> Callable[[str], list[int]]:
    """Return an argparse type that reads comma-separated positive ints."""

    def parse(text: str) -> list[int]:
        try:
            values = [int(word) for word in text.split(",")]
        except ValueError:
            values = []
        if not values or min(values) < 1:
            raise argparse.ArgumentTypeError(
                f"{option} must be positive ints, got {text!r}"
            )
        return values

    return parse


def _positive_int(option: str) -> Callable[[str], int]:
    """Return an argparse type that reads one positive int."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            value = 0
        if value < 1:
            raise argparse.ArgumentTypeError(
                f"{option} must be a positive int, got {text!r}"
            )
        return value

    return parse


def _gpu_backends(text: str) -> list[str]:
    """Read --gpu: backends of ``polyequil.backends.BACKENDS`` other than numpy."""
    if text == "none":
        return []
    names = text.split(",")
    if not names or any(name not in GPU_BACKENDS for name in names):
        raise argparse.ArgumentTypeError(
            f"--gpu must be 'none' or names from {GPU_BACKENDS}, got {text!r}"
        )
    return names


def _load_limit(text: str) -> float:
    """Read --max-load: a non-negative number, ``inf`` allowed."""
    try:
        value = float(text)
    except ValueError:
        value = -1.0
    if not value >= 0.0:
        raise argparse.ArgumentTypeError(
            f"--max-load must be a non-negative number, got {text!r}"
        )
    return value


def _policies(workers: int) -> dict[str, ExecutionPolicy]:
    """Return the execution modes of the ensemble rows, by label.

    Every mode uses the same budget of ``workers`` CPUs: serial uses one;
    inner gives them all to one task as threads; outer runs one process per
    CPU; the hybrid splits them into processes of two threads (#68).
    """
    hybrid = max(workers // 2, 1)
    return {
        "serial": ExecutionPolicy("serial"),
        f"inner, {_count(workers, 'thread')}": ExecutionPolicy(
            "inner", total_cpus=workers, threads_per_worker=workers
        ),
        f"outer, {_count(workers, 'worker')}": ExecutionPolicy(
            "outer", total_cpus=workers, ensemble_workers=workers
        ),
        f"outer, {_count(hybrid, 'worker')} x 2 threads": ExecutionPolicy(
            "outer",
            total_cpus=2 * hybrid,
            ensemble_workers=hybrid,
            threads_per_worker=2,
        ),
    }


@contextlib.contextmanager
def _package_logger_kept() -> Iterator[None]:
    """Restore the ``polyequil`` logger's level, handlers and propagation."""
    logger = logging.getLogger("polyequil")
    level, handlers, propagate = logger.level, list(logger.handlers), logger.propagate
    try:
        yield
    finally:
        logger.setLevel(level)
        logger.handlers[:] = handlers
        logger.propagate = propagate


def _k_label(box: Box, k_max: float) -> str:
    """Return the label of an S(k) row: its k_max and its real mode count."""
    count = reciprocal_shells(box, k_max, include_zero=False).modes.shape[0]
    return f"k_max = {k_max:.3f}, N_q = {count}"


def _count(n: int, noun: str) -> str:
    """Return ``n`` with ``noun`` in the singular or plural."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _bind(
    function: Callable[..., object], *args: object, **kwargs: object
) -> Callable[[], object]:
    """Return a no-argument call of ``function``."""
    return lambda: function(*args, **kwargs)


def _thread_kw(threads: int) -> dict[str, int]:
    """Pass ``threads`` only above 1, so the default path is the one timed."""
    return {} if threads == 1 else {"threads": threads}


def _threads(threads: int) -> str:
    """Return the execution label of a single-frame case."""
    return _count(threads, "thread")


def _not_run(name: str, n_beads: int, parameters: str, reason: str) -> Case:
    """Return a row that is reported but not timed."""
    return Case(name, n_beads, parameters, f"not run: {reason}", lambda: None)


def _is_not_run(case: Case) -> bool:
    """Whether ``case`` is a placeholder row."""
    return case.execution.startswith("not run")


def _timed(call: Callable[[], object]) -> float:
    """Return the wall time of one call, in seconds, with the collector off."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        start = time.perf_counter()
        call()
        return time.perf_counter() - start
    finally:
        if enabled:
            gc.enable()


def _at_step(frame: ChainConfiguration, step: int) -> ChainConfiguration:
    """Return ``frame`` at timestep ``step`` (time = step x 0.005 tau)."""
    return ChainConfiguration(
        frame.box, frame.positions, frame.images, frame.topology, step, step * 0.005
    )


def _table_row(case: Case, timing: Timing | None) -> str:
    """Return one row of the timing table; a case not run shows ``-`` times."""
    times = ["-", "-", "-"]
    if timing is not None:
        times = [f"{timing.first * 1e3:.2f}", f"{timing.best * 1e3:.2f}"]
        times.append(str(timing.calls))
    cells = [case.name, str(case.n_beads), case.parameters, case.execution, *times]
    return "| " + " | ".join(cells) + " |"


def _scaling_table(rows: list[tuple[Case, Timing | None]]) -> list[str]:
    """Return the strong-scaling table of the threaded cases, if any."""
    groups: dict[tuple[str, int, str], dict[int, float]] = {}
    for case, timing in rows:
        if timing is not None and case.execution == _threads(case.threads):
            key = (case.name, case.n_beads, case.parameters)
            groups.setdefault(key, {})[case.threads] = timing.best
    groups = {k: v for k, v in groups.items() if len(v) > 1 and 1 in v}
    if not groups:
        return []
    lines = [
        "",
        "| benchmark | N | parameters | threads | speedup | "
        "efficiency | Amdahl serial fraction |",
        "|---|---:|---|---|---|---|---:|",
    ]
    for (name, n, params), times in groups.items():
        counts = sorted(times)
        speedups = [times[1] / times[k] for k in counts]
        fraction = amdahl_serial_fraction(counts, speedups)
        efficiency = [s / k for s, k in zip(speedups, counts, strict=True)]
        lines.append(
            f"| {name} | {n} | {params} | {', '.join(map(str, counts))} | "
            f"{', '.join(f'{s:.2f}' for s in speedups)} | "
            f"{', '.join(f'{e:.2f}' for e in efficiency)}"
            f" | {fraction:.3f} |"
        )
    return lines


def _cpu_name() -> str:
    """Return the CPU model, from sysctl on macOS or /proc/cpuinfo on Linux."""
    if sys.platform == "darwin":
        return _command(["sysctl", "-n", "machdep.cpu.brand_string"])
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _core_counts() -> str:
    """Return the logical cores, with the performance/efficiency split on macOS."""
    logical = f"{os.cpu_count()} logical"
    if sys.platform != "darwin":
        return logical
    perf = _command(["sysctl", "-n", "hw.perflevel0.physicalcpu"])
    eff = _command(["sysctl", "-n", "hw.perflevel1.physicalcpu"])
    return f"{logical} ({perf} performance + {eff} efficiency)"


def _git_commit() -> str:
    """Return the short commit of the checkout, or 'no git checkout'."""
    here = Path(__file__).resolve().parent
    commit = _command(["git", "-C", str(here), "rev-parse", "--short", "HEAD"])
    return commit if commit != "unknown" else "no git checkout"


def _command(words: list[str]) -> str:
    """Return a command's stripped output, or 'unknown' if it fails."""
    try:
        done = subprocess.run(
            words, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return done.stdout.strip() or "unknown"


# ============================================================
# __main__
# ============================================================

if __name__ == "__main__":
    sys.exit(main())
