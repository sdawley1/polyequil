"""The benchmark harness in benchmarks/ runs at a tiny size and emits a table.

Timings are noise at this size, so nothing here asserts a time, only its
format; the recorded table lives in docs/benchmarks.md.
"""

import contextlib
import importlib.util
import io
import logging
import math
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil.box import Box
from polyequil.errors import ValidationError
from polyequil.reciprocal import K_MAX_RELATIVE_SLACK, reciprocal_shells
from tests.fake_cupy import make_fake_cupy

BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"
COLUMNS = [
    "benchmark",
    "N",
    "parameters",
    "execution",
    "first call (ms)",
    "best (ms)",
    "calls",
]
SCALING = [
    "benchmark",
    "N",
    "parameters",
    "threads",
    "speedup",
    "efficiency",
    "Amdahl serial fraction",
]
TIME = re.compile(r"\d+\.\d\d")  # ms, two decimals
LOADED = (50.0, 40.0, 30.0)  # a 1-minute load above the --max-load 4 of the run


@pytest.fixture(scope="module")
def bench() -> Iterator[ModuleType]:
    """Import ``benchmarks/bench_kernels.py`` without running its main()."""
    spec = importlib.util.spec_from_file_location(
        "bench_kernels", BENCHMARKS / "bench_kernels.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_kernels"] = module  # dataclasses resolve the module
    spec.loader.exec_module(module)
    yield module
    del sys.modules["bench_kernels"]


@pytest.fixture(scope="module")
def quick(bench, tmp_path_factory) -> tuple[str, str]:
    """Run ``--quick`` once, flagged as loaded; return (report file, stdout)."""
    out = tmp_path_factory.mktemp("bench") / "bench.md"
    argv = ["--quick", "--profile", "--workers", "2", "--threads", "1,2"]
    argv += ["--max-load", "4", "--allow-loaded", "--out", str(out)]
    stdout = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(stdout):
        patch.setattr(bench.os, "getloadavg", lambda: LOADED)
        assert bench.main(argv) == 0
    return out.read_text(), stdout.getvalue()


def table_rows(text: str, header: list[str]) -> list[list[str]]:
    """Return the cells of the Markdown table whose header is ``header``."""
    lines = text.splitlines()
    start = lines.index("| " + " | ".join(header) + " |")
    assert re.fullmatch(r"\|(:?-+:?\|)+", lines[start + 1])
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


# ============================================================
# THE QUICK RUN
# ============================================================


def test_quick_report_goes_to_stdout_and_out(quick):
    text, stdout = quick
    assert text == stdout


def test_quick_report_names_the_machine(quick):
    text, _ = quick
    machine = dict(row[:2] for row in table_rows(text, ["machine", "value"]))
    keys = ["CPU", "cores", "Python", "NumPy", "numba", "polyequil"]
    for key in [*keys, "load average at start", "load average at end"]:
        assert machine[key], key
    assert machine["load average at start"] == "50.00"


def test_loaded_run_carries_a_loud_flag(quick):
    text, _ = quick
    assert text.startswith("**WARNING: loaded machine**")


def test_quick_rows_cover_every_benchmark(quick):
    rows = table_rows(quick[0], COLUMNS)
    names = {row[0] for row in rows}
    assert names == {
        "g(r)", "S(k)", "S_Q(k)", "order tensor", "R_g^2", "MSID", "P(q)",
        "orient field, Python", "orient field, C++ (ctypes)",
        "ensemble g(r)", "ensemble R_g^2",
    }  # fmt: skip


def test_quick_rows_are_timed_or_say_why_not(quick):
    for row in table_rows(quick[0], COLUMNS):
        assert len(row) == len(COLUMNS), row
        assert int(row[1]) > 0
        if row[3].startswith("not run"):
            assert row[4:] == ["-", "-", "-"]
            continue
        assert TIME.fullmatch(row[4]), row
        assert TIME.fullmatch(row[5]), row
        assert int(row[6]) >= 1


def test_quick_rows_label_s_k_by_its_real_mode_count(bench, quick):
    rows = [r for r in table_rows(quick[0], COLUMNS) if r[0] == "S(k)"]
    frame = bench.melt_frame(bench.QUICK_SIZE, bench.SEED)
    for row in rows:
        k_max = float(re.search(r"k_max = ([\d.]+)", row[2]).group(1))
        count = int(re.search(r"N_q = (\d+)", row[2]).group(1))
        shells = reciprocal_shells(frame.box, k_max * (1 + 1e-3), include_zero=False)
        assert count == shells.modes.shape[0]


def test_quick_gpu_rows_run_or_say_why_not(quick):
    rows = table_rows(quick[0], COLUMNS)
    gpu = [row[3] for row in rows if row[0] == "S(k)" and row[3] != "1 thread"]
    assert len(gpu) == 3  # one per N_q, on the GPU or marked not run
    assert all(e == "GPU (cupy)" or e.startswith("not run: no ") for e in gpu)


def test_quick_ensemble_rows_cover_every_mode(quick):
    rows = table_rows(quick[0], COLUMNS)
    executions = {row[3] for row in rows if row[0] == "ensemble g(r)"}
    assert executions == {
        "serial",
        "inner, 2 threads",
        "outer, 2 workers",
        "outer, 1 worker x 2 threads",
    }


def test_quick_scaling_table_fits_amdahl(quick):
    scaling = table_rows(quick[0], SCALING)
    assert [row[0] for row in scaling] == ["g(r)", "g(r)"]
    for row in scaling:
        assert row[3] == "1, 2"
        assert 0.0 <= float(row[6]) <= 1.0


def test_quick_profile_is_a_cprofile_of_diagnose(quick):
    profile = quick[0][quick[0].index("```text") :]  # the profile comes last
    assert "polyequil diagnose of 2 replicas" in profile
    assert "Ordered by: internal time" in profile
    assert "tottime" in profile


def _package_logger_state() -> tuple[int, list[logging.Handler], bool]:
    logger = logging.getLogger("polyequil")
    return logger.level, list(logger.handlers), logger.propagate


def test_regression_D360_profile_leaves_the_package_logger_as_it_was(bench, tmp_path):
    # polyequil diagnose, run in process, configures the polyequil logger
    # (WARNING, a stderr handler); left so, it hid every later test's records
    before = _package_logger_state()
    paths = bench.write_ensemble(tmp_path, bench.QUICK_SIZE, 2, 2)
    profile = bench.profile_diagnose(paths, tmp_path)
    assert "polyequil diagnose of 2 replicas" in profile
    assert _package_logger_state() == before


@settings(max_examples=5)
@given(
    level=st.sampled_from([logging.NOTSET, logging.DEBUG, logging.INFO, logging.ERROR]),
    propagate=st.booleans(),
)
@example(level=logging.NOTSET, propagate=True)  # the state the D-360 run broke
def test_profile_restores_any_package_logger_state(
    bench, tmp_path_factory, level, propagate
):
    logger = logging.getLogger("polyequil")
    logger.setLevel(level)  # the autouse fixture restores both afterwards
    logger.propagate = propagate
    before = _package_logger_state()
    folder = tmp_path_factory.mktemp("d360")
    paths = bench.write_ensemble(folder, bench.QUICK_SIZE, 2, 2)
    bench.profile_diagnose(paths, folder)
    assert _package_logger_state() == before


# ============================================================
# THE LOAD GUARD
# ============================================================


def test_refuses_to_record_on_a_loaded_machine(bench, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bench.os, "getloadavg", lambda: LOADED)
    out = tmp_path / "bench.md"
    assert bench.main(["--quick", "--max-load", "4", "--out", str(out)]) == 3
    assert not out.exists()
    assert "load average 50.00 exceeds --max-load 4" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--max-load", "-1"], "--max-load must be a non-negative number"),
        (["--repeats", "0"], "--repeats must be a positive int"),
        (["--threads", "1,0"], "--threads must be positive ints"),
        (["--sizes", "2000,x"], "--sizes must be positive ints"),
        (["--gpu", "numpy"], "--gpu must be 'none' or names from ('cupy',)"),
    ],
)
def test_bad_options_are_usage_errors(bench, argv, message, capsys):
    with pytest.raises(SystemExit) as raised:
        bench.main(argv)
    assert raised.value.code == 2
    assert message in capsys.readouterr().err


# ============================================================
# NUMERICAL HELPERS
# ============================================================


@given(
    serial=st.floats(0.0, 1.0),
    threads=st.lists(st.integers(1, 64), min_size=2, max_size=6, unique=True),
)
@example(serial=0.25, threads=[1, 2, 4, 8])
def test_amdahl_fit_recovers_the_serial_fraction(bench, serial, threads):
    # unique, so at least one count is above 1
    speedups = [1.0 / (serial + (1.0 - serial) / k) for k in threads]
    assert bench.amdahl_serial_fraction(threads, speedups) == pytest.approx(
        serial, abs=1e-9
    )


def test_amdahl_fit_exact_limits(bench):
    assert bench.amdahl_serial_fraction([1, 2, 4, 8], [1.0, 2.0, 4.0, 8.0]) == 0.0
    assert bench.amdahl_serial_fraction([1, 2, 4], [1.0, 1.0, 1.0]) == 1.0
    assert math.isnan(bench.amdahl_serial_fraction([1], [1.0]))


@pytest.mark.parametrize(
    ("threads", "speedups", "message"),
    [
        ([1, 2, 4], [1.0, 2.0], "3 thread counts but 2 speedups"),
        ([1, 2], [1.0, 0.0], "speedups must be positive and finite"),
        ([0, 2], [1.0, 2.0], "thread counts must be positive"),
    ],
)
def test_amdahl_fit_refuses_bad_input(bench, threads, speedups, message):
    with pytest.raises(ValidationError, match=re.escape(message)):
        bench.amdahl_serial_fraction(threads, speedups)


@pytest.mark.parametrize("target", [0, -3, True, 2.5])
def test_k_max_for_modes_refuses_a_target_below_one(bench, target):
    box = Box(lo=np.zeros(3), lengths=np.full(3, 2 * np.pi))
    with pytest.raises(ValidationError, match="target must be a positive int"):
        bench.k_max_for_modes(box, target)


@given(
    side=st.floats(5.0, 30.0),
    target=st.integers(1, 3000),
)
def test_k_max_for_modes_is_the_smallest_radius_holding_the_target(bench, side, target):
    box = Box(lo=np.zeros(3), lengths=np.full(3, side))
    k_max = bench.k_max_for_modes(box, target)
    count = reciprocal_shells(box, k_max, include_zero=False).modes.shape[0]
    assert count >= target
    # reciprocal_shells keeps |k| <= k_max (1 + slack); step below that
    smaller = k_max * (1.0 - 4.0 * K_MAX_RELATIVE_SLACK)
    if smaller >= 2 * np.pi / side:  # below the first shell no mode remains
        fewer = reciprocal_shells(box, smaller, include_zero=False).modes.shape[0]
        assert fewer < target


@pytest.mark.parametrize(
    ("target", "k_max"),
    [
        (1, 1.0),
        (3, 1.0),
        (4, math.sqrt(2.0)),
        (9, math.sqrt(2.0)),
        (10, math.sqrt(3.0)),
    ],
)
def test_k_max_for_modes_in_the_unit_lattice(bench, target, k_max):
    # side 2 pi: the modes are the integer vectors of the half space, 3 at
    # |k| = 1, 6 at sqrt(2), 4 at sqrt(3) (half of 6, 12 and 8)
    box = Box(lo=np.zeros(3), lengths=np.full(3, 2 * np.pi))
    assert bench.k_max_for_modes(box, target) == pytest.approx(k_max, rel=1e-12)


# ============================================================
# THE GPU ROWS
# ============================================================


@pytest.mark.parametrize(
    ("fake", "execution"),
    [
        (lambda: make_fake_cupy(), "GPU (cupy)"),
        (lambda: make_fake_cupy(device_count=0), "not run: no CUDA device"),
        (lambda: None, "not run: no CuPy"),  # None in sys.modules: import fails
    ],
)
def test_gpu_rows_run_on_a_device_and_say_why_not_otherwise(
    bench, monkeypatch, fake, execution
):
    monkeypatch.setitem(sys.modules, "cupy", fake())
    cases = bench.gpu_cases(bench.melt_frame(bench.QUICK_SIZE, bench.SEED), "cupy")
    assert [c.name for c in cases] == ["S(k)"] * 3 + ["S_Q(k)", "order tensor"]
    assert {c.execution for c in cases} == {execution}
    if execution.startswith("GPU"):
        result = cases[0].call()  # the stand-in device: results on the host
        assert result.provenance["backend"] == "cupy"


# ============================================================
# THE SYNTHETIC MELT
# ============================================================


@given(chains=st.integers(1, 40), seed=st.integers(0, 2**32 - 1))
@example(chains=100, seed=20261213)  # the N = 2000 frame of the tables
def test_melt_frame_holds_bonded_walks_at_the_melt_density(bench, chains, seed):
    n = chains * bench.CHAIN_LENGTH
    frame = bench.melt_frame(n, seed)
    assert frame.topology.n_beads == n
    assert n / np.prod(frame.box.lengths) == pytest.approx(bench.DENSITY, rel=1e-12)
    assert np.all(frame.positions >= frame.box.lo)
    assert np.all(frame.positions < frame.box.hi)
    first, last = frame.topology.pairs_at_separation(1)
    x = frame.unwrapped()
    bonds = np.linalg.norm(x[last] - x[first], axis=1)
    np.testing.assert_allclose(bonds, bench.BOND, rtol=1e-10)


def test_melt_frame_is_reproducible_from_its_seed(bench):
    a = bench.melt_frame(200, 7)
    b = bench.melt_frame(200, 7)
    np.testing.assert_array_equal(a.positions, b.positions)
    np.testing.assert_array_equal(a.images, b.images)
    assert not np.array_equal(a.positions, bench.melt_frame(200, 8).positions)
