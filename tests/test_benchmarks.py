"""The benchmark harness in benchmarks/ runs at a tiny size and emits a table.

Timings are noise at this size, so nothing here asserts a time beyond its
being a positive number; the recorded table lives in docs/benchmarks.md.
"""

import importlib.util
import math
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.box import Box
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


@pytest.fixture(scope="module")
def bench() -> ModuleType:
    """Import ``benchmarks/bench_kernels.py`` without running its main()."""
    spec = importlib.util.spec_from_file_location(
        "bench_kernels", BENCHMARKS / "bench_kernels.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_kernels"] = module  # dataclasses resolve the module
    spec.loader.exec_module(module)
    return module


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


def test_quick_run_emits_a_well_formed_table_and_profile(bench, tmp_path, capsys):
    out = tmp_path / "bench.md"
    argv = ["--quick", "--max-load", "inf", "--profile", "--workers", "2"]
    argv += ["--threads", "1,2", "--out", str(out)]
    assert bench.main(argv) == 0
    text = out.read_text()
    assert text == capsys.readouterr().out  # the same table on stdout
    machine = dict(row[:2] for row in table_rows(text, ["machine", "value"]))
    for key in (
        "CPU",
        "cores",
        "Python",
        "NumPy",
        "numba",
        "polyequil",
        "load average at start",
        "load average at end",
    ):
        assert machine[key], key
    rows = table_rows(text, COLUMNS)
    names = {row[0] for row in rows}
    for name in (
        "g(r)",
        "S(k)",
        "S_Q(k)",
        "order tensor",
        "R_g^2",
        "MSID",
        "P(q)",
        "orient field, Python",
        "orient field, C++ (ctypes)",
        "ensemble g(r)",
        "ensemble R_g^2",
    ):
        assert name in names, name
    for row in rows:
        assert len(row) == len(COLUMNS), row
        if row[3].startswith("not run"):
            assert row[4:] == ["-", "-", "-"]
            continue
        assert int(row[1]) > 0
        assert float(row[4]) > 0.0
        assert float(row[5]) > 0.0
        assert int(row[6]) >= 1
    gpu = [row[3] for row in rows if row[0] == "S(k)" and row[3] != "1 thread"]
    assert len(gpu) == 3  # one per N_q, on the GPU or marked not run
    assert all(e == "GPU (cupy)" or e.startswith("not run: no ") for e in gpu)
    executions = {row[3] for row in rows if row[0] == "ensemble g(r)"}
    assert any(e.startswith("serial") for e in executions)
    assert executions == {
        "serial",
        "inner, 2 threads",
        "outer, 2 workers",
        "outer, 1 worker x 2 threads",
    }
    scaling = table_rows(text, SCALING)
    assert [row[0] for row in scaling] == ["g(r)", "g(r)"]
    for row in scaling:
        assert row[3] == "1, 2"
        assert 0.0 <= float(row[6]) <= 1.0
    profile = text[text.index("```text") :]  # the cProfile block comes last
    assert "polyequil diagnose of 2 replicas" in profile
    assert "Ordered by: internal time" in profile
    assert "tottime" in profile


# ============================================================
# THE LOAD GUARD
# ============================================================


def test_refuses_to_record_on_a_loaded_machine(bench, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bench.os, "getloadavg", lambda: (50.0, 40.0, 30.0))
    out = tmp_path / "bench.md"
    assert bench.main(["--quick", "--max-load", "4", "--out", str(out)]) == 3
    assert not out.exists()
    assert "load average 50.00 exceeds --max-load 4" in capsys.readouterr().err


def test_allow_loaded_records_with_a_loud_flag(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(bench.os, "getloadavg", lambda: (50.0, 40.0, 30.0))
    out = tmp_path / "bench.md"
    argv = ["--quick", "--max-load", "4", "--allow-loaded", "--out", str(out)]
    assert bench.main(argv) == 0
    assert "**WARNING: loaded machine**" in out.read_text()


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
