"""Tests for the umbrella command ``polyequil`` (polyequil.cli, WP11).

``polyequil diagnose`` is checked against an independent oracle: each
replica's window mean of the observable, computed here frame by frame with
NumPy, then the mean and ``std(ddof=1) / sqrt(M)`` across replicas. The
oracle never calls TrajectoryEnsemble, so it is not the code under test.
"""

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import polyequil
from polyequil import cli
from polyequil.box import Box
from polyequil.indices import Estimate, density_index, orientational_index
from polyequil.io.hdf5 import TrajectoryWriter
from polyequil.observables.chain import msid, radius_of_gyration
from polyequil.observables.extrapolation import small_k_limit
from polyequil.observables.number_density import density
from polyequil.observables.structure import (
    orientational_structure_factor,
    structure_factor,
)
from polyequil.results import ObservableResult
from polyequil.topology import linear_chains
from polyequil.trajectory import Trajectory
from tests.conftest import (
    random_walk_frame,
    read_strict,
    strict_json,
    write_trajectory,
)

CHAINS = (5, 5, 5)
K_FIT = 1.0  # box 6 x 7 x 8: shells 2 pi / 8, 2 pi / 7 lie below it


def write_replica(
    path: Path,
    seed: int,
    temperature: float | None = 1.0,
    *,
    chains: tuple[int, ...] = CHAINS,
    n_frames: int = 4,
    first_step: int = 0,
) -> Path:
    """Write one small replica: 3 chains of 5 beads, frames at t = 0, ..., 0.3."""
    return write_trajectory(
        path,
        chain_lengths=chains,
        seed=seed,
        root_seed=seed,
        temperature=temperature,
        n_frames=n_frames,
        first_step=first_step,
    )


@pytest.fixture(scope="module")
def replicas(tmp_path_factory) -> tuple[Path, ...]:
    """Three independent replicas in one directory."""
    folder = tmp_path_factory.mktemp("replicas")
    return tuple(write_replica(folder / f"rep{r}.h5", 100 + r) for r in range(3))


def run(argv: list[str], capsys) -> tuple[int | str | None, str, str]:
    """Run ``polyequil`` in-process; return its exit code, stdout and stderr."""
    code: int | str | None = 0
    try:
        cli.main(argv)
    except SystemExit as stop:
        code = stop.code
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def diagnose_json(argv: list[str], capsys) -> dict[str, Any]:
    """Run ``polyequil diagnose ... --json -`` and parse its strict JSON."""
    code, out, err = run(["diagnose", *argv, "--json", "-"], capsys)
    assert code == 0, err
    record: dict[str, Any] = strict_json(out)
    return record


def oracle(paths, window, observable, component=(), **parameters):
    """Mean and standard error across replicas of per-replica window means."""
    per_replica = []
    for path in paths:
        trajectory = Trajectory(path)
        inside = (trajectory.times >= window[0] - 1e-9) & (
            trajectory.times <= window[1] + 1e-9
        )
        values = [
            np.asarray(observable(trajectory.frame(int(i)), **parameters).values)
            for i in np.flatnonzero(inside)
        ]
        per_replica.append(np.mean(values, axis=0)[component])
    samples = np.array(per_replica, dtype=float)
    if samples.size == 1:
        return float(samples[0]), None
    return float(samples.mean()), float(samples.std(ddof=1) / math.sqrt(samples.size))


def window_oracle(paths, window, **parameters):
    """S0 from small_k_limit on each replica's loaded window, across replicas."""
    per_replica = [
        float(
            small_k_limit(
                Trajectory(path).window(*window).load(),
                frame_observable=structure_factor,
                **parameters,
            ).values[0]
        )
        for path in paths
    ]
    samples = np.array(per_replica)
    return float(samples.mean()), float(samples.std(ddof=1) / math.sqrt(len(paths)))


# ============================================================
# EXAMPLE TESTS: the command and its subcommands
# ============================================================


def test_version_prints_the_package_version(capsys):
    code, out, _ = run(["--version"], capsys)
    assert code == 0
    assert out.strip() == f"polyequil {polyequil.__version__}"


def test_python_dash_m_polyequil_runs_the_command():
    """python -m polyequil failed with 'No module named polyequil.__main__'."""
    done = subprocess.run(
        [sys.executable, "-m", "polyequil", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == f"polyequil {polyequil.__version__}"


def test_no_subcommand_is_a_usage_error(capsys):
    code, _, err = run([], capsys)
    assert code == 2
    assert "diagnose" in err


@pytest.mark.parametrize("subcommand", ["info", "convert", "diagnose"])
def test_every_subcommand_answers_help_and_refuses_unknown_options(subcommand, capsys):
    """The console-script contract (docs/dev/style.md section 7), per subcommand."""
    code, out, _ = run([subcommand, "--help"], capsys)
    assert code == 0
    assert f"usage: polyequil {subcommand}" in out
    code, _, err = run([subcommand, "a", "b", "c", "--no-such-option"], capsys)
    assert code == 2
    assert "--no-such-option" in err


@pytest.mark.parametrize(
    "argv", [["-v", "info", "/nonexistent/x.h5"], ["info", "-vv", "/nonexistent/x.h5"]]
)
def test_verbose_is_taken_before_or_after_the_subcommand(argv, capsys):
    import logging

    logging.getLogger("polyequil").setLevel(logging.CRITICAL)
    code, _, err = run(argv, capsys)
    assert code == 2
    assert "unrecognized arguments" not in err
    expected = logging.INFO if argv[0] == "-v" else logging.DEBUG
    assert logging.getLogger("polyequil").level == expected


def test_help_lists_the_other_commands(capsys):
    code, out, _ = run(["--help"], capsys)
    assert code == 0
    assert "polyequil-kappa-t" in out
    assert "polyequil-kg" in out


# ============================================================
# EXAMPLE TESTS: info
# ============================================================


def test_info_summarises_a_file(replicas, capsys):
    code, out, _ = run(["info", str(replicas[0])], capsys)
    assert code == 0
    assert "3 chains of 5 beads (15 beads)" in out
    assert "4 frames" in out
    assert "6 x 7 x 8 sigma" in out
    assert "lj" in out


def test_info_json_is_strict_and_complete(replicas, capsys):
    code, out, _ = run(["info", *map(str, replicas[:2]), "--json"], capsys)
    assert code == 0
    records = strict_json(out)["files"]
    assert [Path(r["path"]).name for r in records] == ["rep0.h5", "rep1.h5"]
    first = records[0]
    assert first["frames"] == 4
    assert first["chains"] == {"count": 3, "lengths": {"5": 3}}
    assert first["beads"] == 15
    assert first["units"] == "lj"
    assert first["box_first"] == [6.0, 7.0, 8.0]
    assert first["box_last"] == [6.0, 7.0, 8.0]
    assert first["times"] == pytest.approx([0.0, 0.3])
    assert first["root_seed"] == 100


def test_info_on_the_reference_trajectories(ex_files, capsys):
    code, out, _ = run(["info", str(ex_files[0]), "--json"], capsys)
    assert code == 0
    (record,) = strict_json(out)["files"]
    assert record["frames"] == 70
    assert record["chains"] == {"count": 100, "lengths": {"20": 100}}
    assert record["schema"] == "kg_template-1"
    assert record["box_first"] == pytest.approx([13.3006] * 3, abs=1e-4)
    assert record["times"] == [0.0, 5000.0]


def test_info_refuses_a_missing_file_by_name(tmp_path, capsys):
    code, _, err = run(["info", str(tmp_path / "nothing.h5")], capsys)
    assert code == 2
    assert "nothing.h5" in err


# ============================================================
# EXAMPLE TESTS: convert
# ============================================================

DATA = """LAMMPS data file

2 atoms
1 bonds

0 10 xlo xhi
0 10 ylo yhi
0 10 zlo zhi

Atoms # bond

1 1 1 1.0 5.0 5.0
2 1 1 2.0 5.0 5.0

Bonds

1 1 1 2
"""

DUMP = """ITEM: TIMESTEP
100
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0 10
0 10
0 10
ITEM: ATOMS id x y z
1 1.0 5.0 5.0
2 2.5 5.0 5.0
"""


def lammps_inputs(folder: Path) -> tuple[Path, Path]:
    """Write a two-bead data file and a one-frame dump."""
    data, dump = folder / "c.data", folder / "c.dump"
    data.write_text(DATA)
    dump.write_text(DUMP)
    return data, dump


def test_convert_writes_what_convert_lammps_writes(tmp_path, capsys):
    data, dump = lammps_inputs(tmp_path)
    out = tmp_path / "c.h5"
    code, stdout, err = run(
        ["convert", str(data), str(dump), str(out), "--dt", "0.01"], capsys
    )
    assert code == 0, err
    frame = Trajectory(out).frame(0)
    assert (frame.time, frame.positions[:, 0].tolist()) == (1.0, [1.0, 2.5])
    assert "1 frame" in stdout


def test_convert_refuses_to_overwrite_unless_asked(tmp_path, capsys):
    data, dump = lammps_inputs(tmp_path)
    out = tmp_path / "c.h5"
    argv = ["convert", str(data), str(dump), str(out), "--dt", "0.01"]
    assert run(argv, capsys)[0] == 0
    code, _, err = run(argv, capsys)
    assert code == 2
    assert "c.h5" in err
    assert run([*argv, "--overwrite"], capsys)[0] == 0


def test_convert_without_dt_or_log_is_refused(tmp_path, capsys):
    data, dump = lammps_inputs(tmp_path)
    code, _, err = run(
        ["convert", str(data), str(dump), str(tmp_path / "c.h5")], capsys
    )
    assert code == 2
    assert "dt" in err


# ============================================================
# EXAMPLE TESTS: diagnose
# ============================================================


def test_diagnose_matches_the_observables_across_replicas(replicas, capsys):
    """Oracle: per-replica window means, then mean and standard error."""
    record = diagnose_json([*map(str, replicas), "--window", "0.1", "0.3"], capsys)
    (window,) = record["windows"]
    assert window["window"] == [0.1, 0.3]
    assert window["frames"] == [3, 3, 3]
    got = window["diagnostics"]
    w = (0.1, 0.3)
    expected = {
        "rg2": oracle(replicas, w, radius_of_gyration),
        "msid_end": oracle(replicas, w, msid, (0,), separations=[4]),
        "density": oracle(replicas, w, density),
        "s_q0": oracle(replicas, w, orientational_structure_factor, (0,), k_max=0.0),
    }
    for name, (value, error) in expected.items():
        assert got[name]["status"] == "ok", name
        assert got[name]["value"] == pytest.approx(value, rel=1e-12), name
        assert got[name]["standard_error"] == pytest.approx(
            error, rel=1e-9, abs=1e-15
        ), name
    assert got["msid_end"]["label"] == "<R^2(4)>"
    assert got["density"]["value"] == pytest.approx(15 / (6 * 7 * 8))


def test_diagnose_s0_matches_small_k_limit_on_each_window(replicas, capsys):
    record = diagnose_json(
        [*map(str, replicas), "--window", "0.1", "0.3", "--k-fit", str(K_FIT)], capsys
    )
    s0 = record["windows"][0]["diagnostics"]["s0"]
    value, error = window_oracle(replicas, (0.1, 0.3), k_fit=K_FIT)
    assert s0["status"] == "ok"
    assert s0["value"] == pytest.approx(value, rel=1e-12)
    assert s0["standard_error"] == pytest.approx(error, rel=1e-9)


def test_diagnose_indices_match_density_and_orientational_index(replicas, capsys):
    argv = [*map(str, replicas), "--window", "0.1", "0.3", "--k-fit", str(K_FIT)]
    argv += ["--kappa-t", "0.3", "0.01", "--chi", "0.2", "0.02"]
    got = diagnose_json(argv, capsys)["windows"][0]["diagnostics"]
    s0 = Estimate(got["s0"]["value"], got["s0"]["standard_error"])
    x_rho = density_index(
        s0,
        density=got["density"]["value"],
        temperature=1.0,
        kappa_t=Estimate(0.3, 0.01),
    )
    sq0 = Estimate(got["s_q0"]["value"], got["s_q0"]["standard_error"])
    x_q = orientational_index(sq0, temperature=1.0, chi=Estimate(0.2, 0.02))
    assert got["x_rho"]["value"] == pytest.approx(float(x_rho.value), rel=1e-12)
    assert got["x_rho"]["standard_error"] == pytest.approx(float(x_rho.error))
    assert got["x_q"]["value"] == pytest.approx(float(x_q.value), rel=1e-12)
    assert got["x_q"]["standard_error"] == pytest.approx(float(x_q.error))


def test_diagnose_skips_what_it_cannot_compute_and_says_why(replicas, capsys):
    got = diagnose_json(list(map(str, replicas)), capsys)["windows"][0]["diagnostics"]
    assert got["s0"]["status"].startswith("skipped: pass --k-fit")
    assert got["s0"]["value"] is None
    assert "--kappa-t" in got["x_rho"]["status"]
    assert "--chi" in got["x_q"]["status"]


def test_diagnose_default_window_is_the_later_half(replicas, capsys):
    record = diagnose_json(list(map(str, replicas)), capsys)
    (window,) = record["windows"]
    assert window["window"] == pytest.approx([0.15, 0.3])
    assert window["frames"] == [2, 2, 2]


def test_diagnose_several_windows_give_one_block_each(replicas, capsys):
    argv = [*map(str, replicas), "--window", "0", "0.1", "--window", "0.2", "0.3"]
    record = diagnose_json(argv, capsys)
    assert [w["window"] for w in record["windows"]] == [[0.0, 0.1], [0.2, 0.3]]
    rg2 = record["windows"][1]["diagnostics"]["rg2"]["value"]
    assert rg2 == pytest.approx(oracle(replicas, (0.2, 0.3), radius_of_gyration)[0])


def test_diagnose_one_file_reports_no_error_bar(replicas, capsys):
    """Hard rule 2: frames of one trajectory are not independent samples."""
    record = diagnose_json(
        [str(replicas[0]), "--kappa-t", "0.3", "0.01", "--k-fit", str(K_FIT)], capsys
    )
    got = record["windows"][0]["diagnostics"]
    assert got["rg2"]["standard_error"] is None
    assert got["rg2"]["value"] == pytest.approx(
        oracle(replicas[:1], (0.15, 0.3), radius_of_gyration)[0]
    )
    assert got["x_rho"]["value"] is None
    assert "one replica" in got["x_rho"]["status"]
    assert any("one replica" in note for note in record["notes"])
    code, out, _ = run(["diagnose", str(replicas[0])], capsys)
    assert code == 0
    assert "one replica" in out
    assert "n/a" in out


def test_diagnose_reads_a_directory_of_replicas(replicas, capsys):
    record = diagnose_json([str(replicas[0].parent)], capsys)
    assert [Path(p).name for p in record["files"]] == ["rep0.h5", "rep1.h5", "rep2.h5"]
    assert record["replica_count"] == 3


def test_diagnose_table_names_every_diagnostic(replicas, capsys):
    code, out, err = run(["diagnose", *map(str, replicas), "--k-fit", "1"], capsys)
    assert code == 0, err
    for label in ("R_g^2", "<R^2(4)>", "rho", "S_Q(0)", "S0", "X_rho", "X_Q"):
        assert label in out
    assert "3 replicas" in out
    assert "sigma^2" in out


def test_diagnose_writes_a_strict_json_file(replicas, tmp_path, capsys):
    out = tmp_path / "diagnose.json"
    code, _, err = run(["diagnose", *map(str, replicas), "--json", str(out)], capsys)
    assert code == 0, err
    record = read_strict(out)
    assert record["replica_count"] == 3
    assert record["version"] == polyequil.__version__


def test_diagnose_in_worker_processes_equals_serial(replicas, capsys):
    serial = diagnose_json(list(map(str, replicas)), capsys)
    parallel = diagnose_json([*map(str, replicas), "--jobs", "2"], capsys)
    assert serial["windows"] == parallel["windows"]


def test_diagnose_on_the_reference_trajectories(ex_files, capsys):
    argv = [*map(str, ex_files), "--window", "4000", "5000", "--k-fit", "1.5"]
    got = diagnose_json(argv, capsys)["windows"][0]["diagnostics"]
    assert got["density"]["value"] == pytest.approx(0.85, rel=1e-4)
    # trajectories/ex/README.md: <R^2(19)>/19 plateaus near 1.52
    assert got["msid_end"]["value"] / 19 == pytest.approx(1.52, abs=0.1)
    assert 0 < got["s0"]["value"] < 1
    assert got["s0"]["standard_error"] > 0


# ============================================================
# ERROR CONTRACT
# ============================================================


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--window", "7", "9"], "no frames in [7, 9]"),
        (["--window", "0.3", "0.1"], "window"),
        (["--k-fit", "0.5"], "--k-fit"),
        (["--k-fit", "nan"], "--k-fit"),
        (["--kappa-t", "0.3", "-1", "--k-fit", "1"], "kappa"),
        (["--chi", "0", "0.1"], "chi"),
        (["--segment-bonds", "5"], "segment"),
        (["--jobs", "0"], "--jobs"),
        (["--k-fit", "0.8"], "--k-fit"),  # between the first and second shell
        (["--temperature", "-5"], "--temperature"),  # checked without an index
        (["--json", "/nonexistent/dir/out.json"], "does not exist"),
    ],
)
def test_diagnose_refuses_bad_options_with_a_message(replicas, extra, message, capsys):
    code, _, err = run(["diagnose", *map(str, replicas), *extra], capsys)
    assert code == 2
    assert message in err


def test_regression_runtime_failures_exit_1_without_the_usage(replicas, capsys):
    """Options accepted, evaluation failed: exit 1 and ``prog: message``."""
    code, out, err = run(["diagnose", *map(str, replicas), "--k-fit", "1e9"], capsys)
    assert code == 1
    assert err.startswith("polyequil diagnose: ")
    assert "usage:" not in err
    assert out == ""


def test_convert_failure_after_its_checks_exits_1(tmp_path, capsys):
    data, dump = lammps_inputs(tmp_path)
    dump.write_text("ITEM: TIMESTEP\nnot a number\n")
    argv = ["convert", str(data), str(dump), str(tmp_path / "c.h5"), "--dt", "0.01"]
    code, _, err = run(argv, capsys)
    assert code == 1
    assert err.startswith("polyequil convert: ")
    assert "usage:" not in err


def test_diagnose_needs_a_temperature_for_the_indices(tmp_path, capsys):
    paths = [write_replica(tmp_path / f"r{r}.h5", r, None) for r in range(2)]
    argv = ["diagnose", *map(str, paths), "--chi", "0.2", "0.02"]
    code, _, err = run(argv, capsys)
    assert code == 2
    assert "--temperature" in err
    code, _, err = run([*argv, "--temperature", "1.0"], capsys)
    assert code == 0, err


def test_diagnose_refuses_an_empty_directory(tmp_path, capsys):
    code, _, err = run(["diagnose", str(tmp_path)], capsys)
    assert code == 2
    assert "no *.h5" in err


def test_diagnose_refuses_replicas_of_different_systems(replicas, tmp_path, capsys):
    other = tmp_path / "other.h5"
    topology = linear_chains([4, 4])
    box = Box(lo=np.zeros(3), lengths=np.full(3, 6.0))
    with TrajectoryWriter(other, topology, {"root_seed": 7}) as writer:
        writer.append(random_walk_frame(topology, box, np.random.default_rng(0)))
    code, _, err = run(["diagnose", str(replicas[0]), str(other)], capsys)
    assert code == 2
    assert "topolog" in err


# ============================================================
# PROPERTY TESTS
# ============================================================


@settings(max_examples=6)
@given(order=st.permutations(range(3)))
@example(order=[2, 1, 0])
def test_diagnose_does_not_depend_on_the_order_of_the_files(replicas, order):
    """Replicas are exchangeable: their order changes only the file list."""
    import contextlib
    import io

    def record_for(paths):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["diagnose", *map(str, paths), "--k-fit", "1", "--json", "-"])
        return json.loads(out.getvalue())

    reference = record_for(replicas)
    permuted = record_for([replicas[i] for i in order])
    assert permuted["files"] == [str(replicas[i]) for i in order]
    for name, entry in reference["windows"][0]["diagnostics"].items():
        other = permuted["windows"][0]["diagnostics"][name]
        assert other["status"] == entry["status"]
        if entry["value"] is not None:
            assert other["value"] == pytest.approx(entry["value"], rel=1e-12)
            assert other["standard_error"] == pytest.approx(
                entry["standard_error"], rel=1e-9
            )


# ============================================================
# EXAMPLE TESTS: behaviours pinned against the review's mutants
# ============================================================


def row_of(table: str, label: str) -> list[str]:
    """The whitespace-split row of the table that starts with ``label``."""
    (line,) = [x for x in table.splitlines() if x.split()[:1] == [label]]
    return line.split()


def test_table_shows_the_json_value_and_error_to_two_digits(replicas, capsys):
    argv = [*map(str, replicas), "--window", "0.1", "0.3"]
    entry = diagnose_json(argv, capsys)["windows"][0]["diagnostics"]["rg2"]
    code, out, _ = run(["diagnose", *argv], capsys)
    assert code == 0
    _, value, error, dof, *_ = row_of(out, "R_g^2")
    assert float(error) == float(f"{entry['standard_error']:.2g}")
    decimals = len(value.split(".")[1]) if "." in value else 0
    assert abs(float(value) - entry["value"]) <= 0.5 * 10.0**-decimals
    assert int(dof) == 2
    assert entry["degrees_of_freedom"] == 2


def test_unequal_chains_use_the_shortest_for_the_end_to_end_msid(tmp_path, capsys):
    paths = [
        write_replica(tmp_path / f"r{r}.h5", r, chains=(4, 6, 6)) for r in range(2)
    ]
    got = diagnose_json([*map(str, paths), "--window", "0", "0.3"], capsys)
    entry = got["windows"][0]["diagnostics"]["msid_end"]
    assert entry["label"] == "<R^2(3)>"
    value, error = oracle(paths, (0.0, 0.3), msid, (0,), separations=[3])
    assert entry["value"] == pytest.approx(value, rel=1e-12)
    assert entry["standard_error"] == pytest.approx(error, rel=1e-9)


def test_default_window_is_the_later_half_of_the_common_range(tmp_path, capsys):
    """Replica 0 runs t = 0.1 to 0.6, replica 1 t = 0 to 0.3: common [0.1, 0.3]."""
    late = write_replica(tmp_path / "late.h5", 1, n_frames=6, first_step=10)
    early = write_replica(tmp_path / "early.h5", 2)
    record = diagnose_json([str(late), str(early)], capsys)
    assert record["windows"][0]["window"] == pytest.approx([0.2, 0.3])


@pytest.mark.parametrize("source", ["option", "file"])
def test_indices_use_the_temperature_given(tmp_path, source, capsys):
    attribute = 1.0 if source == "option" else 2.0
    paths = [write_replica(tmp_path / f"r{r}.h5", r, attribute) for r in range(3)]
    argv = [*map(str, paths), "--k-fit", str(K_FIT), "--kappa-t", "0.3", "0.01"]
    argv += ["--chi", "0.2", "0.02"]
    if source == "option":
        argv += ["--temperature", "2.0"]
    record = diagnose_json(argv, capsys)
    assert record["temperature"] == 2.0
    got = record["windows"][0]["diagnostics"]
    s0 = Estimate(got["s0"]["value"], got["s0"]["standard_error"])
    x_rho = density_index(
        s0,
        density=got["density"]["value"],
        temperature=2.0,
        kappa_t=Estimate(0.3, 0.01),
    )
    sq0 = Estimate(got["s_q0"]["value"], got["s_q0"]["standard_error"])
    x_q = orientational_index(sq0, temperature=2.0, chi=Estimate(0.2, 0.02))
    assert got["x_rho"]["value"] == pytest.approx(float(x_rho.value), rel=1e-12)
    assert got["x_q"]["value"] == pytest.approx(float(x_q.value), rel=1e-12)
    code, out, _ = run(["diagnose", *argv], capsys)
    assert code == 0
    expected = "--temperature" if source == "option" else "file attribute"
    assert f"T = 2 ({expected}); kappa_T = 0.3 +/- 0.01; chi = 0.2 +/- 0.02" in out


def test_segment_bonds_reach_s_q0(replicas, capsys):
    argv = [*map(str, replicas), "--window", "0.1", "0.3", "--segment-bonds", "2"]
    entry = diagnose_json(argv, capsys)["windows"][0]["diagnostics"]["s_q0"]
    value, error = oracle(
        replicas, (0.1, 0.3), orientational_structure_factor, (0,),
        k_max=0.0, segment_bonds=2,
    )  # fmt: skip
    assert entry["value"] == pytest.approx(value, rel=1e-12)
    assert entry["standard_error"] == pytest.approx(error, rel=1e-9)


def test_a_non_finite_value_is_written_as_null_in_strict_json(
    replicas, tmp_path, monkeypatch, capsys
):
    def broken(configuration, *, threads=1):
        return ObservableResult(values=np.array(np.nan))

    monkeypatch.setattr(cli, "radius_of_gyration", broken)
    out = tmp_path / "d.json"
    code, _, err = run(["diagnose", *map(str, replicas), "--json", str(out)], capsys)
    assert code == 0, err
    entry = read_strict(out)["windows"][0]["diagnostics"]["rg2"]
    assert entry["value"] is None
    assert entry["status"].startswith("not finite")


def test_indices_carry_their_caveats(replicas, capsys):
    argv = [*map(str, replicas), "--k-fit", str(K_FIT), "--kappa-t", "0.3", "0.01"]
    argv += ["--chi", "0.2", "0.02"]
    record = diagnose_json(argv, capsys)
    notes = " ".join(record["notes"])
    assert "necessary for equilibrium, not sufficient" in notes
    assert "M = 3 replicas" in notes
    assert "2 degree(s) of freedom" in notes
    assert "4.3 standard errors" in notes  # t(0.975, 2)
    assert "uncentred S_Q(0)" in notes
    got = record["windows"][0]["diagnostics"]
    assert got["x_q"]["estimator"] == got["s_q0"]["estimator"]
    assert got["x_q"]["estimator"] == "direct k = 0, uncentred"
    assert got["x_rho"]["estimator"] == "S0 + a k^2 fit up to k_fit"
    code, out, _ = run(["diagnose", *argv], capsys)
    assert code == 0
    assert "not sufficient" in out


def test_without_an_index_there_is_no_index_caveat(replicas, capsys):
    notes = " ".join(diagnose_json(list(map(str, replicas)), capsys)["notes"])
    assert "not sufficient" not in notes
    assert "one window" in notes


def test_json_takes_an_optional_path_in_both_subcommands(replicas, tmp_path, capsys):
    out = tmp_path / "info.json"
    code, stdout, _ = run(["info", str(replicas[0]), "--json", str(out)], capsys)
    assert code == 0
    assert stdout == ""
    assert read_strict(out)["files"][0]["frames"] == 4
    code, stdout, _ = run(["diagnose", str(replicas[0]), "--json"], capsys)
    assert code == 0
    assert strict_json(stdout)["replica_count"] == 1


def test_info_reports_a_changing_box(tmp_path, capsys):
    topology = linear_chains([3])
    path = tmp_path / "npt.h5"
    with TrajectoryWriter(path, topology) as writer:
        for k, side in enumerate((6.0, 6.5)):
            box = Box(lo=np.zeros(3), lengths=np.full(3, side))
            rng = np.random.default_rng(k)
            writer.append(random_walk_frame(topology, box, rng, step=10 * k))
    code, out, _ = run(["info", str(path), "--json"], capsys)
    (record,) = strict_json(out)["files"]
    assert record["box_last"] == [6.5, 6.5, 6.5]
    code, out, _ = run(["info", str(path)], capsys)
    assert code == 0
    assert "(first frame; it changes)" in out


@pytest.mark.parametrize("kind", ["directory", "text"])
def test_info_names_a_path_that_is_not_a_trajectory(tmp_path, kind, capsys):
    path = tmp_path / "notes.txt"
    if kind == "directory":
        path = tmp_path
    else:
        path.write_text("hello")
    code, _, err = run(["info", str(path)], capsys)
    assert code == 2
    assert str(path) in err


def test_verbose_shows_info_lines_for_diagnose(replicas, capsys):
    code, _, err = run(["diagnose", *map(str, replicas), "-v"], capsys)
    assert code == 0
    assert "INFO polyequil.cli: rg2 on 1 window(s) of 3 replica(s)" in err
