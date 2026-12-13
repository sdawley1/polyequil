"""The branched artifact runs of WP8 (polyequil.artifact_response.driver).

Run sets are made in code (tests.conftest.make_run_set, whose finished
productions hold a small final.data) and LAMMPS is replaced by a stand-in
that writes what relax.in would leave. The test marked ``lammps`` runs a
tiny Kremer-Grest set end to end and needs ``lmp`` on PATH.
"""

import ast
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil._run import output_lock, response_seed, reuse_mismatch
from polyequil.artifact_response import analysis, driver
from polyequil.artifact_response.analysis import analyse
from polyequil.artifacts import align, stiffen
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import (
    ARTIFACT_BOND_BOUND,
    ARTIFACT_CAP_SPEED,
    ARTIFACT_CAPPED_TIME,
    ARTIFACT_DEFAULT_AMPLITUDES,
    ARTIFACT_END_Z,
    ARTIFACT_FREE_TIME,
    ARTIFACT_RELAXATION,
    ARTIFACT_SHORT_SEPARATION,
)
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import EnsembleError, FormatError, PolyequilError, ValidationError
from polyequil.io.lammps import read_data, read_log
from polyequil.melts import runset
from polyequil.melts.cell.affine import stretch_factors
from polyequil.melts.cell.build_melt import write_data
from polyequil.topology import linear_chains
from polyequil.trajectory import Trajectory
from tests.conftest import (
    FAKE_DUMP_FRAME,
    SET_BOX,
    STAGES,
    _final_cell,
    make_run_set,
    passed_variables,
)
from tests.strategies import equal_chain_frames

HERE = Path(driver.__file__).resolve().parent
LEVELS = ["--align-amplitudes", "0.05", "--stiffen-amplitudes", "0.1"]
SHORT = ["--production", "3", "--fast-every", "0.5", "--fast-until", "1"]
SHORT += ["--slow-every", "1"]
BRANCHES = ["zero0", "zero1", "align+0.0500", "stiffen+0.1000"]

# Stands in for LAMMPS under relax.in: records its variables (and its call in
# $FAKE_CALLS), fails where $FAKE_FAIL names a part of its directory, is
# killed half way (half a log and a dump, status 1) where $FAKE_KILL does,
# and otherwise writes the log, the dump and the final files a run leaves,
# the frames all equal to initial.data, then exits with $FAKE_EXIT (default
# 0). $FAKE_FENE names a stage that logs one FENE warning, in the runs whose
# directory contains $FAKE_FENE_IN (default: all); the capped stage logs a
# peak temperature of 1.25 and a lowest of 0.5, the free stage ends at the
# mean T 0.84 and P 5.1 / 3 + 10 / 3. Where $FAKE_LONG_BOND names a part of
# its directory, the first bond of every frame is 1.35 sigma.
# $FAKE_JITTER (sigma) moves every bead of every frame and the production
# pressure by Gaussian noise from the run's velocity seed, so that branches
# differ, as the paired scores of the analysis need.
FAKE_LAMMPS = (
    """#!{python}
import os, sys
from pathlib import Path
import numpy as np
from polyequil.io.lammps import read_data
"""
    + FAKE_DUMP_FRAME
    + """args = sys.argv[1:]
if "-h" in args:
    sys.exit(0)
v = {{args[i + 1]: args[i + 2] for i, w in enumerate(args) if w == "-var"}}
Path("variables.txt").write_text(repr(v))
if os.environ.get("FAKE_CALLS"):
    with open(os.environ["FAKE_CALLS"], "a") as calls:
        calls.write(str(Path.cwd()) + "\\n")
if os.environ.get("FAKE_FAIL") and os.environ["FAKE_FAIL"] in str(Path.cwd()):
    sys.exit(1)
if os.environ.get("FAKE_KILL") and os.environ["FAKE_KILL"] in str(Path.cwd()):
    Path("log.lammps").write_text("polyequil-artifacts: capped stage\\n"
                                  "Step Time Temp Press\\n0 0 1.0 5.0\\n")
    Path("traj.lammpstrj").write_text("ITEM: TIMESTEP\\n0\\nITEM: NUMBER OF")
    sys.exit(1)
fene = os.environ.get("FAKE_FENE", "")
if os.environ.get("FAKE_FENE_IN", "") not in str(Path.cwd()):
    fene = ""
data = read_data(v["datafile"])
pos, img = data.positions.copy(), data.images.copy()
if os.environ.get("FAKE_LONG_BOND") and os.environ["FAKE_LONG_BOND"] in str(Path.cwd()):
    # bead 1 moves along its bond from bead 0 until the bond is 1.35 sigma
    x = pos + img * data.box.lengths
    bond = x[1] - x[0]
    moved = x[0] + bond * 1.35 / (bond @ bond) ** 0.5
    img[1] = (moved - data.box.lo) // data.box.lengths
    pos[1] = moved - img[1] * data.box.lengths
n, dt = data.topology.n_beads, float(v["dt"])
nprod, every = int(v["nprod"]), int(v["thermoevery"])
warn = "WARNING: FENE bond too long: 3 1 2 1.43 (src/MOLECULE/bond_fene.cpp:89)"
log = []
for stage, peak in (("capped stage", 1.25), ("free stage", 1.02)):
    log += ["polyequil-artifacts: " + stage]
    log += ["Step Time Temp Press PotEng E_bond E_angle"]
    log += ["0 0 1.0 5.0 1 1 1", "5 0.05 0.5 5.0 1 1 1"]
    log += [f"10 0.1 {{peak}} 5.1 1 1 1"]
    log += [warn] * (fene == stage) + ["Loop time of 1 on 1 procs"]
log += ["polyequil-artifacts: production", "Step Time Temp Press Pxx Pyy Pzz "
        "Pxy Pxz Pyz PotEng KinEng E_bond E_angle Density"]
jitter = float(os.environ.get("FAKE_JITTER", "0"))
rng = np.random.default_rng(int(v["vseed"]))
for step in range(0, nprod + 1, every):
    press = 5.0 + jitter * rng.normal()
    log.append(f"{{step}} {{step * dt}} 1.0 {{press!r}} 5 5 5 0 0 0 1 1.5 1 1 0.85")
log += [warn] * (fene == "production")
log += ["Loop time of 1 on 1 procs", "Total wall time: 0:00:00", ""]
Path("log.lammps").write_text("\\n".join(log))
fast = min(int(v["fastuntil"]), nprod)
steps = sorted(set(range(0, fast + 1, int(v["dumpevery"])))
               | set(range(0, nprod + 1, int(v["slowevery"]))))
lo = data.box.lo
unwrapped = pos + img * data.box.lengths
positions, images = pos, img
with open("traj.lammpstrj", "w") as dump:
    for step in steps:
        if jitter:
            moved = unwrapped + jitter * rng.normal(size=unwrapped.shape)
            images = np.floor((moved - lo) / data.box.lengths)
            positions = moved - images * data.box.lengths
        dump.write(dump_frame(data, step, positions, images))
Path("final.data").write_text(Path(v["datafile"]).read_text())
Path("final.restart").write_text("restart")
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
"""
)


def fake_set(tmp_path, replicas=4, **options):
    """A made run set (Kremer-Grest unless ``options`` say otherwise) and a
    stand-in for LAMMPS."""
    set_dir = make_run_set(tmp_path / "set", replicas=range(replicas), **options)
    fake = tmp_path / "fake_lammps"
    fake.write_text(FAKE_LAMMPS.format(python=sys.executable))
    fake.chmod(0o755)
    return set_dir, fake


def run(set_dir, fake, *arguments, env=None):
    """Run the command on a set with short options; return the finished process."""
    command = [sys.executable, "-m", "polyequil.artifact_response.driver"]
    command += [str(set_dir), "--lammps", str(fake), *LEVELS, *SHORT, *arguments]
    done = subprocess.run(command, capture_output=True, text=True, env=env)
    return done


def manifest(out):
    return json.loads((out / "artifacts.json").read_text())


def env_with(**values):
    import os

    return {**os.environ, **values}


# ============================================================
# layout and manifest
# ============================================================


def test_command_writes_the_layout_and_the_manifest(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    done = run(set_dir, fake)
    assert done.returncode == 0, done.stderr
    out = set_dir / "artifacts"
    record = manifest(out)
    assert record["schema"] == 1
    assert record["set"] == str(set_dir.resolve())
    assert (record["model"], record["temperature"], record["timestep"]) == (
        "kg", 1.0, 0.01,
    )  # fmt: skip
    parents = ["rep000", "rep001", "rep002", "rep003"]
    assert record["parents"] == parents
    assert (record["chain_length"], record["n_chains"]) == (6, 3)
    assert record["segment_bonds"] == 1
    assert [b["name"] for b in record["branches"]] == BRANCHES
    assert [b["role"] for b in record["branches"]] == [
        "reference", "control", "level", "level",
    ]  # fmt: skip
    assert record["branches"][2] == {
        "name": "align+0.0500", "operator": "align", "amplitude": 0.05,
        "role": "level",
    }  # fmt: skip
    for name in BRANCHES:
        assert record["trajectories"][name] == [f"{name}/{p}/traj.h5" for p in parents]
        assert record["logs"][name] == [f"{name}/{p}/log.lammps" for p in parents]
        for p in parents:
            for file in ("initial.data", "seeds.json", "log.lammps", "traj.h5",
                         "final.data", "final.restart"):  # fmt: skip
                assert (out / name / p / file).exists()
        relax = record["relaxation"][name]
        assert relax["peak_temperature"] == 1.25 and relax["fene_warnings"] == 0
    assert set(record["retained"]) == {"align+0.0500", "stiffen+0.1000"}
    assert set(record["retained"]["align+0.0500"]) == {"chain", "bond"}
    assert set(record["retained"]["stiffen+0.1000"]) == {"angle", "chain"}
    for scales in record["retained"].values():
        for entry in scales.values():
            for when in ("t0", "final"):
                value, error = entry[when]
                assert math.isfinite(value) and math.isfinite(error)
    # the fake's frames are the start frames: lambda_eff is the operator's own
    assert record["retained"]["stiffen+0.1000"]["angle"]["t0"][0] == pytest.approx(
        0.1, abs=1e-6
    )
    assert record["retained"]["align+0.0500"]["chain"]["final"][0] == pytest.approx(
        0.05, abs=1e-6
    )
    json.loads((out / "artifacts.json").read_text(), parse_constant=pytest.fail)


def test_trajectories_keep_the_parent_root_seed_and_one_time_grid(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake).returncode == 0
    out = set_dir / "artifacts"
    grids = set()
    for name in BRANCHES:
        for number in range(4):
            trajectory = Trajectory(out / name / f"rep{number:03d}" / "traj.h5")
            assert trajectory.attrs["root_seed"] == 1000 + number
            grids.add(tuple(trajectory.times.tolist()))
    assert grids == {(0.0, 0.5, 1.0, 2.0, 3.0)}
    # two branches of one parent are never taken for independent replicas
    with pytest.raises(ValidationError, match="root_seed"):
        TrajectoryEnsemble(
            [out / "zero0" / "rep001" / "traj.h5", out / "zero1" / "rep001" / "traj.h5"]
        )
    TrajectoryEnsemble([out / "zero0" / f"rep{n:03d}" / "traj.h5" for n in range(4)])


def test_relax_in_runs_the_production_thermo_and_thermostat():
    relax = (HERE / "relax.in").read_text()
    production = (STAGES / "production.in").read_text()
    thermo = [ln for ln in production.splitlines() if ln.startswith("thermo_style")]
    assert thermo[0] in relax.splitlines()
    assert (
        "fix         thermostat all langevin ${temp} ${temp} ${tdamp} ${lseed} zero yes"
    ) in relax
    assert (
        "dump        traj all custom 1 traj.lammpstrj id mol type x y z ix iy iz"
        in (relax)
    )
    # final.restart is the last file written: it marks a finished run
    assert relax.rstrip().splitlines()[-1] == "write_restart final.restart"


def test_every_lammps_variable_of_relax_in_is_passed(tmp_path):
    set_dir, fake = fake_set(tmp_path, model="grest", temperatures=[0.5])
    assert run(set_dir, fake).returncode == 0
    used = set(re.findall(r"\$\{(\w+)\}", (HERE / "relax.in").read_text()))
    used -= {"fastend"}
    for variables in passed_variables(set_dir / "artifacts" / "T0.5").values():
        assert used <= set(variables)
        assert variables["temp"] == "0.5" and variables["dt"] == "0.005"
        # the default speed cap, in sigma per step at this timestep
        assert float(variables["cap"]) == pytest.approx(ARTIFACT_CAP_SPEED * 0.005)
        assert Path(variables["tables"]).name == "tables"


# ============================================================
# branches, seeds, operators
# ============================================================


def test_the_two_zero_branches_start_alike_with_their_own_seeds(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake).returncode == 0
    out = set_dir / "artifacts"
    for number in range(4):
        parent = f"rep{number:03d}"
        first, second = out / "zero0" / parent, out / "zero1" / parent
        assert (first / "initial.data").read_bytes() == (
            second / "initial.data"
        ).read_bytes()
        a = json.loads((first / "seeds.json").read_text())
        b = json.loads((second / "seeds.json").read_text())
        assert a["velocity_seed"] != b["velocity_seed"]
        assert a["langevin_seed"] != b["langevin_seed"]
        final = set_dir / parent / "final.data"
        assert a["parent"] == str(final.resolve())
        assert a["parent_sha256"] == hashlib.sha256(final.read_bytes()).hexdigest()
        assert a["displacement"] == {"rms": 0.0, "max": 0.0}
        assert a["before"]["box_lengths"] == [SET_BOX] * 3


def test_seeds_follow_replica_operator_level_control_and_kind(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake, "--root-seed", "7").returncode == 0
    variables = passed_variables(set_dir / "artifacts")
    keys = {"zero0": (0, 0, 0), "zero1": (0, 0, 1), "align+0.0500": (1, 500, 0),
            "stiffen+0.1000": (2, 1000, 0)}  # fmt: skip
    for path, v in variables.items():
        name, parent = path.split("/")
        number = int(parent[3:])
        code, level, ordinal = keys[name]
        key = (number, code, level, ordinal)
        assert int(v["vseed"]) == response_seed(7, (*key, 0))
        assert int(v["lseed"]) == response_seed(7, (*key, 1))
    seeds = [int(v[s]) for v in variables.values() for s in ("vseed", "lseed")]
    assert len(set(seeds)) == len(seeds)


@settings(max_examples=20, deadline=None)
@given(st.lists(st.integers(1, 2000), min_size=1, max_size=4, unique=True))
def test_a_branch_seed_does_not_depend_on_the_other_levels(levels):
    amplitudes = [level / 1e4 for level in levels]
    for k, amplitude in enumerate(amplitudes):
        seeds = driver.branch_seeds(3, 5, "align", amplitude, 0, None)
        alone = driver.branch_seeds(3, 5, "align", amplitudes[k], 0, None)
        assert (
            seeds
            == alone
            == (
                response_seed(3, (5, 1, levels[k], 0, 0)),
                response_seed(3, (5, 1, levels[k], 0, 1)),
            )
        )


def test_the_aligned_box_is_the_parent_box_times_f(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake, "--align-amplitudes", "0.2").returncode == 0
    data = read_data(set_dir / "artifacts" / "align+0.2000" / "rep001" / "initial.data")
    expected = stretch_factors(0.2) * SET_BOX
    assert np.array_equal(data.box.lengths, expected)
    assert np.array_equal(data.box.lo, np.zeros(3))
    stiff = read_data(
        set_dir / "artifacts" / "stiffen+0.1000" / "rep001" / "initial.data"
    )
    assert np.array_equal(stiff.box.lengths, np.full(3, SET_BOX))


def test_default_amplitudes_are_the_conventions(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    command = [sys.executable, "-m", "polyequil.artifact_response.driver"]
    command += [str(set_dir), "--lammps", str(fake), *SHORT]
    assert subprocess.run(command, capture_output=True).returncode == 0
    names = [b["name"] for b in manifest(set_dir / "artifacts")["branches"]]
    expected = [f"{op}{a:+.4f}" for op, levels in ARTIFACT_DEFAULT_AMPLITUDES.items()
                for a in levels]  # fmt: skip
    assert names == ["zero0", "zero1", *expected]


# ----- apply_operator, largest_admissible -----


def rod(bond=1.0):
    """Two beads ``bond`` apart along z, in a box of 4."""
    return ChainConfiguration(
        Box(lo=[0, 0, 0], lengths=[4, 4, 4]), [[1, 1, 1], [1, 1, 1 + bond]],
        [[0, 0, 0], [0, 0, 0]], linear_chains([2]), step=0, time=0.0,
    )  # fmt: skip


def test_largest_admissible_of_a_rod_is_the_closed_form():
    """align takes a z bond b to b e^lambda and refuses beyond 1.5 sigma, so the
    limit is ln(1.5 / b), rounded down to four decimals."""
    for bond in (1.0, 0.97, 1.2):
        expected = math.floor(math.log(1.5 / bond) * 1e4) / 1e4
        assert driver.largest_admissible(rod(bond), "align", 2.0) == expected
    assert driver.largest_admissible(rod(), "align", 0.3) == 0.3  # accepted


def test_regression_D078_bad_operator_inputs_are_refused_not_placeholders():
    """D-078: largest_admissible returned 0.0 for an unknown operator and for
    NaN, and -0.3 for -0.3; apply_operator("none", 0.3) returned the frame.
    Each is refused; the nearby edges: zero and infinity."""
    frame = rod()
    for operator, amplitude in [("shear", 0.3), ("none", 0.3), ("align", math.nan),
                                ("align", -0.3), ("align", 0.0),
                                ("stiffen", math.inf)]:  # fmt: skip
        with pytest.raises(ValidationError, match=operator + "|amplitude"):
            driver.largest_admissible(frame, operator, amplitude)
    for operator, amplitude in [("none", 0.3), ("shear", 0.1), ("none", -0.0001)]:
        with pytest.raises(ValidationError, match=r"none|shear"):
            driver.apply_operator(frame, operator, amplitude)
    assert driver.apply_operator(frame, "none", 0.0) is frame


@example(frame=rod(), operator="align", amplitude=0.9)
@settings(max_examples=30, deadline=None)
@given(
    equal_chain_frames(),
    st.sampled_from(["align", "stiffen"]),
    st.floats(0.01, 2.0, allow_nan=False),
)
def test_largest_admissible_is_accepted_and_the_next_step_is_not(
    frame, operator, amplitude
):
    """The result is accepted by the operator, at most the asked amplitude, on
    the four-decimal grid, and one grid step more is refused."""
    apply = {"align": align, "stiffen": stiffen}[operator]
    try:
        apply(frame, 0.0)
    except ValidationError:  # the frame itself is refused: so is every level
        with pytest.raises(ValidationError):
            driver.largest_admissible(frame, operator, amplitude)
        return
    limit = driver.largest_admissible(frame, operator, amplitude)
    assert 0.0 <= limit <= amplitude
    if limit == amplitude:
        apply(frame, amplitude)
        return
    assert limit == round(limit, 4)
    if limit > 0.0:
        apply(frame, limit)
    with pytest.raises(ValidationError):
        apply(frame, limit + 1e-4)


# ----- relaxation checks -----


def staged_log(path, blocks, warnings=()):
    """Write a relax.in log: one thermo block (rows of step, time, T, P) per
    stage, and a FENE warning in each stage named in ``warnings``."""
    lines = []
    for stage, rows in zip(driver.STAGES, blocks, strict=True):
        lines += [driver.STAGE_MARK + stage, "Step Time Temp Press"]
        lines += [" ".join(str(v) for v in row) for row in rows]
        lines += [driver.FENE_WARNING + ": 3 1 2 1.43"] * (stage in warnings)
        lines.append("Loop time of 1 on 1 procs")
    path.write_text("\n".join(lines))
    return path


def test_relaxation_summary_is_the_hand_computed_extremes_and_end_means(tmp_path):
    capped = [(0, 0.0, 1.0, 5.0), (10, 0.1, 0.2, 4.0), (20, 0.2, 0.6, 4.5)]
    free = [(0, 0.0, 0.8, 4.8), (100, 1.0, 1.3, 5.6), (500, 5.0, 1.1, 5.2),
            (900, 9.0, 0.9, 4.9), (1000, 10.0, 1.0, 5.0)]  # fmt: skip
    log = staged_log(tmp_path / "log.lammps", [capped, free, [(0, 0.0, 1, 5)]],
                     warnings=["capped stage"])  # fmt: skip
    summary = driver.relaxation_summary(log)
    # END_WINDOW = 5 tau: the rows at t = 5, 9 and 10 of the free stage
    assert summary == {
        "peak_temperature": 1.3, "min_temperature": 0.2, "fene_warnings": 1,
        "end_temperature": pytest.approx(3.0 / 3),
        "end_pressure": pytest.approx(15.1 / 3),
    }  # fmt: skip


@example(temperatures=[1.0, 0.17, 1.0])
@example(temperatures=[0.025, 0.025, 0.025])
@given(st.lists(st.floats(0.01, 10.0), min_size=2, max_size=8))
def test_relaxation_extremes_bound_every_logged_temperature(
    tmp_path_factory, temperatures
):
    rows = [(10 * k, 0.1 * k, t, 5.0) for k, t in enumerate(temperatures)]
    log = staged_log(tmp_path_factory.mktemp("log") / "log.lammps",
                     [rows, rows, rows[:1]])  # fmt: skip
    summary = driver.relaxation_summary(log)
    assert summary["min_temperature"] == min(temperatures)
    assert summary["peak_temperature"] == max(temperatures)
    rounding = 1e-12 * summary["peak_temperature"]  # a mean of equal values
    assert summary["min_temperature"] <= summary["end_temperature"] + rounding
    assert summary["end_temperature"] <= summary["peak_temperature"] + rounding


def test_relaxation_summary_and_stage_warnings_refuse_bad_logs(tmp_path):
    rows = [(0, 0.0, 1.0, 5.0)]
    late = staged_log(tmp_path / "late.lammps", [rows] * 3, warnings=["free stage"])
    assert driver.stage_warnings(late) == {
        "capped stage": 0, "free stage": 1, "production": 0,
    }  # fmt: skip
    with pytest.raises(ValidationError, match=r"late\.lammps: 1 FENE .* free stage"):
        driver.relaxation_summary(late)
    short = tmp_path / "short.lammps"
    short.write_text(driver.STAGE_MARK + "capped stage\nStep Time Temp Press\n0 0 1 5")
    for function in (driver.stage_warnings, driver.relaxation_summary):
        with pytest.raises(FormatError, match=r"short\.lammps"):
            function(short)


def test_regression_D079_the_cap_is_a_speed_and_the_quench_is_recorded(tmp_path):
    """D-079: the cap was a distance per step, 0.01 sigma, a speed of 1 sigma
    per tau at dt = 0.01 against a thermal rms speed of 1.7: every branch was
    quenched to T = 0.17, which nothing recorded, and the cap halved its
    speed at dt = 0.005. The cap is a speed (nve/limit takes speed x dt) and
    the lowest temperature is recorded; the nearby edge: another timestep."""
    for options, dt in (({}, 0.01), ({"model": "grest", "temperatures": [0.5]}, 0.005)):
        set_dir, fake = fake_set(tmp_path / str(dt), **options)
        done = run(set_dir, fake, "--cap-speed", "3")
        assert done.returncode == 0, done.stderr
        out = (
            next(set_dir.glob("artifacts*"))
            if dt == 0.01
            else set_dir / "artifacts" / "T0.5"
        )
        for variables in passed_variables(out).values():
            assert float(variables["cap"]) == pytest.approx(3 * dt)
        record = manifest(out)
        assert record["options"]["cap_speed"] == 3.0
        for relax in record["relaxation"].values():
            assert relax["min_temperature"] == 0.5


@example(speed=1.0, dt=0.01)
@given(st.floats(0.1, 10.0), st.sampled_from([0.001, 0.005, 0.01, 0.0125]))
def test_the_cap_per_step_is_the_speed_times_the_timestep(speed, dt):
    assert driver.cap_per_step(speed, dt) == pytest.approx(speed * dt, rel=1e-15)
    assert driver.cap_per_step(speed, dt) / dt == pytest.approx(speed)


def test_regression_D080_a_bond_held_beyond_the_thermal_bound_refuses_the_set(
    tmp_path,
):
    """D-080: stiffen at 0.2 left bonds locked at 1.32-1.38 sigma through the
    production in 2 of 4 parents (k_theta = 1.5), below the FENE warning at
    1.425, so nothing noticed. A run whose longest bond at t = 0 or at the
    end is beyond ARTIFACT_BOND_BOUND refuses the set, naming every such run;
    the nearby edge: the longest bonds of clean runs are recorded, below it."""
    set_dir, fake = fake_set(tmp_path)
    done = run(set_dir, fake, env=env_with(FAKE_LONG_BOND="stiffen+0.1000"))
    assert done.returncode == 1
    for number in range(4):
        assert f"stiffen+0.1000/rep{number:03d}" in done.stderr
    assert "1.35" in done.stderr and "zero0/" not in done.stderr
    assert not (set_dir / "artifacts" / "artifacts.json").exists()
    clean, _ = fake_set(tmp_path / "clean")
    assert run(clean, fake).returncode == 0
    for relax in manifest(clean / "artifacts")["relaxation"].values():
        for when in ("t0", "final"):
            assert len(relax["longest_bond"][when]) == 4
            assert max(relax["longest_bond"][when]) < ARTIFACT_BOND_BOUND


@example(longest=[(1.1, 1.1), (1.3, 1.1), (1.1, 1.26)])
@given(st.lists(st.tuples(st.floats(0.9, 1.45), st.floats(0.9, 1.45)), min_size=1,
                max_size=5))  # fmt: skip
def test_long_bonds_name_exactly_the_runs_beyond_the_bound(longest):
    runs = {f"b/r{k}": {"t0": t0, "final": end} for k, (t0, end) in enumerate(longest)}
    named = driver.long_bonds(runs, ARTIFACT_BOND_BOUND)
    beyond = {k for k, (t0, end) in enumerate(longest)
              if max(t0, end) > ARTIFACT_BOND_BOUND}  # fmt: skip
    assert {
        k for k in range(len(longest)) if any(f"b/r{k}:" in n for n in named)
    } == beyond


def write_production_logs(set_dir, pressures):
    """Give each replica the log of its production: 200 tau of thermo at
    T = 0.84 and the given mean pressure, each +/- 0.01 row by row."""
    for number, pressure in enumerate(pressures):
        wiggle = [0.01 * (-1) ** k for k in range(200)]
        rows = [f"{100 * k} {k}.0 {0.84 + w} {pressure + w}"
                for k, w in enumerate(wiggle)]  # fmt: skip
        text = "\n".join(["Step Time Temp Press", *rows, "Loop time of 1"])
        (set_dir / f"rep{number:03d}" / runset.PRODUCTION_LOG).write_text(text)


def test_zero0_ends_are_compared_with_the_parent_productions(tmp_path):
    """The free stage of the fake ends at T 0.84, P 15.1 / 3: rep003's
    production ran at P 6.0, so it alone is reported beyond the tolerance."""
    set_dir, fake = fake_set(tmp_path)
    write_production_logs(set_dir, [15.1 / 3] * 3 + [6.0])
    done = run(set_dir, fake)
    assert done.returncode == 0, done.stderr
    check = manifest(set_dir / "artifacts")["parent_check"]
    assert check["z"] == ARTIFACT_END_Z and check["window"] == driver.END_WINDOW
    assert check["beyond"] == ["rep003: pressure"]
    assert "WARNING" in done.stdout and "rep003: pressure" in done.stdout
    rep3 = check["parents"]["rep003"]["pressure"]
    assert rep3["parent"] == pytest.approx(6.0) and rep3["zero0"] == pytest.approx(
        15.1 / 3
    )
    assert abs(rep3["z"]) > ARTIFACT_END_Z
    assert abs(check["parents"]["rep000"]["temperature"]["z"]) < 1e-6
    missing, _ = fake_set(tmp_path / "nolog")
    assert run(missing, fake).returncode == 0
    entry = manifest(missing / "artifacts")["parent_check"]["parents"]["rep000"]
    assert entry["status"].startswith("not compared")


@example(offset=4.1, sd=1.0)
@given(st.floats(-10.0, 10.0), st.floats(0.01, 10.0))
def test_an_end_is_beyond_exactly_when_its_offset_exceeds_z_window_sds(offset, sd):
    entry = driver.end_offset(5.0 + offset, {"mean": 5.0, "sd": sd})
    assert entry["z"] == pytest.approx(offset / sd)
    assert entry["beyond"] == (abs(offset / sd) > ARTIFACT_END_Z)


# ============================================================
# re-runs, failures, refusals
# ============================================================


def test_options_are_recorded_before_the_first_run(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    failed = run(set_dir, fake, env=env_with(FAKE_FAIL="stiffen+0.1000/rep002"))
    assert failed.returncode == 1
    out = set_dir / "artifacts"
    assert json.loads((out / "options.json").read_text())["amplitudes"] == {
        "align": [0.05], "stiffen": [0.1],
    }  # fmt: skip
    assert not (out / "artifacts.json").exists()
    refused = run(set_dir, fake, "--cap-speed", "3")
    assert refused.returncode == 1 and "other options" in refused.stderr


def test_a_rerun_skips_finished_runs_and_writes_the_manifest(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    calls = tmp_path / "calls.txt"
    env = env_with(FAKE_CALLS=str(calls), FAKE_FAIL="zero1/rep003")
    assert run(set_dir, fake, env=env).returncode == 1
    assert len(calls.read_text().splitlines()) == 16
    env = env_with(FAKE_CALLS=str(calls))
    again = run(set_dir, fake, env=env)
    assert again.returncode == 0, again.stderr
    lines = calls.read_text().splitlines()
    assert len(lines) == 17 and lines[-1].endswith("zero1/rep003")
    assert "1 runs to do" in again.stdout
    assert run(set_dir, fake, env=env).returncode == 0
    assert len(calls.read_text().splitlines()) == 17


def test_a_failed_run_exits_1_and_removes_the_manifest(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake).returncode == 0
    shutil.rmtree(set_dir / "artifacts" / "zero0" / "rep001")
    failed = run(set_dir, fake, env=env_with(FAKE_FAIL="zero0/rep001"))
    assert failed.returncode == 1 and "failed" in failed.stderr
    assert "zero0/rep001" in failed.stderr  # the failed run is named
    assert not (set_dir / "artifacts" / "artifacts.json").exists()


@pytest.mark.parametrize("stage", ["free stage", "production"])
def test_fene_warnings_after_the_capped_stage_fail_the_set(tmp_path, stage):
    set_dir, fake = fake_set(tmp_path)
    done = run(set_dir, fake, env=env_with(FAKE_FENE=stage))
    assert done.returncode == 1 and "FENE" in done.stderr and stage in done.stderr
    assert not (set_dir / "artifacts" / "artifacts.json").exists()


def test_fene_warnings_of_the_capped_stage_are_counted(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    done = run(set_dir, fake, env=env_with(FAKE_FENE="capped stage"))
    assert done.returncode == 0, done.stderr
    for relax in manifest(set_dir / "artifacts")["relaxation"].values():
        assert relax["fene_warnings"] == 4  # one per parent


def test_preflight_refusal_names_parent_level_and_limit_and_leaves_nothing(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    done = run(set_dir, fake, "--align-amplitudes", "0.05", "0.9")
    assert done.returncode == 1
    assert "rep000" in done.stderr and "align+0.9000" in done.stderr
    limit = re.search(r"largest admissible lambda ([0-9.]+)", done.stderr)
    assert limit is not None
    largest = float(limit.group(1))
    assert 0.05 <= largest < 0.9
    assert not (set_dir / "artifacts").exists()


def test_main_reports_an_os_error_and_exits_1(monkeypatch, capsys):
    """An OSError (a full disk, a directory that cannot be made) names the
    set and exits 1 instead of a traceback (D-075)."""

    def refuse(a, set_dir):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(driver, "_run_set", refuse)
    monkeypatch.setattr(driver, "_check_values", lambda ap, a: None)
    with pytest.raises(SystemExit) as exit_:
        driver.main(["some_set"])
    assert exit_.value.code == 1
    assert "some_set: [Errno 28] No space left" in capsys.readouterr().err


def test_regression_D094_an_analysis_failure_names_the_set_and_exits_1(
    tmp_path, monkeypatch, capsys
):
    """D-094: an EnsembleError of the analysis (an observable failing on a
    frame) ended the command in a traceback, and the next set was not run.
    It names the set and exits 1; the nearby edge: the next set still runs."""
    first, fake = fake_set(tmp_path)
    second, _ = fake_set(tmp_path / "second")

    def fail(out, **options):
        raise EnsembleError("task 3: fewer than two shells with 0 < k <= 0.31")

    monkeypatch.setattr(driver, "analyse", fail)
    with pytest.raises(SystemExit) as exit_:
        driver.main(
            [str(first), str(second), "--lammps", str(fake), *LEVELS, *SHORT,
             *ANALYSIS]
        )  # fmt: skip
    assert exit_.value.code == 1
    err = capsys.readouterr().err
    assert f"{first}: task 3: fewer than two shells" in err
    assert f"{second}: task 3" in err
    assert (second / "artifacts" / "artifacts.json").exists()


@example(error=EnsembleError)
@given(st.sampled_from([EnsembleError, FormatError, ValidationError, PolyequilError]))
def test_main_turns_every_package_error_into_exit_1(error):
    def refuse(a, set_dir):
        raise error("refused")

    with (
        mock.patch.object(driver, "_run_set", refuse),
        mock.patch.object(driver, "_check_values", return_value=None),
        pytest.raises(SystemExit) as exit_,
    ):
        driver.main(["some_set"])
    assert exit_.value.code == 1


def test_regression_D074_a_finished_run_of_another_parent_is_not_reused(tmp_path):
    """D-074: a re-run reused every finished run without checking it was made
    from this set's parent with these seeds; after a parent's production was
    redone, the manifest listed trajectories branched from the old frame.
    Every such run is now named and the set refused; the nearby edge: another
    set with the same --out is refused by its recorded options."""
    set_dir, fake = fake_set(tmp_path)
    out = tmp_path / "out"
    assert run(set_dir, fake, "--out", str(out)).returncode == 0
    # the production of rep001 is redone: another last frame in the same box
    write_data(set_dir / "rep001" / "final.data", _final_cell(999), SET_BOX)
    again = run(set_dir, fake, "--out", str(out))
    assert again.returncode == 1, again.stdout
    for name in BRANCHES:
        assert f"{name}/rep001" in again.stderr
    assert "rep000" not in again.stderr and "parent_sha256" in again.stderr
    other, _ = fake_set(tmp_path / "other")
    refused = run(other, fake, "--out", str(out))
    assert refused.returncode == 1 and "'set'" in refused.stderr


@example(field="parent_sha256")
@given(st.sampled_from(["parent_sha256", "velocity_seed", "langevin_seed", None]))
def test_a_run_is_reused_only_if_its_parent_and_seeds_match(tmp_path_factory, field):
    run_dir = tmp_path_factory.mktemp("run")
    expected = {"parent_sha256": "ab" * 32, "velocity_seed": 5, "langevin_seed": 7}
    recorded = dict(expected, branch="zero0")
    if field is not None:
        recorded[field] = "other"
    (run_dir / "seeds.json").write_text(json.dumps(recorded))
    mismatched = reuse_mismatch(run_dir, expected)
    assert set(mismatched) == ({field} if field else set())
    (run_dir / "seeds.json").unlink()
    assert set(reuse_mismatch(run_dir, expected)) == set(expected)


def test_regression_D076_a_redone_run_leaves_no_stale_outputs(tmp_path):
    """D-076: a run started again kept the traj.h5, final.data and log of an
    earlier attempt, and _convert skipped a traj.h5 that existed, so a redone
    run could be listed with the old trajectory. A run about to start loses
    them; the nearby edge: a killed run (half a log and a dump, status 1)
    leaves no traj.h5, and the next invocation converts the new dump."""
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake).returncode == 0
    target = set_dir / "artifacts" / "zero0" / "rep001"
    old = (target / "traj.h5").stat().st_ino, (target / "traj.h5").stat().st_mtime_ns
    (target / "final.restart").unlink()
    killed = run(set_dir, fake, env=env_with(FAKE_KILL="zero0/rep001"))
    assert killed.returncode == 1 and "zero0/rep001" in killed.stderr
    for stale in ("traj.h5", "final.data", "final.restart", "traj.h5.tmp"):
        assert not (target / stale).exists(), stale
    assert run(set_dir, fake).returncode == 0
    new = (target / "traj.h5").stat().st_ino, (target / "traj.h5").stat().st_mtime_ns
    assert new != old


@example(present=["traj.h5", "final.data"])
@given(st.lists(st.sampled_from(driver.RUN_OUTPUTS), unique=True))
def test_clearing_a_run_removes_its_outputs_only(tmp_path_factory, present):
    run_dir = tmp_path_factory.mktemp("run")
    for name in [*present, "initial.data", "seeds.json"]:
        (run_dir / name).write_text("x")
    driver._clear_outputs(run_dir)
    assert sorted(p.name for p in run_dir.iterdir()) == ["initial.data", "seeds.json"]


def test_regression_D077_a_run_is_finished_only_with_its_files_and_status(tmp_path):
    """D-077: a run counted as finished once final.restart existed, so one with
    a restart but no log stopped the manifest with FileNotFoundError, and a
    LAMMPS that exited with an error was taken at its word. Such a run is
    redone; the nearby edge: a run that writes everything but exits 1 fails."""
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake).returncode == 0
    (set_dir / "artifacts" / "zero1" / "rep002" / "log.lammps").unlink()
    again = run(set_dir, fake)
    assert again.returncode == 0, again.stderr
    assert "1 runs to do" in again.stdout
    shutil.rmtree(set_dir / "artifacts" / "zero1" / "rep003")
    failed = run(set_dir, fake, env=env_with(FAKE_EXIT="1"))
    assert failed.returncode == 1 and "zero1/rep003" in failed.stderr


@example(files=("final.restart",), marks=0, closed=True)
@example(files=("final.restart", "final.data", "log.lammps"), marks=3, closed=False)
@given(
    st.lists(st.sampled_from(["final.restart", "final.data", "log.lammps"]),
             unique=True).map(tuple),
    st.integers(0, 3),
    st.booleans(),
)  # fmt: skip
def test_a_run_is_finished_exactly_with_restart_data_and_staged_log(
    tmp_path_factory, files, marks, closed
):
    """The log must also end with LAMMPS's closing line (the shared rule,
    D-240; a run made before the exit status was kept records none)."""
    run_dir = tmp_path_factory.mktemp("run")
    for name in files:
        text = "restart"
        if name == "log.lammps":
            text = "\n".join("polyequil-artifacts: " + s for s in driver.STAGES[:marks])
            text += "\nTotal wall time: 0:00:01\n" if closed else "\n"
        (run_dir / name).write_text(text)
    expected = len(files) == 3 and marks == 3 and closed
    assert driver._finished(run_dir) == expected


def test_regression_D240_a_run_that_exited_non_zero_is_run_again(tmp_path):
    """D-240: a run that wrote every file, then exited 1, failed the
    invocation, and the next one took it as finished ("0 runs to do")."""
    set_dir, fake = fake_set(tmp_path, replicas=2)
    assert run(set_dir, fake, env=env_with(FAKE_EXIT="1")).returncode == 1
    again = run(set_dir, fake)
    assert again.returncode == 0, again.stderr
    assert f"{2 * len(BRANCHES)} runs to do" in again.stdout


def test_regression_D107_a_relative_lammps_path_is_made_absolute(tmp_path):
    """D-107: --lammps ./fake_lammps passed the check, then every run, started
    in its own directory, could not find it."""
    set_dir, _ = fake_set(tmp_path, replicas=2)
    command = [sys.executable, "-m", "polyequil.artifact_response.driver"]
    command += [str(set_dir), "--lammps", "./fake_lammps", *LEVELS, *SHORT]
    done = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr


def test_regression_D081_a_frame_grid_that_misses_the_end_is_refused(tmp_path):
    """D-081: with a production that is not a whole number of slow frame
    intervals, the last frame fell before the end (production 22, slow every
    5: last frame at 20) and the stand-in's grid differed from stride2's.
    Such grids are refused before anything is written; the nearby edge: a
    dense part that is not a whole number of its own intervals."""
    set_dir, fake = fake_set(tmp_path)
    for bad in (["--production", "22", "--slow-every", "5"],
                ["--fast-until", "1.25", "--fast-every", "0.5"]):  # fmt: skip
        done = run(set_dir, fake, *bad)
        assert done.returncode == 1 and "whole number" in done.stderr, done.stderr
        assert not (set_dir / "artifacts").exists()


@example(production=22, slow=5, fast_every=1, fast_until=10)
@given(st.integers(1, 60), st.integers(1, 12), st.integers(1, 6), st.integers(1, 30))
def test_frame_grids_are_accepted_exactly_when_their_parts_divide(
    production, slow, fast_every, fast_until
):
    import argparse

    a = argparse.Namespace(
        capped_time=1.0, free_time=1.0, production=production * 0.01,
        fast_every=fast_every * 0.01, fast_until=fast_until * 0.01,
        slow_every=slow * 0.01,
    )  # fmt: skip
    divides = (production % slow == 0 and fast_until % fast_every == 0
               and fast_until % slow == 0)  # fmt: skip
    if divides:
        steps = driver._steps(a, 0.01)
        assert steps["nprod"] % steps["slowevery"] == 0
    else:
        with pytest.raises(ValidationError, match="whole number"):
            driver._steps(a, 0.01)


def test_regression_D082_every_run_with_late_fene_warnings_is_named(tmp_path):
    """D-082: a FENE warning after the capped stage refused the set naming only
    the first log; every offending run is named. The nearby edge: runs of
    other branches with no warning are not."""
    set_dir, fake = fake_set(tmp_path)
    env = env_with(FAKE_FENE="production", FAKE_FENE_IN="stiffen+0.1000")
    done = run(set_dir, fake, env=env)
    assert done.returncode == 1
    for number in range(4):
        assert f"stiffen+0.1000/rep{number:03d}" in done.stderr
    assert "zero0/" not in done.stderr and "align+0.0500/" not in done.stderr


@example(late=[True, False, True])
@given(st.lists(st.booleans(), min_size=1, max_size=5))
def test_relaxations_name_exactly_the_runs_with_late_warnings(tmp_path_factory, late):
    root = tmp_path_factory.mktemp("logs")
    block = ["Step Time Temp Press", "0 0 1.0 5.0", "10 0.1 1.2 5.2", "Loop time"]
    logs = []
    for k, warn in enumerate(late):
        lines = []
        for stage in driver.STAGES:
            lines += [driver.STAGE_MARK + stage, *block]
            if warn and stage == "production":
                lines.append(driver.FENE_WARNING + ": 3 1 2 1.43")
        (root / f"r{k}").mkdir()
        logs.append(root / f"r{k}" / "log.lammps")
        logs[-1].write_text("\n".join(lines))
    if not any(late):
        assert len(driver._relaxations(logs)) == len(late)
        return
    with pytest.raises(ValidationError) as refused:
        driver._relaxations(logs)
    named = {k for k in range(len(late)) if f"r{k}/log.lammps" in str(refused.value)}
    assert named == {k for k, warn in enumerate(late) if warn}


def test_regression_D083_levels_in_another_order_are_the_same_options(tmp_path):
    """D-083: options.json recorded the levels in the order given, so a re-run
    with the same levels in another order was refused. They are recorded
    sorted; the nearby edge: other levels are still refused."""
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake, "--align-amplitudes", "0.1", "0.05").returncode == 0
    recorded = json.loads((set_dir / "artifacts" / "options.json").read_text())
    assert recorded["amplitudes"]["align"] == [0.05, 0.1]
    again = run(set_dir, fake, "--align-amplitudes", "0.05", "0.1")
    assert again.returncode == 0, again.stderr
    other = run(set_dir, fake, "--align-amplitudes", "0.05", "0.2")
    assert other.returncode == 1 and "other options" in other.stderr


@example(levels=[0.1, 0.05])
@given(st.lists(st.integers(1, 4000).map(lambda k: k / 1e4), unique=True, max_size=4))
def test_recorded_amplitudes_do_not_depend_on_the_order_given(levels):
    forward = driver._sorted_amplitudes({"align": levels, "stiffen": levels[::-1]})
    assert forward == {"align": sorted(levels), "stiffen": sorted(levels)}


def test_a_second_invocation_on_one_output_is_refused(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    with output_lock(set_dir / "artifacts"):
        done = run(set_dir, fake)
    assert done.returncode == 1 and "another invocation" in done.stderr


def test_fewer_than_two_parents_are_refused_and_fewer_than_eight_warned(tmp_path):
    set_dir, fake = fake_set(tmp_path, replicas=1)
    done = run(set_dir, fake)
    assert done.returncode == 1 and "at least 2" in done.stderr
    set_dir, fake = fake_set(tmp_path / "two", replicas=2)
    done = run(set_dir, fake)
    assert done.returncode == 0 and "WARNING" in done.stdout and "8" in done.stdout


def test_parents_with_different_boxes_are_refused(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    final = set_dir / "rep002" / "final.data"
    final.write_text(final.read_text().replace(f"0.0 {SET_BOX!r} zlo", "0.0 21.0 zlo"))
    done = run(set_dir, fake)
    assert done.returncode == 1 and "box" in done.stderr and "rep002" in done.stderr
    assert not (set_dir / "artifacts").exists()


def test_a_parent_without_a_root_seed_is_refused(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    seeds = set_dir / "rep001" / "seeds.json"
    seeds.write_text(json.dumps({"kappa": 1.5}))
    done = run(set_dir, fake)
    assert done.returncode == 1 and "root_seed" in done.stderr


@pytest.mark.parametrize(
    "arguments",
    [
        ["--align-amplitudes", "0.05", "0.05"],
        ["--align-amplitudes", "0.00005"],
        ["--align-amplitudes", "0.12345"],
        ["--stiffen-amplitudes", "-0.1"],
        ["--cap-speed", "0"],
        ["--production", "nan"],
        ["--segment-bonds", "0"],
        ["--operators", "shear"],
        ["--jobs", "0"],
    ],
)
def test_command_refuses_bad_options(tmp_path, arguments):
    set_dir, fake = fake_set(tmp_path)
    done = run(set_dir, fake, *arguments)
    assert done.returncode == 2
    assert not (set_dir / "artifacts").exists()


def test_delete_dump_removes_each_text_dump_once_converted(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake, "--delete-dump").returncode == 0
    out = set_dir / "artifacts"
    assert not list(out.rglob("traj.lammpstrj"))
    assert len(list(out.rglob("traj.h5"))) == 16
    record = manifest(out)
    assert "delete_dump" not in record["options"]  # not part of a run's identity
    assert run(set_dir, fake).returncode == 0  # the runs are still finished


def test_the_relaxation_defaults_are_the_conventions():
    """ARTIFACT_RELAXATION states the defaults the command runs (standards S7)."""
    a = driver._parser().parse_args(["set"])
    assert (a.cap_speed, a.capped_time, a.free_time) == (
        ARTIFACT_CAP_SPEED, ARTIFACT_CAPPED_TIME, ARTIFACT_FREE_TIME,
    )  # fmt: skip
    for value in (a.cap_speed, a.capped_time, a.free_time):
        assert f"{value:g} " in ARTIFACT_RELAXATION


def test_one_operator_can_be_run_alone(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake, "--operators", "stiffen").returncode == 0
    names = [b["name"] for b in manifest(set_dir / "artifacts")["branches"]]
    assert names == ["zero0", "zero1", "stiffen+0.1000"]


# ============================================================
# the analysis (PR D) of what the command writes
# ============================================================

WINDOWS = [(0.5, 1.0), (2.0, 3.0)]  # after t = 0 on the SHORT grid 0, 0.5, 1, 2, 3
ANALYSIS = ["--window", "0.5", "1", "--window", "2", "3", "--k-fit", "1.5"]
JITTER = {"FAKE_JITTER": "0.02"}  # branches must differ for a paired score


def window_pressure(log, t0, t1):
    """Mean production pressure of one log over [t0, t1], from its last block."""
    thermo = read_log(log)
    inside = (thermo["time"] >= t0 - 1e-9) & (thermo["time"] <= t1 + 1e-9)
    return float(thermo["press"][inside].mean())


def test_analyse_reads_the_manifest_the_command_writes(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    done = run(set_dir, fake, env=env_with(**JITTER))
    assert done.returncode == 0, done.stderr
    out = set_dir / "artifacts"
    record = manifest(out)
    assert {"axis", "options", "conventions"} <= set(record)
    assert {"end_temperature", "end_pressure"} <= set(record["relaxation"]["zero0"])
    report = analyse(out, windows=WINDOWS, k_fit=1.5)
    text = (out / "detection.json").read_text()
    written = json.loads(text, parse_constant=pytest.fail)
    assert written == json.loads(json.dumps(report))
    assert written["parents"] == record["parents"]
    assert written["retained"] == record["retained"]
    # the relaxation checks of C's driver (lowest T, longest bonds in parent
    # order) and zero0's end against its parents travel with the scores
    assert written["relaxation"] == record["relaxation"]
    assert set(written["relaxation"]["zero0"]["longest_bond"]) == {"t0", "final"}
    assert written["parent_check"] == record["parent_check"]
    assert written["operators"]["align"]["branches"] == ["zero1", "align+0.0500"]
    assert written["operators"]["stiffen"]["branches"] == ["zero1", "stiffen+0.1000"]
    for entry in written["operators"].values():
        assert set(entry["diagnostics"]) == {
            "s0", "centred_s_q0", "axial_order", "msid_short", "msid_long",
            "rg2", "pressure",
        }  # fmt: skip
    assert "pressure" not in written["not_scored"]
    # the pressure is the production's (the last thermo block), paired by parent
    pressure = written["operators"]["align"]["diagnostics"]["pressure"]
    for w, (t0, t1) in enumerate(WINDOWS):
        differences = [
            window_pressure(out / "zero1" / p / "log.lammps", t0, t1)
            - window_pressure(out / "zero0" / p / "log.lammps", t0, t1)
            for p in record["parents"]
        ]
        assert pressure["difference"]["value"][0][w] == pytest.approx(
            np.mean(differences), rel=1e-12, abs=1e-12
        )


def test_analyse_copies_a_null_retained_amplitude_and_its_status(tmp_path, monkeypatch):
    """A lambda_eff the driver cannot estimate is null with a status; it passes."""
    set_dir, fake = fake_set(tmp_path)
    monkeypatch.setenv("FAKE_JITTER", JITTER["FAKE_JITTER"])
    estimate = driver.retained_amplitude

    def refuse_bond(level, base, operator, scale, amplitude):
        if scale == "bond":
            raise ValidationError("no estimate on the bond scale")
        return estimate(level, base, operator, scale, amplitude)

    monkeypatch.setattr(driver, "retained_amplitude", refuse_bond)
    driver.main([str(set_dir), "--lammps", str(fake), *LEVELS, *SHORT])
    out = set_dir / "artifacts"
    retained = manifest(out)["retained"]
    assert retained["align+0.0500"]["bond"] == {
        "t0": None, "final": None,
        "status": {
            "t0": "no estimate on the bond scale",
            "final": "no estimate on the bond scale",
        },
    }  # fmt: skip
    report = analyse(out, windows=WINDOWS, k_fit=1.5)
    assert report["retained"] == retained
    written = json.loads(
        (out / "detection.json").read_text(), parse_constant=pytest.fail
    )
    assert written["retained"] == retained


def test_the_driver_uses_only_public_names_of_the_analysis():
    """The driver imports no private helper of the analysis (SWE N5, standards
    N1), and the short MSID separation is the convention's, not an alias."""
    tree = ast.parse(Path(driver.__file__).read_text())
    imported = [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == analysis.__name__
        for alias in node.names
    ]
    assert imported and not [name for name in imported if name.startswith("_")]
    assert not hasattr(analysis, "SHORT_SEPARATION")
    a = driver._parser().parse_args(["set", "--window", "1", "2", "--k-fit", "1"])
    assert a.short_separation is None  # filled in from the convention
    assert f"default {ARTIFACT_SHORT_SEPARATION}" in driver._parser().format_help()


def test_command_analyses_the_set_after_the_manifest(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    extra = ["--short-separation", "3", "--z", "2.5"]
    done = run(set_dir, fake, *ANALYSIS, *extra, env=env_with(**JITTER))
    assert done.returncode == 0, done.stderr
    out = set_dir / "artifacts"
    written = json.loads(
        (out / "detection.json").read_text(), parse_constant=pytest.fail
    )
    assert written["windows"] == [[0.5, 1.0], [2.0, 3.0]]
    assert written["options"]["short_separation"] == 3
    assert written["options"]["z"] == 2.5 and written["options"]["k_fit"] == 1.5
    assert written["retained"] == manifest(out)["retained"]
    again = analyse(out, windows=WINDOWS, k_fit=1.5, short_separation=3, z=2.5)
    assert written == json.loads(json.dumps(again))
    assert "detection.json" in done.stdout
    assert "align s0: lambda* = " in done.stdout


def test_without_window_and_k_fit_the_command_does_not_analyse(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake, env=env_with(**JITTER)).returncode == 0
    out = set_dir / "artifacts"
    assert "analysis" not in json.loads((out / "options.json").read_text())
    assert (out / "artifacts.json").exists()
    assert not (out / "detection.json").exists()


def test_regression_D092_analysis_options_are_not_part_of_the_run_identity(tmp_path):
    """D-092: the analysis options were recorded with the run options, so a
    set run without --window could not be analysed by a re-run with it. They
    are not part of the runs' identity; the nearby edges: another window on a
    later re-run is analysed too, and another run option is still refused,
    naming polyequil-artifacts-analyse."""
    set_dir, fake = fake_set(tmp_path)
    env = env_with(**JITTER)
    assert run(set_dir, fake, env=env).returncode == 0
    out = set_dir / "artifacts"
    again = run(set_dir, fake, *ANALYSIS, env=env)
    assert again.returncode == 0, again.stderr
    assert "0 runs to do" in again.stdout
    assert "analysis" not in json.loads((out / "options.json").read_text())
    written = json.loads((out / "detection.json").read_text())
    assert written["windows"] == [[0.5, 1.0], [2.0, 3.0]]
    other = run(set_dir, fake, "--window", "2", "3", "--k-fit", "2", env=env)
    assert other.returncode == 0, other.stderr
    written = json.loads((out / "detection.json").read_text())
    assert written["windows"] == [[2.0, 3.0]] and written["options"]["k_fit"] == 2.0
    refused = run(set_dir, fake, "--cap-speed", "3", *ANALYSIS, env=env)
    assert refused.returncode == 1 and "other options" in refused.stderr
    assert "polyequil-artifacts-analyse" in refused.stderr


@pytest.fixture(scope="module")
def planned_set(tmp_path_factory):
    return fake_set(tmp_path_factory.mktemp("planned"))


@example(windows=[(0.5, 1.0), (2.0, 3.0)], k_fit=1.5, short=None, z=None)
@given(
    # windows of the SHORT grid 0, 0.5, 1, 2, 3 that share no frame
    st.lists(
        st.sampled_from([(0.5, 0.5), (1.0, 1.0), (2.0, 3.0)]),
        min_size=1,
        max_size=3,
        unique=True,
    ),
    st.sampled_from([1.5, 2.0, 4.0]),
    st.sampled_from([None, 1, 3]),
    st.sampled_from([None, 2.0, 3.0]),
)
@settings(max_examples=10, deadline=None)
def test_the_recorded_options_do_not_depend_on_the_analysis_options(
    planned_set, windows, k_fit, short, z
):
    set_dir, fake = planned_set
    base = [str(set_dir), "--lammps", str(fake), *LEVELS, *SHORT]
    analysis = [w for t0, t1 in windows for w in ("--window", str(t0), str(t1))]
    analysis += ["--k-fit", str(k_fit)]
    analysis += [] if short is None else ["--short-separation", str(short)]
    analysis += [] if z is None else ["--z", str(z)]
    plans = []
    for argv in (base, [*base, *analysis]):
        ap = driver._parser()
        a = ap.parse_args(argv)
        driver._check_values(ap, a)
        plans.append(driver._plan(a, set_dir.resolve())["options"])
    assert plans[0] == plans[1]
    assert "analysis" not in plans[0]


def test_regression_D088_a_rerun_of_the_set_leaves_no_stale_detection_json(tmp_path):
    """D-088 (the driver's side): a re-run deleted the manifest but kept
    detection.json, so a re-run that failed left old scores beside no
    manifest. The nearby edge: a re-run that succeeds without --window
    leaves none either."""
    set_dir, fake = fake_set(tmp_path)
    out = set_dir / "artifacts"
    assert run(set_dir, fake, *ANALYSIS, env=env_with(**JITTER)).returncode == 0
    assert (out / "detection.json").exists()
    (out / "zero0" / "rep001" / "final.restart").unlink()
    failed = run(set_dir, fake, env=env_with(FAKE_FAIL="zero0/rep001", **JITTER))
    assert failed.returncode == 1
    assert not (out / "artifacts.json").exists()
    assert not (out / "detection.json").exists()
    (out / "detection.json").write_text("{}")
    assert run(set_dir, fake, env=env_with(**JITTER)).returncode == 0
    assert (out / "artifacts.json").exists()
    assert not (out / "detection.json").exists()


@pytest.fixture(scope="module")
def rerun_set(tmp_path_factory):
    set_dir, fake = fake_set(tmp_path_factory.mktemp("rerun"))
    assert run(set_dir, fake, env=env_with(**JITTER)).returncode == 0
    return set_dir, fake


@example(analysed=False, fails=True)
@given(st.booleans(), st.booleans())
@settings(max_examples=6, deadline=None)
def test_detection_json_exists_exactly_after_a_rerun_that_analysed(
    rerun_set, analysed, fails
):
    set_dir, fake = rerun_set
    out = set_dir / "artifacts"
    (out / "detection.json").write_text("{}")  # what an earlier analysis left
    (out / "zero1" / "rep002" / "final.restart").unlink(missing_ok=True)
    env = env_with(**JITTER, **({"FAKE_FAIL": "zero1/rep002"} if fails else {}))
    done = run(set_dir, fake, *(ANALYSIS if analysed else []), env=env)
    assert done.returncode == int(fails), done.stderr
    assert (out / "detection.json").exists() == (analysed and not fails)


def test_a_failed_analysis_exits_1_and_keeps_the_manifest(tmp_path):
    """Without jitter zero1 is zero0 bit for bit: the paired score has no spread."""
    set_dir, fake = fake_set(tmp_path)
    done = run(set_dir, fake, *ANALYSIS)
    assert done.returncode == 1 and "standard error" in done.stderr
    assert (set_dir / "artifacts" / "artifacts.json").exists()
    assert not (set_dir / "artifacts" / "detection.json").exists()


@pytest.mark.parametrize(
    "arguments",
    [
        ["--window", "0.5", "1"],
        ["--k-fit", "1.5"],
        ["--short-separation", "3"],
        ["--z", "2.5"],
        ["--window", "0.5", "1", "--k-fit", "0"],
        ["--window", "0.5", "1", "--k-fit", "nan"],
        ["--window", "2", "1", "--k-fit", "1.5"],
        [*ANALYSIS, "--short-separation", "0"],
        [*ANALYSIS, "--z", "-1"],
        ["--g-r", "2", "10"],
        ["--vector-rule", "sign_flip"],
        [*ANALYSIS, "--g-r", "2", "0"],
        [*ANALYSIS, "--g-r", "2", "2.5"],
        [*ANALYSIS, "--g-r", "2", "x"],
        [*ANALYSIS, "--vector-rule", "hotelling"],
    ],
)
def test_command_refuses_bad_analysis_options(tmp_path, arguments):
    set_dir, fake = fake_set(tmp_path)
    done = run(set_dir, fake, *arguments)
    assert done.returncode == 2, done.stderr
    assert not (set_dir / "artifacts").exists()


@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        (["--window", "1e-9", "1"], "t = 0"),  # the repro: 1e-9 is t = 0
        (["--window", "0", "1"], "t = 0"),
        (["--window", "2", "4"], "after the production"),
        (["--window", "0.6", "0.9"], "no frame"),
        (["--window", "0.5", "1", "--window", "1", "2"], "share"),
        ([*ANALYSIS[:-2], "--short-separation", "5"], "short_separation"),
        ([*ANALYSIS[:-2], "--segment-bonds", "6"], "segment_bonds"),
        # half of 20 exp(-0.05 / 2) = 9.753, the most aligned cell's shortest edge
        ([*ANALYSIS[:-2], "--g-r", "9.8", "10"], "r_max"),
        # four parents: sign_flip needs M = 10 at z = 3 (SWE review N2)
        ([*ANALYSIS[:-2], "--g-r", "3", "6", "--vector-rule", "sign_flip"], "M = 10"),
    ],
)
def test_regression_D093_analysis_options_the_set_refuses_are_refused_before_any_run(
    tmp_path, arguments, match
):
    """D-093: the driver checked only what needs no set, so these were refused
    by the analysis after every run (and t = 0 had two tolerances). The grid
    of SHORT is 0, 0.5, 1, 2, 3; N = 6; the nearby edges: each refusal."""
    set_dir, fake = fake_set(tmp_path)
    calls = tmp_path / "calls.txt"
    k_fit = [] if "--k-fit" in arguments else ["--k-fit", "1.5"]
    done = run(set_dir, fake, *arguments, *k_fit, env=env_with(FAKE_CALLS=str(calls)))
    assert done.returncode == 1, done.stdout
    assert re.search(match, done.stderr), done.stderr
    assert not calls.exists() and not (set_dir / "artifacts").exists()


def test_a_k_fit_below_two_shells_is_refused_before_any_run(tmp_path):
    """The S0 fit needs two shells of the parents' cubic box (L = SET_BOX), at
    2 pi / L and sqrt(2) 2 pi / L: below the first or the second, refused;
    the edge, at the second, analysed."""
    set_dir, fake = fake_set(tmp_path)
    first = 2.0 * math.pi / SET_BOX
    for k_fit in (0.99 * first, first, 0.99 * math.sqrt(2.0) * first):
        done = run(set_dir, fake, "--window", "0.5", "1", "--k-fit", repr(k_fit))
        assert done.returncode == 1 and "k_fit" in done.stderr, done.stderr
        assert "2 pi / L" in done.stderr
        assert not (set_dir / "artifacts").exists()
    k_fit = repr(math.sqrt(2.0) * first)
    edge = run(
        set_dir, fake, "--window", "0.5", "1", "--k-fit", k_fit, env=env_with(**JITTER)
    )
    assert edge.returncode == 0, edge.stderr


# ============================================================
# LAMMPS
# ============================================================


@pytest.mark.lammps
@pytest.mark.slow
def test_polyequil_artifacts_runs_a_small_kremer_grest_set(tmp_path):
    """polyequil-kg makes three short replicas; every branch relaxes and produces."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    make = [sys.executable, "-m", "polyequil.melts.models.kg", "--runs", str(tmp_path)]
    make += ["--kappa", "1.5", "--replicas", "3", "--n-chains", "40", "--n-beads", "20"]
    subprocess.run(
        [*make, "--production-steps", "2000"], check=True, capture_output=True
    )
    (set_dir,) = tmp_path.glob("N20_k1.5*")
    command = [sys.executable, "-m", "polyequil.artifact_response.driver", str(set_dir)]
    command += ["--align-amplitudes", "0.1", "--stiffen-amplitudes", "0.1"]
    command += ["--production", "20", "--fast-until", "5", "--slow-every", "5"]
    command += ["--window", "1", "5", "--window", "10", "20", "--k-fit", "1.5"]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    record = manifest(set_dir / "artifacts")
    assert record["n_chains"] == 40 and record["chain_length"] == 20
    for relax in record["relaxation"].values():
        assert relax["peak_temperature"] < 1.5
    # the relaxation removes part of each artifact on the operator's own scale,
    # and align, whose chain scale relaxes slowly, keeps much of it at t = 0
    chain, chain_error = record["retained"]["align+0.1000"]["chain"]["t0"]
    angle, angle_error = record["retained"]["stiffen+0.1000"]["angle"]["t0"]
    assert 0.03 < chain < 0.1 + 3 * chain_error
    assert angle < 0.1 and chain_error > 0.0 and angle_error > 0.0
    for relax in record["relaxation"].values():
        assert max(relax["longest_bond"]["t0"]) < ARTIFACT_BOND_BOUND
        assert relax["min_temperature"] < 1.0 < relax["peak_temperature"]
    times = [
        tuple(Trajectory(set_dir / "artifacts" / path).times.tolist())
        for paths in record["trajectories"].values()
        for path in paths
    ]
    assert len(set(times)) == 1 and times[0][0] == 0.0
    # the analysis read what LAMMPS wrote: every diagnostic, the retained copied
    detection = json.loads(
        (set_dir / "artifacts" / "detection.json").read_text(),
        parse_constant=pytest.fail,
    )
    assert detection["retained"] == record["retained"]
    assert detection["windows"] == [[1.0, 5.0], [10.0, 20.0]]
    for entry in detection["operators"].values():
        assert set(entry["diagnostics"]) == {
            "s0", "centred_s_q0", "axial_order", "msid_short", "msid_long",
            "rg2", "pressure",
        }  # fmt: skip


def test_command_passes_g_r_and_the_vector_rule_to_the_analysis(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    extra = ["--g-r", "3", "6", "--vector-rule", "bonferroni"]
    done = run(set_dir, fake, *ANALYSIS, *extra, env=env_with(**JITTER))
    assert done.returncode == 0, done.stderr
    written = json.loads(
        (set_dir / "artifacts" / "detection.json").read_text(),
        parse_constant=pytest.fail,
    )
    assert written["options"]["g_r"]["r_max"] == 3.0
    assert written["options"]["g_r"]["n_bins"] == 6
    assert written["options"]["vector_rule"] == "bonferroni"
    assert "g_r" in written["operators"]["align"]["diagnostics"]
    assert "g(r)" not in written["not_scored"]


def test_a_run_whose_end_was_not_seen_is_not_finished(tmp_path):
    """seeds.json says None from just before LAMMPS starts: a run whose
    driver was killed is never reused, even with every file (D-240); the
    nearby edges: status 0, and no status (a run made before it)."""
    for name in (runset.RESTART, runset.FINAL_DATA):
        (tmp_path / name).write_text("x")
    stages = "".join(f"polyequil-artifacts: {s}\n" for s in driver.STAGES)
    (tmp_path / "log.lammps").write_text(stages + "Total wall time: 0:00:01\n")
    (tmp_path / "seeds.json").write_text(json.dumps({"seed": 1}))
    assert driver._finished(tmp_path)
    for status, finished in ((None, False), (0, True)):
        (tmp_path / "seeds.json").write_text(json.dumps({"exit_status": status}))
        assert driver._finished(tmp_path) is finished
