"""The branched artifact runs of WP8 (polyequil.artifact_response.driver).

Run sets are made in code (tests.conftest.make_run_set, whose finished
productions hold a small final.data) and LAMMPS is replaced by a stand-in
that writes what relax.in would leave. The test marked ``lammps`` runs a
tiny Kremer-Grest set end to end and needs ``lmp`` on PATH.
"""

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil._run import output_lock, response_seed
from polyequil.artifact_response import driver
from polyequil.artifacts import align, stiffen
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import ARTIFACT_DEFAULT_AMPLITUDES
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.io.lammps import read_data
from polyequil.melts.cell.affine import stretch_factors
from polyequil.melts.cell.build_melt import write_data
from polyequil.topology import linear_chains
from polyequil.trajectory import Trajectory
from tests.conftest import (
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
# peak temperature of 1.25 and a lowest of 0.5.
FAKE_LAMMPS = """#!{python}
import os, sys
from pathlib import Path
from polyequil.io.lammps import read_data
args = sys.argv[1:]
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
for step in range(0, nprod + 1, every):
    log.append(f"{{step}} {{step * dt}} 1.0 5.0 5 5 5 0 0 0 1 1.5 1 1 0.85")
log += [warn] * (fene == "production")
log += ["Loop time of 1 on 1 procs", "Total wall time: 0:00:00", ""]
Path("log.lammps").write_text("\\n".join(log))
fast = min(int(v["fastuntil"]), nprod)
steps = sorted(set(range(0, fast + 1, int(v["dumpevery"])))
               | set(range(0, nprod + 1, int(v["slowevery"]))))
lo, hi = data.box.lo, data.box.hi
head = "ITEM: BOX BOUNDS pp pp pp\\n" + "".join(
    f"{{float(a)!r}} {{float(b)!r}}\\n" for a, b in zip(lo, hi))
rows = "".join(
    f"{{i + 1}} {{data.topology.chain_id[i] + 1}} 1 "
    + " ".join(repr(float(c)) for c in data.positions[i]) + " "
    + " ".join(str(int(c)) for c in data.images[i]) + "\\n" for i in range(n))
with open("traj.lammpstrj", "w") as dump:
    for step in steps:
        dump.write(f"ITEM: TIMESTEP\\n{{step}}\\nITEM: NUMBER OF ATOMS\\n{{n}}\\n"
                   + head
                   + "ITEM: ATOMS id mol type x y z ix iy iz\\n" + rows)
Path("final.data").write_text(Path(v["datafile"]).read_text())
Path("final.restart").write_text("restart")
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
"""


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
    refused = run(set_dir, fake, "--cap", "0.02")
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
    mismatched = driver._reuse_mismatch(run_dir, expected)
    assert set(mismatched) == ({field} if field else set())
    (run_dir / "seeds.json").unlink()
    assert set(driver._reuse_mismatch(run_dir, expected)) == set(expected)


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


@example(files=("final.restart",), marks=0)
@given(
    st.lists(st.sampled_from(["final.restart", "final.data", "log.lammps"]),
             unique=True).map(tuple),
    st.integers(0, 3),
)  # fmt: skip
def test_a_run_is_finished_exactly_with_restart_data_and_staged_log(
    tmp_path_factory, files, marks
):
    run_dir = tmp_path_factory.mktemp("run")
    for name in files:
        text = "restart"
        if name == "log.lammps":
            text = "\n".join("polyequil-artifacts: " + s for s in driver.STAGES[:marks])
        (run_dir / name).write_text(text)
    expected = len(files) == 3 and marks == 3
    assert driver._finished(run_dir) == expected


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
        ["--cap", "0"],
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


def test_one_operator_can_be_run_alone(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake, "--operators", "stiffen").returncode == 0
    names = [b["name"] for b in manifest(set_dir / "artifacts")["branches"]]
    assert names == ["zero0", "zero1", "stiffen+0.1000"]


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
    command += ["--align-amplitudes", "0.1", "--stiffen-amplitudes", "0.2"]
    command += ["--production", "20", "--fast-until", "5", "--slow-every", "5"]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    record = manifest(set_dir / "artifacts")
    assert record["n_chains"] == 40 and record["chain_length"] == 20
    for relax in record["relaxation"].values():
        assert relax["peak_temperature"] < 1.5
    # the relaxation removes part of each artifact on the operator's own scale,
    # and align, whose chain scale relaxes slowly, keeps much of it at t = 0
    chain, chain_error = record["retained"]["align+0.1000"]["chain"]["t0"]
    angle, angle_error = record["retained"]["stiffen+0.2000"]["angle"]["t0"]
    assert 0.03 < chain < 0.1 + 3 * chain_error
    assert angle < 0.2 and chain_error > 0.0 and angle_error > 0.0
    times = [
        tuple(Trajectory(set_dir / "artifacts" / path).times.tolist())
        for paths in record["trajectories"].values()
        for path in paths
    ]
    assert len(set(times)) == 1 and times[0][0] == 0.0
