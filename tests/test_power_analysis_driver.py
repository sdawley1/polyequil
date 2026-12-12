"""The dense continuations of the power analysis (polyequil.power_analysis.driver).

Run sets are made in code (tests.conftest.make_run_set, whose finished
productions hold a small final.data) and LAMMPS is replaced by a stand-in
that writes what power_analysis.in would leave: a log, a dump without
velocities and the final files. The test marked ``lammps`` makes a tiny
Kremer-Grest set and continues it in LAMMPS; it needs ``lmp`` on PATH.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import entry_points
from pathlib import Path

import h5py
import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil._run import MAX_SEED, output_lock
from polyequil.conventions import (
    IMAGES_FROM_DUMP,
    POWER_ANALYSIS_STAGE,
    POWER_ANALYSIS_TIME_ORIGIN,
    RESPONSE_TEMPERATURE_TOLERANCE,
)
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import FormatError, ValidationError
from polyequil.io.lammps import convert_lammps, read_data, read_log
from polyequil.isothermal_compressibility import driver as kappa_driver
from polyequil.melts import runset
from polyequil.melts.cell.build_melt import write_data
from polyequil.orientational_susceptibility import driver as chi_driver
from polyequil.power_analysis import driver
from polyequil.trajectory import Trajectory
from tests.conftest import (
    MELT_MODELS,
    SMALL_MELT,
    STAGES,
    lammps_settings,
    make_run_set,
    passed_variables,
    with_kg_forcefield,
    with_model_forcefield,
)
from tests.strategies import equal_chain_frames

HERE = Path(driver.__file__).resolve().parent
SHORT = ["--run-time", "2", "--dump-every", "0.5", "--thermo-every", "0.1"]

# Stands in for LAMMPS under power_analysis.in: records its variables (and
# its working directory in $FAKE_CALLS), fails where $FAKE_FAIL names a part
# of its directory, and otherwise logs the parent's step ($FAKE_PARENT_STEP,
# default 2000), a thermo block at the thermostat's temperature times
# $FAKE_TEMPERATURE_FACTOR, and dumps every dumpevery steps the parent's
# final.data (the production's last frame, beside the restart) without
# velocities, as LAMMPS would from read_restart; then the final files, and
# exits with $FAKE_EXIT (default 0). The thermo line of step 0 repeats the
# last line of the parent's log.production.lammps, if there is one, as a
# continuation of the same state does; where $FAKE_WRONG_ANGLE names a part
# of the directory its E_angle is 0 instead (another k_theta). Where
# $FAKE_NO_TEMP does, the log has no Temp column; where $FAKE_TRUNCATE does,
# the dump ends inside its last frame.
FAKE_LAMMPS = """#!{python}
import os, sys
from pathlib import Path
from polyequil.io.lammps import read_data, read_log
def here(name):
    return bool(os.environ.get(name)) and os.environ[name] in str(Path.cwd())
args = sys.argv[1:]
if "-h" in args:
    sys.exit(0)
v = {{args[i + 1]: args[i + 2] for i, w in enumerate(args) if w == "-var"}}
Path("variables.txt").write_text(repr(v))
if os.environ.get("FAKE_CALLS"):
    with open(os.environ["FAKE_CALLS"], "a") as calls:
        calls.write(str(Path.cwd()) + "\\n")
if os.environ.get("FAKE_FAIL") and os.environ["FAKE_FAIL"] in str(Path.cwd()):
    Path("log.lammps").write_text("ERROR: something\\n")
    sys.exit(1)
data = read_data(Path(v["restart"]).parent / "final.data")
n, dt = data.topology.n_beads, float(v["dt"])
nsteps, every = int(v["nsteps"]), int(v["dumpevery"])
temp = float(v["temp"]) * float(os.environ.get("FAKE_TEMPERATURE_FACTOR", "1"))
log = ["polyequil-power-analysis: parent step "
       + os.environ.get("FAKE_PARENT_STEP", "2000")]
names = ["Step", "Time", "Temp", "Press", "Pxx", "Pyy", "Pzz", "Pxy", "Pxz", "Pyz",
         "PotEng", "KinEng", "E_bond", "E_angle", "Density"]
row = {{"press": 5.0, "pxx": 5.0, "pyy": 5.0, "pzz": 5.0, "pxy": 0.0, "pxz": 0.0,
       "pyz": 0.0, "poteng": 1.0, "kineng": 1.5, "e_bond": 1.0, "e_angle": 1.0,
       "density": 0.85}}
parent = Path(v["restart"]).parent / "log.production.lammps"
first = dict(row)
if parent.exists():
    last = read_log(parent)
    first.update({{k: float(last[k][-1]) for k in row if k in last}})
if here("FAKE_WRONG_ANGLE"):
    first["e_angle"] = 0.0
if here("FAKE_NO_TEMP"):
    names[2] = "Tmp"
log += [" ".join(names)]
for step in range(0, nsteps + 1, int(v["thermoevery"])):
    values = first if step == 0 else row
    log.append(f"{{step}} {{step * dt}} {{temp}} "
               + " ".join(repr(float(values[k])) for k in row))
log += ["Loop time of 1 on 1 procs", "Total wall time: 0:00:00", ""]
Path("log.lammps").write_text("\\n".join(log))
lo, hi = data.box.lo, data.box.hi
head = "ITEM: BOX BOUNDS pp pp pp\\n" + "".join(
    f"{{float(a)!r}} {{float(b)!r}}\\n" for a, b in zip(lo, hi))
rows = "".join(
    f"{{i + 1}} {{data.topology.chain_id[i] + 1}} 1 "
    + " ".join(repr(float(c)) for c in data.positions[i]) + " "
    + " ".join(str(int(c)) for c in data.images[i]) + "\\n" for i in range(n))
with open("traj.lammpstrj", "w") as dump:
    for step in range(0, nsteps + 1, every):
        dump.write(f"ITEM: TIMESTEP\\n{{step}}\\nITEM: NUMBER OF ATOMS\\n{{n}}\\n"
                   + head + "ITEM: ATOMS id mol type x y z ix iy iz\\n" + rows)
    if here("FAKE_TRUNCATE"):
        dump.write("ITEM: TIMESTEP\\n")
Path("final.data").write_text("data")
Path("final.restart").write_text("restart")
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
"""

# The last thermo line of every parent production (its log.production.lammps):
# the state of final.restart, which the continuation's step 0 must repeat.
PARENT_ROW = {"pxx": 4.687048, "pyy": 4.6, "pzz": 4.7, "poteng": 21.505859,
              "e_bond": 19.2, "e_angle": 0.73832}  # fmt: skip


def write_parent_logs(set_dir, step=2000):
    """Give every finished production a log.production.lammps ending at step."""
    header = "Step Time Temp Press " + " ".join(PARENT_ROW)
    for restart in set_dir.rglob(runset.RESTART):
        if "power_analysis" in restart.parts:
            continue
        rows = [f"{s} {s * 0.01} 1.0 5.0 " + " ".join(map(repr, PARENT_ROW.values()))
                for s in (step - 100, step)]  # fmt: skip
        text = "\n".join([header, *rows, "Loop time of 1 on 1 procs", ""])
        (restart.parent / runset.PRODUCTION_LOG).write_text(text)


def fake_set(tmp_path, replicas=4, **options):
    """A made run set (Kremer-Grest unless ``options`` say otherwise) and a
    stand-in for LAMMPS."""
    set_dir = make_run_set(tmp_path / "set", replicas=range(replicas), **options)
    write_parent_logs(set_dir)
    fake = tmp_path / "fake_lammps"
    fake.write_text(FAKE_LAMMPS.format(python=sys.executable))
    fake.chmod(0o755)
    return set_dir, fake


def run(set_dir, fake, *arguments, env=None):
    """Run the command on a set with short times; return the finished process."""
    command = [sys.executable, "-m", "polyequil.power_analysis.driver"]
    command += [str(set_dir), "--lammps", str(fake), *SHORT, *arguments]
    return subprocess.run(command, capture_output=True, text=True, env=env)


def env_with(**values):
    return {**os.environ, **values}


def manifest(out):
    """The manifest, read as strict JSON (no NaN or Infinity)."""
    return json.loads((out / driver.MANIFEST).read_text(), parse_constant=pytest.fail)


# ============================================================
# times, seeds and names
# ============================================================


def test_times_become_whole_numbers_of_steps():
    assert driver.whole_steps(0.5, 0.01) == 50
    assert driver.whole_steps(0.5, 0.005) == 100
    assert driver.whole_steps(500.0, 0.01) == 50_000
    assert driver.whole_steps(0.1, 0.004) == 25  # 0.1 / 0.004 = 25.000000000000004


@given(
    st.sampled_from([0.01, 0.005, 0.004, 0.002, 0.0025, 0.001]),
    st.integers(1, 10**7),
)
def test_a_whole_number_of_steps_is_recovered(dt, steps):
    assert driver.whole_steps(steps * dt, dt) == steps


@given(
    st.sampled_from([0.01, 0.005, 0.004, 0.002]),
    st.integers(1, 10**6),
    st.sampled_from([0.25, 0.5, 0.75]),
)
def test_a_time_between_two_steps_is_refused(dt, steps, part):
    with pytest.raises(ValidationError, match="whole number of steps"):
        driver.whole_steps((steps + part) * dt, dt)


@pytest.mark.parametrize("time", [0.0, -0.5, float("nan"), float("inf"), 0.004])
def test_a_time_shorter_than_a_step_or_not_finite_is_refused(time):
    with pytest.raises(ValidationError, match=r"time|step"):
        driver.whole_steps(time, 0.01)


@pytest.mark.parametrize("dt", [0.0, -0.01, float("nan")])
def test_a_timestep_that_is_not_positive_is_refused(dt):
    with pytest.raises(ValidationError, match="timestep"):
        driver.whole_steps(0.5, dt)


def test_frame_steps_of_the_defaults():
    steps = driver.frame_steps(500.0, 0.5, 1.0, 0.01)
    assert steps == {"nsteps": 50_000, "dumpevery": 50, "thermoevery": 100}
    assert steps["nsteps"] // steps["dumpevery"] + 1 == 1001  # frames
    assert driver.frame_steps(500.0, 0.5, 1.0, 0.005)["dumpevery"] == 100


@given(
    st.sampled_from([0.01, 0.005, 0.004]),
    st.integers(1, 1000),
    st.integers(1, 50),
    st.integers(1, 50),
)
def test_the_frame_grid_ends_at_the_end_of_the_run(dt, frames, dump, thermo):
    run_time = frames * dump * thermo * dt
    steps = driver.frame_steps(run_time, dump * dt, thermo * dt, dt)
    assert steps["nsteps"] % steps["dumpevery"] == 0
    assert steps["nsteps"] // steps["dumpevery"] + 1 == frames * thermo + 1
    assert steps["nsteps"] % steps["thermoevery"] == 0


def test_a_run_that_is_not_a_whole_number_of_frame_intervals_is_refused():
    with pytest.raises(ValidationError, match="dumpevery"):
        driver.frame_steps(1.0, 0.3, 0.1, 0.01)
    with pytest.raises(ValidationError, match="thermoevery"):
        driver.frame_steps(1.0, 0.5, 0.3, 0.01)


@given(st.integers(0, 2**32 - 1), st.integers(0, 999), st.none() | st.integers(0, 5))
def test_seeds_are_valid_distinct_and_not_another_commands(root, replica, stage):
    seed = driver.langevin_seed(root, replica, stage)
    assert 1 <= seed <= MAX_SEED
    assert seed == driver.langevin_seed(root, replica, stage)  # a function of these
    assert seed != driver.langevin_seed(root, replica + 1, stage)
    # with the same root seed, never the seed of a chi or kappa-t run of the
    # replica: with equal seeds the h = 0 run would be this trajectory
    assert seed not in {chi_driver.langevin_seed(root, replica, k, stage)
                        for k in range(7)}  # fmt: skip
    assert seed not in {kappa_driver.langevin_seed(root, replica, s, k, stage)
                        for s in range(3) for k in range(5)}  # fmt: skip


def test_a_seed_is_drawn_from_its_key():
    assert driver.langevin_seed(0, 3) == driver.response_seed(0, (driver.SEED_KEY, 3))
    assert driver.langevin_seed(0, 3, 1) == driver.response_seed(
        0, (driver.SEED_KEY, 3), 1
    )


def test_run_directories_and_names_follow_the_production(tmp_path):
    kg = runset.productions(make_run_set(tmp_path / "N20_kg", replicas=[2]))[0]
    assert driver.run_directory(kg) == kg.replica / "power_analysis"
    assert driver.trajectory_name(kg) == "N20_kg_rep002_power_analysis.h5"
    grest_set = make_run_set(tmp_path / "g", model="grest", replicas=[0])
    grest = runset.productions(grest_set)[0]
    assert driver.run_directory(grest) == grest.replica / "T0.5" / "power_analysis"
    assert driver.trajectory_name(grest) == "g_rep000_T0.5_power_analysis.h5"


def test_the_parent_step_is_read_from_the_log(tmp_path):
    log = tmp_path / "log.lammps"
    log.write_text("LAMMPS\npolyequil-power-analysis: parent step 2000000\nStep\n")
    assert driver.parent_step(log) == 2_000_000
    log.write_text("LAMMPS\nStep Temp\n0 1.0\n")
    with pytest.raises(FormatError, match="parent step"):
        driver.parent_step(log)


# ============================================================
# the converter takes a dump without velocities
# ============================================================


@settings(deadline=None, max_examples=20)
@given(equal_chain_frames())
def test_a_dump_without_velocities_converts_bit_exactly(frame):
    """id mol type x y z ix iy iz: the columns of power_analysis.in. Stored
    positions and the dump's image flags, no velocities, no bond rebuild."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        n_chains = frame.topology.n_chains
        unwrapped = frame.unwrapped().reshape(n_chains, -1, 3) - frame.box.lo
        write_data(root / "c.data", unwrapped, frame.box.lengths)
        bounds = "".join(
            f"{float(a)!r} {float(b)!r}\n"
            for a, b in zip(frame.box.lo, frame.box.hi, strict=True)
        )
        rows = "".join(
            f"{i + 1} {frame.topology.chain_id[i] + 1} 1 "
            + " ".join(repr(float(c)) for c in frame.positions[i])
            + " "
            + " ".join(str(int(c)) for c in frame.images[i])
            + "\n"
            for i in range(frame.topology.n_beads)
        )
        text = "".join(
            f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n"
            f"{frame.topology.n_beads}\nITEM: BOX BOUNDS pp pp pp\n{bounds}"
            "ITEM: ATOMS id mol type x y z ix iy iz\n" + rows
            for step in (0, 50)
        )
        (root / "c.dump").write_text(text)
        out = convert_lammps(root / "c.data", root / "c.dump", root / "c.h5", dt=0.01)
        trajectory = Trajectory(out)
        assert trajectory.header.images_source == IMAGES_FROM_DUMP
        assert trajectory.times.tolist() == [0.0, 0.5]
        stored = trajectory.frame(1)
        assert stored.velocities is None
        assert np.array_equal(stored.positions, frame.positions)
        assert np.array_equal(stored.images, frame.images)
        with h5py.File(out, "r") as h5:
            assert "velocities" not in h5["frames"]


# ============================================================
# power_analysis.in: the ensemble of the production
# ============================================================


def lammps_lines(text):
    """The commands of a LAMMPS text: no comments, single spaces."""
    lines = [line.split("#")[0].split() for line in text.splitlines()]
    return [" ".join(words) for words in lines if words]


def test_the_continuation_is_a_resumed_kremer_grest_production():
    """After read_restart, power_analysis.in sets the force field and the
    fixes exactly as production.in does when it resumes from a checkpoint,
    with the temperature and damping time a Kremer-Grest set is read with."""
    production = (STAGES / "production.in").read_text()
    resumed = lammps_lines(with_kg_forcefield(production))
    start = resumed.index("bond_style fene")
    assert resumed[start - 1] == '"read_restart ${checkpoint}" &'
    model = [line.removesuffix(" &").strip('"') for line in resumed[start : start + 13]]
    assert model[11:] == [
        "fix integrate all nve",
        "fix thermostat all langevin 1.0 1.0 2.0 ${lseed} zero yes",
    ]
    text = with_model_forcefield((HERE / "power_analysis.in").read_text(), "kg")
    text = text.replace("${temp}", repr(runset.KG_TEMPERATURE))
    text = text.replace("${tdamp}", repr(runset.KG_DAMPING))
    mine = lammps_lines(text)
    start = mine.index("bond_style fene")
    assert mine[start - 1] == "read_restart ${restart}"
    assert mine[start : start + len(model)] == model


@pytest.mark.parametrize("model", ["grest", "hsu_kremer"])
def test_the_continuation_is_the_production_of_a_switch_on_model(model):
    """For a model with a switch-on the production is stages/nvt.in."""
    production = with_model_forcefield((STAGES / "nvt.in").read_text(), model)
    mine = with_model_forcefield((HERE / "power_analysis.in").read_text(), model)
    assert lammps_settings(mine) == lammps_settings(production)


@pytest.mark.parametrize("model", MELT_MODELS)
def test_the_continuation_dumps_and_logs_as_the_production(model):
    """The production's thermo columns and dump format, minus the velocities;
    the step counter reset after the parent's step is printed; timestep dt."""
    production = lammps_lines((STAGES / "production.in").read_text())
    text = with_model_forcefield((HERE / "power_analysis.in").read_text(), model)
    mine = lammps_lines(text)
    for line in production:
        if line.startswith(("thermo_style", "thermo_modify")):
            assert line in mine
    dump = next(line for line in mine if line.startswith("dump "))
    assert dump == (
        "dump traj all custom ${dumpevery} traj.lammpstrj id mol type x y z ix iy iz"
    )
    assert "dump_modify traj sort id format float %.12g first yes" in mine
    assert "timestep ${dt}" in mine and "thermo ${thermoevery}" in mine
    order = [
        next(i for i, line in enumerate(mine) if line.startswith(word))
        for word in ("read_restart", "print", "reset_timestep 0", "dump ", "run ")
    ]
    assert order == sorted(order)
    assert driver.PARENT_MARK.strip() in mine[order[1]]
    assert mine[-2:] == ["write_data final.data", "write_restart final.restart"]


@pytest.mark.parametrize("model", MELT_MODELS)
def test_every_lammps_variable_is_passed(tmp_path, model):
    text = with_model_forcefield((HERE / "power_analysis.in").read_text(), model)
    code = "\n".join(line.split("#")[0] for line in text.split("\n"))
    used = {word.split("}")[0] for word in code.split("${")[1:]}
    production = runset.productions(make_run_set(tmp_path / "set", model=model))[0]
    forcefield = set(
        runset.forcefield_variables(production, 1.5, driver.LAMMPS_VARIABLES)
    )
    assert set(driver.LAMMPS_VARIABLES) <= used
    assert used <= set(driver.LAMMPS_VARIABLES) | forcefield, used
    assert not set(driver.LAMMPS_VARIABLES) & forcefield


def test_the_header_names_every_variable():
    header = (HERE / "power_analysis.in").read_text().split("\n\n")[0]
    for name in driver.LAMMPS_VARIABLES:
        assert f"  {name} " in header, name


# ============================================================
# the command
# ============================================================


def test_command_continues_every_finished_production(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    done = run(set_dir, fake)
    assert done.returncode == 0, done.stderr
    assert "4 productions, 4 runs to do, 200 steps each" in done.stdout
    out = set_dir / "power_analysis"
    record = manifest(out)
    assert record["schema"] == driver.MANIFEST_SCHEMA == 1
    assert record["set"] == str(set_dir.resolve())
    assert (record["model"], record["temperature"], record["timestep"]) == (
        "kg", 1.0, 0.01,
    )  # fmt: skip
    assert record["replicas"] == ["rep000", "rep001", "rep002", "rep003"]
    names = [f"rep{k:03d}/power_analysis/set_rep{k:03d}_power_analysis.h5"
             for k in range(4)]  # fmt: skip
    assert record["trajectories"] == names
    assert record["frames"] == {"count": 5, "every": 0.5, "first": 0.0, "last": 2.0}
    assert record["conventions"]["stage"] == POWER_ANALYSIS_STAGE
    assert record["conventions"]["seed_scheme"] == driver.SEED_SCHEME
    options = json.loads((out / "options.json").read_text())
    assert record["options"] == options
    assert options == {
        "run_time": 2.0, "dump_every": 0.5, "thermo_every": 0.1, "dt": 0.01,
        "ktheta": 1.5, "root_seed": driver.ROOT_SEED, "model": "kg",
        "temperature": 1.0,
    }  # fmt: skip
    assert tuple(options) == driver.RECORDED_OPTIONS
    assert record["temperature_check"]["within_tolerance"] is True
    for k, parent in enumerate(record["parents"]):
        replica = set_dir.resolve() / f"rep{k:03d}"
        restart = replica / runset.RESTART
        check = parent.pop("parent_check")
        assert check["within_tolerance"] is True
        assert check["log"] == f"rep{k:03d}/{runset.PRODUCTION_LOG}"
        assert check["step"] == [2000, 2000]
        assert parent == {
            "replica": f"rep{k:03d}",
            "root_seed": 1000 + k,
            "langevin_seed": driver.langevin_seed(driver.ROOT_SEED, k),
            "restart": str(restart),
            "restart_sha256": hashlib.sha256(restart.read_bytes()).hexdigest(),
            "step": 2000,
            "time": 20.0,
        }


def test_runs_get_the_productions_settings_and_new_seeds(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake).returncode == 0
    passed = passed_variables(set_dir)
    assert sorted(passed) == [f"rep{k:03d}/power_analysis" for k in range(4)]
    replica = set_dir.resolve() / "rep003"
    v = passed["rep003/power_analysis"]
    assert v["restart"] == str(replica / "final.restart")
    assert (v["temp"], v["tdamp"], v["dt"]) == ("1.0", "2.0", "0.01")
    assert (v["nsteps"], v["dumpevery"], v["thermoevery"]) == ("200", "50", "10")
    assert v["lseed"] == str(driver.langevin_seed(driver.ROOT_SEED, 3))
    assert Path(v["model"]) == runset.MODELS / "kg"
    assert v["ktheta"] == "1.5"
    seeds = {passed[name]["lseed"] for name in passed}
    assert len(seeds) == 4


def test_trajectories_keep_the_parents_root_seed_and_step(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake).returncode == 0
    record = manifest(set_dir / "power_analysis")
    paths = [set_dir / name for name in record["trajectories"]]
    ensemble = TrajectoryEnsemble(paths)
    assert len(ensemble) == 4
    first = Trajectory(paths[0])
    assert first.times.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert first.frame(0).velocities is None
    attrs = first.attrs
    assert attrs["root_seed"] == 1000  # the parent's: never a new replica
    assert attrs["replica_index"] == 0
    assert attrs["power_analysis_seed"] == driver.langevin_seed(driver.ROOT_SEED, 0)
    assert attrs["power_analysis_parent_step"] == 2000
    assert attrs["power_analysis_parent_time"] == 20.0
    assert attrs["model"] == "kg" and attrs["temperature"] == 1.0
    assert attrs["k_theta"] == 1.5
    assert attrs["time_origin"] == POWER_ANALYSIS_TIME_ORIGIN
    # the first frame is the parent's last (the stand-in dumps final.data)
    parent = read_data(set_dir / "rep000" / runset.FINAL_DATA)
    assert np.array_equal(first.frame(0).positions, parent.positions)
    # a continuation and its parent are not independent replicas
    shutil.copy(paths[0], tmp_path / "parent.h5")
    with pytest.raises(ValidationError, match="root_seed"):
        TrajectoryEnsemble([tmp_path / "parent.h5", paths[0]])


def test_a_second_invocation_runs_nothing(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    calls = tmp_path / "calls.txt"
    assert run(set_dir, fake, env=env_with(FAKE_CALLS=str(calls))).returncode == 0
    assert len(calls.read_text().splitlines()) == 4
    again = run(set_dir, fake, env=env_with(FAKE_CALLS=str(calls)))
    assert again.returncode == 0, again.stderr
    assert "0 runs to do" in again.stdout
    assert len(calls.read_text().splitlines()) == 4
    assert manifest(set_dir / "power_analysis")["replicas"][0] == "rep000"


def test_other_options_are_refused_before_any_run(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake).returncode == 0
    calls = tmp_path / "calls.txt"
    refused = run(
        set_dir, fake, "--root-seed", "5", env=env_with(FAKE_CALLS=str(calls))
    )
    assert refused.returncode == 1
    assert "other options" in refused.stderr and "root_seed" in refused.stderr
    assert not calls.exists()


def test_the_dump_is_deleted_only_once_the_trajectory_is_written(tmp_path):
    set_dir, fake = fake_set(tmp_path, replicas=2)
    assert run(set_dir, fake).returncode == 0
    run_dir = set_dir / "rep000" / "power_analysis"
    assert (run_dir / "traj.lammpstrj").is_file()
    assert run(set_dir, fake, "--delete-dump").returncode == 0
    assert not (run_dir / "traj.lammpstrj").exists()
    assert (run_dir / "set_rep000_power_analysis.h5").is_file()


def test_a_failed_run_leaves_no_manifest_and_is_run_again(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    failed = run(set_dir, fake, env=env_with(FAKE_FAIL="rep002"))
    assert failed.returncode == 1
    assert "1 runs failed" in failed.stderr and "rep002" in failed.stderr
    assert not (set_dir / "power_analysis" / driver.MANIFEST).exists()
    assert (set_dir / "power_analysis" / "options.json").is_file()
    calls = tmp_path / "calls.txt"
    again = run(set_dir, fake, env=env_with(FAKE_CALLS=str(calls)))
    assert again.returncode == 0, again.stderr
    assert calls.read_text().split() == [
        str(set_dir.resolve() / "rep002" / "power_analysis")
    ]
    assert (set_dir / "power_analysis" / driver.MANIFEST).is_file()


def test_a_run_from_another_parent_or_seed_is_not_reused(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run(set_dir, fake).returncode == 0
    (set_dir / "rep001" / runset.RESTART).write_bytes(b"production done again")
    seeds = set_dir / "rep003" / "power_analysis" / "seeds.json"
    record = json.loads(seeds.read_text())
    seeds.write_text(json.dumps(record | {"langevin_seed": 7}))
    calls = tmp_path / "calls.txt"
    refused = run(set_dir, fake, env=env_with(FAKE_CALLS=str(calls)))
    assert refused.returncode == 1
    assert "rep001" in refused.stderr and "restart_sha256" in refused.stderr
    assert "rep003" in refused.stderr and "langevin_seed" in refused.stderr
    assert "rep000" not in refused.stderr
    assert not calls.exists()
    assert not (set_dir / "power_analysis" / driver.MANIFEST).exists()


def test_unfinished_productions_are_named_and_skipped(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    (set_dir / "rep001" / runset.RESTART).unlink()
    done = run(set_dir, fake)
    assert done.returncode == 0, done.stderr
    assert "not measured" in done.stdout and "rep001" in done.stdout
    assert manifest(set_dir / "power_analysis")["replicas"] == [
        "rep000", "rep002", "rep003",
    ]  # fmt: skip
    assert not (set_dir / "rep001" / "power_analysis").exists()


def test_a_set_without_a_finished_production_is_refused(tmp_path):
    set_dir, fake = fake_set(tmp_path, finished=[])
    refused = run(set_dir, fake)
    assert refused.returncode == 1 and "no finished production" in refused.stderr
    assert not (set_dir / "power_analysis").exists()


def test_a_grest_set_continues_at_its_temperature_and_timestep(tmp_path):
    set_dir, fake = fake_set(tmp_path, model="grest", temperatures=[0.5])
    done = run(set_dir, fake)
    assert done.returncode == 0, done.stderr
    out = set_dir / "power_analysis" / "T0.5"
    record = manifest(out)
    assert (record["model"], record["temperature"], record["timestep"]) == (
        "grest", 0.5, 0.005,
    )  # fmt: skip
    assert record["trajectories"][1] == (
        "rep001/T0.5/power_analysis/set_rep001_T0.5_power_analysis.h5"
    )
    passed = passed_variables(set_dir)
    v = passed["rep001/T0.5/power_analysis"]
    replica = set_dir.resolve() / "rep001"
    assert (v["temp"], v["tdamp"], v["dt"], v["nsteps"]) == ("0.5", "2.0", "0.005",
                                                            "400")  # fmt: skip
    assert v["dumpevery"] == "100"
    assert v["restart"] == str(replica / "T0.5" / "final.restart")
    assert v["tables"] == str(replica / "tables")
    assert v["lseed"] == str(driver.langevin_seed(driver.ROOT_SEED, 1, 0))
    assert Trajectory(set_dir / record["trajectories"][0]).attrs["temperature"] == 0.5


def test_a_stepwise_set_is_continued_at_the_temperature_named(tmp_path):
    set_dir, fake = fake_set(
        tmp_path, model="hsu_kremer", temperatures=[0.8, 0.6], timestep=0.004
    )
    refused = run(set_dir, fake)
    assert refused.returncode == 1 and "--temperature" in refused.stderr
    assert not (set_dir / "power_analysis").exists()
    done = run(set_dir, fake, "--temperature", "0.6")
    assert done.returncode == 0, done.stderr
    assert (set_dir / "rep000" / "T0.6" / "power_analysis").is_dir()
    assert not (set_dir / "rep000" / "T0.8" / "power_analysis").exists()
    assert manifest(set_dir / "power_analysis" / "T0.6")["timestep"] == 0.004


def test_a_dump_interval_off_the_step_grid_is_refused_before_anything(tmp_path):
    """dt = 0.004: 0.5 tau is 125 steps, 0.01 tau is 2.5 steps."""
    set_dir, fake = fake_set(tmp_path, model="grest", timestep=0.004)
    refused = run(set_dir, fake, "--dump-every", "0.01", "--thermo-every", "0.5")
    assert refused.returncode == 1
    assert "whole number of steps" in refused.stderr and "0.01" in refused.stderr
    assert not (set_dir / "power_analysis").exists()


def test_a_temperature_off_the_production_is_reported(tmp_path):
    set_dir, fake = fake_set(tmp_path, replicas=2)
    done = run(set_dir, fake, env=env_with(FAKE_TEMPERATURE_FACTOR="1.1"))
    assert done.returncode == 0, done.stderr
    assert "WARNING" in done.stdout and "+10.0%" in done.stdout
    check = manifest(set_dir / "power_analysis")["temperature_check"]
    assert check["within_tolerance"] is False
    assert check["tolerance"] == RESPONSE_TEMPERATURE_TOLERANCE


def test_a_locked_set_is_refused(tmp_path):
    set_dir, fake = fake_set(tmp_path, replicas=2)
    with output_lock(set_dir.resolve() / "power_analysis"):
        refused = run(set_dir, fake)
    assert refused.returncode == 1 and "in use" in refused.stderr
    assert not (set_dir / "power_analysis" / "options.json").exists()


def test_a_path_with_white_space_is_refused(tmp_path):
    set_dir = make_run_set(tmp_path / "with space" / "set", replicas=[0, 1])
    _, fake = fake_set(tmp_path, replicas=1)
    refused = run(set_dir, fake)
    assert refused.returncode == 1 and "white space" in refused.stderr
    assert not (set_dir / "power_analysis").exists()


def test_a_ktheta_other_than_the_sets_is_refused(tmp_path):
    set_dir, fake = fake_set(tmp_path, replicas=2)
    refused = run(set_dir, fake, "--ktheta", "0.0")
    assert refused.returncode == 1 and "--ktheta" in refused.stderr
    assert run(set_dir, fake, "--ktheta", "1.5").returncode == 0


def test_one_refused_set_does_not_stop_the_others(tmp_path):
    good, fake = fake_set(tmp_path, replicas=2)
    bad = make_run_set(tmp_path / "bad", replicas=[0], finished=[])
    command = [sys.executable, "-m", "polyequil.power_analysis.driver"]
    command += [str(bad), str(good), "--lammps", str(fake), *SHORT]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 1 and "bad" in done.stderr
    assert (good / "power_analysis" / driver.MANIFEST).is_file()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--run-time", "0"], "--run-time"),
        (["--dump-every", "-1"], "--dump-every"),
        (["--thermo-every", "nan"], "--thermo-every"),
        (["--root-seed", "-1"], "--root-seed"),
        (["--jobs", "0"], "--jobs"),
        (["--lammps", "no-such-lammps-here"], "LAMMPS not found"),
    ],
)
def test_bad_options_are_usage_errors(tmp_path, capsys, arguments, message):
    set_dir = make_run_set(tmp_path / "set", replicas=[0])
    fake = tmp_path / "fake_lammps"
    fake.write_text(FAKE_LAMMPS.format(python=sys.executable))
    fake.chmod(0o755)
    with pytest.raises(SystemExit) as stop:
        driver.main([str(set_dir), "--lammps", str(fake), *arguments])
    assert stop.value.code == 2
    assert message in capsys.readouterr().err
    assert not (set_dir / "power_analysis").exists()


def test_help_states_the_defaults_and_the_layout(capsys):
    with pytest.raises(SystemExit):
        driver.main(["--help"])
    out = capsys.readouterr().out
    assert out.startswith("usage: polyequil-power-analysis")
    for word in ("--run-time", "--dump-every", "--thermo-every", "--delete-dump",
                 "rep<NNN>/power_analysis", "power_analysis.json", "root_seed",
                 "final.restart"):  # fmt: skip
        assert word in out, word


def test_the_entry_point_resolves():
    (script,) = entry_points(group="console_scripts", name="polyequil-power-analysis")
    assert script.value == "polyequil.power_analysis.driver:main"
    assert script.load() is driver.main


def test_the_cli_signature_is_the_contract_of_the_study_driver():
    """The command-line contract: job scripts write these options."""
    actions = {
        option: action
        for action in driver._parser()._actions
        for option in action.option_strings
    }
    expected = {
        "--temperature": None, "--run-time": driver.RUN_TIME,
        "--dump-every": driver.DUMP_EVERY, "--thermo-every": driver.THERMO_EVERY,
        "--dt": None, "--ktheta": None, "--root-seed": driver.ROOT_SEED,
        "--lammps": "lmp", "--jobs": None, "--delete-dump": False,
    }  # fmt: skip
    assert {name: actions[name].default for name in expected} == expected
    assert (driver.RUN_TIME, driver.DUMP_EVERY, driver.THERMO_EVERY) == (
        500.0, 0.5, 1.0,
    )  # fmt: skip


# ============================================================
# review fixes: reuse, stale files, logs, the parent's state
# ============================================================


def test_regression_D108_a_run_on_another_time_grid_is_not_reused(tmp_path):
    """D-108: with options.json gone, a run made on another frame grid was
    reused and the manifest described a grid the files do not hold."""
    set_dir, fake = fake_set(tmp_path, replicas=2)
    assert run(set_dir, fake).returncode == 0
    shutil.rmtree(set_dir / "power_analysis")
    calls = tmp_path / "calls.txt"
    finer = [*SHORT[:2], "--dump-every", "0.25", *SHORT[4:]]
    command = [sys.executable, "-m", "polyequil.power_analysis.driver"]
    command += [str(set_dir), "--lammps", str(fake), *finer]
    refused = subprocess.run(
        command, capture_output=True, text=True, env=env_with(FAKE_CALLS=str(calls))
    )
    assert refused.returncode == 1
    assert "dumpevery" in refused.stderr and "(50, 25)" in refused.stderr
    assert "remove" in refused.stderr and "--out" not in refused.stderr
    assert str(set_dir.resolve() / "rep000" / "power_analysis") in refused.stderr
    assert not calls.exists()
    assert not (set_dir / "power_analysis" / driver.MANIFEST).exists()


@example(recorded={"dumpevery": 50}, expected={"dumpevery": 25})
@given(
    st.dictionaries(
        st.sampled_from(["nsteps", "dumpevery", "dt", "lseed"]), st.integers(0, 3)
    ),
    st.dictionaries(
        st.sampled_from(["nsteps", "dumpevery", "dt", "lseed"]), st.integers(0, 3)
    ),
)
def test_reuse_compares_every_expected_field(recorded, expected):
    """Generalizes D-108: a run differs in exactly the expected fields whose
    recorded value is another, a missing one included."""
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "seeds.json").write_text(json.dumps(recorded))
        mismatch = driver._reuse_mismatch(Path(folder), expected)
    assert set(mismatch) == {k for k in expected if recorded.get(k) != expected[k]}
    assert all(mismatch[k] == (recorded.get(k), expected[k]) for k in mismatch)


def test_other_options_name_what_to_remove(tmp_path):
    set_dir, fake = fake_set(tmp_path, replicas=2)
    assert run(set_dir, fake).returncode == 0
    refused = run(set_dir, fake, "--thermo-every", "0.5")
    assert refused.returncode == 1 and "--out" not in refused.stderr
    out = set_dir.resolve() / "power_analysis"
    assert f"remove {out / 'options.json'}" in refused.stderr
    assert "rep*/power_analysis" in refused.stderr


def test_regression_D109_a_redone_run_does_not_keep_the_old_trajectory(tmp_path):
    """D-109: a run redone after its parent changed kept the HDF5 of the run
    before, continued from the old production."""
    set_dir, fake = fake_set(tmp_path, replicas=1)
    assert run(set_dir, fake).returncode == 0
    (set_dir / "rep000" / runset.RESTART).write_bytes(b"production done again")
    write_parent_logs(set_dir, step=9000)
    run_dir = set_dir / "rep000" / "power_analysis"
    for name in (runset.RESTART, "seeds.json", "log.lammps"):
        (run_dir / name).unlink()
    again = run(set_dir, fake, env=env_with(FAKE_PARENT_STEP="9000"))
    assert again.returncode == 0, again.stderr
    attrs = Trajectory(run_dir / "set_rep000_power_analysis.h5").attrs
    assert attrs["power_analysis_parent_step"] == 9000
    sha = hashlib.sha256(b"production done again").hexdigest()
    assert attrs["power_analysis_restart_sha256"] == sha


def test_a_trajectory_from_another_run_is_refused(tmp_path):
    set_dir, fake = fake_set(tmp_path, replicas=2)
    assert run(set_dir, fake).returncode == 0
    name = "rep{}/power_analysis/set_rep{}_power_analysis.h5"
    shutil.copy(
        set_dir / name.format("001", "001"), set_dir / name.format("000", "000")
    )
    refused = run(set_dir, fake)
    assert refused.returncode == 1
    assert "power_analysis_seed" in refused.stderr and "remove" in refused.stderr


@example(attrs={"power_analysis_seed": 1}, expected={"power_analysis_seed": 2})
@given(
    st.dictionaries(
        st.sampled_from(["power_analysis_seed", "dt", "replica_index"]),
        st.integers(0, 3),
    ),
    st.dictionaries(
        st.sampled_from(["power_analysis_seed", "dt", "replica_index"]),
        st.integers(0, 3),
    ),
)
@settings(deadline=None, max_examples=30)
def test_a_trajectory_differs_in_exactly_the_attributes_that_differ(attrs, expected):
    """Generalizes D-109 on the HDF5 a run would reuse."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "t.h5"
        with h5py.File(path, "w") as h5:
            h5.attrs.update(attrs)
        mismatch = driver._trajectory_mismatch(path, expected)
    assert set(mismatch) == {k for k in expected if attrs.get(k) != expected[k]}


def test_regression_D110_a_log_without_temp_names_it_and_other_sets_run(tmp_path):
    """D-110: a log without a Temp column ended the command in a KeyError
    traceback, and the sets after it were never run."""
    bad, fake = fake_set(tmp_path / "a", replicas=1)
    good = make_run_set(tmp_path / "good", replicas=[0])
    command = [sys.executable, "-m", "polyequil.power_analysis.driver"]
    command += [str(bad), str(good), "--lammps", str(fake), *SHORT]
    done = subprocess.run(
        command, capture_output=True, text=True,
        env=env_with(FAKE_NO_TEMP=str(bad.resolve())),
    )  # fmt: skip
    assert done.returncode == 1 and "Traceback" not in done.stderr
    assert "no thermo column temp" in done.stderr and "log.lammps" in done.stderr
    assert (good / "power_analysis" / driver.MANIFEST).is_file()


@example(missing="temp")
@given(st.sampled_from(["temp", "poteng", "e_bond", "e_angle", "pxx", "pzz"]))
def test_every_column_a_run_is_checked_on_is_required(missing):
    """Generalizes D-110: a log that lacks any column read is a FormatError."""
    names = {
        "temp": "Temp",
        "poteng": "PotEng",
        "e_bond": "E_bond",
        "e_angle": "E_angle",
        "pxx": "Pxx",
        "pyy": "Pyy",
        "pzz": "Pzz",
    }
    columns = [
        "Step",
        *(names[c] for c in ("temp", *driver.STATE_COLUMNS) if c != missing),
    ]
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / "log.lammps"
        rows = [
            " ".join(columns),
            *(" ".join([str(k)] + ["1"] * (len(columns) - 1)) for k in (0, 10)),
        ]
        log.write_text("\n".join([*rows, "Loop time of 1", ""]))
        with pytest.raises(FormatError, match=f"no thermo column {missing}"):
            driver.run_thermo(log)


def test_regression_D111_a_continuation_off_its_parents_state_is_refused(tmp_path):
    """D-111: a wrong --ktheta on a set that records no kappa continued
    another model; step 0 no longer repeats the parent's last thermo line."""
    set_dir, fake = fake_set(tmp_path, replicas=2)
    refused = run(set_dir, fake, env=env_with(FAKE_WRONG_ANGLE="rep001"))
    assert refused.returncode == 1
    assert "rep001" in refused.stderr and "e_angle" in refused.stderr
    assert "rep000" not in refused.stderr.split("e_angle")[0].split("\n")[-1]
    assert "--ktheta" in refused.stderr and "remove" in refused.stderr
    assert not (set_dir / "power_analysis" / driver.MANIFEST).exists()


@example(  # the probe of the science review: N50_k1.5 continued at k_theta 0
    parent={"poteng": 21.505859, "e_angle": 0.73832, "pxx": 4.687048},
    start={"poteng": 20.767538, "e_angle": 0.0, "pxx": 4.6844291},
)
@given(
    st.dictionaries(st.sampled_from(driver.STATE_COLUMNS),
                    st.floats(-100, 100, allow_subnormal=False), min_size=1),
    st.data(),
)  # fmt: skip
def test_the_parent_state_differs_where_a_value_moves_beyond_the_tolerance(
    parent, start
):
    """Generalizes D-111: a column mismatches if and only if its values
    differ by more than STATE_TOLERANCE relatively (of the larger, with a
    floor of 1 for values near 0)."""
    if isinstance(start, dict):
        values = start
    else:
        values = {k: start.draw(st.sampled_from([v, v * (1 + 1e-9), v + 1e-3, -v]))
                  for k, v in parent.items()}  # fmt: skip
    differ = driver.state_mismatch(parent, values)
    tolerance = driver.STATE_TOLERANCE
    expected = {
        k for k in parent
        if abs(parent[k] - values[k]) > tolerance * max(abs(parent[k]),
                                                       abs(values[k]), 1.0)
    }  # fmt: skip
    assert set(differ) == expected


def test_a_parent_without_a_production_log_is_recorded_not_refused(tmp_path):
    set_dir, fake = fake_set(tmp_path, replicas=2)
    (set_dir / "rep001" / runset.PRODUCTION_LOG).unlink()
    done = run(set_dir, fake)
    assert done.returncode == 0, done.stderr
    record = manifest(set_dir / "power_analysis")
    assert record["parents"][1]["parent_check"]["within_tolerance"] is None
    assert record["parent_check"]["unchecked"] == ["rep001"]
    assert "not checked" in done.stdout


def test_regression_D107_a_relative_lammps_path_is_made_absolute(tmp_path):
    """D-107: --lammps ./lmp passed the check, then every run, started in its
    own directory, could not find it."""
    set_dir, _ = fake_set(tmp_path, replicas=1)
    command = [sys.executable, "-m", "polyequil.power_analysis.driver"]
    command += [str(set_dir), "--lammps", "./fake_lammps --flag", *SHORT]
    done = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr


@example(name="./lmp")
@given(st.sampled_from(["./lmp", "bin/lmp", "lmp", "../x/lmp"]))
def test_a_lammps_command_with_a_directory_becomes_absolute(name):
    """Generalizes D-107: a command with a directory part is resolved; a bare
    name is left to PATH, as the shell would."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder) / "a" / "b"
        executable = (root / name).resolve()
        executable.parent.mkdir(parents=True, exist_ok=True)
        root.mkdir(parents=True, exist_ok=True)
        executable.write_text("#!/bin/sh\n")
        executable.chmod(0o755)
        before = Path.cwd()
        os.chdir(root)
        try:
            command = driver._absolute_command(f"{name} -sf opt")
        finally:
            os.chdir(before)
    words = command.split()
    assert words[1:] == ["-sf", "opt"]
    assert words[0] == (str(executable) if "/" in name else name)


def test_regression_D112_a_run_that_exited_non_zero_is_run_again(tmp_path):
    """D-112: a run that wrote everything and then exited 3 was failed once,
    then taken as finished by the next invocation."""
    set_dir, fake = fake_set(tmp_path, replicas=2)
    assert run(set_dir, fake, env=env_with(FAKE_EXIT="3")).returncode == 1
    calls = tmp_path / "calls.txt"
    again = run(set_dir, fake, env=env_with(FAKE_CALLS=str(calls)))
    assert again.returncode == 0, again.stderr
    assert len(calls.read_text().splitlines()) == 2


@example(status=3)
@given(st.one_of(st.none(), st.integers(-9, 9)))
def test_a_run_is_finished_only_with_exit_status_0(status):
    """Generalizes D-112."""
    with tempfile.TemporaryDirectory() as folder:
        run_dir = Path(folder)
        (run_dir / runset.RESTART).write_text("restart")
        (run_dir / "log.lammps").write_text("Total wall time: 0:00:01\n")
        if status is not None:
            (run_dir / "seeds.json").write_text(json.dumps({"exit_status": status}))
        assert driver._finished(run_dir) is (status == 0)


def test_good_runs_are_converted_though_another_fails(tmp_path):
    """Each run is converted, and with --delete-dump its dump removed, by its
    own worker: one failed run does not keep the others' dumps."""
    set_dir, fake = fake_set(tmp_path, replicas=3)
    failed = run(set_dir, fake, "--delete-dump", env=env_with(FAKE_FAIL="rep001"))
    assert failed.returncode == 1
    good = set_dir / "rep000" / "power_analysis"
    assert (good / "set_rep000_power_analysis.h5").is_file()
    assert not (good / "traj.lammpstrj").exists()


def test_a_dump_that_cannot_be_converted_names_the_remedy(tmp_path):
    set_dir, fake = fake_set(tmp_path, replicas=1)
    refused = run(set_dir, fake, "--delete-dump", env=env_with(FAKE_TRUNCATE="rep"))
    assert refused.returncode == 1
    run_dir = set_dir.resolve() / "rep000" / "power_analysis"
    assert f"remove {run_dir}" in refused.stderr
    assert (run_dir / "traj.lammpstrj").is_file()  # kept: never deleted first
    assert not list(run_dir.glob("*.tmp"))


def test_times_are_recorded_as_whole_steps(tmp_path):
    set_dir, fake = fake_set(tmp_path, replicas=1)
    assert run(set_dir, fake, "--run-time", "2.0000000001").returncode == 0
    options = json.loads((set_dir / "power_analysis" / "options.json").read_text())
    assert options["run_time"] == 2.0
    assert run(set_dir, fake).returncode == 0  # the same options


def test_a_non_finite_temperature_leaves_no_manifest(tmp_path):
    set_dir, fake = fake_set(tmp_path, replicas=1)
    refused = run(set_dir, fake, env=env_with(FAKE_TEMPERATURE_FACTOR="nan"))
    assert refused.returncode == 1 and "finite" in refused.stderr
    assert not (set_dir / "power_analysis" / driver.MANIFEST).exists()


def test_the_manifest_lists_the_unfinished_replicas(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    (set_dir / "rep002" / runset.RESTART).unlink()
    assert run(set_dir, fake).returncode == 0
    assert manifest(set_dir / "power_analysis")["unfinished"] == ["rep002"]


# ============================================================
# LAMMPS
# ============================================================


def small_kg_set(runs, *arguments):
    """Make one small Kremer-Grest set in LAMMPS (SMALL_MELT without the
    switch-on, which polyequil-kg does not take: DEFECTS.md D-105)."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    at = SMALL_MELT.index("--switch-time")
    small = SMALL_MELT[:at] + SMALL_MELT[at + 2 :]
    command = [sys.executable, "-m", "polyequil.melts.models.kg", "--runs", str(runs)]
    subprocess.run([*command, *small, *arguments], check=True, capture_output=True)
    (set_dir,) = runs.iterdir()
    return set_dir


@pytest.mark.lammps
@pytest.mark.slow
def test_polyequil_power_analysis_continues_a_small_kremer_grest_set(tmp_path):
    """polyequil-kg makes two short replicas; the continuation starts exactly
    at their last state and keeps their temperature."""
    small = ["--replicas", "2", "--production-steps", "2000", "--kappa", "1.5"]
    set_dir = small_kg_set(tmp_path, *small, "--jobs", "1")  # one LAMMPS at a time
    command = [sys.executable, "-m", "polyequil.power_analysis.driver", str(set_dir)]
    command += ["--run-time", "5", "--ktheta", "1.5", "--jobs", "1"]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    record = manifest(set_dir / "power_analysis")
    assert record["frames"] == {"count": 11, "every": 0.5, "first": 0.0, "last": 5.0}
    assert record["temperature_check"]["within_tolerance"] is True
    # step 0 repeats the parent's last thermo line: same state, same force field
    assert record["parent_check"]["unchecked"] == []
    assert all(p["parent_check"]["within_tolerance"] for p in record["parents"])
    for k, name in enumerate(record["trajectories"]):
        trajectory = Trajectory(set_dir / name)
        np.testing.assert_allclose(trajectory.times, np.arange(11) * 0.5)
        parent = read_data(set_dir / f"rep{k:03d}" / runset.FINAL_DATA)
        first = trajectory.frame(0)
        assert np.array_equal(first.images, parent.images)
        np.testing.assert_allclose(first.positions, parent.positions, rtol=1e-11)
        assert record["parents"][k]["step"] == 2000
        thermo = read_log(set_dir / f"rep{k:03d}" / "power_analysis" / "log.lammps")
        assert {"pxy", "poteng", "density"} <= set(thermo)
        assert thermo["step"][-1] == 500
    assert TrajectoryEnsemble([set_dir / n for n in record["trajectories"]])
