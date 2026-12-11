"""Tests of the LAMMPS files of the stages: productions, switch-on, history.

The files of src/polyequil/melts/stages (switch_on.in, stage.in,
stage_resume.in, nvt.in, resume.in, production.in) are run directly with
``lmp``, on a tiny melt and with a stand-in forcefield.in written here
(Kremer-Grest with the Lennard-Jones cutoff at 2.5 sigma), so they do not
depend on a model's folder or on the Python driver. The tests marked
``lammps`` need ``lmp`` on PATH.
"""

import json
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from polyequil.io.lammps import read_log
from polyequil.melts import driver
from polyequil.melts.cell import _data
from tests.conftest import PROTOCOLS, STAGES

WCA = driver.WCA  # the directory of the Kremer-Grest force field

FORCEFIELD = """\
bond_style  fene
bond_coeff  1 30.0 1.5 1.0 1.0
angle_style cosine
angle_coeff 1 ${ktheta}
special_bonds fene
pair_style  lj/cut 2.5
pair_modify shift yes
pair_coeff  * * 1.0 1.0 2.5
neighbor    0.4 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 2.9
"""

# What the driver (or a kg protocol) must pass to each file: the variables a
# file uses and neither defines nor gives a default. A file that includes
# another one of this directory is checked together with it.
PASSED = {
    "switch_on.in": {"model", "lseed", "switchsteps"},
    "production.in": {"wca", "lseed", "checkpoint", "nprod"},
    "stage.in": {"model", "restartin", "restartout", "volfile", "tstart", "tstop"}
    | {"rampsteps", "holdsteps", "avgsteps", "lseed"},
    "nvt.in": {"model", "restartin", "checkpoint", "volume", "temp", "nprod", "lseed"},
    "resume.in": {"nextfile", "model", "restartin", "checkpoint", "volume", "temp"}
    | {"nprod", "lseed"},
}
INCLUDES = {"resume.in": ("nvt.in",)}
# Defaults the contract fixes; the driver may pass any of them.
DEFAULTS = {
    # D-022: the switch-on's damping times have names no protocol file defines
    "switch_on.in": {"press": "0.0", "switchtdamp": "2.0", "dtnpt": "0.005"}
    | {"switchpdamp": "10.0"},
    "stage.in": {"press": "0.0", "tdamp": "2.0", "dtnpt": "0.005"},
    "nvt.in": {"tdamp": "2.0", "dt": "0.01", "checkpointevery": "200000"},
}
N_CHAINS, N_BEADS = 40, 20
SWITCH_STEPS = 4000


# ----- helpers -----


def code(name):
    """The text of one of the directory's files without its comments."""
    text = (STAGES / name).read_text()
    return "\n".join(line.split("#")[0] for line in text.split("\n"))


def lammps(script, cwd, check=True, **variables):
    """Run LAMMPS on a file in cwd with the given variables."""
    command = ["lmp", "-in", str(script), "-nocite", "-screen", "none"]
    for name, value in variables.items():
        command += ["-var", name, str(value)]
    return subprocess.run(command, check=check, capture_output=True, cwd=cwd)


def prepared(root, *extra, kappa=0.0):
    """Build a tiny melt, prepare it with fast_pushoff.in and switch it on.

    Returns the replica directory (holding switchon.restart) and the variables
    every later stage needs.
    """
    replica, model = root / "rep000", root / "model"
    model.mkdir()
    (model / "forcefield.in").write_text(FORCEFIELD)
    command = [sys.executable, "-m", "polyequil.melts.cell.build_melt", str(replica)]
    command += ["--n-beads", str(N_BEADS), "--n-chains", str(N_CHAINS)]
    command += ["--kappa", str(kappa), "--root-seed", "7", *map(str, extra)]
    subprocess.run(command, check=True, capture_output=True)
    seeds = json.loads((replica / "seeds.json").read_text())
    common = {"model": model, "ktheta": kappa}
    lammps(
        PROTOCOLS / "fast_pushoff.in",
        replica,
        wca=WCA,
        nextfile=STAGES / "switch_on.in",
        vseed=seeds["velocity_seed"],
        lseed=seeds["langevin_seed"],
        switchsteps=SWITCH_STEPS,
        **common,
    )
    return replica, common


def stage(replica, common, name, **variables):
    """Run stage.in in a new subdirectory of the replica; return the directory."""
    where = replica / name
    where.mkdir()
    settings = {"restartin": "../switchon.restart", "restartout": "stage.restart"}
    settings |= {"volfile": "volume.txt", "tstart": 1.0, "lseed": 4711}
    lammps(STAGES / "stage.in", where, **common, **(settings | variables))
    return where


def dump_steps(path):
    return [int(s) for s in re.findall(r"ITEM: TIMESTEP\n(\d+)", path.read_text())]


@pytest.fixture(scope="module")
def switched(tmp_path_factory):
    """A flexible melt after the switch-on stage, in a cubic box."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    return prepared(tmp_path_factory.mktemp("switched"))


# ----- the files, without LAMMPS -----


@pytest.mark.parametrize("name", sorted(PASSED))
def test_every_lammps_variable_is_defined(name):
    """Each ${name} or v_name a file uses is defined there or passed to it, and
    the table of passed variables lists nothing the file does not use."""
    text = "\n".join(code(part) for part in (name, *INCLUDES.get(name, ())))
    defined = set(re.findall(r"^\s*\"?variable\s+(\w+)\s", text, re.MULTILINE))
    used = set(re.findall(r"\$\{(\w+)\}", text)) | set(re.findall(r"\bv_(\w+)", text))
    assert used - defined == PASSED[name]
    assert not defined & PASSED[name]
    fixes = set(re.findall(r"^\s*\"?fix\s+(\w+)\s", text, re.MULTILINE))
    assert set(re.findall(r"\bf_(\w+)", text)) <= fixes


@pytest.mark.parametrize("name", sorted(PASSED))
def test_the_header_names_every_variable(name):
    """The header comment of a file lists each variable the file reads."""
    text = (STAGES / name).read_text()
    header = text[: text.index("\n\n")]
    assert all(line.startswith("#") for line in header.split("\n"))
    defaulted = set(re.findall(r"^variable\s+(\w+)\s+index", text, re.MULTILINE))
    own = set(re.findall(r"\$\{(\w+)\}", code(name))) & PASSED[name]
    for variable in (own | defaulted) - {"resume"} | ({"resume"} & defaulted):
        assert re.search(rf"\b{variable}\b", header), variable


@pytest.mark.parametrize(("name", "defaults"), sorted(DEFAULTS.items()))
def test_defaults_are_the_contract_s(name, defaults):
    found = dict(re.findall(r"^variable\s+(\w+)\s+index\s+(\S+)", code(name), re.M))
    assert defaults.items() <= found.items()
    if "pdamp" in found:
        assert float(found["pdamp"]) == 10.0


def test_output_formats_are_kg_s_with_the_volume_added():
    """Thermo columns are kg's production's plus vol; the dump is kg's."""
    kg = (STAGES / "production.in").read_text()
    (thermo,) = re.findall(r"^thermo_style .*$", kg, re.MULTILINE)
    (columns,) = re.findall(r"^dump +traj all custom 1 \S+ (.*)$", kg, re.MULTILINE)
    (modify,) = re.findall(r"^dump_modify traj (sort .*) every", kg, re.MULTILINE)
    for name in ("switch_on.in", "stage.in", "nvt.in"):
        assert f"{thermo} vol\n" in code(name)
    for name in ("stage.in", "nvt.in"):
        (dump,) = re.findall(r"^dump +traj all custom 1 \S+ (.*)$", code(name), re.M)
        assert dump == columns
        assert f"dump_modify traj {modify} every v_dumpnext" in code(name)
    # production (and so a resumed one) checkpoints and finishes as kg's does
    for line in (
        "restart     ${checkpointevery} checkpoint.*.restart",
        "restart     0",
    ):
        assert line in kg and line in code("nvt.in")
    assert "run         ${nprod} upto" in kg
    assert "run         ${nprod} upto" in code("nvt.in")


def test_constant_pressure_has_one_integrator_and_no_berendsen():
    """fix nph integrates alone, with a Langevin thermostat that sums to zero."""
    for name in ("switch_on.in", "stage.in"):
        text = code(name)
        assert len(re.findall(r"^fix +barostat all nph iso", text, re.M)) == 1
        assert not re.search(r"^fix .* (nve|nvt|npt|press/berendsen)\b", text, re.M)
        assert re.search(r"^fix +thermostat all langevin .* zero yes$", text, re.M)
    assert "unfix       integrate" in code("switch_on.in")
    assert re.search(r"^fix +integrate all nve$", code("nvt.in"), re.M)
    assert "nph" not in code("nvt.in")


# ----- the stages, with LAMMPS -----


@pytest.mark.lammps
def test_switch_on_ends_the_protocol_with_a_restart_file(switched):
    """switch_on.in replaces kg's production: constant pressure, no NVT run."""
    replica, _ = switched
    assert (replica / "switchon.restart").exists()
    assert not (replica / "final.data").exists()
    assert not (replica / "traj.lammpstrj").exists()
    log = (replica / "log.switchon.lammps").read_text()
    assert "ERROR" not in log and "pair_style  lj/cut 2.5" in log
    thermo = read_log(replica / "log.switchon.lammps")
    assert thermo["step"][0] == 0 and thermo["step"][-1] == SWITCH_STEPS
    assert thermo["time"][-1] == pytest.approx(0.005 * SWITCH_STEPS)
    # the box is free: the melt leaves rho = 0.85 for the attraction's density
    assert thermo["density"][0] == pytest.approx(0.85)
    assert np.ptp(thermo["volume"]) > 0.02 * thermo["volume"][0]


@pytest.mark.lammps
def test_a_table_protocol_reaches_the_switch_on_through_handover(tmp_path):
    """svaneborg2016.in ends, through handover.in, in the file `nextfile` names."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    replica, model = tmp_path / "rep000", tmp_path / "model"
    model.mkdir()
    (model / "forcefield.in").write_text(FORCEFIELD)
    command = [sys.executable, "-m", "polyequil.melts.cell.build_melt", str(replica)]
    command += ["--n-beads", str(N_BEADS), "--n-chains", str(N_CHAINS)]
    command += ["--kappa", "1.5", "--root-seed", "7", "--start-kuhn-length"]
    subprocess.run(command, check=True, capture_output=True)
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.cell.make_protocol",
        str(replica),
    ]
    command += ["svaneborg2016.in", "--mainsteps", "500"]
    subprocess.run(command, check=True, capture_output=True)
    seeds = json.loads((replica / "seeds.json").read_text())
    lammps(
        PROTOCOLS / "svaneborg2016.in",
        replica,
        protocols=PROTOCOLS,
        wca=WCA,
        nextfile=STAGES / "switch_on.in",
        model=model,
        ktheta=1.5,
        vseed=seeds["velocity_seed"],
        lseed=seeds["langevin_seed"],
        switchsteps=200,
    )
    assert (replica / "switchon.restart").exists()
    log = (replica / "log.switchon.lammps").read_text()
    assert "ERROR" not in log and "pair_style  lj/cut 2.5" in log
    assert read_log(replica / "log.switchon.lammps")["step"][-1] == 200


@pytest.mark.lammps
def test_a_ramp_ends_at_the_target_temperature_and_averages_the_volume(switched):
    replica, common = switched
    steps = {"rampsteps": 8000, "holdsteps": 4000, "avgsteps": 2000}
    where = stage(replica, common, "T0.6", tstop=0.6, thermoevery=50, **steps)
    assert (where / "stage.restart").exists()
    thermo = read_log(where / "log.stage.lammps")
    assert thermo["step"][-1] == 12000 and thermo["time"][-1] == pytest.approx(60.0)
    window = thermo["step"] > 12000 - steps["avgsteps"]
    # thermal noise of one sample of the temperature: T sqrt(2 / (3 N))
    noise = 0.6 * (2 / (3 * N_CHAINS * N_BEADS)) ** 0.5
    assert thermo["temp"][window].mean() == pytest.approx(0.6, abs=3 * noise)
    # the ramp is linear in time: half way down, the melt is near T = 0.8
    # (it lags the thermostat by the cooling rate times a few tau)
    half = np.abs(thermo["step"] - 4000) <= 200
    assert thermo["temp"][half].mean() == pytest.approx(0.8, abs=0.06)
    assert thermo["temp"][:3].mean() == pytest.approx(1.0, abs=3 * noise / 0.6)
    volume, density, n = (where / "volume.txt").read_text().split()[:3]
    assert int(n) == steps["avgsteps"]
    assert (where / "volume.txt").read_text().count("\n") == 1
    seen = thermo["volume"][window]
    assert seen.min() < float(volume) < seen.max()
    assert float(volume) == pytest.approx(seen.mean(), rel=5e-3)
    assert float(density) == pytest.approx((800 / seen).mean(), rel=5e-3)
    assert len(volume.split(".")[1]) >= 12  # full precision, not thermo's 8 digits
    # frames on kg's grid, from the first step of the ramp
    grid = [*range(0, 10000, 500), 10000]  # the last multiple of slowevery
    assert dump_steps(where / "traj.stage.lammpstrj") == grid


@pytest.mark.lammps
def test_the_volume_is_the_mean_over_exactly_the_last_steps(switched):
    """volfile against the thermo output of every step of a jump and a hold."""
    replica, common = switched
    steps = {"rampsteps": 0, "holdsteps": 300, "avgsteps": 120, "thermoevery": 1}
    where = stage(replica, common, "window", tstop=0.8, dumpevery=100, **steps)
    thermo = read_log(where / "log.stage.lammps")
    assert thermo["step"].tolist() == list(range(301))
    volume, density, n = (where / "volume.txt").read_text().split()[:3]
    last = thermo["volume"][-120:]
    assert int(n) == 120
    # thermo prints 8 significant digits
    assert float(volume) == pytest.approx(last.mean(), rel=2e-8)
    assert float(density) == pytest.approx((800 / last).mean(), rel=2e-8)
    assert float(volume) != pytest.approx(thermo["volume"][-121:].mean(), rel=2e-8)
    # shorter than the default dense part of the dump grid (fastuntil): no error
    assert dump_steps(where / "traj.stage.lammpstrj") == [0, 100, 200, 300]


@pytest.mark.lammps
def test_stage_edge_cases(switched):
    """A ramp without a hold, and the two refusals."""
    replica, common = switched
    steps = {"rampsteps": 200, "holdsteps": 0, "avgsteps": 0}
    where = stage(replica, common, "ramp_only", tstop=0.9, **steps)
    assert (where / "stage.restart").exists()
    assert not (where / "volume.txt").exists()  # no average was asked for
    assert read_log(where / "log.stage.lammps")["step"][-1] == 200
    settings = {"restartin": "../switchon.restart", "restartout": "stage.restart"}
    settings |= {"volfile": "volume.txt", "tstart": 1.0, "tstop": 0.9, "lseed": 1}
    settings |= common
    for name, steps, message in (
        ("too_long", (0, 100, 101), "avgsteps = 101 is more than holdsteps = 100"),
        ("too_long_ramp", (500, 100, 200), "avgsteps = 200 is more than holdsteps"),
        ("nothing", (0, 0, 0), "rampsteps + holdsteps = 0"),
    ):
        where = replica / name
        where.mkdir()
        ramp, hold, average = steps
        settings |= {"rampsteps": ramp, "holdsteps": hold, "avgsteps": average}
        done = lammps(STAGES / "stage.in", where, check=False, **settings)
        assert done.returncode == 1
        assert f"ERROR: stage.in: {message}" in (where / "log.lammps").read_text()
        assert not (where / "stage.restart").exists()
        assert not (where / "volume.txt").exists()


@pytest.mark.lammps
def test_a_stage_continues_from_a_stage(switched):
    """restartout of one stage is restartin of the next: the box continues, the
    barostat's stored state does not (D-025: with it came the reference
    temperature of the stage before, and ptemp was ignored)."""
    replica, common = switched
    steps = {"rampsteps": 0, "holdsteps": 200, "avgsteps": 100}
    first = stage(replica, common, "step1", tstop=0.9, **steps)
    start = {"restartin": "../step1/stage.restart", "tstart": 0.9, "lseed": 4712}
    second = stage(replica, common, "step2", tstop=0.8, **start, **steps)
    end = read_log(first / "log.stage.lammps")["volume"][-1]
    thermo = read_log(second / "log.stage.lammps")
    assert thermo["step"][0] == 0
    assert thermo["volume"][0] == pytest.approx(end, rel=1e-7)
    assert "fix info was re-assigned" not in (second / "log.stage.lammps").read_text()


@pytest.mark.lammps
def test_density_at_zero_pressure_is_above_the_kg_density(switched):
    """With the attraction on and P = 0, the melt at T = 1 is denser than 0.85
    (Grest 2016: about 0.89 for long flexible chains)."""
    replica, common = switched
    steps = {"rampsteps": 0, "holdsteps": 6000, "avgsteps": 4000}
    grid = {"fastuntil": 0, "slowevery": 2000}  # no dense part
    where = stage(replica, common, "T1", tstop=1.0, **steps, **grid)
    assert dump_steps(where / "traj.stage.lammpstrj") == [0, 2000, 4000, 6000]
    volume, density, _ = map(float, (where / "volume.txt").read_text().split()[:3])
    assert 0.85 < density < 0.95
    assert N_CHAINS * N_BEADS / volume == pytest.approx(density, rel=1e-3)
    thermo = read_log(where / "log.stage.lammps")
    window = thermo["step"] > 2000
    # P = 0 within the noise of the mean over the window
    spread = thermo["press"][window].std()
    assert abs(thermo["press"][window].mean()) < spread


@pytest.mark.lammps
def test_nvt_has_the_requested_volume_and_the_shape_of_its_cell(tmp_path):
    """An elongated cell keeps its aspect ratio through the constant-pressure
    stages and the rescaling; production runs at the volume asked for."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    replica, common = prepared(tmp_path, "--alignment", 0.3)
    box = np.array(json.loads((replica / "seeds.json").read_text())["box_lengths"])
    assert box[2] > 1.5 * box[0]
    where = stage(replica, common, "T0.8", tstop=0.8, rampsteps=0, holdsteps=3000,
                  avgsteps=1000)  # fmt: skip
    mean = float((where / "volume.txt").read_text().split()[0])
    volume = 1.003 * mean
    settings = {"restartin": "stage.restart", "volume": repr(volume), "temp": 0.8}
    settings |= {"nprod": 1000, "lseed": 99, "dumpevery": 250, "checkpointevery": 500}
    lammps(STAGES / "nvt.in", where, **common, **settings)
    # read_cell refuses a box that does not start at the origin
    _, final, _ = _data.read_cell(where / "final.data")
    assert final.prod() == pytest.approx(volume, rel=1e-12)
    assert final / final[2] == pytest.approx(box / box[2], rel=1e-12)
    thermo = read_log(where / "log.production.lammps")
    assert thermo["step"][0] == 0 and thermo["step"][-1] == 1000
    assert thermo["time"][-1] == pytest.approx(10.0)  # dt = 0.01
    assert np.ptp(thermo["volume"]) == 0.0
    assert thermo["volume"][0] == pytest.approx(volume, rel=1e-7)
    noise = 0.8 * (2 / (3 * N_CHAINS * N_BEADS)) ** 0.5
    assert thermo["temp"].mean() == pytest.approx(0.8, abs=3 * noise)
    assert dump_steps(where / "traj.lammpstrj") == [0, 250, 500, 750, 1000]
    assert (where / "final.restart").exists()
    assert (where / "checkpoint.500.restart").exists()
    # the constant-pressure stage moved the box; production puts it back at 0
    head = (where / "traj.stage.lammpstrj").read_text().split("\n", 8)
    assert float(head[5].split()[0]) != 0.0


@pytest.mark.lammps
def test_an_interrupted_production_continues(switched):
    """Killed after a checkpoint, production resumes and has every frame once."""
    replica, common = switched
    where = stage(replica, common, "resumed", tstop=0.9, rampsteps=0, holdsteps=200,
                  avgsteps=100)  # fmt: skip
    volume = (where / "volume.txt").read_text().split()[0]
    settings = {"temp": 0.9, "nprod": 400000, "dumpevery": 500, "fastuntil": 4000}
    settings |= {"slowevery": 100000, "checkpointevery": 1000, **common}
    command = ["lmp", "-in", str(STAGES / "nvt.in"), "-nocite", "-screen", "none"]
    first = settings | {"restartin": "stage.restart", "volume": volume, "lseed": 5}
    for name, value in first.items():
        command += ["-var", name, str(value)]
    process = subprocess.Popen(command, cwd=where)
    # Killed once a later checkpoint is there: the one continued from (2000)
    # is then complete, whatever the kill does to the file being written.
    for _ in range(1200):
        if (where / "checkpoint.3000.restart").exists():
            break
        time.sleep(0.05)
    process.kill()
    process.wait(timeout=60)
    assert not (where / "final.data").exists()
    step = 2000
    assert (where / "checkpoint.2000.restart").exists()
    before = (where / "log.production.lammps").read_text()
    driver.truncate_dump(where / "traj.lammpstrj", step)
    # the resumed run needs neither restartin nor volume, and ends 500 steps on
    resume = settings | {"checkpoint": f"checkpoint.{step}.restart", "lseed": 6}
    resume |= {"nextfile": STAGES / "nvt.in", "nprod": step + 500}
    del resume["fastuntil"]
    lammps(STAGES / "resume.in", where, **resume)
    assert dump_steps(where / "traj.lammpstrj") == [*range(0, step + 501, 500)]
    log = (where / "log.production.lammps").read_text()
    assert log.startswith(before[: before.rindex("\n") + 1][:2000])
    thermo = read_log(where / "log.production.lammps")
    assert thermo["step"][0] == step and thermo["step"][-1] == step + 500
    assert np.ptp(thermo["volume"]) == 0.0
    _, final, _ = _data.read_cell(where / "final.data")
    assert final.prod() == pytest.approx(float(volume), rel=1e-12)


# ----- checkpoints of a stage and the switch-on's seed, without LAMMPS -----

STAGE_PASSED = PASSED["stage.in"] - {"restartin"} | {"nextfile", "checkpoint"}


def test_stage_resume_defines_every_variable_and_names_it():
    """stage_resume.in with stage.in: the checkpoint stands in for restartin."""
    text = code("stage_resume.in") + "\n" + code("stage.in")
    defined = set(re.findall(r"^\s*[\"']?variable\s+(\w+)\s", text, re.MULTILINE))
    used = set(re.findall(r"\$\{(\w+)\}", text)) | set(re.findall(r"\bv_(\w+)", text))
    assert used - defined == STAGE_PASSED
    assert "variable    restartin index ${checkpoint}" in code("stage_resume.in")
    assert 'include     "${nextfile}"' in code("stage_resume.in")
    whole = (STAGES / "stage_resume.in").read_text()
    header = whole[: whole.index("\n\n")]
    assert all(line.startswith("#") for line in header.split("\n"))
    for variable in ("checkpoint", "lseed", "nextfile", "resume", "restartin"):
        assert re.search(rf"\b{variable}\b", header), variable


def test_stage_checkpoint_defaults_and_names():
    found = dict(
        re.findall(r"^variable\s+(\w+)\s+index\s+(\S+)", code("stage.in"), re.M)
    )
    nvt = dict(re.findall(r"^variable\s+(\w+)\s+index\s+(\S+)", code("nvt.in"), re.M))
    assert found["checkpointevery"] == nvt["checkpointevery"] == "200000"
    assert found["resume"] == "0" and found["targetevery"] == "0"
    text = code("stage.in")
    # not the name of production's checkpoints, which share the directory
    assert "restart v_cknext stage.checkpoint.*.restart" in text
    assert "checkpoint.*.restart" in code("nvt.in")
    assert "run         ${nstage} upto" in text
    # a resumed stage keeps the step counter: the ramp is a function of it
    assert re.search(r'^if "\$\{resume\} != 1" then "reset_timestep 0"$', text, re.M)
    assert not re.search(r"^reset_timestep 0", text, re.M)


def test_the_switch_on_seed_defaults_to_the_protocol_s():
    text = code("switch_on.in")
    assert re.search(r"^variable +switchseed +index \$\{lseed\}$", text, re.M)
    assert re.search(r"^fix +thermostat all langevin .* \$\{switchseed\} zero yes$",
                     text, re.M)  # fmt: skip
    whole = (STAGES / "switch_on.in").read_text()
    assert re.search(r"\bswitchseed\b", whole[: whole.index("\n\n")])


# ----- checkpoints of a stage and the switch-on's seed, with LAMMPS -----


def checkpoint_steps(where):
    names = where.glob("stage.checkpoint.*.restart")
    return sorted(int(path.name.split(".")[2]) for path in names)


def resume_stage(where, common, step, check=True, **variables):
    """Continue the stage in `where` from its checkpoint at `step`, as the driver
    does: the outputs of the first attempt gone, the dump cut back."""
    for name in ("stage.restart", "volume.txt"):
        (where / name).unlink(missing_ok=True)
    driver.truncate_dump(where / "traj.stage.lammpstrj", step)
    settings = {"restartout": "stage.restart", "volfile": "volume.txt", "tstart": 1.0}
    settings |= {"checkpoint": f"stage.checkpoint.{step}.restart"}
    settings |= {"nextfile": STAGES / "stage.in"}
    return lammps(STAGES / "stage_resume.in", where, check=check, **common,
                  **(settings | variables))  # fmt: skip


def target_rows(where):
    """The (step, thermostat target) rows of the last run in target.stage.txt."""
    text = (where / "target.stage.txt").read_text()
    last = text[text.rindex("#") :].split("\n")[1:]
    return np.array([line.split() for line in last if line], dtype=float)


@pytest.mark.lammps
@pytest.mark.slow
def test_a_ramp_interrupted_in_the_middle_continues_on_schedule(switched):
    """Resumed from a checkpoint inside the ramp, the thermostat is where the
    linear schedule has it at that step, not back at tstart."""
    replica, common = switched
    steps = {"rampsteps": 8000, "holdsteps": 4000, "avgsteps": 2000}
    steps |= {"tstop": 0.6, "thermoevery": 50, "checkpointevery": 1000}
    steps |= {"targetevery": 50}
    where = stage(replica, common, "ramp_resumed", **steps)
    # checkpoints stop where the averaging window starts (step 10000)
    assert checkpoint_steps(where) == list(range(1000, 10001, 1000))
    whole = read_log(where / "log.stage.lammps")
    before = (where / "log.stage.lammps").read_text()

    def schedule(step):
        return np.where(step < 8000, 0.6 + 0.4 * (1.0 - step / 8000), 0.6)

    first = target_rows(where)
    assert first[0, 0] <= 50 and first[-1, 0] == 12000
    np.testing.assert_allclose(first[:, 1], schedule(first[:, 0]), rtol=1e-12)

    resume_stage(where, common, 3000, lseed=4713, **steps)
    target = target_rows(where)
    assert 3000 <= target[0, 0] <= 3050 and target[-1, 0] == 12000
    np.testing.assert_allclose(target[:, 1], schedule(target[:, 0]), rtol=1e-12)
    assert target[0, 1] == pytest.approx(0.85, abs=0.003)  # not tstart = 1
    # the log is appended to; its last block is the continuation
    log = (where / "log.stage.lammps").read_text()
    assert log.startswith(before)
    assert "global fix info was re-assigned" in log[len(before) :]  # fix nph's state
    assert read_log(where / "log.stage.lammps", block=0)["step"][0] == 0
    thermo = read_log(where / "log.stage.lammps")
    assert thermo["step"][0] == 3000 and thermo["step"][-1] == 12000
    np.testing.assert_allclose(thermo["time"], 0.005 * thermo["step"], rtol=1e-9)
    # it starts from the state of step 3000: the box of the first attempt
    assert thermo["volume"][0] == pytest.approx(
        whole["volume"][whole["step"] == 3000][0], rel=1e-7
    )
    # the melt follows the schedule from there, and ends at the target
    after = (thermo["step"] >= 3000) & (thermo["step"] <= 3400)
    assert thermo["temp"][after].mean() == pytest.approx(0.84, abs=0.06)
    noise = 0.6 * (2 / (3 * N_CHAINS * N_BEADS)) ** 0.5
    window = thermo["step"] > 10000
    assert thermo["temp"][window].mean() == pytest.approx(0.6, abs=3 * noise)
    # every frame once, and a volume over the whole window
    grid = [*range(0, 10000, 500), 10000]
    assert dump_steps(where / "traj.stage.lammpstrj") == grid
    volume, _, n = (where / "volume.txt").read_text().split()[:3]
    assert int(n) == 2000
    assert float(volume) == pytest.approx(thermo["volume"][window].mean(), rel=5e-3)
    assert (where / "stage.restart").exists()


@pytest.mark.lammps
def test_a_resumed_stage_averages_exactly_the_whole_window(switched):
    """The volume of a resumed stage is the mean over the same avgsteps steps,
    all run after the resume; a start inside the window is refused."""
    replica, common = switched
    steps = {"rampsteps": 0, "holdsteps": 3000, "avgsteps": 1200, "thermoevery": 1}
    steps |= {"tstop": 0.8, "dumpevery": 100, "checkpointevery": 300}
    where = stage(replica, common, "window_resumed", **steps)
    assert checkpoint_steps(where) == list(range(300, 1801, 300))  # 1800 = 3000 - 1200
    uninterrupted = (where / "volume.txt").read_text().split()
    (where / "stage.restart").rename(where / "stage.checkpoint.3000.restart")
    (where / "stage.checkpoint.1800.restart").rename(where / "kept.restart")
    (where / "kept.restart").rename(where / "stage.checkpoint.1800.restart")

    # from inside the window (here its last step): refused, nothing written
    refused = resume_stage(where, common, 3000, check=False, lseed=4714, **steps)
    assert refused.returncode == 1
    message = "ERROR: stage.in: the checkpoint is at step 3000, inside the averaging"
    assert re.search(rf"^{message}", (where / "log.lammps").read_text(), re.M)
    assert not (where / "volume.txt").exists()
    assert not (where / "stage.restart").exists()

    # from the last step before it: the whole window is run again
    (where / "stage.checkpoint.3000.restart").unlink()
    resume_stage(where, common, 1800, lseed=4714, **steps)
    thermo = read_log(where / "log.stage.lammps")
    assert thermo["step"].tolist() == list(range(1800, 3001))
    volume, density, n = (where / "volume.txt").read_text().split()[:3]
    last = thermo["volume"][-1200:]
    assert int(n) == 1200
    assert float(volume) == pytest.approx(last.mean(), rel=2e-8)
    assert float(density) == pytest.approx((800 / last).mean(), rel=2e-8)
    assert float(volume) != pytest.approx(thermo["volume"][-1201:].mean(), rel=2e-8)
    # another realisation from the checkpoint on (a new seed), the same definition
    assert volume != uninterrupted[0] and n == uninterrupted[2]
    assert dump_steps(where / "traj.stage.lammpstrj") == list(range(0, 3001, 100))
    assert checkpoint_steps(where) == list(range(300, 1801, 300))


@pytest.mark.lammps
@pytest.mark.slow
def test_a_killed_stage_resumes_to_the_target_with_every_frame_once(switched):
    """Killed after a checkpoint, a cooling stage is continued to its end."""
    replica, common = switched
    where = replica / "killed"
    where.mkdir()
    steps = {"rampsteps": 20000, "holdsteps": 16000, "avgsteps": 8000}
    steps |= {"tstop": 0.6, "tstart": 1.0, "checkpointevery": 2000}
    first = {"restartin": "../switchon.restart", "restartout": "stage.restart"}
    first |= {"volfile": "volume.txt", "lseed": 4715, **steps, **common}
    command = ["lmp", "-in", str(STAGES / "stage.in"), "-nocite", "-screen", "none"]
    for name, value in first.items():
        command += ["-var", name, str(value)]
    process = subprocess.Popen(command, cwd=where)
    # Killed once a later checkpoint is there: the one continued from (4000)
    # is then complete, whatever the kill does to the file being written.
    for _ in range(2400):
        if (where / "stage.checkpoint.6000.restart").exists():
            break
        time.sleep(0.05)
    process.kill()
    process.wait(timeout=60)
    assert not (where / "volume.txt").exists()
    assert not (where / "stage.restart").exists()
    step = 4000
    assert step in checkpoint_steps(where)
    resume_stage(where, common, step, lseed=4716, **steps)
    thermo = read_log(where / "log.stage.lammps")
    assert thermo["step"][0] == step and thermo["step"][-1] == 36000
    assert thermo["time"][-1] == pytest.approx(180.0)
    noise = 0.6 * (2 / (3 * N_CHAINS * N_BEADS)) ** 0.5
    window = thermo["step"] > 28000
    assert thermo["temp"][window].mean() == pytest.approx(0.6, abs=3 * noise)
    grid = [*range(0, 10000, 500), 10000, 20000, 30000]
    assert dump_steps(where / "traj.stage.lammpstrj") == grid
    volume, _, n = (where / "volume.txt").read_text().split()[:3]
    assert int(n) == 8000
    assert float(volume) == pytest.approx(thermo["volume"][window].mean(), rel=5e-3)
    assert checkpoint_steps(where)[-1] == 28000  # none inside the window
    assert (where / "stage.restart").exists()


@pytest.mark.lammps
@pytest.mark.parametrize("step", [250, 500, 750])
def test_the_time_column_continues_after_a_resume(switched, step):
    """The time column of a resumed production is step * dt, not the time since
    the checkpoint (LAMMPS restores it at the timestep command; see D-026)."""
    replica, common = switched
    where = stage(replica, common, f"time{step}", tstop=0.9, rampsteps=0,
                  holdsteps=200, avgsteps=100)  # fmt: skip
    volume = (where / "volume.txt").read_text().split()[0]
    settings = {"temp": 0.9, "nprod": 1000, "checkpointevery": 250, **common}
    start = {"restartin": "stage.restart", "volume": volume, "lseed": 5}
    lammps(STAGES / "nvt.in", where, **settings, **start)
    whole = read_log(where / "log.production.lammps")
    np.testing.assert_allclose(whole["time"], 0.01 * whole["step"], rtol=1e-9)
    driver.truncate_dump(where / "traj.lammpstrj", step)
    resume = {"checkpoint": f"checkpoint.{step}.restart", "lseed": 6}
    resume |= {"nextfile": STAGES / "nvt.in"}
    lammps(STAGES / "resume.in", where, **settings, **resume)
    thermo = read_log(where / "log.production.lammps")
    assert thermo["step"][0] == step and thermo["step"][-1] == 1000
    assert thermo["time"][0] == pytest.approx(0.01 * step)
    np.testing.assert_allclose(thermo["time"], 0.01 * thermo["step"], rtol=1e-9)


@pytest.mark.lammps
def test_the_switch_on_uses_switchseed_and_by_default_the_protocol_s_seed(switched):
    """switch_on.in by hand: without switchseed the thermostat takes lseed, as
    it always did; with it, another random stream."""
    replica, common = switched
    wrapper = replica / "switch_on_again.in"
    wrapper.write_text(
        "read_restart ../switchon.restart\n"
        'include "${model}/forcefield.in"\n'
        "fix integrate all nve\n"
        "fix thermostat all langevin 1.0 1.0 2.0 ${lseed} zero yes\n"
        'include "${nextfile}"\n'
    )
    ends = {}
    for name, seeds in (("default", {}), ("same", {"switchseed": 11}),
                        ("other", {"switchseed": 977})):  # fmt: skip
        where = replica / f"switch_{name}"
        where.mkdir()
        lammps(wrapper, where, nextfile=STAGES / "switch_on.in", lseed=11,
               switchsteps=200, **common, **seeds)  # fmt: skip
        log = (where / "log.switchon.lammps").read_text()
        seed = seeds.get("switchseed", 11)
        assert re.search(rf"langevin 1\.0 1\.0 2\.0 {seed} zero yes", log)
        thermo = read_log(where / "log.switchon.lammps")
        ends[name] = (thermo["temp"][-1], thermo["volume"][-1])
    assert ends["default"] == ends["same"]
    assert ends["default"] != ends["other"]


# ----- one production box for a set (D-023) -----


def box_bounds(path):
    """The three BOX BOUNDS lines of every frame of a dump, as text."""
    text = path.read_text()
    return re.findall(r"ITEM: BOX BOUNDS[^\n]*\n([^\n]*\n[^\n]*\n[^\n]*\n)", text)


def test_nvt_takes_the_box_edges_when_given():
    text = code("nvt.in")
    found = dict(re.findall(r"^variable\s+(\w+)\s+index\s+(\S+)", text, re.M))
    assert (found["boxx"], found["boxy"], found["boxz"]) == ("0", "0", "0")
    edges = "x final 0.0 ${boxx} y final 0.0 ${boxy} z final 0.0 ${boxz}"
    assert f"change_box all {edges} remap units box" in text
    # the volume alone still works: the scaling by hand is kept
    assert "variable scale equal (${volume}/vol)^(1.0/3.0)" in text


@pytest.mark.lammps
def test_regression_D023_nvt_gives_two_states_the_same_box_bit_for_bit(switched):
    """D-023: two end states with volumes of their own, the same edges passed
    as text: the production boxes are equal as printed, before and after a
    resume. Scaled from the volume inside LAMMPS they need not be."""
    replica, common = switched
    edges = {"boxx": repr(9.8860217942788609), "boxy": repr(9.886021794278861),
             "boxz": repr(9.7123456789012345)}  # fmt: skip
    expected = "".join(f"{0.0:.16e} {float(e):.16e}\n" for e in edges.values())
    volumes = []
    for name, seed in (("box_a", 31), ("box_b", 32)):
        where = stage(replica, common, name, tstop=0.9, rampsteps=0, holdsteps=400,
                      avgsteps=200, lseed=seed)  # fmt: skip
        volumes.append(float((where / "volume.txt").read_text().split()[0]))
        settings = {"temp": 0.9, "nprod": 1000, "dumpevery": 250, **common}
        settings |= {"checkpointevery": 500}
        start = {"restartin": "stage.restart", "volume": "1.0", "lseed": seed + 10}
        lammps(STAGES / "nvt.in", where, **settings, **start, **edges)
        bounds = box_bounds(where / "traj.lammpstrj")
        assert len(bounds) == 5 and set(bounds) == {expected}
        # the edges win over the volume (1.0 here), and the box is at the origin
        _, final, _ = _data.read_cell(where / "final.data")
        assert final.tolist() == [float(e) for e in edges.values()]
        # a resumed production keeps the box of its checkpoint
        driver.truncate_dump(where / "traj.lammpstrj", 500)
        resume = {"checkpoint": "checkpoint.500.restart", "lseed": seed + 20}
        lammps(STAGES / "resume.in", where, nextfile=STAGES / "nvt.in", **settings,
               **resume)  # fmt: skip
        bounds = box_bounds(where / "traj.lammpstrj")
        assert len(bounds) == 5 and set(bounds) == {expected}
        thermo = read_log(where / "log.production.lammps")
        assert np.ptp(thermo["volume"]) == 0.0
    assert volumes[0] != volumes[1]


# ----- the switch-on inside a Kremer-Grest session (D-022) -----

TABLE_PROTOCOLS = ("gamers.in", "svaneborg2016.in", "auhl2003.in")
KG_FILES = ("fast_pushoff.in", "bruteforce.in", "21step.in", "handover.in",
            *TABLE_PROTOCOLS)  # fmt: skip


def lammps_definitions(text):
    """Names a LAMMPS text defines with `variable`, whatever the style."""
    text = "\n".join(line.split("#")[0] for line in text.split("\n"))
    return set(re.findall(r"^[\s\"']*variable\s+(\w+)\s", text, re.MULTILINE))


def defaulted(text):
    """Names a LAMMPS text reads with a default (`variable <name> index`)."""
    return set(re.findall(r"^variable\s+(\w+)\s+index", text, re.MULTILINE))


@pytest.fixture(scope="module")
def kg_definitions(tmp_path_factory):
    """Per protocol file, every variable defined in the session before the switch-on
    is included: the file's own, the Kremer-Grest forcefield.in's and
    make_protocol's protocol_vars.in."""
    root = tmp_path_factory.mktemp("kg_definitions")
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.cell.build_melt",
        str(root / "rep"),
    ]
    command += ["--n-beads", "20", "--n-chains", "40", "--kappa", "1.5"]
    command += ["--root-seed", "7", "--start-kuhn-length"]
    subprocess.run(command, check=True, capture_output=True)
    forcefield = lammps_definitions((WCA / "forcefield.in").read_text())
    found = {
        name: lammps_definitions((PROTOCOLS / name).read_text()) | forcefield
        for name in KG_FILES
    }
    for name in TABLE_PROTOCOLS:
        command = [sys.executable, "-m", "polyequil.melts.cell.make_protocol"]
        command += [str(root / "rep"), name, "--mainsteps", "500"]
        subprocess.run(command, check=True, capture_output=True)
        made = lammps_definitions((root / "rep/protocol_vars.in").read_text())
        assert made  # the file was written and read
        found[name] |= made | found["handover.in"]
    return found


def test_regression_D022_no_kg_file_defines_a_default_of_the_switch_on(kg_definitions):
    """D-022: switch_on.in runs at the end of a KG protocol's LAMMPS session,
    where `variable x index <default>` is ignored if x exists. None of the
    names it reads with a default may be defined by a protocol file, by kg's
    handover.in or by make_protocol's protocol_vars.in."""
    names = defaulted(code("switch_on.in"))
    assert {"switchtdamp", "switchpdamp", "switchthermo", "switchseed"} <= names
    for name, defined in kg_definitions.items():
        assert not names & defined, (name, names & defined)
    # the check sees the defect: 21step.in leaves tdamp and pdamp defined, and
    # three protocols a thermoevery
    old = "variable tdamp index 2.0\nvariable pdamp index 10.0\n"
    assert defaulted(old) & kg_definitions["21step.in"] == {"tdamp", "pdamp"}
    assert "thermoevery" in kg_definitions["fast_pushoff.in"]
    text = code("switch_on.in")
    assert "${switchtdamp} ${switchseed} zero yes" in text
    assert "iso ${press} ${press} ${switchpdamp} ptemp 1.0" in text
    assert "thermo      ${switchthermo}" in text
    assert not re.search(r"\$\{(tdamp|pdamp|thermoevery)\}", text)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.from_regex(r"[a-z][a-z0-9_]{0,11}", fullmatch=True))
@example("tdamp")
@example("pdamp")
@example("thermoevery")
@example("dt")
@example("damp")
def test_a_default_is_shadowed_exactly_by_a_kg_definition(kg_definitions, name):
    """Generalizes D-022: a name switch_on.in would default is at risk if and
    only if a protocol file defines it; switch_on.in's own are not among them."""
    everything = set().union(*kg_definitions.values())
    at_risk = bool(defaulted(f"variable    {name} index 1.0\n") & everything)
    assert at_risk == (name in everything)
    if at_risk:
        assert name not in defaulted(code("switch_on.in"))


@pytest.mark.lammps
def test_regression_D022_the_switch_on_after_21step_has_its_own_damping(tmp_path):
    """D-022: after 21step.in, which leaves tdamp = 1 defined, the switch-on's
    thermostat has damping time 2.0 and the barostat 10.0 by default, and
    the values passed as switchtdamp and switchpdamp otherwise."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    model = tmp_path / "model"
    model.mkdir()
    (model / "forcefield.in").write_text(FORCEFIELD)
    for name, extra, thermostat, barostat in (
        ("default", {}, "2.0", "10.0"),
        ("passed", {"switchtdamp": 3.0, "switchpdamp": 12.0}, "3.0", "12.0"),
    ):
        replica = tmp_path / name
        command = [
            sys.executable,
            "-m",
            "polyequil.melts.cell.build_melt",
            str(replica),
        ]
        command += ["--n-beads", str(N_BEADS), "--n-chains", str(N_CHAINS)]
        command += ["--kappa", "1.5", "--root-seed", "7", "--start-kuhn-length"]
        subprocess.run(command, check=True, capture_output=True)
        seeds = json.loads((replica / "seeds.json").read_text())
        lammps(PROTOCOLS / "21step.in", replica, wca=WCA,
               nextfile=STAGES / "switch_on.in", model=model,
               ktheta=1.5, vseed=seeds["velocity_seed"], lseed=seeds["langevin_seed"],
               stepsperps=1, ncal=200, switchsteps=200, switchseed=977,
               **extra)  # fmt: skip
        log = (replica / "log.switchon.lammps").read_text()
        assert re.search(rf"langevin 1\.0 1\.0 {thermostat} 977 zero yes", log)
        assert re.search(rf"nph iso 0\.0 0\.0 {barostat} ptemp 1\.0", log)
        assert "langevin 1.0 1.0 1 " not in log
        assert read_log(replica / "log.switchon.lammps")["step"][-1] == 200


# ----- the barostat's reference temperature (D-025) -----


def barostat_kt(where, common, script, **variables):
    """Run a stage file through a wrapper that prints kT of fix nph at the end.

    fix nph has no thermostat of its own here; kT of its chain is the
    reference temperature t0 that ptemp sets: PE_etap[2] / etap[2] of the
    fix's vector (entries 12 and 4 for an isotropic barostat with a chain of
    three).
    """
    wrapper = where / "kt_wrapper.in"
    wrapper.write_text(
        f'include "{STAGES / script}"\n'
        'print "BAROSTAT_KT $(f_barostat[12]/f_barostat[4]:%.12g)"\n'
    )
    lammps(wrapper, where, **common, **variables)
    log = (where / "log.stage.lammps").read_text()
    return float(re.findall(r"^BAROSTAT_KT (\S+)$", log, re.M)[-1])


@pytest.mark.lammps
def test_regression_D025_ptemp_is_the_stage_s_own_temperature(switched):
    """D-025: fix nph keeps its reference temperature in the restart file and
    ignores ptemp when it finds one. A stage must not inherit it from the
    switch-on (T = 1) or from the stage before, but a resumed stage must keep
    its own barostat."""
    replica, common = switched
    settings = {"restartin": "../switchon.restart", "restartout": "stage.restart"}
    settings |= {"volfile": "volume.txt", "tstart": 1.0, "rampsteps": 0}
    settings |= {"holdsteps": 600, "avgsteps": 200, "checkpointevery": 200}
    first = replica / "kt1"
    first.mkdir()
    assert barostat_kt(first, common, "stage.in", tstop=0.5, lseed=41,
                       **settings) == pytest.approx(0.5, rel=1e-9)  # fmt: skip
    # the next stage, from the first one's end: its own temperature again
    second = replica / "kt2"
    second.mkdir()
    start = settings | {"restartin": "../kt1/stage.restart", "tstart": 0.5}
    assert barostat_kt(second, common, "stage.in", tstop=0.3, lseed=42,
                       **start) == pytest.approx(0.3, rel=1e-9)  # fmt: skip
    # a ramp: the temperature of the hold, where the volume is averaged
    ramp = replica / "kt3"
    ramp.mkdir()
    cooled = settings | {"rampsteps": 400, "holdsteps": 400}
    assert barostat_kt(ramp, common, "stage.in", tstop=0.7, lseed=43,
                       **cooled) == pytest.approx(0.7, rel=1e-9)  # fmt: skip
    # resumed: the stage's own barostat state comes back, t0 with it
    for name in ("stage.restart", "volume.txt"):
        (second / name).unlink()
    driver.truncate_dump(second / "traj.stage.lammpstrj", 200)
    resume = {k: v for k, v in start.items() if k != "restartin"}
    resume |= {"checkpoint": "stage.checkpoint.200.restart"}
    resume |= {"nextfile": STAGES / "stage.in"}
    before = (second / "log.stage.lammps").read_text()
    assert barostat_kt(second, common, "stage_resume.in", tstop=0.3, lseed=44,
                       **resume) == pytest.approx(0.3, rel=1e-9)  # fmt: skip
    log = (second / "log.stage.lammps").read_text()
    assert "global fix info was re-assigned" in log[len(before) :]
    assert "global fix info was re-assigned" not in before
    # nothing of the scrubbing is left behind
    assert not list(second.glob("*.scrub*"))


# ----- stationarity of the averaged volume, and the density floor -----


def test_stage_names_the_volfile_fields_and_the_density_floor():
    text = (STAGES / "stage.in").read_text()
    header = text[: text.index("\n\n")]
    fields = "<mean volume> <mean density> <n samples> <mean volume, first half> "
    fields += "<mean volume, second half> <variance of the volume>"
    assert fields in " ".join(line.lstrip("# ") for line in header.split("\n"))
    found = dict(
        re.findall(r"^variable\s+(\w+)\s+index\s+(\S+)", code("stage.in"), re.M)
    )
    assert found["rhomin"] == "0.3"
    switch_on = dict(
        re.findall(r"^variable\s+(\w+)\s+index\s+(\S+)", code("switch_on.in"), re.M)
    )
    assert switch_on["rhomin"] == "0.3"
    for name in ("stage.in", "switch_on.in"):
        assert re.search(r"^fix +densityfloor all halt ", code(name), re.M)


@pytest.mark.lammps
@pytest.mark.parametrize(("hold", "average"), [(300, 120), (300, 121), (40, 1)])
def test_the_volfile_has_the_half_means_and_the_variance(switched, hold, average):
    """Fields 4 to 6 against the thermo output of every step: the means over
    the first floor(n / 2) and the last n - floor(n / 2) steps of the window
    and the variance (the mean squared deviation) over all n."""
    replica, common = switched
    steps = {"rampsteps": 0, "holdsteps": hold, "avgsteps": average, "thermoevery": 1}
    where = stage(replica, common, f"halves{average}", tstop=0.8, dumpevery=100,
                  **steps)  # fmt: skip
    text = (where / "volume.txt").read_text()
    assert text.count("\n") == 1 and len(text.split()) == 6
    volume, _, n, first, second, variance = text.split()
    window = read_log(where / "log.stage.lammps")["volume"][-average:]
    half = average // 2
    assert int(n) == average
    assert float(volume) == pytest.approx(window.mean(), rel=2e-8)
    if average == 1:  # one sample: no halves, no spread
        assert (first, second, float(variance)) == (volume, volume, 0.0)
        return
    assert float(first) == pytest.approx(window[:half].mean(), rel=2e-8)
    assert float(second) == pytest.approx(window[half:].mean(), rel=2e-8)
    # thermo prints 8 digits of a volume near 900: 1e-5, against a spread of 1
    assert float(variance) == pytest.approx(window.var(), rel=1e-3, abs=1e-4)
    weighted = (half * float(first) + (average - half) * float(second)) / average
    assert weighted == pytest.approx(float(volume), rel=1e-12)


@pytest.mark.lammps
def test_a_stage_stops_when_the_density_falls_below_the_floor(switched):
    """No liquid at this state point: the box would expand without bound. The
    floor (rhomin) stops the stage with an ERROR; here it is set above the
    melt's density, 0.9, to see it act."""
    replica, common = switched
    where = replica / "floor"
    where.mkdir()
    settings = {"restartin": "../switchon.restart", "restartout": "stage.restart"}
    settings |= {"volfile": "volume.txt", "tstart": 1.0, "tstop": 1.0, "lseed": 51}
    settings |= {"rampsteps": 0, "holdsteps": 1000, "avgsteps": 500, "rhomin": 2.0}
    done = lammps(STAGES / "stage.in", where, check=False, **common, **settings)
    assert done.returncode == 1
    log = (where / "log.stage.lammps").read_text()
    assert re.search(
        r"^ERROR: Fix halt condition for fix-id densityfloor met", log, re.M
    )
    assert not (where / "stage.restart").exists()
    assert not (where / "volume.txt").exists()
    assert read_log(where / "log.stage.lammps")["step"][-1] < 1000
