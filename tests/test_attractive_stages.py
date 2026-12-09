"""Tests of the LAMMPS stages shared by the attractive models.

The files of src/polyequil/attractive (handover.in, production.in, stage.in,
nvt.in, resume.in) are run directly with ``lmp``, on a tiny melt and with a
stand-in forcefield.in written here (Kremer-Grest with the Lennard-Jones
cutoff at 2.5 sigma), so they do not depend on a model's folder or on the
Python driver. The tests marked ``lammps`` need ``lmp`` on PATH.
"""

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from polyequil.io.lammps import read_log
from polyequil.kg import _data, driver

KG = Path(driver.__file__).resolve().parent
ATTRACTIVE = KG.parent / "attractive"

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
    "handover.in": {"kgsrc"},
    "production.in": {"model", "lseed", "switchsteps"},
    "stage.in": {"model", "restartin", "restartout", "volfile", "tstart", "tstop"}
    | {"rampsteps", "holdsteps", "avgsteps", "lseed"},
    "nvt.in": {"model", "restartin", "checkpoint", "volume", "temp", "nprod", "lseed"},
    "resume.in": {"kg", "model", "restartin", "checkpoint", "volume", "temp"}
    | {"nprod", "lseed"},
}
INCLUDES = {"resume.in": ("nvt.in",)}
# Defaults the contract fixes; the driver may pass any of them.
DEFAULTS = {
    "production.in": {"press": "0.0", "tdamp": "2.0", "dtnpt": "0.005"},
    "stage.in": {"press": "0.0", "tdamp": "2.0", "dtnpt": "0.005"},
    "nvt.in": {"tdamp": "2.0", "dt": "0.01", "checkpointevery": "200000"},
}
N_CHAINS, N_BEADS = 40, 20
SWITCH_STEPS = 4000


# ----- helpers -----


def code(name):
    """The text of one of the directory's files without its comments."""
    text = (ATTRACTIVE / name).read_text()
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
    command = [sys.executable, "-m", "polyequil.kg.build_melt", str(replica)]
    command += ["--n-beads", str(N_BEADS), "--n-chains", str(N_CHAINS)]
    command += ["--kappa", str(kappa), "--root-seed", "7", *map(str, extra)]
    subprocess.run(command, check=True, capture_output=True)
    seeds = json.loads((replica / "seeds.json").read_text())
    common = {"model": model, "ktheta": kappa}
    lammps(
        KG / "fast_pushoff.in",
        replica,
        kg=ATTRACTIVE,
        kgsrc=KG,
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
    lammps(ATTRACTIVE / "stage.in", where, **common, **(settings | variables))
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
    text = (ATTRACTIVE / name).read_text()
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
    kg = (KG / "production.in").read_text()
    (thermo,) = re.findall(r"^thermo_style .*$", kg, re.MULTILINE)
    (columns,) = re.findall(r"^dump +traj all custom 1 \S+ (.*)$", kg, re.MULTILINE)
    (modify,) = re.findall(r"^dump_modify traj (sort .*) every", kg, re.MULTILINE)
    for name in ("production.in", "stage.in", "nvt.in"):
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
    for name in ("production.in", "stage.in"):
        text = code(name)
        assert len(re.findall(r"^fix +barostat all nph iso", text, re.M)) == 1
        assert not re.search(r"^fix .* (nve|nvt|npt|press/berendsen)\b", text, re.M)
        assert re.search(r"^fix +thermostat all langevin .* zero yes$", text, re.M)
    assert "unfix       integrate" in code("production.in")
    assert re.search(r"^fix +integrate all nve$", code("nvt.in"), re.M)
    assert "nph" not in code("nvt.in")


# ----- the stages, with LAMMPS -----


@pytest.mark.lammps
def test_switch_on_ends_the_protocol_with_a_restart_file(switched):
    """production.in replaces kg's production: constant pressure, no NVT run."""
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
    """svaneborg2016.in, unchanged, ends in this directory's two files."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    replica, model = tmp_path / "rep000", tmp_path / "model"
    model.mkdir()
    (model / "forcefield.in").write_text(FORCEFIELD)
    command = [sys.executable, "-m", "polyequil.kg.build_melt", str(replica)]
    command += ["--n-beads", str(N_BEADS), "--n-chains", str(N_CHAINS)]
    command += ["--kappa", "1.5", "--root-seed", "7", "--start-kuhn-length"]
    subprocess.run(command, check=True, capture_output=True)
    command = [sys.executable, "-m", "polyequil.kg.make_protocol", str(replica)]
    command += ["svaneborg2016.in", "--mainsteps", "500"]
    subprocess.run(command, check=True, capture_output=True)
    seeds = json.loads((replica / "seeds.json").read_text())
    lammps(
        KG / "svaneborg2016.in",
        replica,
        kg=ATTRACTIVE,
        kgsrc=KG,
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
    volume, density, n = (where / "volume.txt").read_text().split()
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
    volume, density, n = (where / "volume.txt").read_text().split()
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
        done = lammps(ATTRACTIVE / "stage.in", where, check=False, **settings)
        assert done.returncode == 1
        assert f"ERROR: stage.in: {message}" in (where / "log.lammps").read_text()
        assert not (where / "stage.restart").exists()
        assert not (where / "volume.txt").exists()


@pytest.mark.lammps
def test_a_stage_continues_from_a_stage(switched):
    """restartout of one stage is restartin of the next; the barostat's state
    comes with it."""
    replica, common = switched
    steps = {"rampsteps": 0, "holdsteps": 200, "avgsteps": 100}
    first = stage(replica, common, "step1", tstop=0.9, **steps)
    start = {"restartin": "../step1/stage.restart", "tstart": 0.9, "lseed": 4712}
    second = stage(replica, common, "step2", tstop=0.8, **start, **steps)
    end = read_log(first / "log.stage.lammps")["volume"][-1]
    thermo = read_log(second / "log.stage.lammps")
    assert thermo["step"][0] == 0
    assert thermo["volume"][0] == pytest.approx(end, rel=1e-7)
    assert (
        "global fix info was re-assigned" in (second / "log.stage.lammps").read_text()
    )


@pytest.mark.lammps
def test_density_at_zero_pressure_is_above_the_kg_density(switched):
    """With the attraction on and P = 0, the melt at T = 1 is denser than 0.85
    (Grest 2016: about 0.89 for long flexible chains)."""
    replica, common = switched
    steps = {"rampsteps": 0, "holdsteps": 6000, "avgsteps": 4000}
    grid = {"fastuntil": 0, "slowevery": 2000}  # no dense part
    where = stage(replica, common, "T1", tstop=1.0, **steps, **grid)
    assert dump_steps(where / "traj.stage.lammpstrj") == [0, 2000, 4000, 6000]
    volume, density, _ = map(float, (where / "volume.txt").read_text().split())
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
    lammps(ATTRACTIVE / "nvt.in", where, **common, **settings)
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
    command = ["lmp", "-in", str(ATTRACTIVE / "nvt.in"), "-nocite", "-screen", "none"]
    first = settings | {"restartin": "stage.restart", "volume": volume, "lseed": 5}
    for name, value in first.items():
        command += ["-var", name, str(value)]
    process = subprocess.Popen(command, cwd=where)
    for _ in range(1200):
        if (where / "checkpoint.2000.restart").exists():
            break
        time.sleep(0.05)
    process.kill()
    process.wait(timeout=60)
    assert not (where / "final.data").exists()
    step = max(int(p.name.split(".")[1]) for p in where.glob("checkpoint.*.restart"))
    assert step >= 2000
    before = (where / "log.production.lammps").read_text()
    driver.truncate_dump(where / "traj.lammpstrj", step)
    # the resumed run needs neither restartin nor volume, and ends 500 steps on
    resume = settings | {"checkpoint": f"checkpoint.{step}.restart", "lseed": 6}
    resume |= {"kg": ATTRACTIVE, "nprod": step + 500}
    del resume["fastuntil"]
    lammps(ATTRACTIVE / "resume.in", where, **resume)
    assert dump_steps(where / "traj.lammpstrj") == [*range(0, step + 501, 500)]
    log = (where / "log.production.lammps").read_text()
    assert log.startswith(before[: before.rindex("\n") + 1][:2000])
    thermo = read_log(where / "log.production.lammps")
    assert thermo["step"][0] == step and thermo["step"][-1] == step + 500
    assert np.ptp(thermo["volume"]) == 0.0
    _, final, _ = _data.read_cell(where / "final.data")
    assert final.prod() == pytest.approx(float(volume), rel=1e-12)
