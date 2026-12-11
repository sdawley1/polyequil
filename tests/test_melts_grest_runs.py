"""End-to-end runs of polyequil-grest with a real LAMMPS (all marked ``lammps``).

Tiny melts (a few hundred beads, a few thousand steps) taken through the whole
pipeline: the Kremer-Grest preparation, the switch-on, each thermal history
and NVT production in the box the replicas share. Every box edge stays above
5.8 sigma (twice the 2.5 sigma cutoff plus the 0.4 sigma skin): 360 beads at
rho = 1.05 are still 7.0 sigma wide.
"""

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from polyequil.io.lammps import convert_lammps, read_log
from polyequil.melts import driver
from polyequil.melts.models.grest import model
from polyequil.trajectory import Trajectory
from tests.conftest import PROTOCOLS as PROTOCOLS_DIR

pytestmark = pytest.mark.lammps

N_CHAINS, N_BEADS = 30, 12
PRODUCTION_STEPS = 4000  # 20 tau of the default timestep, 0.005
MIN_EDGE = 2 * (model.CUTOFF + model.SKIN)
SYSTEM = ("--replicas", "2", "--n-chains", str(N_CHAINS), "--n-beads", str(N_BEADS))
# One command per history: the default protocol, 5 tau of switch-on, 10 tau at
# each temperature (2000 steps of 0.005, the last 1000 averaged).
HISTORIES = {
    "isothermal": ("--temperature", "0.7", "--hold-time", "10"),
    "quench": ("--temperature", "0.5", "--hold-time", "10"),
    # 1 -> 0.6 at 0.04 per tau: a ramp of 10 tau
    "cooling": ("--temperature", "0.6", "--cooling-rate", "0.04", "--hold-time", "10"),
    "stepwise": ("--temperature", "0.6", "--temperature-step", "0.2", "--step-time",
                 "10"),
}  # fmt: skip
STAGES = {
    "isothermal": ["T0.7"],
    "quench": ["T0.5"],
    "cooling": ["T0.6"],
    "stepwise": ["T0.8", "T0.6"],
}
# The shortest settings of each Kremer-Grest protocol (those of tests/test_melts_kg.py).
PROTOCOLS = {
    "fast_pushoff": (),
    "bruteforce": (),
    "21step": ("--steps-per-ps", "1"),
    "gamers": ("--mainsteps", "500"),
    "svaneborg2016": ("--mainsteps", "500"),
    "auhl2003": ("--pushoff-time", "12", "--n-stages", "4"),
}


def grest(runs, *arguments, check=True, env=None):
    """Run polyequil-grest; return the finished process."""
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.models.grest",
        "--runs",
        str(runs),
    ]
    command += [str(argument) for argument in arguments]
    done = subprocess.run(command, capture_output=True, text=True, env=env)
    if check:
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done


def read(path):
    return json.loads(path.read_text())


def dump_frames(path):
    """Return the steps and the box bounds, (n_frames, 3, 2), of a text dump."""
    text = path.read_text()
    steps = [int(step) for step in re.findall(r"ITEM: TIMESTEP\n(\d+)", text)]
    bounds = re.findall(r"ITEM: BOX BOUNDS pp pp pp\n(.*)\n(.*)\n(.*)\n", text)
    boxes = np.array([[row.split() for row in frame] for frame in bounds], dtype=float)
    return steps, boxes


def the_set(runs):
    (set_dir,) = (path for path in Path(runs).iterdir() if path.is_dir())
    return set_dir


def check_shared_box(set_dir, stage):
    """Every production frame of every replica is in the set's recorded box."""
    entry = read(set_dir / "volumes.json")["stages"][stage]
    edges = entry["box_lengths"]
    assert min(edges) > MIN_EDGE
    assert math.prod(edges) == pytest.approx(entry["mean_volume"], rel=1e-12)
    texts = set()
    for replica in sorted(set_dir.glob("rep*")):
        dump = (replica / stage / "traj.lammpstrj").read_text()
        bounds = re.findall(r"ITEM: BOX BOUNDS pp pp pp\n(.*\n.*\n.*)\n", dump)
        assert len(set(bounds)) == 1  # one box for the whole production
        texts.add(bounds[0])
        _, boxes = dump_frames(replica / stage / "traj.lammpstrj")
        assert (boxes[0, :, 0] == 0.0).all()  # at the origin, as kg's cells
        assert boxes[0, :, 1].tolist() == edges
        final = (replica / stage / "final.data").read_text()
        (xhi,) = re.findall(r"^0 (\S+) xlo xhi$", final, re.MULTILINE)
        assert float(xhi) == edges[0]
        record = read(replica / "seeds.json")["stages"][stage]
        assert record["set_box_lengths"] == edges
    assert len(texts) == 1  # the replicas' boxes are the same text: bit for bit
    return entry


def interrupt_after(process, path):
    """Send SIGINT once the file exists; return the stopped driver's output."""
    for _ in range(2400):
        if path.exists() or process.poll() is not None:
            break
        time.sleep(0.025)
    exists, running = path.exists(), process.poll() is None
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=60)
    assert exists and running, (
        f"{path.name} never appeared:\n{out[-2000:]}{err[-2000:]}"
    )
    assert process.returncode == 128 + signal.SIGINT
    return out


# ----- (a) the four histories, (f) their trajectories -----


@pytest.fixture(scope="module", params=list(HISTORIES))
def finished(request, tmp_path_factory):
    """One finished set of two replicas per history: (history, set directory)."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    runs = tmp_path_factory.mktemp(f"grest_{request.param}")
    done = grest(
        runs, "--kappa", "0", *SYSTEM, "--production-steps", PRODUCTION_STEPS,
        "--history", request.param, "--switch-time", "5", *HISTORIES[request.param],
    )  # fmt: skip
    set_dir = the_set(runs)
    assert f"set complete: {set_dir}" in done.stdout
    assert "warning: --kappa" not in done.stderr  # k_theta = 0 has no drift
    return request.param, set_dir


def test_a_history_runs_to_set_complete(finished):
    history, set_dir = finished
    target = HISTORIES[history][1]
    assert set_dir.name == f"grest_N{N_BEADS}_k0.0_fjc_{history}_T{target}_P0"
    recorded = read(set_dir / "set.json")
    assert recorded["model"] == "grest" and recorded["history"] == history
    assert recorded["pressure"] == 0.0 and recorded["switch_time"] == 5.0
    assert sorted(p.name for p in set_dir.glob("rep*")) == ["rep000", "rep001"]
    for replica in set_dir.glob("rep*"):
        assert sorted(p.name for p in replica.glob("T*")) == sorted(STAGES[history])
        switch_on = read_log(replica / "log.switchon.lammps")
        assert switch_on["step"][-1] == 1000
        # (rho = 0.85, T = 1) is two-phase for this model (Grest 2016), and
        # the switch-on starts there: the melt stays far from the density
        # floor (rhomin = 0.3) that would stop it
        assert switch_on["density"][0] == pytest.approx(0.85, rel=1e-6)
        assert switch_on["density"].min() > 0.8
        for log in replica.rglob("log*.lammps"):
            assert not re.search(r"^ERROR", log.read_text(), re.MULTILINE), log
        seeds = read(replica / "seeds.json")
        assert seeds["model"]["record"]["cutoff"] == 2.5
        assert seeds["model"]["record"]["published_pressure"] == 0.02
        assert seeds["provenance"]["citation"] == model.CITATION
        for name in ("models/grest/forcefield.in", "models/grest/model.py"):
            source = model.DIRECTORY / name.split("/")[2]
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            assert seeds["provenance"]["sha256"][name] == digest


def test_the_replicas_share_the_recorded_box(finished):
    history, set_dir = finished
    volumes = read(set_dir / "volumes.json")
    assert volumes["replicas"] == ["rep000", "rep001"]
    assert list(volumes["stages"]) == STAGES[history]
    for stage in STAGES[history]:
        entry = check_shared_box(set_dir, stage)
        own = [entry["replicas"][name]["volume"] for name in volumes["replicas"]]
        assert entry["mean_volume"] == float(np.mean(own))
        assert entry["temperature"] == float(stage[1:])
        for replica in set_dir.glob("rep*"):
            steps, _ = dump_frames(replica / stage / "traj.lammpstrj")
            assert steps == [*range(0, PRODUCTION_STEPS + 1, 500)]


def test_the_records_agree_with_the_thermo_logs(finished):
    history, set_dir = finished
    volumes = read(set_dir / "volumes.json")
    n_atoms = N_CHAINS * N_BEADS
    for stage in STAGES[history]:
        entry = volumes["stages"][stage]
        for replica in sorted(set_dir.glob("rep*")):
            where = replica / stage
            record = read(replica / "seeds.json")["stages"][stage]
            mine = entry["replicas"][replica.name]
            # volumes.json, seeds.json and the stage's own file hold one number
            words = (where / "volume.txt").read_text().split()
            assert float(words[0]) == mine["volume"] == record["volume"]
            assert float(words[1]) == mine["density"] == record["density"]
            assert int(words[2]) == record["average_steps"] == 1000
            assert record["set_volume"] == entry["mean_volume"]
            assert (1 + mine["linear_strain"]) ** 3 * mine["volume"] == pytest.approx(
                entry["mean_volume"], rel=1e-12
            )
            # the stage's log: the mean lies within what the box did while it
            # was averaged (thermo every 100 steps, the average every step)
            thermo = read_log(where / "log.stage.lammps")
            n_stage = record["ramp_steps"] + record["hold_steps"]
            assert thermo["step"][-1] == n_stage
            window = thermo["step"] >= n_stage - record["average_steps"]
            assert window.sum() == 11
            volume = thermo["volume"][window]
            assert volume.min() <= mine["volume"] <= volume.max()
            assert mine["density"] == pytest.approx(n_atoms / mine["volume"], rel=5e-3)
            assert (thermo["volume"] > MIN_EDGE**3).all()
            # each seed is the one LAMMPS was given
            stage_log = (where / "log.stage.lammps").read_text()
            assert f"2.0 {record['stage_langevin_seed']} zero yes" in stage_log
            production_log = (where / "log.production.lammps").read_text()
            assert f"2.0 {record['production_langevin_seed']} zero yes" in (
                production_log
            )
            # production: the recorded volume, and the target temperature
            production = read_log(where / "log.production.lammps")
            np.testing.assert_allclose(
                production["volume"], entry["mean_volume"], rtol=1e-6
            )
            settled = production["time"] >= 5.0  # 2.5 thermostat damping times
            assert production["step"][-1] == PRODUCTION_STEPS and settled.sum() == 31
            # Samples 2 tau apart (the Langevin damping time) are taken as
            # independent, so this is about five standard errors;
            # it also covers the bias of the finite timestep.
            noise = record["t_stop"] * math.sqrt(2 / (3 * n_atoms))
            tolerance = 5 * noise / math.sqrt(settled.sum() / 4)
            assert production["temp"][settled].mean() == pytest.approx(
                record["t_stop"], abs=tolerance
            )


def test_a_cooled_melt_is_denser_than_the_melt_it_came_from(finished):
    """Direction only: every stage ends denser than the T = 1 switch-on."""
    history, set_dir = finished
    for replica in set_dir.glob("rep*"):
        before = read_log(replica / "log.switchon.lammps")["density"][-1]
        densities = [
            read(replica / "seeds.json")["stages"][stage]["density"]
            for stage in STAGES[history]
        ]
        assert all(b > a for a, b in zip([before, *densities], densities, strict=False))


def test_the_production_trajectory_converts_and_loads(finished, tmp_path):
    """final.data of the stage's directory goes with its traj.lammpstrj."""
    history, set_dir = finished
    stage = STAGES[history][-1]
    entry = read(set_dir / "volumes.json")["stages"][stage]
    for replica in sorted(set_dir.glob("rep*")):
        where = replica / stage
        out = convert_lammps(
            where / "final.data",
            where / "traj.lammpstrj",
            tmp_path / f"{replica.name}.h5",
            log=where / "log.production.lammps",
        )
        trajectory = Trajectory(out)
        assert len(trajectory) == 9
        first, last = trajectory.frame(0), trajectory.frame(8)
        assert first.topology.chain_lengths.tolist() == [N_BEADS] * N_CHAINS
        assert (first.time, last.time) == (0.0, 20.0)  # 4000 steps of 0.005
        assert first.box.lo.tolist() == [0.0, 0.0, 0.0]
        assert first.box == last.box
        assert first.box.lengths.tolist() == entry["box_lengths"]
        bonds = np.diff(last.unwrapped().reshape(N_CHAINS, N_BEADS, 3), axis=1)
        assert np.linalg.norm(bonds, axis=2).max() < 1.5  # whole FENE chains


def test_the_quench_trajectory_converts_with_its_changing_box(finished, tmp_path):
    """The product of a quench is the stage's trajectory: constant pressure, so
    a box that changes from frame to frame and does not start at the origin."""
    history, set_dir = finished
    if history != "quench":
        pytest.skip("the stage trajectory is the product of a quench only")
    where = set_dir / "rep000" / STAGES[history][0]
    steps, boxes = dump_frames(where / "traj.stage.lammpstrj")
    assert steps == [0, 500, 1000, 1500, 2000]  # dense from the jump on
    assert (boxes[:, :, 0] != 0.0).all()
    out = convert_lammps(
        where / "final.data",
        where / "traj.stage.lammpstrj",
        tmp_path / "quench.h5",
        log=where / "log.stage.lammps",
    )
    trajectory = Trajectory(out)
    assert len(trajectory) == 5
    for index in range(5):
        frame = trajectory.frame(index)
        assert frame.time == pytest.approx(steps[index] * driver.DT_NPT)
        np.testing.assert_allclose(frame.box.lo, boxes[index, :, 0], rtol=1e-12)
        np.testing.assert_allclose(
            frame.box.lengths, boxes[index, :, 1] - boxes[index, :, 0], rtol=1e-12
        )
    # the quench compresses the melt
    assert np.prod(trajectory.frame(4).box.lengths) < np.prod(
        trajectory.frame(0).box.lengths
    )


# ----- (b) every Kremer-Grest protocol, (e) the drift warning -----


@pytest.mark.parametrize("protocol", list(PROTOCOLS))
def test_every_kg_protocol_hands_over_to_the_switch_on(tmp_path, protocol):
    """The protocol file of polyequil.melts ends in the switch-on, and
    k_theta = 1.5 warns about the drift on cooling and still runs."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    done = grest(
        tmp_path, "--kappa", "1.5", "--replicas", "2", "--n-chains", "24",
        "--n-beads", "12", "--production-steps", "500", "--start-kuhn-length",
        "--protocol", protocol, *PROTOCOLS[protocol], "--history", "isothermal",
        "--temperature", "0.8", "--switch-time", "5", "--hold-time", "5",
    )  # fmt: skip
    set_dir = the_set(tmp_path)
    assert f"set complete: {set_dir}" in done.stdout
    warning = "warning: --kappa 1.5: k_theta = 1.5 eps: the bending constant is fixed"
    assert done.stderr.count(warning) == 1
    assert "Grest 2016, Table I" in done.stderr and "<R^2> = 455" in done.stderr
    suffix = "" if protocol == "fast_pushoff" else f"_{protocol}"
    assert set_dir.name == (
        f"grest_N12_k1.5_msid_matching_fixed{suffix}_isothermal_T0.8_P0"
    )
    check_shared_box(set_dir, "T0.8")
    source = PROTOCOLS_DIR / f"{protocol}.in"
    for replica in sorted(set_dir.glob("rep*")):
        seeds = read(replica / "seeds.json")
        assert seeds["protocol"] == source.name and seeds["kappa"] == 1.5
        # the file LAMMPS ran is kg's own, as it is in the package
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        assert seeds["provenance"]["sha256"][f"protocols/{source.name}"] == digest
        logs = "".join(p.read_text() for p in sorted(replica.glob("log*.lammps")))
        assert not re.search(r"^ERROR", logs, re.MULTILINE)
        # prepared with the Kremer-Grest force field, then the file named
        assert 'include     "${wca}/forcefield.in"' in logs
        assert "pair_style  lj/cut 1.122462048309373" in logs
        assert 'include     "${nextfile}"' in logs
        table_protocol = protocol in ("gamers", "svaneborg2016", "auhl2003")
        assert ('include     "${protocols}/handover.in"' in logs) == table_protocol
        # the switch-on took the place of kg's production
        switch_on = (replica / "log.switchon.lammps").read_text()
        assert "pair_style  lj/cut 2.5" in switch_on
        assert "angle_coeff 1 1.5" in switch_on
        (pdamp,) = re.findall(
            r"^fix +barostat all nph iso 0.0 0.0 ([\d.]+) ptemp 1.0$",
            switch_on,
            re.MULTILINE,
        )
        assert float(pdamp) == 10.0
        (tdamp,) = re.findall(
            r"^fix +thermostat all langevin 1.0 1.0 ([\d.]+) \d+ zero yes$",
            switch_on,
            re.MULTILINE,
        )
        assert float(tdamp) == 2.0  # after every protocol, 21step too
        assert read_log(replica / "log.switchon.lammps")["step"][-1] == 1000
        assert (replica / "switchon.restart").exists()
        assert not (replica / "traj.lammpstrj").exists()
        assert not (replica / "final.data").exists()
        assert (replica / "T0.8" / "final.data").exists()
        production = read_log(replica / "T0.8" / "log.production.lammps")
        assert production["step"][-1] == 500
        assert (production["e_angle"] > 0.0).all()  # the bending is on


# ----- (c) a path with a space -----


def test_the_package_and_the_runs_may_be_in_directories_with_a_space(tmp_path):
    """A table protocol, so that the tables' path is used too."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    copy = tmp_path / "site packages"
    shutil.copytree(PROTOCOLS_DIR.parents[1], copy / "polyequil")
    forcefield = copy / "polyequil/melts/models/grest/forcefield.in"
    forcefield.write_text("# the copy in use\n" + forcefield.read_text())
    runs = tmp_path / "my runs"
    done = grest(
        runs, "--kappa", "1.5", "--replicas", "2", "--n-chains", "24", "--n-beads",
        "12", "--production-steps", "500", "--start-kuhn-length", "--protocol",
        "svaneborg2016", "--mainsteps", "200", "--history", "stepwise",
        "--temperature", "0.8", "--temperature-step", "0.1", "--step-time", "5",
        "--switch-time", "5", env=os.environ | {"PYTHONPATH": str(copy)},
    )  # fmt: skip
    set_dir = the_set(runs)
    assert f"set complete: {set_dir}" in done.stdout
    for stage in ("T0.9", "T0.8"):
        check_shared_box(set_dir, stage)
        for replica in set_dir.glob("rep*"):
            for log in ("log.stage.lammps", "log.production.lammps"):
                assert "# the copy in use" in (replica / stage / log).read_text()
    for replica in set_dir.glob("rep*"):
        assert "# the copy in use" in (replica / "log.switchon.lammps").read_text()


# ----- (d) an interrupted production -----


def test_an_interrupted_production_is_completed_by_the_same_command(tmp_path):
    """Stopped after a checkpoint, the productions resume in the same box and
    have every frame once."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    arguments = [
        "--runs", str(tmp_path), "--kappa", "0", *SYSTEM, "--production-steps",
        "20000", "--checkpoint-steps", "2000", "--history", "isothermal",
        "--temperature", "0.7", "--switch-time", "5", "--hold-time", "10",
    ]  # fmt: skip
    command = [sys.executable, "-m", "polyequil.melts.models.grest", *arguments]
    stage = tmp_path / f"grest_N{N_BEADS}_k0.0_fjc_isothermal_T0.7_P0/rep000/T0.7"
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    out = interrupt_after(process, stage / "checkpoint.4000.restart")
    # rep000 was in its production; the other replica may be anywhere
    assert "set complete" not in out and not (stage / "final.data").exists()
    set_dir = stage.parent.parent
    fixed = read(set_dir / "volumes.json")
    done = subprocess.run(command, check=True, capture_output=True, text=True)
    assert f"resuming {stage} from step" in done.stdout
    assert f"set complete: {set_dir}" in done.stdout
    assert read(set_dir / "volumes.json") == fixed  # the box was not fixed again
    check_shared_box(set_dir, "T0.7")
    for replica in set_dir.glob("rep*"):
        steps, _ = dump_frames(replica / "T0.7" / "traj.lammpstrj")
        assert steps == [*range(0, 10000, 500), 10000, 20000]
        assert not list((replica / "T0.7").glob("checkpoint.*"))
        thermo = read_log(replica / "T0.7" / "log.production.lammps")
        assert thermo["step"][-1] == 20000
    record = read(stage.parent / "seeds.json")["stages"]["T0.7"]
    (resume,) = record["resumes"]
    assert resume["from_step"] >= 4000 and resume["from_step"] % 2000 == 0
    assert resume["langevin_seed"] != record["production_langevin_seed"]
    again = subprocess.run(command, check=True, capture_output=True, text=True)
    assert again.stdout.count("skip (done)") == 2


def test_an_interrupted_stage_is_completed_by_the_same_command(tmp_path):
    """Stopped during the cooling ramp, after a checkpoint of the stage, the
    stages resume from their checkpoints and the set is completed."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    # a ramp of 10 tau (2000 steps) and a hold of 50 tau, the last 25 averaged:
    # checkpoints every 1000 steps up to step 7000, where the window starts
    arguments = [
        "--runs", str(tmp_path), "--kappa", "0", *SYSTEM, "--production-steps",
        "1000", "--checkpoint-steps", "1000", "--history", "cooling",
        "--temperature", "0.7", "--cooling-rate", "0.03", "--switch-time", "5",
        "--hold-time", "50",
    ]  # fmt: skip
    command = [sys.executable, "-m", "polyequil.melts.models.grest", *arguments]
    set_dir = tmp_path / f"grest_N{N_BEADS}_k0.0_fjc_cooling_T0.7_P0"
    stage = set_dir / "rep000/T0.7"
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    out = interrupt_after(process, stage / "stage.checkpoint.2000.restart")
    # rep000 was in its stage; the other replica may be anywhere
    assert f"stage done: {stage}" not in out
    assert not (set_dir / "volumes.json").exists()
    assert not (stage / "volume.txt").exists()
    done = subprocess.run(command, check=True, capture_output=True, text=True)
    assert f"resuming stage {stage} from step" in done.stdout
    assert f"set complete: {set_dir}" in done.stdout
    check_shared_box(set_dir, "T0.7")
    record = read(stage.parent / "seeds.json")["stages"]["T0.7"]
    (resume,) = record["stage_resumes"]
    assert 2000 <= resume["from_step"] <= 7000 and resume["from_step"] % 1000 == 0
    assert resume["langevin_seed"] != record["stage_langevin_seed"]
    for replica in set_dir.glob("rep*"):
        where = replica / "T0.7"
        assert not list(where.glob("stage.checkpoint.*"))
        steps, _ = dump_frames(where / "traj.stage.lammpstrj")
        assert steps == [0, 10000]  # the sparse grid, every frame once
        # the whole window was averaged in one run, whatever was interrupted
        assert (where / "volume.txt").read_text().split()[2] == "5000"
        thermo = read_log(where / "log.stage.lammps")
        assert thermo["step"][-1] == 12000 and thermo["step"][0] <= 7000
        window = thermo["step"] >= 7000
        own = read(set_dir / "volumes.json")["stages"]["T0.7"]["replicas"]
        volume = own[replica.name]["volume"]
        assert (
            thermo["volume"][window].min() <= volume <= thermo["volume"][window].max()
        )
    # the resumed stage of rep000 went on from its checkpoint
    assert read_log(stage / "log.stage.lammps")["step"][0] == resume["from_step"]
