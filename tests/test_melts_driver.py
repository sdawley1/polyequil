"""Tests of the shared driver (polyequil.melts.driver) with a switch-on model.

LAMMPS is replaced by a script that records its command line and writes the
files the real stages would, so the driver is tested without LAMMPS; the model
is a stand-in defined here.
"""

import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from polyequil._run import STOP_SIGNALS
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.io.lammps import convert_lammps
from polyequil.melts import driver
from polyequil.melts.model import Model
from polyequil.melts.volume import box_edges
from polyequil.observables.structure import structure_factor
from tests.conftest import (
    FAKE_MELT_LAMMPS,
    fake_lammps,
    no_exec_wrapper,
    process_alive,
    signal_at_lammps_call,
)

SET = "toy_N20_k0.0_fjc_isothermal_T0.5_P0"
ISOTHERMAL = ("--history", "isothermal", "--temperature", "0.5", "--hold-time", "10")


@pytest.fixture
def lmp(tmp_path, monkeypatch):
    """Path of the stand-in for LAMMPS; its calls go to tmp_path/calls."""
    fake = tmp_path / "fake_lmp"
    fake.write_text(FAKE_MELT_LAMMPS.format(python=sys.executable))
    fake.chmod(0o755)
    monkeypatch.setenv("FAKE_LMP_CALLS", str(tmp_path / "calls"))
    monkeypatch.delenv("FAKE_LMP_FAIL", raising=False)
    monkeypatch.delenv("FAKE_LMP_INTERRUPT", raising=False)
    for name in (
        "FAKE_LMP_INTERRUPT_STAGE",
        "FAKE_LMP_INTERRUPT_RESUME",
        "FAKE_LMP_DRIFT",
    ):
        monkeypatch.delenv(name, raising=False)
    return fake


@pytest.fixture
def toy(tmp_path):
    """A stand-in model; toy.hooked lists the calls of its write_files."""
    folder = tmp_path / "toy_model"
    folder.mkdir()
    (folder / "forcefield.in").write_text("pair_style lj/cut 2.5\n")
    (folder / "toy.py").write_text("# the hooks\n")
    hooked = []

    def check_kappa(kappa):
        if kappa == 9.0:
            raise ValidationError(f"the toy model has no stiffness {kappa}")
        return "toy chains drift on cooling" if kappa > 0.0 else None

    def write_files(tables, kappa):
        hooked.append((tables, kappa))
        (tables / "toy.table").write_text(f"# kappa {kappa}\n")
        return {"rcut": 2.5, "tablefile": "toy.table"}, {"tables": ["toy.table"]}

    model = Model("toy", folder, ("toy.py",), "Toy et al. (2026)", check_kappa,
                  write_files)  # fmt: skip
    return model, hooked


def calls(tmp_path, clear=False):
    """Return the calls of the stand-in LAMMPS so far, as (replica, stage, ...)."""
    path = tmp_path / "calls"
    if not path.exists():
        return []
    found = [json.loads(line) for line in path.read_text().splitlines()]
    if clear:
        path.unlink()
    return found


def where(call, runs):
    """Return a call's input file and working directory below the run set."""
    return call["script"], "/".join(Path(call["cwd"]).relative_to(runs).parts[1:])


def run(model, runs, lammps, *arguments, replicas=2, kappa="0"):
    """Run the driver on tiny systems; return its exit status (0 if it returned)."""
    argv = ["--runs", str(runs), "--n-chains", "40", "--n-beads", "20"]
    argv += ["--lammps", str(lammps), "--jobs", "1", "--production-steps", "1000"]
    argv += ["--kappa", kappa, "--replicas", str(replicas), "--switch-time", "5"]
    before = signal.getsignal(signal.SIGTERM)
    try:
        driver.main(model, [*argv, *arguments])
    except SystemExit as stop:
        return stop.code
    finally:
        assert signal.getsignal(signal.SIGTERM) is before  # handlers are restored
    return 0


def read(path):
    return json.loads(path.read_text())


# ----- seeds and names -----


@given(st.integers(0, 2**63 - 1), st.integers(0, 12))
def test_stage_seeds_are_valid_distinct_and_reproducible(root_seed, n_stages):
    seeds = driver.stage_seeds(root_seed, n_stages)
    flat = [seed for pair in seeds for seed in pair]
    assert len(seeds) == n_stages and len(set(flat)) == len(flat)
    assert all(type(seed) is int and 1 <= seed <= 900_000_000 for seed in flat)
    assert seeds == driver.stage_seeds(root_seed, n_stages)
    # a longer history keeps the seeds of its first stages
    assert driver.stage_seeds(root_seed, n_stages + 1)[:n_stages] == seeds
    # seeds the replica used before are never given again
    again = driver.stage_seeds(root_seed, n_stages, taken=flat)
    assert not set(flat) & {seed for pair in again for seed in pair}


def test_stage_seeds_reference_and_validation():
    def reference(root_seed, stage, kind):  # the scheme, written out
        sequence = np.random.SeedSequence(root_seed, spawn_key=(20261209, stage, kind))
        return int(sequence.generate_state(8)[0]) % 900_000_000 + 1

    seeds = driver.stage_seeds(7, 2)
    assert seeds == [(reference(7, 0, 0), reference(7, 0, 1)),
                     (reference(7, 1, 0), reference(7, 1, 1))]  # fmt: skip
    # not the seeds build_melt takes from the same root seed
    assert not {s for pair in seeds for s in pair} & set(
        int(w) for w in np.random.SeedSequence(7).generate_state(3)
    )
    skipped = driver.stage_seeds(7, 1, taken=[seeds[0][0]])[0][0]
    sequence = np.random.SeedSequence(7, spawn_key=(20261209, 0, 0))
    assert skipped == int(sequence.generate_state(8)[1]) % 900_000_000 + 1
    for root_seed, n_stages in [(-1, 1), (1, -1)]:
        with pytest.raises(ValidationError, match="-1"):
            driver.stage_seeds(root_seed, n_stages)


def test_set_names(toy):
    model, _ = toy

    def name(*arguments, kappa=1.5):
        ap = driver._parser(model)
        a = ap.parse_args(["--switch-time", "5", *arguments])
        return driver._set_name(model, a, kappa)

    assert name(*ISOTHERMAL, "--n-beads", "20", kappa=0.0) == SET
    assert (
        name("--history", "cooling", "--temperature", "0.30", "--pressure", "0.5",
             "--start-kuhn-length", "--protocol", "gamers", "--n-beads", "50")
        == "toy_N50_k1.5_msid_matching_fixed_gamers_cooling_T0.3_P0.5"
    )  # fmt: skip
    stepwise = name("--history", "stepwise", "--temperature", "1e-1", "--pressure=-1")
    assert stepwise.endswith("_fjc_stepwise_T0.1_P-1")


# ----- usage errors -----


@pytest.mark.parametrize(
    ("arguments", "named"),
    [
        (["--temperature", "0.5", "--hold-time", "10"], "--history"),
        (["--history", "isothermal", "--hold-time", "10"], "--temperature"),
        (["--history", "annealing", "--temperature", "0.5"], "annealing"),
        (["--history", "isothermal", "--temperature", "0.5"], "hold_time"),
        ([*ISOTHERMAL, "--cooling-rate", "1e-3"], "cooling_rate is only"),
        ([*ISOTHERMAL, "--pressure", "nan"], "--pressure"),
        ([*ISOTHERMAL, "--switch-time", "-5"], "switch_time"),
        ([*ISOTHERMAL, "--temperature", "-0.5"], "-0.5"),
        ([*ISOTHERMAL, "--production-steps", "0"], "--production-steps"),
        ([*ISOTHERMAL, "--n-beads", "2"], "--n-beads"),  # kg's own checks apply
        ([*ISOTHERMAL, "--lammps", "no-such-lammps"], "LAMMPS not found"),
        (["--history", "quench", "--temperature", "1.5", "--hold-time", "10"], "1.5"),
        (["--history", "cooling", "--temperature", "0.5", "--hold-time", "10"],
         "cooling_rate"),
        (["--history", "cooling", "--temperature", "0.5", "--hold-time", "10",
          "--cooling-rate", "0"], "cooling_rate"),
        (["--history", "stepwise", "--temperature", "0.5", "--step-time", "10"],
         "temperature_step"),
        (["--history", "stepwise", "--temperature", "0.5", "--step-time", "10",
          "--temperature-step", "0.1", "--hold-time", "10"], "hold_time is only"),
    ],
)  # fmt: skip
def test_bad_options_are_usage_errors(tmp_path, toy, lmp, capsys, arguments, named):
    assert run(toy[0], tmp_path / "runs", lmp, *arguments) == 2
    assert named in capsys.readouterr().err
    assert not (tmp_path / "runs").exists() and not calls(tmp_path)


def test_switch_time_is_required(tmp_path, toy, lmp, capsys):
    with pytest.raises(SystemExit) as stop:
        driver.main(toy[0], ["--runs", str(tmp_path / "runs"), *ISOTHERMAL])
    assert stop.value.code == 2 and "--switch-time" in capsys.readouterr().err


def test_a_refused_stiffness_is_a_usage_error(tmp_path, toy, lmp, capsys):
    model, hooked = toy
    assert run(model, tmp_path / "runs", lmp, *ISOTHERMAL, kappa="9") == 2
    assert "the toy model has no stiffness 9.0" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists() and not hooked and not calls(tmp_path)


def test_a_stiffness_warning_is_shown(tmp_path, toy, lmp, capsys):
    model, hooked = toy
    assert run(model, tmp_path / "runs", lmp, *ISOTHERMAL, kappa="1.5", replicas=1) == 0
    assert (
        "warning: --kappa 1.5: toy chains drift on cooling" in capsys.readouterr().err
    )
    assert [kappa for _, kappa in hooked] == [1.5]
    assert run(model, tmp_path / "other", lmp, *ISOTHERMAL, replicas=1) == 0
    assert "warning" not in capsys.readouterr().err


# ----- one isothermal set, end to end -----


def test_isothermal_runs_the_two_passes(tmp_path, toy, lmp, capsys):
    model, hooked = toy
    runs = tmp_path / "runs"
    assert run(model, runs, lmp, *ISOTHERMAL) == 0
    set_dir = runs / SET
    made = calls(tmp_path)
    # pass A for every replica (protocol with the switch-on, then the stage),
    # only then pass B
    assert [where(call, runs) for call in made] == [
        ("fast_pushoff.in", "rep000"), ("stage.in", "rep000/T0.5"),
        ("fast_pushoff.in", "rep001"), ("stage.in", "rep001/T0.5"),
        ("nvt.in", "rep000/T0.5"), ("nvt.in", "rep001/T0.5"),
    ]  # fmt: skip
    assert [call["folder"] for call in made] == ["protocols", "stages"] * 2 + [
        "stages"
    ] * 2
    seeds = read(set_dir / "rep000/seeds.json")
    record = seeds["stages"]["T0.5"]
    shared = {"wca": str(driver.WCA)}
    shared |= {"model": str(model.directory), "ktheta": "0.0", "press": "0.0"}
    shared |= {"dtnpt": "0.005", "rcut": "2.5", "tablefile": "toy.table"}
    assert made[0]["var"] == shared | {
        "nextfile": str(driver.STAGES / "switch_on.in"),
        "protocols": str(driver.PROTOCOLS_DIR),  # in the protocol session only
        "tables": "tables", "switchsteps": "1000",
        "vseed": str(seeds["velocity_seed"]), "lseed": str(seeds["langevin_seed"]),
        "switchseed": str(seeds["switch_on_langevin_seed"]),
        "switchtdamp": "2.0", "switchpdamp": "10.0",
    }  # fmt: skip
    assert made[1]["var"] == shared | {
        "tables": "../tables", "restartin": "../switchon.restart",
        "restartout": "stage.restart", "volfile": "volume.txt", "tstart": "1.0",
        "tstop": "0.5", "rampsteps": "0", "holdsteps": "2000", "avgsteps": "1000",
        "fastuntil": "0", "lseed": str(record["stage_langevin_seed"]),
        "checkpointevery": "200000", "tdamp": "2.0", "pdamp": "10.0",
    }  # fmt: skip
    volumes = read(set_dir / "volumes.json")
    assert made[4]["var"] == shared | {
        "tables": "../tables", "restartin": "stage.restart",
        "volume": repr(volumes["stages"]["T0.5"]["mean_volume"]), "temp": "0.5",
        "nprod": "1000", "fastuntil": "1000", "checkpointevery": "200000",
        "lseed": str(record["production_langevin_seed"]), "tdamp": "2.0",
        "dt": "0.005",
        **dict(zip(("boxx", "boxy", "boxz"),
                   map(repr, volumes["stages"]["T0.5"]["box_lengths"]), strict=True)),
    }  # fmt: skip
    assert made[4]["var"]["volume"] == made[5]["var"]["volume"]  # one box for the set
    # the model's hook: once per replica, its files and record kept
    assert hooked == [(set_dir / f"rep00{r}/tables", 0.0) for r in (0, 1)]
    assert (set_dir / "rep000/tables/toy.table").exists()
    assert seeds["model"] == {
        "name": "toy", "citation": "Toy et al. (2026)",
        "variables": {"rcut": 2.5, "tablefile": "toy.table"},
        "record": {"tables": ["toy.table"]},
    }  # fmt: skip
    assert not list(runs.rglob(".lock"))
    assert f"set complete: {set_dir}" in capsys.readouterr().out


def test_the_mean_volume_is_the_numpy_mean_of_the_replicas(tmp_path, toy, lmp):
    runs = tmp_path / "runs"
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=3) == 0
    set_dir = runs / SET
    names = ["rep000", "rep001", "rep002"]
    own = [
        float((set_dir / name / "T0.5/volume.txt").read_text().split()[0])
        for name in names
    ]
    assert len(set(own)) == 3  # the stand-in gives every replica its own volume
    volumes = read(set_dir / "volumes.json")
    entry = volumes["stages"]["T0.5"]
    assert volumes["replicas"] == names and entry["n_replicas"] == 3
    assert entry["mean_volume"] == float(np.mean(np.array(own)))
    assert entry["temperature"] == 0.5
    for name, volume in zip(names, own, strict=True):
        mine = entry["replicas"][name]
        assert mine["volume"] == volume and mine["n_samples"] == 1000
        assert mine["density"] == 800 / volume
        factor = 1.0 + mine["linear_strain"]
        assert volume * factor**3 == pytest.approx(entry["mean_volume"], rel=1e-12)
        # the replica's own record says the same
        record = read(set_dir / name / "seeds.json")["stages"]["T0.5"]
        assert record["volume"] == volume
        assert record["set_volume"] == entry["mean_volume"]
        assert record["linear_strain"] == mine["linear_strain"]


def test_records_of_a_set_and_its_replicas(tmp_path, toy, lmp):
    model, _ = toy
    runs = tmp_path / "runs"
    assert run(model, runs, lmp, *ISOTHERMAL, "--pressure", "0.5") == 0
    set_dir = runs / SET.replace("_P0", "_P0.5")
    recorded = read(set_dir / "set.json")
    assert recorded == recorded | {
        "model": "toy", "kappa": 0.0, "history": "isothermal", "temperature": 0.5,
        "pressure": 0.5, "switch_time": 5.0, "hold_time": 10.0, "cooling_rate": None,
        "temperature_step": None, "step_time": None, "timestep_npt": 0.005,
        "average_fraction": 0.5, "production_steps": 1000, "protocol": "fast_pushoff",
        "n_beads": 20, "n_chains": 40,
    }  # fmt: skip
    both = [read(set_dir / f"rep00{r}/seeds.json") for r in (0, 1)]
    used = []
    for r, seeds in enumerate(both):
        assert seeds["root_seed"] == driver._replica_seed(20261202, 20, 0.0, r)
        record = seeds["stages"]["T0.5"]
        pair = (record["stage_langevin_seed"], record["production_langevin_seed"])
        taken = (seeds["velocity_seed"], seeds["langevin_seed"])
        assert [pair] == driver.stage_seeds(seeds["root_seed"], 1, taken)
        used += [*pair, *taken]
        assert record == record | {
            "index": 0, "t_start": 1.0, "t_stop": 0.5, "ramp_steps": 0,
            "hold_steps": 2000, "average_steps": 1000, "timestep": 0.005,
        }  # fmt: skip
        assert seeds["stage_seed_scheme"] == driver.STAGE_SEED_SCHEME
    assert len(set(used)) == len(used)  # no seed is used twice
    provenance = both[0]["provenance"]
    assert (
        provenance["model"] == "toy" and provenance["citation"] == "Toy et al. (2026)"
    )
    assert provenance["command_line"][:2] == ["--runs", str(runs)]
    assert provenance["production_steps"] == 1000
    # every file by its path below melts/; the model's as models/<name>/<file>
    assert set(provenance["sha256"]) == {
        "driver.py", "model.py", "../_run.py", "history.py", "volume.py", "runset.py",
        "cell/build_melt.py", "cell/_data.py", "protocols/fast_pushoff.in",
        "models/kg/forcefield.in",
        "stages/switch_on.in", "stages/stage.in", "stages/stage_resume.in",
        "stages/nvt.in", "stages/resume.in", "models/toy/forcefield.in",
        "models/toy/toy.py",
    }  # fmt: skip
    assert "later_provenance" not in both[0] or both[0]["later_provenance"] == []


# ----- the other histories -----


def test_quench_dumps_densely_from_the_jump(tmp_path, toy, lmp):
    runs = tmp_path / "runs"
    quench = ("--history", "quench", "--temperature", "0.3")
    assert run(toy[0], runs, lmp, *quench, "--hold-time", "150", replicas=1) == 0
    _, stage, production = calls(tmp_path, clear=True)
    assert where(stage, runs) == ("stage.in", "rep000/T0.3")
    # 100 tau of dense frames, 20000 steps of the 30000 of the hold
    assert stage["var"] | {"fastuntil": "20000", "holdsteps": "30000"} == stage["var"]
    assert (stage["var"]["tstop"], stage["var"]["rampsteps"]) == ("0.3", "0")
    assert where(production, runs) == ("nvt.in", "rep000/T0.3")
    assert (runs / "toy_N20_k0.0_fjc_quench_T0.3_P0").is_dir()
    # a hold shorter than that is dense throughout
    assert (
        run(toy[0], tmp_path / "b", lmp, *quench, "--hold-time", "10", replicas=1) == 0
    )
    assert calls(tmp_path)[1]["var"]["fastuntil"] == "2000"


def test_cooling_ramps_then_holds(tmp_path, toy, lmp):
    runs = tmp_path / "runs"
    cooling = ("--history", "cooling", "--temperature", "0.4", "--cooling-rate", "0.01")
    assert run(toy[0], runs, lmp, *cooling, "--hold-time", "10", replicas=1) == 0
    made = calls(tmp_path)
    assert [where(call, runs) for call in made] == [
        ("fast_pushoff.in", "rep000"), ("stage.in", "rep000/T0.4"),
        ("nvt.in", "rep000/T0.4"),
    ]  # fmt: skip
    expected = {"tstart": "1.0", "tstop": "0.4", "rampsteps": "12000"}  # 60 tau
    expected |= {"holdsteps": "2000", "avgsteps": "1000", "fastuntil": "0"}
    assert made[1]["var"] | expected == made[1]["var"]
    assert made[2]["var"]["temp"] == "0.4"
    set_dir = runs / "toy_N20_k0.0_fjc_cooling_T0.4_P0"
    assert read(set_dir / "set.json")["cooling_rate"] == 0.01


def test_stepwise_repeats_the_passes_at_every_temperature(tmp_path, toy, lmp):
    runs = tmp_path / "runs"
    stepwise = ("--history", "stepwise", "--temperature", "0.5", "--step-time", "10")
    assert run(toy[0], runs, lmp, *stepwise, "--temperature-step", "0.2") == 0
    made = calls(tmp_path)
    passes = []
    for label in ("T0.8", "T0.6", "T0.5"):  # 0.2 does not divide 0.5: a last step 0.1
        passes += [("stage.in", f"rep000/{label}"), ("stage.in", f"rep001/{label}")]
        passes += [("nvt.in", f"rep000/{label}"), ("nvt.in", f"rep001/{label}")]
    passes[1:1] = [("fast_pushoff.in", "rep001")]
    assert [where(call, runs) for call in made] == [
        ("fast_pushoff.in", "rep000"),
        *passes,
    ]
    stages = [c for c in made if where(c, runs)[1].startswith("rep000/") and
              c["script"] == "stage.in"]  # fmt: skip
    # each stage continues from the end of the hold before it, not from production
    assert [(c["var"]["restartin"], c["var"]["tstart"], c["var"]["tstop"])
            for c in stages] == [
        ("../switchon.restart", "1.0", "0.8"),
        ("../T0.8/stage.restart", "0.8", "0.6"),
        ("../T0.6/stage.restart", "0.6", "0.5"),
    ]  # fmt: skip
    productions = [c for c in made if c["script"] == "nvt.in"]
    assert [c["var"]["temp"] for c in productions] == ["0.8"] * 2 + ["0.6"] * 2 + [
        "0.5"
    ] * 2
    assert all(c["var"]["restartin"] == "stage.restart" for c in productions)
    set_dir = runs / "toy_N20_k0.0_fjc_stepwise_T0.5_P0"
    volumes = read(set_dir / "volumes.json")["stages"]
    assert list(volumes) == ["T0.8", "T0.6", "T0.5"]
    for label, pair in zip(volumes, zip(*[iter(productions)] * 2, strict=True),
                           strict=True):  # fmt: skip
        own = [float((set_dir / rep / label / "volume.txt").read_text().split()[0])
               for rep in ("rep000", "rep001")]  # fmt: skip
        assert volumes[label]["mean_volume"] == float(np.mean(np.array(own)))
        assert {c["var"]["volume"] for c in pair} == {
            repr(volumes[label]["mean_volume"])
        }
    seeds = read(set_dir / "rep000/seeds.json")["stages"]
    used = [s[k] for s in seeds.values()
            for k in ("stage_langevin_seed", "production_langevin_seed")]  # fmt: skip
    assert len(set(used)) == 6 and [s["index"] for s in seeds.values()] == [0, 1, 2]


def test_several_stiffnesses_are_separate_sets(tmp_path, toy, lmp, capsys):
    runs = tmp_path / "runs"
    assert (
        run(toy[0], runs, lmp, *ISOTHERMAL, "--jobs", "2", kappa="0", replicas=1) == 0
    )
    capsys.readouterr()
    command = ["--runs", str(runs), "--n-chains", "40", "--n-beads", "20", "--lammps",
               str(lmp), "--production-steps", "1000", "--switch-time", "5",
               "--replicas", "1", "--kappa", "0", "1.5", "0", *ISOTHERMAL]  # fmt: skip
    driver.main(toy[0], command)
    out = capsys.readouterr().out
    assert out.count("set complete") == 2 and "2 replicas" in out
    stiff = runs / SET.replace("k0.0", "k1.5")
    assert read(stiff / "volumes.json")["replicas"] == ["rep000"]
    assert read(stiff / "set.json")["kappa"] == 1.5


# ----- failures, re-running, refusals -----


def test_a_failed_replica_blocks_the_average(tmp_path, toy, lmp, capsys, monkeypatch):
    runs = tmp_path / "runs"
    set_dir = runs / SET
    monkeypatch.setenv("FAKE_LMP_FAIL", "rep001:stage.in")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=3) == 1
    err = capsys.readouterr().err
    assert f"FAILED: {set_dir}/rep001/T0.5" in err
    assert "NO MEAN VOLUME" in err and "rep001 did not finish" in err
    assert "No average is taken over the other replicas" in err
    # the others finished their stage, but nothing was averaged or produced
    assert (set_dir / "rep000/T0.5/volume.txt").exists()
    assert (set_dir / "rep002/T0.5/volume.txt").exists()
    assert not (set_dir / "volumes.json").exists()
    made = calls(tmp_path, clear=True)
    assert "nvt.in" not in [call["script"] for call in made]
    assert not list(runs.rglob("final.data")) and not list(runs.rglob(".lock"))
    # the same command again runs what is missing, then averages and produces
    monkeypatch.delenv("FAKE_LMP_FAIL")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=3) == 0
    assert [where(call, runs) for call in calls(tmp_path)] == [
        ("stage.in", "rep001/T0.5"), ("nvt.in", "rep000/T0.5"),
        ("nvt.in", "rep001/T0.5"), ("nvt.in", "rep002/T0.5"),
    ]  # fmt: skip
    assert read(set_dir / "volumes.json")["stages"]["T0.5"]["n_replicas"] == 3


def test_a_failed_protocol_or_production_stops_the_set(tmp_path, toy, lmp, capsys,
                                                       monkeypatch):  # fmt: skip
    runs = tmp_path / "runs"
    monkeypatch.setenv("FAKE_LMP_FAIL", "rep000:fast_pushoff.in")
    assert run(toy[0], runs, lmp, *ISOTHERMAL) == 1
    assert "rep000 did not finish" in capsys.readouterr().err
    assert not (runs / SET / "rep000" / driver.SWITCHED).exists()
    monkeypatch.setenv("FAKE_LMP_FAIL", "rep001:nvt.in")
    assert run(toy[0], runs, lmp, *ISOTHERMAL) == 1
    captured = capsys.readouterr()
    assert f"FAILED: {runs / SET}/rep001/T0.5" in captured.err
    assert "set complete" not in captured.out
    assert (runs / SET / "rep000/T0.5/final.data").exists()
    assert not (runs / SET / "rep001/T0.5/final.data").exists()


def test_a_stage_that_leaves_no_volume_is_not_finished(tmp_path, toy, lmp, capsys):
    """LAMMPS returning 0 is not enough: the stage's files must be there."""
    broken = tmp_path / "broken_lmp"
    broken.write_text(lmp.read_text().replace('Path(var["volfile"])', 'Path("other")'))
    broken.chmod(0o755)
    assert run(toy[0], tmp_path / "runs", broken, *ISOTHERMAL, replicas=1) == 1
    assert "NO MEAN VOLUME" in capsys.readouterr().err
    assert not list(tmp_path.rglob(driver.STAGE_DONE))


def test_rerunning_skips_finished_work(tmp_path, toy, lmp, capsys):
    model, hooked = toy
    runs = tmp_path / "runs"
    assert run(model, runs, lmp, *ISOTHERMAL) == 0
    files = {p: p.read_bytes() for p in runs.rglob("*") if p.is_file()}
    calls(tmp_path, clear=True)
    capsys.readouterr()
    assert run(model, runs, lmp, *ISOTHERMAL) == 0
    assert not calls(tmp_path) and len(hooked) == 2  # no LAMMPS, no hook again
    assert capsys.readouterr().out.count("skip (done)") == 2
    assert files == {p: p.read_bytes() for p in runs.rglob("*") if p.is_file()}


def test_a_set_refuses_other_options(tmp_path, toy, lmp):
    runs = tmp_path / "runs"
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 0
    calls(tmp_path, clear=True)
    for change, named in (
        (["--hold-time", "20"], "hold_time: set has 10.0, now 20.0"),
        (["--switch-time", "6"], "switch_time: set has 5.0, now 6.0"),
        (["--production-steps", "777"], "production_steps"),
        (["--root-seed", "5"], "root_seed"),
    ):
        status = run(toy[0], runs, lmp, *ISOTHERMAL, *change, replicas=1)
        assert "other options" in status and named in status
    assert not calls(tmp_path)
    # another state point or history is another set, not a refusal
    assert run(toy[0], runs, lmp, *ISOTHERMAL, "--pressure", "1", replicas=1) == 0
    assert (runs / SET.replace("_P0", "_P1")).is_dir()


def test_replicas_cannot_change_once_the_volume_is_fixed(tmp_path, toy, lmp):
    runs = tmp_path / "runs"
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=2) == 0
    before = (runs / SET / "volumes.json").read_bytes()
    calls(tmp_path, clear=True)
    for replicas in (3, 1):
        status = run(toy[0], runs, lmp, *ISOTHERMAL, replicas=replicas)
        assert "would change the mean volume" in status and "rep000, rep001" in status
    assert not calls(tmp_path) and not (runs / SET / "rep002").exists()
    assert (runs / SET / "volumes.json").read_bytes() == before


def test_replicas_can_be_added_before_the_volume_is_fixed(tmp_path, toy, lmp,
                                                          monkeypatch):  # fmt: skip
    runs = tmp_path / "runs"
    monkeypatch.setenv("FAKE_LMP_FAIL", "rep001:stage.in")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=2) == 1
    monkeypatch.delenv("FAKE_LMP_FAIL")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=3) == 0
    assert read(runs / SET / "volumes.json")["stages"]["T0.5"]["n_replicas"] == 3


def test_a_stage_run_again_after_the_average_is_refused(tmp_path, toy, lmp, capsys):
    runs = tmp_path / "runs"
    assert run(toy[0], runs, lmp, *ISOTHERMAL) == 0
    stage = runs / SET / "rep001/T0.5"
    (stage / "volume.txt").write_text("23999.5 0.03 1000 23999.5 23999.5 6.25\n")
    (stage / "final.data").unlink()
    recorded = (runs / SET / "volumes.json").read_bytes()
    calls(tmp_path, clear=True)
    assert run(toy[0], runs, lmp, *ISOTHERMAL) == 1
    assert "has other volumes at T0.5" in capsys.readouterr().err
    assert not calls(tmp_path)
    assert (runs / SET / "volumes.json").read_bytes() == recorded


def test_a_locked_replica_stops_its_set(tmp_path, toy, lmp, capsys):
    runs = tmp_path / "runs"
    replica = runs / SET / "rep001"
    replica.mkdir(parents=True)
    (replica / ".lock").write_text("held by a test")
    assert run(toy[0], runs, lmp, *ISOTHERMAL) == 1
    captured = capsys.readouterr()
    assert f"skip (locked by another run): {replica}" in captured.out
    assert "rep001 did not finish" in captured.err
    assert (replica / ".lock").exists() and not (replica / "initial.data").exists()
    assert (runs / SET / "rep000/T0.5/volume.txt").exists()


def test_an_interrupted_production_resumes(tmp_path, toy, lmp, capsys, monkeypatch):
    runs = tmp_path / "runs"
    stage = runs / SET / "rep000/T0.5"
    monkeypatch.setenv("FAKE_LMP_INTERRUPT", "1")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    assert len(list(stage.glob("checkpoint.*.restart"))) == 2
    first = calls(tmp_path, clear=True)[-1]
    capsys.readouterr()
    monkeypatch.delenv("FAKE_LMP_INTERRUPT")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 0
    assert f"resuming {stage} from step 200" in capsys.readouterr().out
    (resumed,) = calls(tmp_path)  # neither the protocol nor the stage again
    assert where(resumed, runs) == ("resume.in", "rep000/T0.5")
    assert resumed["folder"] == "stages" and resumed["log"] == "log.resume.lammps"
    record = read(runs / SET / "rep000/seeds.json")["stages"]["T0.5"]
    (resume,) = record["resumes"]
    assert resume["from_step"] == 200
    assert resume["langevin_seed"] != record["production_langevin_seed"]
    assert resumed["var"] == first["var"] | {
        "checkpoint": "checkpoint.200.restart", "lseed": str(resume["langevin_seed"]),
        "nextfile": str(driver.STAGES / "nvt.in"),  # what resume.in goes on with
    }  # fmt: skip
    # the trajectory is cut back to the checkpoint, and the checkpoints are removed
    assert (stage / "traj.lammpstrj").read_text().count("ITEM: TIMESTEP") == 3
    assert "\n300\n" not in (stage / "traj.lammpstrj").read_text()
    assert not list(stage.glob("checkpoint.*")) and (stage / "final.data").exists()


def test_new_files_are_added_to_the_provenance(tmp_path, toy, lmp, monkeypatch):
    model, _ = toy
    runs = tmp_path / "runs"
    monkeypatch.setenv("FAKE_LMP_FAIL", "rep000:nvt.in")
    assert run(model, runs, lmp, *ISOTHERMAL, replicas=1) == 1
    first = read(runs / SET / "rep000/seeds.json")
    assert first.get("later_provenance", []) == []
    monkeypatch.delenv("FAKE_LMP_FAIL")
    (model.directory / "forcefield.in").write_text("pair_style lj/cut 3.0\n")
    assert run(model, runs, lmp, *ISOTHERMAL, replicas=1) == 0
    seeds = read(runs / SET / "rep000/seeds.json")
    (later,) = seeds["later_provenance"]
    assert later["first_used_for"] == "T0.5 production"
    assert (
        later["sha256"]["models/toy/forcefield.in"]
        != first["provenance"]["sha256"]["models/toy/forcefield.in"]
    )
    assert seeds["provenance"] == first["provenance"]


def test_a_model_variable_may_not_shadow_the_drivers(tmp_path, toy, lmp):
    model, _ = toy
    shadow = Model("toy", model.directory, (), "none", lambda kappa: None,
                   lambda tables, kappa: ({"tstop": 0.1}, {}))  # fmt: skip
    with pytest.raises(ValidationError, match="'tstop'"):
        run(shadow, tmp_path / "runs", lmp, *ISOTHERMAL, replicas=1)
    assert not list(tmp_path.rglob(".lock"))


# The toy model's command, run as a process. The stop signals are given their
# default action if they were ignored (a test run from a background shell),
# and {setup} may change the driver before main runs.
TOY_COMMAND = """\
import functools, signal
from pathlib import Path
from polyequil.melts import driver
from polyequil.melts.model import Model
for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):
    if signal.getsignal(number) is signal.SIG_IGN:
        signal.signal(number, signal.SIG_DFL)
{setup}
driver.main(Model("toy", Path({folder!r}), (), "none",
                  lambda kappa: None, lambda tables, kappa: ({{}}, {{}})))
"""


def toy_command(folder, model, lammps, setup=""):
    """The command line of the toy model's command on two tiny replicas."""
    script = folder / "toy_command.py"
    script.write_text(TOY_COMMAND.format(setup=setup, folder=str(model.directory)))
    command = [sys.executable, str(script), "--runs", str(folder / "runs")]
    command += ["--n-chains", "40", "--n-beads", "20", "--lammps", str(lammps)]
    command += ["--kappa", "0", "--replicas", "2", "--jobs", "1", *ISOTHERMAL]
    return [*command, "--switch-time", "5"]


def test_sigterm_stops_lammps(tmp_path, toy):
    """SIGTERM ends the running stand-in for LAMMPS and frees the lock."""
    model, _ = toy
    fake = fake_lammps(tmp_path / "slow_lmp", "touch started\nexec sleep 60\n")
    command = toy_command(tmp_path, model, fake)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    started = tmp_path / "runs" / SET / "rep000/started"
    for _ in range(300):
        if started.exists():
            break
        time.sleep(0.1)
    process.send_signal(signal.SIGTERM)
    _, err = process.communicate(timeout=20)  # also closes the pipes
    assert process.returncode == 128 + signal.SIGTERM
    assert not list(tmp_path.rglob(".lock"))
    assert not (tmp_path / "runs" / SET / "rep001/started").exists()
    assert b"NO MEAN VOLUME" not in err  # stopped, not failed


# ----- D-346: the stop reaches a run's whole process group -----

# A grace period short enough for a test, for the wrapper that ignores.
SHORT_GRACE = (
    "driver.stop_on_sigterm = functools.partial(driver.stop_on_sigterm, grace=0.5)"
)


def _end(process, pids):
    """Kill the command, its process group and the given processes."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)
    for pid in pids:
        if process_alive(pid):
            os.kill(pid, signal.SIGKILL)


def _stop_a_wrapped_melt(folder, model, signum, mode, ignored=None):
    """Run the toy command with NO_EXEC_WRAPPER as LAMMPS, send it ``signum`` once the
    grandchild runs; return its exit code and the pids of the wrapper and the
    grandchild still alive 5 s after the command ended (None: the command
    did not end within 40 s). With ``ignored``, the command starts with that
    signal ignored, and is sent it first: it must go on running."""
    wrapper = no_exec_wrapper(folder / "wrap_lmp")
    setup = SHORT_GRACE if mode == "ignore" else ""
    if ignored is not None:
        setup += f"\nsignal.signal({int(ignored)}, signal.SIG_IGN)"
    command = toy_command(folder, model, wrapper, setup)
    err = folder / "stderr.txt"
    with err.open("w") as stderr:  # not a pipe: a LAMMPS left behind holds it
        process = subprocess.Popen(
            command, env={**os.environ, "FAKE_LMP_MODE": mode},
            stdout=subprocess.DEVNULL, stderr=stderr, start_new_session=True,
        )  # fmt: skip
    pids: list[int] = []
    try:
        for _ in range(600):  # until the grandchild has started (30 s)
            found = list((folder / "runs").rglob("pids"))
            if found or process.poll() is not None:
                break
            time.sleep(0.05)
        assert found, err.read_text()
        pids = [int(p) for p in found[0].read_text().split()]
        if ignored is not None:
            process.send_signal(ignored)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=1.0)  # the time a stop would take to start
            assert process.poll() is None, "the ignored signal stopped the command"
            assert all(map(process_alive, pids)), "the ignored signal stopped a run"
        process.send_signal(signum)
        try:
            code = process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            return None, pids
        for _ in range(100):  # an orphan's zombie waits for its new parent
            if not any(map(process_alive, pids)):
                break
            time.sleep(0.05)
        return code, [pid for pid in pids if process_alive(pid)]
    finally:
        _end(process, pids)


def test_regression_D346_a_wrappers_lammps_stops_with_the_melt_command(tmp_path, toy):
    """D-346: SIGTERM reached only the process the melt driver started, so the
    LAMMPS of a wrapper that does not exec kept running. The run's whole
    process group is stopped now, and it is gone when the command exits."""
    code, alive = _stop_a_wrapped_melt(tmp_path, toy[0], signal.SIGTERM, "plain")
    assert not alive, "the wrapper's LAMMPS outlived the stop"
    assert code == 128 + signal.SIGTERM
    assert not list(tmp_path.rglob(".lock"))


# The toy model's folder is only read, so the examples may share it.
ONE_MODEL = settings(
    max_examples=2,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


@ONE_MODEL
@given(st.sampled_from(STOP_SIGNALS), st.sampled_from(["plain", "ignore"]))
@example(signum=signal.SIGTERM, mode="plain")  # the D-346 repro
@example(signum=signal.SIGINT, mode="ignore")  # escalation to SIGKILL
def test_every_stop_signal_ends_the_melt_commands_runs(toy, signum, mode):
    """Generalizes D-346 over the stop signals: the signal reaches every
    process of the run, a run that ignores it is killed after the grace
    period, the lock files are removed, and the command exits 128 + signal."""
    with tempfile.TemporaryDirectory() as folder:
        start = time.monotonic()
        code, alive = _stop_a_wrapped_melt(Path(folder), toy[0], signum, mode)
        assert not alive
        assert code == 128 + signum
        assert not list(Path(folder).rglob(".lock"))
        assert time.monotonic() - start < 40


@pytest.mark.parametrize("ignored", [signal.SIGINT, signal.SIGQUIT])
def test_a_stop_signal_ignored_at_the_start_stays_ignored(tmp_path, toy, ignored):
    """A melt started with & from a script has SIGINT and SIGQUIT ignored:
    it goes on running when it gets one, and SIGTERM stops it (D-346)."""
    code, alive = _stop_a_wrapped_melt(
        tmp_path, toy[0], signal.SIGTERM, "plain", ignored=ignored
    )
    assert not alive
    assert code == 128 + signal.SIGTERM


# D-346 (review of #74, S3): main's finally removes the lock files with the
# handlers installed; the handler took the session's lock unlock holds, so a
# stop signal there deadlocked the command on itself. The script signals the
# command inside unlock, with the lock held.
SIGNAL_IN_UNLOCK = """\
unlocked = driver._Session.unlock
def unlock(self, replica=None):
    if replica is None:  # the last one, in main's finally
        with self.guard:
            signal.raise_signal({signum})
    unlocked(self, replica)
driver._Session.unlock = unlock
"""


def _signal_in_unlock(folder, model, signum):
    """Run the toy command with a LAMMPS that fails and SIGNAL_IN_UNLOCK;
    return its exit status, None if it hung for 30 s."""
    fake = fake_lammps(folder / "failing_lmp", "exit 1\n")
    setup = SIGNAL_IN_UNLOCK.format(signum=int(signum))
    process = subprocess.Popen(
        toy_command(folder, model, fake, setup), stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True,
    )  # fmt: skip
    try:
        return process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        return None
    finally:
        _end(process, [])


def test_regression_D346_a_stop_while_the_locks_are_removed_does_not_hang(
    tmp_path, toy
):
    """D-346: SIGTERM while main's finally removed the lock files hung the
    command for good: the handler waited for the lock unlock held."""
    status = _signal_in_unlock(tmp_path, toy[0], signal.SIGTERM)
    assert status is not None, "the stop hung on the session's lock"
    assert status == 128 + signal.SIGTERM
    assert not list(tmp_path.rglob(".lock"))


@ONE_MODEL
@given(st.sampled_from(STOP_SIGNALS))
@example(signum=signal.SIGTERM)  # the D-346 repro
def test_every_stop_signal_in_unlock_exits(toy, signum):
    """Generalizes the deadlock to every stop signal: the handler takes no
    lock the main thread may hold."""
    with tempfile.TemporaryDirectory() as folder:
        status = _signal_in_unlock(Path(folder), toy[0], signum)
        assert status == 128 + signum
        assert not list(Path(folder).rglob(".lock"))


def test_tables_and_the_models_variables_reach_every_run(
    tmp_path, toy, lmp, monkeypatch
):
    """`tables` is relative to where LAMMPS runs, so it never holds a space.

    LAMMPS splits an unquoted path at spaces and does not substitute variables
    inside quotes in pair_coeff, so a runs directory with a space must not
    appear in `tables`. Every run that includes forcefield.in (the protocol
    with the switch-on, each stage, nvt.in and resume.in) gets `tables` and
    the variables the model's write_files returned.
    """
    model, hooked = toy
    runs = tmp_path / "runs with a space"
    monkeypatch.setenv("FAKE_LMP_INTERRUPT", "1")
    assert run(model, runs, lmp, *ISOTHERMAL, replicas=1) == 1
    monkeypatch.delenv("FAKE_LMP_INTERRUPT")
    assert run(model, runs, lmp, *ISOTHERMAL, replicas=1) == 0
    made = calls(tmp_path)
    assert [call["script"] for call in made] == [
        "fast_pushoff.in",
        "stage.in",
        "nvt.in",
        "resume.in",
    ]
    replica = runs / SET / "rep000"
    assert hooked == [(replica / "tables", 0.0)]  # the hook gets the real path
    for call in made:
        tables = call["var"]["tables"]
        assert " " in call["cwd"] and " " not in tables
        assert tables == ("tables" if call["cwd"] == str(replica) else "../tables")
        # relative to the directory LAMMPS runs in, it is the model's table
        assert (Path(call["cwd"]) / tables / "toy.table").is_file()
        assert (call["var"]["rcut"], call["var"]["tablefile"]) == ("2.5", "toy.table")
        assert call["var"]["ktheta"] == "0.0"


# ----- the switch-on's own seed -----


@given(st.integers(0, 2**63 - 1), st.integers(0, 6))
def test_switch_on_seed_is_valid_reproducible_and_new(root_seed, n_stages):
    stages = [s for pair in driver.stage_seeds(root_seed, n_stages) for s in pair]
    seed = driver.switch_on_seed(root_seed, stages)
    assert type(seed) is int and 1 <= seed <= 900_000_000
    assert seed == driver.switch_on_seed(root_seed, stages)
    assert seed not in stages
    # asking for it does not change the seeds of the stages (another stream)
    assert driver.switch_on_seed(root_seed, [seed]) != seed


def test_switch_on_seed_reference_and_validation():
    sequence = np.random.SeedSequence(7, spawn_key=(20261209, 0, 2))
    words = [int(w) % 900_000_000 + 1 for w in sequence.generate_state(8)]
    assert driver.switch_on_seed(7) == words[0]
    assert driver.switch_on_seed(7, taken=[words[0]]) == words[1]
    # the stages and productions keep the seeds they had before it existed
    flat = {s for pair in driver.stage_seeds(7, 3) for s in pair}
    assert words[0] not in flat
    with pytest.raises(ValidationError, match="-1"):
        driver.switch_on_seed(-1)


def test_the_switch_on_has_its_own_recorded_seed(tmp_path, toy, lmp):
    runs = tmp_path / "runs"
    stepwise = ("--history", "stepwise", "--temperature", "0.6", "--step-time", "10")
    assert run(toy[0], runs, lmp, *stepwise, "--temperature-step", "0.2") == 0
    switch_ons = [c for c in calls(tmp_path) if c["script"] == "fast_pushoff.in"]
    used = []
    for r, call in enumerate(switch_ons):
        seeds = read(runs / f"toy_N20_k0.0_fjc_stepwise_T0.6_P0/rep00{r}/seeds.json")
        own = [seeds["velocity_seed"], seeds["langevin_seed"]]
        pairs = driver.stage_seeds(seeds["root_seed"], 2, own)
        stages = [seed for pair in pairs for seed in pair]
        assert [
            (s["stage_langevin_seed"], s["production_langevin_seed"])
            for s in seeds["stages"].values()
        ] == pairs  # unchanged by the new seed
        seed = seeds["switch_on_langevin_seed"]
        assert seed == driver.switch_on_seed(seeds["root_seed"], [*own, *stages])
        assert seed not in own and seed not in stages
        # the protocol keeps its seed; the switch-on is given the new one
        assert call["var"]["lseed"] == str(seeds["langevin_seed"])
        assert call["var"]["switchseed"] == str(seed)
        assert "(20261209, 0, 2)" in seeds["stage_seed_scheme"]
        used.append(seed)
    assert len(set(used)) == 2
    # no later run is given it
    assert all("switchseed" not in c["var"] for c in calls(tmp_path)
               if c["script"] != "fast_pushoff.in")  # fmt: skip


def test_a_model_variable_may_not_shadow_the_switch_on_seed(tmp_path, toy, lmp):
    shadow = Model("toy", toy[0].directory, (), "none", lambda kappa: None,
                   lambda tables, kappa: ({"switchseed": 5}, {}))  # fmt: skip
    with pytest.raises(ValidationError, match="'switchseed'"):
        run(shadow, tmp_path / "runs", lmp, *ISOTHERMAL, replicas=1)


# ----- resuming a constant-pressure stage -----


def test_stage_checkpoints_are_listed_newest_first(tmp_path):
    for name in ("stage.checkpoint.900.restart", "stage.checkpoint.10000.restart",
                 "stage.checkpoint.x.restart", "checkpoint.50.restart",
                 "stage.restart"):  # fmt: skip
        (tmp_path / name).write_text("")
    found = driver._stage_checkpoints(tmp_path)
    assert [(step, path.name) for step, path in found] == [
        (10000, "stage.checkpoint.10000.restart"),
        (900, "stage.checkpoint.900.restart"),
    ]
    # and production's checkpoints are not mistaken for a stage's, or the reverse
    assert [step for step, _ in driver._checkpoints(tmp_path)] == [50]


def test_an_interrupted_stage_resumes(tmp_path, toy, lmp, capsys, monkeypatch):
    runs = tmp_path / "runs"
    stage = runs / SET / "rep000/T0.5"
    monkeypatch.setenv("FAKE_LMP_INTERRUPT_STAGE", "100,200")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    assert len(list(stage.glob("stage.checkpoint.*.restart"))) == 2
    assert not (stage / driver.STAGE_DONE).exists()
    assert not (stage / "volume.txt").exists()
    first = calls(tmp_path, clear=True)[-1]
    assert first["script"] == "stage.in"
    capsys.readouterr()
    monkeypatch.delenv("FAKE_LMP_INTERRUPT_STAGE")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 0
    assert f"resuming stage {stage} from step 200" in capsys.readouterr().out
    resumed, production = calls(tmp_path)  # neither the protocol nor stage.in again
    assert where(resumed, runs) == ("stage_resume.in", "rep000/T0.5")
    assert resumed["folder"] == "stages"
    assert resumed["log"] == "log.stage_resume.lammps"
    assert where(production, runs) == ("nvt.in", "rep000/T0.5")
    seeds = read(runs / SET / "rep000/seeds.json")
    record = seeds["stages"]["T0.5"]
    (resume,) = record["stage_resumes"]
    assert resume["from_step"] == 200
    entropy = [record["stage_langevin_seed"], 200, 0]  # as kg's productions
    assert resume["langevin_seed"] == (
        int(np.random.SeedSequence(entropy).generate_state(1)[0]) % 900_000_000 + 1
    )
    assert resume["langevin_seed"] not in (
        record["stage_langevin_seed"], record["production_langevin_seed"],
        seeds["langevin_seed"], seeds["switch_on_langevin_seed"],
    )  # fmt: skip
    # the same variables, with the checkpoint in place of the stage's start
    expected = {k: v for k, v in first["var"].items() if k != "restartin"}
    expected |= {"checkpoint": "stage.checkpoint.200.restart"}
    expected |= {"nextfile": str(driver.STAGES / "stage.in")}  # stage_resume.in's
    assert resumed["var"] == expected | {"lseed": str(resume["langevin_seed"])}
    assert "resumes" not in record  # those are the production's
    assert production["var"]["lseed"] == str(record["production_langevin_seed"])
    # the trajectory is cut back to the checkpoint; markers and files are a
    # finished stage's, with the whole window in the volume
    assert (stage / "traj.stage.lammpstrj").read_text().count("ITEM: TIMESTEP") == 3
    assert "\n300\n" not in (stage / "traj.stage.lammpstrj").read_text()
    assert not list(stage.glob("stage.checkpoint.*"))
    assert (stage / driver.STAGE_DONE).exists() and (stage / "final.data").exists()
    assert (stage / "volume.txt").read_text().split()[2] == "1000"
    assert record["n_samples"] == record["average_steps"] == 1000


def test_a_stage_is_never_resumed_from_inside_the_averaging_window(
    tmp_path, toy, lmp, capsys, monkeypatch
):
    """hold 2000 steps, average over the last 1000: step 1000 is the last start
    from which the whole window is run again."""
    runs = tmp_path / "runs"
    stage = runs / SET / "rep000/T0.5"
    monkeypatch.setenv("FAKE_LMP_INTERRUPT_STAGE", "900,1000,1001,1500")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    monkeypatch.delenv("FAKE_LMP_INTERRUPT_STAGE")
    calls(tmp_path, clear=True)
    capsys.readouterr()
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 0
    captured = capsys.readouterr()
    resumed = calls(tmp_path)[0]
    assert resumed["script"] == "stage_resume.in"
    assert resumed["var"]["checkpoint"] == "stage.checkpoint.1000.restart"
    for step in (1001, 1500):
        assert f"stage.checkpoint.{step}.restart is inside the averaging" in (
            captured.err
        )
    assert f"resuming stage {stage} from step 1000" in captured.out
    text = (stage / "traj.stage.lammpstrj").read_text()
    assert text.count("ITEM: TIMESTEP") == 11 and "\n1100\n" not in text
    assert (stage / "volume.txt").read_text().split()[2] == "1000"
    record = read(runs / SET / "rep000/seeds.json")["stages"]["T0.5"]
    assert [r["from_step"] for r in record["stage_resumes"]] == [1000]


def test_a_stage_with_checkpoints_only_inside_the_window_starts_again(
    tmp_path, toy, lmp, capsys, monkeypatch
):
    runs = tmp_path / "runs"
    stage = runs / SET / "rep000/T0.5"
    monkeypatch.setenv("FAKE_LMP_INTERRUPT_STAGE", "1500")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    first = calls(tmp_path, clear=True)[-1]
    monkeypatch.delenv("FAKE_LMP_INTERRUPT_STAGE")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 0
    again = calls(tmp_path)[0]
    assert again["script"] == "stage.in" and again["var"] == first["var"]
    assert "inside the averaging" in capsys.readouterr().err
    assert not list(stage.glob("stage.checkpoint.*"))
    record = read(runs / SET / "rep000/seeds.json")["stages"]["T0.5"]
    assert "stage_resumes" not in record  # the same seed: it replaces the attempt
    assert (stage / "volume.txt").read_text().split()[2] == "1000"


def test_checkpoints_that_cannot_be_continued_are_kept_for_the_user(
    tmp_path, toy, lmp, capsys, monkeypatch
):
    """Each checkpoint is tried, newest first; if none continues, the stage is
    failed and nothing is deleted. Without checkpoints it starts again."""
    runs = tmp_path / "runs"
    stage = runs / SET / "rep000/T0.5"
    monkeypatch.setenv("FAKE_LMP_INTERRUPT_STAGE", "100,200")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    monkeypatch.delenv("FAKE_LMP_INTERRUPT_STAGE")
    monkeypatch.setenv("FAKE_LMP_FAIL", "rep000:stage_resume.in")
    calls(tmp_path, clear=True)
    capsys.readouterr()
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    made = calls(tmp_path, clear=True)
    assert [c["script"] for c in made] == ["stage_resume.in", "stage_resume.in"]
    assert [c["var"]["checkpoint"] for c in made] == [
        "stage.checkpoint.200.restart", "stage.checkpoint.100.restart",
    ]  # fmt: skip
    err = capsys.readouterr().err
    assert "stage.checkpoint.200.restart could not be continued; trying" in err
    assert f"no checkpoint of {stage} could be continued" in err
    assert "delete its stage.checkpoint.*.restart files" in err
    assert f"FAILED: {stage}" in err
    assert len(list(stage.glob("stage.checkpoint.*"))) == 2
    assert not (stage / driver.STAGE_DONE).exists()
    # every attempt is recorded, each with a seed of its own
    record = read(runs / SET / "rep000/seeds.json")["stages"]["T0.5"]
    assert [r["from_step"] for r in record["stage_resumes"]] == [200, 100]
    tried = [r["langevin_seed"] for r in record["stage_resumes"]]
    assert len({*tried, record["stage_langevin_seed"]}) == 3
    assert [c["var"]["lseed"] for c in made] == [*map(str, tried)]
    # the user deletes them: the stage starts again, with its first seed
    for path in stage.glob("stage.checkpoint.*"):
        path.unlink()
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 0
    again = calls(tmp_path)[0]
    assert again["script"] == "stage.in"
    assert again["var"]["lseed"] == str(record["stage_langevin_seed"])
    assert again["var"]["restartin"] == "../switchon.restart"


def test_the_checkpoint_interval_reaches_the_stages(tmp_path, toy, lmp):
    runs = tmp_path / "runs"
    assert run(toy[0], runs, lmp, *ISOTHERMAL, "--checkpoint-steps", "500",
               replicas=1) == 0  # fmt: skip
    _, stage, production = calls(tmp_path)
    assert stage["var"]["checkpointevery"] == "500"
    assert production["var"]["checkpointevery"] == "500"


def test_stage_resume_is_in_the_provenance(tmp_path, toy, lmp):
    runs = tmp_path / "runs"
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 0
    provenance = read(runs / SET / "rep000/seeds.json")["provenance"]
    assert "stages/stage_resume.in" in provenance["sha256"]
    assert "stage_resume.in" in driver.LAMMPS_FILES[True]


# ----- a model's notes in --help -----


def test_a_model_s_notes_are_in_the_help(toy, capsys):
    model, _ = toy
    noted = Model("toy", model.directory, (), "Toy et al. (2026)", lambda kappa: None,
                  lambda tables, kappa: ({}, {}),
                  notes="Toy chains need --kappa 1.5.\n  It is a toy.")  # fmt: skip
    with pytest.raises(SystemExit) as stop:
        driver.main(noted, ["--help"])
    shown = capsys.readouterr().out
    assert stop.value.code == 0
    # after the driver's own description, as written, before the options
    assert "Toy chains need --kappa 1.5.\n  It is a toy." in shown
    assert shown.index("Usage (one line each):") < shown.index("Toy chains need")
    assert shown.index("Toy chains need") < shown.index("\nthermal history:")
    with pytest.raises(SystemExit):
        driver.main(model, ["--help"])
    plain = capsys.readouterr().out
    assert "Toy chains" not in plain and "Model: toy (Toy et al. (2026))" in plain


# ----- one box for the replicas of a set (D-023) -----


def test_regression_D023_every_replica_is_given_the_same_box(tmp_path, toy, lmp):
    """D-023: the production box is computed once per set and handed to every
    replica as the same text, not scaled inside LAMMPS from each one's own."""
    runs = tmp_path / "runs"
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=4) == 0
    set_dir = runs / SET
    entry = read(set_dir / "volumes.json")["stages"]["T0.5"]
    productions = [c for c in calls(tmp_path) if c["script"] == "nvt.in"]
    assert len(productions) == 4
    given_boxes = {tuple(c["var"][name] for name in ("boxx", "boxy", "boxz"))
                   for c in productions}  # fmt: skip
    assert given_boxes == {tuple(repr(edge) for edge in entry["box_lengths"])}
    # the set's mean volume in the shape of the set's cell
    shapes = [read(set_dir / f"rep00{r}/seeds.json")["box_lengths"] for r in range(4)]
    assert all(shape == shapes[0] for shape in shapes)
    assert tuple(entry["box_lengths"]) == box_edges(entry["mean_volume"], shapes[0])
    assert np.prod(entry["box_lengths"]) == pytest.approx(entry["mean_volume"],
                                                          rel=1e-12)  # fmt: skip
    # the replicas' own volumes differ, and each keeps its own strain on record
    own = [mine["volume"] for mine in entry["replicas"].values()]
    assert len(set(own)) == 4
    for name, mine in entry["replicas"].items():
        record = read(set_dir / name / "seeds.json")["stages"]["T0.5"]
        assert record["linear_strain"] == mine["linear_strain"]
        assert record["set_box_lengths"] == entry["box_lengths"]
    # volume is still passed (nvt.in by hand needs nothing else)
    assert {c["var"]["volume"] for c in productions} == {repr(entry["mean_volume"])}


def test_regression_D023_each_temperature_and_an_elongated_cell(tmp_path, toy, lmp):
    """Stepwise: a box per temperature; a cell that is not cubic keeps its shape."""
    runs = tmp_path / "runs"
    stepwise = ("--history", "stepwise", "--temperature", "0.6", "--step-time", "10",
                "--temperature-step", "0.2", "--alignment", "0.3")  # fmt: skip
    assert run(toy[0], runs, lmp, *stepwise, replicas=3) == 0
    (set_dir,) = runs.iterdir()
    stages = read(set_dir / "volumes.json")["stages"]
    shape = read(set_dir / "rep000/seeds.json")["box_lengths"]
    assert shape[2] > 1.5 * shape[0]
    boxes = []
    for label in ("T0.8", "T0.6"):
        box = stages[label]["box_lengths"]
        assert tuple(box) == box_edges(stages[label]["mean_volume"], shape)
        given_boxes = {
            tuple(c["var"][name] for name in ("boxx", "boxy", "boxz"))
            for c in calls(tmp_path)
            if c["script"] == "nvt.in" and c["cwd"].endswith(label)
        }
        assert given_boxes == {tuple(repr(edge) for edge in box)}
        boxes.append(tuple(box))
    assert boxes[0] != boxes[1]


def test_replicas_built_with_different_cells_get_no_box(tmp_path, toy, lmp, capsys,
                                                        monkeypatch):  # fmt: skip
    runs = tmp_path / "runs"
    monkeypatch.setenv("FAKE_LMP_FAIL", "rep001:stage.in")
    assert run(toy[0], runs, lmp, *ISOTHERMAL) == 1
    monkeypatch.delenv("FAKE_LMP_FAIL")
    path = runs / SET / "rep001/seeds.json"
    seeds = read(path)
    seeds["box_lengths"][2] *= 1.5
    path.write_text(json.dumps(seeds))
    calls(tmp_path, clear=True)
    capsys.readouterr()
    assert run(toy[0], runs, lmp, *ISOTHERMAL) == 1
    err = capsys.readouterr().err
    assert "NO MEAN VOLUME" in err and "box_lengths" in err and "rep001" in err
    assert "nvt.in" not in [c["script"] for c in calls(tmp_path)]
    assert not (runs / SET / "volumes.json").exists()


@pytest.mark.lammps
def test_regression_D023_the_replicas_of_a_set_have_one_box_in_lammps(tmp_path):
    """Four replicas, two temperatures, real LAMMPS: at each temperature the
    BOX BOUNDS of all productions are the same text, and the structure factor
    of the converted replicas averages mode by mode."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    folder = tmp_path / "lj_model"
    folder.mkdir()
    (folder / "forcefield.in").write_text(
        "bond_style  fene\nbond_coeff  1 30.0 1.5 1.0 1.0\n"
        "angle_style cosine\nangle_coeff 1 ${ktheta}\nspecial_bonds fene\n"
        "pair_style  lj/cut 2.5\npair_modify shift yes\n"
        "pair_coeff  * * 1.0 1.0 2.5\nneighbor    0.4 bin\n"
        "neigh_modify every 1 delay 0 check yes\ncomm_modify cutoff 2.9\n"
    )
    model = Model("lj", folder, (), "none: a test", lambda kappa: None,
                  lambda tables, kappa: ({}, {}))  # fmt: skip
    runs = tmp_path / "runs"
    argv = ["--runs", str(runs), "--n-chains", "40", "--n-beads", "20", "--kappa", "0"]
    argv += ["--replicas", "4", "--jobs", "4", "--switch-time", "2"]
    argv += ["--history", "stepwise", "--temperature", "0.8", "--temperature-step"]
    argv += ["0.1", "--step-time", "5", "--production-steps", "1000"]
    driver.main(model, argv)
    (set_dir,) = runs.iterdir()
    replicas = sorted(set_dir.glob("rep00*"))
    assert len(replicas) == 4
    volumes = read(set_dir / "volumes.json")["stages"]
    boxes = {}
    for label in ("T0.9", "T0.8"):
        bounds = set()
        for replica in replicas:
            text = (replica / label / "traj.lammpstrj").read_text()
            found = re.findall(
                r"ITEM: BOX BOUNDS[^\n]*\n([^\n]*\n[^\n]*\n[^\n]*\n)", text
            )
            assert len(found) == 3  # steps 0, 500 and 1000
            bounds |= set(found)
        (box,) = bounds  # one text for every frame of every replica
        highs = [float(line.split()[1]) for line in box.splitlines()]
        assert [float(line.split()[0]) for line in box.splitlines()] == [0.0] * 3
        assert highs == volumes[label]["box_lengths"]
        own = [mine["volume"] for mine in volumes[label]["replicas"].values()]
        assert len(set(own)) == 4  # each replica came with a volume of its own
        boxes[label] = box
        files = [
            convert_lammps(replica / label / "final.data",
                           replica / label / "traj.lammpstrj",
                           tmp_path / f"{replica.name}_{label}.h5", dt=0.01)
            for replica in replicas
        ]  # fmt: skip
        result = TrajectoryEnsemble(files).evaluate(structure_factor, k_max=3.0)
        assert result.replica_count == 4 and np.all(result.mean > 0.0)
    assert boxes["T0.9"] != boxes["T0.8"]


# ----- damping times (D-022) -----


def test_regression_D022_damping_times_are_passed_and_recorded(tmp_path, toy, lmp):
    """D-022: the driver passes the damping times to every run under names no
    Kremer-Grest file defines (the switch-on) and records them."""
    runs = tmp_path / "runs"
    arguments = (*ISOTHERMAL, "--protocol", "21step", "--steps-per-ps", "1")
    assert run(toy[0], runs, lmp, *arguments, "--start-kuhn-length", replicas=1) == 0
    protocol, stage, production = calls(tmp_path)
    assert protocol["script"] == "21step.in"
    assert (protocol["var"]["switchtdamp"], protocol["var"]["switchpdamp"]) == (
        "2.0", "10.0",
    )  # fmt: skip
    assert not {"tdamp", "pdamp", "thermoevery"} & set(protocol["var"])
    assert (stage["var"]["tdamp"], stage["var"]["pdamp"]) == ("2.0", "10.0")
    assert production["var"]["tdamp"] == "2.0" and "pdamp" not in production["var"]
    (set_dir,) = runs.iterdir()
    seeds = read(set_dir / "rep000/seeds.json")
    assert seeds["damping_times"] == {"thermostat": 2.0, "barostat": 10.0}
    assert (driver.TDAMP, driver.PDAMP) == (2.0, 10.0)
    for name in ("tdamp", "switchtdamp", "switchpdamp", "switchthermo"):
        shadow = Model("toy", toy[0].directory, (), "none", lambda kappa: None,
                       lambda tables, kappa, name=name: ({name: 1.0}, {}))  # fmt: skip
        with pytest.raises(ValidationError, match=f"'{name}'"):
            run(shadow, tmp_path / name, lmp, *ISOTHERMAL, replicas=1)


# ----- one timestep for the stages, the switch-on and the production -----


def test_regression_D031_one_timestep_for_stages_switch_on_and_production(
    tmp_path, toy, lmp
):
    """D-031: the production ran at dt = 0.01 in a box fixed at 0.005, so at
    another pressure: --timestep is used for all three runs and recorded."""
    runs = tmp_path / "runs"
    assert run(toy[0], runs, lmp, *ISOTHERMAL, "--timestep", "0.0025", replicas=1) == 0
    protocol, stage, production = calls(tmp_path, clear=True)
    assert protocol["var"]["dtnpt"] == stage["var"]["dtnpt"] == "0.0025"
    assert production["var"]["dt"] == "0.0025"
    # times become steps of that timestep: 5 tau and 10 tau
    assert protocol["var"]["switchsteps"] == "2000"
    assert (stage["var"]["holdsteps"], stage["var"]["avgsteps"]) == ("4000", "2000")
    recorded = read(runs / SET / "set.json")
    assert recorded["timestep"] == recorded["timestep_npt"] == 0.0025
    seeds = read(runs / SET / "rep000/seeds.json")
    assert seeds["timestep"] == seeds["stages"]["T0.5"]["timestep"] == 0.0025
    status = run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1)  # the default, 0.005
    assert "timestep: set has 0.0025, now 0.005" in status
    assert not calls(tmp_path)
    # the default
    assert run(toy[0], tmp_path / "b", lmp, *ISOTHERMAL, replicas=1) == 0
    protocol, stage, production = calls(tmp_path)
    assert protocol["var"]["dtnpt"] == stage["var"]["dtnpt"] == "0.005"
    assert production["var"]["dt"] == "0.005"
    assert read(tmp_path / "b" / SET / "set.json")["timestep"] == driver.DT_NPT == 0.005


@pytest.mark.parametrize(
    ("arguments", "named"),
    [
        ([*ISOTHERMAL, "--timestep", "0"], "--timestep"),
        ([*ISOTHERMAL, "--timestep", "nan"], "--timestep"),
        ([*ISOTHERMAL, "--timestep", "-0.005"], "--timestep"),
        # more steps than one LAMMPS run takes (2^31 - 1)
        ([*ISOTHERMAL, "--production-steps", "2147483648"], "--production-steps"),
        (["--history", "isothermal", "--temperature", "0.5", "--hold-time", "2e7"],
         "--hold-time"),
        ([*ISOTHERMAL, "--switch-time", "2e7"], "--switch-time"),
        # the messages name the flag typed, not only the Python parameter
        ([*ISOTHERMAL, "--cooling-rate", "1e-3"], "--cooling-rate"),
        (["--history", "cooling", "--temperature", "0.5", "--hold-time", "10"],
         "--cooling-rate"),
        (["--history", "stepwise", "--temperature", "0.5", "--step-time", "10"],
         "--temperature-step"),
        (["--history", "stepwise", "--temperature", "0.5", "--temperature-step", "0.1"],
         "--step-time"),
        (["--history", "isothermal", "--temperature", "0.5"], "--hold-time"),
        ([*ISOTHERMAL, "--temperature", "-0.5"], "--temperature"),
    ],
)  # fmt: skip
def test_bad_times_and_steps_name_the_flag(
    tmp_path, toy, lmp, capsys, arguments, named
):
    assert run(toy[0], tmp_path / "runs", lmp, *arguments) == 2
    assert named in capsys.readouterr().err.splitlines()[-1]
    assert not (tmp_path / "runs").exists() and not calls(tmp_path)


# ----- stationarity of the averaged volume -----


def test_half_means_and_variance_are_recorded(tmp_path, toy, lmp, capsys, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setenv("FAKE_LMP_DRIFT", "0.5")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=3) == 0
    entry = read(runs / SET / "volumes.json")["stages"]["T0.5"]
    volumes = []
    for name, mine in entry["replicas"].items():
        volume = mine["volume"]
        assert mine["volume_first_half"] == volume - 0.5
        assert mine["volume_second_half"] == volume + 0.5
        assert mine["volume_variance"] == 6.25
        record = read(runs / SET / name / "seeds.json")["stages"]["T0.5"]
        for key in ("volume_first_half", "volume_second_half", "volume_variance"):
            assert record[key] == mine[key]
        volumes.append(volume)
    assert entry["half_mean_drift"] == 1.0
    assert entry["replica_spread"] == float(np.std(np.array(volumes), ddof=1))
    assert entry["replica_spread"] > 1.0  # the stand-in's volumes differ by more
    assert "stationary" not in capsys.readouterr().err


def test_a_drifting_volume_is_warned_about(tmp_path, toy, lmp, capsys, monkeypatch):
    """Warned when |mean over replicas of (second half - first half)| is more
    than the sample standard deviation of the replicas' mean volumes."""
    runs = tmp_path / "runs"
    monkeypatch.setenv("FAKE_LMP_DRIFT", "5000")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=3) == 0
    entry = read(runs / SET / "volumes.json")["stages"]["T0.5"]
    assert entry["half_mean_drift"] == 10000.0 > entry["replica_spread"]
    err = capsys.readouterr().err
    (line,) = [line for line in err.splitlines() if "stationary" in line]
    assert line.startswith("warning:") and str(runs / SET) in line and "T0.5" in line
    assert "10000" in line and "longer" in line
    # shrinking is drifting too
    monkeypatch.setenv("FAKE_LMP_DRIFT", "-5000")
    assert run(toy[0], tmp_path / "b", lmp, *ISOTHERMAL, replicas=3) == 0
    assert "stationary" in capsys.readouterr().err


def test_one_replica_has_no_spread_and_no_warning(tmp_path, toy, lmp, capsys,
                                                  monkeypatch):  # fmt: skip
    runs = tmp_path / "runs"
    monkeypatch.setenv("FAKE_LMP_DRIFT", "5000")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 0
    entry = read(runs / SET / "volumes.json")["stages"]["T0.5"]
    assert entry["half_mean_drift"] == 10000.0 and entry["replica_spread"] is None
    assert "stationary" not in capsys.readouterr().err


def test_a_volume_file_without_half_means_fixes_no_volume(tmp_path, toy, lmp, capsys):
    old = tmp_path / "old_lmp"  # writes the three numbers only
    halves = 'f"{volume - drift:.17g} {volume + drift:.17g} 6.25'
    assert halves in lmp.read_text()
    old.write_text(lmp.read_text().replace(halves, 'f"'))
    old.chmod(0o755)
    assert run(toy[0], tmp_path / "runs", old, *ISOTHERMAL, replicas=1) == 1
    err = capsys.readouterr().err
    assert "NO MEAN VOLUME" in err and "half means" in err
    assert not (tmp_path / "runs" / SET / "volumes.json").exists()


# ----- a set keeps its replicas and its box -----


def test_regression_D027_a_missing_volumes_json_does_not_give_a_second_box(
    tmp_path, toy, lmp, capsys
):
    """D-027: with volumes.json gone, a set accepted another replica, took a
    new mean and completed with productions in two different boxes."""
    runs = tmp_path / "runs"
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=2) == 0
    path = runs / SET / "volumes.json"
    before = read(path)["stages"]["T0.5"]
    seeds = {r: (runs / SET / f"rep00{r}/seeds.json").read_bytes() for r in (0, 1)}
    path.unlink()
    calls(tmp_path, clear=True)
    capsys.readouterr()
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=3) == 1
    captured = capsys.readouterr()
    assert "NO MEAN VOLUME" in captured.err and "rep000" in captured.err
    assert "already has a production in the box" in captured.err
    assert "set complete" not in captured.out
    assert "nvt.in" not in [c["script"] for c in calls(tmp_path, clear=True)]
    assert not path.exists()  # no second mean is written
    for r in (0, 1):
        assert (runs / SET / f"rep00{r}/seeds.json").read_bytes() == seeds[r]
    # with the replicas it was made with, the same box comes out again
    (runs / SET / "rep002/T0.5/final.data").write_text("not a production of this set")
    assert "rep002" in run(toy[0], runs, lmp, *ISOTHERMAL, replicas=2)  # it is there
    for part in (runs / SET).glob("rep002"):
        shutil.rmtree(part)
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=2) == 0
    assert read(path)["stages"]["T0.5"] == before
    assert not calls(tmp_path)


def test_regression_D027_an_unreadable_volumes_json_is_an_error(tmp_path, toy, lmp):
    runs = tmp_path / "runs"
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=2) == 0
    path = runs / SET / "volumes.json"
    path.write_text('{"repl')
    calls(tmp_path, clear=True)
    for replicas in (2, 3):
        status = run(toy[0], runs, lmp, *ISOTHERMAL, replicas=replicas)
        assert str(path) in status and "cannot be read" in status
    assert not calls(tmp_path) and path.read_text() == '{"repl'
    assert not (runs / SET / "rep002").exists()


def test_regression_D028_a_failed_replica_cannot_be_dropped(tmp_path, toy, lmp,
                                                            monkeypatch):  # fmt: skip
    """D-028: before the volume was fixed, lowering --replicas completed the
    set without the replica that had failed."""
    runs = tmp_path / "runs"
    monkeypatch.setenv("FAKE_LMP_FAIL", "rep002:stage.in")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=3) == 1
    calls(tmp_path, clear=True)
    for replicas in (2, 1):
        status = run(toy[0], runs, lmp, *ISOTHERMAL, replicas=replicas)
        assert "rep002" in status and f"--replicas {replicas}" in status
        assert "never dropped" in status
    assert not calls(tmp_path)
    assert not (runs / SET / "volumes.json").exists()
    # with all of them, and the cause gone, the set completes
    monkeypatch.delenv("FAKE_LMP_FAIL")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=3) == 0
    assert read(runs / SET / "volumes.json")["replicas"] == ["rep000", "rep001",
                                                             "rep002"]  # fmt: skip


@given(st.integers(1, 6), st.integers(1, 6))
@example(3, 2)  # the repro of D-028
def test_replica_directories_beyond_the_count_are_refused(made, asked):
    """Generalizes D-028: a set with directories rep000 .. rep<made - 1> runs
    with --replicas asked only if asked >= made."""
    with tempfile.TemporaryDirectory() as tmp:
        set_dir = Path(tmp)
        for r in range(made):
            (set_dir / f"rep{r:03d}").mkdir()
        (set_dir / "report.txt").write_text("not a replica")
        names = [f"rep{r:03d}" for r in range(asked)]
        if asked >= made:
            driver._check_replicas(set_dir, names)
        else:
            with pytest.raises(SystemExit, match=f"rep{made - 1:03d}"):
                driver._check_replicas(set_dir, names)


# ----- continuations that never start leave no trace -----


@pytest.mark.parametrize(
    ("interrupt", "key", "dump", "marker"),
    [
        ("FAKE_LMP_INTERRUPT", "resumes", "traj.lammpstrj", "\n300\n"),
        (
            "FAKE_LMP_INTERRUPT_STAGE",
            "stage_resumes",
            "traj.stage.lammpstrj",
            "\n300\n",
        ),
    ],
)
def test_regression_D029_a_signal_leaves_no_record_of_continuations_not_started(
    tmp_path, toy, lmp, capsys, monkeypatch, interrupt, key, dump, marker
):
    """D-029: on a signal, the replicas still queued were given a resume
    record, a cut trajectory and a 'resuming' line without LAMMPS starting."""
    runs = tmp_path / "runs"
    monkeypatch.setenv(interrupt, "100,200" if "STAGE" in interrupt else "1")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=3) == 1
    monkeypatch.delenv(interrupt)
    calls(tmp_path, clear=True)
    capsys.readouterr()
    signal_at_lammps_call(monkeypatch, 1)
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=3) == 128 + signal.SIGTERM
    assert not calls(tmp_path)  # LAMMPS was never started
    out = capsys.readouterr().out
    assert out.count("resuming") == 1 and "rep000" in out.split("resuming")[1]
    for r in (1, 2):
        record = read(runs / SET / f"rep00{r}/seeds.json")["stages"]["T0.5"]
        assert key not in record
        assert marker in (runs / SET / f"rep00{r}/T0.5" / dump).read_text()
    # the first one's continuation was being started when the signal came
    first = read(runs / SET / "rep000/seeds.json")["stages"]["T0.5"]
    assert len(first[key]) == 1


def test_regression_D032_a_failed_resume_after_a_new_checkpoint_does_not_go_back(
    tmp_path, toy, lmp, capsys, monkeypatch
):
    """D-032: a continuation that wrote a newer checkpoint and then failed is
    not followed by one from an older checkpoint, also when a checkpoint
    inside the averaging window (never used) is the newest file there."""
    runs = tmp_path / "runs"
    stage = runs / SET / "rep000/T0.5"
    monkeypatch.setenv("FAKE_LMP_INTERRUPT_STAGE", "200,400,1500")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    monkeypatch.delenv("FAKE_LMP_INTERRUPT_STAGE")
    monkeypatch.setenv("FAKE_LMP_INTERRUPT_RESUME", "800")
    calls(tmp_path, clear=True)
    capsys.readouterr()
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    assert [c["var"].get("checkpoint") for c in calls(tmp_path, clear=True)] == [
        "stage.checkpoint.400.restart"
    ]
    err = capsys.readouterr().err
    assert "trying an earlier one" not in err and "could be continued" not in err
    assert f"FAILED: {stage}" in err
    assert (stage / "stage.checkpoint.800.restart").exists()


@given(st.sets(st.integers(0, 5000), max_size=6), st.integers(0, 5000))
@example({200, 400, 800, 1500}, 1000)  # the repro of D-032, after the attempt
def test_the_newest_usable_checkpoint_ignores_the_window(steps, last):
    """Generalizes D-032: progress is measured on the checkpoints that may be
    used, so one inside the averaging window never counts."""
    with tempfile.TemporaryDirectory() as tmp:
        for step in steps:
            (Path(tmp) / f"stage.checkpoint.{step}.restart").write_text("")
            (Path(tmp) / f"checkpoint.{step}.restart").write_text("")
        usable = [step for step in steps if step <= last]
        newest = driver._newest(driver.STAGE_PART, Path(tmp), last)
        assert newest == max(usable, default=-1)
        # a production has no window: every checkpoint may be used
        whole = driver._newest(driver.PRODUCTION_PART, Path(tmp), None)
        assert whole == max(steps, default=-1)


def test_a_second_resume_takes_another_seed(tmp_path, toy, lmp, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setenv("FAKE_LMP_INTERRUPT_STAGE", "200")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    monkeypatch.delenv("FAKE_LMP_INTERRUPT_STAGE")
    monkeypatch.setenv("FAKE_LMP_INTERRUPT_RESUME", "400")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    monkeypatch.setenv("FAKE_LMP_INTERRUPT_RESUME", "400")  # no progress this time
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    monkeypatch.delenv("FAKE_LMP_INTERRUPT_RESUME")
    calls(tmp_path, clear=True)
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 0
    record = read(runs / SET / "rep000/seeds.json")["stages"]["T0.5"]
    resumes = record["stage_resumes"]
    assert [r["from_step"] for r in resumes] == [200, 400, 200, 400]
    seeds = [r["langevin_seed"] for r in resumes]
    # the same checkpoint continued twice: two seeds, neither the stage's first
    assert len({*seeds, record["stage_langevin_seed"]}) == 5
    assert calls(tmp_path)[0]["var"]["lseed"] == str(seeds[-1])


# ----- what a failure names, stale files, provenance, rebuilding -----


def test_a_failed_preparation_or_switch_on_is_named_as_such(tmp_path, toy, lmp, capsys,
                                                            monkeypatch):  # fmt: skip
    runs = tmp_path / "runs"
    replica = runs / SET / "rep000"
    monkeypatch.setenv("FAKE_LMP_FAIL", "rep000:fast_pushoff.in")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    err = capsys.readouterr().err
    assert f"FAILED: the preparation protocol or the switch-on of {replica} " in err
    assert f"FAILED: {replica}/T0.5" not in err  # a directory that does not exist
    assert not (replica / "T0.5").exists()
    # a cell that cannot be built is named too
    monkeypatch.delenv("FAKE_LMP_FAIL")
    monkeypatch.setattr(driver, "_build", lambda *arguments: False)
    assert run(toy[0], tmp_path / "b", lmp, *ISOTHERMAL, replicas=1) == 1
    assert "FAILED to prepare: " in capsys.readouterr().err


def test_stale_stage_files_are_removed_before_a_stage_runs(tmp_path, toy, lmp,
                                                           monkeypatch):  # fmt: skip
    """A stage that fails must not be finished by the files of an older attempt."""
    runs = tmp_path / "runs"
    stage = runs / SET / "rep000/T0.5"
    monkeypatch.setenv("FAKE_LMP_FAIL", "rep000:stage.in")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    (stage / "stage.restart").write_text("stale")
    (stage / "volume.txt").write_text("23999.5 0.03 1000 23999.5 23999.5 6.25\n")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    assert not (stage / "stage.restart").exists()
    assert not (stage / "volume.txt").exists()
    assert not (stage / driver.STAGE_DONE).exists()


def test_new_files_are_recorded_for_a_stage(tmp_path, toy, lmp, monkeypatch):
    model, _ = toy
    runs = tmp_path / "runs"
    monkeypatch.setenv("FAKE_LMP_FAIL", "rep000:stage.in")
    assert run(model, runs, lmp, *ISOTHERMAL, replicas=1) == 1
    assert read(runs / SET / "rep000/seeds.json").get("later_provenance", []) == []
    monkeypatch.delenv("FAKE_LMP_FAIL")
    (model.directory / "forcefield.in").write_text("pair_style lj/cut 3.0\n")
    assert run(model, runs, lmp, *ISOTHERMAL, replicas=1) == 0
    (later,) = read(runs / SET / "rep000/seeds.json")["later_provenance"]
    assert later["first_used_for"] == "T0.5 stage"


def test_a_rebuilt_replica_is_switched_on_again(tmp_path, toy, lmp):
    """Without .prepared the cell is built again; the old switch-on is not its."""
    runs = tmp_path / "runs"
    replica = runs / SET / "rep000"
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 0
    for path in (replica / ".prepared", replica / "T0.5" / driver.STAGE_DONE):
        path.unlink()
    assert (replica / driver.SWITCHED).exists()
    calls(tmp_path, clear=True)
    run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1)
    assert [c["script"] for c in calls(tmp_path)][:2] == ["fast_pushoff.in", "stage.in"]


def test_the_switch_on_seed_avoids_the_stages_seeds(tmp_path, toy, lmp, monkeypatch):
    """The seed is taken after the stages' and productions', never one of them."""
    words = np.random.SeedSequence(7, spawn_key=(20261209, 0, 2)).generate_state(8)
    first, second = (int(w) % 900_000_000 + 1 for w in words[:2])
    assert driver.switch_on_seed(7) == first
    assert driver.switch_on_seed(7, taken=[5, first]) == second
    # in a replica: whatever the stages were given is not given again
    real = driver.stage_seeds
    given_seeds = {}

    def colliding(root_seed, n_stages, taken=()):
        pairs = real(root_seed, n_stages, taken)
        clash = driver.switch_on_seed(root_seed, taken)
        given_seeds[root_seed] = clash
        return [(pairs[0][0], clash), *pairs[1:]]

    monkeypatch.setattr(driver, "stage_seeds", colliding)
    assert run(toy[0], tmp_path / "runs", lmp, *ISOTHERMAL, replicas=1) == 0
    seeds = read(tmp_path / "runs" / SET / "rep000/seeds.json")
    clash = given_seeds[seeds["root_seed"]]
    assert seeds["stages"]["T0.5"]["production_langevin_seed"] == clash
    assert seeds["switch_on_langevin_seed"] != clash


# ----- the help of a model's command -----


def test_the_help_is_the_command_s_own(toy, capsys):
    model, _ = toy
    with pytest.raises(SystemExit):
        driver.main(model, ["--help"])
    shown = capsys.readouterr().out
    # the user's guide, with this command in the examples
    assert "Usage (one line each):" in shown
    assert "polyequil-toy --history isothermal --temperature 0.5" in shown
    assert "polyequil-grest" not in shown and "polyequil-hsu-kremer" not in shown
    # not the notes for developers, nor the module's signature
    for private in ("_Session", "_parser", "Andrea Aude", "12/2026", "main()"):
        assert private not in shown, private
    # the inherited options say what they do here
    flat = " ".join(shown.split())
    assert "the default of polyequil-kg" in flat and "kg_runs" in flat
    assert "bending stiffnesses k_theta, epsilon (default: 0.0 1.5)" in flat
    assert "k_B T (default: 0.0 1.5)" not in flat
    assert "replicas per kappa (default: 4)" in flat
    assert "steps between checkpoints of a stage and of a production" in flat
    assert "production steps between checkpoints" not in flat
    assert "dt = 0.01 tau" not in flat
    assert "NVT production steps of --timestep after each stage" in flat
    assert "10000 tau at the default timestep" in flat
    assert "--timestep TIMESTEP" in flat
    # what the reviewers asked the guide to say
    for said in (
        "the same run as quench",
        "differs from replica to replica",
        "thermostat's target",
        "no liquid",
    ):
        assert said in flat, said


def test_the_module_says_it_is_a_command_s_script():
    text = " ".join(driver.__doc__.split())
    assert "the script of a command" in text and "prints" in text


# ----- provenance -----


def test_the_provenance_hashes_only_files_that_are_run(tmp_path, toy, lmp):
    """The NVT production of a model without a switch-on, production.in, is
    never executed for a model with one; the Kremer-Grest force field is,
    by the preparation protocol."""
    runs = tmp_path / "runs"
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 0
    hashed = read(runs / SET / "rep000/seeds.json")["provenance"]["sha256"]
    assert "stages/production.in" not in hashed
    assert not [name for name in hashed if "handover" in name or "make_" in name]
    assert {"stages/switch_on.in", "stages/resume.in", "protocols/fast_pushoff.in",
            "models/kg/forcefield.in", "cell/build_melt.py", "driver.py",
            "cell/_data.py"} <= set(hashed)  # fmt: skip
    # each name is the file it hashes
    for name, digest in hashed.items():
        path = driver.HERE / name
        if name.startswith("models/toy/"):
            path = toy[0].directory / name.removeprefix("models/toy/")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name


def test_regression_D034_a_model_s_provenance_hashes_the_shared_run_helpers(
    tmp_path, toy, lmp
):
    """D-034, for a model with a switch-on: polyequil/_run.py is in the record."""
    runs = tmp_path / "runs"
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 0
    hashed = read(runs / SET / "rep000/seeds.json")["provenance"]["sha256"]
    helpers = Path(driver.__file__).parents[1] / "_run.py"
    assert hashed["../_run.py"] == hashlib.sha256(helpers.read_bytes()).hexdigest()


# ============================================================
# set_directories: the sets an invocation makes, named before it runs
# ============================================================


@pytest.mark.parametrize(
    "extra",
    [
        ("--kappa", "0", "1.5"),
        ("--kappa", "0.5", "--start-kuhn-length", "--protocol", "auhl2003"),
        ("--kappa", "1.5", "--alignment", "0.2"),
    ],
)
def test_set_directories_are_the_sets_the_melt_command_makes(tmp_path, lmp, extra):
    """polyequil-kg with a stand-in for LAMMPS makes exactly the directories
    set_directories names for the same argument list, without running."""
    from polyequil.melts.models import kg

    runs = tmp_path / "runs"
    argv = ["--runs", str(runs), "--n-chains", "40", "--n-beads", "20"]
    argv += ["--lammps", str(lmp), "--jobs", "1", "--production-steps", "1000"]
    argv += ["--replicas", "1", *extra]
    named = driver.set_directories(kg.MODEL, argv)
    assert not runs.exists()  # naming makes nothing
    driver.main(kg.MODEL, argv)
    assert sorted(named) == sorted(runs.iterdir())


def test_set_directories_of_a_model_with_a_switch_on_name_the_history(toy):
    argv = ["--runs", "/r", "--kappa", "0", "0", "2", "--n-beads", "20"]
    argv += [*ISOTHERMAL, "--switch-time", "5"]
    named = driver.set_directories(toy[0], argv)
    assert named == [Path("/r") / SET, Path("/r") / SET.replace("k0.0", "k2.0")]


def test_set_directories_refuses_what_the_command_refuses(toy):
    with pytest.raises(ValidationError, match="--switch-time"):
        driver.set_directories(toy[0], ["--runs", "/r", *ISOTHERMAL])
