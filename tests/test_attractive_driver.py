"""Tests of the shared driver of the attractive models (polyequil.attractive.driver).

LAMMPS is replaced by a script that records its command line and writes the
files the real stages would, so the driver is tested without LAMMPS; the model
is a stand-in defined here.
"""

import json
import re
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from polyequil.attractive import driver
from polyequil.attractive.model import Model
from polyequil.attractive.volume import box_edges
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.io.lammps import convert_lammps
from polyequil.kg import driver as kg_driver
from polyequil.observables.structure import structure_factor

SET = "toy_N20_k0.0_fjc_isothermal_T0.5_P0"
ISOTHERMAL = ("--history", "isothermal", "--temperature", "0.5", "--hold-time", "10")

# Stands in for LAMMPS: appends its call to $FAKE_LMP_CALLS, fails where
# $FAKE_LMP_FAIL (<part of the working directory>:<input file>) says, and
# otherwise writes what the input file would leave.
FAKE_LAMMPS = """\
#!{python}
import json, os, sys
from pathlib import Path

arguments = sys.argv[1:]
if "-h" in arguments:
    sys.exit(0)
script = Path(arguments[arguments.index("-in") + 1])
var = {{arguments[i + 1]: arguments[i + 2]
       for i, word in enumerate(arguments) if word == "-var"}}
cwd = Path.cwd()
call = {{"script": script.name, "folder": script.parent.name, "var": var,
        "cwd": str(cwd), "log": "-log" in arguments
        and arguments[arguments.index("-log") + 1]}}
with open(os.environ["FAKE_LMP_CALLS"], "a") as calls:
    calls.write(json.dumps(call) + "\\n")
where, _, what = os.environ.get("FAKE_LMP_FAIL", ":").partition(":")
if what == script.name and where in str(cwd):
    sys.exit(1)
interrupt = os.environ.get("FAKE_LMP_INTERRUPT_STAGE")
if script.name == "stage.in" and interrupt:  # checkpoints at these steps, then killed
    steps = [int(step) for step in interrupt.split(",")]
    frame = "ITEM: TIMESTEP\\n{{}}\\nITEM: ATOMS id x\\n1 0.5\\n"
    Path("traj.stage.lammpstrj").write_text(
        "".join(frame.format(step) for step in range(0, max(steps) + 101, 100)))
    for step in steps:
        Path(f"stage.checkpoint.{{step}}.restart").write_text("")
    sys.exit(1)
if script.name in ("stage.in", "stage_resume.in"):
    volume = 23000.0 + int(var["lseed"]) % 997 + 0.125
    Path(var["restartout"]).write_text("restart")
    Path(var["volfile"]).write_text(
        f"{{volume:.17g}} {{800 / volume:.17g}} {{var['avgsteps']}}\\n")
elif script.name == "nvt.in" and os.environ.get("FAKE_LMP_INTERRUPT"):
    frame = "ITEM: TIMESTEP\\n{{}}\\nITEM: ATOMS id x\\n1 0.5\\n"
    Path("traj.lammpstrj").write_text(
        "".join(frame.format(step) for step in (0, 100, 200, 300)))
    for step in (100, 200):
        Path(f"checkpoint.{{step}}.restart").write_text("")
    sys.exit(1)
elif script.name in ("nvt.in", "resume.in"):
    Path("final.data").write_text("data")
    Path("final.restart").write_text("restart")
else:  # a kg protocol, ending with the switch-on
    Path("switchon.restart").write_text("restart")
"""


@pytest.fixture
def lmp(tmp_path, monkeypatch):
    """Path of the stand-in for LAMMPS; its calls go to tmp_path/calls."""
    fake = tmp_path / "fake_lmp"
    fake.write_text(FAKE_LAMMPS.format(python=sys.executable))
    fake.chmod(0o755)
    monkeypatch.setenv("FAKE_LMP_CALLS", str(tmp_path / "calls"))
    monkeypatch.delenv("FAKE_LMP_FAIL", raising=False)
    monkeypatch.delenv("FAKE_LMP_INTERRUPT", raising=False)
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
        ap = driver._attractive_parser(model)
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
    assert [call["folder"] for call in made] == ["kg", "attractive"] * 2 + [
        "attractive"
    ] * 2
    seeds = read(set_dir / "rep000/seeds.json")
    record = seeds["stages"]["T0.5"]
    shared = {"kg": str(driver.ATTRACTIVE), "kgsrc": str(kg_driver.KG)}
    shared |= {"model": str(model.directory), "ktheta": "0.0", "press": "0.0"}
    shared |= {"dtnpt": "0.005", "rcut": "2.5", "tablefile": "toy.table"}
    assert made[0]["var"] == shared | {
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
        assert seeds["root_seed"] == kg_driver._replica_seed(20261202, 20, 0.0, r)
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
    assert set(provenance["sha256"]) >= {
        "fast_pushoff.in", "build_melt.py", "attractive/driver.py",
        "attractive/history.py", "attractive/volume.py", "attractive/model.py",
        "attractive/production.in", "attractive/stage.in", "attractive/nvt.in",
        "attractive/resume.in", "attractive/handover.in", "toy/forcefield.in",
        "toy/toy.py",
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
    (stage / "volume.txt").write_text("23999.5 0.03 1000\n")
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
    assert resumed["folder"] == "attractive" and resumed["log"] == "log.resume.lammps"
    record = read(runs / SET / "rep000/seeds.json")["stages"]["T0.5"]
    (resume,) = record["resumes"]
    assert resume["from_step"] == 200
    assert resume["langevin_seed"] != record["production_langevin_seed"]
    assert resumed["var"] == first["var"] | {
        "checkpoint": "checkpoint.200.restart", "lseed": str(resume["langevin_seed"]),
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
        later["sha256"]["toy/forcefield.in"]
        != first["provenance"]["sha256"]["toy/forcefield.in"]
    )
    assert seeds["provenance"] == first["provenance"]


def test_a_model_variable_may_not_shadow_the_drivers(tmp_path, toy, lmp):
    model, _ = toy
    shadow = Model("toy", model.directory, (), "none", lambda kappa: None,
                   lambda tables, kappa: ({"tstop": 0.1}, {}))  # fmt: skip
    with pytest.raises(ValidationError, match="'tstop'"):
        run(shadow, tmp_path / "runs", lmp, *ISOTHERMAL, replicas=1)
    assert not list(tmp_path.rglob(".lock"))


def test_sigterm_stops_lammps(tmp_path, toy):
    """SIGTERM ends the running stand-in for LAMMPS and frees the lock."""
    model, _ = toy
    fake = tmp_path / "slow_lmp"
    fake.write_text(
        '#!/bin/sh\n[ "$1" = "-h" ] && exit 0\ntouch started\nexec sleep 60\n'
    )
    fake.chmod(0o755)
    script = tmp_path / "toy_command.py"
    script.write_text(textwrap.dedent(f"""\
        from pathlib import Path
        from polyequil.attractive import driver
        from polyequil.attractive.model import Model
        driver.main(Model("toy", Path({str(model.directory)!r}), (), "none",
                          lambda kappa: None, lambda tables, kappa: ({{}}, {{}})))
        """))  # fmt: skip
    command = [sys.executable, str(script), "--runs", str(tmp_path / "runs")]
    command += ["--n-chains", "40", "--n-beads", "20", "--lammps", str(fake)]
    command += ["--kappa", "0", "--replicas", "2", "--jobs", "1", *ISOTHERMAL]
    command += ["--switch-time", "5"]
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


def test_a_replica_prepared_without_a_switch_on_seed_keeps_the_old_one(
    tmp_path, toy, lmp, monkeypatch
):
    """seeds.json written before the seed existed: the switch-on is as it was."""
    runs = tmp_path / "runs"
    monkeypatch.setenv("FAKE_LMP_FAIL", "rep000:fast_pushoff.in")
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 1
    path = runs / SET / "rep000/seeds.json"
    seeds = read(path)
    del seeds["switch_on_langevin_seed"]
    path.write_text(json.dumps(seeds))
    monkeypatch.delenv("FAKE_LMP_FAIL")
    calls(tmp_path, clear=True)
    assert run(toy[0], runs, lmp, *ISOTHERMAL, replicas=1) == 0
    protocol = calls(tmp_path)[0]
    assert protocol["script"] == "fast_pushoff.in"
    assert "switchseed" not in protocol["var"]
    assert "switch_on_langevin_seed" not in read(path)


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
    assert [step for step, _ in kg_driver._checkpoints(tmp_path)] == [50]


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
    assert resumed["folder"] == "attractive"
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
    assert "attractive/stage_resume.in" in provenance["sha256"]
    assert "stage_resume.in" in driver.LAMMPS_FILES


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
    assert shown.index("Andrea Aude") < shown.index("Toy chains need")
    assert shown.index("Toy chains need") < shown.index("\nthermal history:")
    with pytest.raises(SystemExit):
        driver.main(model, ["--help"])
    plain = capsys.readouterr().out
    assert "Toy chains" not in plain and "Model: toy (Toy et al. (2026))" in plain


# ----- one box for the replicas of a set (D-017) -----


def test_regression_D017_every_replica_is_given_the_same_box(tmp_path, toy, lmp):
    """D-017: the production box is computed once per set and handed to every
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


def test_regression_D017_each_temperature_and_an_elongated_cell(tmp_path, toy, lmp):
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


def test_a_set_whose_volume_was_fixed_without_a_box_keeps_its_productions(
    tmp_path, toy, lmp, capsys, monkeypatch
):
    """volumes.json written before D-017 was fixed: productions already run
    were scaled by nvt.in from the volume; the rest are run the same way."""
    runs = tmp_path / "runs"
    monkeypatch.setenv("FAKE_LMP_FAIL", "rep001:nvt.in")
    assert run(toy[0], runs, lmp, *ISOTHERMAL) == 1
    monkeypatch.delenv("FAKE_LMP_FAIL")
    path = runs / SET / "volumes.json"
    volumes = read(path)
    del volumes["stages"]["T0.5"]["box_lengths"]
    path.write_text(json.dumps(volumes))
    calls(tmp_path, clear=True)
    capsys.readouterr()
    assert run(toy[0], runs, lmp, *ISOTHERMAL) == 0
    (production,) = calls(tmp_path)
    assert production["script"] == "nvt.in"
    assert not {"boxx", "boxy", "boxz"} & set(production["var"])
    assert production["var"]["volume"] == repr(volumes["stages"]["T0.5"]["mean_volume"])
    assert "D-017" in capsys.readouterr().err
    assert "box_lengths" not in read(path)["stages"]["T0.5"]


@pytest.mark.lammps
def test_regression_D017_the_replicas_of_a_set_have_one_box_in_lammps(tmp_path):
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


# ----- damping times (D-016) -----


def test_regression_D016_damping_times_are_passed_and_recorded(tmp_path, toy, lmp):
    """D-016: the driver passes the damping times to every run under names no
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
