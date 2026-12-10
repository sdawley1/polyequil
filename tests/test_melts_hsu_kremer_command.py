"""Tests of the command polyequil-hsu-kremer (melts.models.hsu_kremer.main, MODEL).

The shared driver has its own tests (tests/test_melts_driver.py, with a
stand-in for LAMMPS); here the Hsu-Kremer model is joined to it and run end to
end. The tests marked ``lammps`` need ``lmp`` on PATH; their systems are tiny
(2 replicas of 40 chains of 20 beads, box edge about 9.8 sigma, a few hundred
steps per stage), so they test the pipeline, not the physics.
"""

import json
import re
import shutil
import signal
import subprocess
import sys
import time
from importlib.metadata import entry_points
from pathlib import Path

import numpy as np
import pytest

import polyequil.melts.models.hsu_kremer as command
from polyequil import TrajectoryEnsemble
from polyequil.io.lammps import convert_lammps, read_log
from polyequil.melts import _kg_driver as kg_driver
from polyequil.melts import driver as attractive_driver
from polyequil.melts.history import HISTORIES
from polyequil.melts.model import Model
from polyequil.melts.models.hsu_kremer import potentials
from polyequil.observables.structure import structure_factor
from polyequil.trajectory import Trajectory

N_CHAINS, N_BEADS = 40, 20
TIMESTEP = 0.005  # the default --timestep: switch-on, stages and productions
SWITCH_STEPS = 400  # --switch-time 2
HOLD_STEPS = PRODUCTION_STEPS = 1000  # --hold-time 5; two strides of the dumps
FRAMES = [0, 500, 1000]  # the dense grid of kg's production: every 500 steps
ISOTHERMAL = ("--history", "isothermal", "--temperature", "0.8", "--hold-time", "5")
# What each thermal history needs, and the stage directories it leaves.
HISTORY_CASES = {
    "isothermal": (ISOTHERMAL[2:], ["T0.8"]),
    "quench": (("--temperature", "0.5", "--hold-time", "5"), ["T0.5"]),
    "cooling": (
        ("--temperature", "0.8", "--hold-time", "5", "--cooling-rate", "0.1"),
        ["T0.8"],
    ),
    "stepwise": (
        ("--temperature", "0.8", "--temperature-step", "0.1", "--step-time", "5"),
        ["T0.9", "T0.8"],
    ),
}
# The shortest sensible settings of the protocols, as in tests/test_melts_kg.py.
PROTOCOL_OPTIONS = {
    "bruteforce": (),
    "21step": ("--steps-per-ps", "1"),
    "gamers": ("--mainsteps", "500"),
    "svaneborg2016": ("--mainsteps", "500"),
    "auhl2003": ("--pushoff-time", "12", "--n-stages", "4"),
}


def command_default(option):
    """The default of an option of the command, from its own parser."""
    return attractive_driver._attractive_parser(command.MODEL).get_default(option)


def call(*arguments):
    """Run main in this process; return its exit status (0 if it returned)."""
    try:
        command.main(list(arguments))
    except SystemExit as stop:
        return stop.code
    return 0


# ----- the join -----


def test_the_model_is_the_folder_and_the_hooks_of_potentials():
    model = command.MODEL
    assert isinstance(model, Model) and model.name == "hsu_kremer"
    assert model.directory == potentials.DIRECTORY
    assert model.hashed_files() == ("forcefield.in", "potentials.py")
    assert all((model.directory / name).is_file() for name in model.hashed_files())
    assert model.check_kappa is potentials.check_kappa
    assert model.write_files is potentials.write_files
    assert "150, 091101 (2019)" in model.citation


def test_the_entry_point_resolves():
    (script,) = entry_points(group="console_scripts", name="polyequil-hsu-kremer")
    assert script.value == "polyequil.melts.models.hsu_kremer:main"
    assert script.load() is command.main


@pytest.mark.parametrize("flag", ["--help", "-h", "--he"])
def test_help_says_what_a_user_must_know(capsys, flag):
    assert call(flag) == 0
    out = capsys.readouterr().out
    assert command.MODEL.notes == command.NOTES and command.NOTES in out
    assert out.startswith("usage: polyequil-hsu-kremer")
    usage, notes = out.split(command.NOTES)[0], command.NOTES
    assert "0, 0.5, 1.0, 1.5 or 2.0" in notes
    assert "0 is our choice, not a published one" in notes
    assert "no bending" in notes and "--kappa 0.0 1.5" in notes
    assert "refused before anything is built" in notes
    assert "k_theta (1 - cos theta)" in notes and "the switch-on" in notes
    assert "k_theta (1 + cos theta)" in notes and "the same potential" in notes
    assert "The papers':" in notes and "Ours" in notes
    # the switch-on transient and the conformations: what we saw, as ours
    assert "strong transient" in notes and "Our observation" in notes
    assert "--switch-time at least 50 tau" in notes
    assert "The papers report" in notes and "not yet ours" in notes
    assert "Validate\n  the conformations at pilot scale" in notes
    assert "pair_style table and angle_style table" in notes
    for option in ("--history", "--temperature", "--switch-time", "--kappa"):
        assert option in usage
    assert "Model: hsu_kremer" in usage


def test_the_notes_name_the_published_parameters_and_the_drivers_choices():
    for kappa, b_theta in potentials.B_THETA.items():
        assert str(kappa) in command.NOTES and f"{b_theta:.2f}" in command.NOTES
    assert f"alpha = {potentials.ALPHA}" in command.NOTES
    assert f"a_theta =\n  {potentials.A_THETA}" in command.NOTES
    assert "the timestep (0.005,\n  --timestep, for the switch-on" in command.NOTES
    assert command_default("timestep") == 0.005
    # the default the notes describe is the parser's
    assert command_default("kappa") == [0.0, 1.5]


def test_the_default_stiffnesses_are_accepted_with_the_note_for_zero(tmp_path, capsys):
    """--kappa 0.0 1.5, inherited from polyequil-kg, passes the model's check."""
    status = call(*ISOTHERMAL, "--switch-time", "2", "--runs", str(tmp_path / "runs"),
                  "--lammps", "no-such-lammps")  # fmt: skip
    err = capsys.readouterr().err
    assert status == 2 and "LAMMPS not found" in err  # the next check after kappa
    assert "warning: --kappa 0.0: k_theta = 0" in err and "no bending" in err
    assert "allowed values" not in err and not (tmp_path / "runs").exists()


@pytest.mark.parametrize("kappas", [["0.7"], ["1.5", "3"], ["0", "0.25", "1.5"]])
def test_an_unsupported_stiffness_is_refused_before_anything_is_built(
    tmp_path, capsys, kappas
):
    status = call(*ISOTHERMAL, "--switch-time", "2", "--runs", str(tmp_path / "runs"),
                  "--lammps", sys.executable, "--kappa", *kappas)  # fmt: skip
    err = capsys.readouterr().err
    assert status == 2 and "allowed values: 0, 0.5, 1.0, 1.5, 2.0" in err
    assert "is published for k_theta = 0.5, 1.0, 1.5 and 2.0 only" in err
    assert not (tmp_path / "runs").exists()


def test_the_schedules_are_attributed_to_the_papers_that_print_them():
    """0.025 every 30000 tau is Singh et al. (2020) and the 2023 paper's.

    The 2020 paper in J. Chem. Phys. (153, 144902) has no cooling schedule.
    """
    for text in (command.NOTES, command.__doc__):
        flat = " ".join(text.split())
        assert "Macromolecules 53, 7312" in flat and "0.025 every 30000 tau" in flat
        assert "in 2020 and 2023" not in flat and "2020 and 2023 papers" not in flat
    assert "has no cooling schedule" in " ".join(command.__doc__.split())


def test_no_docstring_states_what_the_erratum_says_as_fact():
    for path in sorted(potentials.DIRECTORY.glob("*.py")):
        flat = " ".join(path.read_text().split())
        assert "which corrects" not in flat
    assert "which we have not read" in " ".join(potentials.__doc__.split())


def test_the_package_runs_as_a_module():
    words = [sys.executable, "-m", "polyequil.melts.models.hsu_kremer", "--help"]
    done = subprocess.run(words, capture_output=True, text=True)
    assert done.returncode == 0 and command.NOTES in done.stdout
    assert done.stdout.startswith("usage: polyequil-hsu-kremer")


def documented_commands():
    """The example command lines of the package docstring, as argument lists."""
    text = command.__doc__.split("::", 1)[1].split("(each command", 1)[0]
    lines = " ".join(text.split()).split("polyequil-hsu-kremer ")[1:]
    return [line.split() for line in lines]


def test_the_user_guide_has_the_docstrings_commands():
    """docs/api.md shows the same four command lines, one per history."""
    guide = (Path(__file__).resolve().parents[1] / "docs/api.md").read_text()
    section = guide.split(
        "## Attractive melts: `polyequil.melts.models.hsu_kremer`", 1
    )[1]
    block = section.split("```bash\n", 1)[1].split("```", 1)[0]
    lines = [ln for ln in block.splitlines() if not ln.startswith("#")]
    shown = " ".join(" ".join(lines).replace("\\", " ").split())
    commands = [w.split() for w in shown.split("polyequil-hsu-kremer ")[1:]]
    assert commands == documented_commands()
    assert "at least 50 tau" in section and "pilot scale" in section


def test_the_documented_examples_are_valid_command_lines(tmp_path, capsys):
    """One per history, each accepted up to the search for LAMMPS."""
    examples = documented_commands()
    histories = [words[words.index("--history") + 1] for words in examples]
    assert histories == list(HISTORIES)
    for words in examples:
        status = call(*words, "--runs", str(tmp_path / "runs"), "--lammps", "no-lmp")
        err = capsys.readouterr().err
        assert status == 2 and "LAMMPS not found" in err, (words, err)
    stepwise = examples[-1]  # the 2019 paper's schedule
    assert stepwise[stepwise.index("--temperature-step") + 1] == "0.05"
    assert stepwise[stepwise.index("--step-time") + 1] == "60000"


# ----- end to end, with LAMMPS -----


def words_of(runs, *arguments, kappa="1.5"):
    """Return the command on a tiny system, as a user would type it."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    words = [
        sys.executable,
        "-c",
        "from polyequil.melts.models.hsu_kremer import main; main()",
    ]
    words += ["--runs", str(runs), "--kappa", kappa]
    words += ["--n-chains", str(N_CHAINS), "--n-beads", str(N_BEADS)]
    words += ["--start-kuhn-length", "--switch-time", "2"]
    if "--replicas" not in arguments:
        words += ["--replicas", "2", "--jobs", "2"]
    if "--production-steps" not in arguments:
        words += ["--production-steps", str(PRODUCTION_STEPS)]
    return [*words, *arguments]


def run(runs, *arguments, kappa="1.5", check=True):
    """Run the command to its end; return the finished process."""
    words = words_of(runs, *arguments, kappa=kappa)
    done = subprocess.run(words, capture_output=True, text=True)
    if check:
        assert done.returncode == 0, done.stderr[-3000:]
    return done


def read(path):
    return json.loads(path.read_text())


def interrupt(runs, arguments, checkpoint):
    """Start the command and stop it with SIGINT once `checkpoint` exists.

    The caller names a checkpoint later than the one it requires the resumed
    run to start from at the earliest: LAMMPS may be stopped while it writes
    the newest one, and the driver then falls back to the one before.
    """
    words = words_of(runs, *arguments)
    process = subprocess.Popen(words, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for _ in range(12000):
        if checkpoint.exists() or process.poll() is not None:
            break
        time.sleep(0.02)
    assert process.poll() is None, "the run ended before it could be interrupted"
    assert checkpoint.exists(), f"{checkpoint} was not written in 240 s"
    process.send_signal(signal.SIGINT)
    process.communicate(timeout=120)
    assert process.returncode == 128 + signal.SIGINT
    assert not list(runs.rglob(".lock"))


def box_bounds(path):
    """The BOX BOUNDS lines of every frame of a dump, as LAMMPS wrote them."""
    return re.findall(r"ITEM: BOX BOUNDS pp pp pp\n(.*\n.*\n.*)\n", path.read_text())


def dump_boxes(path):
    """Steps and box edges (n_frames, 3) of every frame of a LAMMPS text dump."""
    text = path.read_text()
    steps = [int(step) for step in re.findall(r"ITEM: TIMESTEP\n(\d+)", text)]
    bounds = re.findall(r"ITEM: BOX BOUNDS pp pp pp\n(.*)\n(.*)\n(.*)\n", text)
    edges = np.array([[line.split() for line in frame] for frame in bounds], float)
    assert len(steps) == len(edges) > 0
    return steps, edges[:, :, 1] - edges[:, :, 0]


def check_stage(set_dir, name, average_steps=HOLD_STEPS // 2):
    """One stage of a finished set: one box, and records that agree with the logs."""
    replicas = [set_dir / "rep000", set_dir / "rep001"]
    entry = read(set_dir / "volumes.json")["stages"][name]
    mean = entry["mean_volume"]
    own = []
    for replica in replicas:
        where = replica / name
        # volume, density, samples; then the two half means and the variance
        numbers = (where / "volume.txt").read_text().split()
        assert len(numbers) == 6
        volume, density, n_samples = numbers[:3]
        halves = [float(number) for number in numbers[3:5]]
        assert float(volume) == pytest.approx(np.mean(halves), rel=1e-12)
        assert float(numbers[5]) > 0.0
        record = read(replica / "seeds.json")["stages"][name]
        listed = entry["replicas"][replica.name]
        assert record["volume"] == listed["volume"] == float(volume)
        assert record["density"] == listed["density"] == float(density)
        assert record["n_samples"] == int(n_samples) == average_steps
        assert record["set_volume"] == mean
        own.append(float(volume))
        # the constant-pressure log: its length, its seed, and the averaged volume
        stage = read_log(where / "log.stage.lammps")
        n_stage = record["ramp_steps"] + record["hold_steps"]
        assert stage["step"][-1] == n_stage
        window = stage["volume"][stage["step"] >= n_stage - average_steps]
        span = window.max() - window.min()
        assert window.min() - span <= float(volume) <= window.max() + span
        assert float(density) == pytest.approx(N_CHAINS * N_BEADS / float(volume), 1e-3)
        text = (where / "log.stage.lammps").read_text()
        assert f" {record['stage_langevin_seed']} zero yes" in text
        # production: the set's volume throughout, with its own seed
        production = read_log(where / "log.production.lammps")
        assert production["step"][-1] == PRODUCTION_STEPS
        assert production["volume"] == pytest.approx(mean, rel=1e-6)
        assert production["density"] == pytest.approx(N_CHAINS * N_BEADS / mean, 1e-6)
        text = (where / "log.production.lammps").read_text()
        assert f" {record['production_langevin_seed']} zero yes" in text
        assert "ERROR" not in text
    assert mean == float(np.mean(own)) and entry["n_replicas"] == 2
    boxes = [dump_boxes(replica / name / "traj.lammpstrj") for replica in replicas]
    assert boxes[0][0] == boxes[1][0] == FRAMES
    # one box for the set, bit for bit (DEFECTS.md D-023): the same text in
    # every frame of every replica, and the edges volumes.json records
    texts = [box_bounds(replica / name / "traj.lammpstrj") for replica in replicas]
    assert texts[0] == texts[1] and len(set(texts[0])) == 1
    edges = boxes[0][1]
    assert np.all(edges == edges[0, 0])  # cubic and constant
    assert np.all(edges > 4.2)  # twice the cutoff 1.59 plus the skin 0.4
    assert edges[0].tolist() == entry["box_lengths"]
    assert edges[0].prod() == pytest.approx(mean, rel=1e-14)
    for replica in replicas:
        record = read(replica / "seeds.json")["stages"][name]
        assert record["set_box_lengths"] == entry["box_lengths"]


def check_conversion(replica, name, out):
    """The production trajectory converts and loads as a Trajectory."""
    where = replica / name
    path = convert_lammps(
        where / "final.data",
        where / "traj.lammpstrj",
        out,
        log=where / "log.production.lammps",
    )
    trajectory = Trajectory(path)
    assert len(trajectory) == len(FRAMES)
    assert trajectory.steps.tolist() == FRAMES
    assert trajectory.times.tolist() == pytest.approx([TIMESTEP * s for s in FRAMES])
    frame = trajectory.frame(len(FRAMES) - 1)
    assert frame.positions.shape == (N_CHAINS * N_BEADS, 3)
    assert trajectory.topology.n_chains == N_CHAINS
    bonds = np.diff(frame.unwrapped().reshape(N_CHAINS, N_BEADS, 3), axis=1)
    lengths = np.linalg.norm(bonds, axis=2)
    assert lengths.min() > 0.8 and lengths.max() < 1.5  # FENE bonds, chains whole
    return trajectory


@pytest.mark.lammps
@pytest.mark.parametrize("history", HISTORIES)
def test_each_history_runs_to_a_complete_set_in_one_box(tmp_path, history):
    """The default protocol (fast_pushoff), k_theta = 1.5, two replicas."""
    options, stages = HISTORY_CASES[history]
    done = run(tmp_path / "runs", "--history", history, *options)
    (set_dir,) = (tmp_path / "runs").iterdir()
    assert set_dir.name.startswith(f"hsu_kremer_N20_k1.5_msid_matching_fixed_{history}")
    assert f"set complete: {set_dir}" in done.stdout
    assert read(set_dir / "volumes.json")["replicas"] == ["rep000", "rep001"]
    assert list(read(set_dir / "volumes.json")["stages"]) == stages
    assert read(set_dir / "set.json")["model"] == "hsu_kremer"
    for name in stages:
        check_stage(set_dir, name)
    for replica in (set_dir / "rep000", set_dir / "rep001"):
        seeds = read(replica / "seeds.json")
        assert seeds["protocol"] == "fast_pushoff.in"
        assert list(seeds["stages"]) == stages
        assert seeds["model"]["variables"] == {
            "hkpairpoints": potentials.PAIR_TABLE_POINTS,
            "hkanglepoints": potentials.ANGLE_TABLE_POINTS,
            "hkbend": 1,
        }
        assert seeds["model"]["record"]["parameters"]["bending"]["b_theta"] == 1.5
        assert set(seeds["provenance"]["sha256"]) >= {
            "hsu_kremer/forcefield.in", "hsu_kremer/potentials.py",
            "attractive/stage.in", "fast_pushoff.in",
        }  # fmt: skip
        switch_on = read_log(replica / "log.switchon.lammps")
        assert switch_on["step"][-1] == SWITCH_STEPS
        # The bending potential changes at the switch-on and the density dips
        # (to 0.81 at 4 tau on 5000 beads), far above the shared layer's
        # floor (rhomin = 0.3), which must not stop this short switch-on.
        assert switch_on["density"].min() > 0.75
        text = (replica / "log.switchon.lammps").read_text()
        assert "densityfloor" in text and not re.search(r"^ERROR", text, re.M)
        ramp = seeds["stages"][stages[0]]["ramp_steps"]
        assert ramp == (400 if history == "cooling" else 0)
        steps, _ = dump_boxes(replica / stages[0] / "traj.stage.lammpstrj")
        # a quench is dumped densely from the jump on (every 500 steps); the
        # others on the sparse grid (every 10000), which here is the start only
        assert steps == (FRAMES if history == "quench" else [0])
        assert sorted(path.name for path in (replica / "tables").iterdir()) == [
            potentials.ANGLE_FILE,
            potentials.PAIR_FILE,
        ]
    trajectory = check_conversion(set_dir / "rep000", stages[-1], tmp_path / "out.h5")
    assert "volume" in trajectory.thermo()
    # the same command again finds everything done
    again = run(tmp_path / "runs", "--history", history, *options)
    assert again.stdout.count("skip (done)") == 2 * len(stages)
    assert f"set complete: {set_dir}" in again.stdout


@pytest.mark.lammps
def test_the_replicas_of_a_set_have_one_box_and_their_structure_factor_averages(
    tmp_path,
):
    """What the shared box is for: S(k) averaged mode by mode across replicas.

    TrajectoryEnsemble averages results only if their wavevectors are equal
    exactly, so the replicas' production boxes must be equal bit for bit.
    Four replicas, because two sometimes agree by chance. It failed before
    DEFECTS.md D-023 (the shared layer's nvt.in) was fixed.
    """
    run(tmp_path / "runs", *ISOTHERMAL, "--replicas", "4", "--jobs", "4")
    (set_dir,) = (tmp_path / "runs").iterdir()
    replicas = sorted(set_dir.glob("rep00*"))
    assert len(replicas) == 4
    files = [check_conversion(r, "T0.8", r / "T0.8/traj.h5") for r in replicas]
    ensemble = TrajectoryEnsemble([trajectory.path for trajectory in files])
    edges = [dump_boxes(r / "T0.8/traj.lammpstrj")[1] for r in replicas]
    different = [r.name for r, e in zip(replicas, edges, strict=True)
                 if not np.array_equal(e, edges[0])]  # fmt: skip
    assert not different, f"box differs from rep000's in {different}"
    result = ensemble.evaluate(structure_factor, k_max=3.0)
    assert result.replica_count == 4 and np.all(result.mean > 0.0)


@pytest.mark.lammps
@pytest.mark.parametrize(
    "protocol",
    [
        # the two with a long force-capped stage take 10 to 20 s
        pytest.param(name, marks=pytest.mark.slow)
        if name in ("gamers", "svaneborg2016")
        else name
        for name in sorted(PROTOCOL_OPTIONS)
    ],
)
def test_each_other_protocol_reaches_production(tmp_path, protocol):
    """fast_pushoff is the default of the test above; here are the other five."""
    assert {*PROTOCOL_OPTIONS, "fast_pushoff"} == set(kg_driver.PROTOCOLS)
    done = run(tmp_path / "runs", *ISOTHERMAL, "--protocol", protocol,
               *PROTOCOL_OPTIONS[protocol])  # fmt: skip
    (set_dir,) = (tmp_path / "runs").iterdir()
    assert set_dir.name.endswith(f"_{protocol}_isothermal_T0.8_P0")
    assert f"set complete: {set_dir}" in done.stdout
    check_stage(set_dir, "T0.8")
    for replica in (set_dir / "rep000", set_dir / "rep001"):
        assert read(replica / "seeds.json")["protocol"] == f"{protocol}.in"
        text = (replica / "log.switchon.lammps").read_text()
        # the protocol ended as a Kremer-Grest melt and was switched to the model
        assert "pair_style  table linear 28001" in text and "ERROR" not in text
        assert read_log(replica / "log.switchon.lammps")["step"][-1] == SWITCH_STEPS


@pytest.mark.lammps
def test_a_runs_directory_with_a_space(tmp_path):
    """LAMMPS reads the tables through the relative path at every stage."""
    runs = tmp_path / "my runs" / "of today"
    done = run(runs, *ISOTHERMAL)
    (set_dir,) = runs.iterdir()
    assert " " in str(set_dir) and f"set complete: {set_dir}" in done.stdout
    check_stage(set_dir, "T0.8")
    replica = set_dir / "rep000"
    logs = ("log.switchon.lammps", "T0.8/log.stage.lammps")
    for name in (*logs, "T0.8/log.production.lammps"):
        text = (replica / name).read_text()
        tables = "tables" if name == logs[0] else "../tables"
        assert f"pair_coeff  * * {tables}/hsu_kremer_pair.table" in text
        assert f"angle_coeff * {tables}/hsu_kremer_angle.table" in text


@pytest.mark.lammps
@pytest.mark.slow
def test_an_interrupted_production_is_completed_by_the_same_command(tmp_path):
    """Stopped after a checkpoint; the resumed run reads the tables again."""
    runs = tmp_path / "runs"
    arguments = (*ISOTHERMAL, "--production-steps", "40000")
    arguments += ("--checkpoint-steps", "2000")
    set_dir = runs / "hsu_kremer_N20_k1.5_msid_matching_fixed_isothermal_T0.8_P0"
    interrupt(runs, arguments, set_dir / "rep000/T0.8/checkpoint.6000.restart")
    assert not (set_dir / "rep000/T0.8/final.data").exists()
    done = run(runs, *arguments)
    assert f"resuming {set_dir}/rep000/T0.8 from step" in done.stdout
    assert f"set complete: {set_dir}" in done.stdout
    grid = [*range(0, 10000, 500), 10000, 20000, 30000, 40000]
    for replica in (set_dir / "rep000", set_dir / "rep001"):
        steps, edges = dump_boxes(replica / "T0.8/traj.lammpstrj")
        assert steps == grid  # every frame once
        assert np.all(edges == edges[0, 0])
        assert not list((replica / "T0.8").glob("checkpoint.*"))
        assert (replica / "T0.8/final.data").exists()
    resumed = set_dir / "rep000/T0.8"
    record = read(set_dir / "rep000/seeds.json")["stages"]["T0.8"]
    assert record["resumes"][0]["from_step"] >= 4000
    text = (resumed / "log.production.lammps").read_text()
    assert text.count("pair_coeff  * * ../tables/hsu_kremer_pair.table") == 2
    assert f" {record['resumes'][-1]['langevin_seed']} zero yes" in text
    assert "ERROR" not in text
    volume = read_log(resumed / "log.production.lammps")["volume"]
    mean = read(set_dir / "volumes.json")["stages"]["T0.8"]["mean_volume"]
    assert volume == pytest.approx(mean, rel=1e-6)  # the checkpoint's box is the set's


@pytest.mark.lammps
def test_zero_stiffness_runs_without_bending_and_an_unsupported_one_is_refused(
    tmp_path,
):
    refused = run(tmp_path / "refused", *ISOTHERMAL, kappa="0.7", check=False)
    assert refused.returncode == 2 and "allowed values: 0, 0.5" in refused.stderr
    assert not (tmp_path / "refused").exists()
    done = run(tmp_path / "runs", *ISOTHERMAL, kappa="0")
    assert "warning: --kappa 0.0: k_theta = 0" in done.stderr
    assert "no bending potential" in done.stderr
    (set_dir,) = (tmp_path / "runs").iterdir()
    assert set_dir.name.startswith("hsu_kremer_N20_k0.0_")
    assert f"set complete: {set_dir}" in done.stdout
    check_stage(set_dir, "T0.8")
    for replica in (set_dir / "rep000", set_dir / "rep001"):
        seeds = read(replica / "seeds.json")
        assert seeds["model"]["variables"]["hkbend"] == 0
        assert seeds["model"]["record"]["parameters"]["bending"] is None
        tables = [path.name for path in (replica / "tables").iterdir()]
        assert tables == [potentials.PAIR_FILE]
        logs = ("log.switchon.lammps", "T0.8/log.stage.lammps")
        for name in (*logs, "T0.8/log.production.lammps"):
            text = (replica / name).read_text()
            # the log echoes the whole `if` too: match the command it ran
            assert re.search(r"^angle_style zero$", text, re.MULTILINE)
            assert not re.search(r"^angle_style table", text, re.MULTILINE)
            assert np.all(read_log(replica / name)["e_angle"] == 0.0)


@pytest.mark.lammps
def test_an_interrupted_stage_is_completed_by_the_same_command(tmp_path):
    """Stopped in the constant-pressure hold; the resumed stage reads the tables."""
    runs = tmp_path / "runs"
    arguments = ("--history", "isothermal", "--temperature", "0.8")
    arguments += ("--hold-time", "100", "--checkpoint-steps", "1000")
    n_stage = 20000
    set_dir = runs / "hsu_kremer_N20_k1.5_msid_matching_fixed_isothermal_T0.8_P0"
    where = set_dir / "rep000/T0.8"
    interrupt(runs, arguments, where / "stage.checkpoint.3000.restart")
    assert not (where / "volume.txt").exists() and not (where / ".stage_done").exists()
    done = run(runs, *arguments)
    assert f"resuming stage {where} from step" in done.stdout
    assert f"set complete: {set_dir}" in done.stdout
    check_stage(set_dir, "T0.8", average_steps=n_stage // 2)
    record = read(set_dir / "rep000/seeds.json")["stages"]["T0.8"]
    (resume,) = record["stage_resumes"]
    assert 2000 <= resume["from_step"] <= n_stage // 2
    text = (where / "log.stage.lammps").read_text()
    # read twice when the stage starts (stage.in reads its restart file, then
    # a copy scrubbed of the old barostat) and once more by the continuation
    assert text.count("pair_coeff  * * ../tables/hsu_kremer_pair.table") == 3
    assert text.count("angle_coeff * ../tables/hsu_kremer_angle.table") == 3
    assert f" {resume['langevin_seed']} zero yes" in text
    # stage.in's own refusals are echoed in its `if` lines: match a printed one
    assert not re.search(r"^ERROR", text, re.MULTILINE)
    for replica in (set_dir / "rep000", set_dir / "rep001"):
        steps, _ = dump_boxes(replica / "T0.8/traj.stage.lammpstrj")
        assert steps == [0, 10000, 20000]  # every frame once
        assert not list((replica / "T0.8").glob("stage.checkpoint.*"))
