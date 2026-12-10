"""
Build an ensemble of melts of an attractive bead-spring model and run it.

A melt is prepared exactly as polyequil-kg prepares it (the same options, the
same cell, the same preparation protocol: WCA, T = 1, rho = 0.85; see
polyequil-kg --help). Then, instead of polyequil-kg's production:

1. switch-on: the model's interactions replace WCA and the melt relaxes at
   constant pressure --pressure and T = 1 for --switch-time;
2. the thermal history --history takes it to --temperature in one or more
   constant-pressure stages;
3. NVT production of --production-steps steps after each stage, in the box
   all replicas of the set share.

One timestep, --timestep (default 0.005 tau), is used for the switch-on, the
stages and the productions: the pressure of a Langevin melt depends on the
timestep, so a production at another timestep than the stage that fixed its
volume would not be at --pressure. Times (--switch-time, --hold-time,
--step-time) are in tau and become steps of --timestep; --production-steps
and --checkpoint-steps are in steps. A production writes frames every 500
steps for its first 10000 steps and every 10000 steps afterwards (every 2.5
tau for 50 tau, then every 50 tau, at the default timestep).

The histories and the options each needs (--temperature and --switch-time
always; a time has no default, and an option of another history is refused):

- isothermal (--hold-time): the same run as quench, except for the frames it
  writes: the thermostat's target jumps from 1 to --temperature and the melt
  is held there for --hold-time; then production. Any T > 0. It is "isothermal"
  only after the jump has decayed; a melt that was never away from
  --temperature is not made by this command.
- quench (--hold-time): that stage, for T < 1, with frames on the dense grid
  for the first 100 tau after the jump: the stage's trajectory is the record
  of the quench (below).
- cooling (--cooling-rate, --hold-time): the thermostat's target goes down
  linearly in time at --cooling-rate, (1 - T) / rate in all, then the hold
  and production.
- stepwise (--temperature-step, --step-time): down by --temperature-step at a
  time, --step-time at each temperature and a production at each (a last
  shorter step if the step does not divide 1 - T; none at T = 1).

A jump of the thermostat is not a jump of the temperature. What changes at
t = 0 is the thermostat's target; the kinetic temperature follows over a few
damping times (2 tau): after a jump from 1 to 0.5 it is about 0.8 at 1 tau,
0.7 at 2 tau and 0.6 at 5 tau.
The same holds, by a smaller amount, for a ramp and for every step of
stepwise cooling. Times are counted from the jump of the target.

Not every state point has a liquid. At --pressure 0 and a high enough
temperature an attractive model has no liquid at all, and the box of a
constant-pressure run grows without bound. The switch-on and every stage
stop with an ERROR in their log when the density falls below a floor
(LAMMPS variable rhomin, 0.3 by default; a model may pass another value):
choose another --temperature or --pressure.

The shared box, in two passes. Production is at constant volume, and every
replica of a set gets the same volume, so that all have the same box and the
same wavevectors: S(k) and the fluctuations that go into the indices can then
be averaged over replicas mode by mode, and V is one number in the
fluctuation formulas. The volume is the set's mean because at constant
pressure each replica settles at its own; the mean is the best estimate of
the volume at --pressure, and each replica is strained to it by a fraction
of a percent. Pass A: every replica of the set runs the stage, which ends
with the replica's own time-averaged volume (volume.txt: the mean over the
second half of the hold, sampled every step). Only when all replicas have
finished it does the driver average their volumes with equal weights and
record, in <set>/volumes.json, the mean, each replica's own volume and
density, the linear strain (V_mean / V)^(1/3) - 1 the replica is given, and
the production box ("box_lengths"): the mean volume in the shape of the cell
the set's replicas were built with (box_lengths in their seeds.json, which
must agree; constant pressure is isotropic and keeps the shape). Pass B:
every replica runs its production in that box. The three edges are computed
once per set and passed to every replica as the same text, so the replicas'
boxes are equal bit for bit, as averaging over replicas requires. Stepwise
cooling repeats the two passes at every temperature; a replica's next stage
continues from the end of its constant-pressure hold, not from its
production.

Is the averaged volume stationary? volume.txt also holds the means of the
first and of the second half of the averaging window and the variance of
the volume in it; volumes.json and seeds.json record them per replica
("volume_first_half", "volume_second_half", "volume_variance"). Per stage,
volumes.json records "half_mean_drift", the mean over the replicas of
(second-half mean - first-half mean), and "replica_spread", the sample
standard deviation (n - 1) of the replicas' mean volumes. The driver prints
a warning naming the set and the stage when abs(half_mean_drift) >
replica_spread: the volume was then still moving, during the window, by
more than the replicas differ from each other, and the hold was too short.
The productions are run all the same; judge them with that in mind, or make
another set with a longer --hold-time or --step-time. With one replica
there is no spread (null) and no warning.

A quench is recorded at constant pressure: its record is the stage's
trajectory, T<temperature>/traj.stage.lammpstrj, with t = 0 at the jump of
the thermostat's target, not the production's traj.lammpstrj. In that file
(as in every stage's) the box changes from frame to frame and differs from
replica to replica: each replica has its own volume at every instant, so
its wavevectors are its own, and S(k) of a stage cannot be averaged over
replicas mode by mode (average it in bins of the wavenumber, or use
real-space quantities). Only the productions share a box. The stage's box also does
not start at the origin (the barostat scales it about its centre, so its
lower corner moves): read the box of every frame, never that of the first
one for all. A production's box is put back at 0 <= x < L, where it stays.

When a replica fails. If a replica has not finished a stage (it failed, was
interrupted, or another invocation holds it), no average is taken over the
others and the set stops there, with the reason on stderr (FAILED: what
failed and where; NO MEAN VOLUME: the set) and exit status 1; other sets go
on. Look at the replica's log*.lammps files (in rep<NNN>/ for the
preparation and the switch-on, in rep<NNN>/T<temperature>/ for a stage or
production; a line starting with ERROR), fix the cause (a .lock left by a
crash is deleted by hand) and run the same command again: finished replicas
are skipped and the missing one continues from its last checkpoint. If the
driver says that no checkpoint of a stage could be continued, delete that
stage's stage.checkpoint.*.restart files to have the stage start again. The
seeds of a first attempt are fixed, so a replica that fails for a reason of
its own before its first checkpoint fails again; the set then cannot be
completed and another one is made (another --root-seed or --runs).

A replica is never dropped from a set, and a set has one box. The mean
volume is over all the replicas: once it is fixed, asking for more or fewer
--replicas is refused, because the mean, and with it the box of the
productions already run, would change; and before it is fixed, a set that
has replica directories beyond --replicas is refused too (a replica that
failed is not left out by asking for fewer). A volumes.json that cannot be
read is an error, and one that is missing is written again only if it comes
out as the box the productions already run were given. For more statistics
make another set with all the replicas wanted (another --runs directory, or
another --root-seed there); its box is its own.

Runs go to RUNS/<model>_N<n-beads>_k<kappa><polyequil-kg's preparation
suffix>_<history>_T<temperature>_P<pressure>/rep<NNN>/ (--runs; numbers in
%g format). A replica directory holds the cell and the protocol's files as
in polyequil-kg, tables/ (the model's tabulated potentials),
switchon.restart and one directory T<temperature>/ per stage with
log.stage.lammps, traj.stage.lammpstrj, stage.restart, volume.txt (and
log.stage_resume.lammps if the stage was continued) and then
log.production.lammps, traj.lammpstrj, final.data, final.restart. set.json
records the options that change results (polyequil-kg's and the history's,
the model, the timestep and the fraction of the hold that is averaged); a
later invocation with other options is refused.

Seeds: a replica's root seed is polyequil-kg's (the same replica starts from
the same cell for every model and history). Each stage, each production and
the switch-on take a Langevin seed of their own, derived from the root
seed. A continuation from a checkpoint takes a new seed: "stage_resumes" (a
stage) and "resumes" (a production) in seeds.json list them with the step
continued from. seeds.json records the seeds under "stages", with each
stage's schedule, volumes and strain; the timestep; the model's own record
under "model"; the damping times of the thermostat (2 tau) and of the
barostat (10 tau) under "damping_times"; and under "provenance" the command
line, the versions and the SHA-256 of the files used. If a later invocation
continues the replica with other files or versions, that provenance is
appended to "later_provenance" with what it was first used for.

Interrupting and re-running: as polyequil-kg. Ctrl-C or SIGTERM stops the
child processes; a replica being worked on holds a .lock file; re-running the
same command continues. A finished stage or production is skipped. Stages
and productions write a checkpoint every --checkpoint-steps steps
(stage.checkpoint.<step>.restart and checkpoint.<step>.restart; deleted when
the stage or production is finished) and an interrupted one continues from
its newest, with a new Langevin seed and its trajectory cut back to the
checkpoint, so every frame is there once; it is another realisation from
the checkpoint on, not the step-for-step continuation. A stage keeps its
step counter, so a cooling ramp goes on from the temperature it had reached.
An interrupted stage without a checkpoint starts again from the restart
file it began with, with the same seed (it replaces the attempt). A
production whose checkpoints all fail to continue starts again by itself; a
stage does not (it may be a long cooling run): its checkpoints are kept and
deleted by the user only.

The volume of an interrupted stage. volume.txt is always the mean over the
whole averaging window (the last half of the hold), sampled in one run: its
third number, the sample count, is the same whether or not the stage was
interrupted. A stage writes no checkpoint inside the window and the driver
ignores one found there (saying so): a stage interrupted inside the window
continues from the last checkpoint before it and runs the whole window
again: at most the window and --checkpoint-steps more are repeated. A stage
with fewer than --checkpoint-steps steps before its window has no checkpoint
and is repeated whole. log.stage.lammps of a resumed stage has one thermo
block per run; the last (polyequil.io.lammps.read_log's default) runs from
the last checkpoint to the end and holds the whole window. For the whole
stage, take the blocks in order and drop from each the rows after the first
step of the next.

Choices that are ours: every time is required, none has a default
(--switch-time, --hold-time, --step-time, --cooling-rate: the models differ);
stepwise cooling has no production at T = 1; a quench must go to T < 1
(isothermal accepts any T > 0); the default --runs is polyequil-kg's
(kg_runs: the set names start with the model, so they do not collide).

Usage (one line each):
    polyequil-<model> --history isothermal --temperature 0.5 --switch-time 500
        --hold-time 5000
    polyequil-<model> --history cooling --temperature 0.3 --cooling-rate 1e-5
        --switch-time 500 --hold-time 5000 --replicas 8
    polyequil-<model> --history stepwise --temperature 0.4 --temperature-step 0.1
        --step-time 2000 --switch-time 500 --production-steps 500000

For developers. Everything above is the user's guide: a model's --help shows
it with polyequil-<model> replaced by the command's name (polyequil-grest,
polyequil-hsu-kremer). This module is the script of a command: each model's
command calls main() with its Model (polyequil.melts.model), and main()
and its helpers report progress with print (flush=True), as a script does;
history, model and volume are library code and print nothing.

The LAMMPS files, all in stages/: the switch-on is switch_on.in, which a kg
protocol file includes last because the driver names it (variable nextfile;
the protocol's variable `kg` points at stages/ for handover.in); a stage is
stage.in (continued by stage_resume.in), a production nvt.in (continued by
resume.in). The driver passes them --timestep (as dtnpt
and dt), the damping times (TDAMP, PDAMP; the switch-on's as switchtdamp and
switchpdamp, names no kg file defines, so no protocol's own value replaces
them) and the box edges (boxx, boxy, boxz), so no file's default decides
what seeds.json records. A stage starts its barostat anew (stage.in), so
that its thermostat and barostat have the stage's temperature.

Seeds: stage_seeds takes them from SeedSequence(root seed,
spawn_key=(STAGE_SPAWN_KEY, stage, 0 or 1)) and switch_on_seed from
spawn_key=(STAGE_SPAWN_KEY, 0, 2) ("switch_on_langevin_seed" in seeds.json,
passed to switch_on.in as switchseed). The provenance lists kg's files by
name (without kg's production.in and resume.in, which these models never
run), this module, history, model, volume and the files of stages/ as
attractive/<file> (the name they had before the files moved), and the
model's as <model>/<file>.

From polyequil.melts._kg_driver, which is not modified, this module imports the
public truncate_dump, the constants KG, FAST_UNTIL, SET_DEFAULTS and
SET_OPTIONS, and the private _Session, _build, _check_tools, _check_values,
_checkpoints, _lammps, _parser, _provenance and _set_suffix
(tests/test_melts_driver.py pins them). Its _check_set,
_prepare, _resume and _simulate are written again here, because they are
tied to kg's option list, files and directory.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import hashlib
import json
import math
import re
import signal
import sys
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np

# ----- local -----
from polyequil._run import MAX_SEED, default_jobs, read_json, write_json
from polyequil.errors import FormatError, ValidationError
from polyequil.melts._kg_driver import (
    FAST_UNTIL,
    KG,
    SET_DEFAULTS,
    SET_OPTIONS,
    _build,
    _check_tools,
    _check_values,
    _checkpoints,
    _lammps,
    _parser,
    _provenance,
    _Session,
    _set_suffix,
    truncate_dump,
)
from polyequil.melts.history import (
    AVERAGE_FRACTION,
    HISTORIES,
    MAX_RUN_STEPS,
    Stage,
    schedule,
    temperature_label,
    time_steps,
)
from polyequil.melts.model import Model
from polyequil.melts.volume import (
    box_edges,
    half_mean_drift,
    linear_strain,
    mean_volume,
    read_volume,
    read_volume_halves,
    replica_spread,
)

# ============================================================
# CONSTANTS
# ============================================================

HERE = Path(__file__).resolve().parent
ATTRACTIVE = HERE / "stages"  # the LAMMPS files of the switch-on and the stages
LAMMPS_FILES: tuple[str, ...] = ("handover.in", "switch_on.in", "stage.in")
LAMMPS_FILES += ("nvt.in", "resume.in", "stage_resume.in")
MODULES = ("driver.py", "history.py", "model.py", "volume.py")
DT_NPT = 0.005  # default --timestep, tau: switch-on, stages and productions
DEVELOPERS = "For developers."  # the module docstring before it is the guide
COMMAND = "polyequil-<model>"  # stands for the command's name in the guide
# Damping times, tau: passed to every run, so that what seeds.json records
# ("damping_times") is what was used and no file's default decides (D-022).
TDAMP = 2.0  # Langevin thermostat: switch-on, stages and production
PDAMP = 10.0  # barostat (fix nph): switch-on and stages
STAGE_SPAWN_KEY = 20261209  # marks the stage seeds among a root seed's streams
STAGE_SEED_SCHEME = (
    "numpy SeedSequence(root_seed, spawn_key=(20261209, stage, kind)), kind 0 "
    "stage and 1 production; first of 8 uint32 with (w mod 900000000) + 1 not "
    "used by the replica before; the switch-on likewise from spawn_key "
    "(20261209, 0, 2), taken after all of them"
)
SWITCH_ON_KIND = 2  # third entry of the switch-on's spawn key (stage 0)
# Options of the history: recorded in set.json after kg's and compared.
HISTORY_OPTIONS: tuple[str, ...] = ("history", "temperature", "pressure")
HISTORY_OPTIONS += ("switch_time", "hold_time", "cooling_rate", "temperature_step")
HISTORY_OPTIONS += ("step_time", "timestep")
# Named in the messages of polyequil.melts.history by parameter: a
# usage error names the flag that was typed as well.
HISTORY_FLAGS = ("temperature", *HISTORY_OPTIONS[3:8])
# Help of the options inherited from polyequil-kg, where it says something
# that is not true here (by the parser's dest).
OPTION_HELP = {
    "runs": "directory for the run sets (default: kg_runs in the current "
    "directory, the default of polyequil-kg; the names of the sets start with "
    "the model)",
    "kappa": "bending stiffnesses k_theta, epsilon (default: 0.0 1.5)",
    "replicas": "replicas per kappa (default: 4)",
    "production_steps": "NVT production steps of --timestep after each stage "
    "(default: 2000000 = 10000 tau at the default timestep)",
    "checkpoint_steps": "steps between checkpoints of a stage and of a "
    "production (default: 200000 = 1000 tau at the default timestep)",
}
TABLES = "tables"  # in a replica: the model's tabulated potentials
SWITCHED = ".switched"  # in a replica: the protocol and the switch-on are done
STAGE_DONE = ".stage_done"  # in a stage directory: the stage is done
STAGE_FILES = ("stage.restart", "volume.txt")  # what a stage leaves
STAGE_DUMP = "traj.stage.lammpstrj"  # the stage's trajectory (stage.in)
STAGE_CHECKPOINT = "stage.checkpoint.*.restart"  # stage.in's checkpoints
HALVES = ("volume_first_half", "volume_second_half", "volume_variance")

# ============================================================
# TYPES
# ============================================================


@dataclass
class _Run:
    """What one invocation works with besides the session."""

    model: Model
    session: _Session
    stages: list[Stage]
    switch_steps: int
    command_line: list[str]


@dataclass(frozen=True)
class _Part:
    """What differs between continuing a stage and continuing a production."""

    label: str  # after "resuming " in the progress line
    script: str  # the LAMMPS file that continues it
    dump: str  # its trajectory, cut back to the checkpoint
    seed: str  # in the stage's seeds.json record: the seed it started with
    resumes: str  # there: the list of its continuations
    checkpoints: Callable[[Path], list[tuple[int, Path]]]  # newest first
    starts_again: bool  # by itself, when no checkpoint can be continued


@dataclass
class _Set:
    """One run set: a stiffness, its directory and its replicas."""

    kappa: float
    directory: Path
    replicas: list[tuple[Path, int]]
    open: bool = True  # False once the set cannot go on in this invocation


# ============================================================
# PUBLIC API
# ============================================================


def stage_seeds(
    root_seed: int, n_stages: int, taken: Iterable[int] = ()
) -> list[tuple[int, int]]:
    """Return the Langevin seeds of a replica's stages and productions.

    Parameters
    ----------
    root_seed : int
        The replica's root seed (seeds.json "root_seed"), at least 0.
    n_stages : int
        Number of stages of the history, at least 0.
    taken : Iterable[int]
        Seeds the replica has used already (the protocol's velocity and
        Langevin seeds); none of them is returned.

    Returns
    -------
    list[tuple[int, int]]
        Per stage, (seed of the constant-pressure stage, seed of the NVT
        production that follows it): LAMMPS seeds in [1, 900000000], all
        different (STAGE_SEED_SCHEME).

    Raises
    ------
    ValidationError
        If root_seed or n_stages is negative.

    Examples
    --------
    >>> seeds = stage_seeds(20261202, 2)
    >>> len(seeds), len({seed for pair in seeds for seed in pair})
    (2, 4)
    >>> seeds == stage_seeds(20261202, 2)
    True
    """
    if root_seed < 0 or n_stages < 0:
        raise ValidationError(
            f"need root_seed >= 0 and n_stages >= 0, got {root_seed} and {n_stages}"
        )
    used = set(taken)
    seeds = []
    for index in range(n_stages):
        pair = []
        for kind in (0, 1):
            pair.append(_free_seed(root_seed, index, kind, used))
            used.add(pair[-1])
        seeds.append((pair[0], pair[1]))
    return seeds


def switch_on_seed(root_seed: int, taken: Iterable[int] = ()) -> int:
    """Return the Langevin seed of a replica's switch-on.

    Parameters
    ----------
    root_seed : int
        The replica's root seed (seeds.json "root_seed"), at least 0.
    taken : Iterable[int]
        Seeds the replica has used or been assigned already (the protocol's
        and those of stage_seeds); none of them is returned.

    Returns
    -------
    int
        A LAMMPS seed in [1, 900000000] from a stream of its own
        (STAGE_SEED_SCHEME), so the seeds stage_seeds gives do not depend on
        it.

    Raises
    ------
    ValidationError
        If root_seed is negative.

    Examples
    --------
    >>> seed = switch_on_seed(20261202)
    >>> seed == switch_on_seed(20261202), 1 <= seed <= 900000000
    (True, True)
    >>> switch_on_seed(20261202, taken=[seed]) != seed
    True
    """
    if root_seed < 0:
        raise ValidationError(f"need root_seed >= 0, got {root_seed}")
    return _free_seed(root_seed, 0, SWITCH_ON_KIND, set(taken))


def main(model: Model, argv: Sequence[str] | None = None) -> None:
    """Build and run every unfinished replica of a model's run sets.

    Parameters
    ----------
    model : Model
        The attractive model: its folder, citation and hooks.
    argv : Sequence[str], optional
        Command-line arguments (default: sys.argv[1:]); the module docstring
        and --help describe them.

    Raises
    ------
    SystemExit
        Status 2 for a usage error (a bad option, a stiffness the model
        refuses, LAMMPS not found); 1 if a set is recorded with other options
        or replicas, or a set could not be completed; 128 + signal if
        interrupted.

    Examples
    --------
    A model's command is a function that calls main with its Model:

    >>> def command() -> None:
    ...     main(MODEL)  # MODEL: the Model of the model's folder
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    ap = _attractive_parser(model)
    a = ap.parse_args(arguments)
    _check_values(ap, a)
    stages, switch_steps = _check_history(ap, a)
    _check_model(ap, model, a.kappa)
    session = _Session(a)
    numbers = (signal.SIGINT, signal.SIGTERM)
    before = [signal.signal(number, session.on_signal) for number in numbers]
    try:
        _check_tools(ap, a)
        run = _Run(model, session, stages, switch_steps, arguments)
        sets = _sets(run)
        jobs = a.jobs or default_jobs()
        print(
            f"{sum(len(s.replicas) for s in sets)} replicas in {a.runs.resolve()}, "
            f"{jobs} at a time, {len(stages)} stage(s), "
            f"{a.production_steps} production steps after each",
            flush=True,
        )
        _run_sets(run, sets, jobs)
    finally:
        session.unlock()
        for number, handler in zip(numbers, before, strict=True):
            signal.signal(number, handler)
    if session.signals:
        raise SystemExit(128 + session.signals[0])
    if not all(s.open for s in sets):
        raise SystemExit(1)


# ============================================================
# PRIVATE HELPERS
# ============================================================

# ----- seeds -----


def _free_seed(root_seed: int, stage: int, kind: int, used: set[int]) -> int:
    """Return the first seed of the stream (stage, kind) that is not in used.

    STAGE_SEED_SCHEME: the first of 8 words of SeedSequence(root_seed,
    spawn_key=(STAGE_SPAWN_KEY, stage, kind)), as a LAMMPS seed.
    """
    key = (STAGE_SPAWN_KEY, stage, kind)
    words = np.random.SeedSequence(root_seed, spawn_key=key).generate_state(8)
    free = [s for s in (int(w) % MAX_SEED + 1 for w in words) if s not in used]
    assert free, "eight 32-bit words all collide with used seeds"
    return free[0]


def _continuation_seed(first: int, step: int, n_before: int) -> int:
    """Return the Langevin seed of a continuation from a checkpoint.

    As polyequil-kg's: from the seed the run started with, the step continued
    from and the number of continuations before this one.
    """
    words = np.random.SeedSequence([first, step, n_before]).generate_state(1)
    return int(words[0]) % MAX_SEED + 1


# ----- options -----


def _attractive_parser(model: Model) -> argparse.ArgumentParser:
    """Return kg's command-line parser with the options of the history added."""
    ap = _parser()
    ap.prog = "polyequil-" + model.name.replace("_", "-")
    ap.description = _description(model, ap.prog)
    for action in ap._actions:  # kg's parser is not modified: its help is, here
        action.help = OPTION_HELP.get(action.dest, action.help)
    g = ap.add_argument_group("thermal history")
    g.add_argument(
        "--history", choices=HISTORIES, required=True,
        help="how the melt is taken from T = 1 to --temperature",
    )  # fmt: skip
    g.add_argument(
        "--temperature", type=float, required=True,
        help="target (final) temperature, epsilon / k_B",
    )  # fmt: skip
    g.add_argument(
        "--pressure", type=float, default=0.0,
        help="pressure of the constant-pressure stages (default: 0)",
    )  # fmt: skip
    g.add_argument(
        "--switch-time", type=float, required=True,
        help="time at constant pressure and T = 1 after the switch-on, tau",
    )  # fmt: skip
    g.add_argument(
        "--hold-time", type=float,
        help="isothermal, quench, cooling: time at the target before production, tau",
    )  # fmt: skip
    g.add_argument(
        "--cooling-rate", type=float,
        help="cooling: -dT/dt, epsilon / (k_B tau)",
    )  # fmt: skip
    g.add_argument(
        "--temperature-step", type=float,
        help="stepwise: temperature step, epsilon / k_B",
    )  # fmt: skip
    g.add_argument(
        "--step-time", type=float,
        help="stepwise: time at each temperature before its production, tau",
    )  # fmt: skip
    g.add_argument(
        "--timestep", type=float, default=DT_NPT,
        help="timestep of the switch-on, the stages and the productions, tau "
        f"(default: {DT_NPT})",
    )  # fmt: skip
    return ap


def _description(model: Model, program: str) -> str:
    """Return the description --help shows: the user's guide and the notes.

    The guide is the module docstring before its part for developers, with
    the command's name in the examples.
    """
    guide = (__doc__ or "").split(DEVELOPERS)[0].replace(COMMAND, program)
    description = f"Model: {model.name} ({model.citation}).\n{guide.rstrip()}\n"
    if model.notes:
        description += f"\n{model.notes}\n"
    return description


def _flagged(message: str) -> str:
    """Return a message of polyequil.melts.history led by the flags it means."""
    flags = [
        "--" + name.replace("_", "-")
        for name in HISTORY_FLAGS
        if re.search(rf"\b{name}\b", message)
    ]
    return f"{', '.join(flags)}: {message}" if flags else message


def _check_history(
    ap: argparse.ArgumentParser, a: argparse.Namespace
) -> tuple[list[Stage], int]:
    """Return the stages and the switch-on steps, or exit with a usage error."""
    if not math.isfinite(a.pressure):
        ap.error(f"--pressure must be a finite number, got {a.pressure}")
    if not (math.isfinite(a.timestep) and a.timestep > 0.0):
        ap.error(f"--timestep must be positive and finite, got {a.timestep}")
    if a.production_steps > MAX_RUN_STEPS:
        ap.error(
            f"--production-steps must be at most {MAX_RUN_STEPS}, the most one "
            f"LAMMPS run takes, got {a.production_steps}"
        )
    try:
        switch_steps = time_steps(a.switch_time, a.timestep, "switch_time")
        stages = schedule(
            a.history,
            temperature=a.temperature,
            timestep=a.timestep,
            hold_time=a.hold_time,
            cooling_rate=a.cooling_rate,
            temperature_step=a.temperature_step,
            step_time=a.step_time,
        )
    except ValidationError as error:
        ap.error(_flagged(str(error)))
    return stages, switch_steps


def _check_model(
    ap: argparse.ArgumentParser, model: Model, kappas: list[float]
) -> None:
    """Exit with a usage error if the model refuses a stiffness or lacks a file."""
    missing = [name for name in LAMMPS_FILES if not (ATTRACTIVE / name).is_file()]
    missing += [n for n in model.hashed_files() if not (model.directory / n).is_file()]
    if missing:
        ap.error(f"the installation lacks the file(s) {', '.join(missing)}")
    for kappa in dict.fromkeys(kappas):
        try:
            warning = model.check_kappa(kappa)
        except ValidationError as error:
            ap.error(f"--kappa {kappa}: {error}")
        if warning:
            print(f"warning: --kappa {kappa}: {warning}", file=sys.stderr, flush=True)


# ----- run sets -----


def _set_name(model: Model, a: argparse.Namespace, kappa: float) -> str:
    """Return the name of the run set of one stiffness."""
    state_point = f"{temperature_label(a.temperature)}_P{a.pressure:g}"
    prepared = f"N{a.n_beads}_k{kappa}{_set_suffix(a)}"
    return f"{model.name}_{prepared}_{a.history}_{state_point}"


def _check_set(now: dict[str, Any], set_dir: Path) -> None:
    """Record the set's options in set.json, or stop if they differ from it.

    As kg's _check_set, for the options given: one left at "not given" (None)
    now is not compared.
    """
    recorded = read_json(set_dir / "set.json")
    if recorded is None:
        if any(set_dir.glob("rep*")):
            print(f"warning: {set_dir} has no set.json; its options are not checked",
                  file=sys.stderr, flush=True)  # fmt: skip
            return
        set_dir.mkdir(parents=True, exist_ok=True)
        write_json(set_dir / "set.json", now)
        return
    different = [
        f"{name}: set has {recorded.get(name)!r}, now {value!r}"
        for name, value in now.items()
        if value is not None and recorded.get(name, SET_DEFAULTS.get(name)) != value
    ]
    if different:
        raise SystemExit(
            f"{set_dir} was made with other options ({'; '.join(different)}). "
            "Use the same options, or another --runs directory."
        )


def _check_replicas(set_dir: Path, names: list[str]) -> None:
    """Stop if the set has, or had its volume fixed for, other replicas.

    A set keeps its replicas: the mean volume is over all of them. Stops too
    if volumes.json is there and cannot be read (D-027), and if the set has
    replica directories beyond the ones asked for (D-028).
    """
    path = set_dir / "volumes.json"
    record = read_json(path)
    if record is None and path.exists():
        raise SystemExit(
            f"{path} cannot be read. It holds the volume and the box the "
            "productions of this set were run in; restore it, or delete it to "
            "have it written again from the replicas' volume.txt files (it is "
            "written only if it comes out as the box they were given)."
        )
    fixed = [] if record is None else list(record.get("replicas", []))
    if record is not None and fixed != names:
        raise SystemExit(
            f"{set_dir} has its volume fixed as the mean over {len(fixed)} replicas "
            f"({', '.join(fixed)}); {len(names)} are asked for now. "
            "Another number of replicas would change the mean volume, and with it the "
            "box of the productions already run, so the set keeps its replicas. Use "
            "the same --replicas, or make another set with all the replicas wanted "
            "(another --runs directory, or another --root-seed there)."
        )
    made = sorted(p.name for p in set_dir.glob("rep*") if p.is_dir())
    extra = [name for name in made if name not in names]
    if extra:
        raise SystemExit(
            f"{set_dir} has the replica(s) {', '.join(extra)}, beyond --replicas "
            f"{len(names)}. A replica is never dropped from a set: the mean volume "
            "is over all of them, also one that failed. Use --replicas "
            f"{len(made)} or more, or make another set (another --runs directory, "
            "or another --root-seed there)."
        )


def _sets(run: _Run) -> list[_Set]:
    """Return the run sets of this invocation, recorded and checked."""
    a = run.session.a
    runs = a.runs.resolve()  # absolute: LAMMPS runs in the replica directories
    options = {name: getattr(a, name) for name in (*SET_OPTIONS, *HISTORY_OPTIONS)}
    # "timestep_npt": the name the stages' timestep was first recorded under.
    options |= {"model": run.model.name, "timestep_npt": a.timestep}
    options |= {"average_fraction": AVERAGE_FRACTION}
    sets = []
    for kappa in dict.fromkeys(a.kappa):
        set_dir = runs / _set_name(run.model, a, kappa)
        replicas = [(set_dir / f"rep{r:03d}", r) for r in range(a.replicas)]
        _check_set(options | {"kappa": kappa}, set_dir)
        _check_replicas(set_dir, [replica.name for replica, _ in replicas])
        sets.append(_Set(kappa, set_dir, replicas))
    return sets


def _open_tasks(sets: list[_Set]) -> list[tuple[_Set, Path, int]]:
    """Return (set, replica directory, replica number) of the sets still going."""
    return [(s, *replica) for s in sets if s.open for replica in s.replicas]


def _run_sets(run: _Run, sets: list[_Set], jobs: int) -> None:
    """Take every set through the stages: pass A, the mean volume, pass B."""
    volumes: dict[Path, dict[str, Any]] = {}
    for index, stage in enumerate(run.stages):

        def advance(task: tuple[_Set, Path, int], index: int = index) -> bool:
            return _stage(run, task[0].kappa, task[1], task[2], index)

        def produce(task: tuple[_Set, Path, int], index: int = index) -> bool:
            entry = volumes[task[0].directory]
            return _produce(run, task[0].kappa, task[1], index, entry)

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(advance, _open_tasks(sets)))
            if run.session.stop.is_set():
                return
            for s in sets:
                entry = _fix_volume(s, stage) if s.open else None
                s.open = entry is not None
                if entry is not None:
                    volumes[s.directory] = entry
            tasks = _open_tasks(sets)
            for task, finished in zip(tasks, pool.map(produce, tasks), strict=True):
                task[0].open = task[0].open and finished
        if run.session.stop.is_set():
            return
    for s in sets:
        if s.open:
            print(f"set complete: {s.directory}", flush=True)


# ----- the mean volume -----


def _set_shape(s: _Set) -> list[float]:
    """Return the box the replicas of a set were built with (seeds.json).

    Raises FormatError if a replica has no readable box_lengths or the
    replicas' differ: one production box needs one shape.
    """
    shapes = {}
    for replica, _ in s.replicas:
        seeds = read_json(replica / "seeds.json") or {}
        shape = seeds.get("box_lengths")
        if not (isinstance(shape, list) and len(shape) == 3):
            raise FormatError(
                f"{replica / 'seeds.json'}: no box_lengths of three edges"
            )
        shapes[replica.name] = [float(edge) for edge in shape]
    first = next(iter(shapes.values()))
    different = [name for name, shape in shapes.items() if shape != first]
    if different:
        raise FormatError(
            f"{s.directory}: the box_lengths of {', '.join(different)} (seeds.json) "
            f"differ from {next(iter(shapes))}'s: the replicas of a set are built "
            "with one cell, and one production box needs one shape"
        )
    return first


def _own_volumes(s: _Set, name: str) -> dict[str, dict[str, Any]]:
    """Return what each replica's volume.txt of the stage `name` says.

    Raises FormatError if a file cannot be read or has no half means.
    """
    own = {}
    for replica, _ in s.replicas:
        path = replica / name / "volume.txt"
        volume, density, n_samples = read_volume(path)
        mine = {"volume": volume, "density": density, "n_samples": n_samples}
        own[replica.name] = mine | dict(
            zip(HALVES, read_volume_halves(path), strict=True)
        )
    return own


def _volume_entry(s: _Set, stage: Stage) -> dict[str, Any]:
    """Return the set's volume, box and stationarity figures after a stage.

    Raises FormatError as _own_volumes and _set_shape do.
    """
    own = _own_volumes(s, stage.directory)
    mean = mean_volume([mine["volume"] for mine in own.values()])
    entry: dict[str, Any] = {"temperature": stage.t_stop, "mean_volume": mean}
    entry |= {"box_lengths": list(box_edges(mean, _set_shape(s)))}
    entry |= {"n_replicas": len(own)}
    entry["half_mean_drift"] = half_mean_drift(
        [mine[HALVES[0]] for mine in own.values()],
        [mine[HALVES[1]] for mine in own.values()],
    )
    entry["replica_spread"] = replica_spread([m["volume"] for m in own.values()])
    entry["replicas"] = {
        replica: mine | {"linear_strain": linear_strain(mine["volume"], mean)}
        for replica, mine in own.items()
    }
    return entry


def _other_box(s: _Set, name: str, entry: dict[str, Any]) -> str | None:
    """Return why `entry` is not the box of the set's productions, or None.

    A replica whose seeds.json has "set_volume" at the stage was given that
    box for its production (_produce records it before LAMMPS starts): the
    set has one box, so an entry with another is refused, whatever
    volumes.json says or does not say (D-027).
    """
    for replica, _ in s.replicas:
        seeds = read_json(replica / "seeds.json") or {}
        record = seeds.get("stages", {}).get(name, {})
        if "set_volume" not in record:
            continue
        given = (record["set_volume"], record.get("set_box_lengths"))
        if given != (entry["mean_volume"], entry["box_lengths"]):
            return (
                f"{replica.name} already has a production in the box "
                f"{given[1]} (volume {given[0]!r}; its seeds.json), and the "
                f"replicas' volume.txt files now give {entry['box_lengths']} "
                f"(mean volume {entry['mean_volume']!r} over "
                f"{entry['n_replicas']} replicas)"
            )
    return None


def _warn_if_drifting(s: _Set, name: str, entry: dict[str, Any]) -> None:
    """Warn if the averaged volume of a stage was still moving.

    The criterion of the module docstring: abs(half_mean_drift) > replica_spread;
    nothing is said for one replica, which has no spread.
    """
    drift, spread = entry["half_mean_drift"], entry["replica_spread"]
    if spread is None or not abs(drift) > spread:
        return
    print(
        f"warning: {s.directory} at {name}: the averaged volume is not "
        f"stationary. Over the averaging window it changed by {drift:g} (the "
        "mean over the replicas of second-half mean - first-half mean), more "
        f"than the replicas' mean volumes differ ({spread:g}, their sample "
        "standard deviation): the hold was too short for this volume. The "
        "productions run all the same; for an equilibrium volume make another "
        "set with a longer --hold-time or --step-time.",
        file=sys.stderr, flush=True,
    )  # fmt: skip


def _unfinished(s: _Set, name: str) -> str | None:
    """Return why no average can be taken at the stage `name` yet, or None."""
    missing = [r.name for r, _ in s.replicas if not (r / name / STAGE_DONE).exists()]
    if not missing:
        return None
    return (
        f"{s.directory} at {name}: {', '.join(missing)} did "
        "not finish the stage (failed, interrupted or held by another run; "
        "see above). No average is taken over the other replicas and the "
        "set stops here. Fix the cause and run the same command again."
    )


def _fix_volume(s: _Set, stage: Stage) -> dict[str, Any] | None:
    """Record and return the set's volume and box after a stage, or None.

    None, with the reason on stderr, if a replica has not finished the stage
    (no average over the others), a volume file or a replica's cell cannot
    be read, the replicas were built with different cells, the volumes
    differ from the ones the set's volume was fixed with, or a replica was
    given another box for a production already (_other_box). The box
    ("box_lengths") is the mean volume in the shape of the set's cell,
    computed here once so that every replica is given the same edges.
    """
    name = stage.directory
    path = s.directory / "volumes.json"
    reason = _unfinished(s, name)
    if reason is None:
        try:
            entry = _volume_entry(s, stage)
        except FormatError as error:
            reason = str(error)
    if reason is not None:
        print(f"NO MEAN VOLUME: {reason}", file=sys.stderr, flush=True)
        return None
    record = read_json(path) or {"replicas": [r.name for r, _ in s.replicas]}
    if record.setdefault("stages", {}).get(name, entry) != entry:
        reason = (
            f"{path} has other volumes at {name} than the "
            "replicas' volume.txt files: a stage was run again after the set's "
            "volume was fixed. Productions at the recorded volume would not "
            "match; restore the files or make another set."
        )
    elif (other := _other_box(s, name, entry)) is not None:
        reason = (
            f"{s.directory} at {name}: {other}. A set has one box; nothing is "
            "recorded. Run the set with the replicas it was made with (and "
            "their volume.txt files), or make another set."
        )
    if reason is not None:
        print(f"NO MEAN VOLUME: {reason}", file=sys.stderr, flush=True)
        return None
    record["stages"][name] = entry
    write_json(path, record)
    print(f"mean volume of {s.directory} at {name}: {entry['mean_volume']!r}",
          flush=True)  # fmt: skip
    _warn_if_drifting(s, name, entry)
    return entry


# ----- one replica -----


def _attractive_provenance(run: _Run) -> dict[str, Any]:
    """Return kg's provenance with this layer's and the model's files."""
    model = run.model
    provenance = _provenance(run.session.a) | {"command_line": run.command_line}
    for name in ("production.in", "resume.in"):  # kg's: never run for a model
        provenance["sha256"].pop(name, None)
    provenance |= {"model": model.name, "citation": model.citation}
    files = {f"attractive/{name}": ATTRACTIVE / name for name in LAMMPS_FILES}
    files |= {f"attractive/{name}": HERE / name for name in MODULES}
    files |= {f"{model.name}/{n}": model.directory / n for n in model.hashed_files()}
    provenance["sha256"] |= {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in sorted(files.items())
    }
    return provenance


def _record_provenance(run: _Run, replica: Path, used_for: str) -> None:
    """Add this invocation's provenance to seeds.json if it is a new one.

    The command line alone does not make it new: the files and versions do.
    """
    seeds = json.loads((replica / "seeds.json").read_text())
    now = _attractive_provenance(run)
    later = seeds.setdefault("later_provenance", [])
    last = later[-1] if later else seeds["provenance"]
    ignored = ("command_line", "first_used_for")
    if all(last.get(k) == v for k, v in now.items() if k not in ignored):
        return
    later.append(now | {"first_used_for": used_for})
    write_json(replica / "seeds.json", seeds)


def _model_record(run: _Run, kappa: float, replica: Path) -> dict[str, Any]:
    """Call the model's write_files for one replica; return what to record."""
    tables = replica / TABLES
    tables.mkdir(exist_ok=True)
    variables, record = run.model.write_files(tables, kappa)
    reserved = _variables(run, kappa, {}, "") | dict.fromkeys(
        ("switchsteps", "restartin", "restartout", "volfile", "tstart", "tstop",
         "rampsteps", "holdsteps", "avgsteps", "lseed", "vseed", "volume", "temp",
         "nprod", "checkpointevery", "fastuntil", "checkpoint", "resume",
         "switchseed", "targetevery", "boxx", "boxy", "boxz", "tdamp", "pdamp",
         "switchtdamp", "switchpdamp", "switchthermo", "dt")
    )  # fmt: skip
    for name, value in variables.items():
        if name in reserved or not isinstance(value, str | int | float):
            raise ValidationError(
                f"model {run.model.name!r}: write_files returned the LAMMPS "
                f"variable {name!r} = {value!r}; need a string or number under a "
                "name the driver does not use"
            )
    return {"name": run.model.name, "citation": run.model.citation,
            "variables": variables, "record": record}  # fmt: skip


def _prepare(run: _Run, kappa: float, replica: Path, r: int) -> bool:
    """Make one replica directory ready for LAMMPS; return success.

    As kg's _prepare (a replica with .prepared and a readable seeds.json is
    not rebuilt), plus the model's files and the seeds of the stages.
    """
    seeds_path, marker = replica / "seeds.json", replica / ".prepared"
    if marker.exists() and read_json(seeds_path):
        return True
    marker.unlink(missing_ok=True)
    (replica / SWITCHED).unlink(missing_ok=True)
    if not _build(run.session, kappa, replica, r):
        return False
    seeds = json.loads(seeds_path.read_text())
    taken = (seeds["velocity_seed"], seeds["langevin_seed"])
    pairs = stage_seeds(seeds["root_seed"], len(run.stages), taken)
    assigned = [*taken, *(seed for pair in pairs for seed in pair)]
    seeds["switch_on_langevin_seed"] = switch_on_seed(seeds["root_seed"], assigned)
    seeds["model"] = _model_record(run, kappa, replica)
    seeds["stage_seed_scheme"] = STAGE_SEED_SCHEME
    seeds["timestep"] = timestep = run.session.a.timestep
    seeds["stages"] = {
        stage.directory: {
            "index": index, "t_start": stage.t_start, "t_stop": stage.t_stop,
            "ramp_steps": stage.ramp_steps, "hold_steps": stage.hold_steps,
            "average_steps": stage.average_steps, "timestep": timestep,
            "stage_langevin_seed": pair[0], "production_langevin_seed": pair[1],
        }
        for index, (stage, pair) in enumerate(zip(run.stages, pairs, strict=True))
    }  # fmt: skip
    write_json(seeds_path, seeds | {"provenance": _attractive_provenance(run)})
    marker.touch()
    return True


def _variables(
    run: _Run, kappa: float, seeds: dict[str, Any], up: str
) -> dict[str, object]:
    """Return the LAMMPS variables every file needs; `up` leads to the replica."""
    variables: dict[str, object] = {
        "kg": ATTRACTIVE,
        "kgsrc": KG,
        "nextfile": ATTRACTIVE / "switch_on.in",
        "model": run.model.directory,
        "tables": up + TABLES,  # relative: a path with a space stays one word
        "ktheta": kappa,
        "press": run.session.a.pressure,
        "dtnpt": run.session.a.timestep,
    }
    model_variables: dict[str, object] = seeds.get("model", {}).get("variables", {})
    return variables | model_variables


def _attractive_lammps(
    session: _Session, directory: Path, script: str, variables: dict[str, object]
) -> bool:
    """Run LAMMPS on a file of stages/ in a stage directory."""
    command = [*session.a.lammps_command, "-in", str(ATTRACTIVE / script), "-nocite"]
    command += ["-screen", "none"]
    if script in ("resume.in", "stage_resume.in"):  # keep the log of the first part
        command += ["-log", f"log.{script.removesuffix('.in')}.lammps"]
    for name, value in variables.items():
        command += ["-var", name, str(value)]
    return session.call(command, cwd=directory) == 0


def _switch_on(run: _Run, kappa: float, replica: Path) -> bool:
    """Run the replica's kg protocol, which ends with the switch-on."""
    marker = replica / SWITCHED
    if marker.exists():
        return True
    seeds = json.loads((replica / "seeds.json").read_text())
    seeds["damping_times"] = {"thermostat": TDAMP, "barostat": PDAMP}
    write_json(replica / "seeds.json", seeds)
    _record_provenance(run, replica, "switch-on")
    variables = _variables(run, kappa, seeds, "") | {"switchsteps": run.switch_steps}
    # Names of the switch-on's own: no Kremer-Grest file defines them, so no
    # protocol's tdamp or pdamp replaces these.
    variables |= {"switchtdamp": TDAMP, "switchpdamp": PDAMP}
    variables |= {"vseed": seeds["velocity_seed"], "lseed": seeds["langevin_seed"]}
    variables["switchseed"] = seeds["switch_on_langevin_seed"]
    # As kg's _simulate: absent for freely jointed walks, the file's default.
    if "initial_step_length" in seeds:
        variables["r0push"] = seeds["initial_step_length"]
    if run.session.a.steps_per_ps is not None:
        variables["stepsperps"] = run.session.a.steps_per_ps
    ok = _lammps(run.session, replica, seeds["protocol"], variables)
    if ok and (replica / "switchon.restart").exists():
        marker.touch()
        return True
    return False


def _stage(run: _Run, kappa: float, replica: Path, r: int, index: int) -> bool:
    """Pass A for one replica: run a stage; return whether it is finished.

    The first stage is preceded by the preparation and the switch-on. A
    failure names what failed: the stage's directory exists only once the
    stage itself is reached.
    """
    session, stage = run.session, run.stages[index]
    directory = replica / stage.directory
    if (directory / STAGE_DONE).exists():
        return True
    if not session.lock(replica):
        print(f"skip (locked by another run): {replica}", flush=True)
        return False
    try:
        failed = None
        if index == 0 and not _prepare(run, kappa, replica, r):
            failed = f"FAILED to prepare: {replica}"
        elif index == 0 and not _switch_on(run, kappa, replica):
            failed = (f"FAILED: the preparation protocol or the switch-on of "
                      f"{replica} (see log*.lammps there)")  # fmt: skip
        elif not _run_stage(run, kappa, replica, index):
            failed = f"FAILED: {directory} (see log*.lammps there)"
        if failed is None:
            (directory / STAGE_DONE).touch()
            print(f"stage done: {directory}", flush=True)
        elif not session.stop.is_set():
            print(failed, file=sys.stderr, flush=True)
        return failed is None
    finally:
        session.unlock(replica)


def _stage_checkpoints(directory: Path) -> list[tuple[int, Path]]:
    """Return a stage's checkpoints as (step, file), newest first."""
    found = []
    for path in directory.glob(STAGE_CHECKPOINT):
        step = path.name.split(".")[2]
        if step.isdigit():
            found.append((int(step), path))
    return sorted(found, reverse=True)


STAGE_PART = _Part("stage ", "stage_resume.in", STAGE_DUMP, "stage_langevin_seed",
                   "stage_resumes", _stage_checkpoints, starts_again=False)  # fmt: skip
PRODUCTION_PART = _Part("", "resume.in", "traj.lammpstrj", "production_langevin_seed",
                        "resumes", _checkpoints, starts_again=True)  # fmt: skip


def _newest(part: _Part, directory: Path, last: int | None) -> int:
    """Return the step of the newest checkpoint that may be used, or -1."""
    steps = [step for step, _ in part.checkpoints(directory)]
    return max((s for s in steps if last is None or s <= last), default=-1)


def _continue(
    run: _Run,
    directory: Path,
    part: _Part,
    variables: dict[str, object],
    last: int | None = None,
) -> bool | None:
    """Continue a stage or a production from its newest usable checkpoint.

    True or False if a continuation was started or the invocation is
    stopping, None if there is no checkpoint to continue from (or, for a
    production, none could be continued), so the run must start again.
    Nothing is recorded, cut or announced unless LAMMPS is about to be
    started (D-029). A checkpoint after step `last` is never used: the
    volume of a stage is the mean over all of its averaging window, so a
    resumed stage runs the whole window again (stage.in writes no checkpoint
    there, and refuses one itself). After a failed continuation an earlier
    checkpoint is tried only if the failed one left no newer usable
    checkpoint: if it did, it ran, and the next invocation continues from
    there. A stage whose checkpoints all fail is not started again by
    itself (False; see the module docstring).
    """
    seeds_path = directory.parent / "seeds.json"
    tried = False
    for step, path in part.checkpoints(directory):
        if last is not None and step > last:
            print(f"{path} is inside the averaging window (after step {last}) and "
                  "is not used: the volume would be averaged over part of it",
                  file=sys.stderr, flush=True)  # fmt: skip
            continue
        if run.session.stop.is_set():
            return False
        seeds = json.loads(seeds_path.read_text())
        record = seeds["stages"][directory.name]
        resumes = record.setdefault(part.resumes, [])
        # A new seed: the restart file does not keep the random-number state.
        lseed = _continuation_seed(record[part.seed], step, len(resumes))
        resumes.append({"from_step": step, "langevin_seed": lseed})
        write_json(seeds_path, seeds)
        truncate_dump(directory / part.dump, step)
        tried = True
        print(f"resuming {part.label}{directory} from step {step}", flush=True)
        before = _newest(part, directory, last)
        extra = {"checkpoint": path.name, "lseed": lseed}
        if _attractive_lammps(run.session, directory, part.script, variables | extra):
            return True
        if run.session.stop.is_set() or _newest(part, directory, last) > before:
            return False  # interrupted, or it failed after a new checkpoint
        print(f"{path} could not be continued; trying an earlier one",
              file=sys.stderr, flush=True)  # fmt: skip
    if tried and not part.starts_again:
        print(f"no checkpoint of {directory} could be continued. To start the "
              f"stage again, delete its {STAGE_CHECKPOINT} files.",
              file=sys.stderr, flush=True)  # fmt: skip
        return False
    return None


def _run_stage(run: _Run, kappa: float, replica: Path, index: int) -> bool:
    """Run or continue one stage of a replica; return whether it left its files.

    An interrupted stage continues from a checkpoint (_continue); if it has
    none before its averaging window it starts again from the restart file
    it began with, with its first seed. The checkpoints of a finished stage
    are deleted.
    """
    stage = run.stages[index]
    directory = replica / stage.directory
    directory.mkdir(exist_ok=True)
    for name in STAGE_FILES:  # of an interrupted attempt
        (directory / name).unlink(missing_ok=True)
    seeds = json.loads((replica / "seeds.json").read_text())
    _record_provenance(run, replica, f"{stage.directory} stage")
    start = "../switchon.restart"
    if index > 0:
        start = f"../{run.stages[index - 1].directory}/stage.restart"
    variables = _variables(run, kappa, seeds, "../") | {
        "restartout": STAGE_FILES[0],
        "volfile": STAGE_FILES[1],
        "tstart": stage.t_start,
        "tstop": stage.t_stop,
        "rampsteps": stage.ramp_steps,
        "holdsteps": stage.hold_steps,
        "avgsteps": stage.average_steps,
        "fastuntil": stage.dense_steps,
        "lseed": seeds["stages"][stage.directory]["stage_langevin_seed"],
        "checkpointevery": run.session.a.checkpoint_steps,
        "tdamp": TDAMP,
        "pdamp": PDAMP,
    }
    last = stage.ramp_steps + stage.hold_steps - stage.average_steps
    ok = _continue(run, directory, STAGE_PART, variables, last)
    if ok is None:
        for _, path in _stage_checkpoints(directory):  # none usable: start again
            path.unlink()
        fresh = {"restartin": start} | variables
        ok = _attractive_lammps(run.session, directory, "stage.in", fresh)
    ok = ok and all((directory / name).exists() for name in STAGE_FILES)
    if ok:
        for _, path in _stage_checkpoints(directory):
            path.unlink()
    return ok


def _produce(
    run: _Run, kappa: float, replica: Path, index: int, entry: dict[str, Any]
) -> bool:
    """Pass B for one replica: NVT production at the set's volume `entry`."""
    session, stage = run.session, run.stages[index]
    directory = replica / stage.directory
    if (directory / "final.data").exists():
        print(f"skip (done): {directory}", flush=True)
        return True
    if not session.lock(replica):
        print(f"skip (locked by another run): {replica}", flush=True)
        return False
    try:
        seeds = json.loads((replica / "seeds.json").read_text())
        record = seeds["stages"][stage.directory]
        record |= entry["replicas"][replica.name] | {"set_volume": entry["mean_volume"]}
        box = record["set_box_lengths"] = entry["box_lengths"]
        write_json(replica / "seeds.json", seeds)
        _record_provenance(run, replica, f"{stage.directory} production")
        steps = session.a.production_steps
        variables = _variables(run, kappa, seeds, "../") | {
            "restartin": STAGE_FILES[0],
            "volume": repr(entry["mean_volume"]),
            "temp": stage.t_stop,
            "nprod": steps,
            "fastuntil": min(FAST_UNTIL, steps),
            "checkpointevery": session.a.checkpoint_steps,
            "lseed": record["production_langevin_seed"],
            "tdamp": TDAMP,
            "dt": session.a.timestep,
        }
        # The same text for every replica: the same box, bit for bit.
        variables |= dict(zip(("boxx", "boxy", "boxz"), map(repr, box), strict=True))
        ok = _continue(run, directory, PRODUCTION_PART, variables)
        if ok is None:
            for _, path in _checkpoints(directory):  # none usable: start again
                path.unlink()
            ok = _attractive_lammps(session, directory, "nvt.in", variables)
        ok = ok and (directory / "final.data").exists()
        if ok:
            for _, path in _checkpoints(directory):
                path.unlink()
            print(f"done: {directory}", flush=True)
        elif not session.stop.is_set():
            print(f"FAILED: {directory} (see {directory}/log*.lammps)",
                  file=sys.stderr, flush=True)  # fmt: skip
        return ok
    finally:
        session.unlock(replica)
