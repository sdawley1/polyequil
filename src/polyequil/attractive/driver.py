"""
Build an ensemble of melts of an attractive bead-spring model and run it.

The driver of every attractive model (polyequil-grest, polyequil-hsu-kremer):
each model's command calls main() with its Model (polyequil.attractive.model).
A melt is prepared exactly as polyequil-kg prepares it (the same options, the
same cell, the same preparation protocol: WCA, T = 1, rho = 0.85; see
polyequil-kg --help and polyequil.kg.driver). Then, instead of kg's
production:

1. switch-on: the model's interactions replace WCA and the melt relaxes at
   constant pressure --pressure and T = 1 for --switch-time (production.in of
   this directory, reached from the unchanged kg protocol file because its
   variable `kg` points here);
2. the thermal history --history takes it to --temperature in one or more
   constant-pressure stages (stage.in; polyequil.attractive.history):
   isothermal (jump, hold of --hold-time), quench (the same, with dense
   frames from the jump on in the stage's trajectory), cooling (linear ramp
   at --cooling-rate, then the hold), stepwise (down by --temperature-step,
   --step-time at each temperature; a last shorter step if the step does not
   divide 1 - T);
3. NVT production of --production-steps steps (nvt.in) after each stage, in
   the box all replicas of the set share.

The shared box, in two passes. Pass A: every replica of the set runs the
stage, which ends with the replica's own time-averaged volume (volume.txt:
the second half of the hold). Only when all replicas have finished it does
the driver average their volumes with equal weights and record, in
<set>/volumes.json, the mean, each replica's own volume and density, and the
linear strain (V_mean / V)^(1/3) - 1 the replica is given. Pass B: every
replica runs nvt.in at the mean volume. Stepwise cooling repeats the two
passes at every temperature; a replica's next stage continues from the end of
its constant-pressure hold, not from its production.

If a replica has not finished a stage (it failed, was interrupted, or
another invocation holds it), no average is taken over the others and the set
stops there, with the reason on stderr and exit status 1; other sets go on.
Fix the cause (the replica's log*.lammps files; a .lock left by a crash is
deleted by hand) and run the same command again: finished replicas are
skipped and the missing one is run. The seeds are fixed, so a replica that
fails for a reason of its own fails again; the set then cannot be completed
and another one is made (another --root-seed or --runs).

A set's replicas are fixed once its first volume is: asking for more or
fewer --replicas afterwards is refused, because the mean volume, and with it
the box of the productions already run, would change. For more statistics
make another set with all the replicas wanted (another --runs directory, or
another --root-seed there); its box is its own.

Runs go to RUNS/<model>_N<n-beads>_k<kappa><kg's preparation suffix>
_<history>_T<temperature>_P<pressure>/rep<NNN>/ (--runs; numbers in %g
format). A replica directory holds the cell and the protocol's files as in
polyequil-kg, tables/ (the model's tabulated potentials), switchon.restart
and one directory T<temperature>/ per stage with log.stage.lammps,
traj.stage.lammpstrj, stage.restart, volume.txt and then
log.production.lammps, traj.lammpstrj, final.data, final.restart. set.json
records the options that change results (kg's and the history's, the model,
the timestep of the constant-pressure stages and the fraction of the hold
that is averaged); a later invocation with other options is refused.

Seeds: a replica's root seed is polyequil-kg's (the same replica starts from
the same cell for every model and history). Each stage and each production
takes its own Langevin seed from SeedSequence(root seed,
spawn_key=(STAGE_SPAWN_KEY, stage, 0 or 1)) (stage_seeds); a continuation
from a checkpoint takes a new one, as in polyequil-kg. seeds.json records
them under "stages", with each stage's schedule, volumes and strain, the
model's own record under "model", and under "provenance" the command line,
the versions and the SHA-256 of the files used: kg's by name, this
directory's as attractive/<file>, the model's as <model>/<file>. If a later
invocation continues the replica with other files or versions, that
provenance is appended to "later_provenance" with what it was first used for.

Interrupting and re-running: as polyequil-kg. Ctrl-C or SIGTERM stops the
child processes; a replica being worked on holds a .lock file; re-running the
same command continues. A finished stage or production is skipped; an
interrupted stage starts again from the restart file it began with, with the
same seed (it replaces the attempt); an interrupted production continues from
its newest checkpoint.

Choices that are ours: every time is required, none has a default
(--switch-time, --hold-time, --step-time, --cooling-rate: the models differ);
stepwise cooling has no production at T = 1; a quench must go to T < 1
(isothermal accepts any T > 0); the default --runs is kg's (kg_runs: the set
names start with the model, so they do not collide); the constant-pressure
timestep is passed to LAMMPS from here (DT_NPT), so times and steps agree.

From polyequil.kg.driver, which is not modified, this module imports the
public truncate_dump, the constants KG, FAST_UNTIL, MAX_SEED, SET_DEFAULTS and
SET_OPTIONS, and the private _Session, _build, _check_tools, _check_values,
_checkpoints, _default_jobs, _lammps, _parser, _provenance, _read_json and
_set_suffix. Its _check_set, _prepare, _resume and _simulate are written again
here, because they are tied to kg's option list, files and directory.

Usage (the model's command; polyequil-grest as the example, one line each):
    polyequil-grest --history isothermal --temperature 0.5 --switch-time 500
        --hold-time 5000
    polyequil-grest --history cooling --temperature 0.3 --cooling-rate 1e-5
        --switch-time 500 --hold-time 5000 --replicas 8
    polyequil-grest --history stepwise --temperature 0.4 --temperature-step 0.1
        --step-time 2000 --switch-time 500 --production-steps 500000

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
import signal
import sys
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np

# ----- local -----
from polyequil.attractive.history import (
    AVERAGE_FRACTION,
    HISTORIES,
    Stage,
    schedule,
    temperature_label,
    time_steps,
)
from polyequil.attractive.model import Model
from polyequil.attractive.volume import linear_strain, mean_volume, read_volume
from polyequil.errors import FormatError, ValidationError
from polyequil.kg._data import write_json
from polyequil.kg.driver import (
    FAST_UNTIL,
    KG,
    MAX_SEED,
    SET_DEFAULTS,
    SET_OPTIONS,
    _build,
    _check_tools,
    _check_values,
    _checkpoints,
    _default_jobs,
    _lammps,
    _parser,
    _provenance,
    _read_json,
    _Session,
    _set_suffix,
    truncate_dump,
)

# ============================================================
# CONSTANTS
# ============================================================

ATTRACTIVE = Path(__file__).resolve().parent  # this directory
LAMMPS_FILES = ("handover.in", "production.in", "stage.in", "nvt.in", "resume.in")
MODULES = ("driver.py", "history.py", "model.py", "volume.py")
DT_NPT = 0.005  # timestep of the constant-pressure stages, tau (LAMMPS dtnpt)
STAGE_SPAWN_KEY = 20261209  # marks the stage seeds among a root seed's streams
STAGE_SEED_SCHEME = (
    "numpy SeedSequence(root_seed, spawn_key=(20261209, stage, kind)), kind 0 "
    "stage and 1 production; first of 8 uint32 with (w mod 900000000) + 1 not "
    "used by the replica before"
)
# Options of the history: recorded in set.json after kg's and compared.
HISTORY_OPTIONS: tuple[str, ...] = ("history", "temperature", "pressure")
HISTORY_OPTIONS += ("switch_time", "hold_time", "cooling_rate", "temperature_step")
HISTORY_OPTIONS += ("step_time",)
TABLES = "tables"  # in a replica: the model's tabulated potentials
SWITCHED = ".switched"  # in a replica: the protocol and the switch-on are done
STAGE_DONE = ".stage_done"  # in a stage directory: the stage is done
STAGE_FILES = ("stage.restart", "volume.txt")  # what a stage leaves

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
            key = (STAGE_SPAWN_KEY, index, kind)
            words = np.random.SeedSequence(root_seed, spawn_key=key).generate_state(8)
            free = [s for s in (int(w) % MAX_SEED + 1 for w in words) if s not in used]
            assert free, "eight 32-bit words all collide with used seeds"
            used.add(free[0])
            pair.append(free[0])
        seeds.append((pair[0], pair[1]))
    return seeds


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
        jobs = a.jobs or _default_jobs()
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

# ----- options -----


def _attractive_parser(model: Model) -> argparse.ArgumentParser:
    """Return kg's command-line parser with the options of the history added."""
    ap = _parser()
    ap.prog = "polyequil-" + model.name.replace("_", "-")
    ap.description = f"Model: {model.name} ({model.citation}).\n{__doc__}"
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
    return ap


def _check_history(
    ap: argparse.ArgumentParser, a: argparse.Namespace
) -> tuple[list[Stage], int]:
    """Return the stages and the switch-on steps, or exit with a usage error."""
    if not math.isfinite(a.pressure):
        ap.error(f"--pressure must be a finite number, got {a.pressure}")
    try:
        switch_steps = time_steps(a.switch_time, DT_NPT, "switch_time")
        stages = schedule(
            a.history,
            temperature=a.temperature,
            timestep=DT_NPT,
            hold_time=a.hold_time,
            cooling_rate=a.cooling_rate,
            temperature_step=a.temperature_step,
            step_time=a.step_time,
        )
    except ValidationError as error:
        ap.error(str(error))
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
    recorded = _read_json(set_dir / "set.json")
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
    """Stop if the set's volume was fixed for other replicas than these."""
    record = _read_json(set_dir / "volumes.json")
    if record is None or record.get("replicas") == names:
        return
    raise SystemExit(
        f"{set_dir} has its volume fixed as the mean over "
        f"{len(record.get('replicas', []))} replicas "
        f"({', '.join(record.get('replicas', []))}); {len(names)} are asked for now. "
        "Another number of replicas would change the mean volume, and with it the "
        "box of the productions already run, so the set keeps its replicas. Use "
        "the same --replicas, or make another set with all the replicas wanted "
        "(another --runs directory, or another --root-seed there)."
    )


def _sets(run: _Run) -> list[_Set]:
    """Return the run sets of this invocation, recorded and checked."""
    a = run.session.a
    runs = a.runs.resolve()  # absolute: LAMMPS runs in the replica directories
    options = {name: getattr(a, name) for name in (*SET_OPTIONS, *HISTORY_OPTIONS)}
    options |= {"model": run.model.name, "timestep_npt": DT_NPT}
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
            tasks = _open_tasks(sets) if stage.production else []
            for task, finished in zip(tasks, pool.map(produce, tasks), strict=True):
                task[0].open = task[0].open and finished
        if run.session.stop.is_set():
            return
    for s in sets:
        if s.open:
            print(f"set complete: {s.directory}", flush=True)


# ----- the mean volume -----


def _fix_volume(s: _Set, stage: Stage) -> dict[str, Any] | None:
    """Record and return the set's volume after a stage, or None if it has none.

    None, with the reason on stderr, if a replica has not finished the stage
    (no average over the others), a volume file cannot be read, or the
    volumes differ from the ones the set's volume was fixed with.
    """
    name = stage.directory
    missing = [r.name for r, _ in s.replicas if not (r / name / STAGE_DONE).exists()]
    if missing:
        print(
            f"NO MEAN VOLUME: {s.directory} at {name}: {', '.join(missing)} did "
            "not finish the stage (failed, interrupted or held by another run; "
            "see above). No average is taken over the other replicas and the "
            "set stops here. Fix the cause and run the same command again.",
            file=sys.stderr, flush=True,
        )  # fmt: skip
        return None
    try:
        own = {r.name: read_volume(r / name / "volume.txt") for r, _ in s.replicas}
    except FormatError as error:
        print(f"NO MEAN VOLUME: {error}", file=sys.stderr, flush=True)
        return None
    mean = mean_volume([volume for volume, _, _ in own.values()])
    entry: dict[str, Any] = {"temperature": stage.t_stop, "mean_volume": mean}
    entry["n_replicas"] = len(own)
    entry["replicas"] = {
        replica: {"volume": volume, "density": density, "n_samples": n_samples,
                  "linear_strain": linear_strain(volume, mean)}
        for replica, (volume, density, n_samples) in own.items()
    }  # fmt: skip
    path = s.directory / "volumes.json"
    record = _read_json(path) or {"replicas": list(own), "stages": {}}
    if record["stages"].get(name, entry) != entry:
        print(
            f"NO MEAN VOLUME: {path} has other volumes at {name} than the "
            "replicas' volume.txt files: a stage was run again after the set's "
            "volume was fixed. Productions at the recorded volume would not "
            "match; restore the files or make another set.",
            file=sys.stderr, flush=True,
        )  # fmt: skip
        return None
    record["stages"][name] = entry
    write_json(path, record)
    print(f"mean volume of {s.directory} at {name}: {mean!r}", flush=True)
    return entry


# ----- one replica -----


def _attractive_provenance(run: _Run) -> dict[str, Any]:
    """Return kg's provenance with this directory's and the model's files."""
    model = run.model
    provenance = _provenance(run.session.a) | {"command_line": run.command_line}
    provenance |= {"model": model.name, "citation": model.citation}
    files = {f"attractive/{name}": ATTRACTIVE / name for name in LAMMPS_FILES + MODULES}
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
         "nprod", "checkpointevery", "fastuntil", "checkpoint", "resume")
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
    if marker.exists() and _read_json(seeds_path):
        return True
    marker.unlink(missing_ok=True)
    (replica / SWITCHED).unlink(missing_ok=True)
    if not _build(run.session, kappa, replica, r):
        return False
    seeds = json.loads(seeds_path.read_text())
    taken = (seeds["velocity_seed"], seeds["langevin_seed"])
    pairs = stage_seeds(seeds["root_seed"], len(run.stages), taken)
    seeds["model"] = _model_record(run, kappa, replica)
    seeds["stage_seed_scheme"] = STAGE_SEED_SCHEME
    seeds["stages"] = {
        stage.directory: {
            "index": index, "t_start": stage.t_start, "t_stop": stage.t_stop,
            "ramp_steps": stage.ramp_steps, "hold_steps": stage.hold_steps,
            "average_steps": stage.average_steps, "timestep": DT_NPT,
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
        "model": run.model.directory,
        "tables": up + TABLES,  # relative: a path with a space stays one word
        "ktheta": kappa,
        "press": run.session.a.pressure,
        "dtnpt": DT_NPT,
    }
    model_variables: dict[str, object] = seeds.get("model", {}).get("variables", {})
    return variables | model_variables


def _attractive_lammps(
    session: _Session, directory: Path, script: str, variables: dict[str, object]
) -> bool:
    """Run LAMMPS on a file of this directory in a stage directory."""
    command = [*session.a.lammps_command, "-in", str(ATTRACTIVE / script), "-nocite"]
    command += ["-screen", "none"]
    if script == "resume.in":  # keep the log of the first part
        command += ["-log", "log.resume.lammps"]
    for name, value in variables.items():
        command += ["-var", name, str(value)]
    return session.call(command, cwd=directory) == 0


def _switch_on(run: _Run, kappa: float, replica: Path) -> bool:
    """Run the replica's kg protocol, which ends with the switch-on."""
    marker = replica / SWITCHED
    if marker.exists():
        return True
    seeds = json.loads((replica / "seeds.json").read_text())
    _record_provenance(run, replica, "switch-on")
    variables = _variables(run, kappa, seeds, "") | {"switchsteps": run.switch_steps}
    variables |= {"vseed": seeds["velocity_seed"], "lseed": seeds["langevin_seed"]}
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

    The first stage is preceded by the preparation and the switch-on.
    """
    session, stage = run.session, run.stages[index]
    directory = replica / stage.directory
    if (directory / STAGE_DONE).exists():
        return True
    if not session.lock(replica):
        print(f"skip (locked by another run): {replica}", flush=True)
        return False
    try:
        ready = index > 0 or (
            _prepare(run, kappa, replica, r) and _switch_on(run, kappa, replica)
        )
        if ready:
            ready = _run_stage(run, kappa, replica, index)
        if ready:
            (directory / STAGE_DONE).touch()
            print(f"stage done: {directory}", flush=True)
        elif not session.stop.is_set():
            print(f"FAILED: {directory} (see log*.lammps there and in {replica})",
                  file=sys.stderr, flush=True)  # fmt: skip
        return ready
    finally:
        session.unlock(replica)


def _run_stage(run: _Run, kappa: float, replica: Path, index: int) -> bool:
    """Run stage.in for one stage of a replica; return whether it left its files."""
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
        "restartin": start,
        "restartout": STAGE_FILES[0],
        "volfile": STAGE_FILES[1],
        "tstart": stage.t_start,
        "tstop": stage.t_stop,
        "rampsteps": stage.ramp_steps,
        "holdsteps": stage.hold_steps,
        "avgsteps": stage.average_steps,
        "fastuntil": stage.dense_steps,
        "lseed": seeds["stages"][stage.directory]["stage_langevin_seed"],
    }
    ok = _attractive_lammps(run.session, directory, "stage.in", variables)
    return ok and all((directory / name).exists() for name in STAGE_FILES)


def _resume(
    run: _Run, replica: Path, stage: Stage, variables: dict[str, object]
) -> bool | None:
    """Continue a production from its newest readable checkpoint.

    As kg's _resume, in the stage's directory: True or False if LAMMPS ran,
    None if no checkpoint could be read, so the production must start again.
    """
    directory, seeds_path = replica / stage.directory, replica / "seeds.json"
    for step, path in _checkpoints(directory):
        seeds = json.loads(seeds_path.read_text())
        record = seeds["stages"][stage.directory]
        resumes = record.setdefault("resumes", [])
        # A new seed: the restart file does not keep the random-number state.
        entropy = [record["production_langevin_seed"], step, len(resumes)]
        lseed = int(np.random.SeedSequence(entropy).generate_state(1)[0]) % MAX_SEED + 1
        resumes.append({"from_step": step, "langevin_seed": lseed})
        write_json(seeds_path, seeds)
        truncate_dump(directory / "traj.lammpstrj", step)
        print(f"resuming {directory} from step {step}", flush=True)
        extra = {"checkpoint": path.name, "lseed": lseed}
        if _attractive_lammps(run.session, directory, "resume.in", variables | extra):
            return True
        if run.session.stop.is_set() or _checkpoints(directory)[0][0] > step:
            return False  # interrupted, or it failed after reading the checkpoint
        print(f"{path} could not be continued; trying an earlier one",
              file=sys.stderr, flush=True)  # fmt: skip
    return None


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
        }
        ok = _resume(run, replica, stage, variables)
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
