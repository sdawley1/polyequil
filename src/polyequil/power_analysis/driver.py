"""
Continue finished run sets densely, for the power analysis (WP7, WP9).

How long a window and how many replicas a diagnostic needs depends on how
fast it decorrelates (``docs/design.md`` section 6, WP9), and the fast
collective observables (S(k) at the smallest k, S_Q(0), the pressure)
decorrelate within a few tau, faster than a production stores frames. This
command makes the trajectories that resolve them. For every replica
(parent) of a run set made by polyequil-kg, polyequil-grest or
polyequil-hsu-kremer whose production is finished, it continues the
production from its final.restart in the same ensemble
(``conventions.POWER_ANALYSIS_STAGE``; power_analysis.in): the force field
and neighbour settings of the model's forcefield.in, fix nve and the
production's Langevin thermostat (temperature, damping time) with a new
seed, and the production's timestep. Nothing is perturbed. The step counter
is reset to 0 at the parent's last state, so frame 0 is that state and
every replica has the same time grid; the parent's step is logged and kept.
Frames hold positions and image flags (id mol type x y z ix iy iz), no
velocities.

The run set says how it was run, as for polyequil-chi, polyequil-kappa-t and
polyequil-artifacts: model, temperature, timestep, damping time and force
field come from its records (polyequil.melts.runset); --temperature picks a
temperature of a set with several; --dt and --ktheta may only confirm the
set's own (--ktheta is needed for replicas whose seeds.json records no
kappa). Replicas whose production is not finished are skipped and named. A
set is refused if a restart path contains white space, which LAMMPS cannot
take, or if a replica's seeds.json records no root_seed.

Times. --run-time (default 500 tau), --dump-every (default 0.5 tau) and
--thermo-every (default 1 tau) are in tau and must each be a whole number
of the set's timesteps (0.01 for Kremer-Grest, the history's --timestep
otherwise, e.g. 0.005), and the run a whole number of both intervals, so
that the last frame is the end of the run; anything else is refused before
anything is written. The sound period at the smallest wave number of a
5000-bead Kremer-Grest melt is about 3.5 tau, and the squared density mode
oscillates at half of it, 1.76 tau: 0.5 tau resolves the lowest shell of S(k); give
--dump-every 0.25 to resolve the next. 500 tau at 0.5 tau is 1001 frames,
about 275 MB of text dump and 120 MB of HDF5 for 5000 beads.

Output. Each run is in rep<NNN>/power_analysis/ (rep<NNN>/T<temperature>/
power_analysis/ for a set with a thermal history), beside the production it
continues: seeds.json (the Langevin seed, the parent's final.restart and its
SHA-256, the parent's root_seed), log.lammps, traj.lammpstrj (removed with
--delete-dump once the HDF5 is in place), <set>_rep<NNN>[_T<temperature>]
_power_analysis.h5, final.data and final.restart. The HDF5 keeps the
parent's root_seed, so a continuation and its parent are never taken for
independent replicas (TrajectoryEnsemble refuses them), and records the
parent's step and time (power_analysis_parent_step, _time). In OUT,
<set>/power_analysis (<set>/power_analysis/T<temperature> for a set with a
thermal history): options.json, the options of the first invocation,
written before any run, after which other options are refused;
power_analysis.json, the manifest (strict JSON, schema 1), written last:
the trajectories and logs in replica order (paths relative to the set), the
frame grid, every parent (replica, root_seed, Langevin seed, restart and its
SHA-256, step and time) and the kinetic temperature of the runs against the
production's (a difference beyond 2 %, RESPONSE_TEMPERATURE_TOLERANCE, is
printed and recorded). A run is finished when LAMMPS exited with status 0,
its log ends with LAMMPS's closing line and final.restart is written. A
re-run reuses a finished run only if its seeds.json records this parent
(SHA-256 of final.restart) and this seed, and refuses the set otherwise; it
writes the manifest again, and a failed run leaves none. One invocation at a
time may use OUT.

Seeds. A run's Langevin seed follows from --root-seed, a key of its own
(SEED_KEY) and the parent's replica number, and for a production of a
thermal history from the index of its stage (SEED_SCHEME): it is never the
seed of a polyequil-chi or polyequil-kappa-t run of the same replica.

Needs a LAMMPS executable with the MOLECULE package.

Usage::

    polyequil-power-analysis kg_runs/N50_k0.0_fjc --ktheta 0.0 --jobs 2
    polyequil-power-analysis kg_runs/N50_k1.5_fjc --dump-every 0.25 --delete-dump
    polyequil-power-analysis kg_runs/grest_N50_k1.5_fjc_stepwise_T0.6_P0
        --temperature 0.8
    polyequil-power-analysis --help

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import hashlib
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# ----- local -----
from polyequil._run import (
    SEED_STAGE,
    default_jobs,
    lammps_command,
    lammps_info,
    output_lock,
    read_json,
    record_options,
    response_seed,
    temperature_check,
    temperature_warning,
    write_json,
)
from polyequil.conventions import POWER_ANALYSIS_STAGE
from polyequil.errors import FormatError, PolyequilError, ValidationError
from polyequil.io.lammps import convert_lammps, read_log
from polyequil.melts import runset
from polyequil.trajectory import Trajectory

# ============================================================
# CONSTANTS
# ============================================================

HERE = Path(__file__).resolve().parent  # this directory: power_analysis.in
STAGE = "power_analysis"  # the run's folder in its production, and OUT's in the set
SUFFIX = "_power_analysis"  # ends the name of every trajectory (before .h5)
MANIFEST = "power_analysis.json"
MANIFEST_SCHEMA = 1
# Defaults, tau (module docstring)
RUN_TIME = 500.0
DUMP_EVERY = 0.5
THERMO_EVERY = 1.0
ROOT_SEED = 20261213  # not chi's 0, kappa-t's 20261209 or the artifacts' 20261212
# First element of every seed key, so that no key is one of polyequil-chi's
# (replica number, field index): replica numbers never reach it.
SEED_KEY = 20261213
SEED_SCHEME = (
    f"numpy SeedSequence(root_seed, spawn_key=({SEED_KEY}, replica number))"
    + SEED_STAGE
)
# A time is a whole number of steps if time / dt is this close to one,
# relatively (a decimal text read back as a float: 0.1 / 0.004).
STEP_TOLERANCE = 1e-9
# power_analysis.in prints it, with the parent's step, before the reset.
PARENT_MARK = "polyequil-power-analysis: parent step "
TIME_ORIGIN = "t = 0 at the end of the parent production (its last state is frame 0)"
LOG_TAIL = 500  # bytes of a log that hold LAMMPS's closing line
DUMP = "traj.lammpstrj"
# What a run writes after it starts: removed before it starts again, so that
# no file of an earlier attempt is taken for this one's.
RUN_OUTPUTS: tuple[str, ...] = (
    "log.lammps", DUMP, runset.FINAL_DATA, runset.RESTART, "seeds.json",
)  # fmt: skip
# The -var names the driver passes to power_analysis.in besides those of the
# model's force field (polyequil.melts.runset.forcefield_variables).
LAMMPS_VARIABLES: tuple[str, ...] = (
    "restart", "temp", "tdamp", "lseed", "dt", "nsteps", "dumpevery", "thermoevery",
)  # fmt: skip
# Options that change the runs: recorded in options.json and compared. The
# last two are the set's own, read from its records, not typed; so is dt.
RECORDED_OPTIONS: tuple[str, ...] = (
    "run_time", "dump_every", "thermo_every", "dt", "ktheta", "root_seed", "model",
    "temperature",
)  # fmt: skip

# ============================================================
# PUBLIC API
# ============================================================


def whole_steps(time: float, dt: float) -> int:
    """Return a time as a number of timesteps; refuse one between two steps.

    Parameters
    ----------
    time : float
        A duration, tau: positive and finite.
    dt : float
        The timestep, tau: positive and finite.

    Returns
    -------
    int
        ``round(time / dt)``, at least 1, when ``time / dt`` is within
        STEP_TOLERANCE of it, relatively: models with a switch-on run at
        other timesteps than Kremer-Grest's 0.01, so no interval may be
        written in steps.

    Raises
    ------
    ValidationError
        If ``dt`` or ``time`` is not positive and finite, ``time`` is
        shorter than one step, or it is not a whole number of steps.

    Examples
    --------
    >>> from polyequil.power_analysis.driver import whole_steps
    >>> whole_steps(0.5, 0.01), whole_steps(0.5, 0.005), whole_steps(0.1, 0.004)
    (50, 100, 25)
    """
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValidationError(f"the timestep must be positive and finite, got {dt}")
    if not (math.isfinite(time) and time > 0.0):
        raise ValidationError(f"a time must be positive and finite, got {time}")
    ratio = time / dt
    steps = round(ratio)
    if steps < 1:
        raise ValidationError(f"{time:g} tau is shorter than one step of {dt:g} tau")
    if abs(ratio - steps) > STEP_TOLERANCE * steps:
        raise ValidationError(
            f"{time:g} tau is not a whole number of steps of {dt:g} tau "
            f"({ratio:.6g} steps)"
        )
    return steps


def frame_steps(
    run_time: float, dump_every: float, thermo_every: float, dt: float
) -> dict[str, int]:
    """Return the step counts power_analysis.in takes.

    Parameters
    ----------
    run_time : float
        Length of the continuation, tau.
    dump_every : float
        Time between frames, tau.
    thermo_every : float
        Time between thermo lines, tau.
    dt : float
        The production's timestep, tau.

    Returns
    -------
    dict[str, int]
        ``nsteps``, ``dumpevery`` and ``thermoevery``, each
        :func:`whole_steps`; the frames are at steps 0, dumpevery, ...,
        nsteps, ``nsteps // dumpevery + 1`` of them.

    Raises
    ------
    ValidationError
        As :func:`whole_steps`, or if the run is not a whole number of
        either interval, so that the last frame or thermo line would miss
        its end (DEFECTS.md D-081, the same rule for the artifact runs).

    Examples
    --------
    >>> from polyequil.power_analysis.driver import frame_steps
    >>> frame_steps(500.0, 0.5, 1.0, 0.01)
    {'nsteps': 50000, 'dumpevery': 50, 'thermoevery': 100}
    """
    steps = {
        "nsteps": whole_steps(run_time, dt),
        "dumpevery": whole_steps(dump_every, dt),
        "thermoevery": whole_steps(thermo_every, dt),
    }
    for part in ("dumpevery", "thermoevery"):
        if steps["nsteps"] % steps[part]:
            raise ValidationError(
                f"the run needs nsteps = {steps['nsteps']} steps to be a whole "
                f"number of {part} = {steps[part]} steps (at dt = {dt:g})"
            )
    return steps


def langevin_seed(root_seed: int, replica: int, stage: int | None = None) -> int:
    """Return the Langevin seed of one continuation (SEED_SCHEME).

    Parameters
    ----------
    root_seed : int
        Root of the seeds (--root-seed), at least 0.
    replica : int
        The parent's replica number (the NNN of rep<NNN>).
    stage : int, optional
        Index of the production's stage in the thermal history, for a model
        with a switch-on; None (default) for Kremer-Grest.

    Returns
    -------
    int
        A seed LAMMPS accepts, in [1, MAX_SEED]
        (:func:`polyequil._run.response_seed` of ``(SEED_KEY, replica)``).

    Raises
    ------
    ValidationError
        If an argument is not an integer of at least 0.

    Examples
    --------
    >>> from polyequil.power_analysis.driver import langevin_seed
    >>> langevin_seed(0, 3) != langevin_seed(0, 4)
    True
    >>> 1 <= langevin_seed(20261213, 0, stage=1) <= 900_000_000
    True
    """
    return response_seed(root_seed, (SEED_KEY, replica), stage)


def run_directory(production: runset.Production) -> Path:
    """Return the directory of a production's continuation, beside the production.

    Examples
    --------
    >>> replica = Path("runs/N50_k1.5_fjc/rep003")
    >>> production = runset.Production(replica, 3, replica, "kg", 1.0, 0.01, 2.0, None)
    >>> run_directory(production).as_posix()
    'runs/N50_k1.5_fjc/rep003/power_analysis'
    """
    return production.directory / STAGE


def trajectory_name(production: runset.Production) -> str:
    """Return the file name of a continuation's HDF5, unique in its set.

    ``<set>_rep<NNN>_power_analysis.h5``, with ``_T<temperature>`` after the
    replica for a production of a thermal history.

    Examples
    --------
    >>> replica = Path("runs/grest_N50/rep003")
    >>> cold = runset.Production(replica, 3, replica / "T0.6", "grest", 0.6, 0.005,
    ...                          2.0, 1)
    >>> trajectory_name(cold)
    'grest_N50_rep003_T0.6_power_analysis.h5'
    """
    parts = production.directory.relative_to(production.replica).parts
    name = "_".join((production.replica.parent.name, production.replica.name, *parts))
    return f"{name}{SUFFIX}.h5"


def parent_step(log: Path) -> int:
    r"""Return the parent's step that power_analysis.in logged before its reset.

    Parameters
    ----------
    log : Path
        A continuation's log.lammps.

    Returns
    -------
    int
        The step of the parent production's last state.

    Raises
    ------
    FormatError
        If the log holds no line ``PARENT_MARK<step>``.
    OSError
        If the log cannot be read.

    Examples
    --------
    >>> import tempfile
    >>> from polyequil.power_analysis.driver import parent_step
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     log = Path(tmp) / "log.lammps"
    ...     _ = log.write_text("polyequil-power-analysis: parent step 2000\n")
    ...     parent_step(log)
    2000
    """
    pattern = re.compile(rf"^{re.escape(PARENT_MARK)}(\d+)\s*$", re.MULTILINE)
    found = pattern.search(log.read_text(errors="replace"))
    if found is None:
        raise FormatError(f"{log}: no line {PARENT_MARK!r}<step>: the parent step")
    return int(found.group(1))


def main(argv: Sequence[str] | None = None) -> None:
    """Continue every set's finished productions; write each set's manifest.

    A set that is refused, or whose files cannot be read or written, is
    reported on stderr and the others still run; the command then exits
    with status 1.
    """
    ap = _parser()
    a = ap.parse_args(argv)
    _check_values(ap, a)
    failed = False
    for set_dir in a.sets:
        try:
            _run_set(a, set_dir.resolve())
        except (PolyequilError, OSError) as exc:
            print(f"{set_dir}: {exc}", file=sys.stderr, flush=True)
            failed = True
    if failed:
        raise SystemExit(1)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser (the contract of polyequil-study's jobs)."""
    ap = argparse.ArgumentParser(
        prog="polyequil-power-analysis",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "sets", nargs="+", type=Path, metavar="SET",
        help="run-set directories of polyequil-kg, polyequil-grest or "
        "polyequil-hsu-kremer (holding rep*/)",
    )  # fmt: skip
    ap.add_argument(
        "--temperature", type=float, metavar="T",
        help="which of the set's temperatures; needed for a set with several",
    )  # fmt: skip
    for name, default, text in (
        ("run-time", RUN_TIME, "length of the continuation"),
        ("dump-every", DUMP_EVERY, "time between frames"),
        ("thermo-every", THERMO_EVERY, "time between thermo lines"),
    ):
        ap.add_argument(
            f"--{name}", type=float, default=default, metavar="TAU",
            help=f"{text}, tau; a whole number of timesteps (default: %(default)s)",
        )  # fmt: skip
    ap.add_argument("--dt", type=float, help="timestep; must be the set's")
    ap.add_argument(
        "--ktheta", type=float,
        help="bending stiffness; must be the set's (needed only for replicas "
        "whose seeds.json records no kappa)",
    )  # fmt: skip
    ap.add_argument(
        "--root-seed", type=int, default=ROOT_SEED,
        help="root of the Langevin seeds (default: %(default)s)",
    )  # fmt: skip
    ap.add_argument("--lammps", default="lmp", help="LAMMPS command (default: lmp)")
    ap.add_argument(
        "--jobs", type=int,
        help="simultaneous LAMMPS runs (default: one per available core)",
    )  # fmt: skip
    ap.add_argument(
        "--delete-dump", action="store_true",
        help=f"delete each run's text dump ({DUMP}) once its HDF5 is written",
    )  # fmt: skip
    return ap


def _check_values(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Exit with a usage error on a bad option or a missing LAMMPS."""
    for name in ("run_time", "dump_every", "thermo_every", "dt"):
        value = getattr(a, name)
        if value is not None and not (math.isfinite(value) and value > 0.0):
            ap.error(f"--{name.replace('_', '-')} must be positive, got {value}")
    if a.ktheta is not None and not math.isfinite(a.ktheta):
        ap.error(f"--ktheta must be finite, got {a.ktheta}")
    if a.root_seed < 0:
        ap.error(f"--root-seed must be >= 0, got {a.root_seed}")
    if a.jobs is not None and a.jobs < 1:
        ap.error(f"--jobs must be >= 1, got {a.jobs}")
    command = shlex.split(a.lammps)
    if not command or shutil.which(command[0]) is None:
        ap.error(f"LAMMPS not found: {a.lammps!r} (set --lammps)")
    _, words = lammps_info(command)
    if words and "MOLECULE" not in words:  # no package list: not checked
        ap.error(f"{a.lammps!r} lacks the LAMMPS package MOLECULE")


def _plan(a: argparse.Namespace, set_dir: Path) -> dict[str, Any]:
    """Return what to run for one set; refuse what cannot run; write nothing."""
    found = runset.productions(set_dir, a.temperature)
    if not found:
        raise ValidationError(
            f"no finished production ({runset.RESTART}) in {set_dir}; "
            f"{runset.unfinished_note(set_dir, a.temperature) or 'no replica'}"
        )
    first = found[0]
    timestep = runset.timestep(found, a.dt)
    ktheta = runset.kappa(found, a.ktheta)
    try:
        steps = frame_steps(a.run_time, a.dump_every, a.thermo_every, timestep)
    except ValidationError as exc:
        raise ValidationError(
            f"--run-time {a.run_time:g}, --dump-every {a.dump_every:g}, "
            f"--thermo-every {a.thermo_every:g}: {exc}"
        ) from None
    restarts = [runset.lammps_path(p.directory / runset.RESTART) for p in found]
    options = {
        "run_time": a.run_time, "dump_every": a.dump_every,
        "thermo_every": a.thermo_every, "dt": timestep, "ktheta": ktheta,
        "root_seed": a.root_seed, "model": first.model,
        "temperature": first.temperature,
    }  # fmt: skip
    assert tuple(options) == RECORDED_OPTIONS, "one value per recorded option"
    return {
        "set": set_dir,
        "out": runset.output_directory(set_dir / STAGE, first).resolve(),
        "productions": found,
        "forcefield": [
            runset.forcefield_variables(p, ktheta, LAMMPS_VARIABLES) for p in found
        ],
        "restarts": restarts,
        "sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in restarts],
        "root_seeds": [_root_seed(p) for p in found],
        "steps": steps,
        "options": options,
        "unfinished": runset.unfinished_note(set_dir, a.temperature),
    }


def _root_seed(production: runset.Production) -> int:
    """Return the replica's root_seed; refuse a production that cannot be converted.

    The trajectory keeps it, and is converted with the production's
    final.data as its topology.
    """
    path = production.replica / "seeds.json"
    seed = (read_json(path) or {}).get("root_seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValidationError(
            f"{path}: no root_seed (an integer >= 0), which the continuation's "
            f"trajectory must keep; got {seed!r}"
        )
    if not (production.directory / runset.FINAL_DATA).is_file():
        raise ValidationError(f"{production.directory / runset.FINAL_DATA} is missing")
    return seed


def _run_set(a: argparse.Namespace, set_dir: Path) -> None:
    """Plan, lock, record the options, run, convert, write the manifest."""
    plan = _plan(a, set_dir)
    out = plan["out"]
    if plan["unfinished"]:
        print(plan["unfinished"], flush=True)
    with output_lock(out):
        record_options(out / "options.json", plan["options"])
        (out / MANIFEST).unlink(missing_ok=True)
        todo = _start_runs(a, plan)
        print(
            f"{set_dir}: {len(plan['productions'])} productions, {len(todo)} runs "
            f"to do, {plan['steps']['nsteps']} steps each",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=a.jobs or default_jobs()) as pool:
            done = list(pool.map(_execute, todo))
        failed = [str(run) for (run, _), ok in zip(todo, done, strict=True) if not ok]
        if failed:
            raise ValidationError(
                f"{len(failed)} runs failed; see their log.lammps:\n  "
                + "\n  ".join(failed)
            )
        record = _manifest(plan, a.delete_dump)
        write_json(out / MANIFEST, record, strict=True)
    _print_report(set_dir, record)


def _start_runs(
    a: argparse.Namespace, plan: dict[str, Any]
) -> list[tuple[Path, list[str]]]:
    """Write the seeds.json of every unfinished run; return their commands.

    A finished run is kept only if its seeds.json records this parent
    (SHA-256 of final.restart) and seed; otherwise the set is refused,
    naming every such run, before anything is written.
    """
    starts, foreign = [], []
    for i, production in enumerate(plan["productions"]):
        run = run_directory(production)
        seed = langevin_seed(a.root_seed, production.number, production.stage)
        if not _finished(run):
            starts.append((i, run, seed))
            continue
        expected = {"restart_sha256": plan["sha256"][i], "langevin_seed": seed}
        mismatch = _reuse_mismatch(run, expected)
        if mismatch:
            foreign.append(f"{run}: (recorded, planned) {mismatch}")
    if foreign:
        raise ValidationError(
            "finished runs were not made from this production with this seed (a "
            "production redone, or another --root-seed?); remove them:\n  "
            + "\n  ".join(foreign)
        )
    todo = []
    for i, run, seed in starts:
        production = plan["productions"][i]
        run.mkdir(parents=True, exist_ok=True)
        for name in RUN_OUTPUTS:  # nothing of an earlier attempt is this one's
            (run / name).unlink(missing_ok=True)
        write_json(
            run / "seeds.json",
            {
                "langevin_seed": seed, "seed_scheme": SEED_SCHEME,
                "root_seed": a.root_seed, "replica": production.replica.name,
                "restart": str(plan["restarts"][i]),
                "restart_sha256": plan["sha256"][i],
                "parent_root_seed": plan["root_seeds"][i],
            },
        )  # fmt: skip
        values = {
            "restart": plan["restarts"][i], "temp": repr(production.temperature),
            "tdamp": repr(production.damping), "lseed": seed,
            "dt": repr(plan["options"]["dt"]), **plan["steps"],
        }  # fmt: skip
        assert tuple(values) == LAMMPS_VARIABLES, "one value per variable"
        command = lammps_command(
            a.lammps, HERE / "power_analysis.in", values | plan["forcefield"][i]
        )
        todo.append((run, command))
    return todo


def _finished(run: Path) -> bool:
    """Return whether LAMMPS finished a run: final.restart and a closed log."""
    log, restart = run / "log.lammps", run / runset.RESTART
    if not (log.is_file() and restart.is_file() and restart.stat().st_size > 0):
        return False
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - LOG_TAIL))
        return b"Total wall time" in stream.read()


def _reuse_mismatch(run: Path, expected: Mapping[str, object]) -> dict[str, Any]:
    """Return the fields of a run's seeds.json that differ, (recorded, expected)."""
    recorded = read_json(run / "seeds.json") or {}
    return {
        key: (recorded.get(key), value)
        for key, value in expected.items()
        if recorded.get(key) != value
    }


def _execute(task: tuple[Path, list[str]]) -> bool:
    """Run one LAMMPS command in its directory; return whether it finished."""
    run, command = task
    try:
        status = subprocess.run(command, cwd=run, check=False).returncode
    except OSError as exc:
        print(f"{run}: cannot start LAMMPS: {exc}", file=sys.stderr, flush=True)
        return False
    if status != 0:
        print(f"{run}: LAMMPS exited with status {status}", file=sys.stderr, flush=True)
    return status == 0 and _finished(run)


def _convert(
    plan: dict[str, Any], i: int, step: int, delete_dump: bool
) -> tuple[Path, int]:
    """Write run i's HDF5 once, keeping the parent's root_seed and step.

    Returns the file and its number of frames. With ``delete_dump`` the
    text dump is removed once the HDF5 is in place, never before.
    """
    production, options = plan["productions"][i], plan["options"]
    run = run_directory(production)
    target = run / trajectory_name(production)
    if not target.exists():
        temporary = target.with_name(target.name + ".tmp")
        attrs = {
            "root_seed": plan["root_seeds"][i],
            "replica_index": production.number,
            "model": production.model,
            "temperature": production.temperature,
            "k_theta": options["ktheta"],
            "time_origin": TIME_ORIGIN,
            "power_analysis_seed": langevin_seed(
                options["root_seed"], production.number, production.stage
            ),
            "power_analysis_parent": str(plan["restarts"][i]),
            "power_analysis_parent_step": step,
            "power_analysis_parent_time": step * options["dt"],
        }
        convert_lammps(
            production.directory / runset.FINAL_DATA, run / DUMP, temporary,
            log=run / "log.lammps", dt=options["dt"], attrs=attrs, overwrite=True,
        )  # fmt: skip
        os.replace(temporary, target)
    if delete_dump:
        (run / DUMP).unlink(missing_ok=True)
    return target, len(Trajectory(target))


def _manifest(plan: dict[str, Any], delete_dump: bool) -> dict[str, Any]:
    """Return power_analysis.json for a set whose runs are all finished.

    Refuses the set if a trajectory does not hold the planned frames.
    """
    options, steps, set_dir = plan["options"], plan["steps"], plan["set"]
    count = steps["nsteps"] // steps["dumpevery"] + 1
    trajectories, logs, parents, temperatures = [], [], [], []
    for i, production in enumerate(plan["productions"]):
        log = run_directory(production) / "log.lammps"
        step = parent_step(log)
        path, frames = _convert(plan, i, step, delete_dump)
        if frames != count:
            raise FormatError(f"{path}: {frames} frames, planned {count}")
        trajectories.append(path.relative_to(set_dir).as_posix())
        logs.append(log.relative_to(set_dir).as_posix())
        temperatures.append(float(read_log(log)["temp"].mean()))
        parents.append(
            {
                "replica": production.replica.name,
                "root_seed": plan["root_seeds"][i],
                "langevin_seed": langevin_seed(
                    options["root_seed"], production.number, production.stage
                ),
                "restart": str(plan["restarts"][i]),
                "restart_sha256": plan["sha256"][i],
                "step": step,
                "time": step * options["dt"],
            }
        )
    return {
        "schema": MANIFEST_SCHEMA,
        "set": str(set_dir),
        "model": options["model"],
        "temperature": options["temperature"],
        "timestep": options["dt"],
        "replicas": [p.replica.name for p in plan["productions"]],
        "trajectories": trajectories,
        "logs": logs,
        "frames": {
            "count": count,
            "every": options["dump_every"],
            "first": 0.0,
            "last": options["run_time"],
        },
        "parents": parents,
        "temperature_check": temperature_check(temperatures, options["temperature"]),
        "options": options,
        "conventions": {"stage": POWER_ANALYSIS_STAGE, "seed_scheme": SEED_SCHEME},
    }


def _print_report(set_dir: Path, record: dict[str, Any]) -> None:
    """Print what was written for one set and the temperature check."""
    frames, check = record["frames"], record["temperature_check"]
    print(
        f"{set_dir}: wrote {MANIFEST}: {len(record['trajectories'])} trajectories "
        f"of {frames['count']} frames, every {frames['every']:g} tau; kinetic "
        f"temperature {check['mean']:.4f} (production {check['production']:g})",
        flush=True,
    )
    warning = temperature_warning(check)
    if warning:
        print(f"  {warning}", flush=True)


if __name__ == "__main__":
    main()
