"""
Continue finished run sets densely, for the power analysis (WP7, WP9).

How long a window and how many replicas a diagnostic needs depends on how
fast it decorrelates (``docs/design.md`` section 6, WP9), and the fast
collective observables (S(k) at the smallest k, S_Q(0)) decorrelate within
about a tau, faster than a production stores frames. This command makes the
trajectories that measure them. The pressure decorrelates within 0.05 tau:
thermo lines every 1 tau give its statistical inefficiency at that spacing,
not the shape of its decay, and the frames hold no velocities to recompute
it. For every replica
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
anything is written. Measured on a 5000-bead Kremer-Grest melt (one
replica, 100 tau at 0.1 tau): S(k) at the smallest k decorrelates
monotonically in about 0.5-0.7 tau (its autocorrelation is 0.48 at 0.5 tau
and 0.07 at 1 tau; integrated time 0.68 tau), the higher shells faster. So
0.5 tau, the default, measures its statistical inefficiency, which is what
the power analysis needs, but not the shape of the decay, which needs
0.25 tau or finer; at 1 tau nothing is resolved. 500 tau at 0.5 tau is
1001 frames, about 290 MB of text dump and 110 MB of HDF5 for 5000 beads;
chain-scale quantities (R_g, Q) decorrelate over hundreds of tau and need
the productions, not this window.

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
replicas left out, the frame grid, every parent (replica, root_seed,
Langevin seed, restart and its SHA-256, step and time, parent check) and
the kinetic temperature of the runs against the production's (a difference
beyond 2 %, RESPONSE_TEMPERATURE_TOLERANCE, is printed and recorded).

Checks. Step 0 of each continuation must repeat the last thermo line of its
parent's log.production.lammps, the state final.restart holds: the step,
and the potential, bond and angle energies and the diagonal of the
pressure tensor to STATE_TOLERANCE (LAMMPS prints 8 digits). A wrong
--ktheta, or another force field, shows there (the scalar pressure does
not move with the angle term), and the set is refused. A parent without
that log is recorded as not checked and printed. A run is finished when
LAMMPS exited with status 0 (recorded in its seeds.json), its log ends with
LAMMPS's closing line and final.restart is written; each run is converted
by its worker as soon as it ends, the frames counted before the HDF5 takes
its name, and its dump deleted (with --delete-dump) only then. A re-run
reuses a finished run only if its seeds.json records this parent (SHA-256
of final.restart), this seed, this timestep and these step counts, and its
HDF5 this seed and parent; otherwise the set is refused, naming the run
directories to remove. Other options are refused, naming options.json and
the runs to remove. A re-run writes the manifest again, and a failed run
leaves none. One invocation at a time may use OUT.

Seeds. A run's Langevin seed follows from --root-seed, a key of its own
(SEED_KEY) and the parent's replica number, and for a production of a
thermal history from the index of its stage (SEED_SCHEME): its key is never
that of a polyequil-chi or polyequil-kappa-t run, so its random stream is
independent of theirs.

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
from functools import partial
from pathlib import Path
from typing import Any

# ----- third party -----
import h5py
import numpy as np

# ----- local -----
from polyequil._run import (
    SEED_STAGE,
    add_verbose_argument,
    configure_logging,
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
from polyequil.conventions import POWER_ANALYSIS_STAGE, POWER_ANALYSIS_TIME_ORIGIN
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
# polyequil-power-analyse's report beside the manifest; removed with it when
# the stage reruns, since it describes the continuations it replaces (D-168)
POWER = "power.json"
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
# Thermo columns of step 0 that must repeat the parent's last line, and how
# closely (relatively, of the larger value, with a floor of 1).
STATE_COLUMNS: tuple[str, ...] = ("poteng", "e_bond", "e_angle", "pxx", "pyy", "pzz")
STATE_TOLERANCE = 1e-6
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


def run_thermo(log: Path) -> dict[str, Any]:
    r"""Return what a continuation's log says of its start and its temperature.

    Parameters
    ----------
    log : Path
        A continuation's log.lammps (its last thermo block is read).

    Returns
    -------
    dict[str, Any]
        ``start``: the values of STATE_COLUMNS on the first line, which is
        step 0, the parent's last state; ``temperature``: the mean kinetic
        temperature over the run, epsilon / k_B.

    Raises
    ------
    FormatError
        If the log has no thermo block, lacks ``step``, ``temp`` or a column
        of STATE_COLUMNS, or its first line is not step 0.
    OSError
        If the log cannot be read.

    Examples
    --------
    >>> import tempfile
    >>> from polyequil.power_analysis.driver import run_thermo
    >>> rows = ["Step Temp PotEng E_bond E_angle Pxx Pyy Pzz",
    ...         "0 1.0 2 1 0.5 4 4 4", "10 1.2 2 1 0.5 4 4 4", "Loop time of 1"]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     log = Path(tmp) / "log.lammps"
    ...     _ = log.write_text("\n".join(rows))
    ...     thermo = run_thermo(log)
    >>> thermo["start"]["e_angle"], round(thermo["temperature"], 12)
    (0.5, 1.1)
    """
    thermo = read_log(log)
    missing = [c for c in ("step", "temp", *STATE_COLUMNS) if c not in thermo]
    if missing:
        raise FormatError(f"{log}: no thermo column {', '.join(missing)}")
    if thermo["step"][0] != 0:
        raise FormatError(f"{log}: the first thermo line is step {thermo['step'][0]}")
    return {
        "start": {c: float(thermo[c][0]) for c in STATE_COLUMNS},
        "temperature": float(np.mean(thermo["temp"])),
    }


def state_mismatch(
    parent: Mapping[str, float],
    start: Mapping[str, float],
    tolerance: float = STATE_TOLERANCE,
) -> list[str]:
    """Return the columns in which a continuation does not start as its parent ended.

    Parameters
    ----------
    parent : Mapping[str, float]
        The last thermo line of the parent's production, by column.
    start : Mapping[str, float]
        The continuation's line of step 0, with every column of ``parent``.
    tolerance : float, optional
        Largest relative difference, of the larger absolute value with a
        floor of 1 (default STATE_TOLERANCE: LAMMPS prints 8 digits).

    Returns
    -------
    list[str]
        The columns of ``parent`` that differ by more, in its order; empty
        when the continuation starts from the parent's state with its force
        field. A wrong ``ktheta`` changes E_angle, the potential energy and
        the diagonal of the pressure tensor, not the scalar pressure.

    Raises
    ------
    ValidationError
        If ``start`` lacks a column of ``parent`` or a value is not finite.

    Examples
    --------
    >>> from polyequil.power_analysis.driver import state_mismatch
    >>> parent = {"poteng": 21.505859, "e_angle": 0.73832}
    >>> state_mismatch(parent, {"poteng": 21.505859, "e_angle": 0.73832})
    []
    >>> state_mismatch(parent, {"poteng": 20.767538, "e_angle": 0.0})
    ['poteng', 'e_angle']
    """
    differ = []
    for column, value in parent.items():
        if column not in start:
            raise ValidationError(f"no value of {column!r} at the start")
        other = start[column]
        if not (math.isfinite(value) and math.isfinite(other)):
            raise ValidationError(f"{column}: not finite: {value}, {other}")
        if abs(value - other) > tolerance * max(abs(value), abs(other), 1.0):
            differ.append(column)
    return differ


def main(argv: Sequence[str] | None = None) -> None:
    """Continue every set's finished productions; write each set's manifest.

    A set that is refused, or whose files cannot be read or written, is
    reported on stderr and the others still run; the command then exits
    with status 1.
    """
    ap = _parser()
    a = ap.parse_args(argv)
    configure_logging(a.verbose)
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
    """Return the command-line parser (a contract: job scripts write these options)."""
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
    add_verbose_argument(ap)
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
    a.lammps = _absolute_command(a.lammps)  # the runs start in their own directory
    _, words = lammps_info(shlex.split(a.lammps))
    if words and "MOLECULE" not in words:  # no package list: not checked
        ap.error(f"{a.lammps!r} lacks the LAMMPS package MOLECULE")


def _absolute_command(lammps: str) -> str:
    """Return a LAMMPS command whose program, if it has a directory part, is absolute.

    A bare name is left to PATH, as a shell would (D-107).
    """
    words = shlex.split(lammps)
    found = shutil.which(words[0])
    if os.sep in words[0] and found is not None:
        words[0] = str(Path(found).resolve())
    return shlex.join(words)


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

    def tau(name: str) -> float:  # the time a run makes: whole steps (D-108)
        return float(f"{steps[name] * timestep:.12g}")

    options = {
        "run_time": tau("nsteps"), "dump_every": tau("dumpevery"),
        "thermo_every": tau("thermoevery"), "dt": timestep, "ktheta": ktheta,
        "root_seed": a.root_seed, "model": first.model,
        "temperature": first.temperature,
    }  # fmt: skip
    assert tuple(options) == RECORDED_OPTIONS, "one value per recorded option"
    names = {p.replica.name for p in found}
    return {
        "set": set_dir,
        "out": runset.output_directory(set_dir / STAGE, first).resolve(),
        "runs": Path("rep*") / run_directory(first).relative_to(first.replica),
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
        "left_out": sorted(
            d.name for d in set_dir.iterdir()
            if d.is_dir() and re.fullmatch(r"rep\d+", d.name) and d.name not in names
        ),
    }  # fmt: skip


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
    """Plan, lock, record the options, run and convert, write the manifest."""
    plan = _plan(a, set_dir)
    out = plan["out"]
    if plan["unfinished"]:
        print(plan["unfinished"], flush=True)
    with output_lock(out):
        _record_options(plan)
        for stale in (MANIFEST, POWER):
            (out / stale).unlink(missing_ok=True)
        todo = _start_runs(a, plan)
        print(
            f"{set_dir}: {len(plan['productions'])} productions, {len(todo)} runs "
            f"to do, {plan['steps']['nsteps']} steps each",
            flush=True,
        )
        work = partial(_execute, plan, a.delete_dump)
        with ThreadPoolExecutor(max_workers=a.jobs or default_jobs()) as pool:
            done = list(pool.map(work, todo))
        failed = [str(t[1]) for t, ok in zip(todo, done, strict=True) if not ok]
        if failed:
            raise ValidationError(
                f"{len(failed)} runs failed; see their log.lammps:\n  "
                + "\n  ".join(failed)
            )
        record = _manifest(plan, a.delete_dump)
        write_json(out / MANIFEST, record, strict=True)
    _print_report(set_dir, record)


def _record_options(plan: dict[str, Any]) -> None:
    """Record the options, or refuse others, naming what to remove to change them."""
    path = plan["out"] / "options.json"
    try:
        record_options(path, plan["options"])
    except ValidationError as exc:
        text = str(exc).removesuffix("; use another --out")
        raise ValidationError(
            f"{text}. To run with other options, remove {path} and the runs, "
            f"{plan['set'] / plan['runs']}"
        ) from None


def _expected(plan: dict[str, Any], i: int) -> dict[str, Any]:
    """Return what run i's seeds.json must record to be reused (D-108)."""
    production = plan["productions"][i]
    seed = langevin_seed(plan["options"]["root_seed"], production.number,
                         production.stage)  # fmt: skip
    return {"restart_sha256": plan["sha256"][i], "langevin_seed": seed,
            "dt": plan["options"]["dt"], **plan["steps"]}  # fmt: skip


def _attributes(plan: dict[str, Any], i: int) -> dict[str, Any]:
    """Return the attributes of run i's HDF5 that tell it from another run's."""
    expected = _expected(plan, i)
    return {"power_analysis_seed": expected["langevin_seed"],
            "power_analysis_restart_sha256": expected["restart_sha256"],
            "dt": expected["dt"]}  # fmt: skip


def _start_runs(
    a: argparse.Namespace, plan: dict[str, Any]
) -> list[tuple[int, Path, list[str]]]:
    """Write the seeds.json of every unfinished run; return their commands.

    A finished run is kept only if its seeds.json records this parent
    (SHA-256 of final.restart), seed and step counts, and its HDF5, if
    there is one, this seed and parent; otherwise the set is refused,
    naming every such run, before anything is written.
    """
    starts, foreign = [], []
    for i, production in enumerate(plan["productions"]):
        run = run_directory(production)
        if not _finished(run):
            starts.append(i)
            continue
        mismatch = _reuse_mismatch(run, _expected(plan, i))
        trajectory = run / trajectory_name(production)
        if trajectory.exists():
            mismatch |= _trajectory_mismatch(trajectory, _attributes(plan, i))
        if mismatch:
            foreign.append(f"{run}: (recorded, planned) {mismatch}")
    if foreign:
        raise ValidationError(
            "finished runs were not made from this production with this seed and "
            "these times (a production redone, or other options?); remove these "
            "run directories to run them again:\n  " + "\n  ".join(foreign)
        )
    todo = []
    for i in starts:
        production, run = plan["productions"][i], run_directory(plan["productions"][i])
        run.mkdir(parents=True, exist_ok=True)
        name = trajectory_name(production)
        for stale in (*RUN_OUTPUTS, name, name + ".tmp"):  # D-109
            (run / stale).unlink(missing_ok=True)
        expected = _expected(plan, i)
        write_json(run / "seeds.json", expected | {
            "seed_scheme": SEED_SCHEME, "root_seed": a.root_seed,
            "replica": production.replica.name, "restart": str(plan["restarts"][i]),
            "parent_root_seed": plan["root_seeds"][i],
        })  # fmt: skip
        values = {
            "restart": plan["restarts"][i], "temp": repr(production.temperature),
            "tdamp": repr(production.damping), "lseed": expected["langevin_seed"],
            "dt": repr(plan["options"]["dt"]), **plan["steps"],
        }  # fmt: skip
        assert tuple(values) == LAMMPS_VARIABLES, "one value per variable"
        command = lammps_command(
            a.lammps, HERE / "power_analysis.in", values | plan["forcefield"][i]
        )
        todo.append((i, run, command))
    return todo


def _finished(run: Path) -> bool:
    """Return whether LAMMPS finished a run.

    final.restart is written, the log ends with LAMMPS's closing line, and
    seeds.json records exit status 0 (D-112).
    """
    log, restart = run / "log.lammps", run / runset.RESTART
    if not (log.is_file() and restart.is_file() and restart.stat().st_size > 0):
        return False
    if (read_json(run / "seeds.json") or {}).get("exit_status") != 0:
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


def _trajectory_mismatch(path: Path, expected: Mapping[str, object]) -> dict[str, Any]:
    """Return the root attributes of an HDF5 that differ, (stored, expected)."""
    with h5py.File(path, "r") as h5:
        stored = {key: h5.attrs.get(key) for key in expected}
    stored = {k: v.item() if hasattr(v, "item") else v for k, v in stored.items()}
    return {
        key: (stored[key], value)
        for key, value in expected.items()
        if stored[key] != value
    }


def _execute(
    plan: dict[str, Any], delete_dump: bool, task: tuple[int, Path, list[str]]
) -> bool:
    """Run one LAMMPS command in its directory, then convert its dump.

    Returns whether both succeeded. The exit status is recorded in the
    run's seeds.json, which :func:`_finished` reads.
    """
    i, run, command = task
    try:
        status = subprocess.run(command, cwd=run, check=False).returncode
    except OSError as exc:
        print(f"{run}: cannot start LAMMPS: {exc}", file=sys.stderr, flush=True)
        return False
    write_json(run / "seeds.json", (read_json(run / "seeds.json") or {})
               | {"exit_status": status})  # fmt: skip
    if status != 0:
        print(f"{run}: LAMMPS exited with status {status}", file=sys.stderr, flush=True)
    if not (status == 0 and _finished(run)):
        return False
    try:
        _convert(plan, i, delete_dump)
    except (PolyequilError, OSError) as exc:
        print(f"{run}: {exc}", file=sys.stderr, flush=True)
        return False
    return True


def _convert(plan: dict[str, Any], i: int, delete_dump: bool) -> Path:
    """Write run i's HDF5 once, keeping the parent's root_seed and step.

    An HDF5 already there must be this run's. The frames are counted
    before the file takes its name, and the dump is deleted (with
    ``delete_dump``) only after. Every error names the remedy.
    """
    production = plan["productions"][i]
    run = run_directory(production)
    target = run / trajectory_name(production)
    remedy = f"; remove {run} to run it again"
    steps = plan["steps"]
    count = steps["nsteps"] // steps["dumpevery"] + 1
    try:
        if target.exists():
            mismatch = _trajectory_mismatch(target, _attributes(plan, i))
            if mismatch:
                raise ValidationError(f"{target}: (stored, planned) {mismatch}")
        else:
            _write_trajectory(plan, i, target, count)
        frames = len(Trajectory(target))
        if frames != count:
            raise FormatError(f"{target}: {frames} frames, planned {count}")
    except FormatError as exc:
        raise FormatError(f"{exc}{remedy}") from None
    except ValidationError as exc:
        raise ValidationError(f"{exc}{remedy}") from None
    if delete_dump:
        (run / DUMP).unlink(missing_ok=True)
    return target


def _write_trajectory(plan: dict[str, Any], i: int, target: Path, count: int) -> None:
    """Convert run i's dump to target through a .tmp, removed whatever happens."""
    production, options = plan["productions"][i], plan["options"]
    run = target.parent
    step = parent_step(run / "log.lammps")
    temporary = target.with_name(target.name + ".tmp")
    attrs = {
        "root_seed": plan["root_seeds"][i],
        "replica_index": production.number,
        "model": production.model,
        "temperature": production.temperature,
        "k_theta": options["ktheta"],
        "time_origin": POWER_ANALYSIS_TIME_ORIGIN,
        "power_analysis_parent": str(plan["restarts"][i]),
        "power_analysis_parent_step": step,
        "power_analysis_parent_time": step * options["dt"],
    } | _attributes(plan, i)
    try:
        convert_lammps(
            production.directory / runset.FINAL_DATA, run / DUMP, temporary,
            log=run / "log.lammps", dt=options["dt"], attrs=attrs, overwrite=True,
        )  # fmt: skip
        frames = len(Trajectory(temporary))
        if frames != count:
            raise FormatError(f"{run / DUMP}: {frames} frames, planned {count}")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _parent_check(production: runset.Production, log: Path) -> dict[str, Any]:
    """Return step 0 of a continuation against its parent's last thermo line (D-111).

    ``within_tolerance`` is None if the parent's production log is missing.
    """
    parent_log = production.directory / runset.PRODUCTION_LOG
    step = parent_step(log)
    start = run_thermo(log)["start"]
    if not parent_log.is_file():
        return {"log": None, "step": [None, step], "values": None,
                "differ": [], "within_tolerance": None}  # fmt: skip
    thermo = read_log(parent_log)
    missing = [c for c in ("step", *STATE_COLUMNS) if c not in thermo]
    if missing:
        raise FormatError(f"{parent_log}: no thermo column {', '.join(missing)}")
    parent = {c: float(thermo[c][-1]) for c in STATE_COLUMNS}
    differ = state_mismatch(parent, start)
    last = int(thermo["step"][-1])
    if last != step:
        differ.append("step")
    return {
        "log": parent_log.relative_to(production.replica.parent).as_posix(),
        "step": [last, step],
        "values": {c: [parent[c], start[c]] for c in STATE_COLUMNS},
        "differ": differ,
        "within_tolerance": not differ,
    }


def _manifest(plan: dict[str, Any], delete_dump: bool) -> dict[str, Any]:
    """Return power_analysis.json for a set whose runs are all finished.

    Converts what is not yet converted. Refuses the set if a continuation
    does not start from its parent's last state (D-111).
    """
    options, set_dir = plan["options"], plan["set"]
    trajectories, logs, parents, temperatures, off = [], [], [], [], []
    for i, production in enumerate(plan["productions"]):
        run = run_directory(production)
        log = run / "log.lammps"
        path = _convert(plan, i, delete_dump)
        check = _parent_check(production, log)
        if check["differ"]:
            off.append(f"{run}: {_differences(check)}")
        trajectories.append(path.relative_to(set_dir).as_posix())
        logs.append(log.relative_to(set_dir).as_posix())
        temperatures.append(run_thermo(log)["temperature"])
        step = check["step"][1]
        expected = _expected(plan, i)
        parents.append({
            "replica": production.replica.name, "root_seed": plan["root_seeds"][i],
            "langevin_seed": expected["langevin_seed"],
            "restart": str(plan["restarts"][i]),
            "restart_sha256": expected["restart_sha256"], "step": step,
            "time": step * options["dt"], "parent_check": check,
        })  # fmt: skip
    if off:
        raise ValidationError(
            "these continuations do not start from their parent's last state "
            "(another force field: a wrong --ktheta?); remove "
            f"{plan['out'] / 'options.json'} and these runs, and run again with "
            "the set's own --ktheta:\n  " + "\n  ".join(off)
        )
    return _record(plan, trajectories, logs, parents, temperatures)


def _differences(check: dict[str, Any]) -> str:
    """Return the columns of a parent check that differ, with both values."""
    parts = []
    for column in check["differ"]:
        pair = check["step"] if column == "step" else check["values"][column]
        parts.append(f"{column} (parent {pair[0]:g}, start {pair[1]:g})")
    return ", ".join(parts)


def _record(
    plan: dict[str, Any],
    trajectories: list[str],
    logs: list[str],
    parents: list[dict[str, Any]],
    temperatures: list[float],
) -> dict[str, Any]:
    """Return the manifest's fields (MANIFEST_SCHEMA)."""
    options, steps = plan["options"], plan["steps"]
    return {
        "schema": MANIFEST_SCHEMA,
        "set": str(plan["set"]),
        "model": options["model"],
        "temperature": options["temperature"],
        "timestep": options["dt"],
        "replicas": [p.replica.name for p in plan["productions"]],
        "unfinished": plan["left_out"],
        "trajectories": trajectories,
        "logs": logs,
        "frames": {
            "count": steps["nsteps"] // steps["dumpevery"] + 1,
            "every": options["dump_every"],
            "first": 0.0,
            "last": options["run_time"],
        },
        "parents": parents,
        "parent_check": {
            "columns": list(STATE_COLUMNS),
            "tolerance": STATE_TOLERANCE,
            "unchecked": [
                p["replica"]
                for p in parents
                if p["parent_check"]["within_tolerance"] is None
            ],
        },
        "temperature_check": temperature_check(temperatures, options["temperature"]),
        "options": options,
        "conventions": {"stage": POWER_ANALYSIS_STAGE, "seed_scheme": SEED_SCHEME},
    }


def _print_report(set_dir: Path, record: dict[str, Any]) -> None:
    """Print what was written for one set and the temperature check."""
    frames, check = record["frames"], record["temperature_check"]
    unchecked = record["parent_check"]["unchecked"]
    print(
        f"{set_dir}: wrote {MANIFEST}: {len(record['trajectories'])} trajectories "
        f"of {frames['count']} frames, every {frames['every']:g} tau; kinetic "
        f"temperature {check['mean']:.4f} (production {check['production']:g})",
        flush=True,
    )
    warning = temperature_warning(check)
    if warning:
        print(f"  {warning}", flush=True)
    if unchecked:
        print(
            f"  start not checked against the parent's last state (no "
            f"{runset.PRODUCTION_LOG}): {', '.join(unchecked)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
