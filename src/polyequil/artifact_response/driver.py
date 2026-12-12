"""
Branch finished run sets with known artifacts, relax and produce them (WP8).

The sensitivity of a diagnostic is the smallest artifact amplitude lambda it
detects (``docs/design.md`` sections 2 and 4). This command makes the runs
that measure it. For every replica (parent) of a run set made by
polyequil-kg, polyequil-grest or polyequil-hsu-kremer whose production is
finished, it reads the production's last frame (final.data) and branches it:

- twice at lambda = 0, ``zero0`` (the reference every level is paired
  against) and ``zero1`` (the false-positive control);
- once per level of each artifact operator of :mod:`polyequil.artifacts`,
  ``align`` and ``stiffen``, named ``<operator>+<lambda>`` to four decimals,
  e.g. ``align+0.0250``.

Every branch, lambda = 0 included, goes through the same steps (relax.in):
the frame is written as a data file, velocities are drawn afresh at the
production's temperature, a capped stage (fix nve/limit) removes the
overlaps an operator leaves, a free stage follows, and t = 0 is set at the
end of that relaxation; then the production runs with the force field,
thermostat and timestep of the parent's production and dumps frames from
t = 0 (``conventions.ARTIFACT_RELAXATION``). Every branch has its own
velocity and Langevin seeds, the two lambda = 0 branches included, so they
are independent from the branch point (``conventions.ARTIFACT_CONTROL``).
One parent frame per independent replica, never several ages of one
production: the analysis pairs branches parent by parent.

Before any run, every operator is applied to every parent in memory; if one
is refused (align refuses a stretch that takes a bond to the FENE limit),
the whole set is refused, naming the parent, the level and the largest
lambda that parent admits, and nothing is written. The parents must share
one box, bit for bit, and record their root_seed (seeds.json), which each
branch's trajectory keeps, so that two branches of one parent can never be
mistaken for independent replicas (``TrajectoryEnsemble`` refuses them).

The run set says how it was run, as for polyequil-chi and
polyequil-kappa-t: model, temperature, timestep, damping time and force
field come from its records (polyequil.melts.runset); --temperature picks a
temperature of a set with several; --dt and --ktheta may only confirm the
set's own. At least two parents are needed and eight are recommended.

Defaults [PILOT] (conventions.ARTIFACT_DEFAULT_AMPLITUDES for the levels).
The relaxation was piloted on the Kremer-Grest melts of N = 50, k_theta = 0
and 1.5 (100 chains, 8 parents), at the largest level of each operator, with
caps of 0.01, 0.02 and 0.05 sigma per step for 2 tau, then 18 tau free and
100 tau of production. A cap of 0.05 is a thermal shock (peak T of 2.6 after
align 0.2 and 6.4 after stiffen 0.4, and FENE warnings in the free stage);
0.02 still heats stiffen 0.4 to T = 1.27 and left a stretched bond in the
production of one parent; 0.01 keeps every branch below T = 1.04 with T and
P back at the lambda = 0 values within 0.1 by the end of the relaxation
(stiffen keeps P about 0.1 lower: the artifact itself). Stronger damping
was not needed. At 0.01 align 0.2 and stiffen 0.2 left no FENE warning after
the capped stage, while stiffen 0.3 and 0.4 did, 60 to 80 tau into the
production, in 3 to 4 of 8 parents; hence the levels. Retained at t = 0
(lambda_eff, conventions.RETAINED_AMPLITUDE, k_theta = 0 and 1.5): align
0.2 keeps 0.19 and 0.20 on the chain scale and 0.04 and 0.10 on the bond
scale; stiffen 0.2 keeps 0.05 and 0.07 on the angle scale and 0.17 and 0.14
on the chain scale. The production, 3000 tau with frames every 1 tau up to
100 tau and every 10 tau after, is for N = 50 and is not piloted.

Checks. A FENE warning (a bond beyond 0.95 R0) is allowed in the capped
stage, where it is counted, and nowhere after it: a set with one in the
free stage or the production is refused, because a bond held that far out
is an overlap the relaxation did not remove, not thermal motion. The peak
temperature of the relaxation and the temperature and pressure at its end
are recorded per branch.

Output, in OUT (default <set>/artifacts, and <set>/artifacts/T<temperature>
for a set with a thermal history): OUT/<branch>/rep<NNN>/ holds
initial.data, seeds.json (seeds, parent and its SHA-256, the cell measured
before and after the operator, bead displacements, the LAMMPS version),
log.lammps, traj.lammpstrj, traj.h5, final.data and final.restart; a run is
finished when final.restart exists. OUT/options.json records the options
of the first invocation before any run starts, and other options are
refused; OUT/artifacts.json is the manifest (schema 1): the set, model,
temperature, timestep, parents, chain length and count, branches, the
trajectories and logs of each branch in parent order (paths relative to
OUT), the retained amplitudes and the relaxation checks. A re-run skips
finished runs and writes the manifest again; a failed run leaves none. One
invocation at a time may use an output directory.

Seeds. A run's velocity and Langevin seeds follow from --root-seed, the
parent's replica number, the operator, round(1e4 lambda), the control
ordinal and the kind (SEED_SCHEME): they do not depend on which other
levels are run.

Needs a LAMMPS executable with the MOLECULE package.

Usage:
    polyequil-artifacts kg_runs/N50_k1.5_fjc
    polyequil-artifacts kg_runs/N50_k1.5_fjc --operators align
        --align-amplitudes 0.05 0.1 --jobs 8
    polyequil-artifacts --help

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
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np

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
    write_json,
)
from polyequil.artifact_response._manifest import (
    CONTROL,
    DECIMALS,
    LEVEL,
    MANIFEST,
    MANIFEST_SCHEMA,
    NONE,
    OPERATORS,
    REFERENCE,
    ROLES,
    ZERO_BRANCHES,
    amplitude_key,
    branch_name,
)
from polyequil.artifact_response.estimate import (
    SCALES,
    amplitude_measure,
    retained_amplitude,
)
from polyequil.artifacts import align, stiffen
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import (
    ARTIFACT_CONTROL,
    ARTIFACT_DEFAULT_AMPLITUDES,
    ARTIFACT_RELAXATION,
    RETAINED_AMPLITUDE,
)
from polyequil.errors import FormatError, ValidationError
from polyequil.io.lammps import convert_lammps, read_log
from polyequil.melts import runset
from polyequil.melts.cell._data import read_cell
from polyequil.melts.cell.affine import cell_measurements
from polyequil.melts.cell.build_melt import write_data
from polyequil.topology import linear_chains
from polyequil.trajectory import Trajectory

# ============================================================
# CONSTANTS
# ============================================================

HERE = Path(__file__).resolve().parent  # this directory: relax.in
# Defaults [PILOT] (module docstring): relaxation, then production, tau.
CAP = 0.01  # sigma per step, the capped stage
CAPPED_TIME = 2.0
FREE_TIME = 18.0
PRODUCTION = 3000.0
FAST_EVERY = 1.0  # frames every FAST_EVERY tau up to FAST_UNTIL ...
FAST_UNTIL = 100.0
SLOW_EVERY = 10.0  # ... then every SLOW_EVERY tau
THERMO_TIME = 1.0  # tau between thermo lines of the production
RELAX_THERMO_TIME = 0.1  # of the relaxation, which a peak can cross fast
END_WINDOW = 5.0  # tau at the end of the free stage that T and P are averaged over
ROOT_SEED = 20261212
MIN_PARENTS = 2  # the fewest that give an error bar
FEW_PARENTS = 8  # below this, the command warns
# Operator codes of the seed keys (SEED_SCHEME), fixed so that seeds never
# change; NONE is a lambda = 0 branch. The keys are NONE and OPERATORS.
OPERATOR_CODES: dict[str, int] = {NONE: 0, "align": 1, "stiffen": 2}
STAGE_MARK = "polyequil-artifacts: "  # relax.in prints it before each stage
STAGES: tuple[str, ...] = ("capped stage", "free stage", "production")
FENE_WARNING = "WARNING: FENE bond too long"
# What a run writes after it starts: removed before it starts again, so that
# no file of an earlier attempt is taken for this one's (D-076).
RUN_OUTPUTS: tuple[str, ...] = (
    "log.lammps", "traj.lammpstrj", "traj.h5", "traj.h5.tmp", "final.data",
    runset.RESTART,
)  # fmt: skip
# The -var names the driver passes to relax.in besides those of the model's
# force field (polyequil.melts.runset.forcefield_variables).
LAMMPS_VARIABLES: tuple[str, ...] = (
    "datafile", "temp", "tdamp", "vseed", "lseed", "dt", "cap", "capsteps",
    "freesteps", "relaxthermo", "nprod", "thermoevery", "dumpevery", "fastuntil",
    "slowevery",
)  # fmt: skip
SEED_SCHEME = (
    "numpy SeedSequence(root_seed, spawn_key=(replica number, operator code "
    "(none 0, align 1, stiffen 2), round(1e4 lambda) (_manifest.amplitude_key), "
    "control ordinal (zero0 0, "
    "zero1 1, levels 0), kind (velocity 0, Langevin 1)))" + SEED_STAGE
)

# ============================================================
# TYPES
# ============================================================


@dataclass(frozen=True, slots=True)
class Branch:
    """One branch of every parent: an operator at one amplitude, or lambda = 0.

    ``operator`` is ``"none"`` (_manifest.NONE) or one of
    _manifest.OPERATORS; ``role`` is one of _manifest.ROLES: ``"reference"``
    (zero0), ``"control"`` (zero1) or ``"level"``; ``ordinal`` tells the two
    lambda = 0 branches apart (0 and 1; 0 for a level). Raises
    ValidationError unless the fields make one of those branches, named as
    _manifest names it.
    """

    name: str
    operator: str
    amplitude: float
    role: str
    ordinal: int

    def __post_init__(self) -> None:
        if self.operator == NONE and self.amplitude == 0.0 and self.ordinal in (0, 1):
            expected = (ZERO_BRANCHES[self.ordinal], ROLES[self.ordinal])
        elif self.operator in OPERATORS and self.ordinal == 0:
            expected = (branch_name(self.operator, self.amplitude), LEVEL)
        else:
            expected = None
        if expected != (self.name, self.role):
            raise ValidationError(f"not a branch of the manifest: {self!r}")


@dataclass(frozen=True, slots=True)
class Parent:
    """A finished production's last frame and what identifies it."""

    production: runset.Production
    path: Path  # its final.data, absolute
    frame: ChainConfiguration
    root_seed: int  # seeds.json of the replica
    sha256: str  # of final.data

    def __post_init__(self) -> None:
        seed = self.root_seed
        if not (isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0):
            raise ValidationError(
                f"{self.path}: root_seed must be an integer >= 0, got {seed!r}"
            )
        if not self.path.is_absolute():
            raise ValidationError(f"a parent's path must be absolute, got {self.path}")
        if len(self.sha256) != 64 or set(self.sha256) - set("0123456789abcdef"):
            raise ValidationError(
                f"{self.path}: not a SHA-256 hex digest: {self.sha256!r}"
            )


# ============================================================
# PUBLIC API
# ============================================================


def branches(amplitudes: Mapping[str, Sequence[float]]) -> list[Branch]:
    """Return every branch to run: zero0, zero1, then each operator's levels.

    Parameters
    ----------
    amplitudes : Mapping[str, Sequence[float]]
        Levels per operator (``"align"``, ``"stiffen"``), each positive and
        exact at four decimals; run in the order given, ascending within one.

    Returns
    -------
    list[Branch]
        The two lambda = 0 branches, then one per operator and level.

    Raises
    ------
    ValidationError
        If an operator is unknown, or a level is not positive, not exact at
        four decimals, or repeated.

    Examples
    --------
    >>> from polyequil.artifact_response.driver import branches
    >>> [b.name for b in branches({"align": [0.1, 0.05]})]
    ['zero0', 'zero1', 'align+0.0500', 'align+0.1000']
    """
    found = [
        Branch(ZERO_BRANCHES[0], NONE, 0.0, REFERENCE, 0),
        Branch(ZERO_BRANCHES[1], NONE, 0.0, CONTROL, 1),
    ]
    for operator, levels in amplitudes.items():
        if len(set(levels)) != len(levels):
            raise ValidationError(f"{operator}: a level is repeated in {list(levels)}")
        for level in sorted(levels):
            name = branch_name(operator, level)  # refuses what is not a level
            found.append(Branch(name, operator, level, LEVEL, 0))
    return found


def branch_seeds(
    root_seed: int,
    replica: int,
    operator: str,
    amplitude: float,
    ordinal: int,
    stage: int | None,
) -> tuple[int, int]:
    """Return the velocity and Langevin seeds of one run (SEED_SCHEME).

    Parameters
    ----------
    root_seed : int
        Root of the seeds (--root-seed), at least 0.
    replica : int
        The parent's replica number (the NNN of rep<NNN>).
    operator : str
        ``"none"`` for a lambda = 0 branch, ``"align"`` or ``"stiffen"``.
    amplitude : float
        lambda of the branch, at least 0.
    ordinal : int
        0 for zero0 and every level, 1 for zero1.
    stage : int or None
        Index of the production's stage in the thermal history; None for
        Kremer-Grest.

    Returns
    -------
    tuple[int, int]
        (velocity seed, Langevin seed), each in [1, MAX_SEED]
        (:func:`polyequil._run.response_seed`, kind 0 and 1).

    Raises
    ------
    ValidationError
        If the operator is unknown or a number of the key is not an integer
        of at least 0.

    Examples
    --------
    >>> from polyequil.artifact_response.driver import branch_seeds
    >>> zero0 = branch_seeds(1, 3, "none", 0.0, 0, None)
    >>> zero1 = branch_seeds(1, 3, "none", 0.0, 1, None)
    >>> zero0 != zero1, len(set(zero0 + zero1))
    (True, 4)
    """
    if operator not in OPERATOR_CODES:
        raise ValidationError(f"unknown operator {operator!r}")
    key = (replica, OPERATOR_CODES[operator], amplitude_key(amplitude), ordinal)
    return (
        response_seed(root_seed, (*key, 0), stage),
        response_seed(root_seed, (*key, 1), stage),
    )


def apply_operator(
    frame: ChainConfiguration, operator: str, amplitude: float, *, axis: int = 2
) -> ChainConfiguration:
    """Return a parent frame with a branch's artifact; the frame itself at 0.

    Parameters
    ----------
    frame : ChainConfiguration
        A parent's last production frame: chains of one length, LJ units.
    operator : str
        ``"none"`` (a lambda = 0 branch) or one of ``_manifest.OPERATORS``.
    amplitude : float
        lambda; exactly 0.0 for ``"none"``.
    axis : int, optional
        The stretch axis of ``align``, about the box corner (default z);
        ``stiffen`` ignores it.

    Returns
    -------
    ChainConfiguration
        The operator's output (:mod:`polyequil.artifacts`); ``frame`` itself
        for ``"none"``, as both operators return it at lambda = 0.

    Raises
    ------
    ValidationError
        If the operator is unknown, ``"none"`` is given an amplitude other
        than 0, or the operator refuses the frame or the amplitude (e.g.
        align stretching a bond past the FENE limit).

    Examples
    --------
    >>> from polyequil.artifact_response.driver import apply_operator
    >>> from polyequil.box import Box
    >>> from polyequil.topology import linear_chains
    >>> frame = ChainConfiguration(
    ...     Box(lo=[0, 0, 0], lengths=[4, 4, 4]), [[1, 1, 1], [1, 1, 2]],
    ...     [[0, 0, 0], [0, 0, 0]], linear_chains([2]), step=0, time=0.0,
    ... )
    >>> apply_operator(frame, "none", 0.0) is frame
    True
    >>> round(float(apply_operator(frame, "align", 0.1).box.lengths[2]), 6)
    4.420684
    """
    if operator == NONE:
        if amplitude != 0.0:
            raise ValidationError(
                f"operator {NONE!r} is the lambda = 0 branch; got amplitude "
                f"{amplitude!r}"
            )
        return frame
    if operator == "align":
        return align(frame, amplitude, axis=axis)
    if operator == "stiffen":
        return stiffen(frame, amplitude)
    raise ValidationError(
        f"unknown operator {operator!r}; known: {', '.join((NONE, *OPERATORS))}"
    )


def largest_admissible(
    frame: ChainConfiguration, operator: str, amplitude: float, *, axis: int = 2
) -> float:
    """Return the largest lambda up to ``amplitude`` that an operator accepts.

    Parameters
    ----------
    frame : ChainConfiguration
        The parent frame, as for :func:`apply_operator`.
    operator : str
        One of ``_manifest.OPERATORS``.
    amplitude : float
        The level asked for: positive and finite.
    axis : int, optional
        The stretch axis of ``align`` (default z).

    Returns
    -------
    float
        ``amplitude`` if the operator accepts it; otherwise the largest
        accepted lambda, found by bisection between 0 and ``amplitude`` and
        rounded down to DECIMALS decimals (0.0 if only lambda = 0 is
        accepted). The operators refuse an interval of large lambda (align:
        every bond length is convex in lambda), so bisection finds its edge.

    Raises
    ------
    ValidationError
        If the operator is not one of OPERATORS, the amplitude is not
        positive and finite, or the operator refuses the frame itself (at
        lambda = 0).

    Examples
    --------
    Two beads 1 sigma apart along z: align refuses a bond of 1.5 sigma, so
    the limit is ln 1.5 = 0.405465...

    >>> from polyequil.artifact_response.driver import largest_admissible
    >>> from polyequil.box import Box
    >>> from polyequil.topology import linear_chains
    >>> frame = ChainConfiguration(
    ...     Box(lo=[0, 0, 0], lengths=[4, 4, 4]), [[1, 1, 1], [1, 1, 2]],
    ...     [[0, 0, 0], [0, 0, 0]], linear_chains([2]), step=0, time=0.0,
    ... )
    >>> largest_admissible(frame, "align", 0.9)
    0.4054
    """
    if operator not in OPERATORS:
        raise ValidationError(
            f"unknown operator {operator!r}; known: {', '.join(OPERATORS)}"
        )
    number = isinstance(amplitude, float | int) and not isinstance(amplitude, bool)
    if not (number and 0.0 < amplitude < math.inf):
        raise ValidationError(
            f"amplitude must be positive and finite, got {amplitude!r}"
        )
    try:
        apply_operator(frame, operator, amplitude, axis=axis)
    except ValidationError:
        pass
    else:
        return amplitude
    apply_operator(frame, operator, 0.0, axis=axis)  # raises if the frame is refused
    low, high = 0.0, amplitude
    for _ in range(60):  # halves the bracket to far below 1e-4
        middle = 0.5 * (low + high)
        try:
            apply_operator(frame, operator, middle, axis=axis)
        except ValidationError:
            high = middle
        else:
            low = middle
    return math.floor(low * 10.0**DECIMALS) / 10.0**DECIMALS


def stage_warnings(log: Path) -> dict[str, int]:
    r"""Return the number of FENE warnings each stage of a branch run logged.

    relax.in prints ``polyequil-artifacts: <stage>`` before each stage and
    every warning (``thermo_modify warn always``).

    Raises
    ------
    FormatError
        If the log does not name the three stages.

    Examples
    --------
    >>> import tempfile
    >>> from polyequil.artifact_response.driver import stage_warnings
    >>> lines = ["polyequil-artifacts: capped stage",
    ...          "WARNING: FENE bond too long: 3 1 2 1.43",
    ...          "polyequil-artifacts: free stage", "polyequil-artifacts: production"]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     _ = (Path(tmp) / "log.lammps").write_text("\n".join(lines))
    ...     stage_warnings(Path(tmp) / "log.lammps")
    {'capped stage': 1, 'free stage': 0, 'production': 0}
    """
    counts: dict[str, int] = {}
    stage = None
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith(STAGE_MARK):
            stage = line[len(STAGE_MARK) :].strip()
            counts[stage] = 0
        elif stage is not None and line.startswith(FENE_WARNING):
            counts[stage] += 1
    if tuple(counts) != STAGES:
        raise FormatError(f"{log}: does not name the stages {', '.join(STAGES)}")
    return counts


def relaxation_summary(log: Path) -> dict[str, Any]:
    r"""Return the checks of one branch run's relaxation from its log.

    Parameters
    ----------
    log : Path
        The run's log.lammps (relax.in): thermo blocks of the capped stage,
        the free stage and the production, in that order.

    Returns
    -------
    dict[str, Any]
        ``peak_temperature``: the highest kinetic temperature logged in the
        relaxation; ``fene_warnings``: those of the capped stage;
        ``end_temperature`` and ``end_pressure``: means over the last
        END_WINDOW tau of the free stage.

    Raises
    ------
    ValidationError
        If the free stage or the production logged a FENE warning.
    FormatError
        If the log lacks a stage or a thermo block.

    Examples
    --------
    >>> import tempfile
    >>> from polyequil.artifact_response.driver import relaxation_summary
    >>> block = ["Step Time Temp Press", "0 0 1.0 5.0", "10 0.1 1.2 5.2",
    ...          "Loop time of 1"]
    >>> lines = []
    >>> for stage in ("capped stage", "free stage", "production"):
    ...     lines += ["polyequil-artifacts: " + stage, *block]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     _ = (Path(tmp) / "log.lammps").write_text("\n".join(lines))
    ...     summary = relaxation_summary(Path(tmp) / "log.lammps")
    >>> summary["peak_temperature"], round(summary["end_pressure"], 12)
    (1.2, 5.1)
    """
    counts = stage_warnings(log)
    for stage in STAGES[1:]:
        if counts[stage]:
            raise ValidationError(
                f"{log}: {counts[stage]} FENE warning(s) in the {stage}"
            )
    capped, free = read_log(log, 0), read_log(log, 1)
    end = free["time"] >= free["time"][-1] - END_WINDOW
    return {
        "peak_temperature": float(max(capped["temp"].max(), free["temp"].max())),
        "fene_warnings": counts[STAGES[0]],
        "end_temperature": float(free["temp"][end].mean()),
        "end_pressure": float(free["press"][end].mean()),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Branch, relax and produce every set; write each set's manifest.

    A set that is refused, or whose files cannot be read or written (an
    OSError), is reported on stderr and the others still run; the command
    then exits with status 1.
    """
    ap = _parser()
    a = ap.parse_args(argv)
    _check_values(ap, a)
    failed = False
    for set_dir in a.sets:
        try:
            _run_set(a, set_dir.resolve())
        except (ValidationError, FormatError, OSError) as exc:
            print(f"{set_dir}: {exc}", file=sys.stderr, flush=True)
            failed = True
    if failed:
        raise SystemExit(1)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    ap = argparse.ArgumentParser(
        prog="polyequil-artifacts",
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
    # ----- the artifacts -----
    ap.add_argument(
        "--operators", nargs="+", default=list(ARTIFACT_DEFAULT_AMPLITUDES),
        choices=list(ARTIFACT_DEFAULT_AMPLITUDES),
        help="operators to run (default: %(default)s)",
    )  # fmt: skip
    for operator, levels in ARTIFACT_DEFAULT_AMPLITUDES.items():
        ap.add_argument(
            f"--{operator}-amplitudes", nargs="+", type=float, default=list(levels),
            metavar="LAMBDA",
            help=f"levels of {operator}, positive, exact at {DECIMALS} decimals "
            "(default: %(default)s)",
        )  # fmt: skip
    ap.add_argument(
        "--axis", type=int, default=2, choices=[0, 1, 2],
        help="stretch axis of align (default: 2, z)",
    )  # fmt: skip
    _add_run_arguments(ap)
    return ap


def _add_run_arguments(ap: argparse.ArgumentParser) -> None:
    """Add the options of the relaxation, the production and the runs."""
    for name, default, text in (
        ("cap", CAP, "largest move per step in the capped stage, sigma"),
        ("capped-time", CAPPED_TIME, "tau of the capped stage"),
        ("free-time", FREE_TIME, "tau of the free stage"),
        ("production", PRODUCTION, "tau of production after t = 0"),
        ("fast-every", FAST_EVERY, "tau between frames up to --fast-until"),
        ("fast-until", FAST_UNTIL, "tau of the dense frames"),
        ("slow-every", SLOW_EVERY, "tau between frames after --fast-until"),
    ):
        ap.add_argument(
            f"--{name}", type=float, default=default,
            help=f"{text} (default: %(default)s)",
        )  # fmt: skip
    ap.add_argument(
        "--segment-bonds", type=int, default=1, metavar="N",
        help="bonds per segment of the orientational diagnostics, recorded "
        "for the analysis (default: %(default)s)",
    )  # fmt: skip
    ap.add_argument("--root-seed", type=int, default=ROOT_SEED)
    ap.add_argument("--dt", type=float, help="timestep; must be the set's")
    ap.add_argument("--ktheta", type=float, help="bending stiffness; the set's")
    ap.add_argument("--lammps", default="lmp", help="LAMMPS command (default: lmp)")
    ap.add_argument("--jobs", type=int, help="simultaneous LAMMPS runs")
    ap.add_argument(
        "--out", type=Path,
        help="output directory; one set only (default: <set>/artifacts, or "
        "<set>/artifacts/T<temperature> for a set with a thermal history)",
    )  # fmt: skip


def _check_values(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Exit with a usage error on a bad option or a missing LAMMPS."""
    a.amplitudes = _sorted_amplitudes(
        {op: getattr(a, f"{op}_amplitudes") for op in a.operators}
    )
    try:
        branches(a.amplitudes)
    except ValidationError as exc:
        ap.error(str(exc))
    for name in ("cap", "capped_time", "free_time", "production", "fast_every",
                 "fast_until", "slow_every"):  # fmt: skip
        value = getattr(a, name)
        if not (math.isfinite(value) and value > 0.0):
            ap.error(f"--{name.replace('_', '-')} must be positive, got {value}")
    for name, least in (("segment_bonds", 1), ("root_seed", 0), ("jobs", 1)):
        value = getattr(a, name)
        if value is not None and value < least:
            ap.error(f"--{name.replace('_', '-')} must be >= {least}, got {value}")
    if a.out is not None and len(a.sets) > 1:
        ap.error("--out takes one set")
    command = shlex.split(a.lammps)
    if not command or shutil.which(command[0]) is None:
        ap.error(f"LAMMPS not found: {a.lammps!r} (set --lammps)")
    a.lammps_version, words = lammps_info(command)
    if words and "MOLECULE" not in words:  # no package list: not checked
        ap.error(f"{a.lammps!r} lacks the LAMMPS package MOLECULE")


def _steps(a: argparse.Namespace, dt: float) -> dict[str, int]:
    """Return the step counts relax.in takes; refuse a grid that misses the end."""
    times = {
        "capsteps": a.capped_time, "freesteps": a.free_time,
        "relaxthermo": RELAX_THERMO_TIME, "nprod": a.production,
        "thermoevery": THERMO_TIME, "dumpevery": a.fast_every,
        "fastuntil": a.fast_until, "slowevery": a.slow_every,
    }  # fmt: skip
    steps = {name: round(time / dt) for name, time in times.items()}
    short = [name for name, count in steps.items() if count < 1]
    if short:
        raise ValidationError(f"shorter than one timestep of {dt:g}: {short}")
    # The frame grid must end at the end of the production and both of its
    # parts be whole numbers of their intervals, so that the last frame is
    # the production's end and every branch has the grid the dump writes
    # (stride2 in relax.in; D-081).
    for whole, part in (("nprod", "slowevery"), ("fastuntil", "dumpevery"),
                        ("fastuntil", "slowevery")):  # fmt: skip
        if steps[whole] % steps[part]:
            raise ValidationError(
                f"the frame grid needs {whole} = {steps[whole]} steps to be a "
                f"whole number of {part} = {steps[part]} steps (at dt = {dt:g})"
            )
    return steps


def _parents(found: Sequence[runset.Production]) -> list[Parent]:
    """Return the parents' last frames; refuse what cannot be branched.

    Each final.data must hold chains of one length with consecutive atom
    ids, the parents one box bit for bit, and each replica's seeds.json a
    root_seed.
    """
    parents = []
    for production in found:
        path = production.directory / runset.FINAL_DATA
        if not path.is_file():
            raise ValidationError(f"{path} is missing")
        _, _, data = read_cell(path)
        topology = data.topology
        chains = linear_chains(
            [topology.n_beads // topology.n_chains] * topology.n_chains
        )
        if not (
            np.array_equal(topology.chain_id, chains.chain_id)
            and np.array_equal(topology.bonds, chains.bonds)
        ):
            raise ValidationError(
                f"{path}: need linear chains of one length with consecutive atom ids"
            )
        seed = (read_json(production.replica / "seeds.json") or {}).get("root_seed")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValidationError(
                f"{production.replica / 'seeds.json'}: no root_seed (an integer "
                f">= 0), which the branches' trajectories must keep; got {seed!r}"
            )
        frame = ChainConfiguration(
            data.box, data.positions, data.images, topology, 0, 0.0, units="lj"
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        parents.append(Parent(production, path.resolve(), frame, seed, digest))
    first = parents[0].frame.box
    for parent in parents[1:]:
        if parent.frame.box != first:
            raise ValidationError(
                f"{parent.path}: its box differs from that of "
                f"{parents[0].path}; the parents must share one box bit for bit"
            )
    return parents


def _preflight(
    parents: Sequence[Parent], todo: Sequence[Branch], axis: int
) -> dict[tuple[str, int], ChainConfiguration]:
    """Return every branch's start frame per parent; refuse the set if any fails."""
    frames: dict[tuple[str, int], ChainConfiguration] = {}
    refused = []
    for i, parent in enumerate(parents):
        for branch in todo:
            try:
                frames[branch.name, i] = apply_operator(
                    parent.frame, branch.operator, branch.amplitude, axis=axis
                )
            except ValidationError as exc:
                limit = largest_admissible(
                    parent.frame, branch.operator, branch.amplitude, axis=axis
                )
                refused.append(
                    f"{parent.production.replica.name}: {branch.name} is refused "
                    f"({exc}); largest admissible lambda {limit:.{DECIMALS}f}"
                )
    if refused:
        raise ValidationError(
            "the operators refuse these levels, so nothing is run:\n  "
            + "\n  ".join(refused)
        )
    return frames


def _plan(a: argparse.Namespace, set_dir: Path) -> dict[str, Any]:
    """Return what to run for one set, after the pre-flight; write nothing."""
    found = runset.productions(set_dir, a.temperature)
    if len(found) < MIN_PARENTS:
        raise ValidationError(
            f"{len(found)} finished replica(s) ({runset.RESTART} of the "
            f"production); need at least {MIN_PARENTS}"
        )
    first = found[0]
    timestep = runset.timestep(found, a.dt)
    ktheta = runset.kappa(found, a.ktheta)
    forcefield = [
        runset.forcefield_variables(p, ktheta, LAMMPS_VARIABLES) for p in found
    ]
    todo = branches(a.amplitudes)
    parents = _parents(found)
    options = {
        "amplitudes": a.amplitudes, "axis": a.axis, "cap": a.cap,
        "capped_time": a.capped_time, "free_time": a.free_time,
        "production": a.production, "fast_every": a.fast_every,
        "fast_until": a.fast_until, "slow_every": a.slow_every, "dt": timestep,
        "ktheta": ktheta, "root_seed": a.root_seed,
        "segment_bonds": a.segment_bonds, "model": first.model,
        "temperature": first.temperature, "set": str(set_dir),
    }  # fmt: skip
    return {
        "set": set_dir,
        "out": (
            a.out or runset.output_directory(set_dir / "artifacts", first)
        ).resolve(),
        "parents": parents,
        "branches": todo,
        "frames": _preflight(parents, todo, a.axis),
        "forcefield": forcefield,
        "steps": _steps(a, timestep),
        "options": options,
        "unfinished": runset.unfinished_note(set_dir, a.temperature),
    }


def _run_set(a: argparse.Namespace, set_dir: Path) -> None:
    """Pre-flight, lock, record the options, run, convert, write the manifest."""
    plan = _plan(a, set_dir)
    out = plan["out"]
    if plan["unfinished"]:
        print(plan["unfinished"], flush=True)
    count = len(plan["parents"])
    if count < FEW_PARENTS:
        print(
            f"{set_dir}: WARNING: {count} parents; {FEW_PARENTS} or more are "
            "recommended for the paired scores",
            flush=True,
        )
    with output_lock(out):
        record_options(out / "options.json", plan["options"])
        (out / MANIFEST).unlink(missing_ok=True)
        todo = _start_runs(a, plan)
        print(
            f"{set_dir}: {count} parents x {len(plan['branches'])} branches, "
            f"{len(todo)} runs to do, {plan['steps']['nprod']} production steps "
            "each",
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
        record = _manifest(plan)
        # PR D: analysis (analysis.analyse(out)) is called here, after the
        # manifest is complete and before it is written.
        write_json(out / MANIFEST, record, strict=True)
    _print_report(set_dir, record)


def _run_directory(out: Path, branch: Branch, parent: Parent) -> Path:
    """Return the directory of one run, ``<branch>/rep<NNN>``."""
    return out / branch.name / parent.production.replica.name


def _start_runs(
    a: argparse.Namespace, plan: dict[str, Any]
) -> list[tuple[Path, list[str]]]:
    """Write the start files of every unfinished run; return their commands.

    A finished run is kept only if its seeds.json records this plan's parent
    (SHA-256 of final.data) and seeds; otherwise the set is refused, naming
    every such run, before anything is written (D-074).
    """
    options, starts, foreign = plan["options"], [], []
    for i, parent in enumerate(plan["parents"]):
        production = parent.production
        for branch in plan["branches"]:
            run = _run_directory(plan["out"], branch, parent)
            seeds = branch_seeds(
                options["root_seed"], production.number, branch.operator,
                branch.amplitude, branch.ordinal, production.stage,
            )  # fmt: skip
            if not _finished(run):
                starts.append((i, parent, branch, run, seeds))
                continue
            expected = {"parent_sha256": parent.sha256, "velocity_seed": seeds[0],
                        "langevin_seed": seeds[1]}  # fmt: skip
            mismatch = _reuse_mismatch(run, expected)
            if mismatch:
                foreign.append(f"{run}: (recorded, planned) {mismatch}")
    if foreign:
        raise ValidationError(
            "finished runs in the output were not made from this set's parents "
            "with these seeds (a parent's production redone?); remove them or "
            "use another --out:\n  " + "\n  ".join(foreign)
        )
    todo = []
    for i, parent, branch, run, (vseed, lseed) in starts:
        _write_start(run, parent, plan["frames"][branch.name, i], branch, a,
                     (vseed, lseed))  # fmt: skip
        values = {
            "datafile": "initial.data", "temp": repr(parent.production.temperature),
            "tdamp": repr(parent.production.damping), "vseed": vseed,
            "lseed": lseed, "dt": repr(options["dt"]), "cap": repr(options["cap"]),
            **plan["steps"],
        }  # fmt: skip
        assert tuple(values) == LAMMPS_VARIABLES, "one value per variable"
        command = lammps_command(
            a.lammps, HERE / "relax.in", values | plan["forcefield"][i]
        )
        todo.append((run, command))
    return todo


def _finished(run: Path) -> bool:
    """Return whether a run is finished (D-077).

    relax.in writes final.data, then final.restart, last; the log must also
    name the three stages, which the relaxation checks read.
    """
    for name in (runset.RESTART, runset.FINAL_DATA, "log.lammps"):
        path = run / name
        if not path.is_file() or path.stat().st_size == 0:
            return False
    try:
        stage_warnings(run / "log.lammps")
    except FormatError:
        return False
    return True


def _reuse_mismatch(run: Path, expected: Mapping[str, object]) -> dict[str, Any]:
    """Return the fields of a run's seeds.json that differ from ``expected``.

    Each is (recorded, expected); a missing or unreadable seeds.json differs
    in every field.
    """
    recorded = read_json(run / "seeds.json") or {}
    return {
        key: (recorded.get(key), value)
        for key, value in expected.items()
        if recorded.get(key) != value
    }


def _clear_outputs(run: Path) -> None:
    """Remove what an earlier attempt of a run wrote (RUN_OUTPUTS; D-076)."""
    for name in RUN_OUTPUTS:
        (run / name).unlink(missing_ok=True)


def _write_start(
    run: Path,
    parent: Parent,
    frame: ChainConfiguration,
    branch: Branch,
    a: argparse.Namespace,
    seeds: tuple[int, int],
) -> None:
    """Write a run's initial.data and seeds.json, before LAMMPS starts.

    Whatever an earlier attempt left is removed first, so that no file of
    it is taken for this attempt's (D-076).
    """
    run.mkdir(parents=True, exist_ok=True)
    _clear_outputs(run)
    n_chains = frame.topology.n_chains
    before = parent.frame.unwrapped().reshape(n_chains, -1, 3) - parent.frame.box.lo
    after = frame.unwrapped().reshape(n_chains, -1, 3) - frame.box.lo
    write_data(run / "initial.data", after, frame.box.lengths)
    moved = np.linalg.norm(frame.unwrapped() - parent.frame.unwrapped(), axis=1)
    write_json(
        run / "seeds.json",
        {
            "velocity_seed": seeds[0], "langevin_seed": seeds[1],
            "seed_scheme": SEED_SCHEME, "root_seed": a.root_seed,
            "branch": branch.name, "operator": branch.operator,
            "amplitude": branch.amplitude, "axis": a.axis,
            "parent": str(parent.path), "parent_sha256": parent.sha256,
            "parent_root_seed": parent.root_seed,
            "before": cell_measurements(before, parent.frame.box.lengths, a.axis),
            "after": cell_measurements(after, frame.box.lengths, a.axis),
            "displacement": {
                "rms": float(np.sqrt(np.mean(moved**2))), "max": float(np.max(moved)),
            },
            "lammps_version": a.lammps_version,
        },
    )  # fmt: skip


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


def _convert(run: Path, parent: Parent, branch: Branch, dt: float) -> None:
    """Write the run's traj.h5 once, keeping the parent's root_seed."""
    target = run / "traj.h5"
    if target.exists():
        return
    temporary = run / "traj.h5.tmp"
    attrs = {
        "root_seed": parent.root_seed,
        "artifact_branch": branch.name,
        "artifact_parent": parent.production.replica.name,
    }
    convert_lammps(
        run / "initial.data", run / "traj.lammpstrj", temporary,
        log=run / "log.lammps", dt=dt, attrs=attrs, overwrite=True,
    )  # fmt: skip
    os.replace(temporary, target)


def _manifest(plan: dict[str, Any]) -> dict[str, Any]:
    """Return artifacts.json for a set whose runs are all finished."""
    out, parents, options = plan["out"], plan["parents"], plan["options"]
    names = [p.production.replica.name for p in parents]
    every = [(b, p) for b in plan["branches"] for p in parents]
    summaries = _relaxations(
        [_run_directory(out, b, p) / "log.lammps" for b, p in every]
    )
    trajectories, logs, relaxation = {}, {}, {}
    for k, branch in enumerate(plan["branches"]):
        for parent in parents:
            _convert(_run_directory(out, branch, parent), parent, branch, options["dt"])
        trajectories[branch.name] = [f"{branch.name}/{n}/traj.h5" for n in names]
        logs[branch.name] = [f"{branch.name}/{n}/log.lammps" for n in names]
        mine = summaries[k * len(parents) : (k + 1) * len(parents)]
        relaxation[branch.name] = _pool_relaxation(mine)
    topology = parents[0].frame.topology
    return {
        "schema": MANIFEST_SCHEMA,
        "set": str(plan["set"]),
        "model": options["model"],
        "temperature": options["temperature"],
        "timestep": options["dt"],
        "parents": names,
        "chain_length": topology.n_beads // topology.n_chains,
        "n_chains": topology.n_chains,
        "segment_bonds": options["segment_bonds"],
        "axis": options["axis"],
        "branches": [
            {
                "name": b.name,
                "operator": b.operator,
                "amplitude": b.amplitude,
                "role": b.role,
            }
            for b in plan["branches"]
        ],
        "trajectories": trajectories,
        "logs": logs,
        "retained": _retained(out, plan["branches"], trajectories, options["axis"]),
        "relaxation": relaxation,
        "options": options,
        "conventions": {
            "control": ARTIFACT_CONTROL,
            "relaxation": ARTIFACT_RELAXATION,
            "retained": RETAINED_AMPLITUDE,
            "seed_scheme": SEED_SCHEME,
        },
    }


def _relaxations(logs: Sequence[Path]) -> list[dict[str, Any]]:
    """Return relaxation_summary of every log; refuse naming every bad run (D-082)."""
    summaries, refused = [], []
    for log in logs:
        try:
            summaries.append(relaxation_summary(log))
        except ValidationError as exc:
            refused.append(str(exc))
    if refused:
        raise ValidationError(
            f"{len(refused)} run(s) logged FENE warnings after the capped stage: "
            "a bond held beyond 0.95 R0 is an overlap the relaxation did not "
            "remove; use smaller amplitudes or a longer capped stage:\n  "
            + "\n  ".join(refused)
        )
    return summaries


def _sorted_amplitudes(
    amplitudes: Mapping[str, Sequence[float]],
) -> dict[str, list[float]]:
    """Return the levels of each operator in ascending order (D-083)."""
    return {operator: sorted(levels) for operator, levels in amplitudes.items()}


def _pool_relaxation(summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return a branch's relaxation checks over its parents."""
    return {
        "peak_temperature": max(s["peak_temperature"] for s in summaries),
        "fene_warnings": sum(s["fene_warnings"] for s in summaries),
        "end_temperature": float(np.mean([s["end_temperature"] for s in summaries])),
        "end_pressure": float(np.mean([s["end_pressure"] for s in summaries])),
    }


def _measures(
    out: Path, paths: Sequence[str], operator: str, scale: str, axis: int
) -> dict[str, list[float]]:
    """Return the measure of every parent's first (t0) and last (final) frame."""
    found: dict[str, list[float]] = {"t0": [], "final": []}
    for path in paths:
        trajectory = Trajectory(out / path)
        for when, index in (("t0", 0), ("final", len(trajectory) - 1)):
            frame = trajectory.frame(index)
            chains = frame.unwrapped().reshape(frame.topology.n_chains, -1, 3)
            found[when].append(amplitude_measure(chains, operator, scale, axis=axis))
    return found


def _retained(
    out: Path,
    todo: Sequence[Branch],
    trajectories: Mapping[str, Sequence[str]],
    axis: int,
) -> dict[str, Any]:
    """Return lambda_eff of every level, per scale, at t = 0 and at the end.

    A value that cannot be estimated is null, with its reason under
    ``status``.
    """
    retained: dict[str, Any] = {}
    for branch in todo:
        if branch.role != LEVEL:
            continue
        retained[branch.name] = {}
        for scale in SCALES[branch.operator]:
            level, base = (
                _measures(out, trajectories[name], branch.operator, scale, axis)
                for name in (branch.name, ZERO_BRANCHES[0])
            )
            entry: dict[str, Any] = {}
            for when in ("t0", "final"):
                try:
                    estimate = retained_amplitude(
                        level[when], base[when], branch.operator, scale,
                        branch.amplitude,
                    )  # fmt: skip
                    entry[when] = [float(estimate.value), float(estimate.error)]
                except ValidationError as exc:
                    entry[when] = None
                    entry.setdefault("status", {})[when] = str(exc)
            retained[branch.name][scale] = entry
    return retained


def _print_report(set_dir: Path, record: dict[str, Any]) -> None:
    """Print the relaxation checks and the retained amplitudes of one set."""
    print(f"{set_dir}: wrote {MANIFEST}", flush=True)
    for name, relax in record["relaxation"].items():
        print(
            f"  {name:16s} peak T {relax['peak_temperature']:.3f}, end T "
            f"{relax['end_temperature']:.3f}, end P {relax['end_pressure']:.3f}, "
            f"FENE warnings (capped stage) {relax['fene_warnings']}",
            flush=True,
        )
    for name, scales in record["retained"].items():
        for scale, entry in scales.items():
            text = [
                f"{when} n/a" if entry[when] is None
                else f"{when} {entry[when][0]:+.4f} +/- {entry[when][1]:.4f}"
                for when in ("t0", "final")
            ]  # fmt: skip
            print(f"  {name:16s} lambda_eff ({scale}): {', '.join(text)}", flush=True)


if __name__ == "__main__":
    main()
