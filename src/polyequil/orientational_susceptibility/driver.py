"""
Measure the orientational susceptibility of finished run sets of the melt models.

chi is the response side of the orientational index X_Q = S_Q(0) / (T chi) - 1
(``docs/design.md`` sections 1 and 3, items 7 and 8), so it is measured as a
response: the slope of the mean bond order against an aligning field, never
from fluctuations.

For every replica (parent) of a run set made by polyequil-kg, polyequil-grest
or polyequil-hsu-kremer whose production is finished, this command
continues the parent from its final.restart in the field
U = -h sum_s P2(u_s . n) at h = 0 and +-each strength (response.in), with the
force field, integrator, thermostat and timestep of production, logging the
mean order tensor of the segments. A segment is one bond by default;
--segment-bonds N takes the segments of N bonds instead (bead i to bead
i + N of a chain, every i), for comparison with S_Q(0) of the same N. Each
parent's time-averaged order p(h) is then fitted by a quadratic, whose slope
at h = 0 is its chi (estimate.response_fit). Error bars come from the spread
across parents.

The set says how it was run. The model, the temperature, the timestep and
the damping time of the thermostat are read from the set's own records
(polyequil.melts.runset), and the runs include the forcefield.in the
production included: a Kremer-Grest set is at T = 1 with timestep 0.01, a
set of another model at the temperature and --timestep of its thermal
history. A set with several temperatures (a stepwise history has one
production per step) is measured at one of them per invocation: --temperature
names it, and without it the command lists the temperatures and the set is
not measured. --dt and --ktheta need not be given; a value other than the
set's timestep or recorded stiffness is refused (--ktheta is needed only for
replicas whose seeds.json records no kappa). A set is refused if a directory
in it is named rep<anything but digits>, and if the path of a restart file
contains white space, which LAMMPS cannot take. Replicas whose production is
not finished are not measured; the command prints which. The mean kinetic
temperature of the runs is compared with the production's: a difference of
more than 2 % (conventions.RESPONSE_TEMPERATURE_TOLERANCE) is printed and
recorded, and no number is changed for it.

Directions. In a cubic periodic box a field along a box axis and one along a
body diagonal probe two classes of the order tensor that need not respond
equally at finite size, while S_Q(0) averages both. Parents with an even
replica number therefore get the field along [001] and the odd ones along
[111], and chi = (2 chi_axis + 3 chi_diagonal) / 5
(``conventions.CHI_COMBINATION``). The number is the one in the directory
name repNNN, so a parent keeps its direction and seeds whichever other
replicas are finished. A set needs at least two parents per direction; eight
in all is the recommended number. The weights hold for a cubic box. With so
few parents an error bar has few degrees of freedom: with four per
direction, a difference of 3 standard errors occurs by chance in 2 to 6 % of
cases, not 0.3 %.

Run length. The parents must be equilibrated: the melt can only respond as
fast as its chains reorient, which is also why chi cannot be measured this
way for entangled chains (design section 3, item 8), nor for a melt near or
below its glass transition. After the field is switched on, the first
--discard tau are dropped. It must cover a few Rouse times of the chains,
since the slowest chain mode carries part of the static response: the
default, 9000 tau, is three Rouse times of the Kremer-Grest model at T = 1,
N = 50, k_theta = 1.5 (about 2800 tau from the fits of Svaneborg and
Everaers, Macromolecules 53, 1917, 2020), and is too short for longer or
stiffer chains. It is not a default for another model or temperature: the
chains of an attractive melt relax more slowly as it is cooled, and
--discard must then be given from their relaxation time there. chi from
the first and from the second half of the kept time is reported, as a
paired difference across parents. That exposes a response
still rising on the scale of the run, not one much slower than the run, and
no bias smaller than about twice the error of chi: the discard has to be
chosen from the chains' relaxation time, and this check only guards it.

Defaults. Strengths h = 0.05 T, 0.1 T and 0.2 T, in epsilon, T being the
production's temperature (conventions.CHI_DEFAULT_FIELD_OVER_T; 0.05, 0.1
and 0.2 for Kremer-Grest): for independent bonds
<P2> = a/5 + a^2/35 - a^3/175 with a = h / T, so the quadratic fit over
a = +-0.2 is biased by about a^2/35, 0.1 %, at every temperature, while one
field of 0.1 at 5000 beads and T = 1 gives chi to a few percent in 1e4 tau
(an estimate, not yet measured). --strengths gives h itself, in epsilon;
none may exceed T (conventions.CHI_MAX_FIELD_OVER_T). A strength is kept to
12 significant digits (round_strength), so that a default and the same
number typed are one strength. For
the melt, a cubic fit and the weakest +-pair are reported next to chi; both
are two to five times noisier than chi, so they expose only a gross
nonlinearity.

The field runs inside LAMMPS in Python by default (field.py; PYTHON package
with NumPy, one process per run, about three times slower than no field).
--plugin FILE uses the C++ fix instead (fix_orient_field/, PLUGIN package),
which costs next to nothing.

Output, in OUT (default <set>/chi for a Kremer-Grest set and
<set>/chi/T<temperature> for the others): one LAMMPS log per run in
OUT/rep<NNN>/h<strength>/, and OUT/chi.json with chi, the two directions'
fits and per-parent values, and the checks: isotropy (axis against
diagonal), nonlinearity, plateau, the order at h = 0, the part of the order
tensor the field does not drive, as its mean and as its slope against h
(both zero by symmetry), and the kinetic temperatures with their offset
from the production's. chi.json is strict JSON, schema 2 (CHI_SCHEMA): an
isotropy z that is infinite (the two directions differ and the difference
has zero standard error, as for parents without noise) is written as null,
with isotropy_z_status saying "+inf: ..." or "-inf: ..."; a null
isotropy_z is never agreement of the two directions (it is the largest
disagreement there is), so read isotropy_z_status. A chi.json of before (no
schema) wrote the token -Infinity or Infinity there and is simply replaced;
a re-run removes it once the options are recorded, so a set that then fails
has none. Re-running skips finished runs and repeats the analysis; a set
keeps the options of its first invocation (OUT/options.json, written before
the first run, with the model and the temperature; the timestep is its dt),
and other options are refused. One invocation at a
time works in OUT (OUT/.lock); a second one is refused.

A run is finished when its log.lammps ends with LAMMPS's closing line
("Total wall time") and its status.json records exit status 0. status.json
holds {"exit_status": null} from just before LAMMPS starts, so a run whose
end was not seen (the command killed) is never finished and is run again; a
non-zero status, or a status.json that cannot be read, is not finished
either; a run with no status.json was made before the file existed and is
judged by its log alone. On SIGTERM (what SLURM sends before a time limit)
the command stops the LAMMPS runs it started and exits with 143; the
signal reaches each run's whole process group, a wrapper's LAMMPS
included (mpirun passes it on to its ranks), and SIGINT, SIGHUP and SIGQUIT
stop the runs the same way
(DEFECTS.md D-125, D-245).

Seeds. A run's Langevin seed follows from --root-seed, the parent's replica
number and the index of the field (SEED_SCHEME), and for a production of a
thermal history from the index of its stage as well.

Usage:
    polyequil-chi kg_runs/N50_k0.0_fjc
    polyequil-chi kg_runs/N50_k* --plugin build/orient_field_plugin.so --jobs 8
    polyequil-chi kg_runs/grest_N50_*_T0.6_P0 --temperature 0.8 --discard 30000
    polyequil-chi --help

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import math
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil._run import (
    SEED_STAGE,
    add_verbose_argument,
    checked_lammps,
    configure_logging,
    default_jobs,
    finished_run,
    finite_or_null,
    from_finite_or_null,
    lammps_command,
    lammps_info,
    map_runs,
    output_lock,
    record_options,
    response_seed,
    run_lammps,
    stop_on_sigterm,
    temperature_check,
    temperature_warning,
    write_json,
)
from polyequil._validation import is_real
from polyequil.conventions import (
    ALIGNING_FIELD,
    CHI_COMBINATION,
    CHI_DEFAULT_FIELD_OVER_T,
    CHI_DIRECTIONS,
    CHI_FIELD_STRENGTHS,
    CHI_MAX_FIELD_OVER_T,
    CHI_RESPONSE,
    CHI_STRENGTH_DIGITS,
)
from polyequil.errors import FormatError, PolyequilError, ValidationError
from polyequil.indices import Estimate
from polyequil.io.lammps import read_log
from polyequil.melts import runset
from polyequil.orientational_susceptibility.estimate import (
    ResponseFit,
    chi_from_response,
    fit_response,
    response_fit,
    run_means,
)
from polyequil.orientational_susceptibility.field import (
    TENSOR_COLUMNS,
    TENSOR_COMPONENTS,
    TENSOR_ROWS,
    component_weights,
    unit_direction,
)

# ============================================================
# CONSTANTS
# ============================================================

HERE = Path(__file__).resolve().parent  # this directory: response.in, field.in
RECORD = ("chi", "chi.json")  # a set's output folder and its last record
DISCARD: float = 9000.0  # tau dropped after the field is switched on
RUN_TIME: float = 10_000.0  # tau kept
THERMO_EVERY: int = 10  # steps between logged order tensors
MIN_PARENTS: int = 2  # per direction: the fewest that give an error bar
# What LAMMPS logs, and nothing more, when it loads a plugin built for
# another version (PLUGIN/plugin.cpp): the run goes on with an unsafe fix.
PLUGIN_MISMATCH = "compiled for LAMMPS version"
LOG_HEAD: int = 20_000  # bytes of a log that surely hold the plugin message
# The -var names the driver passes to response.in besides those of the
# model's force field (polyequil.melts.runset.forcefield_variables).
LAMMPS_VARIABLES: tuple[str, ...] = (
    "restart", "h", "nx", "ny", "nz", "here", "lseed", "nsteps", "dt",
    "thermoevery", "nseg", "fieldfix", "plugin", "temp", "tdamp",
)  # fmt: skip
# Options that change the result: recorded in chi.json and compared. The
# last two are the set's own, read from its records, not typed; so is dt.
RECORDED_OPTIONS: tuple[str, ...] = (
    "strengths", "run_time", "discard", "dt", "ktheta", "root_seed",
    "segment_bonds", "model", "temperature",
)  # fmt: skip
# Options added after the first sets were made, and what those sets used:
# one-bond segments, and Kremer-Grest melts at T = 1.
OPTIONS_ADDED_LATER: dict[str, Any] = {
    "segment_bonds": 1,
    "model": runset.KG,
    "temperature": runset.KG_TEMPERATURE,
}
CHI_SCHEMA = 2  # of chi.json; 1 (unrecorded) could hold Infinity (D-084)
# The status of an infinite isotropy_z, after its sign (finite_or_null).
ISOTROPY_INFINITE = "chi_axis - chi_diagonal is not zero and has zero standard error"
SEED_SCHEME = (
    "numpy SeedSequence(root_seed, spawn_key=(replica number, field index))"
    + SEED_STAGE
)

# ============================================================
# PUBLIC API
# ============================================================


def round_strength(strength: float) -> float:
    """Return a field strength kept to ``conventions.CHI_STRENGTH_DIGITS`` digits.

    Every strength the command runs, records or compares goes through this,
    so that 0.05 x 0.7 and a typed 0.035 are the same strength (DEFECTS.md
    D-054). Raises ValidationError unless the strength is finite.

    Examples
    --------
    >>> from polyequil.orientational_susceptibility.driver import round_strength
    >>> 0.05 * 0.7, round_strength(0.05 * 0.7)
    (0.034999999999999996, 0.035)
    """
    if not is_real(strength, numpy=False):
        raise ValidationError(f"a field strength must be a number, got {strength!r}")
    try:
        finite = math.isfinite(strength)
    except OverflowError:  # an int beyond the float range (D-370)
        finite = False
    if not finite:
        raise ValidationError(f"a field strength must be finite, got {strength}")
    return float(f"{strength:.{CHI_STRENGTH_DIGITS - 1}e}")


def default_strengths(temperature: float) -> list[float]:
    """Return the default field strengths at a temperature, ascending, in epsilon.

    Parameters
    ----------
    temperature : float
        Temperature of the production, epsilon / k_B.

    Returns
    -------
    list[float]
        ``conventions.CHI_DEFAULT_FIELD_OVER_T`` times the temperature, each
        through :func:`round_strength`: the response depends on h / T, so
        the fields are as strong, in units of the thermal energy, at every
        temperature.

    Raises
    ------
    ValidationError
        If the temperature is not positive and finite.

    Examples
    --------
    >>> from polyequil.orientational_susceptibility.driver import default_strengths
    >>> default_strengths(1.0)
    [0.05, 0.1, 0.2]
    >>> default_strengths(0.7)
    [0.035, 0.07, 0.14]
    """
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValidationError(
            f"the temperature must be positive and finite, got {temperature}"
        )
    return [round_strength(ratio * temperature) for ratio in CHI_DEFAULT_FIELD_OVER_T]


def field_strengths(strengths: Sequence[float]) -> list[float]:
    """Return every field to run, ascending: 0 and both signs of each strength.

    Examples
    --------
    >>> from polyequil.orientational_susceptibility.driver import field_strengths
    >>> field_strengths([0.1, 0.05])
    [-0.1, -0.05, 0.0, 0.05, 0.1]
    """
    return sorted({0.0, *strengths, *(-s for s in strengths)})


def direction_name(replica: int) -> str:
    """Return the field direction of a parent: axis if its number is even.

    The number is the parent's replica number
    (``polyequil.melts.runset.Production.number``), never its place among
    the replicas that happen to be finished (DEFECTS.md D-017).

    Examples
    --------
    >>> from polyequil.orientational_susceptibility.driver import direction_name
    >>> [direction_name(r) for r in range(3)]
    ['axis', 'diagonal', 'axis']
    """
    return ("axis", "diagonal")[replica % 2]


def langevin_seed(
    root_seed: int, replica: int, field_index: int, stage: int | None = None
) -> int:
    """Return the Langevin seed of one response run (SEED_SCHEME).

    Parameters
    ----------
    root_seed : int
        Root of the seeds (--root-seed), at least 0.
    replica : int
        The parent's replica number (the NNN of rep<NNN>).
    field_index : int
        Index of the run's field among the fields in increasing order.
    stage : int, optional
        Index of the production's stage in the thermal history, for a model
        with a switch-on; None (default) for Kremer-Grest.

    Returns
    -------
    int
        A seed LAMMPS accepts, in [1, MAX_SEED]
        (:func:`polyequil._run.response_seed`).

    Raises
    ------
    ValidationError
        If an argument is not an integer of at least 0.

    Examples
    --------
    >>> from polyequil.orientational_susceptibility.driver import langevin_seed
    >>> langevin_seed(0, 3, 2)
    361673563
    >>> langevin_seed(0, 3, 2) != langevin_seed(0, 3, 2, stage=0)
    True
    """
    return response_seed(root_seed, (replica, field_index), stage)


def run_directory(out: Path, replica: str, strength: float) -> Path:
    """Return the directory of one response run, e.g. ``rep000/h+0.0500``."""
    return out / replica / f"h{strength:+.4f}"


def run_summary(
    log: Path, direction: Sequence[float], discard: float
) -> dict[str, Any]:
    r"""Return the time averages of one response run from its LAMMPS log.

    Parameters
    ----------
    log : Path
        The run's log.lammps, written by response.in.
    direction : Sequence[float]
        The field direction of the run, three numbers.
    discard : float
        Time dropped after the field was switched on, in tau.

    Returns
    -------
    dict[str, Any]
        ``order``: the mean of p = <P2(u.n)> over the kept time, with
        ``order_halves`` for its two halves; ``residual``: the kept-time
        mean of the order tensor minus its part along the field,
        ``p (n n - I/3)``, as six components (xx, yy, zz, xy, xz, yz), zero
        by symmetry; ``temperature``: the mean kinetic temperature;
        ``samples``: the number of kept thermo rows.

    Raises
    ------
    FormatError
        If the log has no thermo block or lacks a column.
    OSError
        If the log cannot be opened.
    ValidationError
        If fewer than two rows are kept, ``discard`` is negative or not
        finite, or the direction is not a non-zero vector of three finite
        numbers.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from polyequil.orientational_susceptibility.driver import run_summary
    >>> rows = ["Step Time Temp v_qxx v_qyy v_qzz v_qxy v_qxz v_qyz"]
    >>> rows += [f"{10 * k} {0.1 * k} 1.0 -0.01 -0.01 0.02 0 0 0" for k in range(4)]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     log = Path(tmp) / "log.lammps"
    ...     _ = log.write_text("\n".join([*rows, "Loop time of 1"]))
    ...     summary = run_summary(log, (0, 0, 1), 0.1)
    >>> round(summary["order"], 12), summary["samples"]
    (0.03, 3)
    """
    thermo = read_log(log)
    names = [f"v_q{c}" for c in TENSOR_COMPONENTS]
    missing = [name for name in ("time", "temp", *names) if name not in thermo]
    if missing:
        raise FormatError(f"{log}: no thermo column {', '.join(missing)}")
    try:
        n = unit_direction(direction)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    tensor = np.stack([thermo[name] for name in names], axis=1)
    time = thermo["time"]
    order = tensor @ component_weights(n)
    mean, first, second = run_means(time, order, discard=discard)
    kept = time >= discard
    uniaxial = (np.outer(n, n) - np.eye(3) / 3.0)[TENSOR_ROWS, TENSOR_COLUMNS]
    residual = (tensor[kept].mean(axis=0) - mean * uniaxial).tolist()
    return {
        "order": mean,
        "order_halves": [first, second],
        "residual": residual,
        "temperature": float(thermo["temp"][kept].mean()),
        "samples": int(kept.sum()),
    }


def analyse(plan: dict[str, Any]) -> dict[str, Any]:
    """Return the content of chi.json for a set whose runs are all finished.

    The content is strict JSON: an infinite isotropy z is null, with its
    sign and reason under ``isotropy_z_status``.

    ``plan`` is what :func:`main` planned for the set (``out``,
    ``productions``, ``fields``, ``options``, with the production's
    ``temperature`` among the options). A log that cannot be read raises
    FormatError, a run with fewer than two kept rows ValidationError.
    """
    options, fields = plan["options"], plan["fields"]
    order: dict[str, list[list[float]]] = {name: [] for name in CHI_DIRECTIONS}
    halves: dict[str, list[Any]] = {name: [] for name in CHI_DIRECTIONS}
    residual: dict[str, list[Any]] = {name: [] for name in CHI_DIRECTIONS}
    temperatures = []
    for production in plan["productions"]:
        name = direction_name(production.number)
        runs = [
            run_summary(
                run_directory(plan["out"], production.replica.name, h) / "log.lammps",
                CHI_DIRECTIONS[name],
                options["discard"],
            )
            for h in fields
        ]
        order[name].append([run["order"] for run in runs])
        halves[name].append([run["order_halves"] for run in runs])
        residual[name].append([run["residual"] for run in runs])
        temperatures += [run["temperature"] for run in runs]
    result = chi_from_response(fields, order["axis"], order["diagonal"])
    z, z_status = finite_or_null(result.isotropy_z, ISOTROPY_INFINITE)
    report: dict[str, Any] = {
        "schema": CHI_SCHEMA,
        "chi": _json(result.chi),
        "isotropy_z": z,
        "isotropy_z_status": z_status,
        "temperature": temperature_check(temperatures, options["temperature"]),
    }
    for name, fit in (("axis", result.axis), ("diagonal", result.diagonal)):
        report[name] = _direction_report(
            fit, fields, np.asarray(halves[name]), np.asarray(residual[name])
        )
        report[name]["parents"] = [
            production.replica.name
            for production in plan["productions"]
            if direction_name(production.number) == name
        ]
        report[name]["direction"] = list(CHI_DIRECTIONS[name])
    report |= {
        "fields": fields,
        "options": options,
        "conventions": {
            "field": ALIGNING_FIELD,
            "strengths": CHI_FIELD_STRENGTHS,
            "chi": CHI_RESPONSE,
            "combination": CHI_COMBINATION,
            "seed_scheme": SEED_SCHEME,
        },
    }
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """Run the response runs of every set and write each set's chi.json."""
    ap = _parser()
    a = ap.parse_args(argv)
    configure_logging(a.verbose)
    _check_values(ap, a)
    failed = False
    with stop_on_sigterm():  # SLURM's warning stops the runs too (D-125)
        for set_dir in a.sets:
            try:
                _run_set(a, set_dir)
            except (PolyequilError, OSError) as exc:  # D-150
                print(f"{set_dir}: {exc}", file=sys.stderr, flush=True)
                failed = True
    if failed:
        raise SystemExit(1)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _run_set(a: argparse.Namespace, set_dir: Path) -> None:
    """Plan, lock, record the options, run, analyse and write one set's chi.json.

    The lock is taken before the options are recorded, so that a second
    invocation on the same output directory is refused before it records
    anything (D-040). The chi.json of an earlier invocation is then removed,
    so that it does not outlive a failure to replace it (D-149).
    """
    plan = _plan(a, set_dir.resolve())
    with output_lock(plan["out"]):
        _record_options(plan["out"] / "options.json", plan["options"])
        (plan["out"] / "chi.json").unlink(missing_ok=True)
        todo = _commands(a, plan)
        if plan["unfinished"]:
            print(plan["unfinished"], flush=True)
        print(
            f"{set_dir}: {len(plan['productions'])} parents x "
            f"{len(plan['fields'])} "
            f"fields, {len(todo)} runs to do, {plan['nsteps']} steps each",
            flush=True,
        )
        done = map_runs(_run, todo, a.jobs or default_jobs())
        if not all(done):
            raise ValidationError(f"{done.count(False)} runs failed; see their logs")
        report = analyse(plan)
        write_json(plan["out"] / "chi.json", report, strict=True)
    _print_report(set_dir, report)


def _json(estimate: Estimate | None) -> dict[str, float] | None:
    """Return an estimate as a JSON object, or None."""
    if estimate is None:
        return None
    return {"value": float(estimate.value), "error": float(estimate.error)}


def _direction_report(
    fit: ResponseFit,
    fields: Sequence[float],
    halves: NDArray[np.float64],
    residual: NDArray[np.float64],
) -> dict[str, Any]:
    """Return one direction's fit and checks; halves (R, H, 2), residual (R, H, 6)."""
    first = response_fit(fields, halves[:, :, 0]).per_replica
    second = response_fit(fields, halves[:, :, 1]).per_replica
    # The undriven part of the order tensor, per parent: its mean over the
    # fields, and its slope against h. The mean alone cannot see a response
    # along a wrong axis, which is odd in h and cancels (DEFECTS.md D-018).
    mean = residual.mean(axis=1)
    slope = np.stack(
        [fit_response(fields, residual[:, :, k], degree=1)[:, 1] for k in range(6)],
        axis=1,
    )
    return {
        "chi": _json(fit.chi),
        "chi_per_parent": fit.per_replica.tolist(),
        "order_at_zero_field": _json(fit.offset),
        "curvature": _json(fit.curvature),
        "chi_cubic_fit": _json(fit.chi_cubic),
        "chi_weakest_pair": _json(fit.chi_pair),
        "chi_second_half_minus_first": _across_parents(second - first),
        "undriven_order": _across_parents(mean)
        | {"components": list(TENSOR_COMPONENTS)},
        "undriven_response": _across_parents(slope)
        | {"components": list(TENSOR_COMPONENTS)},
    }


def _across_parents(values: NDArray[np.float64]) -> dict[str, Any]:
    """Return the mean and standard error over the first axis, as JSON values."""
    error = values.std(axis=0, ddof=1) / math.sqrt(values.shape[0])
    return {"value": values.mean(axis=0).tolist(), "error": error.tolist()}


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    ap = argparse.ArgumentParser(
        prog="polyequil-chi",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_set_arguments(ap)
    _add_measurement_arguments(ap)
    _add_run_arguments(ap)
    add_verbose_argument(ap)
    return ap


def _add_set_arguments(ap: argparse.ArgumentParser) -> None:
    """Add the sets to measure and which of their temperatures."""
    ap.add_argument(
        "sets",
        nargs="+",
        type=Path,
        metavar="SET",
        help="run-set directories of polyequil-kg, polyequil-grest or "
        "polyequil-hsu-kremer (holding rep*/)",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=None,
        metavar="T",
        help="which of the set's temperatures to measure at; needed for a set "
        "with several (a stepwise history)",
    )


def _add_measurement_arguments(ap: argparse.ArgumentParser) -> None:
    """Add the options that say what is measured (recorded with the result)."""
    ap.add_argument(
        "--strengths",
        nargs="+",
        type=float,
        default=None,
        metavar="H",
        help="field strengths, epsilon, at most the temperature; each runs "
        "with both signs, plus h = 0 (default: "
        f"{' '.join(map(str, CHI_DEFAULT_FIELD_OVER_T))} times the temperature)",
    )
    ap.add_argument(
        "--discard",
        type=float,
        default=DISCARD,
        metavar="TAU",
        help="time dropped after the field is switched on: a few "
        "Rouse times of the chains (default: %(default)s, for Kremer-Grest "
        "chains of N = 50 at T = 1 only)",
    )
    ap.add_argument(
        "--run-time",
        type=float,
        default=RUN_TIME,
        metavar="TAU",
        help="time kept after the discard (default: %(default)s)",
    )
    ap.add_argument(
        "--ktheta",
        type=float,
        default=None,
        help="bending stiffness; must be the set's (default: kappa of the "
        "parents' seeds.json; needed only for replicas that record none)",
    )
    ap.add_argument(
        "--dt",
        type=float,
        default=None,
        help="timestep, tau; must be the production's (default: the set's)",
    )
    ap.add_argument(
        "--root-seed",
        type=int,
        default=0,
        help="root of the Langevin seeds (default: %(default)s)",
    )
    ap.add_argument(
        "--segment-bonds",
        type=int,
        default=1,
        metavar="N",
        help="bonds spanned by one segment of the field, n_s; compare chi "
        "with S_Q(0) of the same segment_bonds (default: %(default)s)",
    )


def _add_run_arguments(ap: argparse.ArgumentParser) -> None:
    """Add the options that say how the runs are made."""
    ap.add_argument(
        "--plugin",
        type=Path,
        default=None,
        metavar="FILE",
        help="orient_field_plugin.so: use the C++ fix instead of the Python field",
    )
    ap.add_argument("--lammps", default="lmp", help="LAMMPS command (default: lmp)")
    ap.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="simultaneous LAMMPS runs (default: one per available core)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory (default: <set>/chi, or <set>/chi/T<temperature> "
        "for a model with a thermal history; one set only)",
    )


def _check_values(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Exit with a usage error on a bad option, a missing tool or package."""
    if a.strengths is not None:
        if not all(math.isfinite(s) and s > 0.0 for s in a.strengths):
            ap.error(f"--strengths must be positive and finite, got {a.strengths}")
        a.strengths = sorted({round_strength(s) for s in a.strengths})
    if a.ktheta is not None and not math.isfinite(a.ktheta):
        ap.error(f"--ktheta must be finite, got {a.ktheta}")
    for name in ("discard", "run_time", "dt"):
        value = getattr(a, name)
        if value is None:  # --dt left out: the set's timestep
            continue
        if (
            not math.isfinite(value)
            or value < 0.0
            or (name != "discard" and value == 0)
        ):
            least = ">= 0" if name == "discard" else "positive"
            ap.error(f"--{name.replace('_', '-')} must be {least}, got {value}")
    if a.root_seed < 0:
        ap.error(f"--root-seed must be >= 0, got {a.root_seed}")
    if a.segment_bonds < 1:
        ap.error(f"--segment-bonds must be >= 1, got {a.segment_bonds}")
    if a.jobs is not None and a.jobs < 1:
        ap.error(f"--jobs must be >= 1, got {a.jobs}")
    if a.out is not None and len(a.sets) > 1:
        ap.error(
            "--out takes one set; the default is <set>/chi for each, and "
            "<set>/chi/T<temperature> for a set with a thermal history"
        )
    if a.plugin is not None and not a.plugin.is_file():
        ap.error(f"--plugin: no such file: {a.plugin}")
    a.lammps = checked_lammps(ap, a.lammps)  # runs start in their own dirs (D-107)
    _, words = lammps_info(shlex.split(a.lammps))
    # No package list: not checked (a wrapper script, say); LAMMPS will report.
    missing = {"MOLECULE", "PLUGIN" if a.plugin else "PYTHON"} - words
    if words and missing:
        ap.error(f"{a.lammps!r} lacks the LAMMPS package {', '.join(sorted(missing))}")


def _productions(a: argparse.Namespace, set_dir: Path) -> list[runset.Production]:
    """Return the set's finished productions: two or more per field direction.

    Raises ValidationError if there are fewer.
    """
    found = runset.productions(set_dir, a.temperature)
    names = [direction_name(p.number) for p in found]
    counts = {name: names.count(name) for name in CHI_DIRECTIONS}
    if min(counts.values()) < MIN_PARENTS:
        raise ValidationError(
            f"found {len(found)} finished replicas ({runset.RESTART} of the "
            f"production): {counts['axis']} with an even number and "
            f"{counts['diagonal']} with an odd one; need at least {MIN_PARENTS} of "
            "each, one field direction each"
        )
    return found


def _strengths(a: argparse.Namespace, temperature: float) -> list[float]:
    """Return the strengths to run: --strengths within the cap, or the defaults.

    The cap is on h / T (conventions.CHI_MAX_FIELD_OVER_T), so it needs the
    set's temperature; a strength beyond it raises ValidationError.
    """
    if a.strengths is None:
        return default_strengths(temperature)
    cap = CHI_MAX_FIELD_OVER_T * temperature
    if max(a.strengths) > cap:
        raise ValidationError(
            f"--strengths must be at most {cap:g} (h / T <= "
            f"{CHI_MAX_FIELD_OVER_T:g} at T = {temperature:g}), got {a.strengths}"
        )
    return list(a.strengths)


def _plan(a: argparse.Namespace, set_dir: Path) -> dict[str, Any]:
    """Return what to run for one set; refuse a set that cannot be run.

    Nothing is written: the caller records the options (``options``) under
    the output directory's lock.
    """
    found = _productions(a, set_dir)
    first = found[0]
    timestep = runset.timestep(found, a.dt)
    ktheta = runset.kappa(found, a.ktheta)
    strengths = _strengths(a, first.temperature)
    options = {
        "strengths": strengths, "run_time": a.run_time, "discard": a.discard,
        "dt": timestep, "ktheta": ktheta, "root_seed": a.root_seed,
        "segment_bonds": a.segment_bonds, "model": first.model,
        "temperature": first.temperature,
    }  # fmt: skip
    assert tuple(options) == RECORDED_OPTIONS, "one value per recorded option"
    out = (a.out or runset.output_directory(set_dir / "chi", first)).resolve()
    # read before anything is recorded: a set whose force field or restart
    # files cannot be run is refused without leaving an options.json
    forcefield = [
        runset.forcefield_variables(p, ktheta, LAMMPS_VARIABLES) for p in found
    ]
    restarts = [runset.lammps_path(p.directory / runset.RESTART) for p in found]
    unfinished = runset.unfinished_note(set_dir, a.temperature)
    return {
        "out": out,
        "productions": found,
        "unfinished": unfinished,
        "forcefield": forcefield,
        "restarts": restarts,
        "fields": field_strengths(strengths),
        "options": options,
        "nsteps": round((a.discard + a.run_time) / timestep),
    }


def _record_options(path: Path, options: dict[str, Any]) -> None:
    """Write the options of a set's first invocation, or refuse other ones.

    polyequil._run.record_options, with the strengths of a record rounded as
    the present ones are (D-054) and the options added later filled in.
    """

    def rounded(recorded: dict[str, Any]) -> dict[str, Any]:
        try:
            strengths = [round_strength(s) for s in recorded["strengths"]]
        except (KeyError, TypeError, ValidationError):
            raise ValidationError(
                f"{path} records no list of field strengths; use another --out"
            ) from None
        return recorded | {"strengths": strengths}

    record_options(path, options, defaults=OPTIONS_ADDED_LATER, normalise=rounded)


def _log_head(run: Path) -> str:
    """Return the start of a run's log (empty if there is none).

    A production log has some 1e5 thermo rows; the plugin message is near its
    top.
    """
    log = run / "log.lammps"
    if not log.exists():
        return ""
    with log.open("rb") as stream:
        return stream.read(LOG_HEAD).decode(errors="replace")


def _finished(run: Path) -> bool:
    """Return whether a run completed with a field that can be trusted.

    The shared rule (polyequil._run.finished_run: the closing line, and exit
    status 0 recorded, or none for a run made before it was kept; D-240),
    and a run whose plugin was built for another LAMMPS version is never
    finished: it is not analysed and is run again (DEFECTS.md D-015).
    """
    return finished_run(run) and PLUGIN_MISMATCH not in _log_head(run)


def _commands(
    a: argparse.Namespace, plan: dict[str, Any]
) -> list[tuple[Path, list[str]]]:
    """Return (directory, LAMMPS command) of every run that is not finished."""
    options = plan["options"]
    todo = []
    pairs = zip(plan["productions"], plan["forcefield"], plan["restarts"], strict=True)
    for production, forcefield, restart in pairs:
        assert not set(forcefield) & set(LAMMPS_VARIABLES), "refused in _plan"
        number = production.number
        nx, ny, nz = CHI_DIRECTIONS[direction_name(number)]
        for k, strength in enumerate(plan["fields"]):
            run = run_directory(plan["out"], production.replica.name, strength)
            if _finished(run):
                continue
            values = {
                "restart": restart,
                "h": repr(strength), "nx": nx, "ny": ny, "nz": nz, "here": HERE,
                "lseed": langevin_seed(
                    options["root_seed"], number, k, production.stage
                ),
                "nsteps": plan["nsteps"], "dt": repr(options["dt"]),
                "thermoevery": THERMO_EVERY, "nseg": options["segment_bonds"],
                "fieldfix": "plugin" if a.plugin else "python",
                "plugin": a.plugin.resolve() if a.plugin else "none",
                "temp": repr(production.temperature),
                "tdamp": repr(production.damping),
            }  # fmt: skip
            assert tuple(values) == LAMMPS_VARIABLES, "one value per variable"
            command = lammps_command(
                a.lammps, HERE / "response.in", values | forcefield
            )
            todo.append((run, command))
    return todo


def _run(task: tuple[Path, list[str]]) -> bool:
    """Run one LAMMPS command in its directory; return whether it finished."""
    run, command = task
    if run_lammps(run, command) is None:
        return False
    if PLUGIN_MISMATCH in _log_head(run):
        print(
            f"{run}: the plugin was built for another LAMMPS version than the one "
            "that loaded it; rebuild it against this version's source",
            file=sys.stderr,
            flush=True,
        )
    return _finished(run)


def _print_report(set_dir: Path, report: dict[str, Any]) -> None:
    """Print the result and the checks of one set."""

    def text(entry: dict[str, float] | None) -> str:
        return (
            "n/a" if entry is None else f"{entry['value']:.5g} +/- {entry['error']:.2g}"
        )

    print(f"{set_dir}: chi = {text(report['chi'])}", flush=True)
    for name in CHI_DIRECTIONS:
        d = report[name]
        print(
            f"  {name:8s} chi = {text(d['chi'])}; "
            f"cubic fit {text(d['chi_cubic_fit'])}; "
            f"weakest pair {text(d['chi_weakest_pair'])}; second half minus first "
            f"{text(d['chi_second_half_minus_first'])}; order at h = 0 "
            f"{text(d['order_at_zero_field'])}",
            flush=True,
        )
    for name in CHI_DIRECTIONS:
        undriven = report[name]["undriven_response"]
        worst = int(np.argmax(np.abs(undriven["value"])))
        print(
            f"  {name:8s} largest undriven response (zero by symmetry): "
            f"{undriven['value'][worst]:.2g} +/- {undriven['error'][worst]:.2g} "
            f"({undriven['components'][worst]})",
            flush=True,
        )
    t = report["temperature"]
    z = from_finite_or_null(report["isotropy_z"], report["isotropy_z_status"])
    print(
        f"  axis minus diagonal: z = {z:.2f}; kinetic temperature "
        f"{t['mean']:.4f} (runs: {t['min']:.4f} to {t['max']:.4f})",
        flush=True,
    )
    warning = temperature_warning(t)
    if warning:
        print(f"  {warning}", flush=True)


if __name__ == "__main__":
    main()
