"""
Measure the orientational susceptibility of finished Kremer-Grest run sets.

chi is the response side of the orientational index X_Q = S_Q(0) / (T chi) - 1
(``docs/design.md`` sections 1 and 3, items 7 and 8), so it is measured as a
response: the slope of the mean bond order against an aligning field, never
from fluctuations.

For every replica (parent) of a run set made by polyequil-kg, this command
continues the parent from its final.restart in the field
U = -h sum_s P2(u_s . n) at h = 0 and +-each strength (response.in), with the
force field, integrator, thermostat and timestep of production, logging the
mean order tensor of the segments. A segment is one bond by default;
--segment-bonds N takes the segments of N bonds instead (bead i to bead
i + N of a chain, every i), for comparison with S_Q(0) of the same N. Each
parent's time-averaged order p(h) is then fitted by a quadratic, whose slope
at h = 0 is its chi (estimate.response_fit). Error bars come from the spread
across parents.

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
way for entangled chains (design section 3, item 8). After the field is
switched on, the first --discard tau are dropped. It must cover a few Rouse
times of the chains, since the slowest chain mode carries part of the static
response: the default, 9000 tau, is three Rouse times at N = 50,
k_theta = 1.5 (about 2800 tau from the fits of Svaneborg and Everaers,
Macromolecules 53, 1917, 2020), and is too short for longer or stiffer
chains. chi from the first and from the second half of the kept time is
reported, as a paired difference across parents. That exposes a response
still rising on the scale of the run, not one much slower than the run, and
no bias smaller than about twice the error of chi: the discard has to be
chosen from the chains' relaxation time, and this check only guards it.

Defaults. Strengths 0.05, 0.1 and 0.2: for independent bonds
<P2> = a/5 + a^2/35 - a^3/175 with a = h / T, so the quadratic fit over
+-0.2 is biased by about a^2/35, 0.1 %, while one field of 0.1 at 5000 beads
gives chi to a few percent in 1e4 tau (an estimate, not yet measured). For
the melt, a cubic fit and the weakest +-pair are reported next to chi; both
are two to five times noisier than chi, so they expose only a gross
nonlinearity.

The field runs inside LAMMPS in Python by default (field.py; PYTHON package
with NumPy, one process per run, about three times slower than no field).
--plugin FILE uses the C++ fix instead (fix_orient_field/, PLUGIN package),
which costs next to nothing.

Output, in OUT (default <set>/chi): one LAMMPS log per run in
OUT/rep<NNN>/h<strength>/, and OUT/chi.json with chi, the two directions'
fits and per-parent values, and the checks: isotropy (axis against
diagonal), nonlinearity, plateau, the order at h = 0, the part of the order
tensor the field does not drive, as its mean and as its slope against h
(both zero by symmetry), and the kinetic temperatures. Re-running skips
finished runs and repeats the analysis; a set keeps the options of its first
invocation (OUT/options.json, written before the first run), and other
options are refused.

Usage:
    polyequil-chi kg_runs/N50_k0.0_fjc
    polyequil-chi kg_runs/N50_k* --plugin build/orient_field_plugin.so --jobs 8
    polyequil-chi --help

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil.conventions import (
    ALIGNING_FIELD,
    CHI_COMBINATION,
    CHI_DIRECTIONS,
    CHI_RESPONSE,
)
from polyequil.errors import FormatError, ValidationError
from polyequil.indices import Estimate
from polyequil.io.lammps import read_log
from polyequil.kg._data import write_json
from polyequil.kg.driver import MAX_SEED, _default_jobs, _lammps_info, _read_json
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
DEFAULT_STRENGTHS: tuple[float, ...] = (0.05, 0.1, 0.2)
DISCARD: float = 9000.0  # tau dropped after the field is switched on
RUN_TIME: float = 10_000.0  # tau kept
PRODUCTION_DT: float = 0.01  # the timestep of polyequil.kg's production.in
THERMO_EVERY: int = 10  # steps between logged order tensors
MAX_STRENGTH: float = 1.0  # epsilon; far beyond any linear response
MIN_PARENTS: int = 2  # per direction: the fewest that give an error bar
# What LAMMPS logs, and nothing more, when it loads a plugin built for
# another version (PLUGIN/plugin.cpp): the run goes on with an unsafe fix.
PLUGIN_MISMATCH = "compiled for LAMMPS version"
LOG_HEAD: int = 20_000  # bytes of a log that surely hold the plugin message
LOG_TAIL: int = 500  # bytes that hold LAMMPS's closing line
# The -var names the driver passes to response.in.
LAMMPS_VARIABLES: tuple[str, ...] = (
    "parent", "h", "nx", "ny", "nz", "here", "ktheta", "lseed", "nsteps", "dt",
    "thermoevery", "nseg", "fieldfix", "plugin",
)  # fmt: skip
# Options that change the result: recorded in chi.json and compared.
RECORDED_OPTIONS: tuple[str, ...] = (
    "strengths", "run_time", "discard", "dt", "ktheta", "root_seed",
    "segment_bonds",
)  # fmt: skip
# Options added after the first sets were made, and what those sets used.
OPTIONS_ADDED_LATER: dict[str, Any] = {"segment_bonds": 1}
SEED_SCHEME = (
    "numpy SeedSequence(root_seed, spawn_key=(replica number, field index)), "
    "first uint32 mod MAX_SEED, plus 1"
)

# ============================================================
# PUBLIC API
# ============================================================


def field_strengths(strengths: Sequence[float]) -> list[float]:
    """Return every field to run, ascending: 0 and both signs of each strength.

    Examples
    --------
    >>> from polyequil.orientational_susceptibility.driver import field_strengths
    >>> field_strengths([0.1, 0.05])
    [-0.1, -0.05, 0.0, 0.05, 0.1]
    """
    return sorted({0.0, *strengths, *(-s for s in strengths)})


def replica_number(name: str) -> int:
    """Return the number in a replica directory name ``repNNN``.

    A parent's field direction and seeds follow from this number, never from
    its place among the replicas that happen to be finished (DEFECTS.md D-017).

    Raises
    ------
    ValidationError
        If the name is not ``rep`` followed by digits only.

    Examples
    --------
    >>> from polyequil.orientational_susceptibility.driver import replica_number
    >>> replica_number("rep012")
    12
    """
    match = re.fullmatch(r"rep(\d+)", name)
    if match is None:
        raise ValidationError(f"not a replica directory name (repNNN): {name!r}")
    return int(match.group(1))


def direction_name(replica: int) -> str:
    """Return the field direction of a parent: axis if its number is even.

    Examples
    --------
    >>> from polyequil.orientational_susceptibility.driver import direction_name
    >>> [direction_name(r) for r in range(3)]
    ['axis', 'diagonal', 'axis']
    """
    return ("axis", "diagonal")[replica % 2]


def langevin_seed(root_seed: int, replica: int, field_index: int) -> int:
    """Return the Langevin seed of one response run (SEED_SCHEME)."""
    sequence = np.random.SeedSequence(root_seed, spawn_key=(replica, field_index))
    return int(sequence.generate_state(1)[0]) % MAX_SEED + 1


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

    ``plan`` is what :func:`main` planned for the set (``out``, ``parents``,
    ``fields``, ``options``). A log that cannot be read raises FormatError, a
    run with fewer than two kept rows ValidationError.
    """
    options, fields = plan["options"], plan["fields"]
    order: dict[str, list[list[float]]] = {name: [] for name in CHI_DIRECTIONS}
    halves: dict[str, list[Any]] = {name: [] for name in CHI_DIRECTIONS}
    residual: dict[str, list[Any]] = {name: [] for name in CHI_DIRECTIONS}
    temperatures = []
    for parent in plan["parents"]:
        name = direction_name(replica_number(parent.name))
        runs = [
            run_summary(
                run_directory(plan["out"], parent.name, h) / "log.lammps",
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
    report: dict[str, Any] = {
        "chi": _json(result.chi),
        "isotropy_z": result.isotropy_z,
        "temperature": {
            "mean": float(np.mean(temperatures)),
            "min": float(np.min(temperatures)),
            "max": float(np.max(temperatures)),
        },
    }
    for name, fit in (("axis", result.axis), ("diagonal", result.diagonal)):
        report[name] = _direction_report(
            fit, fields, np.asarray(halves[name]), np.asarray(residual[name])
        )
        report[name]["parents"] = [
            p.name
            for p in plan["parents"]
            if direction_name(replica_number(p.name)) == name
        ]
        report[name]["direction"] = list(CHI_DIRECTIONS[name])
    report |= {
        "fields": fields,
        "options": options,
        "conventions": {
            "field": ALIGNING_FIELD,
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
    _check_values(ap, a)
    failed = False
    for set_dir in a.sets:
        try:
            plan = _plan(a, set_dir.resolve())
            todo = _commands(a, plan)
            print(
                f"{set_dir}: {len(plan['parents'])} parents x {len(plan['fields'])} "
                f"fields, {len(todo)} runs to do, {plan['nsteps']} steps each",
                flush=True,
            )
            with ThreadPoolExecutor(max_workers=a.jobs or _default_jobs()) as pool:
                done = list(pool.map(_run, todo))
            if not all(done):
                raise ValidationError(
                    f"{done.count(False)} runs failed; see their logs"
                )
            report = analyse(plan)
        except (ValidationError, FormatError) as exc:
            print(f"{set_dir}: {exc}", file=sys.stderr, flush=True)
            failed = True
            continue
        write_json(plan["out"] / "chi.json", report)
        _print_report(set_dir, report)
    if failed:
        raise SystemExit(1)


# ============================================================
# PRIVATE HELPERS
# ============================================================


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
    _add_measurement_arguments(ap)
    _add_run_arguments(ap)
    return ap


def _add_measurement_arguments(ap: argparse.ArgumentParser) -> None:
    """Add the options that say what is measured (recorded with the result)."""
    ap.add_argument(
        "sets",
        nargs="+",
        type=Path,
        metavar="SET",
        help="run-set directories of polyequil-kg (holding rep*/)",
    )
    ap.add_argument(
        "--strengths",
        nargs="+",
        type=float,
        default=None,
        metavar="H",
        help="field strengths, epsilon; each runs with both signs, "
        f"plus h = 0 (default: {' '.join(map(str, DEFAULT_STRENGTHS))})",
    )
    ap.add_argument(
        "--discard",
        type=float,
        default=DISCARD,
        metavar="TAU",
        help="time dropped after the field is switched on: a few "
        "Rouse times of the chains (default: %(default)s)",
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
        help="bending stiffness (default: kappa of the parents' seeds.json)",
    )
    ap.add_argument(
        "--dt",
        type=float,
        default=PRODUCTION_DT,
        help="timestep, tau; must be production's (default: %(default)s)",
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
        help="output directory (default: <set>/chi; one set only)",
    )


def _check_values(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Exit with a usage error on a bad option, a missing tool or package."""
    a.strengths = sorted(set(a.strengths or DEFAULT_STRENGTHS))
    if not all(0.0 < s <= MAX_STRENGTH for s in a.strengths):
        ap.error(f"--strengths must be in (0, {MAX_STRENGTH}], got {a.strengths}")
    for name in ("discard", "run_time", "dt"):
        value = getattr(a, name)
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
        ap.error("--out takes one set; the default is <set>/chi for each")
    if a.plugin is not None and not a.plugin.is_file():
        ap.error(f"--plugin: no such file: {a.plugin}")
    command = shlex.split(a.lammps)
    if not command or shutil.which(command[0]) is None:
        ap.error(f"LAMMPS not found: {a.lammps!r} (set --lammps)")
    _, words = _lammps_info(command)
    # No package list: not checked (a wrapper script, say); LAMMPS will report.
    missing = {"MOLECULE", "PLUGIN" if a.plugin else "PYTHON"} - words
    if words and missing:
        ap.error(f"{a.lammps!r} lacks the LAMMPS package {', '.join(sorted(missing))}")


def _ktheta(a: argparse.Namespace, parents: Sequence[Path]) -> float:
    """Return the bending stiffness: --ktheta, or kappa of every seeds.json."""
    if a.ktheta is not None:
        return float(a.ktheta)
    values = set()
    for parent in parents:
        try:
            values.add(float(json.loads((parent / "seeds.json").read_text())["kappa"]))
        except (OSError, ValueError, KeyError, TypeError):
            raise ValidationError(
                f"{parent}/seeds.json gives no kappa; pass --ktheta"
            ) from None
    if len(values) != 1:
        raise ValidationError(f"the replicas differ in kappa: {sorted(values)}")
    return values.pop()


def _plan(a: argparse.Namespace, set_dir: Path) -> dict[str, Any]:
    """Return what to run for one set; record its options or refuse other ones."""
    parents = sorted(p.parent for p in set_dir.glob("rep*/final.restart"))
    names = [direction_name(replica_number(p.name)) for p in parents]
    counts = {name: names.count(name) for name in CHI_DIRECTIONS}
    if min(counts.values()) < MIN_PARENTS:
        raise ValidationError(
            f"found {len(parents)} finished replicas (rep*/final.restart): "
            f"{counts['axis']} with an even number and {counts['diagonal']} with an "
            f"odd one; need at least {MIN_PARENTS} of each, one field direction each"
        )
    options = {
        "strengths": a.strengths, "run_time": a.run_time, "discard": a.discard,
        "dt": a.dt, "ktheta": _ktheta(a, parents), "root_seed": a.root_seed,
        "segment_bonds": a.segment_bonds,
    }  # fmt: skip
    assert tuple(options) == RECORDED_OPTIONS, "one value per recorded option"
    out = (a.out or set_dir / "chi").resolve()
    _record_options(out / "options.json", options)
    return {
        "out": out,
        "parents": parents,
        "fields": field_strengths(a.strengths),
        "options": options,
        "nsteps": round((a.discard + a.run_time) / a.dt),
    }


def _record_options(path: Path, options: dict[str, Any]) -> None:
    """Write the options of a set's first invocation, or refuse other ones.

    Written before any run starts, so that the runs of an invocation that
    failed or was stopped are never reused under other options (D-016).
    """
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, options)
        return
    recorded = _read_json(path)
    if recorded is None:
        raise ValidationError(
            f"{path} is not a readable JSON object; use another --out"
        )
    recorded = OPTIONS_ADDED_LATER | recorded
    changed = {
        k: (recorded.get(k), v) for k, v in options.items() if recorded.get(k) != v
    }
    if changed:
        raise ValidationError(
            f"{path} was made with other options (recorded, now): {changed}; "
            "use another --out"
        )


def _log_ends(run: Path) -> tuple[str, str]:
    """Return the start and the end of a run's log (empty if there is none).

    A production log has some 1e5 thermo rows; the plugin message is near its
    top and the closing line at its bottom.
    """
    log = run / "log.lammps"
    if not log.exists():
        return "", ""
    with log.open("rb") as stream:
        head = stream.read(LOG_HEAD)
        stream.seek(max(0, log.stat().st_size - LOG_TAIL))
        tail = stream.read()
    return head.decode(errors="replace"), tail.decode(errors="replace")


def _finished(run: Path) -> bool:
    """Return whether a run completed with a field that can be trusted.

    A run whose plugin was built for another LAMMPS version is never
    finished: it is not analysed and is run again (DEFECTS.md D-015).
    """
    head, tail = _log_ends(run)
    return "Total wall time" in tail and PLUGIN_MISMATCH not in head


def _commands(
    a: argparse.Namespace, plan: dict[str, Any]
) -> list[tuple[Path, list[str]]]:
    """Return (directory, LAMMPS command) of every run that is not finished."""
    options = plan["options"]
    todo = []
    for parent in plan["parents"]:
        number = replica_number(parent.name)
        nx, ny, nz = CHI_DIRECTIONS[direction_name(number)]
        for k, strength in enumerate(plan["fields"]):
            run = run_directory(plan["out"], parent.name, strength)
            if _finished(run):
                continue
            values = {
                "parent": parent, "h": repr(strength), "nx": nx, "ny": ny, "nz": nz,
                "here": HERE, "ktheta": repr(options["ktheta"]),
                "lseed": langevin_seed(options["root_seed"], number, k),
                "nsteps": plan["nsteps"], "dt": repr(options["dt"]),
                "thermoevery": THERMO_EVERY, "nseg": options["segment_bonds"],
                "fieldfix": "plugin" if a.plugin else "python",
                "plugin": a.plugin.resolve() if a.plugin else "none",
            }  # fmt: skip
            assert tuple(values) == LAMMPS_VARIABLES, "one value per variable"
            command = [*shlex.split(a.lammps), "-in", str(HERE / "response.in")]
            command += ["-nocite", "-screen", "none", "-log", "log.lammps"]
            for name, value in values.items():
                command += ["-var", name, str(value)]
            todo.append((run, command))
    return todo


def _run(task: tuple[Path, list[str]]) -> bool:
    """Run one LAMMPS command in its directory; return whether it finished."""
    run, command = task
    run.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(command, cwd=run, check=False)
    except OSError as exc:
        print(f"{run}: cannot start LAMMPS: {exc}", file=sys.stderr, flush=True)
        return False
    if PLUGIN_MISMATCH in _log_ends(run)[0]:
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
    print(
        f"  axis minus diagonal: z = {report['isotropy_z']:.2f}; kinetic temperature "
        f"{t['mean']:.4f} (runs: {t['min']:.4f} to {t['max']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
