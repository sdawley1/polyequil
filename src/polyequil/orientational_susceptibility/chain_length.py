"""
chi(N) extrapolated from a series of chain lengths (prototype).

For entangled melts chi cannot be measured by response: their orientation
relaxes as slowly as the equilibration being diagnosed (``docs/design.md``
section 3, item 8). The comparison is then against chi(N) extrapolated from
the brute-force chain lengths, each measured by ``polyequil-chi``.

The model is chi(N) = chi_inf + sum_p a_p N^(-p), N the number of beads per
chain, fitted by weighted least squares with weights 1 / se^2 from each
set's error (``conventions.CHI_CHAIN_LENGTH``). Errors come from the input
errors and are multiplied by max(1, sqrt(chi2 / dof)), so a poor fit widens
them and a good one never narrows them; a chi2 probability below
``conventions.CHI_EXTRAPOLATION_SIGNIFICANCE`` is reported as
``inconsistent``, and a fit with as many parameters as points (two chain
lengths for the default 1/N) as ``unchecked: dof = 0``, since nothing tests
its form. The other forms of ``conventions.CHI_EXTRAPOLATION_FORMS`` are
always fitted too, and the largest difference of their value from the
chosen form's is reported as ``form_spread``, beside the statistical error
and never added to it. Every default here is provisional.

Interpolation is refused: a target N below the largest measured one is
taken for a typo rather than answered.

``polyequil-chi-extrapolate`` reads the chi.json of several run sets that
differ only in N and writes the extrapolation as strict JSON.

Usage:
    polyequil-chi-extrapolate runs/N10 runs/N20 runs/N40 --target-n inf --out x.json
    polyequil-chi-extrapolate runs/grest_N* --temperature 0.6 --target-n 500 --out y
    polyequil-chi-extrapolate runs/N* --target-n inf --out z.json --form "1/sqrt(N)"

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import itertools
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import NDArray
from scipy import stats

# ----- local -----
from polyequil._run import finite_or_null, read_json, write_json
from polyequil.conventions import (
    CHI_CHAIN_LENGTH,
    CHI_EXTRAPOLATION_DEFAULT_FORM,
    CHI_EXTRAPOLATION_FORMS,
    CHI_EXTRAPOLATION_SIGNIFICANCE,
)
from polyequil.errors import PolyequilError, ValidationError
from polyequil.indices import Estimate
from polyequil.io.lammps import read_data
from polyequil.melts import runset
from polyequil.orientational_susceptibility.driver import OPTIONS_ADDED_LATER, RECORD

# ============================================================
# CONSTANTS
# ============================================================

FloatArray = NDArray[np.float64]

FORMS: dict[str, tuple[float, ...]] = CHI_EXTRAPOLATION_FORMS
DEFAULT_FORM: str = CHI_EXTRAPOLATION_DEFAULT_FORM
# The normal matrix of the column-scaled whitened design is singular to
# rounding beyond this condition number (cond(B)^2 = cond(B^T B)).
MAX_CONDITION: float = 1e12
CHECKED = "checked"
UNCHECKED = "unchecked: dof = 0"
SCHEMA = 1  # of the command's record
# What the sets of one series must share; they differ in N only.
MATCHED_OPTIONS: tuple[str, ...] = ("model", "temperature", "ktheta", "segment_bonds")
PROVISIONAL = (
    "prototype: the form, the weights, the inflation of the errors and the "
    "significance level are provisional defaults (docs/design.md section 3, "
    "item 8)"
)
TARGET_INFINITE = "the extrapolation is to infinite chain length"

# ============================================================
# TYPES
# ============================================================


@dataclass(frozen=True, slots=True, eq=False)
class ChainLengthFit:
    """One form of chi(N) fitted to a chain-length series.

    Parameters
    ----------
    form : str
        Its name in ``conventions.CHI_EXTRAPOLATION_FORMS``.
    powers : tuple[float, ...]
        The powers p of the terms a_p N^(-p), P of them.
    coefficients : FloatArray
        chi_inf, then one a_p per power; shape (1 + P,), read-only.
    covariance : FloatArray
        Their covariance from the input errors, not scaled; shape
        (1 + P, 1 + P), read-only.
    chi2 : float
        Sum of the squared weighted residuals; 0.0 when ``dof`` is 0.
    dof : int
        Points less parameters, K - 1 - P.
    p_value : float | None
        Upper tail probability of ``chi2`` with ``dof`` degrees of freedom;
        None when ``dof`` is 0, where nothing tests the form.
    scale : float
        max(1, sqrt(chi2 / dof)), the factor every reported error carries;
        1.0 when ``dof`` is 0.
    chi_infinity : Estimate
        chi_inf, with its error multiplied by ``scale``.
    chi_target : Estimate
        The fit at the target N, its error multiplied by ``scale``; equal to
        ``chi_infinity`` for an infinite target.

    Examples
    --------
    Built by :func:`fit_chain_length`:

    >>> from polyequil.indices import Estimate
    >>> fit = fit_chain_length([10, 20, 40], Estimate([0.2, 0.25, 0.275], 0.01))
    >>> round(float(fit.chi_infinity.value), 12), fit.dof, fit.scale
    (0.3, 1, 1.0)
    """

    form: str
    powers: tuple[float, ...]
    coefficients: FloatArray
    covariance: FloatArray
    chi2: float
    dof: int
    p_value: float | None
    scale: float
    chi_infinity: Estimate
    chi_target: Estimate


@dataclass(frozen=True, slots=True, eq=False)
class ChainLengthExtrapolation:
    """chi at a target chain length, from the chosen form and the others.

    Parameters
    ----------
    target_n : float
        The chain length extrapolated to; may be ``math.inf``.
    fit : ChainLengthFit
        The chosen form; ``fit.chi_target`` is the result.
    alternatives : dict[str, ChainLengthFit]
        Every other form that the series can fit.
    skipped : dict[str, str]
        Every other form that it cannot (too few points or distinct N, or a
        fit singular to rounding), with the reason.
    form_spread : float | None
        Largest absolute difference of an alternative's ``chi_target`` from
        the chosen one; None if there is no alternative. A systematic
        reported beside the error, not added to it.
    reach : float
        ``target_n`` over the largest measured N; may be ``math.inf``.
    status : str
        ``"checked"``, ``"unchecked: dof = 0"`` or ``"inconsistent: p = ..."``
        (p below ``conventions.CHI_EXTRAPOLATION_SIGNIFICANCE``).

    Examples
    --------
    Built by :func:`chi_extrapolation`:

    >>> import math
    >>> from polyequil.indices import Estimate
    >>> result = chi_extrapolation(
    ...     [10, 20], Estimate([0.2, 0.25], 0.01), target_n=math.inf
    ... )
    >>> result.status, sorted(result.alternatives), sorted(result.skipped)
    ('unchecked: dof = 0', ['1/sqrt(N)', 'constant'], ['1/N + 1/N^2'])
    """

    target_n: float
    fit: ChainLengthFit
    alternatives: dict[str, ChainLengthFit]
    skipped: dict[str, str]
    form_spread: float | None
    reach: float
    status: str


# ============================================================
# PUBLIC API
# ============================================================


def fit_chain_length(
    chain_lengths: Sequence[float],
    chi: Estimate,
    *,
    form: str = DEFAULT_FORM,
    target_n: float = math.inf,
) -> ChainLengthFit:
    """Fit chi(N) = chi_inf + sum_p a_p N^(-p) by weighted least squares.

    Parameters
    ----------
    chain_lengths : Sequence[float]
        N, beads per chain, of each point; finite, at least 2.
    chi : Estimate
        chi of each point and its standard error, shape (K,); the errors
        give the weights 1 / se^2 and must be positive.
    form : str
        A name of ``conventions.CHI_EXTRAPOLATION_FORMS`` (default
        ``"1/N"``, provisional).
    target_n : float
        Where ``chi_target`` is evaluated: at least the largest N, or
        ``math.inf`` (the default).

    Returns
    -------
    ChainLengthFit
        The coefficients, their covariance, the goodness of fit, and chi_inf
        and chi at ``target_n`` with errors multiplied by the scale
        max(1, sqrt(chi2 / dof)).

    Raises
    ------
    ValidationError
        If ``chi`` is not an Estimate of one value per chain length, or a
        value is not finite; a chain length is not a real number, finite and
        at least 2; an error is not positive; ``form`` is unknown;
        ``target_n`` is NaN or below the largest N; there are fewer points
        or distinct N than parameters; or the fit is singular to rounding
        (condition number of its normal matrix above 1e12).

    Examples
    --------
    chi = 0.3 - 1 / N at three lengths, extrapolated to N = 100:

    >>> from polyequil.indices import Estimate
    >>> fit = fit_chain_length(
    ...     [10, 20, 40], Estimate([0.2, 0.25, 0.275], 0.01), target_n=100.0
    ... )
    >>> [round(float(c), 12) for c in fit.coefficients]
    [0.3, -1.0]
    >>> round(float(fit.chi_target.value), 12)
    0.29
    """
    powers = _powers(form)
    n, y, sigma = _series(chain_lengths, chi)
    _check_target(target_n, n)
    return _fit(n, y, sigma, form, powers, target_n)


def chi_extrapolation(
    chain_lengths: Sequence[float],
    chi: Estimate,
    *,
    target_n: float,
    form: str = DEFAULT_FORM,
) -> ChainLengthExtrapolation:
    """Extrapolate chi to a chain length, with every form fitted beside it.

    Parameters
    ----------
    chain_lengths : Sequence[float]
        N, beads per chain, of each point; finite, at least 2.
    chi : Estimate
        chi of each point and its standard error, shape (K,).
    target_n : float
        The chain length to extrapolate to: at least the largest N, or
        ``math.inf``.
    form : str
        The chosen form (default ``"1/N"``, provisional).

    Returns
    -------
    ChainLengthExtrapolation
        The chosen fit, whose ``chi_target`` goes into
        :func:`~polyequil.indices.orientational_index`; the alternatives,
        their spread, the reach and the status.

    Raises
    ------
    ValidationError
        Under the conditions of :func:`fit_chain_length` for the chosen
        form. An alternative that cannot be fitted is listed in ``skipped``.

    Examples
    --------
    >>> import math
    >>> from polyequil.indices import Estimate, orientational_index
    >>> chi = chi_extrapolation(
    ...     [10, 20, 40], Estimate([0.2, 0.25, 0.275], 0.01), target_n=math.inf
    ... ).fit.chi_target
    >>> index = orientational_index(Estimate(0.3, 0.01), temperature=1.0, chi=chi)
    >>> abs(round(float(index.value), 12))
    0.0
    """
    chosen = fit_chain_length(chain_lengths, chi, form=form, target_n=target_n)
    alternatives: dict[str, ChainLengthFit] = {}
    skipped: dict[str, str] = {}
    for name in FORMS:
        if name == form:
            continue
        try:
            alternatives[name] = fit_chain_length(
                chain_lengths, chi, form=name, target_n=target_n
            )
        except ValidationError as error:
            skipped[name] = str(error)
    value = float(chosen.chi_target.value)
    spreads = [abs(float(a.chi_target.value) - value) for a in alternatives.values()]
    longest = float(np.max(np.asarray(chain_lengths, dtype=np.float64)))
    return ChainLengthExtrapolation(
        target_n=float(target_n),
        fit=chosen,
        alternatives=alternatives,
        skipped=skipped,
        form_spread=max(spreads) if spreads else None,
        reach=float(target_n) / longest,
        status=_status(chosen),
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Extrapolate chi from the chi.json of several run sets; write the record."""
    a = _parser().parse_args(argv)
    try:
        records = sorted(
            (_read_set(set_dir, a.temperature) for set_dir in a.sets),
            key=lambda record: int(record["chain_length"]),
        )
        _check_sets(records)
        result = chi_extrapolation(
            [r["chain_length"] for r in records],
            Estimate(
                np.asarray([r["chi"][0] for r in records], dtype=np.float64),
                np.asarray([r["chi"][1] for r in records], dtype=np.float64),
            ),
            target_n=a.target_n,
            form=a.form,
        )
        report = _report(records, result, a.form)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(a.out, report, strict=True)
    except (PolyequilError, OSError) as exc:
        print(f"polyequil-chi-extrapolate: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None
    _print_report(result, a.form)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _powers(form: str) -> tuple[float, ...]:
    """Return the powers of a form; raise ValidationError for an unknown one."""
    if form not in FORMS:
        raise ValidationError(f"unknown form {form!r}; known: {sorted(FORMS)}")
    return FORMS[form]


def _series(
    chain_lengths: Sequence[float], chi: Estimate
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return N, chi and its errors as (K,) arrays, checked."""
    if not isinstance(chi, Estimate):
        raise ValidationError(f"chi must be an Estimate, got {type(chi).__name__}")
    if any(isinstance(n, bool | np.bool_) for n in chain_lengths):
        raise ValidationError(f"chain lengths must be numbers, got {chain_lengths!r}")
    try:
        n: FloatArray = np.asarray(chain_lengths, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"chain lengths must be numbers: {exc}") from None
    y: FloatArray = np.atleast_1d(np.asarray(chi.value, dtype=np.float64))
    if n.ndim != 1 or y.shape != n.shape:
        raise ValidationError(
            f"{n.size} chain lengths for chi of shape {np.shape(chi.value)}: "
            "one chi per chain length"
        )
    if not np.all(np.isfinite(n)) or np.any(n < 2.0):
        raise ValidationError(
            f"chain lengths must be finite and at least 2, got {n.tolist()}"
        )
    if not np.all(np.isfinite(y)):
        raise ValidationError(f"chi must be finite, got {y.tolist()}")
    sigma: FloatArray = np.array(np.broadcast_to(chi.error, y.shape), dtype=np.float64)
    if np.any(sigma <= 0.0):
        raise ValidationError(
            f"the errors of chi must be positive (they are weights 1 / se^2), "
            f"got {sigma.tolist()}"
        )
    return n, y, sigma


def _check_target(target_n: float, n: FloatArray) -> None:
    """Refuse a target that is NaN or below the largest N (interpolation)."""
    target = float(target_n)
    longest = float(np.max(n))
    if math.isnan(target) or target < longest:
        raise ValidationError(
            f"target_n must be at least the largest chain length "
            f"{longest:g} (this extrapolates), got {target}"
        )


def _row(n: float | FloatArray, powers: tuple[float, ...]) -> FloatArray:
    """Return the design row(s) (1, N^-p1, ...); N = inf gives (1, 0, ...)."""
    n_array = np.asarray(n, dtype=np.float64)
    columns = [np.ones_like(n_array)] + [n_array ** (-p) for p in powers]
    row: FloatArray = np.stack(columns, axis=-1)
    return row


def _fit(
    n: FloatArray,
    y: FloatArray,
    sigma: FloatArray,
    form: str,
    powers: tuple[float, ...],
    target_n: float,
) -> ChainLengthFit:
    """Solve the weighted fit; the inputs are checked."""
    parameters = 1 + len(powers)
    if n.size < parameters or np.unique(n).size < parameters:
        few = "points" if n.size < parameters else "distinct chain lengths"
        raise ValidationError(
            f"fewer points than parameters: form {form!r} has {parameters}, "
            f"the series {n.size} points and {np.unique(n).size} distinct "
            f"chain lengths ({few} too few)"
        )
    whitened = _row(n, powers) / sigma[:, np.newaxis]
    # Columns scaled to unit length, so that the condition number measures
    # collinearity, not the size of N^-p.
    norms = np.linalg.norm(whitened, axis=0)
    scaled = whitened / norms
    condition = float(np.linalg.cond(scaled)) ** 2
    if not math.isfinite(condition) or condition > MAX_CONDITION:
        raise ValidationError(
            f"form {form!r} on chain lengths {n.tolist()} is singular to "
            f"rounding (condition number {condition:.3g} > {MAX_CONDITION:g})"
        )
    solution = np.linalg.lstsq(scaled, y / sigma, rcond=None)[0]
    coefficients: FloatArray = np.asarray(solution / norms, dtype=np.float64)
    covariance: FloatArray = np.linalg.inv(scaled.T @ scaled) / np.outer(norms, norms)
    dof = int(n.size - parameters)
    residual = (y - _row(n, powers) @ coefficients) / sigma
    chi2 = float(residual @ residual) if dof > 0 else 0.0
    p_value = float(stats.chi2.sf(chi2, dof)) if dof > 0 else None
    scale = max(1.0, math.sqrt(chi2 / dof)) if dof > 0 else 1.0
    coefficients.setflags(write=False)
    covariance.setflags(write=False)
    return ChainLengthFit(
        form=form,
        powers=powers,
        coefficients=coefficients,
        covariance=covariance,
        chi2=chi2,
        dof=dof,
        p_value=p_value,
        scale=scale,
        chi_infinity=_at(_row(math.inf, powers), coefficients, covariance, scale),
        chi_target=_at(_row(float(target_n), powers), coefficients, covariance, scale),
    )


def _at(
    row: FloatArray, coefficients: FloatArray, covariance: FloatArray, scale: float
) -> Estimate:
    """Return the fit at one design row with its error times ``scale``."""
    variance = max(0.0, float(row @ covariance @ row))
    return Estimate(
        np.asarray(float(row @ coefficients)), np.asarray(scale * math.sqrt(variance))
    )


def _status(fit: ChainLengthFit) -> str:
    """Return checked, unchecked (dof = 0) or inconsistent (p below the level)."""
    if fit.p_value is None:
        return UNCHECKED
    if fit.p_value < CHI_EXTRAPOLATION_SIGNIFICANCE:
        return f"inconsistent: p = {fit.p_value:.3g}"
    return CHECKED


def _target_n(text: str) -> float:
    """Parse --target-n: a number of at least 2, or inf."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if math.isnan(value) or value < 2.0:
        raise argparse.ArgumentTypeError(
            f"--target-n must be a chain length of at least 2 or inf, got {text!r}"
        )
    return value


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    ap = argparse.ArgumentParser(
        prog="polyequil-chi-extrapolate",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "sets",
        nargs="+",
        type=Path,
        metavar="SET",
        help="run-set directories measured by polyequil-chi, one per chain length",
    )
    ap.add_argument(
        "--target-n",
        type=_target_n,
        required=True,
        metavar="N",
        help="chain length to extrapolate to, at least the largest measured; inf",
    )
    ap.add_argument(
        "--out", type=Path, required=True, metavar="FILE", help="JSON record"
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=None,
        metavar="T",
        help="which of the sets' temperatures; needed for sets with several",
    )
    ap.add_argument(
        "--form",
        choices=sorted(FORMS),
        default=DEFAULT_FORM,
        help=f"the form of chi(N) (default {DEFAULT_FORM!r}, provisional)",
    )
    return ap


def _read_set(set_dir: Path, temperature: float | None) -> dict[str, Any]:
    """Return a set's N, chi, error and options from its chi.json.

    Raises ValidationError, prefixed with the set, if it has no finished
    production, no readable record with a chi, chains of several lengths, or
    a record at another temperature than its production.
    """
    try:
        found = runset.productions(set_dir, temperature)
        if not found:
            raise ValidationError(f"no finished production ({runset.RESTART})")
        path = runset.output_directory(set_dir / RECORD[0], found[0]) / RECORD[1]
        record = read_json(path)
        if record is None:
            raise ValidationError(
                f"no readable {path}; measure the set with polyequil-chi first"
            )
        chi = _recorded_chi(record, path)
        options = OPTIONS_ADDED_LATER | (record.get("options") or {})
        if "ktheta" not in options:
            raise ValidationError(f"{path} records no ktheta among its options")
        if options["temperature"] != found[0].temperature:
            raise ValidationError(
                f"{path} is at temperature {options['temperature']!r}, the "
                f"production at {found[0].temperature!r}"
            )
        lengths: set[int] = set()
        for production in found:
            topology = read_data(production.replica / "initial.data").topology
            lengths |= {int(k) for k in topology.chain_lengths}
        if len(lengths) != 1:
            raise ValidationError(
                f"chains of several lengths {sorted(lengths)}; one N per set"
            )
    except PolyequilError as exc:
        raise ValidationError(f"{set_dir}: {exc}") from None
    return {
        "set": set_dir,
        "record": path,
        "chain_length": lengths.pop(),
        "chi": chi,
        "options": {key: options[key] for key in MATCHED_OPTIONS},
    }


def _recorded_chi(record: dict[str, Any], path: Path) -> tuple[float, float]:
    """Return (chi, error) of a chi.json; refuse a null or unusable one."""
    entry = record.get("chi")
    value = entry.get("value") if isinstance(entry, dict) else None
    error = entry.get("error") if isinstance(entry, dict) else None
    numbers = all(
        isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)
        for x in (value, error)
    )
    if not numbers or float(error) <= 0.0:  # type: ignore[arg-type]
        raise ValidationError(
            f"{path} holds no chi with a finite value and a positive error: {entry!r}"
        )
    return float(value), float(error)  # type: ignore[arg-type]


def _check_sets(records: list[dict[str, Any]]) -> None:
    """Refuse sets that differ in anything but N, or share an N."""
    first = records[0]
    for other in records[1:]:
        for key in MATCHED_OPTIONS:
            if other["options"][key] != first["options"][key]:
                raise ValidationError(
                    f"{first['set']} and {other['set']} differ in {key}: "
                    f"{first['options'][key]!r} and {other['options'][key]!r}"
                )
    for before, after in itertools.pairwise(records):
        if before["chain_length"] == after["chain_length"]:
            raise ValidationError(
                f"{before['set']} and {after['set']} have the same chain length "
                f"N = {before['chain_length']}; the sets must differ in N"
            )


def _fit_json(fit: ChainLengthFit) -> dict[str, Any]:
    """Return a fit as strict JSON values."""
    return {
        "form": fit.form,
        "powers": list(fit.powers),
        "coefficients": fit.coefficients.tolist(),
        "covariance": fit.covariance.tolist(),
        "chi2": fit.chi2,
        "dof": fit.dof,
        "p_value": fit.p_value,
        "scale": fit.scale,
        "chi_infinity": _estimate_json(fit.chi_infinity),
        "chi_target": _estimate_json(fit.chi_target),
    }


def _estimate_json(estimate: Estimate) -> dict[str, float]:
    """Return a scalar estimate as a JSON object."""
    return {"value": float(estimate.value), "error": float(estimate.error)}


def _report(
    records: list[dict[str, Any]], result: ChainLengthExtrapolation, form: str
) -> dict[str, Any]:
    """Return the command's record: strict JSON, an infinite target as null."""
    target, target_status = finite_or_null(result.target_n, TARGET_INFINITE)
    reach, reach_status = finite_or_null(result.reach, TARGET_INFINITE)
    return {
        "schema": SCHEMA,
        "provisional": PROVISIONAL,
        "sets": [
            {
                "set": str(r["set"]),
                "record": str(r["record"]),
                "chain_length": r["chain_length"],
                "chi": {"value": r["chi"][0], "error": r["chi"][1]},
            }
            for r in records
        ],
        "options": records[0]["options"],
        "target_n": target,
        "target_n_status": target_status,
        "form": form,
        "fit": _fit_json(result.fit),
        "alternatives": {k: _fit_json(v) for k, v in result.alternatives.items()},
        "skipped": result.skipped,
        "form_spread": result.form_spread,
        "reach": reach,
        "reach_status": reach_status,
        "status": result.status,
        "conventions": {"chain_length": CHI_CHAIN_LENGTH},
    }


def _print_report(result: ChainLengthExtrapolation, form: str) -> None:
    """Print one line per form, the spread, and a warning unless checked."""
    target = f"N = {result.target_n:g}"
    for name, fit in [(form, result.fit), *result.alternatives.items()]:
        p = "n/a" if fit.p_value is None else f"{fit.p_value:.3g}"
        print(
            f"{name:12s} chi({target}) = {float(fit.chi_target.value):.5g} +/- "
            f"{float(fit.chi_target.error):.2g}; chi2 = {fit.chi2:.3g} for "
            f"{fit.dof} dof, p = {p}, scale {fit.scale:.3g}"
            + ("  (chosen)" if name == form else ""),
            flush=True,
        )
    for name, reason in result.skipped.items():
        print(f"{name:12s} not fitted: {reason}", flush=True)
    spread = "n/a" if result.form_spread is None else f"{result.form_spread:.2g}"
    print(
        f"status: {result.status}; spread over the forms {spread} (not in the "
        f"error); reach {result.reach:.3g} x the longest chain",
        flush=True,
    )
    if result.status != CHECKED:
        print(f"WARNING: the extrapolation is {result.status}", flush=True)


if __name__ == "__main__":
    main()
