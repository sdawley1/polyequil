"""
chi(N) extrapolated from a series of chain lengths (prototype).

For entangled melts chi cannot be measured by response: their orientation
relaxes as slowly as the equilibration being diagnosed (``docs/design.md``
section 3, item 8). The comparison is then against chi(N) extrapolated from
the brute-force chain lengths, each measured by ``polyequil-chi``.

The model is chi = chi_inf + sum_p a_p M^(-p) in M = N - n_s, the segments
per chain (N beads, n_s bonds per segment), since chi is normalised per
segment and its chain-end correction is of order 1/M. It is fitted by
weighted least squares, with weights 1 / se^2 from each set's error or one
pooled relative error (``conventions.CHI_CHAIN_LENGTH``). Errors come from
the input errors and are multiplied by max(1, sqrt(chi2 / dof)), so a poor
fit widens them and a good one never narrows them.

What the record claims is graded, because a chi2 test on three or four
chain lengths has little power against another plausible form:

- ``inconsistent: p = ...`` when the chi2 probability is below
  ``conventions.CHI_EXTRAPOLATION_SIGNIFICANCE`` (nominal for exact errors);
- ``unchecked: dof = 0`` when the fit has as many parameters as points
  (two chain lengths for the default 1/N): nothing tests its form;
- ``form-limited: ...`` when another form that the data do not reject
  (dof > 0, p at least the level) differs by more than
  ``conventions.CHI_EXTRAPOLATION_FORM_ERRORS`` errors: the data cannot tell
  the forms apart, and the spread is the honest systematic;
- ``consistent: p = ...`` otherwise: the test did not reject the form; it
  did not prove it.

The other forms of ``conventions.CHI_EXTRAPOLATION_FORMS`` are always fitted.
The largest difference of a form the data do not reject from the chosen
value is ``form_spread``, reported beside the statistical error and never
added to it unless asked (``ChainLengthExtrapolation.chi(systematic=True)``).
The constant form's probability says whether any N dependence is resolved.
Every default here is provisional.

Interpolation is refused: a target N below the largest measured one is
taken for a typo rather than answered. The target should be the N of the
melt being diagnosed: the chi there is common to every melt of that N, so
its error does not count as independent between them.

``polyequil-chi-extrapolate`` reads the chi.json of several run sets that
differ only in N and writes the extrapolation as strict JSON, with each
set's chain length, parents, density, run options and its own checks
(plateau, isotropy, nonlinearity), and a warning for every check that
fails. The sets must agree in model, temperature, k_theta, segment length,
and for Kremer-Grest in density (that of an NPT model varies with N and is
recorded only). ``--out`` must not be inside a set; an existing file is
replaced only with ``--force``.

Usage:
    polyequil-chi-extrapolate runs/N10 runs/N20 runs/N40 --target-n inf --out x.json
    polyequil-chi-extrapolate runs/grest_N* --temperature 0.6 --target-n 500 --out y
    polyequil-chi-extrapolate runs/N* --target-n inf --out z.json --weights pooled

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
from polyequil._run import (
    add_verbose_argument,
    configure_logging,
    finite_or_null,
    read_json,
    write_json,
)
from polyequil.conventions import (
    CHI_CHAIN_LENGTH,
    CHI_EXTRAPOLATION_CHECK_Z,
    CHI_EXTRAPOLATION_DEFAULT_FORM,
    CHI_EXTRAPOLATION_DEFAULT_WEIGHTS,
    CHI_EXTRAPOLATION_FORM_ERRORS,
    CHI_EXTRAPOLATION_FORMS,
    CHI_EXTRAPOLATION_MIN_PARENTS,
    CHI_EXTRAPOLATION_SIGNIFICANCE,
    CHI_EXTRAPOLATION_WEIGHTS,
)
from polyequil.errors import PolyequilError, ValidationError
from polyequil.indices import Estimate
from polyequil.io.lammps import read_data
from polyequil.melts import runset
from polyequil.orientational_susceptibility.driver import (
    CHI_SCHEMA,
    OPTIONS_ADDED_LATER,
    RECORD,
)

# ============================================================
# CONSTANTS
# ============================================================

FloatArray = NDArray[np.float64]

FORMS: dict[str, tuple[float, ...]] = CHI_EXTRAPOLATION_FORMS
DEFAULT_FORM: str = CHI_EXTRAPOLATION_DEFAULT_FORM
WEIGHTS: tuple[str, ...] = CHI_EXTRAPOLATION_WEIGHTS
DEFAULT_WEIGHTS: str = CHI_EXTRAPOLATION_DEFAULT_WEIGHTS
# The normal matrix of the column-scaled whitened design is singular to
# rounding beyond this condition number (cond(B)^2 = cond(B^T B)).
MAX_CONDITION: float = 1e12
UNCHECKED = "unchecked: dof = 0"
SCHEMA = 2  # of the command's record (1 claimed "checked"; D-218)
# What the sets of one series must share; they differ in N only.
MATCHED_OPTIONS: tuple[str, ...] = ("model", "temperature", "ktheta", "segment_bonds")
# How each set was measured, recorded and not compared: each set is in its
# own linear regime and run long enough for its own N, which its checks test.
RUN_OPTIONS: tuple[str, ...] = ("strengths", "run_time", "discard", "dt")
DIRECTIONS: tuple[str, ...] = ("axis", "diagonal")
# Relative difference of beads per volume beyond which two Kremer-Grest sets
# are not one series (their boxes are written to a few digits).
DENSITY_TOLERANCE: float = 1e-3
PROVISIONAL = (
    "prototype: the form, the fit variable, the weights, the inflation of the "
    "errors, the significance level and the thresholds of the warnings are "
    "provisional defaults (docs/design.md section 3, item 8)"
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
        The powers p of the terms a_p M^(-p), P of them.
    segment_bonds : int
        n_s: the fit variable is M = N - n_s (0 fits in N itself).
    weights : str
        ``"inverse-variance"`` or ``"pooled"``.
    coefficients : FloatArray
        chi_inf, then one a_p per power; shape (1 + P,), read-only.
    covariance : FloatArray
        Their covariance from the (weighted) errors, not scaled; shape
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
    >>> fit = fit_chain_length([11, 21, 41], Estimate([0.2, 0.25, 0.275], 0.01))
    >>> round(float(fit.chi_infinity.value), 12), fit.dof, fit.scale
    (0.3, 1, 1.0)
    """

    form: str
    powers: tuple[float, ...]
    segment_bonds: int
    weights: str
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
        The chain length (beads) extrapolated to; may be ``math.inf``.
    fit : ChainLengthFit
        The chosen form; ``fit.chi_target`` is the result.
    alternatives : dict[str, ChainLengthFit]
        Every other form that the series can fit.
    skipped : dict[str, str]
        Every other form that it cannot (too few points or distinct N, or a
        fit singular to rounding), with the reason.
    form_differences : dict[str, float]
        Each alternative's ``chi_target`` less the chosen one.
    form_spread : float | None
        Largest absolute difference over the alternatives that the data do
        not reject (dof > 0 and p at least the level); None if there is
        none. A systematic reported beside the error, not added to it.
    form_spread_from : str | None
        The form that sets ``form_spread``.
    n_dependence_p : float | None
        p of the constant form: below the level, an N dependence is
        resolved; None if it has no degree of freedom.
    reach : float
        ``target_n`` over the largest measured N; may be ``math.inf``.
    status : str
        ``"inconsistent: p = ..."``, ``"unchecked: dof = 0"``,
        ``"form-limited: ..."`` or ``"consistent: p = ..."`` (module
        docstring).
    warnings : tuple[str, ...]
        One line for each reason not to take the value at its error.

    Examples
    --------
    Built by :func:`chi_extrapolation`:

    >>> import math
    >>> from polyequil.indices import Estimate
    >>> result = chi_extrapolation(
    ...     [11, 21], Estimate([0.2, 0.25], 0.01), target_n=math.inf
    ... )
    >>> result.status, sorted(result.alternatives), sorted(result.skipped)
    ('unchecked: dof = 0', ['1/sqrt(N)', 'constant'], ['1/N + 1/N^2'])
    """

    target_n: float
    fit: ChainLengthFit
    alternatives: dict[str, ChainLengthFit]
    skipped: dict[str, str]
    form_differences: dict[str, float]
    form_spread: float | None
    form_spread_from: str | None
    n_dependence_p: float | None
    reach: float
    status: str
    warnings: tuple[str, ...]

    def chi(self, *, systematic: bool = False) -> Estimate:
        """Return chi at the target, for :func:`~polyequil.indices.orientational_index`.

        With ``systematic=True`` the error is ``hypot(error, form_spread)``,
        the conservative choice; without, the statistical error alone.
        Raises ValidationError for ``systematic=True`` when no alternative
        that the data do not reject measures the systematic.

        Examples
        --------
        >>> import math
        >>> from polyequil.indices import Estimate
        >>> result = chi_extrapolation(
        ...     [11, 21, 41], Estimate([0.2, 0.25, 0.275], 0.01), target_n=math.inf
        ... )
        >>> result.chi() is result.fit.chi_target
        True
        """
        if not systematic:
            return self.fit.chi_target
        if self.form_spread is None:
            raise ValidationError(
                "no alternative form that the data do not reject (dof > 0): the "
                "systematic of the form is not measured"
            )
        error = math.hypot(float(self.fit.chi_target.error), self.form_spread)
        return Estimate(np.asarray(float(self.fit.chi_target.value)), np.asarray(error))


# ============================================================
# PUBLIC API
# ============================================================


def fit_chain_length(
    chain_lengths: Sequence[float],
    chi: Estimate,
    *,
    form: str = DEFAULT_FORM,
    target_n: float = math.inf,
    segment_bonds: int = 1,
    weights: str = DEFAULT_WEIGHTS,
) -> ChainLengthFit:
    """Fit chi = chi_inf + sum_p a_p M^(-p), M = N - n_s, by weighted least squares.

    Parameters
    ----------
    chain_lengths : Sequence[float]
        N, beads per chain, of each point; real numbers, finite, at least 2,
        at least two of them.
    chi : Estimate
        chi of each point and its standard error, shape (K,); the errors
        must be positive.
    form : str
        A name of ``conventions.CHI_EXTRAPOLATION_FORMS`` (default
        ``"1/N"``, provisional).
    target_n : float
        Where ``chi_target`` is evaluated, in beads: at least the largest N,
        or ``math.inf`` (the default).
    segment_bonds : int
        n_s, bonds per segment of the measured chi: the fit variable is
        M = N - n_s (default 1, one-bond segments; 0 fits in N; provisional).
    weights : str
        ``"inverse-variance"`` (1 / se^2, the default) or ``"pooled"`` (one
        relative error, the rms of the points', so sigma_k = r chi_k; chi
        must then be positive).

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
        value is not finite; the chain lengths are not a sequence of at
        least two real numbers, finite and at least 2; an error is not
        positive; ``form`` or ``weights`` is unknown; ``segment_bonds`` is
        not an integer from 0 to one less than the shortest N; ``target_n``
        is not a real number, is NaN or below the largest N; pooled weights
        meet a chi that is not positive; there are fewer points or distinct
        N than parameters; or the fit is singular to rounding (condition
        number of its normal matrix above 1e12).

    Examples
    --------
    chi = 0.3 - 1 / (N - 1) at three lengths, extrapolated to N = 101:

    >>> from polyequil.indices import Estimate
    >>> fit = fit_chain_length(
    ...     [11, 21, 41], Estimate([0.2, 0.25, 0.275], 0.01), target_n=101.0
    ... )
    >>> [round(float(c), 12) for c in fit.coefficients]
    [0.3, -1.0]
    >>> round(float(fit.chi_target.value), 12)
    0.29
    """
    powers = _powers(form)
    n, y, sigma = _series(chain_lengths, chi, weights)
    shift = _segment_bonds(segment_bonds, n)
    target = _check_target(target_n, n)
    coefficients, covariance = _solve(n, shift, y, sigma, form, powers)
    dof = int(n.size - 1 - len(powers))
    residual = (y - _row(n - shift, powers) @ coefficients) / sigma
    chi2 = float(residual @ residual) if dof > 0 else 0.0
    scale = max(1.0, math.sqrt(chi2 / dof)) if dof > 0 else 1.0
    return ChainLengthFit(
        form=form,
        powers=powers,
        segment_bonds=shift,
        weights=weights,
        coefficients=coefficients,
        covariance=covariance,
        chi2=chi2,
        dof=dof,
        p_value=float(stats.chi2.sf(chi2, dof)) if dof > 0 else None,
        scale=scale,
        chi_infinity=_at(_row(math.inf, powers), coefficients, covariance, scale),
        chi_target=_at(_row(target - shift, powers), coefficients, covariance, scale),
    )


def chi_extrapolation(
    chain_lengths: Sequence[float],
    chi: Estimate,
    *,
    target_n: float,
    form: str = DEFAULT_FORM,
    segment_bonds: int = 1,
    weights: str = DEFAULT_WEIGHTS,
) -> ChainLengthExtrapolation:
    """Extrapolate chi to a chain length, with every form fitted beside it.

    Parameters
    ----------
    chain_lengths : Sequence[float]
        N, beads per chain, of each point.
    chi : Estimate
        chi of each point and its standard error, shape (K,).
    target_n : float
        The chain length to extrapolate to: at least the largest N, or
        ``math.inf``. It should be the N of the melt being diagnosed.
    form : str
        The chosen form (default ``"1/N"``, provisional).
    segment_bonds : int
        n_s of the measured chi; the fit is in M = N - n_s (default 1).
    weights : str
        ``"inverse-variance"`` (default) or ``"pooled"``.

    Returns
    -------
    ChainLengthExtrapolation
        The chosen fit, the alternatives, their differences and spread over
        the forms the data do not reject, the constant form's test of an N
        dependence, the reach, the status and the warnings.
        :meth:`ChainLengthExtrapolation.chi` is the value for
        :func:`~polyequil.indices.orientational_index`.

    Raises
    ------
    ValidationError
        Under the conditions of :func:`fit_chain_length` for the chosen
        form. An alternative that cannot be fitted is listed in ``skipped``.

    Examples
    --------
    Read the status before using the value:

    >>> import math
    >>> from polyequil.indices import Estimate, orientational_index
    >>> result = chi_extrapolation(
    ...     [11, 21, 41, 81], Estimate([0.2, 0.25, 0.275, 0.2875], 0.001),
    ...     target_n=math.inf,
    ... )
    >>> result.status.split(":")[0], result.warnings
    ('consistent', ())
    >>> index = orientational_index(
    ...     Estimate(0.3, 0.01), temperature=1.0, chi=result.chi(systematic=True)
    ... )
    >>> abs(round(float(index.value), 12))
    0.0
    """
    options: dict[str, Any] = {
        "target_n": target_n,
        "segment_bonds": segment_bonds,
        "weights": weights,
    }
    chosen = fit_chain_length(chain_lengths, chi, form=form, **options)
    alternatives: dict[str, ChainLengthFit] = {}
    skipped: dict[str, str] = {}
    for name in FORMS:
        if name == form:
            continue
        try:
            alternatives[name] = fit_chain_length(
                chain_lengths, chi, form=name, **options
            )
        except ValidationError as error:
            skipped[name] = str(error)
    longest = float(np.max(np.asarray(chain_lengths, dtype=np.float64)))
    return _extrapolation(chosen, alternatives, skipped, float(target_n), longest)


def main(argv: Sequence[str] | None = None) -> None:
    """Extrapolate chi from the chi.json of several run sets; write the record."""
    ap = _parser()
    a = ap.parse_args(argv)
    configure_logging(a.verbose)
    try:
        _check_out(a.out, a.sets, force=a.force)
    except ValidationError as exc:
        ap.error(str(exc))
    try:
        result, report = _extrapolate(a)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(a.out, report, strict=True)
    except (PolyequilError, OSError) as exc:
        print(f"polyequil-chi-extrapolate: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None
    _print_report(result, a.form, report["warnings"])


# ============================================================
# PRIVATE HELPERS: the fit
# ============================================================


def _powers(form: str) -> tuple[float, ...]:
    """Return the powers of a form; raise ValidationError for an unknown one."""
    if not isinstance(form, str) or form not in FORMS:
        raise ValidationError(f"unknown form {form!r}; known: {sorted(FORMS)}")
    return FORMS[form]


def _lengths(chain_lengths: Sequence[float]) -> FloatArray:
    """Return the chain lengths as a (K,) array: K >= 2 real numbers >= 2."""
    if isinstance(chain_lengths, str | bytes) or not isinstance(
        chain_lengths, Sequence | np.ndarray
    ):
        raise ValidationError(
            f"chain lengths must be a sequence of numbers, got {chain_lengths!r}"
        )
    items = list(chain_lengths)
    if any(
        isinstance(x, bool | np.bool_)
        or not isinstance(x, int | float | np.integer | np.floating)
        for x in items
    ):
        raise ValidationError(f"chain lengths must be real numbers, got {items!r}")
    try:
        n: FloatArray = np.asarray(items, dtype=np.float64)
    except OverflowError:
        raise ValidationError(f"a chain length is too large: {items!r}") from None
    if n.ndim != 1 or n.size < 2:
        raise ValidationError(f"at least two chain lengths are needed, got {items!r}")
    if not np.all(np.isfinite(n)) or np.any(n < 2.0):
        raise ValidationError(
            f"chain lengths must be finite and at least 2, got {n.tolist()}"
        )
    return n


def _series(
    chain_lengths: Sequence[float], chi: Estimate, weights: str
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return N, chi and the errors that weight it, as (K,) arrays, checked."""
    if not isinstance(chi, Estimate):
        raise ValidationError(f"chi must be an Estimate, got {type(chi).__name__}")
    if not isinstance(weights, str) or weights not in WEIGHTS:
        raise ValidationError(f"unknown weights {weights!r}; known: {list(WEIGHTS)}")
    n = _lengths(chain_lengths)
    y: FloatArray = np.atleast_1d(np.asarray(chi.value, dtype=np.float64))
    if y.shape != n.shape:
        raise ValidationError(
            f"{n.size} chain lengths for chi of shape {np.shape(chi.value)}: "
            "one chi per chain length"
        )
    if not np.all(np.isfinite(y)):
        raise ValidationError(f"chi must be finite, got {y.tolist()}")
    sigma: FloatArray = np.array(np.broadcast_to(chi.error, y.shape), dtype=np.float64)
    if np.any(sigma <= 0.0):
        raise ValidationError(
            f"the errors of chi must be positive (they are weights 1 / se^2), "
            f"got {sigma.tolist()}"
        )
    if weights == "pooled":
        if np.any(y <= 0.0):
            raise ValidationError(
                f"pooled weights use relative errors, so chi must be positive, "
                f"got {y.tolist()}"
            )
        sigma = math.sqrt(float(np.mean((sigma / y) ** 2))) * y
    return n, y, sigma


def _segment_bonds(segment_bonds: int, n: FloatArray) -> int:
    """Return n_s, an integer from 0 to one less than the shortest N."""
    shortest = float(np.min(n))
    if (
        isinstance(segment_bonds, bool)
        or not isinstance(segment_bonds, int | np.integer)
        or not 0 <= segment_bonds <= shortest - 1.0
    ):
        raise ValidationError(
            f"segment_bonds must be an integer from 0 to {shortest - 1.0:g} (the "
            f"shortest chain's bonds), got {segment_bonds!r}"
        )
    return int(segment_bonds)


def _check_target(target_n: float, n: FloatArray) -> float:
    """Return the target as a float; refuse a non-number, NaN or interpolation."""
    longest = float(np.max(n))
    try:
        if isinstance(target_n, bool):
            raise TypeError
        target = float(target_n)
    except (TypeError, ValueError, OverflowError):
        raise ValidationError(
            f"target_n must be a real number or inf, got {target_n!r}"
        ) from None
    if math.isnan(target) or target < longest:
        raise ValidationError(
            f"target_n must be at least the largest chain length "
            f"{longest:g} (this extrapolates), got {target}"
        )
    return target


def _row(m: float | FloatArray, powers: tuple[float, ...]) -> FloatArray:
    """Return the design row(s) (1, M^-p1, ...); M = inf gives (1, 0, ...)."""
    m_array = np.asarray(m, dtype=np.float64)
    columns = [np.ones_like(m_array)] + [m_array ** (-p) for p in powers]
    row: FloatArray = np.stack(columns, axis=-1)
    return row


def _solve(
    n: FloatArray,
    shift: int,
    y: FloatArray,
    sigma: FloatArray,
    form: str,
    powers: tuple[float, ...],
) -> tuple[FloatArray, FloatArray]:
    """Return the coefficients and their covariance; the inputs are checked."""
    parameters = 1 + len(powers)
    if n.size < parameters or np.unique(n).size < parameters:
        few = "points" if n.size < parameters else "distinct chain lengths"
        raise ValidationError(
            f"fewer points than parameters: form {form!r} has {parameters}, "
            f"the series {n.size} points and {np.unique(n).size} distinct "
            f"chain lengths ({few} too few)"
        )
    # Errors relative to the smallest, and columns scaled to unit length, so
    # that the condition number measures collinearity, not the size of the
    # errors or of M^-p.
    smallest = float(np.min(sigma))
    relative = sigma / smallest
    whitened = _row(n - shift, powers) / relative[:, np.newaxis]
    norms = np.linalg.norm(whitened, axis=0)
    scaled = whitened / norms
    condition = float(np.linalg.cond(scaled)) ** 2
    if not math.isfinite(condition) or condition > MAX_CONDITION:
        raise ValidationError(
            f"form {form!r} on chain lengths {n.tolist()} with errors "
            f"{sigma.tolist()} is singular to rounding (condition number "
            f"{condition:.3g} > {MAX_CONDITION:g}): chain lengths too close "
            "together or errors too unequal"
        )
    solution = np.linalg.lstsq(scaled, y / relative, rcond=None)[0]
    coefficients: FloatArray = np.asarray(solution / norms, dtype=np.float64)
    inverse = np.linalg.inv(scaled.T @ scaled) / np.outer(norms, norms)
    covariance: FloatArray = np.asarray(inverse * smallest**2, dtype=np.float64)
    coefficients.setflags(write=False)
    covariance.setflags(write=False)
    return coefficients, covariance


def _at(
    row: FloatArray, coefficients: FloatArray, covariance: FloatArray, scale: float
) -> Estimate:
    """Return the fit at one design row with its error times ``scale``."""
    variance = max(0.0, float(row @ covariance @ row))
    return Estimate(
        np.asarray(float(row @ coefficients)), np.asarray(scale * math.sqrt(variance))
    )


def _admissible(fit: ChainLengthFit) -> bool:
    """Return whether the data test a form and do not reject it."""
    return fit.p_value is not None and fit.p_value >= CHI_EXTRAPOLATION_SIGNIFICANCE


def _extrapolation(
    chosen: ChainLengthFit,
    alternatives: dict[str, ChainLengthFit],
    skipped: dict[str, str],
    target: float,
    longest: float,
) -> ChainLengthExtrapolation:
    """Return the extrapolation: differences, spread, status and warnings."""
    value = float(chosen.chi_target.value)
    differences = {
        name: float(fit.chi_target.value) - value for name, fit in alternatives.items()
    }
    admissible = {
        name: abs(differences[name])
        for name, fit in alternatives.items()
        if _admissible(fit)
    }
    spread_from = max(admissible, key=admissible.__getitem__) if admissible else None
    constant = chosen if chosen.form == "constant" else alternatives.get("constant")
    status, warnings = _status(chosen, admissible, alternatives)
    return ChainLengthExtrapolation(
        target_n=target,
        fit=chosen,
        alternatives=alternatives,
        skipped=skipped,
        form_differences=differences,
        form_spread=None if spread_from is None else admissible[spread_from],
        form_spread_from=spread_from,
        n_dependence_p=None if constant is None else constant.p_value,
        reach=target / longest,
        status=status,
        warnings=warnings,
    )


def _status(
    chosen: ChainLengthFit,
    admissible: dict[str, float],
    alternatives: dict[str, ChainLengthFit],
) -> tuple[str, tuple[str, ...]]:
    """Return the status and the warnings of an extrapolation."""
    error = float(chosen.chi_target.error)
    limit = CHI_EXTRAPOLATION_FORM_ERRORS * error
    rivals = sorted(
        ((d, name) for name, d in admissible.items() if d > limit), reverse=True
    )
    warnings = [
        f"the form {name!r}, which the data do not reject (p = "
        f"{alternatives[name].p_value:.3g}), differs by {d:.3g}, "
        f"{d / error if error > 0 else math.inf:.3g} errors"
        for d, name in rivals
    ]
    p = chosen.p_value
    if p is None:
        status = UNCHECKED
        warnings.insert(
            0, "unchecked: as many parameters as points, nothing tests the form"
        )
    elif p < CHI_EXTRAPOLATION_SIGNIFICANCE:
        status = f"inconsistent: p = {p:.3g}"
        warnings.insert(0, f"inconsistent: the form {chosen.form!r} has p = {p:.3g}")
    elif rivals:
        status = f"form-limited: {rivals[0][1]} differs by {rivals[0][0]:.3g}"
    else:
        status = f"consistent: p = {p:.3g}"
    return status, tuple(warnings)


# ============================================================
# PRIVATE HELPERS: the command
# ============================================================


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
        help="chain length to extrapolate to, at least the largest measured, or "
        "inf; the N of the melt being diagnosed",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        metavar="FILE",
        help="JSON record; not inside a set, and new unless --force",
    )
    ap.add_argument(
        "--force", action="store_true", help="replace an existing --out file"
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
    ap.add_argument(
        "--weights",
        choices=list(WEIGHTS),
        default=DEFAULT_WEIGHTS,
        help=f"1 / se^2 of each set, or one pooled relative error (default "
        f"{DEFAULT_WEIGHTS!r}, provisional; pooled is safer with few parents)",
    )
    add_verbose_argument(ap)
    return ap


def _check_out(out: Path, sets: Sequence[Path], *, force: bool) -> None:
    """Refuse an --out in a set, a directory, or an existing file unless forced.

    D-217: an --out at a set's chi.json replaced the measurement.
    """
    target = out.resolve()
    for set_dir in sets:
        if target.is_relative_to(set_dir.resolve()):
            raise ValidationError(
                f"--out {out} is inside the set {set_dir}; write it elsewhere"
            )
    if target.is_dir():
        raise ValidationError(f"--out {out} is a directory")
    if target.exists() and not force:
        raise ValidationError(f"--out {out} exists; give --force to replace it")


def _extrapolate(
    a: argparse.Namespace,
) -> tuple[ChainLengthExtrapolation, dict[str, Any]]:
    """Read the sets, check them, extrapolate; return the result and record."""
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
        segment_bonds=int(records[0]["options"]["segment_bonds"]),
        weights=a.weights,
    )
    return result, _report(records, result, a.form)


def _read_set(set_dir: Path, temperature: float | None) -> dict[str, Any]:
    """Return a set's N, chi, options, parents, checks and density.

    Raises ValidationError, prefixed with the set, if it has no finished
    production, no readable record with a chi and options, a record of
    another model or temperature than its production, chains of several
    lengths, or a data file that cannot be read.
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
        options = _recorded_options(record, path)
        _check_production(options, path, found[0])
        n, density = _production_facts(found)
    except (PolyequilError, OSError, ValueError) as exc:
        message = " ".join(str(exc).split())  # one line
        raise ValidationError(f"{set_dir}: {message}") from None
    return {
        "set": set_dir,
        "record": path,
        "chain_length": n,
        "segments": n - int(options["segment_bonds"]),
        "chi": chi,
        "options": {key: options[key] for key in MATCHED_OPTIONS},
        "run": {key: options[key] for key in RUN_OPTIONS},
        "parents": _parents(record),
        "checks": _set_checks(record),
        "density": density,
    }


def _number(value: object) -> float | None:
    """Return a recorded number as a finite float, or None if it is not one."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _recorded_chi(record: dict[str, Any], path: Path) -> tuple[float, float]:
    """Return (chi, error) of a chi.json.

    A schema of the future, or a chi that is not a finite value with a
    positive error, raises ValidationError.
    """
    schema = record.get("schema")
    if schema is not None and (
        isinstance(schema, bool) or not isinstance(schema, int) or schema > CHI_SCHEMA
    ):
        raise ValidationError(
            f"{path} has schema {schema!r}; this command reads up to {CHI_SCHEMA}"
        )
    entry = record.get("chi")
    value = _number(entry.get("value")) if isinstance(entry, dict) else None
    error = _number(entry.get("error")) if isinstance(entry, dict) else None
    if value is None or error is None or error <= 0.0:
        raise ValidationError(
            f"{path} holds no chi with a finite value and a positive error"
        )
    return value, error


def _recorded_options(record: dict[str, Any], path: Path) -> dict[str, Any]:
    """Return a chi.json's options, those added later filled in.

    Options that are not an object, or a model, temperature, ktheta or
    segment length that is not one, raise ValidationError.
    """
    options = record.get("options")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValidationError(f"{path}: options must be a JSON object, got {options!r}")
    merged = OPTIONS_ADDED_LATER | options
    ktheta, temperature = _number(merged.get("ktheta")), _number(merged["temperature"])
    if ktheta is None:
        raise ValidationError(
            f"{path} records no finite ktheta: {merged.get('ktheta')!r}"
        )
    if temperature is None or not isinstance(merged["model"], str):
        raise ValidationError(
            f"{path} records no model and temperature: {merged['model']!r}, "
            f"{merged['temperature']!r}"
        )
    bonds = _number(merged["segment_bonds"])
    if bonds is None or bonds != int(bonds) or bonds < 1:
        raise ValidationError(
            f"{path} records no segment length: {merged['segment_bonds']!r}"
        )
    return {
        "model": merged["model"],
        "temperature": temperature,
        "ktheta": ktheta,
        "segment_bonds": int(bonds),
        **{key: merged.get(key) for key in RUN_OPTIONS},
    }


def _check_production(
    options: dict[str, Any], path: Path, production: runset.Production
) -> None:
    """Refuse a record whose model or temperature is not its production's (D-216)."""
    if (options["model"], options["temperature"]) != (
        production.model,
        production.temperature,
    ):
        raise ValidationError(
            f"{path} records model {options['model']!r} at temperature "
            f"{options['temperature']!r}; the production is {production.model!r} at "
            f"{production.temperature!r}"
        )


def _production_facts(found: list[runset.Production]) -> tuple[int, float | None]:
    """Return N, from every replica, and the density of the first production.

    N is read from each replica's initial.data; the density, in beads per
    sigma^3, from the first production's final.data (None if it has none).
    """
    lengths: set[int] = set()
    for production in found:
        topology = read_data(production.replica / "initial.data").topology
        lengths |= {int(k) for k in topology.chain_lengths}
    if len(lengths) != 1:
        raise ValidationError(
            f"chains of several lengths {sorted(lengths)}; one N per set"
        )
    final = found[0].directory / runset.FINAL_DATA
    if not final.exists():
        return lengths.pop(), None
    data = read_data(final)
    return lengths.pop(), data.topology.n_beads / data.box.volume


def _parents(record: dict[str, Any]) -> dict[str, int] | None:
    """Return the parents per field direction, or None if not recorded."""
    counts = {}
    for name in DIRECTIONS:
        entry = record.get(name)
        parents = entry.get("parents") if isinstance(entry, dict) else None
        if not isinstance(parents, list):
            return None
        counts[name] = len(parents)
    return counts


def _estimate(entry: object) -> tuple[float, float] | None:
    """Return a recorded {value, error} as numbers, or None."""
    if not isinstance(entry, dict):
        return None
    value, error = _number(entry.get("value")), _number(entry.get("error"))
    return None if value is None or error is None else (value, error)


def _set_checks(record: dict[str, Any]) -> dict[str, Any]:
    """Return the z of a set's own checks; None where not recorded.

    The plateau (second half less first) and the nonlinearity (cubic fit
    and weakest pair less chi) per direction, and the isotropy.
    """
    plateau: dict[str, float | None] = {}
    nonlinearity: dict[str, dict[str, float | None]] = {}
    for name in DIRECTIONS:
        entry = record.get(name)
        entry = entry if isinstance(entry, dict) else {}
        halves = _estimate(entry.get("chi_second_half_minus_first"))
        plateau[name] = _z(halves, 0.0)
        chi = _estimate(entry.get("chi"))
        nonlinearity[name] = {
            key: _z(_estimate(entry.get(f"chi_{key}")), None if chi is None else chi[0])
            for key in ("cubic_fit", "weakest_pair")
        }
    return {
        "plateau_z": plateau,
        "isotropy_z": _number(record.get("isotropy_z")),
        "nonlinearity_z": nonlinearity,
    }


def _z(estimate: tuple[float, float] | None, reference: float | None) -> float | None:
    """Return (value - reference) / error, or None if it is not defined."""
    if estimate is None or reference is None or estimate[1] <= 0.0:
        return None
    return (estimate[0] - reference) / estimate[1]


def _set_warnings(records: list[dict[str, Any]]) -> list[str]:
    """Return a warning for every set with few parents or a failed check."""
    warnings = []
    for r in records:
        name, parents = r["set"], r["parents"]
        if parents is None:
            warnings.append(f"{name}: the parents per direction are not recorded")
        elif min(parents.values()) < CHI_EXTRAPOLATION_MIN_PARENTS:
            warnings.append(
                f"{name}: {parents['axis']} and {parents['diagonal']} parents per "
                f"direction, fewer than {CHI_EXTRAPOLATION_MIN_PARENTS}: its error is "
                "itself noisy (consider --weights pooled)"
            )
        checks = r["checks"]
        named = [(f"plateau ({d})", z) for d, z in checks["plateau_z"].items()]
        named.append(("isotropy", checks["isotropy_z"]))
        named += [
            (f"nonlinearity ({d}, {key})", z)
            for d, pair in checks["nonlinearity_z"].items()
            for key, z in pair.items()
        ]
        warnings += [
            f"{name}: {check} z = {z:.3g}, beyond {CHI_EXTRAPOLATION_CHECK_Z:g}"
            for check, z in named
            if z is not None and abs(z) > CHI_EXTRAPOLATION_CHECK_Z
        ]
        if r["density"] is None:
            warnings.append(f"{name}: no {runset.FINAL_DATA}; density not known")
    return warnings


def _check_sets(records: list[dict[str, Any]]) -> None:
    """Refuse sets that share an N, or differ in anything else.

    The density of an NPT model may differ; it is recorded, not compared.
    """
    first = records[0]
    for other in records[1:]:
        for key in MATCHED_OPTIONS:
            if other["options"][key] != first["options"][key]:
                raise ValidationError(
                    f"{first['set']} and {other['set']} differ in {key}: "
                    f"{first['options'][key]!r} and {other['options'][key]!r}"
                )
        a, b = first["density"], other["density"]
        kg = first["options"]["model"] == runset.KG
        if (
            kg
            and a is not None
            and b is not None
            and abs(a - b) > DENSITY_TOLERANCE * a
        ):
            raise ValidationError(
                f"{first['set']} and {other['set']} differ in density: {a:.6g} "
                f"and {b:.6g} beads per sigma^3"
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
    kept = ("chain_length", "segments", "parents", "run", "checks", "density")
    sets = [
        {key: r[key] for key in kept}
        | {
            "set": str(r["set"]),
            "record": str(r["record"]),
            "chi": {"value": r["chi"][0], "error": r["chi"][1]},
        }
        for r in records
    ]
    return {
        "schema": SCHEMA,
        "provisional": PROVISIONAL,
        "sets": sets,
        "options": records[0]["options"],
        "weights": result.fit.weights,
        "target_n": target,
        "target_n_status": target_status,
        "form": form,
        "fit": _fit_json(result.fit),
        "alternatives": {k: _fit_json(v) for k, v in result.alternatives.items()},
        "skipped": result.skipped,
        "form_differences": result.form_differences,
        "form_spread": result.form_spread,
        "form_spread_from": result.form_spread_from,
        "n_dependence_p_value": result.n_dependence_p,
        "reach": reach,
        "reach_status": reach_status,
        "status": result.status,
        "warnings": [*result.warnings, *_set_warnings(records)],
        "conventions": {"chain_length": CHI_CHAIN_LENGTH},
    }


def _print_report(
    result: ChainLengthExtrapolation, form: str, warnings: Sequence[str]
) -> None:
    """Print one line per form, the status, and one line per warning."""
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
    resolved = (
        "n/a" if result.n_dependence_p is None else f"{result.n_dependence_p:.3g}"
    )
    print(
        f"status: {result.status}; spread over the forms not rejected {spread} "
        f"({result.form_spread_from}, not in the error); N dependence: p(constant) "
        f"= {resolved}; reach {result.reach:.3g} x the longest chain",
        flush=True,
    )
    for warning in warnings:
        print(f"WARNING: {warning}", flush=True)


if __name__ == "__main__":
    main()
