"""
kappa_T from the pressures of response runs at a few densities.

Three steps, each a pure function: the mean of a logged quantity over a run
after its transient (:func:`run_average`), the bulk modulus K = dP/dln(rho)
of one parent from a polynomial fit of P against ln(rho / rho0)
(:func:`bulk_modulus`; kappa_T = 1 / K), and the reduction over parents and
ages (:func:`pool_ages`); :func:`kappa_T_from_response` does the last two in
one call, from the run means of every parent and age. The definitions are
``conventions.KAPPA_T_RESPONSE`` and ``conventions.KAPPA_T_POOLING``.
:func:`kappa_T_windows` makes the same fit over an early and the late
window of the runs, the glassy and the late-window kappa_T
(``conventions.KAPPA_T_GLASSY``), and tests whether a relaxation between
them is detected (``conventions.KAPPA_T_RELAXATION_TEST``). A test that
detects none does not show that the melt relaxed: a glass on its plateau
in both windows reads the same.

Error bars come from independent parents only (AGENTS.md rule 2): the runs
branched off one parent at several ages share its chain conformations, so
they are averaged within the parent before the spread across parents is
taken. The pooled :class:`~polyequil.indices.Estimate` is the ``kappa_t``
input of :func:`~polyequil.indices.density_index`.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from dataclasses import dataclass

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import t as student_t

# ----- local -----
from polyequil.errors import ValidationError
from polyequil.indices import Estimate

# ============================================================
# CONSTANTS
# ============================================================

# Degree of the fit of P against ln(rho / rho0). In the pilot (N = 50,
# rho = 0.85) d2P/dln(rho)^2 was about 110 against K = 22: a straight line
# through +-2 % would be 0.1 % off, a quadratic leaves only the cubic term.
FIT_DEGREE: int = 2
# Two-sided level of the paired Student t test of each age against the last.
AGE_SIGNIFICANCE: float = 0.01
# Fewest parents for a verdict of the window test [PILOT]: at the level above
# t has a quantile of 63.7 with two parents and 9.9 with three, so the test
# would accept nearly anything (DEFECTS.md D-230).
MIN_VERDICT_PARENTS: int = 4
# A difference between ages, or its spread across parents, below this fraction
# of the largest kappa_T is rounding and counts as zero.
ROUNDING_FLOOR: float = 1e-12

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class PooledCompressibility:
    """kappa_T at each age and pooled over the ages, across parents.

    Parameters
    ----------
    per_age : Estimate
        Mean and standard error across parents at each age, shape (A,).
    pooled : Estimate
        Mean and standard error across parents of each parent's mean over
        its ages (scalar).
    age_t : tuple[float, ...]
        Paired Student t statistic of each age against the last one (the
        mean over parents of the difference, over its standard error);
        0 for the last age, and for a difference that is zero in every
        parent; infinite for a nonzero difference equal in every parent.
    consistent : bool
        Whether every ``age_t`` lies inside the two-sided critical value at
        level ``AGE_SIGNIFICANCE`` with ``parent_count - 1`` degrees of
        freedom. If not, kappa_T depends on the age and ``pooled`` mixes
        different values: use ``per_age``.
    parent_count : int
        Number of independent parents, M.
    per_parent : FloatArray
        kappa_T of each parent at each age, shape (M, A), read-only.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.estimate import pool_ages
    >>> result = pool_ages([[0.044, 0.046], [0.046, 0.044], [0.045, 0.045]])
    >>> round(float(result.pooled.value), 6), result.parent_count
    (0.045, 3)
    """

    per_age: Estimate
    pooled: Estimate
    age_t: tuple[float, ...]
    consistent: bool
    parent_count: int
    per_parent: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class WindowedCompressibility:
    """kappa_T over an early (glassy) and the late window of the same runs.

    Parameters
    ----------
    glassy : PooledCompressibility
        The fit over the early window (``conventions.KAPPA_T_GLASSY``).
    late : PooledCompressibility
        The fit over the late window: what :func:`kappa_T_from_response`
        gives. It is never called relaxed by this test alone.
    window_t : float
        Paired t over parents of kappa_T late minus early (each parent's
        values averaged over its ages first); 0 for a difference that is
        zero in every parent, infinite for a nonzero one equal in every
        parent.
    window_t_per_age : tuple[float, ...]
        The same paired t at each age, without the average over ages.
    drift_t : float
        Paired t over parents of the late window's bulk modulus, second half
        minus first half, likewise.
    relaxation_status : str
        ``"not_tested: too few parents ..."`` below ``MIN_VERDICT_PARENTS``;
        otherwise ``"no_relaxation_detected"`` if both t lie inside the
        two-sided quantile at level ``AGE_SIGNIFICANCE`` with M - 1 degrees
        of freedom, and ``"relaxation_detected: "`` with the tests that
        rejected if not (``conventions.KAPPA_T_RELAXATION_TEST``).
    detectable : float
        The smallest relative glassy/late difference the window test could
        reject: the critical t times the paired standard error of the
        difference, over the mean late kappa_T.
    difference : Estimate
        kappa_T glassy minus late: mean and standard error over parents.

    Examples
    --------
    >>> import numpy as np
    >>> from polyequil.isothermal_compressibility.estimate import kappa_T_windows
    >>> strains = np.array([-0.01, 0.0, 0.01])
    >>> density = np.broadcast_to(0.85 * (1.0 + strains), (4, 1, 3))
    >>> moduli = np.array([20.0, 21.0, 22.0, 23.0])[:, None, None]
    >>> pressure = 5.0 + moduli * np.log1p(strains)
    >>> halves = np.stack([pressure, pressure], axis=-1)
    >>> result = kappa_T_windows(strains, density, pressure, pressure, halves)
    >>> result.relaxation_status, round(float(result.late.pooled.value), 4)
    ('no_relaxation_detected', 0.0466)
    """

    glassy: PooledCompressibility
    late: PooledCompressibility
    window_t: float
    window_t_per_age: tuple[float, ...]
    drift_t: float
    relaxation_status: str
    detectable: float
    difference: Estimate


# ============================================================
# PUBLIC API
# ============================================================


def run_average(
    time: ArrayLike, values: ArrayLike, *, discard: float, until: float | None = None
) -> float:
    """Return the mean of a logged quantity over the rows with discard <= time < until.

    Parameters
    ----------
    time : ArrayLike
        (n,) time of each thermo row, counted from the density step, tau.
    values : ArrayLike
        (n,) logged quantity (e.g. the pressure).
    discard : float
        Length of the transient to drop, tau; at least 0.
    until : float, optional
        End of the window, tau, above ``discard``, left out, so that a window
        ending at a later window's ``discard`` shares no row with it; None
        (default) keeps every row after ``discard``.

    Returns
    -------
    float
        Equal-weight mean of the remaining rows.

    Raises
    ------
    ValidationError
        If the shapes differ or are not 1-D, a value is not finite,
        ``discard`` is negative or not finite, ``until`` is not finite or
        not above ``discard``, or fewer than two rows remain.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.estimate import run_average
    >>> run_average([0.0, 1.0, 2.0, 3.0], [9.0, 5.0, 4.0, 6.0], discard=1.0)
    5.0
    >>> run_average([0.0, 1.0, 2.0, 3.0], [9.0, 5.0, 4.0, 6.0], discard=1.0, until=3.0)
    4.5
    """
    t = _real(time, "time")
    x = _real(values, "values")
    if t.ndim != 1 or x.shape != t.shape:
        raise ValidationError(
            f"time and values need one equal 1-D shape, got {t.shape}, {x.shape}"
        )
    if not np.isfinite(discard) or discard < 0.0:
        raise ValidationError(f"discard must be finite and at least 0, got {discard}")
    inside = t >= discard
    if until is not None:
        if not np.isfinite(until) or until <= discard:
            raise ValidationError(
                f"until must be finite and above discard = {discard}, got {until}"
            )
        inside &= t < until
    kept = x[inside]
    if kept.size < 2:
        raise ValidationError(
            f"{kept.size} rows remain after discarding {discard} tau"
            + ("" if until is None else f" and keeping those before {until} tau")
            + "; run longer"
        )
    return float(kept.mean())


def bulk_modulus(
    density: ArrayLike,
    pressure: ArrayLike,
    *,
    reference_density: float,
    degree: int = FIT_DEGREE,
) -> float:
    """Return K = dP/dln(rho) at the reference density from a polynomial fit.

    P is fitted by least squares, with equal weights, as a polynomial in
    x = ln(rho / rho0); K is its slope at x = 0 and kappa_T = 1 / K
    (``conventions.KAPPA_T_RESPONSE``). With ``degree=1`` and two densities
    this is the two-point difference (P2 - P1) / ln(rho2 / rho1).

    Parameters
    ----------
    density : ArrayLike
        (n,) monomer number density of each run, sigma^-3.
    pressure : ArrayLike
        (n,) mean pressure of each run, epsilon / sigma^3.
    reference_density : float
        rho0, the density at which K is wanted.
    degree : int, optional
        Degree of the polynomial, at least 1 (default ``FIT_DEGREE``).

    Returns
    -------
    float
        The bulk modulus, epsilon / sigma^3 (not checked to be positive).

    Raises
    ------
    ValidationError
        If the shapes differ or are not 1-D, a value is not finite, a
        density or ``reference_density`` is not positive, ``degree`` is not
        an integer of at least 1, or there are not more distinct densities
        than ``degree``.

    Examples
    --------
    An ideal gas at T = 1 has P = rho, so K = rho0 and kappa_T = 1 / rho0:

    >>> from polyequil.isothermal_compressibility.estimate import bulk_modulus
    >>> density = [0.833, 0.8415, 0.85, 0.8585, 0.867]
    >>> round(bulk_modulus(density, density, reference_density=0.85), 4)
    0.85
    """
    rho = _real(density, "density")
    p = _real(pressure, "pressure")
    if rho.ndim != 1 or p.shape != rho.shape:
        raise ValidationError(
            f"density and pressure need one equal 1-D shape, got {rho.shape}, {p.shape}"
        )
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
        raise ValidationError(f"degree must be an integer >= 1, got {degree!r}")
    if not np.isfinite(reference_density) or reference_density <= 0.0:
        raise ValidationError(
            f"reference_density must be positive and finite, got {reference_density}"
        )
    if np.any(rho <= 0.0):
        raise ValidationError("every density must be positive")
    if np.unique(rho).size <= degree:
        raise ValidationError(
            f"a fit of degree {degree} needs more than {degree} distinct densities, "
            f"got {np.unique(rho).size}"
        )
    x = np.log(rho / reference_density)
    coefficients = np.polynomial.polynomial.polyfit(x, p, degree)
    assert coefficients.shape == (degree + 1,), "one coefficient per power"
    return float(coefficients[1])


def pool_ages(kappa_t: ArrayLike) -> PooledCompressibility:
    """Reduce kappa_T of M parents at A ages to one estimate per age and one pooled.

    Parameters
    ----------
    kappa_t : ArrayLike
        (M, A) kappa_T of each parent (independent replica) at each age,
        with the reference age (the oldest) last; M >= 2, A >= 1.

    Returns
    -------
    PooledCompressibility
        Per-age and pooled estimates with the test of whether the ages
        agree (``conventions.KAPPA_T_POOLING``).

    Raises
    ------
    ValidationError
        If ``kappa_t`` is not a 2-D array of positive, finite numbers with
        at least two parents and one age.

    Examples
    --------
    Three parents at two ages; the ages agree, so the pooled value stands:

    >>> from polyequil.isothermal_compressibility.estimate import pool_ages
    >>> result = pool_ages([[0.044, 0.046], [0.046, 0.044], [0.045, 0.045]])
    >>> [round(float(v), 6) for v in result.per_age.value]
    [0.045, 0.045]
    >>> round(float(result.pooled.value), 6), float(result.pooled.error) < 1e-12
    (0.045, True)
    >>> result.age_t, result.consistent
    ((0.0, 0.0), True)
    """
    kappa = _real(kappa_t, "kappa_t")
    if kappa.ndim != 2 or kappa.shape[0] < 2 or kappa.shape[1] < 1:
        raise ValidationError(
            f"kappa_t must have shape (parents >= 2, ages >= 1), got {kappa.shape}"
        )
    if np.any(kappa <= 0.0):
        raise ValidationError("every kappa_t must be positive")
    parents = kappa.shape[0]
    root = np.sqrt(parents)
    per_age = Estimate(kappa.mean(axis=0), kappa.std(axis=0, ddof=1) / root)
    means = kappa.mean(axis=1)
    pooled = Estimate(np.asarray(means.mean()), np.asarray(means.std(ddof=1) / root))
    difference = kappa - kappa[:, -1:]
    age_t = _paired_t(
        difference.mean(axis=0),
        difference.std(axis=0, ddof=1) / root,
        ROUNDING_FLOOR * float(np.max(kappa)),
    )
    critical = float(student_t.ppf(1.0 - AGE_SIGNIFICANCE / 2.0, parents - 1))
    per_parent = kappa.copy()
    per_parent.setflags(write=False)
    return PooledCompressibility(
        per_age=per_age,
        pooled=pooled,
        age_t=tuple(float(value) for value in age_t),
        consistent=bool(np.all(np.abs(age_t) < critical)),
        parent_count=parents,
        per_parent=per_parent,
    )


def kappa_T_from_response(  # noqa: N802 (kappa_T is the quantity's name)
    strains: ArrayLike,
    density: ArrayLike,
    pressure: ArrayLike,
    *,
    degree: int = FIT_DEGREE,
) -> PooledCompressibility:
    """Return kappa_T of M parents at A ages from the run means of their responses.

    Each parent and age is fitted by :func:`bulk_modulus` at the density of
    its strain-0 run (``conventions.KAPPA_T_RESPONSE``), and the M x A values
    1 / K are reduced by :func:`pool_ages` (``conventions.KAPPA_T_POOLING``).

    The pooled value is a mean of 1 / K, not 1 / (mean K), so by Jensen's
    inequality it is biased high by about ``var(K_i) / K^2``, the relative
    variance of one parent's fitted modulus, to leading order. The bias does
    not fall with more parents, while the standard error, about
    ``r / sqrt(M)`` for a relative scatter ``r`` of K, does; the bias ``r^2``
    passes it only above ``r = 1 / sqrt(M)``. It is about 1e-5 of kappa_T at
    the 0.3 % per-parent scatter of the Kremer-Grest pilots and 0.5 % at a
    7 % scatter; it is not corrected
    (``tests/test_isothermal_compressibility.py`` measures it).

    Parameters
    ----------
    strains : ArrayLike
        (S,) density strains of the runs; distinct, 0 (the reference) included.
    density : ArrayLike
        (M, A, S) density of each run, sigma^-3, oldest age last; M >= 2.
    pressure : ArrayLike
        (M, A, S) mean pressure of each run after its transient,
        epsilon / sigma^3.
    degree : int, optional
        Degree of the fit of P against ln(rho / rho0) (default ``FIT_DEGREE``).

    Returns
    -------
    PooledCompressibility
        kappa_T per parent and age, per age, and pooled over the ages.

    Raises
    ------
    ValidationError
        If the strains repeat or lack 0, the arrays are not of shape
        (M, A, S) with M >= 2 and A >= 1, a value is not finite,
        :func:`bulk_modulus` refuses a run's values, or a bulk modulus is
        not positive (the message names the parent and age).

    Examples
    --------
    Two parents of an ideal gas at T = 1 (P = rho), so K = rho0 and
    kappa_T = 1 / rho0 (to the cubic term the quadratic leaves out):

    >>> import numpy as np
    >>> from polyequil.isothermal_compressibility.estimate import (
    ...     kappa_T_from_response,
    ... )
    >>> strains = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    >>> density = np.broadcast_to(0.85 * (1.0 + strains), (2, 1, 5))
    >>> result = kappa_T_from_response(strains, density, density)
    >>> round(1.0 / float(result.pooled.value), 4), result.parent_count
    (0.85, 2)
    """
    modulus = _moduli(strains, density, pressure, degree)
    bad = np.argwhere(~(modulus > 0.0))
    if bad.size:
        m, a = (int(i) for i in bad[0])
        raise ValidationError(
            f"parent {m}, age {a}: bulk modulus {modulus[m, a]} is not positive"
        )
    return pool_ages(1.0 / modulus)


def kappa_T_windows(  # noqa: N802 (kappa_T is the quantity's name)
    strains: ArrayLike,
    density: ArrayLike,
    pressure_early: ArrayLike,
    pressure_late: ArrayLike,
    pressure_late_halves: ArrayLike,
) -> WindowedCompressibility:
    """Return the glassy and the late-window kappa_T, and whether relaxation is seen.

    The two values are the same fit (:func:`kappa_T_from_response`) over two
    windows of the same response runs (``conventions.KAPPA_T_GLASSY``):
    an early window after the density step, where the branches of one frame
    still share its structure (the glassy response), and the late window
    (t >= discard), whose result is exactly the one of
    :func:`kappa_T_from_response`. A relaxation between them is detected if
    the per-parent difference of the two windows, or the drift of the late
    window's bulk modulus between its halves, lies outside the two-sided
    Student t quantile at ``AGE_SIGNIFICANCE`` with M - 1 degrees of freedom
    (``conventions.KAPPA_T_RELAXATION_TEST``). If neither does, no
    relaxation is detected, which is not evidence that the melt relaxed: a
    glass whose relaxation is much slower than the run sits on its plateau
    in both windows and reads the same. ``detectable`` says how large a
    difference the test could have seen; below ``MIN_VERDICT_PARENTS``
    parents there is no verdict.

    Parameters
    ----------
    strains : ArrayLike
        (S,) density strains of the runs; distinct, 0 included.
    density : ArrayLike
        (M, A, S) density of each run, sigma^-3, oldest age last; M >= 2.
    pressure_early : ArrayLike
        (M, A, S) mean pressure of each run over the early window.
    pressure_late : ArrayLike
        (M, A, S) mean pressure of each run over the late window.
    pressure_late_halves : ArrayLike
        (M, A, S, 2) mean pressure over the first and the second half of the
        late window's rows.

    Returns
    -------
    WindowedCompressibility
        Both values, the two paired t statistics and the status.

    Raises
    ------
    ValidationError
        If the arrays do not have the shapes above or hold a value that is
        not finite, or :func:`kappa_T_from_response` refuses either window
        (e.g. a bulk modulus that is not positive).

    Examples
    --------
    Four parents whose pressure follows one modulus in both windows:

    >>> import numpy as np
    >>> from polyequil.isothermal_compressibility.estimate import kappa_T_windows
    >>> strains = np.array([-0.01, 0.0, 0.01])
    >>> density = np.broadcast_to(0.85 * (1.0 + strains), (4, 1, 3))
    >>> moduli = np.array([20.0, 21.0, 22.0, 23.0])[:, None, None]
    >>> pressure = 5.0 + moduli * np.log1p(strains)
    >>> halves = np.stack([pressure, pressure], axis=-1)
    >>> result = kappa_T_windows(strains, density, pressure, pressure, halves)
    >>> result.relaxation_status, result.window_t, result.drift_t
    ('no_relaxation_detected', 0.0, 0.0)
    """
    late = _real(pressure_late, "pressure_late")
    early = _real(pressure_early, "pressure_early")
    halves = _real(pressure_late_halves, "pressure_late_halves")
    if early.shape != late.shape:
        raise ValidationError(
            f"pressure_early {early.shape} must have the shape of pressure_late "
            f"{late.shape}"
        )
    if halves.shape != (*late.shape, 2):
        raise ValidationError(
            f"pressure_late_halves {halves.shape} must have shape {(*late.shape, 2)}"
        )
    late_fit = kappa_T_from_response(strains, density, late)
    glassy = kappa_T_from_response(strains, density, early)
    scale = float(np.max(late_fit.per_parent))
    by_age = late_fit.per_parent - glassy.per_parent
    window = by_age.mean(axis=1)
    window_t = _parent_t(window, scale)
    first, second = (_moduli(strains, density, halves[..., h]) for h in (0, 1))
    drift_t = _parent_t((second - first).mean(axis=1), float(np.max(np.abs(first))))
    error = window.std(ddof=1) / np.sqrt(window.size)
    critical = _critical(window.size)
    return WindowedCompressibility(
        glassy=glassy,
        late=late_fit,
        window_t=window_t,
        window_t_per_age=tuple(_parent_t(d, scale) for d in by_age.T),
        drift_t=drift_t,
        relaxation_status=_relaxation_status(window_t, drift_t, window.size),
        detectable=float(critical * error / np.mean(late_fit.per_parent)),
        difference=Estimate(np.asarray(-window.mean()), np.asarray(error)),
    )


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _moduli(
    strains: ArrayLike,
    density: ArrayLike,
    pressure: ArrayLike,
    degree: int = FIT_DEGREE,
) -> FloatArray:
    """Return the (M, A) bulk moduli of :func:`kappa_T_from_response`, any sign."""
    eps = _real(strains, "strains")
    rho, p = _real(density, "density"), _real(pressure, "pressure")
    if eps.ndim != 1 or rho.ndim != 3 or rho.shape[2] != eps.size:
        raise ValidationError(
            f"density {rho.shape} must have shape (parents, ages, {eps.size}) "
            f"for strains {eps.shape}"
        )
    if p.shape != rho.shape:
        raise ValidationError(
            f"pressure {p.shape} must have the shape of density {rho.shape}"
        )
    if rho.shape[0] < 2 or rho.shape[1] < 1:
        raise ValidationError(
            f"need at least two parents and one age, got {rho.shape[:2]}"
        )
    if np.unique(eps).size != eps.size:
        raise ValidationError(f"strains repeat: {eps.tolist()}")
    if not np.any(eps == 0.0):
        raise ValidationError(f"strains must include 0, the reference: {eps.tolist()}")
    reference = int(np.flatnonzero(eps == 0.0)[0])
    modulus: FloatArray = np.empty(rho.shape[:2])
    for m in range(rho.shape[0]):
        for a in range(rho.shape[1]):
            modulus[m, a] = bulk_modulus(
                rho[m, a],
                p[m, a],
                reference_density=rho[m, a, reference],
                degree=degree,
            )
    return modulus


def _parent_t(difference: FloatArray, scale: float) -> float:
    """Return the paired t of per-parent differences; rounding below scale is 0."""
    root = np.sqrt(difference.size)
    statistic = _paired_t(
        np.atleast_1d(difference.mean()),
        np.atleast_1d(difference.std(ddof=1) / root),
        ROUNDING_FLOOR * scale,
    )
    return float(statistic[0])


def _critical(parents: int) -> float:
    """Return the two-sided Student t quantile at AGE_SIGNIFICANCE, M - 1 dof."""
    return float(student_t.ppf(1.0 - AGE_SIGNIFICANCE / 2.0, parents - 1))


def _relaxation_status(window_t: float, drift_t: float, parents: int) -> str:
    """Return the verdict of the window test (KAPPA_T_RELAXATION_TEST)."""
    if parents < MIN_VERDICT_PARENTS:
        return (
            f"not_tested: too few parents ({parents}; a verdict needs "
            f"{MIN_VERDICT_PARENTS})"
        )
    critical = _critical(parents)
    failed = []
    if not abs(window_t) < critical:
        failed.append(
            f"the late window differs from the glassy one (t = {window_t:+.3g})"
        )
    if not abs(drift_t) < critical:
        failed.append(f"the late window's halves differ (t = {drift_t:+.3g})")
    if not failed:
        return "no_relaxation_detected"
    return (
        "relaxation_detected: "
        + "; ".join(failed)
        + f", beyond {critical:.3g} (two-sided level {AGE_SIGNIFICANCE}, "
        f"{parents - 1} degrees of freedom); the pooled value is a late-window value"
    )


def _real(values: ArrayLike, name: str) -> FloatArray:
    """Return ``values`` as a float array; raise unless finite real numbers."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError):
        array = np.asarray(None)
    if array.dtype.kind not in "iuf":
        raise ValidationError(f"{name} must be real numbers, got {values!r}")
    result = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValidationError(f"every value of {name} must be finite")
    return result


def _paired_t(mean: FloatArray, error: FloatArray, floor: float) -> FloatArray:
    """Return mean / error, treating values below floor as zero.

    0 where both are below floor; signed infinity where only the error is.
    """
    statistic = np.zeros_like(mean)
    spread = error > floor
    statistic[spread] = mean[spread] / error[spread]
    exact = ~spread & (np.abs(mean) > floor)
    statistic[exact] = np.sign(mean[exact]) * np.inf
    return statistic
