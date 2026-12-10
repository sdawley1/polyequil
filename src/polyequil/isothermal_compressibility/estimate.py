"""
kappa_T from the pressures of response runs at a few densities.

Three steps, each a pure function: the mean of a logged quantity over a run
after its transient (:func:`run_average`), the bulk modulus K = dP/dln(rho)
of one parent from a polynomial fit of P against ln(rho / rho0)
(:func:`bulk_modulus`; kappa_T = 1 / K), and the reduction over parents and
ages (:func:`pool_ages`). The definitions are
``conventions.KAPPA_T_RESPONSE`` and ``conventions.KAPPA_T_POOLING``.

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
# A difference between ages, or its spread across parents, below this fraction
# of the largest kappa_T is rounding and counts as zero.
ROUNDING_FLOOR: float = 1e-12

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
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


# ============================================================
# PUBLIC API
# ============================================================


def run_average(time: ArrayLike, values: ArrayLike, *, discard: float) -> float:
    """Return the mean of a logged quantity over the rows with time >= discard.

    Parameters
    ----------
    time : ArrayLike
        (n,) time of each thermo row, counted from the density step, tau.
    values : ArrayLike
        (n,) logged quantity (e.g. the pressure).
    discard : float
        Length of the transient to drop, tau; at least 0.

    Returns
    -------
    float
        Equal-weight mean of the remaining rows.

    Raises
    ------
    ValidationError
        If the shapes differ or are not 1-D, a value is not finite,
        ``discard`` is negative or not finite, or fewer than two rows remain.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.estimate import run_average
    >>> run_average([0.0, 1.0, 2.0, 3.0], [9.0, 5.0, 4.0, 6.0], discard=1.0)
    5.0
    """
    t = _real(time, "time")
    x = _real(values, "values")
    if t.ndim != 1 or x.shape != t.shape:
        raise ValidationError(
            f"time and values need one equal 1-D shape, got {t.shape}, {x.shape}"
        )
    if not np.isfinite(discard) or discard < 0.0:
        raise ValidationError(f"discard must be finite and at least 0, got {discard}")
    kept = x[t >= discard]
    if kept.size < 2:
        raise ValidationError(
            f"{kept.size} rows remain after discarding {discard} tau; run longer"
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
    return PooledCompressibility(
        per_age=per_age,
        pooled=pooled,
        age_t=tuple(float(value) for value in age_t),
        consistent=bool(np.all(np.abs(age_t) < critical)),
        parent_count=parents,
    )


# ============================================================
# PRIVATE HELPERS
# ============================================================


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
