"""
kappa_T from the volume fluctuations of a constant-pressure run: a cross-check.

``docs/design.md`` section 3, item 3: kappa_T is measured as a response
(:mod:`polyequil.isothermal_compressibility.estimate`); the volume
fluctuations of an NPT run, kappa_T = <dV^2> / (k_B T <V>), are a cross-check
only, because they are themselves a fluctuation estimate. The check never
changes a reported kappa_T. The definition is
``conventions.KAPPA_T_FLUCTUATION``.

Two pure functions: :func:`kappa_T_from_volume` turns the volumes logged by
one run (one parent) into kappa_T, correcting the finite-run bias of the
sample variance, and :func:`compare_with_response` compares the values of M
parents with their response values, paired over parents (the two come from
the same parent frame).

The block count and the largest correction that counts as resolved are
provisional defaults of the prototype, not settled choices.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
from dataclasses import dataclass

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import t as student_t

# ----- local -----
from polyequil.errors import ValidationError
from polyequil.indices import Estimate
from polyequil.isothermal_compressibility.estimate import (
    AGE_SIGNIFICANCE,
    ROUNDING_FLOOR,
    _paired_t,
)
from polyequil.observables import block_standard_error

# ============================================================
# CONSTANTS
# ============================================================

# Blocks of the standard error of the mean volume, whose square corrects the
# sample variance (provisional).
NPT_BLOCKS: int = 10
# Above this ratio of the correction to the sample variance the run is too
# short for the volume's correlation time: reported as not resolved, not
# refused (provisional). The ratio cannot exceed 1 / (NPT_BLOCKS - 1) = 0.111
# (the block means vary less than the samples), and it is underestimated as
# it nears that ceiling, so the threshold lies well below it (D-225). On
# AR(1) series, 0.05 is reached when tau_int is about n / 30, where the
# correction leaves about 3 % of the variance out.
NPT_MAX_CORRECTION: float = 0.05

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class VolumeFluctuation:
    """kappa_T of one constant-pressure run from its volume fluctuations.

    Parameters
    ----------
    kappa_t : float
        (s2 + se^2) / (T <V>), sigma^3 / epsilon.
    mean_volume : float
        <V>, the mean of the volumes, sigma^3.
    variance : float
        s2, the mean squared deviation of the volumes (ddof = 0).
    correction : float
        se^2 / s2, se the block standard error of the mean volume: the
        fraction the finite-run bias adds to the variance.
    resolved : bool
        Whether ``correction`` is at most ``NPT_MAX_CORRECTION``.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.fluctuation import (
    ...     VolumeFluctuation,
    ... )
    >>> VolumeFluctuation(0.05, 1000.0, 50.0, 0.0, True).kappa_t
    0.05
    """

    kappa_t: float
    mean_volume: float
    variance: float
    correction: float
    resolved: bool


@dataclass(frozen=True, slots=True, eq=False)
class FluctuationCheck:
    """The NPT values of M parents against their response values.

    Parameters
    ----------
    fluctuation : Estimate
        Mean and standard error over parents of the NPT kappa_T.
    difference : Estimate
        NPT minus response, paired over parents: mean and standard error.
    t : float
        ``difference.value / difference.error``; 0 for a difference zero in
        every parent, infinite for a nonzero one equal in every parent.
    consistent : bool
        Whether ``|t|`` lies inside the two-sided Student t quantile at level
        ``AGE_SIGNIFICANCE`` with M - 1 degrees of freedom.
    ratio : float
        Mean NPT value over mean response value.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.fluctuation import (
    ...     compare_with_response,
    ... )
    >>> check = compare_with_response([0.046, 0.044], [0.045, 0.045])
    >>> check.consistent, round(check.ratio, 6)
    (True, 1.0)
    """

    fluctuation: Estimate
    difference: Estimate
    t: float
    consistent: bool
    ratio: float


# ============================================================
# PUBLIC API
# ============================================================


def kappa_T_from_volume(  # noqa: N802 (kappa_T is the quantity's name)
    volume: ArrayLike, temperature: float, *, n_blocks: int = NPT_BLOCKS
) -> VolumeFluctuation:
    """Return kappa_T = <dV^2> / (T <V>) of one constant-pressure run (k_B = 1).

    The sample variance s2 of a correlated series of finite length is low
    by the variance of its mean, E[s2] = sigma^2 - Var(mean), so <dV^2> is
    estimated as s2 + se^2, se the block standard error of the mean volume
    (:func:`~polyequil.observables.block_standard_error` with ``n_blocks``
    blocks). All three are over the samples of the blocks: the
    ``len(volume) % n_blocks`` first ones are dropped, so the correction is
    at most 1 / (n_blocks - 1). The correction se^2 / s2 is returned; above
    ``NPT_MAX_CORRECTION`` the run is too short for the volume's correlation
    time, and the result says so (``resolved`` is False) without refusing.

    Parameters
    ----------
    volume : ArrayLike
        (n,) volumes of one run after its transient, sigma^3, equally spaced
        in time, oldest first.
    temperature : float
        Temperature of the thermostat, epsilon / k_B.
    n_blocks : int, optional
        Blocks of the standard error (default ``NPT_BLOCKS``).

    Returns
    -------
    VolumeFluctuation
        kappa_T, the mean volume, the variance and the correction.

    Raises
    ------
    ValidationError
        If ``volume`` is not 1-D, a volume is not positive and finite, the
        volume does not fluctuate (zero variance), ``temperature`` is not
        positive and finite, or ``n_blocks`` is not an integer of at least 2
        and at most the number of volumes.

    Examples
    --------
    >>> import numpy as np
    >>> from polyequil.isothermal_compressibility.fluctuation import (
    ...     kappa_T_from_volume,
    ... )
    >>> volume = 1000.0 + np.tile([-5.0, 5.0], 50)
    >>> result = kappa_T_from_volume(volume, 0.5)
    >>> result.variance, result.correction, round(result.kappa_t, 6)
    (25.0, 0.0, 0.05)
    """
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValidationError(
            f"temperature must be positive and finite, got {temperature}"
        )
    v = np.asarray(volume, dtype=np.float64)
    if v.ndim != 1:
        raise ValidationError(f"volume must be 1-D, got shape {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValidationError("every volume must be finite")
    if np.any(v <= 0.0):
        raise ValidationError("every volume must be positive")
    if isinstance(n_blocks, bool) or not isinstance(n_blocks, int) or n_blocks < 2:
        raise ValidationError(f"n_blocks must be an integer >= 2, got {n_blocks!r}")
    if v.size < n_blocks:
        raise ValidationError(
            f"{v.size} volumes are fewer than n_blocks = {n_blocks}; run longer"
        )
    v = v[v.size % n_blocks :]  # the samples of the blocks, as block_standard_error
    mean = float(v.mean())
    variance = float(np.mean((v - mean) ** 2))
    if not variance > 0.0:
        raise ValidationError(
            f"the volume does not fluctuate (it is {mean} throughout); is the "
            "run at constant pressure?"
        )
    se = float(block_standard_error(v, n_blocks).error)
    correction = se**2 / variance
    return VolumeFluctuation(
        kappa_t=(variance + se**2) / (temperature * mean),
        mean_volume=mean,
        variance=variance,
        correction=correction,
        resolved=correction <= NPT_MAX_CORRECTION,
    )


def compare_with_response(
    kappa_fluctuation: ArrayLike, kappa_response: ArrayLike
) -> FluctuationCheck:
    """Compare the NPT kappa_T of M parents with their response kappa_T.

    Both come from the same parent frames, so the comparison is paired:
    the difference of each parent, then the mean and standard error over
    parents (``ddof=1``, divided by sqrt M) and their Student t statistic
    with M - 1 degrees of freedom, at the level of the age test
    (``AGE_SIGNIFICANCE``). The error bars come from the spread across
    parents only.

    Parameters
    ----------
    kappa_fluctuation : ArrayLike
        (M,) kappa_T of each parent from its volume fluctuations, M >= 2.
    kappa_response : ArrayLike
        (M,) kappa_T of the same parents, in the same order, by response.

    Returns
    -------
    FluctuationCheck
        The pooled NPT value, the paired difference, its t, whether they are
        consistent, and the ratio of the means.

    Raises
    ------
    ValidationError
        If either is not 1-D, the shapes differ, there are fewer than two
        parents, or a value is not positive and finite.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.fluctuation import (
    ...     compare_with_response,
    ... )
    >>> check = compare_with_response([0.05, 0.06, 0.04], [0.045, 0.05, 0.045])
    >>> round(float(check.difference.value), 6), round(check.t, 3)
    (0.003333, 0.756)
    """
    npt = _positive(kappa_fluctuation, "kappa_fluctuation")
    response = _positive(kappa_response, "kappa_response")
    if npt.shape != response.shape:
        raise ValidationError(
            f"kappa_fluctuation {npt.shape} and kappa_response {response.shape} "
            "must have the same shape (one value per parent)"
        )
    if npt.size < 2:
        raise ValidationError(f"a paired comparison needs two parents, got {npt.size}")
    root = math.sqrt(npt.size)
    difference = npt - response
    paired = Estimate(
        np.asarray(difference.mean()), np.asarray(difference.std(ddof=1) / root)
    )
    t = float(
        _paired_t(
            np.atleast_1d(paired.value),
            np.atleast_1d(paired.error),
            ROUNDING_FLOOR * max(float(np.max(npt)), float(np.max(response))),
        )[0]
    )
    critical = float(student_t.ppf(1.0 - AGE_SIGNIFICANCE / 2.0, npt.size - 1))
    return FluctuationCheck(
        fluctuation=Estimate(
            np.asarray(npt.mean()), np.asarray(npt.std(ddof=1) / root)
        ),
        difference=paired,
        t=t,
        consistent=abs(t) < critical,
        ratio=float(npt.mean() / response.mean()),
    )


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _positive(values: ArrayLike, name: str) -> FloatArray:
    """Return ``values`` as a 1-D float array; raise unless positive and finite."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValidationError(f"{name} must be 1-D, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValidationError(f"every value of {name} must be finite")
    if np.any(array <= 0.0):
        raise ValidationError(f"every value of {name} must be positive")
    return array
