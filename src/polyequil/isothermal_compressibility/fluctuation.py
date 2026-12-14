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

The block count and the largest correction that counts as a small bias are
[PILOT] defaults of the prototype, not settled choices. Each run's precision
is reported separately (``kappa_t_standard_error``).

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
from polyequil._validation import is_int, is_real, real_array
from polyequil.errors import ValidationError
from polyequil.indices import Estimate
from polyequil.isothermal_compressibility.estimate import (  # _paired_t: one rule
    AGE_SIGNIFICANCE,
    MIN_VERDICT_PARENTS,
    ROUNDING_FLOOR,
    _paired_t,
)
from polyequil.observables import block_standard_error

# ============================================================
# CONSTANTS
# ============================================================

# Blocks of the standard error of the mean volume, whose square corrects the
# sample variance, and of the standard error of <dV^2> [PILOT].
NPT_BLOCKS: int = 10
# Above this ratio of the correction to the sample variance the finite-run
# bias is too large to trust the correction: reported (bias_small False),
# not refused [PILOT]. It says nothing about the precision of <dV^2>, which
# kappa_t_standard_error gives: under the MTK barostat the volume oscillates,
# so the mean volume decorrelates fast (a tiny correction) while <dV^2> may
# still be uncertain by 10 %. The ratio cannot exceed 1 / (NPT_BLOCKS - 1) =
# 0.111 (the block means vary less than the samples), and it is underestimated as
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
    bias_small : bool
        Whether ``correction`` is at most ``NPT_MAX_CORRECTION``: the
        finite-run bias is small. Not a statement on the precision.
    kappa_t_standard_error : float
        Standard error of ``kappa_t`` within the run: the block standard
        error of (V - <V>)^2 (``NPT_BLOCKS`` blocks) over T <V>.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.fluctuation import (
    ...     VolumeFluctuation,
    ... )
    >>> VolumeFluctuation(0.05, 1000.0, 50.0, 0.0, True, 0.004).kappa_t
    0.05
    """

    kappa_t: float
    mean_volume: float
    variance: float
    correction: float
    bias_small: bool
    kappa_t_standard_error: float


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
    verdict : str
        ``"inconclusive: too few parents ..."`` below
        ``estimate.MIN_VERDICT_PARENTS``; otherwise ``"consistent"`` if
        ``|t|`` lies inside the two-sided Student t quantile at level
        ``AGE_SIGNIFICANCE`` with M - 1 degrees of freedom, else
        ``"inconsistent"``. Consistent means no difference larger than
        ``detectable`` was seen.
    ratio : float
        Mean NPT value over mean response value.
    ratio_error : float
        Its standard error: ``difference.error`` over the mean response.
    detectable : float
        The smallest relative difference the test could reject: the critical
        t times ``ratio_error``.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.fluctuation import (
    ...     compare_with_response,
    ... )
    >>> check = compare_with_response([0.046, 0.044, 0.045, 0.045], [0.045] * 4)
    >>> check.verdict, round(check.ratio, 6), round(check.ratio_error, 4)
    ('consistent', 1.0, 0.0091)
    """

    fluctuation: Estimate
    difference: Estimate
    t: float
    verdict: str
    ratio: float
    ratio_error: float
    detectable: float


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
    ``NPT_MAX_CORRECTION`` the bias is too large to trust its correction,
    and the result says so (``bias_small`` is False) without refusing. The
    precision of kappa_T is another matter: its standard error is the block
    standard error of (V - <V>)^2 over T <V>, which an oscillating volume
    can make much larger than a small correction suggests.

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
    _check_arguments(temperature, n_blocks)
    v = np.asarray(volume, dtype=np.float64)
    if v.ndim != 1:
        raise ValidationError(f"volume must be 1-D, got shape {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValidationError("every volume must be finite")
    if np.any(v <= 0.0):
        raise ValidationError("every volume must be positive")
    n_blocks = int(n_blocks)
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
    spread = float(block_standard_error((v - mean) ** 2, n_blocks).error)
    correction = se**2 / variance
    return VolumeFluctuation(
        kappa_t=(variance + se**2) / (temperature * mean),
        mean_volume=mean,
        variance=variance,
        correction=correction,
        bias_small=correction <= NPT_MAX_CORRECTION,
        kappa_t_standard_error=spread / (temperature * mean),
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
        If either is not real numbers or not 1-D, the shapes differ, there
        are fewer than two parents, or a value is not positive and finite.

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
    ratio_error = float(paired.error) / float(response.mean())
    if npt.size < MIN_VERDICT_PARENTS:
        verdict = (
            f"inconclusive: too few parents ({npt.size}; a verdict needs "
            f"{MIN_VERDICT_PARENTS})"
        )
    else:
        verdict = "consistent" if abs(t) < critical else "inconsistent"
    return FluctuationCheck(
        fluctuation=Estimate(
            np.asarray(npt.mean()), np.asarray(npt.std(ddof=1) / root)
        ),
        difference=paired,
        t=t,
        verdict=verdict,
        ratio=float(npt.mean() / response.mean()),
        ratio_error=ratio_error,
        detectable=critical * ratio_error,
    )


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _check_arguments(temperature: object, n_blocks: object) -> None:
    """Raise unless temperature is a positive finite number and n_blocks an int >= 2.

    NumPy numbers are accepted, booleans are not (D-227).
    """
    if not is_real(temperature):
        raise ValidationError(f"temperature must be a number, got {temperature!r}")
    try:
        number = float(temperature)
    except OverflowError:  # an int beyond the float range is not finite (D-370)
        number = math.inf
    if not (math.isfinite(number) and number > 0.0):
        raise ValidationError(
            f"temperature must be positive and finite, got {temperature}"
        )
    if not is_int(n_blocks) or int(n_blocks) < 2:
        raise ValidationError(f"n_blocks must be an integer >= 2, got {n_blocks!r}")


def _positive(values: ArrayLike, name: str) -> FloatArray:
    """Return ``values`` as a 1-D float array; raise unless positive and finite."""
    array = real_array(values, name)  # D-367: no True as 1.0, no bare ValueError
    if array.ndim != 1:
        raise ValidationError(f"{name} must be 1-D, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValidationError(f"every value of {name} must be finite")
    if np.any(array <= 0.0):
        raise ValidationError(f"every value of {name} must be positive")
    return array
