"""
Detectable effects, replicas and windows of the paired artifact test.

The artifact test of WP8 compares two branches of each of M parent frames by
the paired t with M - 1 degrees of freedom at ``conventions.DETECTION_Z``
(``conventions.DETECTION_PAIRED_SCORE``). For a true mean difference delta and
a paired standard deviation sigma_d the statistic is a noncentral t with
noncentrality ``delta sqrt(M) / sigma_d``, which gives the power of the test
(:func:`detection_power`) and the smallest effect it detects with a given
power (:func:`detectable_effect`), or the replicas (:func:`required_replicas`)
and the window (:func:`required_window`) an effect needs
(``conventions.POWER_ANALYSIS``).

sigma_d comes from data when there is any: the spread of the zero1 - zero0
control differences of ``detection.json`` is a direct measurement. To move to
another window, the module models the diagnostic as an exponentially
correlated (Ornstein-Uhlenbeck) variable of time tau: the variance of a
window mean and the paired s.d. of two branches that start from the same
parent frame, over the frames the test actually averages
(:func:`frame_window_variance`, :func:`frame_paired_sd`), or over a
continuous window (:func:`window_variance`, :func:`paired_window_sd`), which
the frame sums approach only for frames much closer than tau
(``conventions.WINDOW_VARIANCE``). :func:`ou_time` converts a measured
tau_int, a sum over sampled lags, to tau. The model is exact for a Markov
observable only. For a sum of modes (R_g^2 and MSID are sums of Rouse modes)
it is approximate in either direction: in a window much shorter than tau_int
the single-tau sigma_d is too small when a fast mode decorrelates within the
window (by a factor 3 for equal modes of 10 and 1000 tau in a window of 10
tau), and too large in a window comparable with tau_int. Where it matters,
use the measured zero1 - zero0 sigma_d.

The functions are pure: numbers in, numbers out.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
import warnings

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.stats import nct
from scipy.stats import t as student_t

# ----- local -----
from polyequil.conventions import DETECTION_POWER, DETECTION_Z
from polyequil.errors import ValidationError

# ============================================================
# CONSTANTS
# ============================================================

# Below this x = T / tau the window integrals use their Taylor series, which
# avoids the cancellation of the closed forms; 40 terms are exact to rounding
# for x < 1 (the next term is below 2^40 / 41! ~ 3e-38).
SERIES_BELOW: float = 1.0
SERIES_TERMS: int = 40
# Doublings of the bracket of the noncentrality; nu reaches 2^60 t_c.
BRACKET_DOUBLINGS: int = 60
# Beyond nu = NU_SATURATION t_c the power is 1 to rounding for every dof >= 1
# (the miss needs chi_dof / sqrt(dof) > ~1e6); scipy's nct returns NaN from
# nu ~ 1e10 (D-117), so the power is set to 1 there.
NU_SATURATION: float = 1e6
# Frames of a required window at or below which the variance of the window
# mean is summed lag by lag; above, its closed form (relative cancellation
# below 1e-10 there for any tau).
DIRECT_FRAMES: int = 1 << 20
# The most frames a required window may hold (1e18 tau at a spacing of 1).
MAX_FRAMES: int = 1 << 60
# Frames converted to Python floats at a time by the compensated frame sums.
_CHUNK: int = 1 << 16

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]

# ============================================================
# PUBLIC API
# ============================================================


def critical_value(replicas: int, *, z: float = DETECTION_Z) -> float:
    """Return t_c, the two-sided paired-t critical value of M replicas at z.

    ``t_c = t_(M-1)^-1(1 - alpha / 2)`` with ``alpha = erfc(z / sqrt 2)``, the
    two-sided normal tail beyond z (``conventions.POWER_ANALYSIS``); t_c > z,
    and t_c -> z as M grows.

    Parameters
    ----------
    replicas : int
        M, the number of parents, at least 2.
    z : float, optional
        Normal standard errors; default ``conventions.DETECTION_Z``.

    Returns
    -------
    float
        t_c.

    Raises
    ------
    ValidationError
        If ``replicas`` is not an integer of at least 2, or ``z`` is not
        positive and finite or so large that alpha underflows.

    Examples
    --------
    >>> from polyequil.power_analysis.estimate import critical_value
    >>> round(critical_value(16), 3)
    3.586
    """
    m = _replicas(replicas, "replicas")
    return float(student_t.isf(_alpha(z) / 2.0, m - 1))


def detection_power(
    effect: float, paired_sd: float, replicas: int, *, z: float = DETECTION_Z
) -> float:
    """Return the probability that the paired test detects an effect.

    ``P(|T'| > t_c)`` for T' a noncentral t with M - 1 degrees of freedom and
    noncentrality ``effect sqrt(M) / paired_sd`` (``conventions.POWER_ANALYSIS``).

    Parameters
    ----------
    effect : float
        delta, the true mean of the per-parent differences, >= 0.
    paired_sd : float
        sigma_d, the standard deviation of one parent's difference, > 0.
    replicas : int
        M, at least 2.
    z : float, optional
        Default ``conventions.DETECTION_Z``.

    Returns
    -------
    float
        The power, in [alpha, 1]; alpha at zero effect, exactly 1 beyond
        nu = ``NU_SATURATION`` t_c.

    Raises
    ------
    ValidationError
        If ``effect`` is negative or not finite, ``paired_sd`` is not positive
        and finite, as :func:`critical_value` raises, or if scipy's noncentral
        t does not converge at this t_c (a large z for few replicas).

    Examples
    --------
    >>> from polyequil.power_analysis.estimate import detection_power
    >>> round(detection_power(0.88, 1.0, 16), 2)
    0.5
    """
    delta = _number(effect, "effect", minimum=0.0)
    sd = _number(paired_sd, "paired_sd")
    m = _replicas(replicas, "replicas")
    return _power(delta * math.sqrt(m) / sd, critical_value(m, z=z), m - 1)


def detectable_effect(
    paired_sd: float,
    replicas: int,
    *,
    z: float = DETECTION_Z,
    power: float = DETECTION_POWER,
) -> float:
    """Return the smallest effect the paired test detects with a given power.

    ``delta = nu* sigma_d / sqrt(M)``, nu* the noncentrality at which
    :func:`detection_power` equals ``power`` (``conventions.POWER_ANALYSIS``).
    Power 0.5 is the threshold sense of lambda*; 0.8 is the usual planning
    value.

    Parameters
    ----------
    paired_sd : float
        sigma_d, > 0 (e.g. the control's paired standard error times sqrt M,
        or :func:`paired_window_sd`).
    replicas : int
        M, at least 2.
    z : float, optional
        Default ``conventions.DETECTION_Z``.
    power : float, optional
        Required power, in (alpha, 1). Default ``conventions.DETECTION_POWER``.

    Returns
    -------
    float
        delta, in the units of ``paired_sd``.

    Raises
    ------
    ValidationError
        If ``paired_sd`` is not positive and finite, ``power`` is not in
        (alpha, 1), as :func:`critical_value` raises, or if scipy's noncentral
        t does not converge at this t_c (e.g. z = 5 with M = 2).

    Examples
    --------
    Sixteen parents detect half the time an effect of 0.88 sigma_d, four
    parents one of 4.1 sigma_d:

    >>> from polyequil.power_analysis.estimate import detectable_effect
    >>> round(detectable_effect(1.0, 16), 2), round(detectable_effect(1.0, 4), 1)
    (0.88, 4.1)
    """
    sd = _number(paired_sd, "paired_sd")
    m = _replicas(replicas, "replicas")
    return _noncentrality(m, z, power) * sd / math.sqrt(m)


def required_replicas(
    effect: float,
    paired_sd: float,
    *,
    z: float = DETECTION_Z,
    power: float = DETECTION_POWER,
    max_replicas: int = 1024,
) -> int:
    """Return the fewest parents M whose paired test detects an effect.

    The smallest M with ``detectable_effect(paired_sd, M) <= effect``; the
    inverse of :func:`detectable_effect` (``conventions.POWER_ANALYSIS``).

    Parameters
    ----------
    effect : float
        delta, > 0.
    paired_sd : float
        sigma_d, > 0.
    z : float, optional
        Default ``conventions.DETECTION_Z``.
    power : float, optional
        Default ``conventions.DETECTION_POWER``.
    max_replicas : int, optional
        Largest M considered, at least 2. Default 1024.

    Returns
    -------
    int
        M, at least 2.

    Raises
    ------
    ValidationError
        If ``effect`` or ``paired_sd`` is not positive and finite,
        ``max_replicas`` is not an integer of at least 2, if even
        ``max_replicas`` parents do not detect the effect, or as
        :func:`detectable_effect` raises.

    Examples
    --------
    >>> from polyequil.power_analysis.estimate import required_replicas
    >>> required_replicas(1.0, 1.0), required_replicas(1.0, 1.0, power=0.8)
    (14, 20)
    """
    delta = _number(effect, "effect")
    sd = _number(paired_sd, "paired_sd")
    top = _replicas(max_replicas, "max_replicas")

    def detects(m: int) -> bool:
        return detectable_effect(sd, m, z=z, power=power) <= delta

    if not detects(top):
        raise ValidationError(
            f"even max_replicas = {top} parents do not detect effect {delta} with "
            f"paired_sd {sd} at power {power}: raise max_replicas"
        )
    low, high = 1, top  # detects(high); low = 1 stands for "not detected"
    for _ in range(top.bit_length() + 1):
        if high - low <= 1:
            break
        middle = (low + high) // 2
        low, high = (low, middle) if detects(middle) else (middle, high)
    return high


def window_variance(sd: float, tau: float, window: float) -> float:
    """Return the variance of a window mean of an exponentially correlated variable.

    ``sigma^2 (2 / x^2)(x - 1 + exp(-x))`` with x = window / tau, i.e.
    ``sigma^2 (2 tau / T)(1 - (tau / T)(1 - exp(-T / tau)))``: sigma^2 for a
    window much shorter than tau, ``2 tau sigma^2 / T`` for a long one
    (``conventions.WINDOW_VARIANCE``). Exact for an Ornstein-Uhlenbeck
    variable averaged continuously over the window; for frames every dt it
    holds to O(dt / tau) when the window holds T / dt frames (+0.7 % at dt =
    0.1 tau); counting both end frames (T / dt + 1) makes it a few per cent
    high for a short window; for frames as sparse as tau use
    :func:`frame_window_variance`. For a sum of modes it is approximate
    (``conventions.WINDOW_VARIANCE``).

    Parameters
    ----------
    sd : float
        sigma, the single-frame standard deviation across replicas, > 0.
    tau : float
        Its correlation time, tau_int of an exponential decay, > 0.
    window : float
        T, the window length in the units of ``tau``, > 0.

    Returns
    -------
    float
        sigma_W^2, in (0, sigma^2].

    Raises
    ------
    ValidationError
        If any argument is not positive and finite, or window / tau or the
        result is out of floating-point range.

    Examples
    --------
    >>> from polyequil.power_analysis.estimate import window_variance
    >>> round(window_variance(1.0, 1.0, 1000.0), 6)  # 2 tau / T (1 - tau / T)
    0.001998
    """
    sigma = _number(sd, "sd")
    x = _ratio(_number(window, "window"), _number(tau, "tau"), "window / tau")
    return _in_range(sigma * sigma * _window_ratio(x), "the window variance")


def paired_window_sd(sd: float, tau: float, start: float, stop: float) -> float:
    """Return sigma_d of two branches of one parent frame, over one window.

    Two branches that start at t = 0 from the same frame of a stationary
    Ornstein-Uhlenbeck variable and then evolve independently have
    ``Cov(x^A(t), x^B(s)) = sigma^2 rho(t) rho(s)``, so their window means over
    [start, stop] differ with variance ``2 (sigma_W^2 - sigma^2 rhobar^2)``,
    ``rhobar = (tau / T)(exp(-start / tau) - exp(-stop / tau))``
    (``conventions.WINDOW_VARIANCE``). Long after the branch it is
    ``2 sigma_W^2``; for tau much longer than stop it is
    ``2 sigma^2 (2 start + 2 T / 3) / tau``: the branches diffuse apart, so a
    slow diagnostic is best compared early and briefly. This is the limit of
    :func:`frame_paired_sd` for frames much closer than tau; the test
    averages frames, so use that for a sampled window. For an observable
    with several modes (R_g^2, MSID) the single-tau sigma_d is approximate,
    and may be off by a factor of a few in a window shorter than tau_int
    (``conventions.WINDOW_VARIANCE``): use the measured zero1 - zero0
    sigma_d there.

    Parameters
    ----------
    sd : float
        sigma, the single-frame standard deviation, > 0.
    tau : float
        Correlation time, > 0.
    start, stop : float
        Window ends after the branch, 0 <= start < stop, finite.

    Returns
    -------
    float
        sigma_d, > 0.

    Raises
    ------
    ValidationError
        If ``sd`` or ``tau`` is not positive and finite, ``start`` is negative
        or not finite, ``stop`` is not finite and above ``start``, or a ratio
        to tau or the result is out of floating-point range.

    Examples
    --------
    Long after the branch the windows are independent:

    >>> from polyequil.power_analysis.estimate import paired_window_sd
    >>> from polyequil.power_analysis.estimate import window_variance
    >>> paired = paired_window_sd(1.0, 1.0, 100.0, 110.0)
    >>> bool(abs(paired**2 - 2 * window_variance(1.0, 1.0, 10.0)) < 1e-12)
    True
    """
    sigma = _number(sd, "sd")
    scale = _number(tau, "tau")
    t0 = _number(start, "start", minimum=0.0)
    t1 = _number(stop, "stop", minimum=0.0)
    if not t1 > t0:
        raise ValidationError(f"stop {stop} must be above start {start}")
    x = _ratio(t1 - t0, scale, "(stop - start) / tau")
    a = _ratio(t0, scale, "start / tau") if t0 > 0.0 else 0.0
    # sigma_d^2 / (4 sigma^2) = [x - E - E^2 / 2] / x^2 + (1 - exp(-2a)) (E/x)^2 / 2,
    # E = 1 - exp(-x): two non-negative terms, the first by series for small x.
    e_over_x = 1.0 if x == 0.0 else -math.expm1(-x) / x
    inner = _paired_ratio(x) - math.expm1(-2.0 * a) * e_over_x * e_over_x / 2.0
    return _in_range(2.0 * sigma * math.sqrt(inner), "the paired s.d.")


def required_window(
    effect: float,
    sd: float,
    tau: float,
    replicas: int,
    *,
    z: float = DETECTION_Z,
    power: float = DETECTION_POWER,
    spacing: float | None = None,
) -> float:
    """Return the shortest window whose paired test of M parents detects an effect.

    Solves ``detectable_effect(sqrt(2 var), M) = effect`` for the window:
    two windows that share no noise, as long after the branch (start >> tau)
    or between unpaired replicas. With ``spacing`` None, var is the
    continuous :func:`window_variance` and long windows approach ``T = 4 tau
    (nu* sigma / delta)^2 / M``; with a ``spacing``, var is
    :func:`frame_window_variance` of n frames that far apart and the window
    is (n - 1) spacing for the fewest n that detect
    (``conventions.POWER_ANALYSIS_WINDOW``, ``conventions.WINDOW_VARIANCE``).
    For a window close to the branch use :func:`frame_paired_sd`. For an
    observable with several modes the single-tau variance is approximate;
    use a measured sigma_d where it matters.

    Parameters
    ----------
    effect : float
        delta, > 0.
    sd : float
        sigma, the single-frame standard deviation, > 0.
    tau : float
        Correlation time, > 0.
    replicas : int
        M, at least 2.
    z : float, optional
        Default ``conventions.DETECTION_Z``.
    power : float, optional
        Default ``conventions.DETECTION_POWER``.
    spacing : float or None, optional
        Time between the frames averaged, > 0, in the units of ``tau``; None
        (default) for a continuous average.

    Returns
    -------
    float
        T in the units of ``tau``; 0.0 when single instants already detect
        the effect.

    Raises
    ------
    ValidationError
        If an argument is not positive and finite, the window is out of
        floating-point range, or as :func:`detectable_effect` raises.

    Examples
    --------
    >>> from polyequil.power_analysis.estimate import required_window
    >>> round(required_window(0.1, 1.0, 2.0, 16), 1)
    617.9
    >>> required_window(0.1, 1.0, 2.0, 16, spacing=10.0)  # frames 10 tau apart
    1570.0
    """
    delta = _number(effect, "effect")
    sigma = _number(sd, "sd")
    scale = _number(tau, "tau")
    m = _replicas(replicas, "replicas")
    step = None if spacing is None else _number(spacing, "spacing")
    nu = _noncentrality(m, z, power)
    q = delta / sigma * math.sqrt(m) / nu  # products, not **: no OverflowError
    ratio = q * q / 2.0  # the sigma_W^2 / sigma^2 that detects delta
    if ratio >= 1.0:
        return 0.0
    if step is not None:
        return _in_range(_fewest_frames(ratio, step / scale) * step, "the window")
    # 1 - x / 3 <= f(x) <= 2 / x for f = sigma_W^2 / sigma^2, so the root is
    # between 3 (1 - ratio) and 2 / ratio (widened by 1e-9 against rounding).
    bound = 2.0 / ratio * (1.0 + 1e-9) if ratio > 0.0 else math.inf
    high = _in_range(bound, "the window / tau")
    x = brentq(
        lambda x: _window_ratio(x) - ratio,
        3.0 * (1.0 - ratio),
        high,
        xtol=1e-14 * high,
        rtol=4 * np.finfo(float).eps,
    )
    return _in_range(float(x) * scale, "the window")


def frame_window_variance(sd: float, tau: float, times: ArrayLike) -> float:
    """Return the variance of the mean of an OU variable over a set of frames.

    ``(sigma^2 / n^2) sum_ij exp(-|t_i - t_j| / tau)`` over the n frame times
    t_i of the window (``conventions.WINDOW_VARIANCE``): sigma^2 / n for
    frames much further apart than tau, :func:`window_variance` for frames
    much closer. Summed in O(n) by the recursion ``S_i = exp(-(t_i -
    t_{i-1}) / tau)(S_{i-1} + 1)`` of the lagged terms, which are all
    non-negative.

    Parameters
    ----------
    sd : float
        sigma, the single-frame standard deviation, > 0.
    tau : float
        Correlation time, > 0, in the units of ``times``.
    times : ArrayLike
        The frame times, 1-D, finite, >= 0 and strictly increasing.

    Returns
    -------
    float
        sigma_W^2, in [sigma^2 / n, sigma^2].

    Raises
    ------
    ValidationError
        If ``sd`` or ``tau`` is not positive and finite, or ``times`` is not
        as above.

    Examples
    --------
    Two frames one tau apart:

    >>> import math
    >>> from polyequil.power_analysis.estimate import frame_window_variance
    >>> value = frame_window_variance(1.0, 1.0, [3.0, 4.0])
    >>> bool(abs(value - (1 + math.exp(-1)) / 2) < 1e-15)
    True
    """
    sigma = _number(sd, "sd")
    scale = _number(tau, "tau")
    t = _frame_times(times)
    decay = np.exp(-np.diff(t) / scale)
    total = float(t.size) + _lagged_sum(decay, np.ones(decay.size))
    return _in_range(sigma * sigma * (total / t.size) / t.size, "the window variance")


def frame_paired_sd(sd: float, tau: float, times: ArrayLike) -> float:
    """Return sigma_d of two branches of one parent frame over a set of frames.

    Two branches of a stationary OU variable that leave one frame at t = 0
    have ``Cov(x^A(t), x^B(s)) = sigma^2 rho(t) rho(s)``, so the difference
    of their means over frames t_i has variance ``(2 sigma^2 / n^2) sum_ij
    exp(-|t_i - t_j| / tau)(1 - exp(-2 min(t_i, t_j) / tau))``
    (``conventions.WINDOW_VARIANCE``): every term is non-negative, so no
    difference of near-equal sums is taken. Summed in O(n) by ``A_i =
    exp(-(t_i - t_{i-1}) / tau)(A_{i-1} + h_{i-1})``, h_j = 1 - exp(-2 t_j /
    tau). The limit of :func:`paired_window_sd` for frames much closer than
    tau; the paired test averages frames, which is what this sums.

    Parameters
    ----------
    sd : float
        sigma, the single-frame standard deviation, > 0.
    tau : float
        Correlation time, > 0, in the units of ``times``.
    times : ArrayLike
        The frame times after the branch, 1-D, finite, >= 0 and strictly
        increasing.

    Returns
    -------
    float
        sigma_d, >= 0 (0 only for the branch frame alone).

    Raises
    ------
    ValidationError
        If ``sd`` or ``tau`` is not positive and finite, or ``times`` is not
        as above.

    Examples
    --------
    Frames far apart and long after the branch are independent:

    >>> import math
    >>> from polyequil.power_analysis.estimate import frame_paired_sd
    >>> value = frame_paired_sd(1.0, 0.01, [10.0, 20.0, 30.0, 40.0])
    >>> bool(abs(value - math.sqrt(2.0 / 4)) < 1e-15)
    True
    """
    sigma = _number(sd, "sd")
    scale = _number(tau, "tau")
    t = _frame_times(times)
    h = -np.expm1(-2.0 * t / scale)
    decay = np.exp(-np.diff(t) / scale)
    total = float(np.sum(h)) + _lagged_sum(decay, h[:-1])
    variance = 2.0 * sigma * sigma * (total / t.size) / t.size
    if not math.isfinite(variance):
        raise ValidationError(
            f"the paired s.d. is out of floating-point range ({variance})"
        )
    return math.sqrt(variance)


def ou_time(tau_int: float, spacing: float) -> float:
    """Return the exponential time tau of an OU variable with a sampled tau_int.

    A series sampled every dt with rho_k = exp(-k dt / tau) has ``tau_int =
    dt (1/2 + sum_k rho_k) = (dt / 2) coth(dt / (2 tau))``
    (``conventions.AUTOCORRELATION_TIME``), so ``tau = dt / (2 atanh(dt /
    (2 tau_int)))`` (``conventions.WINDOW_VARIANCE``). tau -> tau_int for
    tau_int >> dt; tau_int < dt means tau < dt / (2 atanh(1/2)) = 0.910 dt.

    Parameters
    ----------
    tau_int : float
        The measured integrated time, > spacing / 2 and finite.
    spacing : float
        dt, the sampling interval of the series, > 0.

    Returns
    -------
    float
        tau, in the units of ``spacing``.

    Raises
    ------
    ValidationError
        If ``spacing`` is not positive and finite, or ``tau_int`` is not
        finite and above spacing / 2 (no exponential has it).

    Examples
    --------
    >>> from polyequil.power_analysis.estimate import ou_time
    >>> round(ou_time(2.25, 0.5), 4)  # an AR(1) of phi = 0.8 every 0.5
    2.2407
    """
    step = _number(spacing, "spacing")
    value = _number(tau_int, "tau_int")
    if not value > step / 2.0:
        raise ValidationError(
            f"tau_int {tau_int!r} must be above spacing / 2 = {step / 2.0:g}: no "
            "exponential autocorrelation has a smaller one"
        )
    return _in_range(step / (2.0 * math.atanh(step / (2.0 * value))), "tau")


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _number(value: object, name: str, *, minimum: float | None = None) -> float:
    """Return ``value`` as a float; raise unless finite and > 0 (or >= minimum)."""
    if isinstance(value, bool) or not isinstance(value, int | float | np.number):
        raise ValidationError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    low_ok = number > 0.0 if minimum is None else number >= minimum
    if not (math.isfinite(number) and low_ok):
        bound = "positive" if minimum is None else f">= {minimum:g}"
        raise ValidationError(f"{name} must be finite and {bound}, got {value!r}")
    return number


def _replicas(count: object, name: str) -> int:
    """Return ``count`` as an int; raise unless an integer of at least 2."""
    if isinstance(count, bool) or not isinstance(count, int | np.integer) or count < 2:
        raise ValidationError(f"{name} must be an integer of at least 2, got {count!r}")
    return int(count)


def _alpha(z: object) -> float:
    """Return alpha = erfc(z / sqrt 2); raise unless z is positive and usable."""
    alpha = math.erfc(_number(z, "z") / math.sqrt(2.0))
    if alpha == 0.0:
        raise ValidationError(f"z = {z} is so large that alpha underflows to 0")
    return alpha


def _power(nu: float, critical: float, dof: int) -> float:
    """Return P(|T'| > t_c) of a noncentral t, nu >= 0.

    The lower tail is taken as the upper tail at -nu: scipy's ``nct.cdf(-t_c,
    dof, nu)`` returns NaN for large nu (scipy 1.18), where it is ~0. A
    division warning (scipy 1.13, D-123) is harmless; a convergence warning of
    the Boost series, or a NaN short of saturation, is refused (D-124).
    """
    with warnings.catch_warnings(record=True) as caught, np.errstate(divide="ignore"):
        warnings.simplefilter("always")
        value = float(nct.sf(critical, dof, nu) + nct.sf(critical, dof, -nu))
    if math.isfinite(value) and not caught:
        return min(max(value, 0.0), 1.0)
    if nu >= NU_SATURATION * max(critical, 1.0):
        return 1.0
    raise ValidationError(
        f"scipy's noncentral t is not reliable at the critical value t_c = "
        f"{critical:.4g} with {dof} degrees of freedom (nu = {nu:.4g}): lower z "
        "or use more replicas"
    )


def _noncentrality(m: int, z: object, power: object) -> float:
    """Return nu* with detection power ``power`` for M replicas at z."""
    alpha = _alpha(z)
    target = _number(power, "power")
    if not alpha < target < 1.0:
        raise ValidationError(f"power must be in (alpha = {alpha:.4g}, 1), got {power}")
    critical = float(student_t.isf(alpha / 2.0, m - 1))
    dof = m - 1
    high = critical + max(float(student_t.ppf(target, dof)), 0.0) + 1.0
    for _ in range(BRACKET_DOUBLINGS):
        if _power(high, critical, dof) >= target:
            break
        high *= 2.0
    else:
        raise ValidationError(
            f"no noncentrality up to {high:.4g} reaches power {target} at the "
            f"critical value t_c = {critical:.4g} ({dof} degrees of freedom)"
        )
    root = brentq(lambda nu: _power(nu, critical, dof) - target, 0.0, high, xtol=1e-13)
    return float(root)


def _ratio(numerator: float, denominator: float, name: str) -> float:
    """Return numerator / denominator; raise if it overflows."""
    value = numerator / denominator
    if not math.isfinite(value):
        raise ValidationError(f"{name} = {numerator} / {denominator} is out of range")
    return value


def _in_range(value: float, name: str) -> float:
    """Return ``value``; raise unless finite and positive (D-120)."""
    if not (math.isfinite(value) and value > 0.0):
        raise ValidationError(
            f"{name} is out of floating-point range ({value}); rescale the inputs"
        )
    return value


def _window_ratio(x: float) -> float:
    """Return sigma_W^2 / sigma^2 = 2 (x - 1 + exp(-x)) / x^2, finite at x -> 0."""
    if x >= SERIES_BELOW:
        return 2.0 * ((x + math.expm1(-x)) / x) / x
    return 2.0 * _series(x, 2)


def _paired_ratio(x: float) -> float:
    """Return (x - E - E^2 / 2) / x^2, E = 1 - exp(-x), finite at x -> 0."""
    if x >= SERIES_BELOW:
        e = -math.expm1(-x)
        return ((x - e - e * e / 2.0) / x) / x
    return x * _series(x, 3)


def _series(x: float, order: int) -> float:
    """Return a window integral over x^order by its Taylor series, 0 <= x < 1.

    Order 2 is ``(x - 1 + exp(-x)) / x^2 = sum_{k>=2} (-x)^(k-2) / k!``;
    order 3 is ``(x - E - E^2 / 2) / x^3 = sum_{k>=3} (-x)^(k-3) (2 -
    2^(k-1)) / k!``, E = 1 - exp(-x). Dividing by x^order before summing keeps
    them finite for any x, however small.
    """
    k = np.arange(order, order + SERIES_TERMS, dtype=np.float64)
    factorial = np.exp(np.cumsum(np.log(np.arange(1.0, k[-1] + 1.0))))[order - 1 :]
    weights = 1.0 if order == 2 else 2.0 - 2.0 ** (k - 1.0)
    sign = (-1.0) ** order  # (-x)^k = (-1)^order x^order (-x)^(k - order)
    return sign * float(np.sum((-x) ** (k - order) * weights / factorial))


def _frame_times(times: ArrayLike) -> FloatArray:
    """Return frame times as floats; raise unless 1-D, finite, >= 0, increasing."""
    try:
        t = np.asarray(times, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"frame times must be real numbers: {exc}") from exc
    if t.ndim != 1 or t.size == 0:
        raise ValidationError(f"frame times must be 1-D and non-empty, shape {t.shape}")
    if not (np.all(np.isfinite(t)) and t[0] >= 0.0):
        raise ValidationError("frame times must be finite and >= 0")
    if np.any(np.diff(t) <= 0.0):
        raise ValidationError("frame times must be strictly increasing")
    return t


def _lagged_sum(decay: FloatArray, weights: FloatArray) -> float:
    """Return ``2 sum_i A_i``, ``A_i = decay_i (A_{i-1} + weights_i)``, A_{-1} = 0.

    The off-diagonal half of the frame double sums. The terms are
    non-negative and nearly equal over long windows, where a plain running
    sum drifts (1e-11 relative at 2e6 frames, D-270), so the sum is
    compensated (Neumaier).
    """
    lagged, total, carry = 0.0, 0.0, 0.0
    # Python floats in bounded chunks: as fast as a list, without its memory.
    for start in range(0, decay.size, _CHUNK):  # bounded by the frames
        chunk = slice(start, start + _CHUNK)
        for d, w in zip(decay[chunk].tolist(), weights[chunk].tolist(), strict=True):
            lagged = d * (lagged + w)
            new = total + lagged
            if total >= lagged:
                carry += (total - new) + lagged
            else:
                carry += (lagged - new) + total
            total = new
    return 2.0 * (total + carry)


def _evenly_spaced_ratio(n: int, step: float) -> float:
    """Return var / sigma^2 of the mean of n OU frames ``step`` tau apart.

    Lag by lag, ``(1/n^2)(n + 2 sum_k (n - k) phi^k)``, up to DIRECT_FRAMES;
    beyond, the closed form ``(1/n)(coth(step / 2) - 2 phi (1 - phi^n) / (n (1
    - phi)^2))``, phi = exp(-step), whose subtraction loses at most a factor
    1 / (n (1 - phi)) of the precision.
    """
    if n <= DIRECT_FRAMES:
        k = np.arange(1, n, dtype=np.float64)
        return (n + 2.0 * float(np.sum((n - k) * np.exp(-k * step)))) / n / n
    one_minus = -math.expm1(-step)
    tail = 2.0 * math.exp(-step) * -math.expm1(-n * step) / (n * one_minus) / one_minus
    return (1.0 / math.tanh(step / 2.0) - tail) / n


def _fewest_frames(ratio: float, step: float) -> int:
    """Return n - 1 for the fewest n frames ``step`` tau apart with var <= ratio.

    The mean of n frames has var / sigma^2 <= coth(step / 2) / n, so n =
    ceil(coth(step / 2) / ratio) frames detect; bisection finds the fewest.
    """
    top = math.ceil(_in_range(1.0 / math.tanh(step / 2.0) / ratio, "the frames"))
    if top > MAX_FRAMES:
        raise ValidationError(
            f"the window needs about {top:.3g} frames, more than {MAX_FRAMES}"
        )
    low, high = 1, max(top, 2)  # ratio(low) = 1 > ratio; ratio(high) <= ratio
    for _ in range(high.bit_length() + 1):
        if high - low <= 1:
            break
        middle = (low + high) // 2
        low, high = (
            (low, middle)
            if _evenly_spaced_ratio(middle, step) <= ratio
            else (middle, high)
        )
    return high - 1
