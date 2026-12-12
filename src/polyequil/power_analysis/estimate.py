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
correlated (Ornstein-Uhlenbeck) variable with tau = tau_int from
:func:`polyequil.observables.autocorrelation_time`: the variance of a window
mean (:func:`window_variance`) and the paired s.d. of two branches that start
from the same parent frame (:func:`paired_window_sd`)
(``conventions.WINDOW_VARIANCE``). Those are exact for a Markov observable
only. For a sum of modes (R_g^2 and MSID are sums of Rouse modes) in a window
shorter than tau_int, sigma_d of the single-tau model is a lower bound (by up
to a factor 3 for modes of 10 and 1000 tau in a window of 10 tau), so the
power it implies is an upper bound: there, use the measured zero1 - zero0
sigma_d.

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
    high for a short window. For a sum of modes it is not exact; with tau =
    tau_int it is exact only for a window much longer than every mode.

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
    slow diagnostic is best compared early and briefly. That is also where
    the single-tau model is optimistic: for an observable with several modes
    (R_g^2, MSID) and a window shorter than tau_int the result is a lower
    bound on sigma_d, so use the measured zero1 - zero0 sigma_d there.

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
) -> float:
    """Return the shortest window whose paired test of M parents detects an effect.

    Solves ``detectable_effect(sqrt(2 window_variance(sd, tau, T)), M) =
    effect`` for T: two windows that share no noise, as long after the branch
    (start >> tau) or between unpaired replicas. Long windows approach
    ``T = 4 tau (nu* sigma / delta)^2 / M`` (``conventions.POWER_ANALYSIS``,
    ``conventions.WINDOW_VARIANCE``). For a window close to the branch use
    :func:`paired_window_sd`. For an observable with several modes the
    single-tau window variance is a lower bound when the window is shorter
    than tau_int, so the window returned there is too short; use a measured
    sigma_d.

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
    """
    delta = _number(effect, "effect")
    sigma = _number(sd, "sd")
    scale = _number(tau, "tau")
    m = _replicas(replicas, "replicas")
    nu = _noncentrality(m, z, power)
    q = delta / sigma * math.sqrt(m) / nu  # products, not **: no OverflowError
    ratio = q * q / 2.0  # the sigma_W^2 / sigma^2 that detects delta
    if ratio >= 1.0:
        return 0.0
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
