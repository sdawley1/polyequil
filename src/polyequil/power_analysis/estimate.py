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
from the same parent frame (:func:`paired_window_sd`). Those are exact for a
Markov observable only.

The functions are pure: numbers in, numbers out.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math

# ----- third party -----
import numpy as np
from scipy.optimize import brentq
from scipy.stats import nct
from scipy.stats import t as student_t

# ----- local -----
from polyequil.conventions import DETECTION_Z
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
        The power, in [alpha, 1); alpha at zero effect.

    Raises
    ------
    ValidationError
        If ``effect`` is negative or not finite, ``paired_sd`` is not positive
        and finite, or as :func:`critical_value` raises.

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
    power: float = 0.5,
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
        Required power, in (alpha, 1). Default 0.5.

    Returns
    -------
    float
        delta, in the units of ``paired_sd``.

    Raises
    ------
    ValidationError
        If ``paired_sd`` is not positive and finite, ``power`` is not in
        (alpha, 1), or as :func:`critical_value` raises.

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
    power: float = 0.5,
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
        Default 0.5.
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
    (``conventions.POWER_ANALYSIS``). Exact for an Ornstein-Uhlenbeck
    variable averaged continuously over the window; for frames every dt it
    holds to O(dt / tau).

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
        If any argument is not positive and finite.

    Examples
    --------
    >>> from polyequil.power_analysis.estimate import window_variance
    >>> round(window_variance(1.0, 1.0, 1000.0), 6)  # 2 tau / T (1 - tau / T)
    0.001998
    """
    sigma = _number(sd, "sd")
    x = _number(window, "window") / _number(tau, "tau")
    return sigma**2 * 2.0 * _excess(x, 2) / x**2


def paired_window_sd(sd: float, tau: float, start: float, stop: float) -> float:
    """Return sigma_d of two branches of one parent frame, over one window.

    Two branches that start at t = 0 from the same frame of a stationary
    Ornstein-Uhlenbeck variable and then evolve independently have
    ``Cov(x^A(t), x^B(s)) = sigma^2 rho(t) rho(s)``, so their window means over
    [start, stop] differ with variance ``2 (sigma_W^2 - sigma^2 rhobar^2)``,
    ``rhobar = (tau / T)(exp(-start / tau) - exp(-stop / tau))``
    (``conventions.POWER_ANALYSIS``). Long after the branch it is
    ``2 sigma_W^2``; for tau much longer than stop it is
    ``2 sigma^2 (2 start + 2 T / 3) / tau``: the branches diffuse apart, so a
    slow diagnostic is best compared early and briefly.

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
        or not finite, or ``stop`` is not finite and above ``start``.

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
    x, a = (t1 - t0) / scale, t0 / scale
    # sigma_d^2 x^2 / (4 sigma^2) = [x - E - E^2 / 2] + (1 - exp(-2a)) E^2 / 2,
    # E = 1 - exp(-x): two non-negative terms, the first by series for small x.
    e = -math.expm1(-x)
    inner = _excess(x, 3) - math.expm1(-2.0 * a) * e * e / 2.0
    return math.sqrt(4.0 * sigma**2 * inner) / x


def required_window(
    effect: float,
    sd: float,
    tau: float,
    replicas: int,
    *,
    z: float = DETECTION_Z,
    power: float = 0.5,
) -> float:
    """Return the shortest window whose paired test of M parents detects an effect.

    Solves ``detectable_effect(sqrt(2 window_variance(sd, tau, T)), M) =
    effect`` for T: two windows that share no noise, as long after the branch
    (start >> tau) or between unpaired replicas. Long windows approach
    ``T = 4 tau (nu* sigma / delta)^2 / M`` (``conventions.POWER_ANALYSIS``).
    For a window close to the branch use :func:`paired_window_sd`.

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
        Default 0.5.

    Returns
    -------
    float
        T in the units of ``tau``; 0.0 when single instants already detect
        the effect.

    Raises
    ------
    ValidationError
        If an argument is not positive and finite, or as
        :func:`detectable_effect` raises.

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
    ratio = (delta * math.sqrt(m) / nu) ** 2 / (2.0 * sigma**2)  # sigma_W^2/sigma^2
    if ratio >= 1.0:
        return 0.0
    # 1 - x / 3 <= f(x) <= 2 / x for f = sigma_W^2 / sigma^2, so the root is
    # between 3 (1 - ratio) and 2 / ratio.
    low, high = 3.0 * (1.0 - ratio), 2.0 / ratio
    x = brentq(
        lambda x: 2.0 * _excess(x, 2) / x**2 - ratio,
        low,
        high,
        xtol=1e-14 * high,
        rtol=4 * np.finfo(float).eps,
    )
    return float(x) * scale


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
    dof, nu)`` returns NaN for large nu (scipy 1.18), where it is ~0.
    """
    return float(nct.sf(critical, dof, nu) + nct.sf(critical, dof, -nu))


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
    else:  # pragma: no cover - power < 1 is reached long before 2^60 t_c
        raise ValidationError(f"no noncentrality reaches power {target}")
    root = brentq(lambda nu: _power(nu, critical, dof) - target, 0.0, high, xtol=1e-13)
    return float(root)


def _excess(x: float, order: int) -> float:
    """Return a window integral without cancellation: order 2 or 3.

    Order 2 is ``x - 1 + exp(-x)`` (series ``sum_{k>=2} (-x)^k / k!``); order
    3 is ``x - E - E^2 / 2``, E = 1 - exp(-x) (series ``sum_{k>=3} (-x)^k
    (2 - 2^(k-1)) / k!``).
    """
    if x >= SERIES_BELOW:
        e = -math.expm1(-x)
        return x - e if order == 2 else x - e - e * e / 2.0
    k = np.arange(order, order + SERIES_TERMS, dtype=np.float64)
    factorial = np.exp(np.cumsum(np.log(np.arange(1.0, k[-1] + 1.0))))[order - 1 :]
    weights = 1.0 if order == 2 else 2.0 - 2.0 ** (k - 1.0)
    return float(np.sum((-x) ** k * weights / factorial))
