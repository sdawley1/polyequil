"""Tests of the power-analysis helper (polyequil.power_analysis.estimate)."""

import math

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.integrate import quad
from scipy.stats import t as student_t

from polyequil.conventions import DETECTION_POWER, DETECTION_Z
from polyequil.errors import ValidationError
from polyequil.power_analysis import estimate
from polyequil.power_analysis.estimate import (
    critical_value,
    detectable_effect,
    detection_power,
    paired_window_sd,
    required_replicas,
    required_window,
    window_variance,
)

ALPHA = math.erfc(DETECTION_Z / math.sqrt(2.0))
replica_counts = st.integers(2, 200)
sds = st.floats(1e-3, 1e3)
taus = st.floats(1e-3, 1e4)
powers = st.floats(0.01, 0.99)


def discrete_pair_variance(phi, sigma2, first, last):
    """Var(d) of two AR(1) branches of one start, window frames first..last."""
    t = np.arange(first, last + 1)
    n = t.size
    var = sigma2 * np.sum(phi ** np.abs(t[:, None] - t[None, :])) / n**2
    cov = sigma2 * np.mean(phi**t) ** 2
    return 2.0 * (var - cov)


# ============================================================
# critical value and power
# ============================================================


def test_critical_value_of_16_replicas():
    assert critical_value(16) == pytest.approx(3.586423226, rel=1e-8)


@given(replica_counts, st.floats(1.0, 5.0))
def test_critical_value_round_trips_to_alpha(m, z):
    alpha = math.erfc(z / math.sqrt(2.0))
    tc = critical_value(m, z=z)
    assert 2.0 * student_t.sf(tc, m - 1) == pytest.approx(alpha, rel=1e-8)
    assert tc > z


def test_critical_value_tends_to_z_for_many_replicas():
    assert critical_value(10**8) == pytest.approx(DETECTION_Z, rel=1e-6)


def test_power_at_zero_effect_is_alpha():
    for m in (2, 4, 16, 1000):
        assert detection_power(0.0, 1.0, m) == pytest.approx(ALPHA, rel=1e-9)


@pytest.mark.parametrize(("m", "effect"), [(4, 4.0), (4, 6.0), (16, 0.9), (16, 1.2)])
def test_power_matches_a_monte_carlo_of_the_paired_t(m, effect):
    """Simulate M paired differences N(effect, 1) and apply the paired t test."""
    rng = np.random.default_rng(m * 100 + int(10 * effect))
    trials = 40000
    d = rng.normal(effect, 1.0, size=(trials, m))
    t = d.mean(axis=1) / (d.std(axis=1, ddof=1) / np.sqrt(m))
    rate = np.mean(np.abs(t) > critical_value(m))
    p = detection_power(effect, 1.0, m)
    assert abs(rate - p) < 4.0 * np.sqrt(p * (1 - p) / trials)


@pytest.mark.parametrize(
    ("m", "power", "expected"),
    [(16, 0.5, 0.88), (16, 0.8, 1.13), (4, 0.5, 4.1), (4, 0.8, 5.8)],
)
def test_detectable_effects_of_the_science_plan(m, power, expected):
    """docs: delta_50 = 0.88 sigma_d at M = 16, 4.1 sigma_d at M = 4, etc."""
    assert detectable_effect(1.0, m, power=power) == pytest.approx(expected, abs=0.05)


@given(sds, replica_counts, powers)
def test_detectable_effect_has_the_requested_power(sd, m, power):
    effect = detectable_effect(sd, m, power=power)
    assert detection_power(effect, sd, m) == pytest.approx(power, abs=1e-8)


@given(sds, st.integers(2, 100), powers)
def test_detectable_effect_falls_with_replicas_and_scales_with_sd(sd, m, power):
    one = detectable_effect(1.0, m, power=power)
    assert detectable_effect(sd, m, power=power) == pytest.approx(sd * one, rel=1e-9)
    assert detectable_effect(1.0, m + 1, power=power) < one


@given(sds, st.integers(2, 120), st.sampled_from([0.5, 0.8]))
@example(1.0, 16, 0.5)
def test_required_replicas_inverts_detectable_effect(sd, m, power):
    effect = detectable_effect(sd, m, power=power)
    assert required_replicas(effect, sd, power=power, max_replicas=128) == m
    assert required_replicas(effect * 1.001, sd, power=power, max_replicas=128) <= m


@given(sds, st.floats(0.1, 1e2), st.floats(1.0, 2.0))
def test_required_replicas_falls_with_the_effect(sd, ratio, factor):
    effect = ratio * sd
    smaller = required_replicas(effect * factor, sd, max_replicas=2048)
    assert smaller <= required_replicas(effect, sd, max_replicas=2048)


def test_required_replicas_raises_beyond_the_maximum():
    with pytest.raises(ValidationError, match="max_replicas"):
        required_replicas(0.01, 1.0, max_replicas=64)


# ============================================================
# window variance and the branched pair (Ornstein-Uhlenbeck)
# ============================================================


def test_window_variance_equals_a_numerical_integral():
    sd, tau, window = 2.0, 3.0, 7.0
    integral, _ = quad(lambda s: (window - s) * np.exp(-s / tau), 0.0, window)
    exact = sd**2 * 2.0 * integral / window**2
    assert window_variance(sd, tau, window) == pytest.approx(exact, rel=1e-12)


def test_window_variance_limits():
    assert window_variance(1.0, 1e6, 1.0) == pytest.approx(1.0, rel=1e-6)
    assert window_variance(1.0, 1.0, 1e6) == pytest.approx(2.0 / 1e6, rel=1e-5)


@given(sds, taus, st.floats(1e-6, 1e6), st.floats(1.01, 10.0))
@example(1.0, 1.0, 1.0, 1.01)
def test_window_variance_falls_with_the_window_and_is_bounded(sd, tau, window, k):
    v = window_variance(sd, tau, window)
    assert 0.0 < v <= sd**2 * (1 + 1e-12)
    assert window_variance(sd, tau, k * window) <= v * (1 + 1e-12)
    assert v <= sd**2 * 2.0 * tau / window * (1 + 1e-12)


def test_paired_sd_matches_discrete_sums_on_a_fine_grid():
    """Frames every tau / 400: the OU integrals and the AR(1) sums agree to O(dt)."""
    tau, dt = 1.0, 1.0 / 400
    phi = math.exp(-dt / tau)
    for start, stop in [(0.0, 1.0), (0.5, 3.0), (2.0, 2.5)]:
        first, last = round(start / dt), round(stop / dt)
        exact = discrete_pair_variance(phi, 1.0, first, last)
        got = paired_window_sd(1.0, tau, start, stop) ** 2
        assert got == pytest.approx(exact, rel=1e-2)


def test_discrete_branch_sums_match_a_monte_carlo_of_branched_ar1():
    """The covariance model itself: 4000 pairs of AR(1) branches from one start."""
    rng = np.random.default_rng(17)
    phi, pairs, first, last = 0.9, 4000, 5, 30
    x0 = rng.normal(size=pairs) / math.sqrt(1 - phi**2)
    branches = np.empty((2, pairs, last + 1))
    for b in range(2):
        x = x0.copy()
        for t in range(last + 1):
            if t:
                x = phi * x + rng.normal(size=pairs)
            branches[b, :, t] = x
    d = branches[0, :, first:].mean(axis=1) - branches[1, :, first:].mean(axis=1)
    exact = discrete_pair_variance(phi, 1 / (1 - phi**2), first, last)
    assert abs(d.var(ddof=1) / exact - 1) < 4.0 * math.sqrt(2.0 / (pairs - 1))


def test_paired_sd_limits():
    """Fast: independent windows, 2 var; slow: 2 sigma^2 (2 t0 + 2 T / 3) / tau."""
    fast = paired_window_sd(1.5, 1.0, 50.0, 60.0) ** 2
    assert fast == pytest.approx(2 * window_variance(1.5, 1.0, 10.0), rel=1e-12)
    tau, start, stop = 1e7, 2.0, 5.0
    slow = paired_window_sd(1.5, tau, start, stop) ** 2
    expected = 2 * 1.5**2 * (2 * start + 2 * (stop - start) / 3) / tau
    assert slow == pytest.approx(expected, rel=1e-5)


@given(sds, taus, st.floats(0.0, 1e4), st.floats(1e-4, 1e4))
@example(1.0, 1.0, 0.0, 1.0)  # the series switch
@example(1.0, 1e4, 0.0, 1e-4)  # deep in the series
def test_paired_sd_is_between_zero_and_independent_windows(sd, tau, start, length):
    paired = paired_window_sd(sd, tau, start, start + length) ** 2
    independent = 2.0 * window_variance(sd, tau, length)
    assert 0.0 < paired <= independent * (1 + 1e-9)


@given(st.floats(0.9, 1.1))
def test_paired_sd_is_continuous_across_the_series_switch(x):
    near = paired_window_sd(1.0, 1.0, 0.3, 0.3 + x)
    after = paired_window_sd(1.0, 1.0, 0.3, 0.3 + x * (1 + 1e-9))
    assert after == pytest.approx(near, rel=1e-6)


# ============================================================
# required window
# ============================================================


@given(sds, taus, st.integers(2, 64), st.floats(0.05, 0.9))
@settings(deadline=None)
def test_required_window_round_trips(sd, tau, m, fraction):
    """An effect below what one instant detects needs a window that just detects it."""
    instant = detectable_effect(math.sqrt(2.0) * sd, m)
    effect = fraction * instant
    window = required_window(effect, sd, tau, m)
    paired = math.sqrt(2.0 * window_variance(sd, tau, window))
    assert detectable_effect(paired, m) == pytest.approx(effect, rel=1e-6)


def test_required_window_approaches_the_fast_limit():
    """T = 4 tau (nu* sigma / delta)^2 / M when T >> tau."""
    sd, tau, m = 1.0, 2.0, 16
    nu = detectable_effect(1.0, m) * math.sqrt(m)
    effect = 0.01
    fast = 4 * tau * (nu * sd / effect) ** 2 / m
    assert required_window(effect, sd, tau, m) == pytest.approx(fast, rel=1e-3)


def test_an_effect_one_instant_detects_needs_no_window():
    assert required_window(100.0, 1.0, 1.0, 16) == 0.0


# ============================================================
# error contract
# ============================================================


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: critical_value(1), "replicas"),
        (lambda: critical_value(2.0), "replicas"),  # type: ignore[arg-type]
        (lambda: critical_value(True), "replicas"),
        (lambda: critical_value(4, z=0.0), "z"),
        (lambda: critical_value(4, z=40.0), "z"),
        (lambda: detection_power(-1.0, 1.0, 4), "effect"),
        (lambda: detection_power(1.0, 0.0, 4), "paired_sd"),
        (lambda: detection_power(float("nan"), 1.0, 4), "effect"),
        (lambda: detectable_effect(1.0, 4, power=1.0), "power"),
        (lambda: detectable_effect(1.0, 4, power=0.001), "power"),
        (lambda: required_replicas(0.0, 1.0), "effect"),
        (lambda: required_replicas(1.0, 1.0, max_replicas=1), "max_replicas"),
        (lambda: window_variance(1.0, 0.0, 1.0), "tau"),
        (lambda: window_variance(1.0, 1.0, 0.0), "window"),
        (lambda: window_variance(-1.0, 1.0, 1.0), "sd"),
        (lambda: paired_window_sd(1.0, 1.0, 2.0, 2.0), "stop"),
        (lambda: paired_window_sd(1.0, 1.0, -1.0, 2.0), "start"),
        (lambda: paired_window_sd(1.0, 1.0, 0.0, float("inf")), "stop"),
        (lambda: required_window(0.0, 1.0, 1.0, 4), "effect"),
    ],
)
def test_bad_input_is_refused(call, match):
    with pytest.raises(ValidationError, match=match):
        call()


# ============================================================
# review fixes (D-117, D-120, D-123, D-124)
# ============================================================


def test_regression_D117_a_huge_noncentrality_has_power_one():
    """D-117: detection_power(1e12, 1, 16) was NaN (scipy's nct beyond nu ~ 1e10)."""
    for m in (2, 4, 16, 1024):
        assert detection_power(1e12, 1.0, m) == 1.0
    assert detection_power(1.0, 1e-300, 16) == 1.0


@given(
    st.floats(0.0, 1e300),
    st.floats(1e-300, 1e300),
    st.integers(2, 2000),
)
@example(1e12, 1.0, 16)
@example(0.0, 1e-300, 2)
def test_detection_power_is_always_a_probability(effect, sd, m):
    power = detection_power(effect, sd, m)
    assert ALPHA * (1 - 1e-9) <= power <= 1.0


def test_regression_D120_extreme_window_arguments_never_raise_bare_errors():
    """D-120: tiny or huge ratios gave ZeroDivisionError, OverflowError or NaN."""
    assert window_variance(1.0, 1e200, 1.0) == pytest.approx(1.0)
    assert paired_window_sd(1.0, 1e200, 0.0, 1.0) > 0.0
    for call in (
        lambda: window_variance(1e200, 1.0, 1.0),
        lambda: window_variance(1.0, 1e-200, 1e200),
        lambda: paired_window_sd(1.0, 1e-300, 0.0, 1e300),
        lambda: required_window(1e-200, 1.0, 1.0, 16),
        lambda: required_window(0.5, 1e200, 1.0, 16),
    ):
        with pytest.raises(ValidationError, match="range"):
            call()
    # representable: the fast limit 4 tau (nu* sigma / delta)^2 / M
    nu = detectable_effect(1.0, 16) * 4.0
    assert required_window(1e-150, 1.0, 1.0, 16) == pytest.approx(
        4 * (nu / 1e-150) ** 2 / 16, rel=1e-9
    )


extreme = st.floats(1e-300, 1e300)


@given(extreme, extreme, extreme, st.floats(0.0, 1e300))
@example(1.0, 1e200, 1.0, 0.0)
@example(1.0, 1e-300, 1e300, 0.0)
def test_window_helpers_return_a_finite_number_or_raise(sd, tau, length, start):
    for call in (
        lambda: window_variance(sd, tau, length),
        lambda: paired_window_sd(sd, tau, start, start + length),
        lambda: required_window(length, sd, tau, 16),
    ):
        try:
            value = call()
        except ValidationError:
            continue
        assert math.isfinite(value) and value >= 0.0


def test_regression_D123_scipy_division_warnings_are_silenced(monkeypatch):
    """D-123: scipy 1.13's nct.sf warns 'divide by zero' on the default path,
    which filterwarnings = error turns into a failure. Simulated here."""
    real = estimate.nct.sf

    def noisy_sf(*args):
        np.divide(np.ones(1), np.zeros(1))
        return real(*args)

    monkeypatch.setattr(estimate.nct, "sf", noisy_sf)
    assert detectable_effect(1.0, 4) == pytest.approx(4.1, abs=0.05)


def test_regression_D124_a_large_z_for_few_replicas_raises_cleanly():
    """D-124: z = 8 with M = 2 raised an internal 'cannot happen' error, and
    z = 5 with M = 2 emitted 228 RuntimeWarnings (scipy's Boost series did not
    converge), so the number it returned was not trustworthy."""
    for z in (5.0, 8.0):  # scipy's series does not converge at t_c ~ 1e5, 1e14
        with pytest.raises(ValidationError, match="critical value"):
            detectable_effect(1.0, 2, z=z)
    effect = detectable_effect(1.0, 4, z=5.0)  # t_c = 47: converges
    assert detection_power(effect, 1.0, 4, z=5.0) == pytest.approx(0.5, abs=1e-6)


@pytest.mark.slow
@given(st.floats(1.0, 8.0), st.integers(2, 16))
@example(5.0, 2)
@example(8.0, 2)
@settings(deadline=None, max_examples=40)
def test_detectable_effect_has_its_power_or_raises_for_any_z(z, m):
    try:
        effect = detectable_effect(1.0, m, z=z)
    except ValidationError:
        return
    assert detection_power(effect, 1.0, m, z=z) == pytest.approx(0.5, abs=1e-6)


def test_the_default_power_is_the_convention():
    assert detectable_effect(1.0, 16) == detectable_effect(
        1.0, 16, power=DETECTION_POWER
    )
    assert required_replicas(1.0, 1.0) == required_replicas(
        1.0, 1.0, power=DETECTION_POWER
    )


def test_a_bracket_that_never_reaches_the_power_raises(monkeypatch):
    monkeypatch.setattr(estimate, "BRACKET_DOUBLINGS", 0)
    with pytest.raises(ValidationError, match="no noncentrality"):
        detectable_effect(1.0, 4, power=0.99)
