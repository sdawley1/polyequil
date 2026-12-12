"""Tests of decorrelation times (polyequil.observables.autocorrelation)."""

import pickle

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.stats import t as student_t

from polyequil.conventions import (
    AUTOCORRELATION_MIN_LENGTH,
    AUTOCORRELATION_TIME,
    AUTOCORRELATION_WINDOW,
)
from polyequil.errors import ValidationError
from polyequil.observables import autocorrelation_time, block_average
from polyequil.observables.autocorrelation import (
    BELOW_SPACING,
    NO_PLATEAU,
    RESOLVED,
    TOO_SHORT,
    WINDOW_OPEN,
    WINDOW_SENSITIVE,
    AutocorrelationTime,
    autocorrelation,
)
from polyequil.power_analysis.estimate import critical_value
from tests.conftest import (
    ar1_ensemble,
    ar1_series,
    complex_ar1_ensemble,
    complex_ar1_tau,
    time_resolved,
)
from tests.strategies import ar1_cases


def ar1_tau(phi):
    """Exact tau_int of an AR(1), in spacings (T7)."""
    return (1 + phi) / (2 * (1 - phi))


def brute_autocorrelation(x, max_lag):
    """Double loop over replicas, lags and times; pooled-mean centring."""
    n, m = x.shape
    mu = x.mean()
    c = np.zeros(max_lag + 1)
    for j in range(max_lag + 1):
        for i in range(m):
            total = 0.0
            for t in range(n - j):
                total += (x[t, i] - mu) * (x[t + j, i] - mu)
            c[j] += total / (n - j) / m
    return c / c[0]


def sokal_tau(rho, c=AUTOCORRELATION_WINDOW):
    """Sokal's window by a plain loop over W; returns (tau, W) in spacings."""
    total = 0.5
    for w in range(1, rho.size):
        total += rho[w]
        if w >= c * total:
            return total, w
    raise AssertionError("window did not close")


# ============================================================
# autocorrelation
# ============================================================


@given(st.integers(2, 30), st.integers(1, 4), st.integers(0, 2**32 - 1))
def test_autocorrelation_equals_a_brute_force_double_loop(n, m, seed):
    x = np.random.default_rng(seed).normal(size=(n, m)) * 3.0 + 1.0
    max_lag = n - 1
    np.testing.assert_allclose(
        autocorrelation(x, max_lag=max_lag),
        brute_autocorrelation(x, max_lag),
        rtol=1e-9,
        atol=1e-9,
    )


def test_autocorrelation_of_one_series_treats_it_as_one_replica():
    x = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    np.testing.assert_allclose(
        autocorrelation(x, max_lag=3),
        brute_autocorrelation(x[:, None], 3),
        rtol=1e-12,
        atol=1e-12,
    )


def test_autocorrelation_is_centred_on_the_pooled_mean_not_each_replica():
    """Two replicas of constant but different values: centring each on its own
    mean would leave nothing; pooled centring sees a perfectly persistent signal."""
    x = np.column_stack([np.full(8, 1.0), np.full(8, -1.0)])
    np.testing.assert_allclose(autocorrelation(x, max_lag=4), np.ones(5))


def test_autocorrelation_keeps_trailing_axes():
    x = np.random.default_rng(0).normal(size=(40, 3, 2, 2))
    rho = autocorrelation(x, max_lag=5)
    assert rho.shape == (6, 2, 2)
    np.testing.assert_allclose(
        rho[:, 1, 0], brute_autocorrelation(x[:, :, 1, 0], 5), rtol=1e-9
    )


@pytest.mark.parametrize(
    ("samples", "max_lag", "match"),
    [
        (np.ones((10, 2)), None, "constant"),
        (np.array([1.0, np.nan, 2.0]), None, "finite"),
        (np.array(["a", "b"]), None, "real numbers"),
        (np.array(1.0), None, "time axis"),
        (np.array([1.0]), None, "at least 2"),
        (np.arange(10.0), 10, "max_lag"),
        (np.arange(10.0), -1, "max_lag"),
        (np.arange(10.0), 2.5, "max_lag"),
    ],
)
def test_autocorrelation_refuses_bad_input(samples, max_lag, match):
    with pytest.raises(ValidationError, match=match):
        autocorrelation(samples, max_lag=max_lag)


# ============================================================
# autocorrelation_time: exact references
# ============================================================


def _within(result, exact, k=4.0):
    tau = float(result.tau.value)
    error = float(result.tau.error)
    assert error > 0
    assert abs(tau - exact) < k * error, (tau, exact, error)


@pytest.mark.parametrize("phi", [0.5, 0.8, 0.9])
def test_T7_ar1_integrated_time_is_recovered(phi):
    """AR(1): tau_int / spacing = (1 + phi) / (2 (1 - phi)), within 4 jackknife s.e."""
    x = ar1_ensemble(phi, 4096, 16, seed=int(phi * 100))
    result = autocorrelation_time(x, spacing=0.5)
    _within(result, 0.5 * ar1_tau(phi))
    assert result.resolved.all()
    assert str(result.status) == RESOLVED
    assert result.spacing == 0.5
    assert result.replica_count == 16
    assert result.length == 4096
    assert result.convention == AUTOCORRELATION_TIME
    # the window closed where a plain loop over the same rho closes it
    _, w = sokal_tau(np.asarray(result.autocorrelation))
    assert int(result.window) == w


def test_white_noise_has_half_a_spacing_and_is_reported_unresolved():
    x = np.random.default_rng(5).normal(size=(4096, 8))
    result = autocorrelation_time(x, spacing=2.0)
    _within(result, 1.0)
    assert str(result.status) == BELOW_SPACING
    assert not result.resolved.any()


def test_square_of_a_gaussian_ar1_has_rho_phi_squared():
    """x^2 of a Gaussian AR(1): rho_j = phi^(2j), tau = (1+phi^2) / (2 (1-phi^2))."""
    phi = 0.9
    x = ar1_ensemble(phi, 8192, 16, seed=3) ** 2
    _within(autocorrelation_time(x), ar1_tau(phi**2))


def test_a_sum_of_comparable_modes_is_recovered():
    """Independent AR(1) with variance shares w, 1 - w: tau = w tau1 + (1 - w) tau2."""
    a = ar1_ensemble(0.5, 8192, 16, seed=7)
    b = ar1_ensemble(0.9, 8192, 16, seed=8)
    va, vb = 1 / (1 - 0.25), 1 / (1 - 0.81)
    w = va / (va + vb)
    _within(autocorrelation_time(a + b), w * ar1_tau(0.5) + (1 - w) * ar1_tau(0.9))


def test_a_hidden_slow_mode_is_missed_by_the_window_and_flagged():
    """A weak slow mode under a fast one: Sokal's window closes on the fast mode
    and underestimates tau; the block scan disagrees, so it is not consistent."""
    fast = ar1_ensemble(0.5, 16384, 16, seed=21)
    slow = ar1_ensemble(0.995, 16384, 16, seed=22)
    vf, vs = 1 / (1 - 0.25), 0.04**2 / (1 - 0.995**2)  # slow: 10 % of variance
    w = vf / (vf + vs)
    exact = w * ar1_tau(0.5) + (1 - w) * ar1_tau(0.995)
    result = autocorrelation_time(fast + 0.04 * slow)
    tau = float(result.tau.value)
    assert tau < 0.5 * exact
    assert result.block is not None
    assert float(result.block.value) > tau
    assert not bool(result.consistent)


def test_block_cross_check_agrees_on_an_ar1():
    """2 tau var / (n spacing) matches the block error, within their errors."""
    phi = 0.8
    x = ar1_ensemble(phi, 4096, 16, seed=12)
    result = autocorrelation_time(x, spacing=0.5)
    assert result.block is not None
    assert bool(result.block_converged)
    assert bool(result.consistent)
    # independent: block errors of each replica, against the exact variance
    se2 = np.mean([float(block_average(c).estimate.error) ** 2 for c in x.T])
    sigma2 = 1 / (1 - phi**2)
    independent = 0.5 * 4096 * se2 / sigma2 * 0.5
    assert abs(float(result.block.value) - independent) < 4 * float(result.block.error)


def test_one_replica_uses_the_madras_sokal_error():
    x = ar1_ensemble(0.8, 8192, 1, seed=4)
    result = autocorrelation_time(x)
    tau, w = float(result.tau.value), int(result.window)
    expected = tau * np.sqrt(2 * (2 * w + 1) / 8192)
    np.testing.assert_allclose(float(result.tau.error), expected, rtol=1e-12)
    assert np.isnan(result.drift_z)
    _within(result, ar1_tau(0.8))


def test_jackknife_error_equals_an_explicit_delete_one_loop():
    x = ar1_ensemble(0.6, 1024, 5, seed=9)
    result = autocorrelation_time(x)
    w = int(result.window)
    loo = np.array(
        [
            0.5 + autocorrelation(np.delete(x, i, axis=1), max_lag=w)[1:].sum()
            for i in range(5)
        ]
    )
    se = np.sqrt(4 / 5 * np.sum((loo - loo.mean()) ** 2))
    np.testing.assert_allclose(float(result.tau.error), se, rtol=1e-9)


def test_vector_observables_are_handled_one_component_at_a_time():
    a = ar1_ensemble(0.3, 2048, 4, seed=1)
    b = ar1_ensemble(0.8, 2048, 4, seed=2)
    both = autocorrelation_time(np.stack([a, b], axis=-1), allow_unresolved=True)
    assert both.tau.value.shape == (2,)
    for k, x in enumerate((a, b)):
        alone = autocorrelation_time(x, allow_unresolved=True)
        np.testing.assert_allclose(both.tau.value[k], alone.tau.value, rtol=1e-12)
        np.testing.assert_allclose(both.tau.error[k], alone.tau.error, rtol=1e-12)
        assert both.window[k] == alone.window
        assert both.status[k] == alone.status


def test_stride_thins_before_estimating():
    x = ar1_ensemble(0.9, 8192, 8, seed=6)
    thinned = autocorrelation_time(x, spacing=0.5, stride=4)
    direct = autocorrelation_time(x[::4], spacing=2.0)
    assert thinned == direct
    assert thinned.length == 2048


def test_a_drift_is_reported_as_a_large_paired_z():
    x = ar1_ensemble(0.5, 2048, 8, seed=13)
    stationary = autocorrelation_time(x)
    drifting = autocorrelation_time(
        x + np.linspace(0, 3, 2048)[:, None], allow_unresolved=True
    )
    # the paired t at DETECTION_Z with M - 1 = 7 degrees of freedom
    assert abs(float(stationary.drift_z)) < critical_value(8)
    # planted: half-means 1.5 apart, s.e. of the difference ~0.03, so z ~ 50
    assert float(drifting.drift_z) > 10 * critical_value(8)


# ============================================================
# autocorrelation_time: the reporting rule and errors
# ============================================================


def test_a_window_that_does_not_close_raises():
    walk = np.cumsum(np.random.default_rng(2).normal(size=(256, 4)), axis=0)
    with pytest.raises(ValidationError, match="does not close"):
        autocorrelation_time(walk)
    result = autocorrelation_time(walk, allow_unresolved=True)
    assert str(result.status) == WINDOW_OPEN
    assert int(result.window) == 128


def test_a_series_shorter_than_the_minimum_length_raises():
    phi = 0.95  # tau = 19.5 spacings: needs 390 samples
    x = ar1_ensemble(phi, 300, 8, seed=14)
    with pytest.raises(ValidationError, match="too short"):
        autocorrelation_time(x)
    result = autocorrelation_time(x, allow_unresolved=True)
    assert str(result.status) == TOO_SHORT
    assert AUTOCORRELATION_MIN_LENGTH * float(result.tau.value) > 300


def test_a_chain_scale_series_in_a_500_tau_window_is_refused():
    """R_g^2 of the N = 50 melt: rho is still ~0.45 at 500 tau, so 1000 frames
    every 0.5 tau hold no decorrelation time; it raises, never returns one."""
    tau = 500.0 / np.log(1 / 0.45)
    x = ar1_ensemble(np.exp(-0.5 / tau), 1000, 16, seed=0)
    with pytest.raises(ValidationError, match="does not close"):
        autocorrelation_time(x, spacing=0.5)


def test_regression_D115_a_run_shorter_than_tau_is_not_resolved():
    """D-115: one replica as long as its correlation time closed Sokal's window
    on the false decay of its self-centred autocovariance (tau 13.6 of ~512)."""
    for ratio, replicas, seed in [(1.0, 1, 3), (0.5, 2, 57)]:
        x = ar1_ensemble(np.exp(-1.0 / (ratio * 512)), 512, replicas, seed=seed)
        with pytest.raises(ValidationError, match="no plateau"):
            autocorrelation_time(x)
        result = autocorrelation_time(x, allow_unresolved=True)
        assert str(result.status) == NO_PLATEAU
        assert not bool(result.block_converged)


@given(st.floats(0.125, 5.0), st.integers(1, 16), st.integers(0, 2**32 - 1))
@example(1.0, 1, 3)
@settings(deadline=None)
def test_a_window_shorter_than_tau_never_resolves(ratio, replicas, seed):
    """Exponential correlation time of at least n / 8: always refused (D-115)."""
    n = 512
    x = ar1_ensemble(np.exp(-1.0 / (ratio * n)), n, replicas, seed=seed)
    with pytest.raises(ValidationError, match=r"does not close|too short|no plateau"):
        autocorrelation_time(x)


def test_time_resolved_results_supply_samples_and_spacing():
    x = ar1_ensemble(0.7, 1024, 4, seed=15)
    times = 100.0 + 0.5 * np.arange(1024)
    from_result = autocorrelation_time(time_resolved(x, times))
    assert from_result == autocorrelation_time(x, spacing=0.5)
    assert from_result.spacing == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("make", "kwargs", "match"),
    [
        (lambda x: time_resolved(x, np.r_[0.0, np.cumsum(np.ones(63))]), {}, None),
        (
            lambda x: time_resolved(x, np.r_[0.0, 1.0, 3.0, 4 + np.arange(61.0)]),
            {},
            "uniform",
        ),
        (lambda x: time_resolved(x, np.arange(64.0)), {"spacing": 2.0}, "spacing"),
        (lambda x: x, {"spacing": 0.0}, "spacing"),
        (lambda x: x, {"spacing": float("inf")}, "spacing"),
        (lambda x: x, {"stride": 0}, "stride"),
        (lambda x: x, {"stride": 1.5}, "stride"),
        (lambda x: x, {"stride": 64}, "at least 2"),
        (lambda x: x, {"window": 0.0}, "window"),
        (lambda x: np.ones_like(x), {}, "constant"),
        (lambda x: x[:, :, None] * [1.0, 0.0], {}, "constant"),
    ],
)
def test_autocorrelation_time_refuses_bad_input(make, kwargs, match):
    x = ar1_ensemble(0.2, 64, 3, seed=0)
    if match is None:  # the good case of the table
        autocorrelation_time(make(x), allow_unresolved=True, **kwargs)
        return
    with pytest.raises(ValidationError, match=match):
        autocorrelation_time(make(x), allow_unresolved=True, **kwargs)


def test_a_result_without_samples_is_refused():
    result = time_resolved(ar1_ensemble(0.2, 64, 3, seed=0), np.arange(64.0))
    bare = type(result)(
        kind="frame",
        times=result.times,
        mean=result.mean,
        standard_deviation=result.standard_deviation,
        standard_error=result.standard_error,
        replica_count=3,
        coordinates=result.coordinates,
        metadata={},
    )
    with pytest.raises(ValidationError, match="retain_samples"):
        autocorrelation_time(bare)


@given(ar1_cases())
@settings(deadline=None, max_examples=50)
def test_result_pickles_and_compares_by_value(case):
    _, x = case
    result = autocorrelation_time(x, allow_unresolved=True)
    again = pickle.loads(pickle.dumps(result))
    assert isinstance(again, AutocorrelationTime)
    assert again == result
    assert result != autocorrelation_time(x, spacing=2.0, allow_unresolved=True)
    assert result.__eq__(1) is NotImplemented
    assert not again.window.flags.writeable


# ============================================================
# autocorrelation_time: properties
# ============================================================


@given(ar1_cases(), st.floats(-1e3, 1e3), st.floats(0.01, 100.0), st.booleans())
@settings(deadline=None)
def test_tau_is_invariant_under_affine_maps(case, shift, scale, flip):
    _, x = case
    base = autocorrelation_time(x, allow_unresolved=True)
    moved = autocorrelation_time(
        (-scale if flip else scale) * x + shift, allow_unresolved=True
    )
    np.testing.assert_allclose(moved.tau.value, base.tau.value, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(moved.tau.error, base.tau.error, rtol=1e-5, atol=1e-9)
    assert np.array_equal(moved.status, base.status)


@given(ar1_cases(), st.randoms(use_true_random=False))
@settings(deadline=None)
def test_tau_is_invariant_under_replica_permutation_and_time_reversal(case, rnd):
    _, x = case
    order = list(range(x.shape[1]))
    rnd.shuffle(order)
    base = autocorrelation_time(x, allow_unresolved=True)
    for other in (x[:, order], x[::-1]):
        again = autocorrelation_time(other, allow_unresolved=True)
        np.testing.assert_allclose(again.tau.value, base.tau.value, rtol=1e-9)
        np.testing.assert_allclose(
            again.tau.error, base.tau.error, rtol=1e-7, atol=1e-12
        )
        assert int(again.window) == int(base.window)


@given(ar1_cases(), st.floats(1e-3, 1e3))
@settings(deadline=None)
def test_tau_scales_with_the_spacing(case, spacing):
    _, x = case
    unit = autocorrelation_time(x, allow_unresolved=True)
    scaled = autocorrelation_time(x, spacing=spacing, allow_unresolved=True)
    np.testing.assert_allclose(scaled.tau.value, spacing * unit.tau.value, rtol=1e-12)
    np.testing.assert_allclose(scaled.tau.error, spacing * unit.tau.error, rtol=1e-12)
    assert np.array_equal(scaled.window, unit.window)


@given(ar1_cases())
@settings(deadline=None)
def test_the_window_closes_as_a_plain_loop_closes_it(case):
    _, x = case
    result = autocorrelation_time(x, allow_unresolved=True)
    rho = np.asarray(result.autocorrelation)
    if str(result.status) == WINDOW_OPEN:
        return
    tau, w = sokal_tau(rho)
    assert int(result.window) == w
    np.testing.assert_allclose(float(result.tau.value), tau, rtol=1e-12)
    if str(result.status) in (RESOLVED, BELOW_SPACING):  # not overruled
        assert (str(result.status) == BELOW_SPACING) == (tau < 1.0)


def test_jackknife_interval_covers_the_exact_tau_at_about_the_nominal_rate():
    """200 AR(1) ensembles of M = 16: the t_15 95 % interval covers ~95 %."""
    phi = 0.8
    exact = ar1_tau(phi)
    quantile = student_t.ppf(0.975, 15)
    hits = 0
    for seed in range(200):
        x = ar1_series(phi, 2048, 16, seed=1000 + seed).T
        result = autocorrelation_time(x)
        miss = abs(float(result.tau.value) - exact)
        hits += miss < quantile * float(result.tau.error)
    rate = hits / 200
    assert abs(rate - 0.95) < 4 * np.sqrt(0.95 * 0.05 / 200)


# ============================================================
# review fixes (D-116 .. D-122)
# ============================================================


def test_regression_D116_one_anticorrelated_replica_has_a_non_negative_error():
    """D-116: tau(W) < 0 of one replica gave a negative Madras-Sokal error."""
    for x in (np.tile([1.0, -1.0], 50), ar1_ensemble(-0.9, 2048, 1, seed=0)):
        result = autocorrelation_time(x, allow_unresolved=True)
        tau, w = float(result.tau.value), int(result.window)
        assert tau < 0
        assert float(result.tau.error) == pytest.approx(
            abs(tau) * np.sqrt(2 * (2 * w + 1) / result.length)
        )
        assert str(result.status) in (BELOW_SPACING, WINDOW_SENSITIVE)


@given(st.floats(-0.95, 0.8), st.integers(0, 2**32 - 1))
@example(-0.9, 0)
@settings(deadline=None)
def test_one_replica_of_any_ar1_returns_an_error_bar(phi, seed):
    result = autocorrelation_time(
        ar1_ensemble(phi, 1024, 1, seed=seed), allow_unresolved=True
    )
    assert float(result.tau.error) >= 0.0


def test_regression_D118_an_oscillating_autocorrelation_is_not_resolved():
    """D-118: Re z of a complex AR(1) (r = 0.9, theta = 0.2; exact tau 2.07)
    came out 'resolved' at 2.7 +- 0.05; both Sokal and the blocks overestimate."""
    exact = complex_ar1_tau(0.9, 0.2)
    x = complex_ar1_ensemble(0.9, 0.2, 8192, 16, seed=0)
    result = autocorrelation_time(x, allow_unresolved=True)
    assert str(result.status) == WINDOW_SENSITIVE
    assert float(result.window_sensitivity) > 3.0
    assert not bool(result.consistent)
    assert float(result.tau.value) > exact
    assert result.block is not None
    assert float(result.block.value) > exact
    autocorrelation_time(x)  # an overestimate is reported, not refused


@given(
    st.floats(0.9, 0.99),
    st.floats(0.2, 0.5),
    st.integers(0, 2**32 - 1),
)
@example(0.9, 0.2, 0)
@example(0.99, 0.3, 1)
@settings(deadline=None, max_examples=30)
def test_oscillating_autocorrelations_are_never_resolved(r, theta, seed):
    x = complex_ar1_ensemble(r, theta, 8192, 16, seed=seed)
    result = autocorrelation_time(x, allow_unresolved=True)
    assert str(result.status) != RESOLVED


def test_window_sensitivity_of_good_ar1_is_small():
    """Monotone decay: max |tau(W') - tau(W)| over [W, 2W] stays within ~1 se."""
    sens = [
        float(
            autocorrelation_time(ar1_ensemble(0.8, 2048, 16, seed=s)).window_sensitivity
        )
        for s in range(40)
    ]
    assert np.median(sens) < 2.0
    assert np.mean(np.array(sens) > 3.0) <= 0.1


def test_regression_D119_production_size_series_resolve():
    """D-119: 16 x 1000 frames at phi = 0.9 (tau 9.5, n = 105 tau) were refused
    by the D-115 plateau gate; with M >= 8 the length rule alone decides."""
    for seed in range(10):
        result = autocorrelation_time(ar1_ensemble(0.9, 1000, 16, seed=seed))
        assert str(result.status) in (RESOLVED, WINDOW_SENSITIVE)
        _within(result, ar1_tau(0.9), k=4.5)


@given(st.floats(0.3, 0.9), st.integers(8, 16), st.integers(0, 2**32 - 1))
@example(0.9, 16, 0)
@settings(deadline=None, max_examples=50)
def test_many_replicas_of_a_long_enough_series_are_never_refused(phi, m, seed):
    """n >= 100 tau_int and M >= 8: neither the length rule nor a plateau refuses."""
    result = autocorrelation_time(ar1_ensemble(phi, 1000, m, seed=seed))
    assert str(result.status) not in (TOO_SHORT, NO_PLATEAU, WINDOW_OPEN)


def _resolved_rate(phi, n, replicas, seeds):
    statuses = [
        str(
            autocorrelation_time(
                ar1_ensemble(phi, n, replicas, seed=s), allow_unresolved=True
            ).status
        )
        for s in range(seeds)
    ]
    return np.mean([status == RESOLVED for status in statuses])


def test_chain_scale_series_on_the_100_tau_grid():
    """The plan's R_g^2 case: n = 100 frames, M = 16 (a recorded decision).

    tau = 3.5 frames (n = 29 tau) resolves in 63 % of 300 ensembles (median
    tau_hat / tau = 0.90); tau = 6 frames (n = 17 tau) is refused in 99 %,
    the 1 % that pass having a low tau_hat. Bounds: 4 binomial s.e. at 200.
    """
    seeds = 200

    def band(p):
        return 4 * np.sqrt(p * (1 - p) / seeds)

    assert _resolved_rate(0.75, 100, 16, seeds) >= 0.63 - band(0.63)
    assert _resolved_rate(11 / 13, 100, 16, seeds) <= 0.01 + band(0.01)


def test_the_length_rule_includes_two_standard_errors():
    result = autocorrelation_time(
        ar1_ensemble(0.75, 100, 16, seed=3), allow_unresolved=True
    )
    tau, se = float(result.tau.value), float(result.tau.error)
    long_enough = result.length >= AUTOCORRELATION_MIN_LENGTH * (tau + 2 * se)
    assert (str(result.status) != TOO_SHORT) == long_enough


@pytest.mark.parametrize(
    ("samples", "kwargs", "match"),
    [
        (np.empty((10, 0)), {}, "no values"),
        (np.empty((10, 2, 0)), {}, "no values"),
        (None, {"window": "a"}, "window"),
        (None, {"window": None}, "window"),
        (None, {"spacing": True}, "spacing"),
        (None, {"allow_unresolved": "no"}, "allow_unresolved"),
    ],
)
def test_regression_D121_bad_arguments_raise_validation_errors(samples, kwargs, match):
    """D-121: empty components and a non-numeric window raised bare errors;
    spacing=True and a non-bool allow_unresolved were accepted."""
    x = ar1_ensemble(0.2, 64, 3, seed=0) if samples is None else samples
    with pytest.raises(ValidationError, match=match):
        autocorrelation_time(x, **kwargs)


@given(ar1_cases(), st.sampled_from([1e-170, 1e-100, 1e100, 1e200]))
@example((0.5, ar1_ensemble(0.5, 256, 3, seed=1)), 1e200)
@settings(deadline=None)
def test_tau_is_invariant_under_extreme_scales(case, scale):
    """D-121: samples times 1e200 or 1e-170 broke the autocovariance."""
    _, x = case
    base = autocorrelation_time(x, allow_unresolved=True)
    scaled = autocorrelation_time(scale * x, allow_unresolved=True)
    np.testing.assert_allclose(scaled.tau.value, base.tau.value, rtol=1e-9)
    np.testing.assert_allclose(scaled.tau.error, base.tau.error, rtol=1e-7, atol=1e-12)


def test_regression_D122_result_fields_are_coerced_and_validated():
    """D-122: a float window compared equal to an int one, and junk constructed."""
    result = autocorrelation_time(ar1_ensemble(0.5, 1024, 4, seed=16))
    fields = {name: getattr(result, name) for name in AutocorrelationTime.__slots__}
    again = AutocorrelationTime(**{**fields, "window": result.window.astype(float)})
    assert again.window.dtype == np.int64
    assert again == result
    for name, bad in [
        ("window", "junk"),
        ("spacing", -1.0),
        ("replica_count", 0),
        ("length", 1),
        ("tau", 1.0),
        ("status", np.array("nonsense")),
    ]:
        with pytest.raises(ValidationError, match=name):
            AutocorrelationTime(**{**fields, name: bad})


@given(st.sampled_from(["window", "status", "drift_z", "consistent"]))
@example("window")
def test_equality_requires_matching_dtypes_after_coercion(name):
    result = autocorrelation_time(ar1_ensemble(0.5, 1024, 4, seed=16))
    fields = {n: getattr(result, n) for n in AutocorrelationTime.__slots__}
    rebuilt = AutocorrelationTime(**fields)
    assert rebuilt == result
    assert getattr(rebuilt, name).dtype == getattr(result, name).dtype
