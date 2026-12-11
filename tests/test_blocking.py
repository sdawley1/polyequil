"""Tests of block averaging (polyequil.observables.blocking)."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from polyequil.conventions import (
    BLOCK_AVERAGE,
    BLOCK_PLATEAU_LEVELS,
    BLOCK_PLATEAU_MIN_COUNT,
    REPLICA_CONSISTENCY,
    REPLICA_SIGNIFICANCE,
)
from polyequil.errors import ValidationError
from polyequil.observables import (
    block_average,
    block_standard_error,
    replica_consistency,
)
from polyequil.observables.blocking import _chi2
from tests.conftest import ar1_mean_variance, ar1_series

values = st.floats(-1e3, 1e3)
series_strategy = st.integers(BLOCK_PLATEAU_MIN_COUNT, 600).flatmap(
    lambda n: hnp.arrays(np.float64, n, elements=values)
)


# ============================================================
# block_standard_error
# ============================================================


def test_fixed_blocks_of_a_known_series():
    """Blocks [1, 2], [3, 4], [5, 6] after dropping the first sample (0)."""
    result = block_standard_error([0.0, 1, 2, 3, 4, 5, 6], 3)
    assert float(result.value) == 3.5
    # block means 1.5, 3.5, 5.5: std (ddof 1) = 2, over sqrt(3)
    np.testing.assert_allclose(result.error, 2.0 / np.sqrt(3.0), rtol=1e-15)


@given(series_strategy, st.integers(2, BLOCK_PLATEAU_MIN_COUNT))
def test_fixed_blocks_match_a_plain_reshape(series, n_blocks):
    size = series.size // n_blocks
    kept = series[series.size - n_blocks * size :]
    means = kept.reshape(n_blocks, size).mean(axis=1)
    result = block_standard_error(series, n_blocks)
    np.testing.assert_allclose(result.value, kept.mean(), rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(
        result.error, means.std(ddof=1) / np.sqrt(n_blocks), rtol=1e-9, atol=1e-9
    )


@pytest.mark.parametrize(
    ("series", "n_blocks", "match"),
    [
        ([[1.0, 2.0], [3.0, 4.0]], 2, "1-D"),
        ([1.0, np.nan, 2.0, 3.0], 2, "finite"),
        ([1.0, 2.0, 3.0], 4, "samples"),
        ([1.0, 2.0, 3.0], 1, "n_blocks"),
        ([1.0, 2.0, 3.0], 2.0, "n_blocks"),
        ([1.0, 2.0, 3.0], True, "n_blocks"),
        (["a", "b"], 2, "real numbers"),
    ],
)
def test_fixed_blocks_reject_bad_input(series, n_blocks, match):
    with pytest.raises(ValidationError, match=match):
        block_standard_error(series, n_blocks)


# ============================================================
# block_average
# ============================================================

N_T7 = 2**14


def _replicas(results):
    """Return the converged block averages, for replica tests."""
    return [r for r in results if r.converged]


def test_T7_block_averaging_recovers_the_ar1_standard_error():
    """T7: 400 AR(1) series, phi = 0.9 (statistical inefficiency 19), n = 2^14."""
    phi, count = 0.9, 400
    exact = np.sqrt(ar1_mean_variance(phi, N_T7))
    results = [
        block_average(x, allow_unconverged=True)
        for x in ar1_series(phi, N_T7, count, seed=11)
    ]
    # noisy deep levels can hide the plateau of a well-sampled series now and
    # then (measured: <= 1 in 400 over three seeds); never more than 1 %
    assert np.mean([result.converged for result in results]) >= 0.99
    results = _replicas(results)
    errors = np.array([float(result.estimate.error) for result in results])
    assert abs(errors.mean() / exact - 1.0) < 0.05
    # the true mean is 0: about 68 % of the intervals of +-1 s.e. hold it
    covered = np.mean(
        [abs(float(r.estimate.value)) < float(r.estimate.error) for r in results]
    )
    assert abs(covered - 0.6827) < 4.0 * np.sqrt(0.6827 * 0.3173 / len(results))


def test_white_noise_plateaus_at_the_first_level():
    rng = np.random.default_rng(3)
    series = rng.normal(size=4096)
    result = block_average(series)
    assert result.converged
    assert result.plateau_level == 0
    np.testing.assert_allclose(
        result.standard_errors[0], series.std(ddof=1) / np.sqrt(series.size), rtol=1e-12
    )
    # the error is the largest over the plateau level and the levels after it
    window = result.standard_errors[: BLOCK_PLATEAU_LEVELS + 1]
    assert float(result.estimate.error) == window.max()
    np.testing.assert_allclose(result.estimate.error, 1 / 64, rtol=0.1)
    assert result.convention == BLOCK_AVERAGE


def test_a_constant_series_has_no_error_at_any_level():
    result = block_average(np.full(100, 2.5))
    assert float(result.estimate.value) == 2.5
    assert result.converged and result.plateau_level == 0
    assert np.all(result.standard_errors == 0.0)


def test_a_random_walk_has_no_plateau_and_raises():
    """A random walk is correlated over its whole length."""
    series = np.cumsum(np.random.default_rng(5).normal(size=1024))
    with pytest.raises(ValidationError, match=r"no plateau.*replicas"):
        block_average(series)
    result = block_average(series, allow_unconverged=True)
    assert not result.converged
    # the deepest level that has the blocks and the levels after it to test
    candidates = np.flatnonzero(result.block_counts >= BLOCK_PLATEAU_MIN_COUNT)
    deepest = min(
        int(candidates[-1]), result.block_counts.size - 1 - BLOCK_PLATEAU_LEVELS
    )
    assert result.plateau_level == deepest
    assert float(result.estimate.error) == result.standard_errors[deepest]


def test_a_slow_mode_over_the_whole_run_raises():
    """tau = n: one trajectory holds about one independent sample."""
    x = ar1_series(1 - 1 / N_T7, N_T7, 1, seed=1)[0]
    with pytest.raises(ValidationError, match="no plateau"):
        block_average(x)


def test_the_levels_halve_the_blocks_and_drop_the_oldest():
    result = block_average(np.arange(150.0), allow_unconverged=True)
    # 150 blocks of 1; 75 of 2; 37 of 4 (the last 148 samples); 18 of 8 and
    # 9 of 16 (the last 144); 4 of 32 and 2 of 64 (the last 128): each odd
    # count drops its oldest block
    assert result.block_sizes.tolist() == [1, 2, 4, 8, 16, 32, 64]
    assert result.block_counts.tolist() == [150, 75, 37, 18, 9, 4, 2]
    with pytest.raises(ValueError, match="read-only"):
        result.standard_errors[0] = 1.0


@given(series_strategy)
def test_every_level_is_the_fixed_block_estimate_of_its_samples(series):
    result = block_average(series, allow_unconverged=True)
    for size, count, error in zip(
        result.block_sizes, result.block_counts, result.standard_errors, strict=True
    ):
        expected = block_standard_error(
            series[series.size - count * size :], int(count)
        )
        np.testing.assert_allclose(error, expected.error, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        result.errors,
        result.standard_errors / np.sqrt(2.0 * (result.block_counts - 1)),
        rtol=1e-12,
    )
    assert np.all(result.block_counts >= 2)
    assert np.all(result.block_sizes == 2 ** np.arange(result.block_sizes.size))
    np.testing.assert_allclose(
        result.estimate.value, series.mean(), rtol=1e-12, atol=1e-9
    )
    level = result.plateau_level
    if result.converged:
        window = result.standard_errors[level : level + BLOCK_PLATEAU_LEVELS + 1]
        assert result.block_counts[level] >= BLOCK_PLATEAU_MIN_COUNT
        assert float(result.estimate.error) == window.max()


@given(series_strategy, values, st.floats(0.01, 100.0), st.booleans())
def test_shifting_and_scaling_the_series(series, shift, scale, flip):
    factor = -scale if flip else scale
    a = block_average(series, allow_unconverged=True)
    b = block_average(factor * series + shift, allow_unconverged=True)
    np.testing.assert_allclose(
        b.standard_errors, scale * a.standard_errors, rtol=1e-9, atol=1e-6
    )
    np.testing.assert_allclose(
        b.estimate.value, factor * a.estimate.value + shift, rtol=1e-9, atol=1e-6
    )


@pytest.mark.parametrize(
    ("series", "match"),
    [
        (np.zeros((80, 2)), "1-D"),
        (np.r_[np.zeros(80), np.inf], "finite"),
        (np.zeros(BLOCK_PLATEAU_MIN_COUNT - 1), "samples"),
        ("abc", "real numbers"),
    ],
)
def test_block_average_rejects_bad_input(series, match):
    with pytest.raises(ValidationError, match=match):
        block_average(series)


# ============================================================
# replica_consistency
# ============================================================


def test_replicas_of_independent_samples_are_consistent_at_the_nominal_rate():
    """300 groups of 4 AR(1) replicas (g = 19): flagged about 1 % of the time."""
    results = [
        block_average(x, allow_unconverged=True)
        for x in ar1_series(0.9, N_T7, 1200, seed=31)
    ]
    groups = [results[i : i + 4] for i in range(0, 1200, 4)]
    tested = [replica_consistency(g) for g in groups if all(r.converged for r in g)]
    assert len(tested) >= 290
    flagged = np.mean([not check.consistent for check in tested])
    # nominal REPLICA_SIGNIFICANCE, plus 4 binomial standard deviations
    p = REPLICA_SIGNIFICANCE
    assert flagged < p + 4.0 * np.sqrt(p * (1 - p) / len(tested))


def test_replicas_that_hide_a_slow_mode_are_flagged():
    """A weak slow mode (tau = n/64) under a fast one: the block errors of the
    replicas that still find a plateau are about 30 % too small; groups of 16
    of them are flagged far above the nominal rate (measured: ~60 %)."""
    slow = 1 - 64 / N_T7
    xs = ar1_series(0.5, N_T7, 1200, seed=144) + 0.5 * ar1_series(
        slow, N_T7, 1200, seed=154
    )
    found = _replicas(block_average(x, allow_unconverged=True) for x in xs)
    groups = [found[i : i + 16] for i in range(0, len(found) - 15, 16)]
    assert len(groups) >= 10
    flagged = np.mean([not replica_consistency(g).consistent for g in groups])
    assert flagged >= 0.3


def test_replicas_with_different_expectations_are_flagged():
    rng = np.random.default_rng(8)
    same = [block_average(rng.normal(size=4096)) for _ in range(8)]
    shifted = [block_average(rng.normal(size=4096) + k) for k in range(8)]
    assert replica_consistency(same).consistent
    check = replica_consistency(shifted)
    assert not check.consistent
    assert check.p_value < 1e-12
    assert check.dof == 7
    assert check.convention == REPLICA_CONSISTENCY
    means = np.array([float(r.estimate.value) for r in shifted])
    np.testing.assert_allclose(check.spread.value, means.mean(), rtol=1e-12)
    np.testing.assert_allclose(
        check.spread.error, means.std(ddof=1) / np.sqrt(8), rtol=1e-12
    )


@given(
    hnp.arrays(np.float64, st.integers(2, 20), elements=st.floats(-100, 100)),
    st.data(),
)
def test_chi2_matches_its_definition(means, data):
    errors = data.draw(
        hnp.arrays(np.float64, means.size, elements=st.floats(0.01, 10.0))
    )
    weights = 1.0 / errors**2
    mu = np.sum(weights * means) / np.sum(weights)
    expected = np.sum((means - mu) ** 2 / errors**2)
    np.testing.assert_allclose(_chi2(means, errors), expected, rtol=1e-9, atol=1e-9)
    # one shift of every mean, and any order of the replicas, change nothing
    order = data.draw(st.permutations(range(means.size)))
    np.testing.assert_allclose(
        _chi2(means[order] + 3.0, errors[order]), expected, rtol=1e-9, atol=1e-6
    )


def test_chi2_with_exact_replicas():
    assert _chi2(np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.1])) == 0.0
    assert _chi2(np.array([1.0, 2.0]), np.array([0.0, 0.1])) == float("inf")


def test_replica_consistency_rejects_bad_input():
    rng = np.random.default_rng(2)
    good = block_average(rng.normal(size=256))
    walk = block_average(np.cumsum(rng.normal(size=1024)), allow_unconverged=True)
    for results, match in [
        ([good], "two replicas"),
        (good, "two replicas"),
        ([good, 1.0], "not a BlockAverage"),
        ([good, walk], "replica 1 has no plateau"),
    ]:
        with pytest.raises(ValidationError, match=match):
            replica_consistency(results)
