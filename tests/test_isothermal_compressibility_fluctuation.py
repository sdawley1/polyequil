"""Tests of the NPT volume-fluctuation cross-check of kappa_T
(polyequil.isothermal_compressibility.fluctuation).

The driver's NPT runs are tested with the other tests of the command, in
tests/test_isothermal_compressibility.py.
"""

import math

import numpy as np
import pytest
import scipy.stats
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.errors import ValidationError
from polyequil.isothermal_compressibility import fluctuation
from polyequil.isothermal_compressibility.estimate import (
    AGE_SIGNIFICANCE,
    MIN_VERDICT_PARENTS,
)
from polyequil.observables import block_standard_error
from tests.conftest import ar1_mean_variance, ar1_series

temperatures = st.floats(0.1, 5.0)
volumes = st.builds(
    lambda values, spread: [*values, values[0] + spread],
    st.lists(st.floats(-1.0, 1.0, allow_subnormal=False), min_size=19, max_size=199),
    st.floats(0.01, 1.0),
)  # at least one volume apart from the first: the volume fluctuates

# ============================================================
# kappa_T_from_volume
# ============================================================


def test_independent_volumes_give_their_variance_over_t_v():
    """Gaussian volumes, mean 1000 and variance 40, at T = 0.8: kappa_T =
    40 / 800 = 0.05, within the sampling error of the variance."""
    n = 200_000
    volume = np.random.default_rng(5).normal(1000.0, math.sqrt(40.0), n)
    result = fluctuation.kappa_T_from_volume(volume, 0.8)
    error = 0.05 * math.sqrt(2.0 / n)  # of a Gaussian sample variance
    assert result.kappa_t == pytest.approx(0.05, abs=4.0 * error)
    assert result.mean_volume == pytest.approx(1000.0, abs=5.0 * math.sqrt(40.0 / n))
    assert result.variance == pytest.approx(float(np.var(volume)), rel=1e-12)
    # independent samples: se^2 / s2 is about 1 / n
    assert result.correction < 10.0 / n and result.bias_small


def test_the_ideal_gas_in_npt_gives_one_over_the_pressure():
    """N ideal particles at pressure P: V is Gamma(N + 1, T / P), so
    <dV^2> / (T <V>) = 1 / P exactly."""
    temperature, pressure, particles, n = 1.5, 0.4, 50, 400_000
    volume = np.random.default_rng(6).gamma(particles + 1, temperature / pressure, n)
    result = fluctuation.kappa_T_from_volume(volume, temperature)
    # relative sampling error of a variance of a Gamma(51) sample: about
    # sqrt((2 + 6 / 51) / n)
    error = math.sqrt((2.0 + 6.0 / 51.0) / n) / pressure
    assert result.kappa_t == pytest.approx(1.0 / pressure, abs=4.0 * error)


def test_the_finite_run_bias_of_the_variance_is_corrected():
    """AR(1) volumes with tau_int one hundredth of the run: the plain mean
    squared deviation is low by Var(mean) on average (ar1_mean_variance),
    and adding the squared block standard error takes that away.

    4000 series: the mean of the estimates is good to 0.3 % of sigma^2,
    against a bias of 2 %."""
    phi, n, count = 0.9512, 2000, 4000  # tau_int = (1 + phi) / (2 (1 - phi)) = 20
    sigma2 = 1.0 / (1.0 - phi**2)
    series = ar1_series(phi, n, count, seed=11) + 100.0
    results = [fluctuation.kappa_T_from_volume(x, 1.0) for x in series]
    plain = np.array([r.variance for r in results]) / sigma2
    corrected = np.array([r.kappa_t * r.mean_volume for r in results]) / sigma2
    error = corrected.std(ddof=1) / math.sqrt(count)
    bias = ar1_mean_variance(phi, n) / sigma2
    assert bias > 6.0 * error  # the bias is visible
    assert abs(plain.mean() - (1.0 - bias)) < 3.0 * error
    assert abs(corrected.mean() - 1.0) < 3.0 * error
    assert all(r.bias_small for r in results)


def test_regression_D225_a_run_shorter_than_its_correlation_is_flagged():
    """D-225: with 10 blocks the correction se^2 / s2 cannot exceed
    1 / (10 - 1) = 0.111, so a threshold of 0.1 fired in 1 of 20 series whose
    tau_int is a third of the run (true Var(mean) / s2 about 0.8).

    tau_int a third of the run: every series is flagged."""
    phi, n = 0.995, 600  # tau_int = 200 samples
    series = ar1_series(phi, n, 20, seed=12) + 100.0
    results = [fluctuation.kappa_T_from_volume(x, 1.0) for x in series]
    assert not any(r.bias_small for r in results)
    assert fluctuation.NPT_MAX_CORRECTION < 0.5 / (fluctuation.NPT_BLOCKS - 1)


@given(volumes, st.integers(2, 20))
@example([0.0] * 10 + [1.0] * 10, 10)  # all variance between blocks: the bound
def test_the_correction_is_at_most_one_over_blocks_minus_one(values, n_blocks):
    """D-225: s2 >= the variance of the block means over the blocks (the
    variance within blocks is not negative), so se^2 / s2 <= 1 / (B - 1)
    whatever the correlation; a threshold must lie well below it."""
    volume = 50.0 + np.asarray(values)
    result = fluctuation.kappa_T_from_volume(volume, 1.0, n_blocks=n_blocks)
    assert result.correction <= (1.0 + 1e-9) / (n_blocks - 1)


@given(volumes, temperatures, st.floats(1.0, 10.0))
@example([0.0] * 19 + [1.0], 1.0, 1.0)  # one volume apart from the others
@example([1.0] + [0.0, 0.5] * 10, 1.0, 1.0)  # a sample before the first block
def test_kappa_t_is_the_corrected_variance_over_t_v(values, temperature, scale):
    """Against the definition, with block_standard_error as the correction."""
    volume = 50.0 + scale * np.asarray(values)
    result = fluctuation.kappa_T_from_volume(volume, temperature)
    se = float(block_standard_error(volume, fluctuation.NPT_BLOCKS).error)
    kept = volume[volume.size % fluctuation.NPT_BLOCKS :]  # the blocks' samples
    s2 = float(np.mean((kept - kept.mean()) ** 2))
    assert result.mean_volume == pytest.approx(kept.mean(), rel=1e-12)
    assert result.kappa_t == pytest.approx(
        (s2 + se**2) / (temperature * kept.mean()), rel=1e-9
    )
    assert result.correction == pytest.approx(se**2 / s2, rel=1e-9, abs=1e-15)
    assert result.correction >= 0.0
    assert result.bias_small == (result.correction <= fluctuation.NPT_MAX_CORRECTION)


@given(volumes, temperatures, st.floats(0.1, 10.0))
def test_kappa_t_scales_as_one_over_the_temperature(values, temperature, factor):
    volume = 50.0 + np.asarray(values)
    hot = fluctuation.kappa_T_from_volume(volume, temperature * factor)
    cold = fluctuation.kappa_T_from_volume(volume, temperature)
    assert hot.kappa_t * factor == pytest.approx(cold.kappa_t, rel=1e-9)


@given(volumes, st.floats(-20.0, 20.0))
def test_a_constant_added_to_the_volume_changes_only_its_mean(values, shift):
    volume = 50.0 + np.asarray(values)
    a = fluctuation.kappa_T_from_volume(volume, 1.0)
    b = fluctuation.kappa_T_from_volume(volume + shift, 1.0)
    assert b.mean_volume == pytest.approx(a.mean_volume + shift, rel=1e-12)
    assert b.variance == pytest.approx(a.variance, rel=1e-6, abs=1e-12)
    assert b.correction == pytest.approx(a.correction, rel=1e-6, abs=1e-12)
    assert b.kappa_t * b.mean_volume == pytest.approx(
        a.kappa_t * a.mean_volume, rel=1e-6, abs=1e-12
    )


@pytest.mark.parametrize(
    ("volume", "temperature", "kwargs", "message"),
    [
        ([[1.0, 2.0]] * 10, 1.0, {}, "1-D"),
        ([1.0, 2.0] * 10, 0.0, {}, "temperature"),
        ([1.0, 2.0] * 10, math.inf, {}, "temperature"),
        ([1.0, 2.0] * 10, 1.0, {"n_blocks": 1}, "n_blocks"),
        ([1.0, 2.0] * 10, 1.0, {"n_blocks": 0}, "n_blocks"),
        ([1.0, 2.0] * 10, 1.0, {"n_blocks": 2.0}, "n_blocks"),
        ([1.0, 2.0] * 4, 1.0, {}, "fewer"),
        ([1.0, -2.0] * 10, 1.0, {}, "positive"),
        ([1.0, np.nan] * 10, 1.0, {}, "finite"),
        ([3.0] * 20, 1.0, {}, "does not fluctuate"),
    ],
)
def test_kappa_t_from_volume_rejects_bad_input(volume, temperature, kwargs, message):
    with pytest.raises(ValidationError, match=message):
        fluctuation.kappa_T_from_volume(volume, temperature, **kwargs)


@pytest.mark.parametrize(
    ("temperature", "n_blocks", "message"),
    [
        (True, 10, "temperature"),
        (np.bool_(True), 10, "temperature"),
        ("1", 10, "temperature"),
        (None, 10, "temperature"),
        (1.0, True, "n_blocks"),
        (1.0, np.bool_(True), "n_blocks"),
        (1.0, 10.0, "n_blocks"),
    ],
)
def test_regression_D227_kappa_t_from_volume_checks_its_arguments(
    temperature, n_blocks, message
):
    """D-227: True was accepted as a temperature, "1" raised a bare
    TypeError, and a NumPy integer n_blocks was refused."""
    volume = 1000.0 + np.tile([-5.0, 5.0], 50)
    with pytest.raises(ValidationError, match=message):
        fluctuation.kappa_T_from_volume(volume, temperature, n_blocks=n_blocks)


@given(
    st.sampled_from([int, np.int8, np.int16, np.int32, np.int64, np.uint16]),
    st.integers(2, 20),
)
@example(np.int64, 10)  # the repro
def test_any_integer_type_of_n_blocks_is_its_value(kind, n_blocks):
    volume = 1000.0 + np.sin(np.arange(100.0))
    a = fluctuation.kappa_T_from_volume(volume, 1.0, n_blocks=kind(n_blocks))
    b = fluctuation.kappa_T_from_volume(volume, 1.0, n_blocks=n_blocks)
    assert a == b


def test_the_standard_error_of_kappa_t_is_the_spread_of_its_estimates():
    """The precision of one run, which the bias correction does not give:
    over 400 AR(1) series the reported standard error matches the scatter
    of kappa_T within 20 % (the block estimate of an error is itself
    uncertain by some 20 % with 10 blocks; its mean over 400 much less)."""
    phi, n, count = 0.9, 4000, 400
    series = ar1_series(phi, n, count, seed=21) + 100.0
    results = [fluctuation.kappa_T_from_volume(x, 1.0) for x in series]
    kappa = np.array([r.kappa_t for r in results])
    reported = np.mean([r.kappa_t_standard_error for r in results])
    assert reported == pytest.approx(kappa.std(ddof=1), rel=0.2)


@given(volumes, temperatures)
@example([0.0] * 10 + [1.0] * 10, 1.0)  # the deviations are blocks of 0.25
def test_the_standard_error_is_the_block_error_of_the_squared_deviations(
    values, temperature
):
    volume = 50.0 + np.asarray(values)
    result = fluctuation.kappa_T_from_volume(volume, temperature)
    kept = volume[volume.size % fluctuation.NPT_BLOCKS :]
    squared = (kept - kept.mean()) ** 2
    error = float(block_standard_error(squared, fluctuation.NPT_BLOCKS).error)
    assert result.kappa_t_standard_error == pytest.approx(
        error / (temperature * kept.mean()), rel=1e-9, abs=1e-15
    )


# ============================================================
# compare_with_response
# ============================================================


def test_the_comparison_is_scipys_paired_t_test():
    rng = np.random.default_rng(13)
    response = 0.045 + 0.002 * rng.standard_normal(6)
    npt = response + 0.001 + 0.003 * rng.standard_normal(6)
    check = fluctuation.compare_with_response(npt, response)
    expected = scipy.stats.ttest_rel(npt, response)
    assert check.t == pytest.approx(expected.statistic, rel=1e-9)
    assert check.verdict == (
        "consistent" if expected.pvalue > AGE_SIGNIFICANCE else "inconsistent"
    )
    critical = scipy.stats.t.ppf(1.0 - AGE_SIGNIFICANCE / 2.0, 5)
    error = (npt - response).std(ddof=1) / math.sqrt(6)
    assert check.ratio_error == pytest.approx(error / response.mean())
    assert check.detectable == pytest.approx(critical * error / response.mean())
    assert float(check.fluctuation.value) == pytest.approx(npt.mean())
    assert float(check.fluctuation.error) == pytest.approx(
        npt.std(ddof=1) / math.sqrt(6)
    )
    assert float(check.difference.value) == pytest.approx((npt - response).mean())
    assert check.ratio == pytest.approx(npt.mean() / response.mean())


@given(st.lists(st.floats(0.01, 0.1), min_size=2, max_size=8))
@example([0.05, 0.05])  # two parents: no verdict even with t = 0
def test_identical_values_are_consistent_with_t_zero(values):
    """D-230: from MIN_VERDICT_PARENTS on the verdict is consistent; below,
    inconclusive, however small t is."""
    check = fluctuation.compare_with_response(values, values)
    assert check.t == 0.0
    if len(values) >= MIN_VERDICT_PARENTS:
        assert check.verdict == "consistent"
    else:
        assert check.verdict.startswith("inconclusive: too few parents")
    assert check.ratio == pytest.approx(1.0)


def test_regression_D230_two_parents_are_inconclusive():
    """D-230: with two parents an NPT value 50 % off was called consistent in
    nine runs of ten (the t quantile is 63.7)."""
    check = fluctuation.compare_with_response([0.07, 0.06], [0.045, 0.044])
    assert check.verdict.startswith("inconclusive: too few parents")
    assert check.detectable > 0.5  # it could not have seen 50 %


def test_a_difference_equal_in_every_parent_is_an_infinite_t():
    check = fluctuation.compare_with_response([0.05, 0.06] * 2, [0.04, 0.05] * 2)
    assert check.t == np.inf and check.verdict == "inconsistent"


@pytest.mark.parametrize(
    ("npt", "response", "message"),
    [
        ([0.05], [0.05], "two parents"),
        ([0.05, 0.05], [0.05, 0.05, 0.05], "shape"),
        ([0.05, np.nan], [0.05, 0.05], "finite"),
        ([0.05, -0.05], [0.05, 0.05], "positive"),
        ([[0.05, 0.05]], [[0.05, 0.05]], "1-D"),
    ],
)
def test_compare_with_response_rejects_bad_input(npt, response, message):
    with pytest.raises(ValidationError, match=message):
        fluctuation.compare_with_response(npt, response)


def test_regression_D367_kappa_values_must_be_real_numbers():
    """D-367: True was read as 1.0, and "a" raised a bare ValueError."""
    for bad in ([True, True], ["a", "b"], [[0.05], [0.04, 0.06]]):
        with pytest.raises(ValidationError, match="kappa_fluctuation must be real"):
            fluctuation.compare_with_response(bad, [0.05, 0.06])


@given(
    st.lists(st.booleans() | st.text(min_size=1, max_size=3), min_size=2, max_size=4)
)
@example([True, True])
def test_compare_with_response_refuses_what_is_not_real_numbers(bad):
    with pytest.raises(ValidationError, match="kappa_response must be real"):
        fluctuation.compare_with_response([0.05] * len(bad), bad)
