"""chi(N) extrapolated from the chain lengths, and polyequil-chi-extrapolate.

The fit is checked against exact series, a hand-solved two-point case,
``scipy.optimize.curve_fit``, and the coverage of its error bar over seeded
noisy series, which is known exactly for a linear fit whose error is
inflated by max(1, sqrt(chi2 / dof)). Those oracles fit the form they
generate, with exact errors: they validate the algebra, not the model. The
tests of wrong assumptions (a rival form on three lengths, errors from two
parents) pin what the record says when the model is not the truth.
"""

import contextlib
import json
import math
import shutil
import tempfile

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy import integrate, optimize, special, stats

from polyequil.conventions import (
    CHI_CHAIN_LENGTH,
    CHI_EXTRAPOLATION_DEFAULT_FORM,
    CHI_EXTRAPOLATION_FORM_ERRORS,
    CHI_EXTRAPOLATION_FORMS,
    CHI_EXTRAPOLATION_SIGNIFICANCE,
)
from polyequil.errors import ValidationError
from polyequil.indices import Estimate, orientational_index
from polyequil.melts import runset
from polyequil.melts.cell.build_melt import write_data
from polyequil.orientational_susceptibility import chain_length
from polyequil.orientational_susceptibility.chain_length import (
    chi_extrapolation,
    fit_chain_length,
)
from tests.conftest import make_run_set, strict_json
from tests.strategies import chain_length_series

LADDER = np.array([10.0, 20.0, 40.0, 80.0, 160.0])


def series(chi_inf, a, lengths, power=1.0, segment_bonds=1):
    """Return chi_inf + a M^(-power) at each chain length N, M = N - n_s the
    segments per chain (one-bond segments by default, as the fit's)."""
    segments = np.asarray(lengths, dtype=np.float64) - segment_bonds
    return chi_inf + a * segments**-power


# ============================================================
# EXAMPLE TESTS: the fit against exact and independent references
# ============================================================


def test_two_points_by_hand_are_unchecked():
    """Two points, 1/M: the line through them, its error by propagation."""
    n1, n2, c1, c2, s1, s2 = 20.0, 50.0, 0.30, 0.32, 0.01, 0.02
    fit = fit_chain_length([n1, n2], Estimate([c1, c2], [s1, s2]))
    m1, m2 = n1 - 1.0, n2 - 1.0
    w1, w2 = m1 / (m2 - m1), m2 / (m2 - m1)
    assert float(fit.chi_infinity.value) == pytest.approx(w2 * c2 - w1 * c1, rel=1e-12)
    assert float(fit.chi_infinity.error) == pytest.approx(
        math.hypot(w2 * s2, w1 * s1), rel=1e-12
    )
    assert fit.dof == 0
    assert fit.p_value is None
    assert fit.chi2 == 0.0
    assert fit.scale == 1.0
    result = chi_extrapolation(
        [n1, n2], Estimate([c1, c2], [s1, s2]), target_n=math.inf
    )
    assert result.status == "unchecked: dof = 0"


def test_fit_agrees_with_curve_fit():
    """Coefficients and covariance agree with scipy's absolute-sigma fit."""
    rng = np.random.default_rng(7)
    errors = rng.uniform(0.005, 0.02, LADDER.size)
    chi = series(0.3, -1.5, LADDER) + rng.normal(0.0, errors)
    fit = fit_chain_length(LADDER, Estimate(chi, errors), form="1/N + 1/N^2")
    popt, pcov = optimize.curve_fit(
        lambda m, c, a, b: c + a / m + b / m**2,
        LADDER - 1.0,
        chi,
        sigma=errors,
        absolute_sigma=True,
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    # curve_fit iterates to a tolerance: agreement far inside the errors
    np.testing.assert_array_less(
        np.abs(fit.coefficients - popt), 1e-5 * np.sqrt(np.diag(pcov))
    )
    # and a covariance from a finite-difference Jacobian
    np.testing.assert_allclose(fit.covariance, pcov, rtol=1e-6)


def test_line_fit_agrees_with_the_closed_form():
    """1/N is a weighted straight line in x = 1/M: Numerical Recipes 15.2."""
    rng = np.random.default_rng(8)
    errors = rng.uniform(0.005, 0.02, LADDER.size)
    chi = series(0.3, -1.5, LADDER) + rng.normal(0.0, errors)
    w, x = 1.0 / errors**2, 1.0 / (LADDER - 1.0)
    s, sx, sy, sxx, sxy = w.sum(), w @ x, w @ chi, w @ x**2, w @ (x * chi)
    delta = s * sxx - sx**2
    fit = fit_chain_length(LADDER, Estimate(chi, errors))
    c, a = (sxx * sy - sx * sxy) / delta, (s * sxy - sx * sy) / delta
    np.testing.assert_allclose(fit.coefficients, [c, a], rtol=1e-12)
    np.testing.assert_allclose(
        fit.covariance, np.array([[sxx, -sx], [-sx, s]]) / delta, rtol=1e-12
    )
    residual = (chi - c - a * x) / errors
    assert fit.chi2 == pytest.approx(float(residual @ residual), rel=1e-10)
    assert fit.dof == LADDER.size - 2
    assert fit.p_value == pytest.approx(float(stats.chi2.sf(fit.chi2, fit.dof)))


def exact_coverage(dof):
    """P(|Z| < max(1, sqrt(X / dof))), Z normal and X chi2(dof) independent:
    the coverage of one inflated error bar of a linear fit."""

    def integrand(x):
        return special.erf(max(1.0, math.sqrt(x / dof)) / math.sqrt(2.0)) * (
            stats.chi2.pdf(x, dof)
        )

    below, _ = integrate.quad(integrand, 0.0, dof)
    above, _ = integrate.quad(integrand, dof, np.inf)
    return below + above


def test_coverage_with_a_known_limit():
    """2000 seeded noisy series: the pull is centred and covers as predicted."""
    rng = np.random.default_rng(2026)
    errors = np.array([0.02, 0.015, 0.01, 0.01, 0.008])
    count, pulls = 2000, []
    for _ in range(count):
        chi = series(0.25, 2.0, LADDER) + rng.normal(0.0, errors)
        fit = fit_chain_length(LADDER, Estimate(chi, errors))
        pulls.append(
            (float(fit.chi_infinity.value) - 0.25) / float(fit.chi_infinity.error)
        )
    pulls_array = np.asarray(pulls)
    inside = float(np.mean(np.abs(pulls_array) < 1.0))
    expected = exact_coverage(LADDER.size - 2)
    assert expected > 0.6827
    assert abs(float(pulls_array.mean())) < 0.1
    assert abs(inside - expected) < 3.0 * math.sqrt(expected * (1 - expected) / count)


def test_a_wrong_form_is_noticed():
    """chi_inf + c / sqrt(N) fitted with 1/N: inconsistent, and the
    1/sqrt(N) alternative recovers chi_inf."""
    chi = series(0.3, 0.5, LADDER, power=0.5)
    result = chi_extrapolation(LADDER, Estimate(chi, 1e-3), target_n=math.inf)
    assert result.status.startswith("inconsistent: p = ")
    assert result.fit.scale > 1.0
    assert result.form_spread is not None
    assert result.form_spread > float(result.fit.chi_target.error)
    root = result.alternatives["1/sqrt(N)"]
    assert float(root.chi_infinity.value) == pytest.approx(0.3, abs=1e-10)
    assert root.chi2 < 1e-12


def test_overstated_errors_leave_the_scale_at_one():
    """Errors ten times the noise: the fit is never deflated."""
    rng = np.random.default_rng(11)
    for _ in range(20):
        chi = series(0.3, 1.0, LADDER) + rng.normal(0.0, 0.01, LADDER.size)
        fit = fit_chain_length(LADDER, Estimate(chi, 0.1))
        assert fit.scale == 1.0


def test_flat_series_of_independent_bonds():
    """chi = 1/(5T) at every N (T8): every form returns it, slope zero within
    its error."""
    temperature, rng = 1.0, np.random.default_rng(3)
    errors = np.full(LADDER.size, 0.002)
    chi = 1.0 / (5.0 * temperature) + rng.normal(0.0, errors)
    result = chi_extrapolation(LADDER, Estimate(chi, errors), target_n=math.inf)
    for fit in [result.fit, *result.alternatives.values()]:
        assert abs(float(fit.chi_infinity.value) - 0.2) < 4 * float(
            fit.chi_infinity.error
        )
    slope = result.fit.coefficients[1]
    assert abs(slope) < 4.0 * math.sqrt(result.fit.covariance[1, 1])


def test_target_n_and_the_orientational_index():
    """chi at a finite target is chi_inf + a / (N_t - 1), and goes into X_Q."""
    chi = series(0.3, -2.0, LADDER)
    result = chi_extrapolation(LADDER, Estimate(chi, 0.01), target_n=400.0)
    assert float(result.fit.chi_target.value) == pytest.approx(0.3 - 2.0 / 399.0)
    assert result.reach == pytest.approx(400.0 / 160.0)
    assert result.target_n == 400.0
    assert float(result.fit.chi_target.error) < float(result.fit.chi_infinity.error)
    index = orientational_index(
        Estimate(0.3 - 2.0 / 399.0, 0.01), temperature=1.0, chi=result.fit.chi_target
    )
    assert float(index.value) == pytest.approx(0.0, abs=1e-12)


def test_alternatives_are_every_other_form_that_fits():
    """With three points the two-power form fits with dof 0; with two it is
    skipped, and the reason recorded."""
    chi = series(0.3, 1.0, LADDER[:3])
    three = chi_extrapolation(LADDER[:3], Estimate(chi, 0.01), target_n=math.inf)
    assert set(three.alternatives) == set(CHI_EXTRAPOLATION_FORMS) - {"1/N"}
    assert three.alternatives["1/N + 1/N^2"].dof == 0
    two = chi_extrapolation(LADDER[:2], Estimate(chi[:2], 0.01), target_n=math.inf)
    assert "1/N + 1/N^2" not in two.alternatives
    assert "1/N + 1/N^2" in two.skipped
    with pytest.raises(ValidationError, match="two chain lengths"):
        chi_extrapolation(
            LADDER[:1], Estimate(chi[:1], 0.01), target_n=math.inf, form="constant"
        )


def test_the_default_form_is_the_convention():
    assert chain_length.DEFAULT_FORM == CHI_EXTRAPOLATION_DEFAULT_FORM == "1/N"
    assert chain_length.FORMS is CHI_EXTRAPOLATION_FORMS


@pytest.mark.parametrize(
    ("lengths", "values", "kwargs", "match"),
    [
        ([20.0], ([0.3], 0.01), {}, "two chain lengths"),
        ([10.0, 20.0], ([0.3, 0.31], 0.01), {"form": "1/N + 1/N^2"}, "fewer points"),
        (["10", "20"], ([0.3, 0.31], 0.01), {}, "'10'"),
        (10, ([0.3, 0.31], 0.01), {}, "10"),
        ([10.0, 20.0], ([0.3, 0.31], 0.01), {"form": ["1/N"]}, "1/N"),
        ([10.0, 20.0], ([0.3, 0.31], 0.01), {"target_n": 10**400}, "target_n"),
        ([10.0, 20.0], ([0.3, 0.31], 0.01), {"segment_bonds": 10}, "segment"),
        ([10.0, 20.0], ([0.3, 0.31], 0.01), {"segment_bonds": -1}, "segment"),
        ([10.0, 20.0], ([0.3, 0.31], 0.01), {"weights": "equal"}, "equal"),
        ([10.0, 20.0], ([0.3, -0.31], 0.01), {"weights": "pooled"}, "pooled"),
        ([20.0, 20.0], ([0.3, 0.31], 0.01), {}, "distinct"),
        ([1.0, 20.0], ([0.3, 0.31], 0.01), {}, "1.0"),
        ([math.nan, 20.0], ([0.3, 0.31], 0.01), {}, "nan"),
        ([10.0, 20.0], ([0.3, 0.31], [0.01, 0.0]), {}, "0.0"),
        ([10.0, 20.0], ([0.3, math.inf], 0.01), {}, "inf"),
        ([10.0, 20.0, 40.0], ([0.3, 0.31], 0.01), {}, "3 chain lengths"),
        ([10.0, 20.0], ([0.3, 0.31], 0.01), {"form": "1/N^3"}, "1/N\\^3"),
        ([10.0, 20.0], ([0.3, 0.31], 0.01), {"target_n": 15.0}, "15"),
        ([10.0, 20.0], ([0.3, 0.31], 0.01), {"target_n": math.nan}, "nan"),
        (
            [1e7, 1e7 + 1, 1e7 + 2],
            ([0.3, 0.31, 0.32], 0.01),
            {"form": "1/N + 1/N^2"},
            "singular",
        ),
        ([True, 20.0], ([0.3, 0.31], 0.01), {}, "True"),
    ],
)
def test_documented_errors_are_raised(lengths, values, kwargs, match):
    chi = Estimate(*values)
    with pytest.raises(ValidationError, match=match):
        fit_chain_length(lengths, chi, **kwargs)
    target = kwargs.pop("target_n", math.inf)
    with pytest.raises(ValidationError, match=match):
        chi_extrapolation(lengths, chi, target_n=target, **kwargs)


def test_chi_must_be_an_estimate():
    with pytest.raises(ValidationError, match="Estimate"):
        fit_chain_length([10.0, 20.0], [0.3, 0.31])


# ============================================================
# PROPERTY TESTS
# ============================================================


@given(chain_length_series())
def test_exact_series_are_recovered(case):
    """A noise-free chi_inf + a / N is returned exactly, chi2 = 0, scale 1."""
    lengths = case["chain_lengths"]
    chi = series(case["chi_inf"], case["a"], lengths)
    fit = fit_chain_length(lengths, Estimate(chi, case["errors"]))
    scale = abs(case["chi_inf"]) + abs(case["a"])
    np.testing.assert_allclose(
        fit.coefficients, [case["chi_inf"], case["a"]], rtol=1e-9, atol=1e-9 * scale
    )
    assert fit.chi2 < 1e-14 * (1.0 + scale / float(np.min(case["errors"]))) ** 2
    assert fit.scale == 1.0
    assert fit.dof == lengths.size - 2


@given(chain_length_series(), st.floats(1.0, 100.0), st.integers(0, 2**32 - 1))
def test_scaling_the_errors_up_never_reduces_the_error(case, factor, seed):
    """Errors times f >= 1: the reported error is max(f, r) s0 >= max(1, r) s0."""
    lengths, errors = case["chain_lengths"], case["errors"]
    rng = np.random.default_rng(seed)
    chi = series(case["chi_inf"], case["a"], lengths) + rng.normal(0.0, errors)
    base = fit_chain_length(lengths, Estimate(chi, errors))
    wider = fit_chain_length(lengths, Estimate(chi, factor * errors))
    assert float(wider.chi_infinity.error) >= float(base.chi_infinity.error) * (
        1.0 - 1e-9
    )
    assert wider.scale >= 1.0
    if base.dof > 0:
        assert base.scale == max(1.0, math.sqrt(base.chi2 / base.dof))


@given(
    chain_length_series(min_size=2), st.sampled_from(sorted(CHI_EXTRAPOLATION_FORMS))
)
def test_every_form_fits_or_is_refused_and_errors_are_finite(case, form):
    """A form fits whenever it has enough distinct points; its errors are
    finite and non-negative, and dof counts the free points."""
    lengths = case["chain_lengths"]
    chi = Estimate(series(case["chi_inf"], case["a"], lengths), case["errors"])
    parameters = 1 + len(CHI_EXTRAPOLATION_FORMS[form])
    if lengths.size < parameters:
        with pytest.raises(ValidationError, match="fewer points"):
            fit_chain_length(lengths, chi, form=form)
        return
    try:
        fit = fit_chain_length(lengths, chi, form=form)
    except ValidationError as error:
        message = str(error)
    else:
        message = ""
    if message:
        assert "singular" in message
        return
    assert fit.dof == lengths.size - parameters
    assert math.isfinite(float(fit.chi_infinity.error))
    assert float(fit.chi_infinity.error) >= 0.0
    assert (fit.p_value is None) == (fit.dof == 0)


# ============================================================
# WHAT THE RECORD CLAIMS (science review S1-S7)
# ============================================================


def test_a_rival_form_on_three_points_is_form_limited():
    """chi_inf + 0.3 / sqrt(M) on 10, 20, 40 at 1 %: the 1/N fit passes its
    chi2 test, so the record must not call it checked; the rival form, not
    rejected, disagrees by several errors and sets the spread."""
    lengths = [10.0, 20.0, 40.0]
    chi = series(0.3, 0.3, lengths, power=0.5)
    result = chi_extrapolation(lengths, Estimate(chi, 0.01 * chi), target_n=math.inf)
    assert result.fit.p_value is not None and result.fit.p_value > 0.01
    assert result.status.startswith("form-limited")
    assert result.form_spread_from == "1/sqrt(N)"
    assert any("1/sqrt(N)" in warning for warning in result.warnings)


def test_the_constant_form_tests_the_n_dependence_and_sets_no_spread():
    """Exact 0.3 - 1/M at 0.5 %: the constant is rejected, so it reports that
    an N dependence is resolved and does not set the spread."""
    lengths = [10.0, 20.0, 40.0, 80.0]
    chi = series(0.3, -1.0, lengths)
    result = chi_extrapolation(lengths, Estimate(chi, 0.001), target_n=math.inf)
    assert result.n_dependence_p is not None and result.n_dependence_p < 1e-6
    assert result.form_spread_from != "constant"
    assert set(result.form_differences) == set(result.alternatives)
    assert result.status.startswith("consistent: p = ")


def test_the_fit_is_in_segments_per_chain():
    """Exact in 1/(N - n_s): recovered for n_s = 2, and n_s = 0 fits in N."""
    lengths = np.array([10.0, 20.0, 40.0, 80.0])
    chi = series(0.3, -1.0, lengths, segment_bonds=2)
    fit = fit_chain_length(lengths, Estimate(chi, 0.01), segment_bonds=2)
    np.testing.assert_allclose(fit.coefficients, [0.3, -1.0], rtol=1e-10)
    assert fit.segment_bonds == 2
    in_beads = Estimate(series(0.3, -1.0, lengths, 1.0, 0), 0.01)
    beads = fit_chain_length(lengths, in_beads, segment_bonds=0)
    np.testing.assert_allclose(beads.coefficients, [0.3, -1.0], rtol=1e-10)
    target = fit_chain_length(
        lengths, Estimate(chi, 0.01), segment_bonds=2, target_n=102.0
    )
    assert float(target.chi_target.value) == pytest.approx(0.3 - 1.0 / 100.0)


def test_pooled_weights_are_the_closed_form_with_relative_errors():
    """Pooled: one relative error r (rms of the sets'), sigma_k = r chi_k."""
    rng = np.random.default_rng(5)
    errors = rng.uniform(0.002, 0.02, LADDER.size)
    chi = series(0.3, -1.0, LADDER) + rng.normal(0.0, errors)
    pooled = fit_chain_length(LADDER, Estimate(chi, errors), weights="pooled")
    sigma = math.sqrt(float(np.mean((errors / chi) ** 2))) * chi
    reference = fit_chain_length(LADDER, Estimate(chi, sigma))
    np.testing.assert_allclose(pooled.coefficients, reference.coefficients, rtol=1e-12)
    np.testing.assert_allclose(pooled.covariance, reference.covariance, rtol=1e-12)
    assert pooled.weights == "pooled"


def two_parent_series(rng, lengths, parents):
    """chi of each set as polyequil-chi builds it from `parents` per direction:
    exact 0.3 - 1/M plus parent noise of 0.02, combined 2/5 and 3/5."""
    truth = series(0.3, -1.0, lengths)
    axis = truth[:, None] + rng.normal(0.0, 0.02, (len(lengths), parents))
    diagonal = truth[:, None] + rng.normal(0.0, 0.02, (len(lengths), parents))
    value = 0.4 * axis.mean(axis=1) + 0.6 * diagonal.mean(axis=1)
    se = np.hypot(
        0.4 * axis.std(axis=1, ddof=1), 0.6 * diagonal.std(axis=1, ddof=1)
    ) / math.sqrt(parents)
    return value, se


def test_errors_from_two_parents_favour_pooled_weights():
    """Wrong assumption (S4): errors from two parents are themselves noisy;
    1/se^2 weights then follow the lucky sets, pooled weights do not."""
    rng, lengths = np.random.default_rng(2027), np.array([10.0, 20.0, 40.0, 80.0])
    own, pooled, flagged = [], [], 0
    for _ in range(2000):
        value, se = two_parent_series(rng, lengths, 2)
        own.append(
            float(fit_chain_length(lengths, Estimate(value, se)).chi_infinity.value)
        )
        result = chi_extrapolation(lengths, Estimate(value, se), target_n=math.inf)
        flagged += result.status.startswith("inconsistent")
        pooled_fit = fit_chain_length(lengths, Estimate(value, se), weights="pooled")
        pooled.append(float(pooled_fit.chi_infinity.value))
    rms_own = math.sqrt(float(np.mean((np.asarray(own) - 0.3) ** 2)))
    rms_pooled = math.sqrt(float(np.mean((np.asarray(pooled) - 0.3) ** 2)))
    assert rms_pooled < rms_own
    assert flagged / 2000 > 0.01 + 3 * math.sqrt(0.01 * 0.99 / 2000)  # nominal 0.01


def test_the_systematic_can_be_put_into_the_estimate():
    lengths = [10.0, 20.0, 40.0]
    chi = series(0.3, 0.3, lengths, power=0.5)
    result = chi_extrapolation(lengths, Estimate(chi, 0.003), target_n=math.inf)
    assert result.form_spread is not None
    plain, wide = result.chi(), result.chi(systematic=True)
    assert plain is result.fit.chi_target
    assert float(wide.value) == float(plain.value)
    assert float(wide.error) == pytest.approx(
        math.hypot(float(plain.error), result.form_spread)
    )
    two = chi_extrapolation(lengths[:2], Estimate(chi[:2], 0.003), target_n=math.inf)
    with pytest.raises(ValidationError, match="systematic"):
        two.chi(systematic=True)


def test_alternatives_are_evaluated_at_the_target():
    """M21: every alternative is evaluated at target_n, not at infinity."""
    chi = series(0.3, -1.0, LADDER)
    result = chi_extrapolation(LADDER, Estimate(chi, 0.01), target_n=400.0)
    for fit in result.alternatives.values():
        row = [1.0, *(399.0 ** (-p) for p in fit.powers)]
        assert float(fit.chi_target.value) == pytest.approx(
            float(np.dot(row, fit.coefficients)), rel=1e-12
        )


def test_the_target_may_be_the_longest_chain():
    """M2: target_n equal to the largest N is not interpolation."""
    result = chi_extrapolation(
        LADDER, Estimate(series(0.3, -1.0, LADDER), 0.01), target_n=160.0
    )
    assert result.reach == 1.0


def series_with_chi2(target_chi2):
    """Exact 0.3 - 1/M on LADDER plus a residual orthogonal to the 1/N design,
    scaled so that the fit's chi2 is target_chi2 (errors 0.01)."""
    design = np.column_stack([np.ones(LADDER.size), 1.0 / (LADDER - 1.0)])
    q, _ = np.linalg.qr(design, mode="complete")
    residual = q[:, 2]  # orthogonal to both columns
    return series(0.3, -1.0, LADDER) + 0.01 * math.sqrt(target_chi2) * residual


def test_the_significance_level_is_the_convention():
    """M15: p just above and just below 0.01 are consistent and inconsistent."""
    dof = LADDER.size - 2
    for p, expected in ((0.0101, "consistent"), (0.0099, "inconsistent")):
        chi = series_with_chi2(float(stats.chi2.isf(p, dof)))
        result = chi_extrapolation(LADDER, Estimate(chi, 0.01), target_n=math.inf)
        assert result.fit.p_value == pytest.approx(p, rel=1e-6)
        assert result.status.startswith(expected)


# ============================================================
# REGRESSION AND PROPERTY TESTS OF THE DEFECTS (D-215..D-219)
# ============================================================

JSON_VALUES = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=3)
    | st.just(10**400),
    lambda inner: st.lists(inner, max_size=3)
    | st.dictionaries(
        st.sampled_from(["value", "error", "ktheta", "model", "temperature",
                         "segment_bonds"]),
        inner, max_size=4),
    max_leaves=8,
)  # fmt: skip


def test_regression_D215_malformed_inputs_are_refused_not_raised():
    """D-215: these raised TypeError or OverflowError, not ValidationError."""
    path = chain_length.Path("chi.json")
    for record in ({"chi": {"value": 10**400, "error": 1}}, {"chi": [1, 2]}):
        with pytest.raises(ValidationError, match="chi"):
            chain_length._recorded_chi(record, path)
    for options in ([1, 2], "x"):
        with pytest.raises(ValidationError, match="options"):
            chain_length._recorded_options({"options": options}, path)


@example(entry={"value": 10**400, "error": 1})
@example(entry=[1, 2])
@given(entry=JSON_VALUES)
def test_any_recorded_value_is_taken_or_refused(entry):
    """Whatever JSON stands for chi or the options, it is read or refused
    with a ValidationError."""
    path = chain_length.Path("chi.json")
    with contextlib.suppress(ValidationError):
        value, error = chain_length._recorded_chi({"chi": entry}, path)
        assert math.isfinite(value) and error > 0.0
    with contextlib.suppress(ValidationError):
        options = chain_length._recorded_options({"options": entry}, path)
        assert math.isfinite(options["ktheta"])


def production(model="kg", temperature=1.0):
    """A runset.Production of rep000 of a set under runs/."""
    replica = chain_length.Path("runs/set/rep000")
    directory = replica if model == "kg" else replica / f"T{temperature:g}"
    stage = None if model == "kg" else 0
    return runset.Production(
        replica, 0, directory, model, temperature, 0.01, 2.0, stage
    )


def test_regression_D216_the_records_model_is_the_productions():
    """D-216: a Kremer-Grest set whose chi.json says grest was accepted."""
    options = {"model": "grest", "temperature": 1.0}
    with pytest.raises(ValidationError, match="model"):
        chain_length._check_production(options, chain_length.Path("c"), production())


@example(model="grest", temperature=1.0)
@given(
    model=st.sampled_from(["kg", "grest", "hsu_kremer"]),
    temperature=st.sampled_from([1.0, 0.6]),
)
def test_a_record_is_taken_only_at_its_productions_model_and_temperature(
    model, temperature
):
    options = {"model": model, "temperature": temperature}
    path = chain_length.Path("c")
    if model == "kg" and temperature == 1.0:
        chain_length._check_production(options, path, production())
    else:
        with pytest.raises(ValidationError, match="production"):
            chain_length._check_production(options, path, production())


def test_regression_D217_out_never_replaces_an_input(kg_sets, tmp_path, capsys):
    """D-217: --out at a set's chi.json replaced that record."""
    record = kg_sets[0] / "chi" / "chi.json"
    before = record.read_text()
    code, _, stderr = run(
        [*kg_sets, "--target-n", "inf", "--out", record, "--force"], capsys
    )
    assert code == 2
    assert "inside" in stderr
    assert record.read_text() == before


@example(where="inside", force=True)
@given(
    where=st.sampled_from(["inside", "new", "existing", "directory"]),
    force=st.booleans(),
)
def test_out_is_new_or_forced_and_never_inside_a_set(where, force):
    with tempfile.TemporaryDirectory() as tmp:
        root = chain_length.Path(tmp)
        (root / "set" / "chi").mkdir(parents=True)
        (root / "old.json").write_text("{}")
        (root / "folder").mkdir()
        out = {
            "inside": root / "set" / "chi" / "x.json",
            "new": root / "new.json",
            "existing": root / "old.json",
            "directory": root / "folder",
        }[where]
        allowed = where == "new" or (where == "existing" and force)
        if allowed:
            chain_length._check_out(out, [root / "set"], force=force)
        else:
            with pytest.raises(ValidationError):
                chain_length._check_out(out, [root / "set"], force=force)


def test_regression_D218_a_fit_that_did_not_test_its_form_is_not_checked():
    """D-218: status "checked", no warning, and a spread set by the rejected
    constant, for a 1/N fit 7 errors from the truth."""
    lengths = [10.0, 20.0, 40.0]
    chi = series(0.3, 0.3, lengths, power=0.5)
    result = chi_extrapolation(lengths, Estimate(chi, 0.01 * chi), target_n=math.inf)
    assert result.status != "checked"
    assert result.warnings
    assert result.form_spread_from != "constant"


@example(
    case={"chain_lengths": np.array([10.0, 20.0, 40.0]), "chi_inf": 0.3, "a": 0.3,
          "errors": np.array([0.0025, 0.0027, 0.0028])},
    power=0.5, seed=0,
)  # fmt: skip
@given(chain_length_series(), st.sampled_from([0.5, 1.0]), st.integers(0, 2**32 - 1))
def test_the_spread_and_the_status_come_from_forms_the_data_do_not_reject(
    case, power, seed
):
    """The spread is taken over alternatives with dof > 0 and p at least the
    level, and the status is consistent only if none of them disagrees by
    more than the convention's number of errors."""
    rng = np.random.default_rng(seed)
    lengths, errors = case["chain_lengths"], case["errors"]
    chi = series(case["chi_inf"], case["a"], lengths, power) + rng.normal(0.0, errors)
    result = chi_extrapolation(lengths, Estimate(chi, errors), target_n=math.inf)
    admissible = {
        name: fit for name, fit in result.alternatives.items()
        if fit.p_value is not None and fit.p_value >= CHI_EXTRAPOLATION_SIGNIFICANCE
    }  # fmt: skip
    differences = [abs(result.form_differences[name]) for name in admissible]
    assert result.form_spread == (max(differences) if differences else None)
    if result.form_spread_from is not None:
        assert result.form_spread_from in admissible
    if result.status.startswith("consistent"):
        error = float(result.fit.chi_target.error)
        assert all(d <= CHI_EXTRAPOLATION_FORM_ERRORS * error for d in differences)


def test_regression_D219_null_ktheta_future_schema_and_text_lengths_are_refused():
    """D-219: "ktheta": null, "schema": 99 and chain lengths given as text
    were accepted."""
    path = chain_length.Path("chi.json")
    with pytest.raises(ValidationError, match="ktheta"):
        chain_length._recorded_options({"options": {"ktheta": None}}, path)
    with pytest.raises(ValidationError, match="schema"):
        chain_length._recorded_chi(
            {"schema": 99, "chi": {"value": 0.3, "error": 0.01}}, path
        )
    with pytest.raises(ValidationError, match="'10'"):
        fit_chain_length(["10", "20", "40"], Estimate([0.2, 0.25, 0.27], 0.01))


@example(lengths=["10", "20", "40"])
@given(
    lengths=st.lists(
        st.one_of(st.integers(2, 100), st.floats(2.0, 100.0), st.text(max_size=3),
                  st.booleans(), st.none()),
        min_size=3, max_size=3,
    )
)  # fmt: skip
def test_chain_lengths_are_numbers_or_refused(lengths):
    numbers = all(
        isinstance(n, int | float) and not isinstance(n, bool) for n in lengths
    )
    chi = Estimate([0.2, 0.25, 0.27], 0.01)
    message = ""
    try:
        fit_chain_length(lengths, chi)
    except ValidationError as error:
        message = str(error)
    if message:
        reasons = ("distinct", "fewer", "singular")
        assert not numbers or any(reason in message for reason in reasons)
    else:
        assert numbers


@given(chain_length_series(min_size=2), st.floats(1.0, 10.0), st.booleans())
def test_extrapolation_partitions_the_forms_and_measures_the_reach(
    case, factor, infinite
):
    """ST3: every other form is an alternative or skipped, the differences are
    from the chosen value at the target, and reach = target / max N."""
    lengths = case["chain_lengths"]
    chi = Estimate(series(case["chi_inf"], case["a"], lengths), case["errors"])
    target = math.inf if infinite else factor * float(lengths.max())
    result = chi_extrapolation(lengths, chi, target_n=target)
    others = set(CHI_EXTRAPOLATION_FORMS) - {result.fit.form}
    assert set(result.alternatives) | set(result.skipped) == others
    assert not set(result.alternatives) & set(result.skipped)
    for name, fit in result.alternatives.items():
        assert result.form_differences[name] == pytest.approx(
            float(fit.chi_target.value) - float(result.fit.chi_target.value),
            rel=1e-12, abs=1e-15,
        )  # fmt: skip
    assert result.reach == pytest.approx(target / float(lengths.max()))


@given(chain_length_series(), st.floats(0.1, 10.0))
def test_pooled_weights_do_not_depend_on_the_size_of_the_errors(case, factor):
    """Pooled: multiplying every error by c leaves the fit and scales its
    errors by c (rows with chi <= 0 are refused, so chi_inf is shifted up)."""
    lengths = case["chain_lengths"]
    values = series(case["chi_inf"] + 100.0, case["a"], lengths)
    one = fit_chain_length(lengths, Estimate(values, case["errors"]), weights="pooled")
    other = fit_chain_length(
        lengths, Estimate(values, factor * case["errors"]), weights="pooled"
    )
    scale = abs(case["chi_inf"]) + 100.0 + abs(case["a"])
    np.testing.assert_allclose(
        other.coefficients, one.coefficients, rtol=1e-9, atol=1e-9 * scale
    )
    assert float(other.chi_infinity.error) == pytest.approx(
        factor * float(one.chi_infinity.error), rel=1e-9
    )


# ============================================================
# THE COMMAND
# ============================================================


def write_chi(set_dir, value, error, *, temperature=None, parents=8, **options):
    """Write the chi.json polyequil-chi would leave in a set (under
    chi/T<temperature> for a set with a thermal history), with `parents`
    per direction and checks that pass."""
    out = set_dir / "chi"
    recorded = {"ktheta": 1.5, "segment_bonds": 1, "model": "kg", "temperature": 1.0,
                "strengths": [0.05, 0.1, 0.2], "run_time": 10000.0,
                "discard": 9000.0, "dt": 0.01}  # fmt: skip
    if temperature is not None:
        out = out / f"T{temperature:g}"
        recorded["temperature"] = temperature
    out.mkdir(parents=True)
    estimate = {"value": value, "error": error}
    direction = {
        "chi": estimate,
        "parents": [f"rep{k:03d}" for k in range(parents)],
        "chi_second_half_minus_first": {"value": 0.0, "error": 0.01},
        "chi_cubic_fit": estimate,
        "chi_weakest_pair": estimate,
    }
    record = {
        "schema": 2,
        "chi": None if value is None else estimate,
        "isotropy_z": 0.5,
        "isotropy_z_status": None,
        "axis": direction,
        "diagonal": direction,
        "options": recorded | options,
    }
    (out / "chi.json").write_text(json.dumps(record))


LONG = (10, 20, 40, 80)


@pytest.fixture
def kg_sets(tmp_path):
    """Four Kremer-Grest sets, N = 10 to 80, chi = 0.3 - 1 / (N - 1) +- 0.001."""
    sets = []
    for n in LONG:
        set_dir = make_run_set(tmp_path / f"N{n}", chain_lengths=(n, n))
        write_chi(set_dir, 0.3 - 1.0 / (n - 1), 0.001)
        sets.append(set_dir)
    return sets


def run(argv, capsys):
    """Run the command; return (exit code, stdout, stderr)."""
    code = 0
    try:
        chain_length.main([str(a) for a in argv])
    except SystemExit as stop:
        code = stop.code
    out = capsys.readouterr()
    return code, out.out, out.err


def test_command_writes_the_extrapolation(kg_sets, tmp_path, capsys):
    out = tmp_path / "out" / "chi_inf.json"
    code, stdout, stderr = run([*kg_sets, "--target-n", "inf", "--out", out], capsys)
    assert code == 0, stderr
    record = strict_json(out.read_text())
    direct = chi_extrapolation(
        LONG, Estimate([0.3 - 1.0 / (n - 1) for n in LONG], 0.001), target_n=math.inf
    )
    assert record["schema"] == 2
    assert record["fit"]["chi_infinity"]["value"] == pytest.approx(
        float(direct.fit.chi_infinity.value)
    )
    assert record["fit"]["chi_target"]["error"] == pytest.approx(
        float(direct.fit.chi_target.error)
    )
    assert record["target_n"] is None
    assert record["target_n_status"].startswith("+inf")
    assert record["reach"] is None
    assert record["status"] == direct.status
    assert record["status"].startswith("consistent: p = ")
    assert record["warnings"] == []
    assert [s["chain_length"] for s in record["sets"]] == list(LONG)
    assert [s["segments"] for s in record["sets"]] == [n - 1 for n in LONG]
    assert record["sets"][0]["parents"] == {"axis": 8, "diagonal": 8}
    assert record["sets"][0]["run"]["strengths"] == [0.05, 0.1, 0.2]
    assert record["sets"][0]["density"] == pytest.approx(18 / 20.0**3)
    assert record["sets"][0]["checks"]["plateau_z"] == {"axis": 0.0, "diagonal": 0.0}
    assert set(record["alternatives"]) == {"1/N + 1/N^2", "1/sqrt(N)", "constant"}
    assert record["form_spread"] == pytest.approx(direct.form_spread)
    assert record["form_spread_from"] == direct.form_spread_from
    assert record["n_dependence_p_value"] == pytest.approx(direct.n_dependence_p)
    assert record["weights"] == "inverse-variance"
    assert record["conventions"]["chain_length"] == CHI_CHAIN_LENGTH
    assert record["options"] == {
        "model": "kg", "temperature": 1.0, "ktheta": 1.5, "segment_bonds": 1
    }  # fmt: skip
    for form in CHI_EXTRAPOLATION_FORMS:
        assert form in stdout
    assert "WARNING" not in stdout


def test_command_sorts_the_sets_by_chain_length(kg_sets, tmp_path, capsys):
    """M10: the sets may be given in any order; an equal N is found anyway."""
    out = tmp_path / "x.json"
    shuffled = [kg_sets[2], kg_sets[0], kg_sets[3], kg_sets[1]]
    code, _, stderr = run([*shuffled, "--target-n", "inf", "--out", out], capsys)
    assert code == 0, stderr
    assert [s["chain_length"] for s in strict_json(out.read_text())["sets"]] == list(
        LONG
    )
    again = make_run_set(tmp_path / "N10b", chain_lengths=(10, 10))
    write_chi(again, 0.21, 0.001)
    argv = [kg_sets[0], kg_sets[1], again, "--target-n", "inf", "--out", tmp_path / "y"]
    code, _, stderr = run(argv, capsys)
    assert code == 1
    assert "N10b" in stderr and "same chain length" in stderr


def test_command_warns_when_unchecked(tmp_path, capsys):
    sets = []
    for n in (10, 20):
        sets.append(make_run_set(tmp_path / f"N{n}", chain_lengths=(n,)))
        write_chi(sets[-1], 0.3 - 1.0 / n, 0.01)
    out = tmp_path / "x.json"
    code, stdout, _ = run([*sets, "--target-n", "500", "--out", out], capsys)
    assert code == 0
    assert "WARNING" in stdout and "unchecked" in stdout
    record = strict_json(out.read_text())
    assert record["fit"]["p_value"] is None
    assert record["target_n"] == 500.0
    assert record["reach"] == pytest.approx(25.0)


def test_command_warns_when_inconsistent(kg_sets, tmp_path, capsys):
    """M13: one chi moved by 10 errors."""
    path = kg_sets[1] / "chi" / "chi.json"
    record = json.loads(path.read_text())
    record["chi"]["value"] += 0.01
    path.write_text(json.dumps(record))
    code, stdout, _ = run(
        [*kg_sets, "--target-n", "inf", "--out", tmp_path / "x"], capsys
    )
    assert code == 0
    assert "WARNING" in stdout and "inconsistent" in stdout


@pytest.mark.parametrize(
    ("edit", "needle"),
    [
        (lambda r: r["axis"]["chi_second_half_minus_first"].update(value=0.05),
         "plateau"),
        (lambda r: r.update(isotropy_z=4.0), "isotropy"),
        (lambda r: r["diagonal"]["chi_weakest_pair"].update(value=0.5), "nonlinear"),
        (lambda r: r["axis"].update(parents=["rep000", "rep002"]), "parents"),
    ],
)  # fmt: skip
def test_command_warns_when_a_sets_own_check_fails(
    kg_sets, tmp_path, capsys, edit, needle
):
    """S4, S5: the checks polyequil-chi recorded are copied and judged."""
    path = kg_sets[3] / "chi" / "chi.json"
    record = json.loads(path.read_text())
    edit(record)
    path.write_text(json.dumps(record))
    out = tmp_path / "x.json"
    code, stdout, stderr = run([*kg_sets, "--target-n", "inf", "--out", out], capsys)
    assert code == 0, stderr
    (line,) = [w for w in stdout.splitlines() if w.startswith("WARNING")]
    assert needle in line and "N80" in line
    assert strict_json(out.read_text())["warnings"]


def test_command_takes_pooled_weights(kg_sets, tmp_path, capsys):
    out = tmp_path / "x.json"
    argv = [*kg_sets, "--target-n", "inf", "--out", out, "--weights", "pooled"]
    code, _, stderr = run(argv, capsys)
    assert code == 0, stderr
    assert strict_json(out.read_text())["weights"] == "pooled"


def test_command_fits_in_segments_of_the_recorded_length(tmp_path, capsys):
    sets = []
    for n in LONG:
        sets.append(make_run_set(tmp_path / f"N{n}", chain_lengths=(n,)))
        write_chi(sets[-1], 0.3 - 1.0 / (n - 2), 0.001, segment_bonds=2)
    out = tmp_path / "x.json"
    code, _, stderr = run([*sets, "--target-n", "inf", "--out", out], capsys)
    assert code == 0, stderr
    record = strict_json(out.read_text())
    assert [s["segments"] for s in record["sets"]] == [n - 2 for n in LONG]
    assert record["fit"]["chi_infinity"]["value"] == pytest.approx(0.3)


def test_command_compares_the_density_of_kremer_grest_sets(kg_sets, tmp_path, capsys):
    """S6: a Kremer-Grest set at another density is not of the same series;
    the sets of an NPT model are recorded, not compared."""
    final = kg_sets[2] / "rep000" / runset.FINAL_DATA
    write_data(final, np.random.default_rng(0).uniform(0, 25, (3, 6, 3)), 25.0)
    code, _, stderr = run(
        [*kg_sets, "--target-n", "inf", "--out", tmp_path / "x"], capsys
    )
    assert code == 1
    assert "density" in stderr and "N40" in stderr
    sets = []
    for n, box in zip(LONG, (20.0, 21.0, 22.0, 23.0), strict=True):
        set_dir = make_run_set(tmp_path / f"g{n}", model="grest", temperatures=(0.6,),
                               chain_lengths=(n,))  # fmt: skip
        for rep in set_dir.glob("rep*"):
            cell = np.random.default_rng(1).uniform(0, box, (3, 6, 3))
            write_data(rep / "T0.6" / runset.FINAL_DATA, cell, box)
        write_chi(set_dir, 0.4 - 1.0 / (n - 1), 0.001, temperature=0.6, model="grest")
        sets.append(set_dir)
    out = tmp_path / "g.json"
    code, _, stderr = run([*sets, "--target-n", "inf", "--out", out], capsys)
    assert code == 0, stderr
    densities = [s["density"] for s in strict_json(out.read_text())["sets"]]
    assert densities == pytest.approx([18 / b**3 for b in (20.0, 21.0, 22.0, 23.0)])


def test_command_reads_the_record_at_the_temperature(tmp_path, capsys):
    """A set with a thermal history: chi.json under chi/T<temperature>; a
    record of another temperature than the production's is refused."""
    sets = []
    for n in LONG:
        set_dir = make_run_set(
            tmp_path / f"N{n}", model="grest", temperatures=(1.0, 0.6),
            chain_lengths=(n,),
        )  # fmt: skip
        write_chi(set_dir, 0.4 - 1.0 / (n - 1), 0.001, temperature=0.6, model="grest")
        sets.append(set_dir)
    argv = [*sets, "--target-n", "inf", "--temperature", "0.6"]
    code, _, stderr = run([*argv, "--out", tmp_path / "a.json"], capsys)
    assert code == 0, stderr
    record = strict_json((tmp_path / "a.json").read_text())
    assert record["options"]["temperature"] == 0.6
    assert record["fit"]["chi_infinity"]["value"] == pytest.approx(0.4)
    code, _, stderr = run([*sets, "--target-n", "inf", "--out", tmp_path / "b"], capsys)
    assert code == 1  # two temperatures and none named
    assert "temperature" in stderr
    for index in range(len(sets)):  # M4: every record says 1.0, so they agree
        changed(sets, index, temperature=1.0, subdirectory="T0.6")
    code, _, stderr = run([*argv, "--out", tmp_path / "c.json"], capsys)
    assert code == 1
    assert "production" in stderr and "0.6" in stderr


def test_command_takes_old_records_without_the_later_options(tmp_path, capsys):
    """A chi.json of before segment_bonds, model and temperature were recorded
    is read with the values those sets used."""
    sets = []
    for n in LONG:
        set_dir = make_run_set(tmp_path / f"N{n}", chain_lengths=(n,))
        out = set_dir / "chi"
        out.mkdir()
        record = {"chi": {"value": 0.3 - 1.0 / n, "error": 0.01},
                  "options": {"ktheta": 1.5}}  # fmt: skip
        (out / "chi.json").write_text(json.dumps(record))
        sets.append(set_dir)
    out = tmp_path / "x.json"
    code, stdout, stderr = run([*sets, "--target-n", "inf", "--out", out], capsys)
    assert code == 0, stderr
    assert strict_json(out.read_text())["sets"][0]["parents"] is None
    assert "parents" in stdout  # not recorded: warned


def changed(sets, index, subdirectory="", **options):
    """Rewrite one set's chi.json with other options."""
    path = sets[index] / "chi" / subdirectory / "chi.json"
    record = json.loads(path.read_text())
    record["options"] |= options
    path.write_text(json.dumps(record))


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        ({"segment_bonds": 2}, "segment_bonds"),
        ({"ktheta": 0.0}, "ktheta"),
        ({"temperature": 0.9}, "temperature"),
        ({"model": "grest"}, "model"),
        ({"ktheta": None}, "ktheta"),
    ],
)
def test_command_refuses_sets_that_differ(kg_sets, tmp_path, capsys, change, needle):
    changed(kg_sets, 2, **change)
    out = tmp_path / "x.json"
    code, _, stderr = run([*kg_sets, "--target-n", "inf", "--out", out], capsys)
    assert code == 1
    assert needle in stderr
    assert kg_sets[2].name in stderr
    if needle in ("segment_bonds", "ktheta") and change[needle] is not None:
        assert kg_sets[0].name in stderr
    assert "Traceback" not in stderr
    assert not out.exists()


def test_command_refuses_equal_chain_lengths(tmp_path, capsys):
    sets = []
    for name in ("a", "b"):
        sets.append(make_run_set(tmp_path / name, chain_lengths=(10,)))
        write_chi(sets[-1], 0.3, 0.01)
    code, _, stderr = run(
        [*sets, "--target-n", "inf", "--out", tmp_path / "x.json"], capsys
    )
    assert code == 1
    assert "a" in stderr and "b" in stderr and "10" in stderr


def test_command_refuses_a_set_without_chi(kg_sets, tmp_path, capsys):
    (kg_sets[1] / "chi" / "chi.json").unlink()
    code, _, stderr = run(
        [*kg_sets, "--target-n", "inf", "--out", tmp_path / "x.json"], capsys
    )
    assert code == 1
    assert kg_sets[1].name in stderr and "chi.json" in stderr


def test_command_refuses_a_record_without_chi(kg_sets, tmp_path, capsys):
    path = kg_sets[1] / "chi" / "chi.json"
    record = json.loads(path.read_text())
    record["chi"] = None
    path.write_text(json.dumps(record))
    code, _, stderr = run(
        [*kg_sets, "--target-n", "inf", "--out", tmp_path / "x.json"], capsys
    )
    assert code == 1
    assert kg_sets[1].name in stderr


def test_command_refuses_a_polydisperse_set(tmp_path, capsys):
    sets = [make_run_set(tmp_path / "N10", chain_lengths=(10,))]
    sets.append(make_run_set(tmp_path / "mixed", chain_lengths=(20, 30)))
    for set_dir in sets:
        write_chi(set_dir, 0.3, 0.01)
    code, _, stderr = run(
        [*sets, "--target-n", "inf", "--out", tmp_path / "x.json"], capsys
    )
    assert code == 1
    assert "mixed" in stderr and "20" in stderr and "30" in stderr


def test_command_refuses_interpolation(kg_sets, tmp_path, capsys):
    code, _, stderr = run(
        [*kg_sets, "--target-n", "15", "--out", tmp_path / "x.json"], capsys
    )
    assert code == 1
    assert "15" in stderr and "Traceback" not in stderr


@pytest.mark.parametrize("argv", [["--target-n", "nan"], ["--target-n", "-3"],
                                  ["--target-n", "x"], ["--form", "1/N^3"],
                                  ["--target-n", "inf"]])  # fmt: skip
def test_command_usage_errors(kg_sets, tmp_path, capsys, argv):
    extra = (
        []
        if argv[0] == "--target-n" and argv[1] == "inf"
        else ["--out", tmp_path / "x"]
    )
    if argv[0] == "--form":
        extra += ["--target-n", "inf"]
    code, _, stderr = run([*kg_sets, *argv, *extra], capsys)
    assert code == 2
    assert "Traceback" not in stderr


@settings(max_examples=20, deadline=None)
@given(st.floats(allow_nan=True, allow_infinity=True))
def test_any_target_is_used_or_refused(value):
    """--target-n: a number of at least 2 or inf is taken, anything else is a
    usage error."""
    if (math.isfinite(value) and value >= 2.0) or value == math.inf:
        assert chain_length._target_n(repr(value)) == value
    else:
        with pytest.raises(Exception, match="target"):
            chain_length._target_n(repr(value))


def write_record(set_dir, text):
    """Replace a set's chi.json with the text given."""
    (set_dir / "chi" / "chi.json").write_text(text)


@pytest.mark.parametrize(
    "case",
    ["options list", "options text", "huge chi", "not utf-8", "no initial.data",
     "options empty", "future schema"],
)  # fmt: skip
def test_command_refuses_malformed_input_in_one_line(kg_sets, tmp_path, capsys, case):
    """D-215, M18, D-219: each ends in one line naming the set, exit 1."""
    target = kg_sets[1]
    record = json.loads((target / "chi" / "chi.json").read_text())
    if case == "options list":
        record["options"] = [1, 2]
    elif case == "options text":
        record["options"] = "x"
    elif case == "options empty":
        record["options"] = {}
    elif case == "future schema":
        record["schema"] = 99
    write_record(target, json.dumps(record))
    if case == "huge chi":
        write_record(target, '{"chi": {"value": 1' + "0" * 400 + ', "error": 1}, '
                     '"options": {"ktheta": 1.5}}')  # fmt: skip
    elif case == "not utf-8":
        (target / "rep001" / "initial.data").write_bytes(b"\xff\xfe\x00junk")
    elif case == "no initial.data":
        (target / "rep002" / "initial.data").unlink()
    code, _, stderr = run(
        [*kg_sets, "--target-n", "inf", "--out", tmp_path / "x"], capsys
    )
    assert code == 1
    assert len(stderr.strip().splitlines()) == 1
    assert target.name in stderr and "Traceback" not in stderr


def test_command_refuses_replicas_of_several_lengths(kg_sets, tmp_path, capsys):
    """M8: every replica's initial.data is read, not the first only."""
    other = make_run_set(tmp_path / "other", chain_lengths=(12, 12))
    shutil.copy(
        other / "rep000" / "initial.data", kg_sets[0] / "rep003" / "initial.data"
    )
    code, _, stderr = run(
        [*kg_sets, "--target-n", "inf", "--out", tmp_path / "x"], capsys
    )
    assert code == 1
    assert "N10" in stderr and "12" in stderr


def test_command_refuses_an_existing_out_unless_forced(kg_sets, tmp_path, capsys):
    out = tmp_path / "x.json"
    out.write_text("{}")
    code, _, stderr = run([*kg_sets, "--target-n", "inf", "--out", out], capsys)
    assert code == 2 and "--force" in stderr
    code, _, stderr = run(
        [*kg_sets, "--target-n", "inf", "--out", out, "--force"], capsys
    )
    assert code == 0, stderr
    assert strict_json(out.read_text())["schema"] == 2
