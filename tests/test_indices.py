import math
import pickle
from decimal import Decimal, localcontext

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from scipy.stats import t as student_t
from scipy.stats import ttest_rel

from polyequil.conventions import DETECTION_Z, S_Q_CENTRED_ERROR, S_Q_PREFACTOR
from polyequil.ensemble import TimeResolvedResult, TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.indices import (
    Detection,
    Estimate,
    centred_orientational_fluctuation,
    density_index,
    detection_threshold,
    estimate_from,
    normalized_msid,
    onset_amplitude,
    orientational_index,
    paired_estimate,
    wlc_normalized_msid,
)
from polyequil.observables import msid
from polyequil.observables.structure import (
    order_tensor,
    orientational_structure_factor,
)
from polyequil.power_analysis.estimate import critical_value
from polyequil.results import SeparableAxes
from tests import observable_fixtures as fx
from tests.conftest import (
    chain_frame,
    error_ratio_tolerance,
    frc_msid,
    gaussian_order_tensors,
    per_chain_msid,
)
from tests.strategies import (
    contours,
    detection_grids,
    estimate_arrays,
    not_real_numbers,
    order_samples,
    paired_samples,
    small_contours,
)

positive = st.floats(1e-3, 1e3, allow_nan=False, allow_infinity=False)
# Relative errors: exactly zero, or far enough above the subnormal range that
# products with `positive` values stay normal (D-002, testing.md §4).
relative_error = st.one_of(st.just(0.0), st.floats(1e-100, 1.0))


def test_indices_vanish_when_the_relations_hold():
    x_rho = density_index(
        Estimate(0.85 * 1.0 * 0.3, 0.0),
        density=0.85,
        temperature=1.0,
        kappa_t=Estimate(0.3, 0.0),
    )
    x_q = orientational_index(
        Estimate(0.2, 0.0), temperature=1.5, chi=Estimate(0.2 / 1.5, 0)
    )
    for x in (x_rho, x_q):
        np.testing.assert_allclose(x.value, 0.0, atol=1e-15)
        assert x.error == 0.0


@given(positive, positive, positive, positive, relative_error, relative_error)
@example(s0=1.0, rho=1.0, t=1.0, kappa=29.0, rs=1e-100, rk=1e-100)  # D-002 edge
def test_density_index_round_trips_and_propagates_errors(s0, rho, t, kappa, rs, rk):
    x = density_index(
        Estimate(s0, rs * s0),
        density=rho,
        temperature=t,
        kappa_t=Estimate(kappa, rk * kappa),
    )
    ratio = s0 / (rho * t * kappa)
    np.testing.assert_allclose(x.value, ratio - 1.0, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(x.error, ratio * np.hypot(rs, rk), rtol=1e-12)


def test_propagated_error_matches_monte_carlo():
    rng = np.random.default_rng(5)
    s0 = rng.normal(0.25, 0.0025, 200_000)
    chi = rng.normal(0.12, 0.0012, 200_000)
    sampled = s0 / (1.0 * chi) - 1.0
    x = orientational_index(
        Estimate(0.25, 0.0025), temperature=1.0, chi=Estimate(0.12, 0.0012)
    )
    np.testing.assert_allclose(x.error, sampled.std(), rtol=0.03)
    np.testing.assert_allclose(
        x.value, sampled.mean(), atol=3 * x.error / np.sqrt(2e5) + 1e-4
    )


def test_time_resolved_inputs_broadcast():
    s0 = Estimate(np.array([0.2, 0.25, 0.3]), np.array([0.01, 0.01, 0.02]))
    x = density_index(s0, density=0.85, temperature=1.0, kappa_t=Estimate(0.3, 0.003))
    assert x.value.shape == x.error.shape == (3,)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"density": 0.0},
        {"temperature": -1.0},
        {"kappa_t": Estimate(np.array(-0.3), np.array(0.0))},
        {"density": float("nan")},
    ],
)
def test_invalid_inputs_raise(kwargs):
    arguments = {"density": 0.85, "temperature": 1.0, "kappa_t": Estimate(0.3, 0.01)}
    arguments.update(kwargs)
    with pytest.raises(ValidationError):
        density_index(Estimate(0.25, 0.01), **arguments)
    with pytest.raises(ValidationError, match="error"):
        Estimate(1.0, -1.0)
    with pytest.raises(ValidationError, match="broadcast"):
        Estimate(np.ones(3), np.ones(2))


def test_estimate_from_an_ensemble_result(tmp_path):
    from tests.conftest import write_trajectory

    paths = [
        write_trajectory(tmp_path / f"r{k}.h5", seed=k, root_seed=k) for k in range(3)
    ]
    result = TrajectoryEnsemble(paths).evaluate(fx.mean_unwrapped)
    estimate = estimate_from(result, (2,))
    np.testing.assert_array_equal(estimate.value, result.mean[:, 2])
    np.testing.assert_array_equal(estimate.error, result.standard_error[:, 2])
    single = TrajectoryEnsemble(paths[:1]).evaluate(fx.mean_unwrapped)
    with pytest.raises(ValidationError, match="replica"):
        estimate_from(single, (0,))


# ----- normalized MSID (Metcalfe et al. 2026, Figs. 8-10) -----


def test_normalized_msid_of_freely_jointed_chains_is_one():
    """T3: <R^2(n)> = n b^2 and l_K = b for a freely jointed chain, so y = 1."""
    frame = chain_frame(0, chain_lengths=(20,) * 200)
    result = msid(frame, separations=list(range(1, 20)))
    n = dict(result.coordinates.axes)["n"]
    x, y = normalized_msid(result.values, n, contour_per_bond=1.0, kuhn_length=1.0)
    per_chain = np.array([per_chain_msid(frame, int(k)) for k in n])
    se = per_chain.std(axis=1, ddof=1) / np.sqrt(per_chain.shape[1]) / n
    np.testing.assert_array_equal(x, n)
    assert np.all(np.abs(y - 1.0) < 5 * se)


def test_wlc_reference_at_one_kuhn_length():
    """y(1) = 1 - (1 - e^-2) / 2 = (1 + e^-2) / 2, in closed form."""
    expected = (1 + np.exp(-2)) / 2
    assert wlc_normalized_msid(1.0) == pytest.approx(expected, rel=1e-14, abs=0)


@pytest.mark.parametrize("bond", [1e-2, 1e-3])
def test_freely_rotating_chains_converge_to_the_wlc(bond):
    """T4: a freely rotating chain, c = exp(-2 b / l_K), tends to the WLC as b -> 0."""
    kuhn = 1.0
    c = np.exp(-2 * bond / kuhn)
    n = np.unique(np.geomspace(1, 300 / bond, 40).astype(int)).astype(float)
    x, y = normalized_msid(
        frc_msid(n, c, bond), n, contour_per_bond=bond, kuhn_length=kuhn
    )
    # the FRC-WLC difference vanishes as b^2 (measured ~0.007 b^2 / l_K^2 here)
    np.testing.assert_allclose(y, wlc_normalized_msid(x), rtol=0, atol=bond**2)


@given(small_contours)
def test_wlc_reference_follows_its_small_x_expansion(x):
    """y = x - 2x^2/3 + x^3/3 - ...: the leading terms hold where cancellation bites.

    The bound is the next term plus a few rounding steps of x itself.
    """
    rounding = 4 * np.finfo(np.float64).eps * x
    assert abs(wlc_normalized_msid(x) - (x - 2 * x**2 / 3)) <= x**3 + rounding


@given(contours, contours)
def test_wlc_reference_increases_from_zero_to_one(a, b):
    low, high = sorted((a, b))
    y_low, y_high = wlc_normalized_msid(np.array([low, high]))
    # monotone up to rounding: neighbouring floats may differ by an ulp either way
    assert 0.0 < y_low <= y_high + 4 * np.finfo(np.float64).eps
    assert y_high < 1.0


def test_wlc_reference_limits_and_branch_join():
    assert wlc_normalized_msid(0.0) == 0.0
    assert wlc_normalized_msid(np.inf) == 1.0
    below, above = wlc_normalized_msid(np.array([1e-3 * (1 - 1e-9), 1e-3 * (1 + 1e-9)]))
    assert below == pytest.approx(above, rel=1e-8)
    assert wlc_normalized_msid(np.array([[0.5, 2.0]])).shape == (1, 2)


@given(positive, positive, positive, positive, st.integers(1, 50))
def test_normalized_msid_is_invariant_under_a_change_of_length_unit(
    r2, bond, kuhn, scale, n
):
    """Lengths x scale and <R^2> x scale^2 leave the dimensionless (x, y) unchanged."""
    base = normalized_msid([r2], [n], contour_per_bond=bond, kuhn_length=kuhn)
    scaled = normalized_msid(
        [r2 * scale**2], [n], contour_per_bond=bond * scale, kuhn_length=kuhn * scale
    )
    np.testing.assert_allclose(scaled, base, rtol=1e-12)


@given(st.integers(1, 4), st.integers(1, 6), st.integers(0, 2**32 - 1))
def test_normalized_msid_acts_row_by_row_on_leading_axes(rows, k, seed):
    rng = np.random.default_rng(seed)
    r2 = rng.uniform(0.1, 10.0, size=(rows, k))
    # any order of n, as msid keeps the caller's order
    n = rng.permutation(np.arange(1, k + 1)).astype(float)
    x, y = normalized_msid(r2, n, contour_per_bond=0.97, kuhn_length=1.8)
    assert x.shape == (k,) and y.shape == (rows, k)
    for row in range(rows):
        _, expected = normalized_msid(
            r2[row], n, contour_per_bond=0.97, kuhn_length=1.8
        )
        np.testing.assert_array_equal(y[row], expected)


def test_normalized_msid_propagates_nan_entries():
    r2 = np.array([2.0, np.nan, 6.0])
    _, y = normalized_msid(r2, [1, 2, 3], contour_per_bond=2.0, kuhn_length=0.5)
    assert np.isnan(y[1]) and y[[0, 2]].tolist() == [2.0, 2.0]


@pytest.mark.parametrize(
    "change",
    [
        {"contour_per_bond": 0.0},
        {"contour_per_bond": -1.0},
        {"kuhn_length": np.nan},
        {"kuhn_length": np.inf},
        {"separations": [0.0, 1.0]},
        {"separations": [-1.0, 1.0]},
        {"separations": [np.nan, 1.0]},
        {"separations": [[1.0, 2.0]]},
        {"separations": [1.0, 2.0, 3.0]},
        {"separations": []},
        {"separations": ["a", "b"]},
        {"separations": [1j, 2]},
        {"r2": None},
        {"r2": 3.0},
        {"r2": [1j, 2.0]},
        {"r2": [True, False]},
        {"r2": ["1", "2"]},
        {"contour_per_bond": "abc"},
        {"contour_per_bond": None},
        {"kuhn_length": 1j},
        {"kuhn_length": [1.0, 2.0]},
    ],
)
def test_normalized_msid_rejects_invalid_input(change):
    kwargs = {"r2": [1.0, 2.0], "separations": [1.0, 2.0]}
    lengths = {"contour_per_bond": 1.0, "kuhn_length": 1.0}
    for key in change:
        (kwargs if key in kwargs else lengths)[key] = change[key]
    with pytest.raises(ValidationError):
        normalized_msid(kwargs["r2"], kwargs["separations"], **lengths)


@pytest.mark.parametrize("x", [-1e-6, np.nan, [0.5, np.nan], 1j, "0.5", [True]])
def test_wlc_reference_rejects_invalid_contours(x):
    with pytest.raises(ValidationError):
        wlc_normalized_msid(x)


def _wlc_decimal(x: float) -> float:
    """1 - (1 - e^-2x) / (2x) in 60-digit decimal arithmetic: no cancellation."""
    with localcontext() as context:
        context.prec = 60
        two_x = 2 * Decimal(x)
        return float(1 - (1 - (-two_x).exp()) / two_x)


@pytest.mark.parametrize(
    "x", [1e-12, 1e-9, 1e-5, 9.99e-4, 1e-3, 1.001e-3, 1e-2, 0.3, 1.0, 50.0, 1e6]
)
def test_wlc_reference_matches_high_precision_arithmetic(x):
    """The documented accuracy (1e-13 relative) on both sides of the series switch."""
    expected = _wlc_decimal(x)  # abs=0: approx's default abs (1e-12) would swamp y ~ x
    assert wlc_normalized_msid(x) == pytest.approx(expected, rel=5e-13, abs=0)


# ----- D-007 -----


def test_regression_D007_non_numeric_inputs_raise_validation_error():
    """D-007: a string temperature raised a bare ValueError from _positive."""
    with pytest.raises(ValidationError, match="temperature"):
        density_index(
            Estimate(1.0, 0.0), density=1.0, temperature="abc", kappa_t=Estimate(1.0, 0)
        )


@given(not_real_numbers)
@example(value="abc")  # D-007 repro
def test_scalar_inputs_that_are_not_real_numbers_raise_validation_error(value):
    with pytest.raises(ValidationError):
        orientational_index(Estimate(0.2, 0.0), temperature=value, chi=Estimate(0.1, 0))
    with pytest.raises(ValidationError):
        normalized_msid([1.0], [1], contour_per_bond=value, kuhn_length=1.0)


# ----- detection_threshold (WP8) -----

# The two-sided tail of a standard normal beyond z: the nominal false-positive rate.
NOMINAL = math.erfc(DETECTION_Z / math.sqrt(2.0))


def _detect(grid, z=DETECTION_Z):
    """Run detection_threshold on a ``detection_grids`` draw."""
    diagnostics = [
        Estimate(v, e) for v, e in zip(grid["values"], grid["errors"], strict=True)
    ]
    return detection_threshold(
        diagnostics,
        grid["amplitudes"],
        reference=Estimate(grid["reference_value"], grid["reference_error"]),
        replicas=grid["replicas"],
        reference_replicas=grid["reference_replicas"],
        z=z,
    )


def _grid(amplitudes, values, error=1.0, replicas=16):
    """Diagnostics with one error against an exact reference 0 (Welch df = M - 1)."""
    return detection_threshold(
        [Estimate(v, error) for v in values],
        amplitudes,
        reference=Estimate(0.0, 0.0),
        replicas=replicas,
        reference_replicas=replicas,
    )


def _replica_estimates(rng, slices, replicas):
    """Mean and standard error of ``replicas`` standard-normal draws per slice."""
    draws = rng.normal(size=(slices, replicas))
    return Estimate(draws.mean(axis=1), draws.std(axis=1, ddof=1) / math.sqrt(replicas))


def test_detection_score_and_critical_value_match_hand_computation():
    result = detection_threshold(
        [Estimate(0.1, 0.03), Estimate(0.5, 0.04)],
        [0.0, 0.2],
        reference=Estimate(0.0, 0.03),
        replicas=16,
        reference_replicas=16,
    )
    np.testing.assert_allclose(result.score, [0.1 / np.hypot(0.03, 0.03), 10.0])
    # Welch-Satterthwaite degrees of freedom, written out.
    for level, se in enumerate((0.03, 0.04)):
        a, b = se**2, 0.03**2
        df = (a + b) ** 2 / (a**2 / 15 + b**2 / 15)
        expected = student_t.isf(NOMINAL / 2.0, df)
        np.testing.assert_allclose(result.critical[level], expected, rtol=1e-12)
    assert result.detected.tolist() == [False, True]
    assert float(result.lambda_star) == 0.2
    assert not result.false_positive
    assert result.alpha == pytest.approx(NOMINAL, rel=1e-15)


def test_an_exact_reference_leaves_the_replicas_minus_one_degrees_of_freedom():
    result = _grid([0.0, 0.1], [0.0, 5.0], replicas=16)
    np.testing.assert_allclose(result.critical, student_t.isf(NOMINAL / 2.0, 15))


def test_the_critical_value_tends_to_z_for_many_replicas():
    result = _grid([0.0, 0.1], [0.0, 5.0], replicas=10**9)
    np.testing.assert_allclose(result.critical, DETECTION_Z, rtol=1e-6)


def test_lambda_star_is_the_first_level_of_the_detected_tail():
    result = _grid([0.0, 0.1, 0.2, 0.4], [0.0, 2.0, 5.0, 8.0])
    assert float(result.lambda_star) == 0.2


def test_lambda_star_skips_a_detection_that_a_larger_level_loses():
    result = _grid([0.0, 0.1, 0.2, 0.4], [0.0, 5.0, 2.0, 8.0])
    assert result.detected.tolist() == [False, True, False, True]
    assert float(result.lambda_star) == 0.4


def test_lambda_star_is_infinite_when_the_largest_level_is_not_detected():
    result = _grid([0.0, 0.1, 0.2], [0.0, 5.0, 1.0])
    assert float(result.lambda_star) == np.inf


def test_a_detected_control_is_a_false_positive_with_undefined_lambda_star():
    values = [np.array([0.0, 5.0]), np.array([5.0, 5.0]), np.array([8.0, 8.0])]
    result = _grid([0.0, 0.1, 0.2], values)
    assert result.false_positive.tolist() == [False, True]
    assert result.lambda_star[0] == 0.1
    assert np.isnan(result.lambda_star[1])


def test_detection_inputs_in_any_order_are_sorted_by_amplitude():
    result = _grid([0.4, 0.0, 0.2, 0.1], [8.0, 0.0, 5.0, 2.0])
    assert result.amplitudes.tolist() == [0.0, 0.1, 0.2, 0.4]
    assert result.detected.tolist() == [False, False, True, True]
    assert float(result.lambda_star) == 0.2


def test_a_negative_zero_control_is_reported_as_zero():
    result = _grid([-0.0, 0.1], [0.0, 5.0])
    assert math.copysign(1.0, result.amplitudes[0]) == 1.0


def test_detection_accepts_any_iterable_of_diagnostics():
    result = detection_threshold(
        (Estimate(v, 1.0) for v in (0.0, 5.0)),
        [0.0, 0.1],
        reference=Estimate(0.0, 0.0),
        replicas=16,
        reference_replicas=16,
    )
    assert float(result.lambda_star) == 0.1


def test_detection_result_is_read_only_and_zero_d_fields_are_arrays():
    result = _grid([0.0, 0.1], [0.0, 5.0])
    for name in ("amplitudes", "score", "critical", "detected"):
        assert not getattr(result, name).flags.writeable
    for name in ("lambda_star", "false_positive"):
        field = getattr(result, name)
        assert isinstance(field, np.ndarray)
        assert field.shape == ()
        assert not field.flags.writeable


@pytest.mark.parametrize(
    ("amplitudes", "match"),
    [
        ([0.1, 0.2], "control"),
        ([0.0, 0.0], "distinct"),
        ([0.0, -0.1], "non-negative"),
        ([0.0, np.inf], "finite"),
        ([[0.0, 0.1]], "1-D"),
        (["0", "0.1"], "real numbers"),
    ],
)
def test_detection_refuses_bad_amplitudes(amplitudes, match):
    with pytest.raises(ValidationError, match=match):
        _grid(amplitudes, [0.0, 1.0])


def test_detection_refuses_a_control_alone():
    with pytest.raises(ValidationError, match="level above 0"):
        _grid([0.0], [0.0])


def test_detection_refuses_a_count_mismatch():
    with pytest.raises(ValidationError, match="3 diagnostics for 2 amplitudes"):
        _grid([0.0, 0.1], [0.0, 1.0, 2.0])


@pytest.mark.parametrize("keyword", ["replicas", "reference_replicas"])
@pytest.mark.parametrize("count", [1, 0, -16, 2.5, True, "16", None])
def test_detection_refuses_bad_replica_counts(keyword, count):
    counts = {"replicas": 16, "reference_replicas": 16, keyword: count}
    with pytest.raises(ValidationError, match=keyword):
        detection_threshold(
            [Estimate(0.0, 1.0), Estimate(1.0, 1.0)],
            [0.0, 0.1],
            reference=Estimate(0.0, 1.0),
            **counts,
        )


@pytest.mark.parametrize("position", ["diagnostic", "reference"])
def test_detection_refuses_what_is_not_an_estimate(position):
    diagnostics = [Estimate(0.0, 1.0), Estimate(1.0, 1.0)]
    reference = Estimate(0.0, 1.0)
    if position == "diagnostic":
        diagnostics[1] = (1.0, 1.0)
    else:
        reference = 0.0
    with pytest.raises(ValidationError, match="Estimate"):
        detection_threshold(
            diagnostics,
            [0.0, 0.1],
            reference=reference,
            replicas=16,
            reference_replicas=16,
        )


def test_detection_refuses_shapes_that_do_not_broadcast_and_names_them():
    with pytest.raises(ValidationError, match=r"\(2,\).*\(3,\)"):
        detection_threshold(
            [Estimate([0.0, 1.0], 1.0), Estimate([0.0, 1.0, 2.0], 1.0)],
            [0.0, 0.1],
            reference=Estimate(0.0, 1.0),
            replicas=16,
            reference_replicas=16,
        )


def test_detection_refuses_a_zero_combined_error_and_names_the_level():
    with pytest.raises(ValidationError, match=r"amplitude 0\.0"):
        detection_threshold(
            [Estimate(0.0, 0.0), Estimate(1.0, 1.0)],
            [0.0, 0.1],
            reference=Estimate(0.0, 0.0),
            replicas=16,
            reference_replicas=16,
        )


@pytest.mark.parametrize("z", [0.0, -3.0, np.nan, np.inf, "3"])
def test_detection_refuses_a_bad_z(z):
    with pytest.raises(ValidationError, match="z"):
        detection_threshold(
            [Estimate(0.0, 1.0), Estimate(1.0, 1.0)],
            [0.0, 0.1],
            reference=Estimate(0.0, 1.0),
            replicas=16,
            reference_replicas=16,
            z=z,
        )


@given(detection_grids())
def test_lambda_star_is_a_tested_level_infinity_or_nan_where_the_control_fires(grid):
    result = _detect(grid)
    star = result.lambda_star
    tested = np.isin(star, result.amplitudes[1:])
    assert np.all(tested | np.isinf(star) | np.isnan(star))
    np.testing.assert_array_equal(np.isnan(star), result.false_positive)
    # Every level from lambda* up is detected; the one below it is not.
    for t in np.flatnonzero(tested):
        k = int(np.flatnonzero(result.amplitudes == star[t])[0])
        assert result.detected[k:, t].all()
        assert k == 1 or not result.detected[k - 1, t]


@given(detection_grids(), st.floats(-1e3, 1e3), st.floats(1e-2, 1e2))
def test_detection_is_unchanged_by_shifting_and_scaling_the_diagnostic(
    grid, shift, scale
):
    moved = dict(grid)
    for key in ("values", "reference_value"):
        moved[key] = (grid[key] + shift) * scale
    for key in ("errors", "reference_error"):
        moved[key] = grid[key] * scale
    before, after = _detect(grid), _detect(moved)
    # Scores and critical values are dimensionless, so an absolute tolerance.
    np.testing.assert_allclose(after.score, before.score, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(after.critical, before.critical, rtol=1e-9)
    # Rounding can tip a score sitting at its critical value; compare away from it.
    clear = np.abs(before.score - before.critical) > 1e-6
    np.testing.assert_array_equal(after.detected[clear], before.detected[clear])


@given(detection_grids(), st.floats(0.5, 3.0), st.floats(0.0, 3.0))
def test_raising_z_never_lowers_lambda_star(grid, z, extra):
    low, high = _detect(grid, z), _detect(grid, z + extra)
    both = ~np.isnan(low.lambda_star) & ~np.isnan(high.lambda_star)
    assert np.all(high.lambda_star[both] >= low.lambda_star[both])
    assert np.all(high.false_positive <= low.false_positive)


@given(detection_grids(), st.randoms(use_true_random=False))
def test_detection_does_not_depend_on_input_order(grid, random):
    order = list(range(grid["amplitudes"].size))
    random.shuffle(order)
    shuffled = dict(grid)
    for key in ("amplitudes", "values", "errors"):
        shuffled[key] = grid[key][order]
    assert _detect(shuffled) == _detect(grid)


# ----- D-056 -----


def test_regression_D056_a_non_finite_diagnostic_raises():
    """D-056: a NaN control was read as not detected and gave lambda* = 0.1."""
    with pytest.raises(ValidationError, match=r"amplitude 0\.0"):
        _grid([0.0, 0.1], [np.nan, 9.0])


_D056_GRID = {
    "amplitudes": np.array([0.0, 0.1]),
    "values": np.array([[0.0], [9.0]]),
    "errors": np.ones((2, 1)),
    "reference_value": np.zeros(1),
    "reference_error": np.ones(1),
    "replicas": 16,
    "reference_replicas": 16,
}


@given(
    detection_grids(),
    st.sampled_from(["values", "reference_value"]),
    st.sampled_from([np.nan, np.inf, -np.inf]),
    st.integers(0, 4),
)
@example(grid=_D056_GRID, key="values", bad=np.nan, position=0)  # D-056 repro
@example(grid=_D056_GRID, key="reference_value", bad=np.nan, position=0)
def test_a_non_finite_value_anywhere_raises(grid, key, bad, position):
    broken = dict(grid)
    broken[key] = grid[key].copy()
    broken[key].flat[position % broken[key].size] = bad
    with pytest.raises(ValidationError, match="finite"):
        _detect(broken)


# ----- D-057 -----


def test_regression_D057_an_error_wider_than_its_value_sets_the_shape():
    """D-057: an error wider than its value crashed with a bare ValueError."""
    result = detection_threshold(
        [Estimate(0.0, [1.0, 2.0]), Estimate(9.0, [1.0, 2.0])],
        [0.0, 0.1],
        reference=Estimate(0.0, 0.0),
        replicas=16,
        reference_replicas=16,
    )
    assert result.lambda_star.tolist() == [0.1, 0.1]
    np.testing.assert_allclose(result.score[1], [9.0, 4.5])


@given(detection_grids())
@example(
    grid={
        **_D056_GRID,
        "values": np.array([[0.0, 0.0], [9.0, 9.0]]),
        "errors": np.array([[1.0, 2.0], [1.0, 2.0]]),
        "reference_value": np.zeros(2),
        "reference_error": np.zeros(2) + 1e-2,
    }
)  # D-057 repro, with the value written out in full
def test_a_value_shared_across_slices_equals_it_written_out(grid):
    # Same value in every slice, so it can be passed once (shape ()) or per slice.
    shared = dict(grid)
    shared["values"] = np.repeat(grid["values"][:, :1], grid["values"].shape[1], 1)
    compact = [
        Estimate(v[0], e) for v, e in zip(shared["values"], grid["errors"], strict=True)
    ]
    result = detection_threshold(
        compact,
        grid["amplitudes"],
        reference=Estimate(grid["reference_value"], grid["reference_error"]),
        replicas=grid["replicas"],
        reference_replicas=grid["reference_replicas"],
    )
    assert result == _detect(shared)


# ----- D-058 -----


@pytest.mark.parametrize("reference_replicas", [16, 8])
def test_regression_D058_control_rate_is_nominal_at_sixteen_replicas(
    reference_replicas,
):
    """D-058 and the WP8 acceptance test: the lambda = 0 control fires at alpha.

    Control and reference are each the mean and standard error of independent
    standard-normal replicas, as the study measures them; with a normal
    threshold the rate was 0.55 % against 0.27 % nominal.
    """
    rng = np.random.default_rng(57)
    slices = 200_000
    control = _replica_estimates(rng, slices, 16)
    reference = _replica_estimates(rng, slices, reference_replicas)
    far = Estimate(np.full(slices, 50.0), 1.0)
    result = detection_threshold(
        [control, far],
        [0.0, 0.5],
        reference=reference,
        replicas=16,
        reference_replicas=reference_replicas,
    )
    sigma = math.sqrt(NOMINAL * (1.0 - NOMINAL) / slices)
    assert abs(result.false_positive.mean() - NOMINAL) < 4.0 * sigma
    np.testing.assert_array_equal(np.isnan(result.lambda_star), result.false_positive)


@given(detection_grids(), st.integers(1, 1000))
def test_the_critical_value_exceeds_z_and_falls_with_more_replicas(grid, extra):
    few, many = _detect(grid), _detect({**grid, "replicas": grid["replicas"] + extra})
    assert np.all(few.critical > DETECTION_Z)
    assert np.all(many.critical <= few.critical * (1.0 + 1e-12))


# ----- D-059 -----


def _detection_fields(result):
    """The arguments that rebuild ``result``, as writable copies."""
    return {
        name: np.array(getattr(result, name))
        for name in (
            "amplitudes",
            "score",
            "critical",
            "detected",
            "lambda_star",
            "false_positive",
        )
    } | {"alpha": result.alpha}


def test_regression_D059_detection_copies_its_arrays():
    """D-059: Detection froze the caller's own arrays in place."""
    fields = _detection_fields(_grid([0.0, 0.1], [0.0, 5.0]))
    rebuilt = Detection(**fields)
    assert fields["score"].flags.writeable
    fields["score"][0] = 99.0
    assert rebuilt.score[0] == 0.0


@given(detection_grids())
def test_detection_survives_pickling_equal_and_read_only(grid):
    result = _detect(grid)
    copy = pickle.loads(pickle.dumps(result))
    assert copy == result
    assert not copy.score.flags.writeable
    assert Detection(**_detection_fields(result)) == result


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"amplitudes": [[0.0, 0.1]]}, "amplitudes"),
        ({"score": np.zeros(3)}, "score"),
        ({"critical": np.zeros((2, 2))}, "critical"),
        ({"lambda_star": np.zeros(2)}, "lambda_star"),
        ({"alpha": 1.5}, "alpha"),
    ],
)
def test_detection_refuses_inconsistent_fields(change, match):
    fields = _detection_fields(_grid([0.0, 0.1], [0.0, 5.0])) | change
    with pytest.raises(ValidationError, match=match):
        Detection(**fields)


# ----- D-061 -----


def test_regression_D061_estimate_compares_by_value_and_pickles_read_only():
    """D-061: Estimate compared by identity and came back writable from a pickle."""
    copy = pickle.loads(pickle.dumps(Estimate(1.0, 0.1)))
    assert not copy.value.flags.writeable
    assert not copy.error.flags.writeable
    assert Estimate(1, 0) == Estimate(1, 0)
    assert Estimate(np.nan, 0.1) == Estimate(np.nan, 0.1)
    assert Estimate(1.0, 0.1) != Estimate(1.0, 0.2)
    assert Estimate([1.0, 1.0], 0.1) != Estimate(1.0, 0.1)
    assert Estimate(1.0, 0.1) != (1.0, 0.1)


@given(estimate_arrays())
@example(arrays=(np.array(1.0), np.array(0.1)))  # D-061 repro
def test_estimate_survives_pickling_equal_and_read_only(arrays):
    estimate = Estimate(*arrays)
    copy = pickle.loads(pickle.dumps(estimate))
    assert copy == estimate
    assert not copy.value.flags.writeable
    assert not copy.error.flags.writeable
    assert Estimate(np.array(estimate.value), np.array(estimate.error)) == estimate


# ----- D-068 -----


def test_regression_D068_estimate_refuses_values_that_are_not_real_numbers():
    """D-068: Estimate took True as 1.0 and raised bare ValueError/TypeError."""
    for bad in ("x", 1 + 2j, True):
        with pytest.raises(ValidationError, match="value must be real numbers"):
            Estimate(bad, 0.1)
        with pytest.raises(ValidationError, match="error must be real numbers"):
            Estimate(1.0, bad)


@given(not_real_numbers, st.booleans())
@example(value=True, as_error=False)  # D-068 repro
@example(value="x", as_error=False)
def test_estimate_refuses_anything_but_real_numbers(value, as_error):
    if isinstance(value, list):  # a list of real numbers is a valid array
        return
    args = (1.0, value) if as_error else (value, 0.1)
    with pytest.raises(ValidationError, match="must be real numbers"):
        Estimate(*args)


# ----- paired estimates -----


def test_paired_estimate_matches_hand_computation():
    # differences 1, 2, 3: mean 2, sample sd 1, standard error 1/sqrt(3)
    result = paired_estimate([[1.0, 2.0, 4.0]], [[0.0, 0.0, 1.0]])
    np.testing.assert_allclose(result.value, [2.0], rtol=1e-15)
    np.testing.assert_allclose(result.error, [1.0 / math.sqrt(3.0)], rtol=1e-15)


def test_paired_estimate_score_is_the_paired_t_statistic():
    rng = np.random.default_rng(3)
    samples = rng.normal(0.3, 1.0, (4, 16, 2))
    control = 0.8 * samples + rng.normal(0.0, 0.5, samples.shape)
    result = paired_estimate(samples, control)
    expected = ttest_rel(samples, control, axis=1).statistic
    np.testing.assert_allclose(result.value / result.error, expected, rtol=1e-12)


@given(paired_samples(), st.randoms(use_true_random=False), st.floats(0.01, 100.0))
def test_paired_estimate_respects_its_symmetries(pair, random, scale):
    samples, control = pair
    result = paired_estimate(samples, control)
    # a parent's offset shared by both branches cancels
    offset = np.linspace(-50.0, 50.0, samples.shape[1])
    offset = offset.reshape((1, -1) + (1,) * (samples.ndim - 2))
    shifted = paired_estimate(samples + offset, control + offset)
    np.testing.assert_allclose(shifted.value, result.value, atol=1e-9)
    np.testing.assert_allclose(shifted.error, result.error, atol=1e-9)
    # the order of the parents does not matter, if both branches share it
    order = list(range(samples.shape[1]))
    random.shuffle(order)
    permuted = paired_estimate(samples[:, order], control[:, order])
    np.testing.assert_allclose(permuted.value, result.value, atol=1e-9)
    np.testing.assert_allclose(permuted.error, result.error, atol=1e-9)
    # swapping the branches flips the sign; scaling both scales the estimate
    swapped = paired_estimate(control, samples)
    np.testing.assert_array_equal(swapped.value, -result.value)
    np.testing.assert_array_equal(swapped.error, result.error)
    scaled = paired_estimate(scale * samples, scale * control)
    np.testing.assert_allclose(scaled.value, scale * result.value, atol=1e-8)
    np.testing.assert_allclose(scaled.error, scale * result.error, atol=1e-8)
    # identical branches: no difference and no spread
    same = paired_estimate(samples, samples)
    assert np.all(same.value == 0.0)
    assert np.all(same.error == 0.0)
    assert result.value.shape == samples.shape[:1] + samples.shape[2:]


def test_paired_control_rate_is_nominal_at_sixteen_parents():
    """Correlated null pairs scored with an exact zero reference fire at alpha.

    The two branches of each parent share a parent component (correlation
    0.9), as same-parent branches do; the paired estimate fed to
    ``detection_threshold`` with an exact zero reference is a paired t test
    with M - 1 degrees of freedom.
    """
    rng = np.random.default_rng(68)
    slices, parents = 200_000, 16
    parent = rng.normal(0.0, 3.0, (slices, parents))
    branch = parent + rng.normal(0.0, 1.0, (slices, parents))
    control = parent + rng.normal(0.0, 1.0, (slices, parents))
    far = Estimate(np.full(slices, 50.0), 1.0)
    result = detection_threshold(
        [paired_estimate(branch, control), far],
        [0.0, 0.5],
        reference=Estimate(0.0, 0.0),
        replicas=parents,
        reference_replicas=parents,
    )
    sigma = math.sqrt(NOMINAL * (1.0 - NOMINAL) / slices)
    assert abs(result.false_positive.mean() - NOMINAL) < 4.0 * sigma


@pytest.mark.parametrize(
    ("samples", "control", "match"),
    [
        ([1.0, 2.0], [0.0, 1.0], "at least 2-D"),
        ([[1.0, 2.0]], [[0.0, 1.0, 2.0]], "same shape"),
        ([[1.0, 2.0]], [0.0, 1.0], "same shape"),
        ([[1.0]], [[0.0]], "at least 2 parents"),
        ([[1.0, np.nan]], [[0.0, 1.0]], "finite"),
        ([[1.0, 2.0]], [[0.0, np.inf]], "finite"),
        ([[True, False]], [[0.0, 1.0]], "real numbers"),
        ([["a", "b"]], [[0.0, 1.0]], "real numbers"),
    ],
)
def test_paired_estimate_refuses_bad_input(samples, control, match):
    with pytest.raises(ValidationError, match=match):
        paired_estimate(samples, control)


# ----- centred orientational fluctuation (design section 3, item 4) -----

TENSOR_AXES = SeparableAxes((("i", np.arange(3.0)), ("j", np.arange(3.0))))
UNIAXIAL = np.diag([-1.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0])


def _order_result(samples, kind="frame"):
    """An ensemble result of ``order_tensor`` holding the given samples."""
    samples = np.asarray(samples, dtype=np.float64)
    count = samples.shape[1]
    sd = samples.std(axis=1, ddof=1) if count > 1 else None
    times = np.arange(samples.shape[0], dtype=np.float64)
    if kind == "window":
        times = np.stack([times, times + 1.0], axis=1)
    axes = TENSOR_AXES if samples.ndim == 4 else SeparableAxes((("i", np.arange(3.0)),))
    return TimeResolvedResult(
        kind=kind,
        times=times,
        mean=samples.mean(axis=1),
        standard_deviation=sd,
        standard_error=None if sd is None else sd / np.sqrt(count),
        replica_count=count,
        coordinates=axes,
        metadata={"observable": "order_tensor"},
        samples=samples,
    )


def _isotropic_order(rng, shape, n_segments):
    """Order tensors of ``n_segments`` independent isotropic unit vectors."""
    u = rng.normal(size=(*shape, n_segments, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    return np.einsum("...si,...sj->...ij", u, u) / n_segments - np.eye(3) / 3.0


def test_centred_fluctuation_matches_hand_computation():
    # q_i = a_i diag(-1/3, -1/3, 2/3), |diag|^2 = 2/3, a = (0, 1/2, 1):
    # (3/10) 20 (3/2) |q_i - mean|^2 = 9 (1/6, 0, 1/6)
    result = centred_orientational_fluctuation(
        _order_result([[0.0 * UNIAXIAL, 0.5 * UNIAXIAL, UNIAXIAL]]), n_segments=20
    )
    np.testing.assert_allclose(result.samples, [[1.5, 0.0, 1.5]], atol=1e-14)
    np.testing.assert_allclose(result.mean, [1.0], rtol=1e-14)
    # spread / sqrt(3) = 0.5, times sqrt((M - 1) / (M - 2)) = sqrt(2) (D-341)
    np.testing.assert_allclose(
        result.standard_error, [0.5 * math.sqrt(2.0)], rtol=1e-14
    )
    uncertainty = result.metadata["uncertainty"]
    assert uncertainty["standard_deviation"].startswith("effective")
    assert uncertainty["standard_error"] == S_Q_CENTRED_ERROR
    assert result.replica_count == 3
    assert result.kind == "frame"


def test_centred_fluctuation_of_isotropic_segments_is_one_fifth():
    """T5: independent isotropic segments give S_Q(0) = (3/10)(2/3) = 1/5."""
    rng = np.random.default_rng(10)
    order = _isotropic_order(rng, (2000, 8), 50)
    result = centred_orientational_fluctuation(_order_result(order), n_segments=50)
    se = result.samples.std() / np.sqrt(result.samples.size)
    assert abs(result.mean.mean() - 0.2) < 5.0 * se


def test_centred_fluctuation_is_unbiased_for_four_replicas():
    """The ddof = 1 trace is unbiased; the plug-in |<q>|^2 subtraction is not."""
    rng = np.random.default_rng(11)
    slices, replicas, sigma, n_seg = 100_000, 4, 0.1, 30
    # five independent normal components in an orthonormal traceless basis
    basis = np.array(
        [
            np.diag([1.0, -1.0, 0.0]) / np.sqrt(2.0),
            np.diag([-1.0, -1.0, 2.0]) / np.sqrt(6.0),
            (np.eye(3)[[0]].T @ np.eye(3)[[1]] + np.eye(3)[[1]].T @ np.eye(3)[[0]])
            / np.sqrt(2.0),
            (np.eye(3)[[0]].T @ np.eye(3)[[2]] + np.eye(3)[[2]].T @ np.eye(3)[[0]])
            / np.sqrt(2.0),
            (np.eye(3)[[1]].T @ np.eye(3)[[2]] + np.eye(3)[[2]].T @ np.eye(3)[[1]])
            / np.sqrt(2.0),
        ]
    )
    weights = rng.normal(0.0, sigma, (slices, replicas, 5)) + 0.3  # nonzero mean
    order = np.einsum("tma,aij->tmij", weights, basis)
    truth = S_Q_PREFACTOR * n_seg * 5 * sigma**2
    result = centred_orientational_fluctuation(_order_result(order), n_segments=n_seg)
    se = result.mean.std() / np.sqrt(slices)
    assert abs(result.mean.mean() - truth) < 5.0 * se
    plug_in = result.mean.mean() * (replicas - 1) / replicas
    assert abs(plug_in - truth) > 20.0 * se


@given(order_samples(min_parents=3), st.integers(1, 1000))
def test_centred_fluctuation_matches_the_replica_variance(samples, n_seg):
    result = centred_orientational_fluctuation(_order_result(samples), n_segments=n_seg)
    expected = S_Q_PREFACTOR * n_seg * samples.var(axis=1, ddof=1).sum(axis=(-2, -1))
    np.testing.assert_allclose(result.mean, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result.samples.mean(axis=1), result.mean, atol=1e-12)
    assert np.all(result.samples >= 0.0)


@given(
    order_samples(min_parents=3),
    st.integers(1, 100),
    hnp.arrays(np.float64, (3, 3), elements=st.floats(-1.0, 1.0)),
    st.randoms(use_true_random=False),
)
def test_centred_fluctuation_ignores_the_mean_order_and_the_frame(
    samples, n_seg, shift, random
):
    result = centred_orientational_fluctuation(_order_result(samples), n_segments=n_seg)
    shifted = centred_orientational_fluctuation(
        _order_result(samples + shift), n_segments=n_seg
    )
    np.testing.assert_allclose(shifted.samples, result.samples, atol=1e-9)
    rotation, _ = np.linalg.qr(np.array(random.sample(range(1, 100), 9)).reshape(3, 3))
    rotated = np.einsum("ij,tmjk,lk->tmil", rotation, samples, rotation)
    turned = centred_orientational_fluctuation(_order_result(rotated), n_segments=n_seg)
    np.testing.assert_allclose(turned.samples, result.samples, atol=1e-9)
    order = list(range(samples.shape[1]))
    random.shuffle(order)
    permuted = centred_orientational_fluctuation(
        _order_result(samples[:, order]), n_segments=n_seg
    )
    np.testing.assert_allclose(permuted.samples, result.samples[:, order], atol=1e-12)


def test_centred_fluctuation_agrees_with_the_structure_factor(tmp_path):
    """Per replica, S_Q(0) = (3/10) N_seg |q|^2, so centring removes M/(M-1) of it."""
    from tests.conftest import write_trajectory

    paths = [
        write_trajectory(tmp_path / f"r{k}.h5", seed=k, root_seed=k) for k in range(4)
    ]
    ensemble = TrajectoryEnsemble(paths)
    order = ensemble.evaluate(order_tensor, retain_samples=True)
    s_q = ensemble.evaluate(
        orientational_structure_factor, retain_samples=True, k_max=0.0
    )
    n_seg = ensemble.topology.pairs_at_separation(1)[0].size
    result = centred_orientational_fluctuation(order, n_segments=n_seg)
    mean_order = order.mean
    m = order.replica_count
    expected = (
        m
        / (m - 1)
        * (s_q.mean[:, 0] - S_Q_PREFACTOR * n_seg * np.sum(mean_order**2, axis=(1, 2)))
    )
    np.testing.assert_allclose(result.mean, expected, rtol=1e-10)
    np.testing.assert_array_equal(result.times, order.times)
    estimate = estimate_from(result)
    np.testing.assert_array_equal(estimate.value, result.mean)


# ----- D-341: the absolute standard error of the centred S_Q(0) -----


def _centred_error_ratio(replicas, seed, slices):
    """Reported standard error (rms over slices) over the true spread of the mean.

    Gaussian order tensors (``gaussian_order_tensors``): the mean over
    replicas is the unbiased sample variance of q, and its spread over
    independent slices is measured directly.
    """
    rng = np.random.default_rng(seed)
    order = gaussian_order_tensors(rng, (slices, replicas), 0.01)
    result = centred_orientational_fluctuation(_order_result(order), n_segments=1000)
    reported = math.sqrt(float(np.mean(result.standard_error**2)))
    return reported / float(result.mean.std(ddof=1))


@pytest.mark.parametrize("replicas", [3, 4, 8, 16])
def test_regression_D341_centred_sq_error_is_unbiased_at_small_m(replicas):
    """D-341: the M contributions share <q>, so their spread is low.

    Before the fix the ratio was sqrt((M - 2) / (M - 1)): 0.707, 0.816,
    0.925 and 0.965 at M = 3, 4, 8, 16 (Stage 2 review, C1).
    """
    slices = 100_000
    ratio = _centred_error_ratio(replicas, replicas, slices)
    assert ratio == pytest.approx(1.0, abs=error_ratio_tolerance(slices)), (
        f"reported / true = {ratio:.3f} at M = {replicas}; "
        f"sqrt((M - 2) / (M - 1)) = {math.sqrt((replicas - 2) / (replicas - 1)):.3f}"
    )


@settings(max_examples=10, deadline=None)
@given(st.integers(3, 16), st.integers(0, 2**32 - 1))
@example(3, 3)
@example(16, 16)
def test_centred_fluctuation_error_is_the_spread_of_its_mean(replicas, seed):
    """Tolerance 0.021 at 40 000 slices: the missing factor (0.034 at M = 16) fails."""
    slices = 40_000
    ratio = _centred_error_ratio(replicas, seed, slices)
    assert ratio == pytest.approx(1.0, abs=error_ratio_tolerance(slices))


@settings(max_examples=6, deadline=None)
@given(st.sampled_from([3, 4, 8, 16]), st.integers(0, 2**32 - 1))
def test_centred_fluctuation_is_unbiased_for_gaussian_order(replicas, seed):
    """<S_Q centred> = (3/10) N_seg tr Cov(q) = (3/10) N_seg 5 sd^2, any M >= 3."""
    n_seg, sd, slices = 1000, 0.01, 40_000
    order = gaussian_order_tensors(np.random.default_rng(seed), (slices, replicas), sd)
    result = centred_orientational_fluctuation(_order_result(order), n_segments=n_seg)
    exact = S_Q_PREFACTOR * n_seg * 5 * sd**2
    spread = result.mean.std(ddof=1) / math.sqrt(slices)
    assert abs(result.mean.mean() - exact) < 5.0 * spread


def test_regression_D341_centred_fluctuation_refuses_two_replicas():
    """At M = 2 both contributions are equal: the error was ~1e-17, not undefined."""
    rng = np.random.default_rng(341)
    order = _order_result(rng.normal(size=(4, 2, 3, 3)))
    with pytest.raises(ValidationError, match="M = 2"):
        centred_orientational_fluctuation(order, n_segments=10)


@pytest.mark.parametrize("replicas", [4, 8, 16])
def test_paired_and_welch_tests_keep_their_level_under_exponential_mode_noise(replicas):
    """One frame of the lowest shell is a mean of 3 exponentials (design section 3.2).

    Differences of two such skewed values are symmetric, so neither test may
    exceed alpha = erfc(3 / sqrt 2), within 5 binomial standard errors over
    10^6 trials, nor be so conservative that power is lost.
    """
    alpha = math.erfc(DETECTION_Z / math.sqrt(2.0))
    rng = np.random.default_rng(100 + replicas)
    trials = 1_000_000
    a = rng.gamma(3.0, 1.0 / 3.0, (trials, replicas))
    b = rng.gamma(3.0, 1.0 / 3.0, (trials, replicas))
    paired = paired_estimate(a, b)
    paired_rate = np.mean(
        np.abs(paired.value) > critical_value(replicas) * paired.error
    )
    root = math.sqrt(replicas)
    welch = detection_threshold(
        [Estimate(b.mean(axis=1), b.std(axis=1, ddof=1) / root)] * 2,
        [0.0, 1.0],
        reference=Estimate(a.mean(axis=1), a.std(axis=1, ddof=1) / root),
        replicas=replicas,
        reference_replicas=replicas,
    )
    welch_rate = float(np.mean(welch.detected[1]))
    limit = alpha + 5.0 * math.sqrt(alpha / trials)
    assert paired_rate < limit and welch_rate < limit
    assert paired_rate > 0.5 * alpha and welch_rate > 0.4 * alpha


def _without_samples():
    order = _order_result(np.zeros((1, 2, 3, 3)))
    return TimeResolvedResult(
        kind=order.kind,
        times=order.times,
        mean=order.mean,
        standard_deviation=order.standard_deviation,
        standard_error=order.standard_error,
        replica_count=order.replica_count,
        coordinates=order.coordinates,
        metadata={},
    )


@pytest.mark.parametrize(
    ("make", "n_segments", "match"),
    [
        (lambda: "not a result", 10, "TimeResolvedResult"),
        (_without_samples, 10, "retain_samples"),
        (lambda: _order_result(np.zeros((1, 2, 3, 3)), kind="window"), 10, "frame"),
        (lambda: _order_result(np.zeros((1, 2, 3))), 10, r"\(3, 3\)"),
        (lambda: _order_result(np.zeros((1, 1, 3, 3))), 10, "at least 2 replicas"),
        (lambda: _order_result(np.zeros((1, 2, 3, 3))), 10, "at least 3 replicas"),
        (lambda: _order_result(np.full((1, 2, 3, 3), np.nan)), 10, "finite"),
        (lambda: _order_result(np.zeros((1, 2, 3, 3))), 0, "n_segments"),
        (lambda: _order_result(np.zeros((1, 2, 3, 3))), True, "n_segments"),
        (lambda: _order_result(np.zeros((1, 2, 3, 3))), 2.5, "n_segments"),
    ],
)
def test_centred_fluctuation_refuses_bad_input(make, n_segments, match):
    order = make()
    with pytest.raises(ValidationError, match=match):
        centred_orientational_fluctuation(order, n_segments=n_segments)


# ----- onset_amplitude: lambda* from the detections of ascending levels -----


def _onset_by_loop(levels, detected):
    """lambda* of one slice from scratch: the start of the detected tail."""
    if detected[0]:
        return math.nan
    star = math.inf
    for k in range(len(levels) - 1, 0, -1):
        if not detected[k]:
            break
        star = levels[k]
    return star


def test_onset_amplitude_reads_the_start_of_the_detected_tail():
    detected = [[False, False, True], [False, True, True], [True, False, True]]
    star = onset_amplitude([0.0, 0.1, 0.2], detected)
    assert star[0] == 0.2  # 0.2 alone detected
    assert star[1] == math.inf  # 0.1 detected, the largest level not
    assert math.isnan(star[2])  # the control fired


@given(
    st.integers(2, 6).flatmap(
        lambda n: st.tuples(
            st.just(n), hnp.arrays(np.bool_, st.tuples(st.just(n), st.integers(1, 5)))
        )
    )
)
@example((3, np.array([[True], [True], [True]])))
def test_onset_amplitude_matches_a_loop_over_levels(case):
    n, detected = case
    levels = np.concatenate([[0.0], np.cumsum(np.full(n - 1, 0.25))])
    star = onset_amplitude(levels, detected)
    assert star.shape == detected.shape[1:]
    for s in range(detected.shape[1]):
        expected = _onset_by_loop(levels, detected[:, s])
        assert star[s] == expected or (math.isnan(star[s]) and math.isnan(expected))
    assert np.array_equal(np.isnan(star), detected[0])
    tested = np.isin(star, levels[1:]) | np.isinf(star) | np.isnan(star)
    assert np.all(tested)


@pytest.mark.parametrize(
    ("amplitudes", "detected", "match"),
    [
        ([0.1, 0.2], [[False], [True]], "start at 0"),
        ([0.0, 0.2, 0.1], [[False], [True], [True]], "ascending"),
        ([0.0, 0.0], [[False], [True]], "ascending"),
        ([[0.0, 0.1]], [[False], [True]], "1-D"),
        ([0.0, np.inf], [[False], [True]], "finite"),
        ([0.0], [[False]], "a level above 0"),
        ([0.0, 0.1], [[False], [True], [True]], "3 rows"),
        ([0.0, 0.1], [[0], [1]], "booleans"),
        (["0", "0.1"], [[False], [True]], "real numbers"),
    ],
)
def test_onset_amplitude_refuses_bad_input(amplitudes, detected, match):
    with pytest.raises(ValidationError, match=match):
        onset_amplitude(amplitudes, detected)
