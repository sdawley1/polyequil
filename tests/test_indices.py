from decimal import Decimal, localcontext

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.indices import (
    Estimate,
    density_index,
    estimate_from,
    normalized_msid,
    orientational_index,
    wlc_normalized_msid,
)
from polyequil.observables import msid
from tests import observable_fixtures as fx
from tests.conftest import chain_frame, frc_msid, per_chain_msid
from tests.strategies import contours, not_real_numbers, small_contours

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
