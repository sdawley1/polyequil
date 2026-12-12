import functools

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.observables.extrapolation import (
    fit_small_k,
    small_k_limit,
    small_k_scan,
)
from polyequil.observables.structure import (
    orientational_structure_factor,
    structure_factor,
)
from polyequil.observables.window import window_mean
from polyequil.reciprocal import reciprocal_shells
from polyequil.results import ObservableResult
from polyequil.trajectory import Trajectory
from tests import observable_fixtures as fx
from tests.conftest import chain_frame

CONFIG = chain_frame(0, box_length=20.0)
K_FIT = 1.2  # L = 20 -> k_min = 0.314: about a dozen shells


def test_noiseless_quadratic_is_recovered_exactly():
    result = small_k_limit(
        CONFIG, frame_observable=fx.quadratic_shells, k_fit=K_FIT, s0=0.27, a=1.3
    )
    np.testing.assert_allclose(result.values, [0.27, 1.3], rtol=1e-12)
    assert result.convention["k_fit"] == K_FIT
    assert result.convention["fit_shells"][-1] <= K_FIT


def test_intervals_have_nominal_coverage():
    """T6: per-mode exponential noise, M = 16 replicas, 2 s.e. intervals."""
    rng = np.random.default_rng(2026)
    noisy = functools.partial(fx.quadratic_shells, rng=rng)
    trials, replicas, hits = 400, 16, 0
    for _ in range(trials):
        s0 = np.array(
            [
                small_k_limit(
                    CONFIG, frame_observable=noisy, k_fit=K_FIT, s0=0.27, a=1.3
                ).values[0]
                for _ in range(replicas)
            ]
        )
        error = s0.std(ddof=1) / np.sqrt(replicas)
        hits += abs(s0.mean() - 0.27) < 2 * error
    # Student t with 15 dof: P(|t| < 2) = 0.936; binomial sd over 400 trials = 0.012
    assert 0.90 < hits / trials < 0.97


shell_values = hnp.arrays(
    np.float64, st.tuples(st.integers(2, 8), st.just(6)), elements=st.floats(0.0, 10.0)
)


@given(shell_values)
def test_fit_is_linear_so_the_mean_of_fits_is_the_fit_of_the_mean(values):
    k = np.linspace(0.3, 1.2, 6)
    counts = np.array([3, 6, 4, 12, 3, 12])
    fits = np.array([fit_small_k(k, row, counts, k_fit=1.2) for row in values])
    np.testing.assert_allclose(
        fits.mean(0), fit_small_k(k, values.mean(0), counts, k_fit=1.2), atol=1e-10
    )


def test_orientational_fit_excludes_the_direct_k0_value():
    result = small_k_limit(
        CONFIG, frame_observable=orientational_structure_factor, k_fit=K_FIT
    )
    assert result.convention["fit_shells"][0] > 0.0
    direct = orientational_structure_factor(CONFIG, k_max=0.0).values[0]
    assert np.isfinite(result.values[0]) and np.isfinite(direct)


def test_windows_are_averaged_before_fitting(ex_files):
    data = Trajectory(ex_files[0]).window(1000.0, 1100.0).load()
    got = small_k_limit(data, frame_observable=structure_factor, k_fit=1.5)
    averaged = window_mean(data, frame_observable=structure_factor, k_max=1.5)
    k = averaged.coordinates.axes[0][1]
    expected = fit_small_k(
        k, averaged.values, averaged.auxiliary["shell_counts"], k_fit=1.5
    )
    np.testing.assert_allclose(got.values, expected, rtol=1e-14)


def test_ensemble_s0_on_reference_data(ex_files):
    result = TrajectoryEnsemble(ex_files).evaluate(
        small_k_limit, times=[5000.0], frame_observable=structure_factor, k_fit=1.5
    )
    assert result.mean.shape == (1, 2) and result.has_uncertainty


def test_invalid_requests_raise():
    with pytest.raises(ValidationError, match="two shells"):
        small_k_limit(
            CONFIG, frame_observable=fx.quadratic_shells, k_fit=0.35, s0=1.0, a=0.0
        )
    with pytest.raises(ValidationError, match="k_max"):
        small_k_limit(CONFIG, frame_observable=structure_factor, k_fit=1.0, k_max=2.0)
    with pytest.raises(ValidationError, match="k_fit"):
        small_k_limit(CONFIG, frame_observable=structure_factor, k_fit=-1.0)
    shells = reciprocal_shells(CONFIG.box, 1.0, include_zero=False)
    with pytest.raises(ValidationError, match="shape"):
        fit_small_k(shells.shell_k, np.ones(3), shells.shell_counts, k_fit=1.0)


def _scalar(config, *, threads=1, k_max):
    return ObservableResult(np.asarray(1.0))


def _k_axis_without_counts(config, *, threads=1, k_max):
    return ObservableResult(np.ones(2), fx.axes(k=[0.5, 1.0]))


@pytest.mark.parametrize(
    ("item", "observable", "k_fit", "match"),
    [
        (object(), structure_factor, 1.0, "cannot fit"),
        (CONFIG, structure_factor, float("nan"), "k_fit"),
        (CONFIG, _scalar, 1.0, "single k axis"),
        (CONFIG, _k_axis_without_counts, 1.0, "shell_counts"),
    ],
)
def test_documented_errors_are_raised(item, observable, k_fit, match):
    """Every condition in the small_k_limit Raises section (D-003) is real."""
    with pytest.raises(ValidationError, match=match):
        small_k_limit(item, frame_observable=observable, k_fit=k_fit)


def test_non_positive_shell_counts_raise():
    shells = reciprocal_shells(CONFIG.box, 1.0, include_zero=False)
    counts = np.array(shells.shell_counts)
    counts[0] = 0
    with pytest.raises(ValidationError, match="positive"):
        fit_small_k(shells.shell_k, np.ones(counts.size), counts, k_fit=1.0)


# ----- D-200: NumPy scalar k_fit -----


def test_regression_D200_numpy_scalar_k_fit_is_accepted():
    """D-200: a NumPy integer or float32 k_fit was refused as not positive."""

    def fit(k_fit):
        return small_k_limit(
            CONFIG, frame_observable=fx.quadratic_shells, k_fit=k_fit, s0=0.27, a=1.3
        )

    assert fit(np.int64(1)) == fit(1.0)
    assert fit(np.float32(1.5)) == fit(1.5)
    repro = small_k_limit(CONFIG, frame_observable=structure_factor, k_fit=np.int64(2))
    assert repro == small_k_limit(CONFIG, frame_observable=structure_factor, k_fit=2.0)
    shells = reciprocal_shells(CONFIG.box, 2.0, include_zero=False)
    values = 0.27 + 1.3 * shells.shell_k**2
    np.testing.assert_array_equal(
        fit_small_k(shells.shell_k, values, shells.shell_counts, k_fit=np.int64(2)),
        fit_small_k(shells.shell_k, values, shells.shell_counts, k_fit=2.0),
    )
    for flag in (True, np.True_):
        with pytest.raises(ValidationError, match="k_fit"):
            fit(flag)


@given(
    st.sampled_from([int, float, np.int32, np.int64, np.float32, np.float64]),
    st.sampled_from([1, 2]),
)
@example(np.int64, 2)
def test_k_fit_of_any_real_scalar_type_gives_the_float_result(kind, value):
    """D-200: the type of a valid k_fit does not change the fit."""

    def fit(k_fit):
        return small_k_limit(
            CONFIG, frame_observable=fx.quadratic_shells, k_fit=k_fit, s0=0.27, a=1.3
        )

    assert fit(kind(value)) == fit(float(value))


# ----- small_k_scan -----

K_FITS = [0.7, 1.0, 1.2, 1.5]


def _scan(item=CONFIG, k_fits=K_FITS, **parameters):
    parameters = {"frame_observable": fx.quadratic_shells, **parameters}
    if parameters["frame_observable"] is fx.quadratic_shells:
        parameters = {"s0": 0.27, "a": 1.3, **parameters}
    return small_k_scan(item, k_fits=k_fits, **parameters)


def test_scan_of_a_noiseless_quadratic_recovers_it_at_every_k_fit():
    result = _scan()
    assert result.values.shape == (4, 2)
    np.testing.assert_allclose(result.values, np.tile([0.27, 1.3], (4, 1)), rtol=1e-10)
    assert result.coordinates.names() == ("k_fit", "parameter")
    np.testing.assert_array_equal(result.coordinates.axes[0][1], K_FITS)
    assert result.convention["fit_shell_counts"].tolist() == [4, 9, 13, 20]
    assert result.convention["quantity"] == "small-k limit scan"


def test_each_scan_row_is_the_single_fit_at_that_k_fit():
    """Finding 6 of the plan: equal to round-off, not bit for bit."""
    result = _scan(frame_observable=structure_factor)
    for row, k_fit in zip(result.values, K_FITS, strict=True):
        single = small_k_limit(CONFIG, frame_observable=structure_factor, k_fit=k_fit)
        np.testing.assert_allclose(row, single.values, rtol=1e-10)


def test_each_scan_row_of_a_window_is_the_single_fit(ex_files):
    data = Trajectory(ex_files[0]).window(1000.0, 1100.0).load()
    assert data.n_frames >= 2
    result = _scan(data, [0.7, 1.0, 1.5], frame_observable=structure_factor)
    for row, k_fit in zip(result.values, [0.7, 1.0, 1.5], strict=True):
        single = small_k_limit(data, frame_observable=structure_factor, k_fit=k_fit)
        np.testing.assert_allclose(row, single.values, rtol=1e-10)


def test_scan_with_a_quartic_term_matches_numpy_polyfit():
    """Independent reference: NumPy's weighted polyfit in k^2, shell by shell."""
    result = _scan(quartic=0.5)
    shells = reciprocal_shells(CONFIG.box, K_FITS[-1], include_zero=False)
    k, counts = shells.shell_k, shells.shell_counts
    s = 0.27 + 1.3 * k**2 + 0.5 * k**4
    for row, k_fit in zip(result.values, K_FITS, strict=True):
        inside = k <= k_fit * (1 + 1e-12)
        c0, c1 = np.polynomial.polynomial.polyfit(
            k[inside] ** 2, s[inside], 1, w=np.sqrt(counts[inside])
        )
        np.testing.assert_allclose(row, [c0, c1], rtol=1e-9)
    # a positive k^4 term pulls the intercept down as the range grows
    assert np.all(np.diff(result.values[:, 0]) < 0)


@given(
    st.floats(0.01, 10.0),
    st.floats(-2.0, 2.0),
    st.lists(st.sampled_from(K_FITS), min_size=2, max_size=4, unique=True),
)
@example(0.27, 1.3, [0.7, 1.5])
def test_scan_recovers_any_noiseless_quadratic(s0, a, k_fits):
    k_fits = sorted(k_fits)
    result = _scan(k_fits=k_fits, s0=s0, a=a)
    expected = np.tile([s0, a], (len(k_fits), 1))
    np.testing.assert_allclose(result.values, expected, rtol=1e-8, atol=1e-8 * s0)


@pytest.mark.parametrize(
    ("k_fits", "match"),
    [
        ("1.0", "sequence"),
        (1.0, "sequence"),
        ([1.0], "at least two"),
        ([1.0, 1.0], "strictly increasing"),
        ([1.2, 1.0], r"1\.2.*1\.0"),
        ([1.0, float("nan")], "k_fit"),
        ([True, 1.0], "k_fit"),
        ([1.0, 1.0001], "same 9 shells"),
        ([0.35, 1.0], "0.35"),
        ([[0.7, 1.0]], "1-D"),
    ],
)
def test_scan_refuses_bad_k_fits(k_fits, match):
    with pytest.raises(ValidationError, match=match):
        _scan(k_fits=k_fits)


def test_scan_refuses_k_fit_and_k_max_and_non_frames():
    with pytest.raises(ValidationError, match="pass k_fits, not k_fit"):
        _scan(k_fit=1.0)
    with pytest.raises(ValidationError, match="k_max"):
        _scan(k_max=2.0)
    with pytest.raises(ValidationError, match="cannot fit"):
        _scan(object())
