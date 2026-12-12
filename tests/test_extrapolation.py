import dataclasses
import functools
import pickle

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from polyequil.conventions import SMALL_K_SENSITIVITY
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.indices import Estimate
from polyequil.observables.extrapolation import (
    SmallKSensitivity,
    fit_small_k,
    small_k_limit,
    small_k_scan,
    small_k_sensitivity,
)
from polyequil.observables.structure import (
    orientational_structure_factor,
    structure_factor,
)
from polyequil.observables.window import window_mean
from polyequil.power_analysis.estimate import critical_value
from polyequil.reciprocal import reciprocal_shells
from polyequil.results import ObservableResult, SeparableAxes
from polyequil.trajectory import Trajectory
from tests import observable_fixtures as fx
from tests.conftest import chain_frame, time_resolved
from tests.strategies import sensitivity_samples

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
    """Equal to round-off, not bit for bit: the two evaluate at different k_max."""
    result = _scan(frame_observable=structure_factor)
    for row, k_fit in zip(result.values, K_FITS, strict=True):
        single = small_k_limit(CONFIG, frame_observable=structure_factor, k_fit=k_fit)
        np.testing.assert_allclose(row, single.values, rtol=1e-10)


def test_regression_D202_scan_row_on_a_shell_is_the_single_fit():
    """D-202: with k_fit on an axis shell, the single fit lost three of its modes."""
    config = chain_frame(0, box_length=36.84)
    k_fit = 5 * (2 * np.pi / 36.84)
    single = small_k_limit(config, frame_observable=structure_factor, k_fit=k_fit)
    scan = small_k_scan(
        config, frame_observable=structure_factor, k_fits=[k_fit, 1.3 * k_fit]
    )
    np.testing.assert_allclose(scan.values[0], single.values, rtol=1e-10)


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


# ----- small_k_sensitivity -----

HAND_S0 = np.array([[[1.0, 1.5, 2.5], [2.0, 2.5, 3.0], [3.0, 3.5, 5.0]]])


def _scan_result(s0, k_fits=None, slopes=None):
    """A frame result of small_k_scan values: S0 samples (T, M, K)."""
    s0 = np.asarray(s0, dtype=np.float64)
    k_fits = np.linspace(0.7, 1.5, s0.shape[2]) if k_fits is None else k_fits
    slopes = np.full(s0.shape, 1.3) if slopes is None else slopes
    axes = SeparableAxes((("k_fit", k_fits), ("parameter", np.arange(2.0))))
    samples = np.stack([s0, slopes], axis=-1)
    return time_resolved(samples, np.arange(float(s0.shape[0])), coordinates=axes)


def test_sensitivity_hand_case():
    got = small_k_sensitivity(_scan_result(HAND_S0))
    root3 = np.sqrt(3.0)
    np.testing.assert_allclose(got.s0.value, [[2.0, 2.5, 3.5]], rtol=1e-12)
    np.testing.assert_allclose(
        got.s0.error, [[1 / root3, 1 / root3, 0.7637626158259734]], rtol=1e-12
    )
    np.testing.assert_allclose(got.shift.value, [[0.0, 0.5, 1.5]], rtol=1e-12)
    np.testing.assert_allclose(
        got.shift.error, [[0.0, 0.0, 0.28867513459481287]], rtol=1e-12, atol=1e-15
    )
    assert got.critical_value == critical_value(3)
    np.testing.assert_allclose(got.critical_value, 19.2067, rtol=1e-4)
    assert got.significant.tolist() == [[False, True, False]]
    np.testing.assert_allclose(got.spread, [1.5], rtol=1e-12)
    assert (got.reference, got.replica_count) == (0, 3)
    assert got.convention == SMALL_K_SENSITIVITY
    np.testing.assert_array_equal(got.k_fit, [0.7, 1.1, 1.5])
    np.testing.assert_allclose(
        got.detectable_shift, critical_value(3) * got.shift.error, rtol=1e-15
    )
    assert got.detectable_shift.shape == (1, 3)
    other = small_k_sensitivity(_scan_result(HAND_S0), reference=2)
    np.testing.assert_allclose(other.shift.value, [[-1.5, -1.0, 0.0]], rtol=1e-12)


def _noisy_scans(quartic):
    """M = 16 replicas of small_k_scan on quadratic_shells with T6 noise."""
    rows = [
        _scan(rng=np.random.default_rng(r), quartic=quartic).values for r in range(16)
    ]
    samples = np.array(rows)[None]  # (1, 16, K, 2)
    axes = SeparableAxes((("k_fit", K_FITS), ("parameter", np.arange(2.0))))
    return time_resolved(samples, np.array([0.0]), coordinates=axes)


def test_sensitivity_flags_a_quartic_term_and_nothing_without_it():
    """T6 noise, M = 16: the threshold t_c(16) = 3.586 comes from the sample size."""
    clean = small_k_sensitivity(_noisy_scans(0.0))
    assert not clean.significant.any()
    biased = small_k_sensitivity(_noisy_scans(5.0))
    assert biased.significant[0, -1]
    assert biased.shift.value[0, -1] < 0


def test_sensitivity_through_the_ensemble(ex_files):
    result = TrajectoryEnsemble(ex_files).evaluate(
        small_k_scan,
        times=[1000.0, 5000.0],
        frame_observable=structure_factor,
        k_fits=[0.7, 1.0, 1.5],
        retain_samples=True,
    )
    got = small_k_sensitivity(result)
    assert got.s0.value.shape == got.shift.value.shape == (2, 3)
    assert got.spread.shape == (2,) and got.replica_count == 3
    s0 = result.samples[..., 0]
    np.testing.assert_allclose(got.s0.value, s0.mean(axis=1), rtol=1e-12)
    np.testing.assert_allclose(
        got.s0.error, s0.std(axis=1, ddof=1) / np.sqrt(3), rtol=1e-12
    )


@given(sensitivity_samples(), st.sampled_from([0.5, 2.0, 4.0, 1024.0]))
@example((HAND_S0, 0), 2.0)
def test_sensitivity_properties(case, constant):
    s0, reference = case
    got = small_k_sensitivity(_scan_result(s0), reference=reference)
    assert np.all(got.shift.value[:, reference] == 0.0)
    assert np.all(got.shift.error[:, reference] == 0.0)
    assert not got.significant[:, reference].any()
    scale = 1.0 + np.abs(s0).max() + constant
    moved = s0.copy()
    moved[:, 0, :] += constant
    shifted = small_k_sensitivity(_scan_result(moved), reference=reference)
    np.testing.assert_allclose(
        shifted.shift.value, got.shift.value, rtol=1e-9, atol=1e-9 * scale
    )
    other = (reference + 1) % s0.shape[2]
    swapped = small_k_sensitivity(_scan_result(s0), reference=other)
    assert np.array_equal(swapped.shift.value[:, reference], -got.shift.value[:, other])
    assert np.array_equal(swapped.shift.error[:, reference], got.shift.error[:, other])
    permuted = small_k_sensitivity(_scan_result(s0[:, ::-1]), reference=reference)
    for name in ("s0", "shift"):
        mine, theirs = getattr(got, name), getattr(permuted, name)
        np.testing.assert_allclose(
            theirs.value, mine.value, rtol=1e-9, atol=1e-9 * scale
        )
        np.testing.assert_allclose(
            theirs.error, mine.error, rtol=1e-9, atol=1e-9 * scale
        )


def _limit_result():
    samples = np.ones((1, 3, 2))
    axes = SeparableAxes((("parameter", np.arange(2.0)),))
    return time_resolved(samples, np.array([0.0]), coordinates=axes)


def _without_samples():
    result = _scan_result(HAND_S0)
    return dataclasses.replace(result, samples=None)


def _with_nan():
    s0 = HAND_S0.copy()
    s0[0, 1, 2] = np.nan
    return _scan_result(s0)


@pytest.mark.parametrize(
    ("result", "reference", "match"),
    [
        (HAND_S0, 0, "TimeResolvedResult"),
        (_without_samples(), 0, "retain_samples"),
        (_scan_result(HAND_S0[:, :1]), 0, "at least two replicas"),
        (_limit_result(), 0, "k_fit"),
        (_scan_result(HAND_S0), 3, "reference"),
        (_scan_result(HAND_S0), True, "reference"),
        (_with_nan(), 0, r"nan at .* index \[0, 1, 2, 0\]"),
    ],
)
def test_sensitivity_refuses_bad_input(result, reference, match):
    with pytest.raises(ValidationError, match=match):
        small_k_sensitivity(result, reference=reference)


def test_sensitivity_type_checks_compares_and_pickles():
    got = small_k_sensitivity(_scan_result(HAND_S0))
    fields = {name: getattr(got, name) for name in SmallKSensitivity.__slots__}
    with pytest.raises(ValidationError, match="spread"):
        SmallKSensitivity(**{**fields, "spread": np.zeros(2)})
    with pytest.raises(ValidationError, match="significant"):
        SmallKSensitivity(**{**fields, "significant": np.zeros((1, 2), bool)})
    with pytest.raises(ValidationError, match="shift"):
        SmallKSensitivity(**{**fields, "shift": Estimate(np.zeros((2, 3)), 0.0)})
    with pytest.raises(ValidationError, match="reference"):
        SmallKSensitivity(**{**fields, "reference": 3})
    assert got == small_k_sensitivity(_scan_result(HAND_S0))
    assert got != small_k_sensitivity(_scan_result(HAND_S0), reference=1)
    back = pickle.loads(pickle.dumps(got))
    assert back == got and not back.spread.flags.writeable
    assert not back.significant.flags.writeable


def test_scan_evaluates_the_observable_once_at_the_largest_k_fit():
    calls = []

    def counted(config, *, threads=1, k_max):
        calls.append(k_max)
        return structure_factor(config, threads=threads, k_max=k_max)

    small_k_scan(CONFIG, frame_observable=counted, k_fits=K_FITS)
    assert calls == [K_FITS[-1]]
