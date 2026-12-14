import dataclasses
import math
import pickle

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy.optimize import brentq

from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import (
    CHAIN_RELAXATION_TIME,
    CROSSING_TIME,
    END_TO_END_RELAXATION_LEVEL,
    END_TO_END_RELAXATION_TIME,
    RELAXATION_TIME_SCALING,
    ROUSE_TIME_EXPONENT,
)
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.indices import Estimate
from polyequil.io.hdf5 import TrajectoryWriter
from polyequil.observables import (
    end_to_end_autocorrelation,
    msd,
    radius_of_gyration,
    window_mean,
)
from polyequil.observables.chain import RADIUS_OF_GYRATION_QUANTITY
from polyequil.observables.dynamics import END_TO_END_QUANTITY, MSD_QUANTITY
from polyequil.observables.relaxation import (
    BEFORE_FIRST_LAG,
    CROSSED,
    NOT_REACHED,
    ROUSE_END_TO_END,
    STATUSES,
    CrossingTime,
    ScalingExponent,
    chain_relaxation_time,
    crossing_time,
    end_to_end_relaxation_time,
    relaxation_time_scaling,
    rouse_end_to_end_autocorrelation,
)
from polyequil.results import SeparableAxes
from polyequil.topology import linear_chains
from tests.conftest import discrete_rouse, time_resolved
from tests.strategies import crossing_cases, power_law_cases, scaling_cases

LEVEL = END_TO_END_RELAXATION_LEVEL
# H1: two replicas crossing 3 by hand; O1: diffusion with an exact crossing.
H1_LAGS = np.array([0.0, 1.0, 2.0, 4.0])
H1_CURVES = np.array([[0.0, 1.0, 2.0, 4.0], [0.0, 2.0, 4.0, 8.0]])
# O1: per-replica diffusion, g3_r = 6 D_r t, crossing the level R_r.
O1_LAGS = np.geomspace(0.5, 500.0, 12)
O1_D = np.array([0.010, 0.013, 0.008, 0.011, 0.009])
O1_LEVEL = np.array([9.0, 8.5, 9.5, 9.2, 8.8])
O1_CURVES = 6.0 * O1_D[:, None] * O1_LAGS


# ============================================================
# conventions
# ============================================================


def test_end_to_end_level_is_one_over_e():
    assert math.exp(-1.0) == END_TO_END_RELAXATION_LEVEL


# ============================================================
# crossing_time: exact hand cases
# ============================================================


def test_two_replicas_linear():
    got = crossing_time(H1_LAGS, H1_CURVES, 3.0, direction="rising")
    np.testing.assert_allclose(got.per_replica, [3.0, 1.5], rtol=1e-12)
    assert got.status.tolist() == [CROSSED, CROSSED]
    np.testing.assert_array_equal(got.lower, [2.0, 1.0])
    np.testing.assert_array_equal(got.upper, [4.0, 2.0])
    assert got.crossing_count.tolist() == [1, 1]
    np.testing.assert_allclose(got.tau.value, 2.25, rtol=1e-12)
    np.testing.assert_allclose(got.tau.error, 0.75, rtol=1e-12)
    assert got.tau.value.shape == ()
    assert got.convention == CROSSING_TIME
    assert (got.direction, got.interpolation) == ("rising", "linear")
    np.testing.assert_array_equal(got.level, [3.0, 3.0])
    assert got.resolved.tolist() == [True, True]


@pytest.mark.parametrize(
    ("interpolation", "expected"), [("log-log", 9.0), ("linear", 10.0)]
)
def test_square_root(interpolation, expected):
    got = crossing_time(
        [1.0, 4.0, 16.0],
        [1.0, 2.0, 4.0],
        3.0,
        direction="rising",
        interpolation=interpolation,
    )
    np.testing.assert_allclose(got.per_replica, [expected], rtol=1e-12)
    assert (got.lower[0], got.upper[0]) == (4.0, 16.0)


@pytest.mark.parametrize(
    ("interpolation", "expected", "rtol"),
    [("log-linear", 2.0, 1e-12), ("linear", 2.244918662403709, 1e-9)],
)
def test_one_exponential(interpolation, expected, rtol):
    lags = np.array([0.0, 1.0, 3.0])
    got = crossing_time(
        lags,
        np.exp(-lags / 2.0),
        LEVEL,
        direction="falling",
        interpolation=interpolation,
    )
    np.testing.assert_allclose(got.per_replica, [expected], rtol=rtol)
    assert (got.lower[0], got.upper[0]) == (1.0, 3.0)


def test_not_reached_is_a_lower_bound():
    got = crossing_time([1.0, 2.0], [0.1, 0.2], 1.0, direction="rising")
    assert got.status.tolist() == [NOT_REACHED]
    assert np.isnan(got.per_replica[0])
    assert (got.lower[0], got.upper[0]) == (2.0, math.inf)
    assert got.tau is None
    assert got.lower_bound == 2.0 and got.upper_bound == math.inf
    assert got.crossing_count.tolist() == [0]


def test_before_the_first_lag_is_an_upper_bound():
    got = crossing_time([1.0, 2.0], [5.0, 6.0], 1.0, direction="rising")
    assert got.status.tolist() == [BEFORE_FIRST_LAG]
    assert np.isnan(got.per_replica[0])
    assert (got.lower[0], got.upper[0]) == (0.0, 1.0)
    assert got.tau is None


def test_exact_hit_gives_the_lag():
    got = crossing_time([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], 1.0, direction="rising")
    assert got.per_replica[0] == 1.0
    assert (got.lower[0], got.upper[0]) == (0.0, 1.0)


def test_recrossing_reports_the_first():
    got = crossing_time(
        [0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 0.5, 3.0], 1.0, direction="rising"
    )
    np.testing.assert_allclose(got.per_replica, [0.5], rtol=1e-12)
    assert got.crossing_count.tolist() == [3]


def test_one_replica_short_gives_bounds_only():
    curves = np.vstack([H1_CURVES, [0.0, 0.1, 0.2, 0.3]])
    got = crossing_time(H1_LAGS, curves, 3.0, direction="rising")
    assert got.status.tolist() == [CROSSED, CROSSED, NOT_REACHED]
    assert got.tau is None
    assert got.lower_bound == (3.0 + 1.5 + 4.0) / 3
    assert got.upper_bound == math.inf


def test_one_replica_has_no_error_bar():
    got = crossing_time(H1_LAGS, H1_CURVES[0], 3.0, direction="rising")
    np.testing.assert_allclose(got.per_replica, [3.0], rtol=1e-12)
    assert got.tau is None
    assert got.lower_bound == got.upper_bound == got.per_replica[0]


def test_huge_values_do_not_overflow():
    got = crossing_time([1.0, 3.0], [-1e308, 1e308], 0.0, direction="rising")
    np.testing.assert_allclose(got.per_replica, [2.0], rtol=1e-12)


@pytest.mark.parametrize("value", [1.0, 1e300])
def test_adjacent_doubles_cross_at_the_upper_lag(value):
    """With 1e300 the two logs coincide: the zero-denominator branch."""
    curve = [value, np.nextafter(value, 2 * value)]
    got = crossing_time(
        [1.0, 2.0], curve, curve[1], direction="rising", interpolation="log-log"
    )
    assert got.status.tolist() == [CROSSED]
    assert got.per_replica[0] == 2.0


# ============================================================
# crossing_time: analytic oracles
# ============================================================


@pytest.mark.parametrize("interpolation", ["linear", "log-log"])
def test_diffusion_per_replica_with_an_exact_error_bar(interpolation):
    got = crossing_time(
        O1_LAGS,
        O1_CURVES,
        O1_LEVEL,
        direction="rising",
        interpolation=interpolation,
    )
    exact = O1_LEVEL / (6.0 * O1_D)
    np.testing.assert_allclose(got.per_replica, exact, rtol=1e-12)
    np.testing.assert_allclose(got.tau.value, exact.mean(), rtol=1e-12)
    np.testing.assert_allclose(
        got.tau.error, exact.std(ddof=1) / np.sqrt(5), rtol=1e-12
    )


@given(power_law_cases())
@example((np.array([1.0, 4.0, 16.0]), 1.0, 0.5, 2.0))  # level on the grid
def test_log_log_is_exact_for_a_power_law(case):
    lags, amplitude, alpha, level = case
    got = crossing_time(
        lags,
        amplitude * lags**alpha,
        level,
        direction="rising",
        interpolation="log-log",
    )
    assert got.status.tolist() == [CROSSED]
    np.testing.assert_allclose(
        got.per_replica, [(level / amplitude) ** (1 / alpha)], rtol=1e-9
    )


def _first_past(y, level, sign):
    """Index of the first point at or past the level, or None (a plain loop)."""
    for j, value in enumerate(y):
        if (value >= level) if sign > 0 else (value <= level):
            return j
    return None


@given(crossing_cases())
@example(
    (np.array([0.0, 1.0, 2.0, 3.0]), np.array([[0.0, 2.0, 0.5, 3.0]]), [1.0], "rising")
)
@example((np.array([1.0, 3.0]), np.array([[-1e308, 1e308]]), [0.0], "rising"))
def test_statuses_and_brackets_follow_the_data(case):
    lags, curves, level, direction = case
    got = crossing_time(lags, curves, level, direction=direction)
    sign = 1 if direction == "rising" else -1
    for r, y in enumerate(curves):
        assert got.status[r] in STATUSES
        first = _first_past(y, level[r], sign)
        if first is None:
            assert got.status[r] == NOT_REACHED
            assert (got.lower[r], got.upper[r]) == (lags[-1], math.inf)
        elif first == 0:
            assert got.status[r] == BEFORE_FIRST_LAG
            assert (got.lower[r], got.upper[r]) == (0.0, lags[0])
        else:
            assert got.status[r] == CROSSED
            assert (got.lower[r], got.upper[r]) == (lags[first - 1], lags[first])
            assert got.lower[r] <= got.per_replica[r] <= got.upper[r]
    every = all(s == CROSSED for s in got.status)
    assert (got.tau is None) == (len(curves) < 2 or not every)


def _same_crossings(a, b, rtol=0.0):
    assert a.status.tolist() == b.status.tolist()
    assert a.crossing_count.tolist() == b.crossing_count.tolist()
    for name in ("per_replica", "lower", "upper"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=rtol)


@given(crossing_cases(), st.sampled_from([0.25, 0.5, 2.0, 4.0, 1024.0]))
@example(
    (np.array([0.0, 1.0, 2.0, 4.0]), H1_CURVES, np.array([3.0, 3.0]), "rising"), 4.0
)
def test_invariances(case, factor):
    lags, curves, level, direction = case
    got = crossing_time(lags, curves, level, direction=direction)
    stretched = crossing_time(lags * factor, curves, level, direction=direction)
    assert stretched.status.tolist() == got.status.tolist()
    for name in ("per_replica", "lower", "upper"):
        np.testing.assert_allclose(
            getattr(stretched, name), getattr(got, name) * factor, rtol=1e-12
        )
    scaled = crossing_time(lags, curves * factor, level * factor, direction=direction)
    _same_crossings(scaled, got)
    other = "falling" if direction == "rising" else "rising"
    mirrored = crossing_time(lags, -curves, -level, direction=other)
    _same_crossings(mirrored, got)
    order = np.arange(len(curves))[::-1]
    permuted = crossing_time(lags, curves[order], level[order], direction=direction)
    np.testing.assert_array_equal(permuted.per_replica, got.per_replica[order])
    if got.tau is not None:
        np.testing.assert_allclose(permuted.tau.value, got.tau.value, rtol=1e-12)
        np.testing.assert_allclose(permuted.tau.error, got.tau.error, rtol=1e-12)


@given(
    st.floats(0.5, 50.0),
    st.floats(1.1, 3.0),
    st.floats(0.0, 0.99, allow_subnormal=False),
)
@example(2.0, 2.0, 0.5)
def test_log_linear_is_exact_for_one_exponential(tau0, ratio, offset):
    lags = np.concatenate([[0.0], tau0 * ratio ** (np.arange(-4.0, 5.0) + offset)])
    got = crossing_time(
        lags,
        np.exp(-lags / tau0),
        LEVEL,
        direction="falling",
        interpolation="log-linear",
    )
    assert got.status.tolist() == [CROSSED]
    np.testing.assert_allclose(got.per_replica, [tau0], rtol=1e-9)


@given(
    crossing_cases(),
    st.sampled_from(["lags", "curves", "level"]),
    st.integers(0, 63),
    st.sampled_from([math.nan, math.inf, -math.inf]),
)
@example(
    (H1_LAGS, H1_CURVES.copy(), np.array([3.0, 3.0]), "rising"), "curves", 1, math.nan
)
def test_a_non_finite_entry_is_refused(case, where, index, bad):
    lags, curves, level, direction = case
    arrays = {"lags": lags.copy(), "curves": curves.copy(), "level": level.copy()}
    flat = arrays[where].reshape(-1)
    flat[index % flat.size] = bad
    with pytest.raises(ValidationError, match="finite"):
        crossing_time(**arrays, direction=direction)


# ============================================================
# crossing_time: error contracts
# ============================================================


@pytest.mark.parametrize(
    ("lags", "curves", "level", "kwargs", "match"),
    [
        ([[0.0, 1.0]], [0.0, 1.0], 0.5, {}, "1-D"),
        ([0.0], [0.0], 0.5, {}, "at least 2"),
        ([-1.0, 1.0], [0.0, 1.0], 0.5, {}, "negative"),
        ([0.0, 1.0, 1.0], [0.0, 1.0, 2.0], 0.5, {}, "strictly increasing"),
        ([True, False], [0.0, 1.0], 0.5, {}, "lags"),
        (["0", "1"], [0.0, 1.0], 0.5, {}, "lags"),
        ([0.0, 1.0], np.zeros((1, 1, 2)), 0.5, {}, "curves"),
        ([0.0, 1.0], [0.0, 1.0, 2.0], 0.5, {}, "curves"),
        ([0.0, 1.0], np.zeros((0, 2)), 0.5, {}, "replica"),
        ([0.0, 1.0], np.zeros((2, 2)), [0.5, 0.5, 0.5], {}, "level"),
        ([0.0, 1.0], [0.0, 1.0], 0.5, {"direction": "up"}, "up"),
        ([0.0, 1.0], [0.0, 1.0], 0.5, {"interpolation": "cubic"}, "cubic"),
        ([0.0, 1.0], [0.0, 1.0], 0.5, {"interpolation": "log-log"}, "lag 0"),
        (
            [0.0, 1.0],
            [1.0, -0.2],
            LEVEL,
            {"direction": "falling", "interpolation": "log-linear"},
            r"-0\.2",
        ),
        (
            [0.0, 1.0],
            [1.0, -0.2],
            0.0,
            {"direction": "falling", "interpolation": "log-linear"},
            "level",
        ),
    ],
)
def test_crossing_time_refuses_bad_input(lags, curves, level, kwargs, match):
    kwargs = {"direction": "rising", **kwargs}
    with pytest.raises(ValidationError, match=match):
        crossing_time(lags, curves, level, **kwargs)


def _fields(result):
    return {name: getattr(result, name) for name in CrossingTime.__slots__}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"lower": [2.0]}, "lower"),
        ({"status": [CROSSED, "lost"]}, "status"),
        ({"status": [CROSSED, NOT_REACHED]}, "per_replica"),
        ({"per_replica": [3.0, 2.5]}, "bracket"),
        (
            {
                "tau": Estimate(np.asarray(2.0), np.asarray(0.5)),
                "status": [CROSSED, NOT_REACHED],
                "per_replica": [3.0, np.nan],
            },
            "tau",
        ),
        ({"direction": "up"}, "direction"),
        ({"interpolation": "cubic"}, "interpolation"),
        ({"convention": ""}, "convention"),
    ],
)
def test_crossing_time_type_checks_its_fields(change, match):
    fields = _fields(crossing_time(H1_LAGS, H1_CURVES, 3.0, direction="rising"))
    if change.get("status") == [CROSSED, NOT_REACHED] and "tau" not in change:
        fields["tau"] = None
    with pytest.raises(ValidationError, match=match):
        CrossingTime(**{**fields, **change})


def test_crossing_time_compares_and_pickles():
    got = crossing_time(H1_LAGS, H1_CURVES, 3.0, direction="rising")
    short = crossing_time([1.0, 2.0], [[0.1, 0.2], [0.1, 0.2]], 1.0, direction="rising")
    assert got == crossing_time(H1_LAGS, H1_CURVES, 3.0, direction="rising")
    assert short == crossing_time(
        [1.0, 2.0], [[0.1, 0.2], [0.1, 0.2]], 1.0, direction="rising"
    )
    assert got != short
    for result in (got, short):
        back = pickle.loads(pickle.dumps(result))
        assert back == result
        assert not back.per_replica.flags.writeable
        assert not back.status.flags.writeable


# ============================================================
# wrappers on the dynamics results
# ============================================================

FILES = ("rep0.h5", "rep1.h5", "rep2.h5", "rep3.h5", "rep4.h5")
G3 = {"quantity": MSD_QUANTITY, "kind": "g3", "units": "sigma^2"}
CEE = {"quantity": END_TO_END_QUANTITY, "units": "1"}
RG2 = {"quantity": RADIUS_OF_GYRATION_QUANTITY, "units": "sigma^2"}


def _window_result(samples, convention, lags=None, files=FILES, times=None):
    """A window TimeResolvedResult of samples (T, M, ...) as evaluate_windows
    returns it: on the lag axis when ``lags`` is given."""
    samples = np.asarray(samples, dtype=np.float64)
    count = samples.shape[0]
    times = (
        np.array([[0.0, 1000.0 * (t + 1)] for t in range(count)])
        if times is None
        else times
    )
    axes = None if lags is None else SeparableAxes((("lag", np.asarray(lags)),))
    metadata = {"convention": convention}
    if files is not None:
        metadata["replica_files"] = files[: samples.shape[1]]
    return time_resolved(
        samples, times, kind="window", coordinates=axes, metadata=metadata
    )


def _g3(curves=O1_CURVES, lags=O1_LAGS, **kwargs):
    return _window_result(np.asarray(curves)[None], G3, lags, **kwargs)


def _rg2(levels=O1_LEVEL, **kwargs):
    return _window_result(np.asarray(levels)[None], RG2, **kwargs)


def _same_but_convention(got, expected, convention):
    assert got.convention == convention
    assert got == dataclasses.replace(expected, convention=convention)


@pytest.mark.parametrize("as_", ["result", "array", "scalar"])
def test_chain_relaxation_time_is_crossing_time_on_the_same_numbers(as_):
    rg2 = {"result": _rg2(), "array": O1_LEVEL, "scalar": 9.0}[as_]
    level = {"result": O1_LEVEL, "array": O1_LEVEL, "scalar": 9.0}[as_]
    got = chain_relaxation_time(_g3(), rg2)
    expected = crossing_time(
        O1_LAGS, O1_CURVES, level, direction="rising", interpolation="log-log"
    )
    _same_but_convention(got, expected, CHAIN_RELAXATION_TIME)


def test_a_lag_axis_in_decreasing_order_gives_the_same_answer():
    flipped = _g3(O1_CURVES[:, ::-1], O1_LAGS[::-1])
    assert chain_relaxation_time(flipped, _rg2()) == chain_relaxation_time(
        _g3(), _rg2()
    )


def test_window_picks_its_own_curves_and_levels():
    curves = np.stack([O1_CURVES, 2.0 * O1_CURVES])
    g3 = _window_result(curves, G3, O1_LAGS)
    rg2 = _window_result(np.stack([O1_LEVEL, O1_LEVEL + 1.0]), RG2)
    got = chain_relaxation_time(g3, rg2, window=1)
    expected = crossing_time(
        O1_LAGS,
        2.0 * O1_CURVES,
        O1_LEVEL + 1.0,
        direction="rising",
        interpolation="log-log",
    )
    _same_but_convention(got, expected, CHAIN_RELAXATION_TIME)


def test_end_to_end_relaxation_time_is_crossing_time_at_one_over_e():
    lags = np.geomspace(0.05, 20.0, 15)
    curves = np.exp(-lags / np.array([[1.0], [1.3], [0.8]]))
    got = end_to_end_relaxation_time(_window_result(curves[None], CEE, lags))
    expected = crossing_time(
        lags, curves, LEVEL, direction="falling", interpolation="log-linear"
    )
    _same_but_convention(got, expected, END_TO_END_RELAXATION_TIME)
    np.testing.assert_allclose(got.per_replica, [1.0, 1.3, 0.8], rtol=1e-9)


def _rods(path, speed, times, box):
    """Two rigid 3-bead rods (spacing 1) moving apart along y at +/- speed."""
    top = linear_chains([3, 3])
    rod = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    with TrajectoryWriter(path, top, {"dt": 0.01}) as writer:
        for t in times:
            x = np.vstack(
                [
                    rod + np.array([5.0, 10.0 + speed * t, 5.0]),
                    rod + np.array([5.0, 10.0 - speed * t, 9.0]),
                ]
            )
            images = box.image_flags(x).astype(np.int32)
            writer.append(
                ChainConfiguration(
                    box, x - images * box.lengths, images, top, int(100 * t), float(t)
                )
            )
    return path


def test_end_to_end_through_hdf5(tmp_path):
    """g3 = v^2 t^2 exactly, so log-log gives tau* = sqrt(2/3) / v; C_ee = 1.

    The rods move in opposite directions at the same speed within a replica,
    so the system's centre stays put and the default subtract_drift=True
    changes nothing (up to rounding).
    """
    box = Box(np.zeros(3), np.full(3, 20.0))
    times = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0]
    paths = [
        _rods(tmp_path / f"rep{r}.h5", v, times, box) for r, v in enumerate([0.1, 0.2])
    ]
    ensemble = TrajectoryEnsemble(paths)
    g3 = ensemble.evaluate_windows(
        msd,
        windows=[(0.0, 16.0)],
        lags=[1.0, 2.0, 4.0, 8.0, 16.0],
        kind="g3",
        retain_samples=True,
    )
    rg2 = ensemble.evaluate_windows(
        window_mean,
        windows=[(0.0, 16.0)],
        frame_observable=radius_of_gyration,
        retain_samples=True,
    )
    got = chain_relaxation_time(g3, rg2)
    expected = [8.16496580927726, 4.08248290463863]
    np.testing.assert_allclose(got.per_replica, expected, rtol=1e-9)
    np.testing.assert_allclose(got.tau.value, np.mean(expected), rtol=1e-9)
    np.testing.assert_allclose(
        got.tau.error, (expected[0] - expected[1]) / 2, rtol=1e-9
    )
    # Rigid rods keep C_ee = 1, so tau_ee is beyond the last lag in both.
    c_ee = ensemble.evaluate_windows(
        end_to_end_autocorrelation,
        windows=[(0.0, 16.0)],
        lags=[1.0, 2.0, 4.0, 8.0, 16.0],
        retain_samples=True,
    )
    ee = end_to_end_relaxation_time(c_ee)
    assert ee.status.tolist() == [NOT_REACHED, NOT_REACHED]
    assert ee.lower.tolist() == [16.0, 16.0] and ee.tau is None


def _frame_result():
    return time_resolved(
        O1_CURVES[None],
        np.array([0.0]),
        coordinates=SeparableAxes((("lag", O1_LAGS),)),
        metadata={"convention": G3},
    )


@pytest.mark.parametrize(
    ("g3", "rg2", "kwargs", "match"),
    [
        (O1_CURVES, O1_LEVEL, {}, "TimeResolvedResult"),
        (_frame_result(), O1_LEVEL, {}, "window"),
        (dataclasses.replace(_g3(), samples=None), O1_LEVEL, {}, "retain_samples"),
        (_window_result(O1_CURVES[None], G3), O1_LEVEL, {}, "lag"),
        (_window_result(O1_CURVES[None], CEE, O1_LAGS), O1_LEVEL, {}, "end-to-end"),
        (
            _window_result(O1_CURVES[None], {**G3, "kind": "g1"}, O1_LAGS),
            O1_LEVEL,
            {},
            "g1",
        ),
        (
            _window_result(np.stack([O1_CURVES, O1_CURVES]), G3, O1_LAGS),
            O1_LEVEL,
            {"window": True},
            "window must be an int",
        ),
        (_g3(), O1_LEVEL, {"window": 5}, "window"),
        (_g3(), _rg2(times=np.array([[0.0, 500.0]])), {}, "times"),
        (_g3(), _rg2(files=("a.h5",) * 5), {}, "replica_files"),
        (_g3(), _rg2(O1_LEVEL[:4], files=None), {}, "rg2 replica_count 4"),
        (_g3(), _window_result(O1_LEVEL[None], {**RG2, "units": "nm^2"}), {}, "units"),
        (_g3(), _window_result(O1_LEVEL[None], G3), {}, "radius of gyration"),
        (_g3(), 0.0, {}, "rg2"),
        (_g3(), np.ones(6), {}, "rg2"),
    ],
)
def test_chain_relaxation_time_refuses_bad_input(g3, rg2, kwargs, match):
    with pytest.raises(ValidationError, match=match):
        chain_relaxation_time(g3, rg2, **kwargs)


def test_end_to_end_relaxation_time_refuses_a_g3_result():
    with pytest.raises(ValidationError, match="end-to-end vector autocorrelation"):
        end_to_end_relaxation_time(_g3())


# ============================================================
# the Rouse check
# ============================================================


def _rouse_ratio(n):
    """tau* / tau_R of the discrete Rouse chain: (N^2 - 1) sin^2(pi / 2N) / 3."""
    return (n * n - 1) * math.sin(math.pi / (2 * n)) ** 2 / 3


def test_rouse_tau_star():
    chain = discrete_rouse(64)
    lags = chain.tau_rouse * np.geomspace(1e-2, 5.0, 30)
    got = crossing_time(
        lags, chain.g3(lags), chain.rg2, direction="rising", interpolation="log-log"
    )
    np.testing.assert_allclose(
        got.per_replica, [_rouse_ratio(64) * chain.tau_rouse], rtol=1e-12
    )
    np.testing.assert_allclose(_rouse_ratio(64), math.pi**2 / 12, rtol=1e-3)


def test_rouse_tau_ee():
    """Tolerance of the grid: log-linear is off by 6e-5 at ratio 1.25, 4e-4 at 2."""
    chain = discrete_rouse(64)
    root = brentq(
        lambda t: chain.c_ee(t) - LEVEL,
        0.1 * chain.tau_rouse,
        2 * chain.tau_rouse,
        xtol=1e-14,
    )
    np.testing.assert_allclose(root, 0.8055066146 * chain.tau_rouse, rtol=1e-6)
    lags = chain.tau_rouse * np.geomspace(1e-2, 5.0, 30)
    got = crossing_time(
        lags, chain.c_ee(lags), LEVEL, direction="falling", interpolation="log-linear"
    )
    np.testing.assert_allclose(got.per_replica, [root], rtol=1e-3)
    assert got.lower[0] <= root <= got.upper[0]
    coarse = chain.tau_rouse * 2.0 ** np.arange(-7.0, 3.0)
    linear = crossing_time(
        coarse, chain.c_ee(coarse), LEVEL, direction="falling", interpolation="linear"
    )
    assert abs(linear.per_replica[0] / root - 1) > 0.01


@pytest.mark.parametrize("n", [2, 3, 8, 64])
def test_closed_form_equals_the_eigen_oracle(n):
    chain = discrete_rouse(n)
    lags = chain.tau_rouse * np.array([0.0, 0.1, 0.7, 3.0])
    got = rouse_end_to_end_autocorrelation(lags, tau_rouse=chain.tau_rouse, n_beads=n)
    np.testing.assert_allclose(got, chain.c_ee(lags), rtol=1e-10)
    assert got[0] == pytest.approx(1.0, rel=1e-15)


def test_two_beads_are_one_exponential_and_long_chains_the_continuum():
    t = np.array([0.0, 0.3, 1.0, 4.0])
    np.testing.assert_allclose(
        rouse_end_to_end_autocorrelation(t, tau_rouse=2.0, n_beads=2),
        np.exp(-t / 2.0),
        rtol=1e-15,
    )
    # The discrete weights are 8 / (p^2 pi^2) (1 + 1/N + ...) of the continuum
    # ones (normalised by N (N - 1) / 2, not N^2 / 2), so the curves differ by
    # about 1/N = 2.4e-4 at N = 4096, and the difference halves with N.
    x = np.array([0.05, 0.5, 2.0])
    p = np.arange(1, 20001, 2)
    continuum = (8 / (p**2 * np.pi**2) * np.exp(-np.multiply.outer(x, p**2))).sum(1)
    errors = [
        np.abs(
            rouse_end_to_end_autocorrelation(x, tau_rouse=1.0, n_beads=n) / continuum
            - 1
        ).max()
        for n in (4096, 8192)
    ]
    assert errors[0] < 1.5 / 4096
    np.testing.assert_allclose(errors[1], errors[0] / 2, rtol=0.05)
    grid = np.array([[0.0, 0.1, 0.2], [0.5, 1.0, 2.0]])
    assert rouse_end_to_end_autocorrelation(grid, tau_rouse=1.0, n_beads=8).shape == (
        2,
        3,
    )


@given(
    st.integers(2, 200),
    st.floats(0.0, 20.0, allow_subnormal=False),
    st.floats(0.0, 5.0, allow_subnormal=False),
)
@example(2, 1.0, 0.0)
@example(69, 0.0, 0.0)
@example(132, 1.086972351315089e-67, 0.0)
def test_rouse_curve_is_a_decreasing_fraction(n_beads, x, dx):
    values = rouse_end_to_end_autocorrelation(
        [0.0, x, x + dx], tau_rouse=1.0, n_beads=n_beads
    )
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-12)
    assert np.all(values > 0.0) and np.all(values <= 1.0 + 1e-12)
    assert values[2] <= values[1] * (1 + 1e-12) and values[1] <= values[0]


def test_regression_D207_rouse_curve_is_exactly_one_at_zero_lag():
    # D-207: the matrix product rounded C_ee(0) to 1 - 3e-16 for many N, and
    # differently per row on some BLAS builds, so equal lags were not equal
    for n_beads in (8, 69, 200):
        values = rouse_end_to_end_autocorrelation(
            [0.0, 0.0, 0.5, 0.0], tau_rouse=1.0, n_beads=n_beads
        )
        assert values[0] == values[1] == values[3] == 1.0
    tiny = rouse_end_to_end_autocorrelation([1e-67], tau_rouse=1.0, n_beads=132)
    assert tiny[0] <= 1.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_beads": 1}, "n_beads"),
        ({"n_beads": 2.5}, "n_beads"),
        ({"n_beads": True}, "n_beads"),
        ({"tau_rouse": 0.0}, "tau_rouse"),
        ({"tau_rouse": math.inf}, "tau_rouse"),
        ({"tau_rouse": True}, "tau_rouse"),
        ({"lags": [-1.0]}, "lags"),
        ({"lags": [math.nan]}, "lags"),
    ],
)
def test_rouse_curve_refuses_bad_input(kwargs, match):
    arguments = {"lags": [0.0, 1.0], "tau_rouse": 1.0, "n_beads": 8, **kwargs}
    lags = arguments.pop("lags")
    with pytest.raises(ValidationError, match=match):
        rouse_end_to_end_autocorrelation(lags, **arguments)


def test_two_lengths_exactly_n_squared():
    got = relaxation_time_scaling([10, 20], Estimate([100.0, 400.0], [1.0, 4.0]))
    np.testing.assert_allclose(got.exponent.value, 2.0, rtol=1e-12)
    np.testing.assert_allclose(got.exponent.error, 0.020402788931935794, rtol=1e-12)
    assert abs(got.z) < 1e-9 and abs(got.chi2) < 1e-9
    assert got.degrees_of_freedom == 0
    assert got.expected == ROUSE_TIME_EXPONENT
    assert got.chain_lengths.tolist() == [10, 20]
    assert got.convention == RELAXATION_TIME_SCALING
    other = relaxation_time_scaling(
        [10, 20], Estimate([100.0, 400.0], [1.0, 4.0]), expected=3.4
    )
    assert other.exponent == got.exponent and other.chi2 == got.chi2
    np.testing.assert_allclose(other.z, -1.4 / 0.020402788931935794, rtol=1e-9)


def test_three_lengths_with_a_residual():
    tau = np.array([100.0, 400.0 * math.exp(0.3), 1600.0])
    got = relaxation_time_scaling([10, 20, 40], Estimate(tau, 0.1 * tau))
    np.testing.assert_allclose(got.exponent.value, 2.0, rtol=1e-12)
    np.testing.assert_allclose(got.exponent.error, 0.10201394465967897, rtol=1e-12)
    np.testing.assert_allclose(got.chi2, 6.0, rtol=1e-9)
    assert got.degrees_of_freedom == 1


def test_the_discrete_rouse_chain_scales_as_n_squared():
    tau = np.array([discrete_rouse(n).rg2 / (6.0 / n) for n in (50, 100)])
    got = relaxation_time_scaling([50, 100], Estimate(tau, 0.01 * tau))
    np.testing.assert_allclose(
        got.exponent.value, math.log(9999 / 2499) / math.log(2), rtol=1e-9
    )


@given(scaling_cases())
@example(([10, 20], 2.0, 1.0, np.array([0.01, 0.01])))
def test_exact_power_laws_give_their_exponent(case):
    lengths, exponent, amplitude, relative = case
    tau = amplitude * np.asarray(lengths, dtype=float) ** exponent
    got = relaxation_time_scaling(lengths, Estimate(tau, relative * tau))
    np.testing.assert_allclose(got.exponent.value, exponent, rtol=1e-9)
    assert abs(got.chi2) < 1e-6
    assert got.degrees_of_freedom == len(lengths) - 2
    scaled = relaxation_time_scaling(lengths, Estimate(8 * tau, 8 * relative * tau))
    np.testing.assert_allclose(scaled.exponent.value, got.exponent.value, rtol=1e-9)


def _estimate(value, error):
    """An Estimate from lists (parametrize lists are type-checked)."""
    return Estimate(np.asarray(value, dtype=float), np.asarray(error, dtype=float))


@pytest.mark.parametrize(
    ("lengths", "times", "kwargs", "match"),
    [
        ([10], _estimate([1.0], [0.1]), {}, "two"),
        ([10, 10], _estimate([1.0, 2.0], [0.1, 0.1]), {}, "repeated"),
        ([1, 10], _estimate([1.0, 2.0], [0.1, 0.1]), {}, "chain_lengths"),
        ([10.0, 20], _estimate([1.0, 2.0], [0.1, 0.1]), {}, "chain_lengths"),
        ([True, 20], _estimate([1.0, 2.0], [0.1, 0.1]), {}, "chain_lengths"),
        ([10, 20], [1.0, 2.0], {}, "Estimate"),
        ([10, 20], _estimate([1.0, 2.0, 3.0], 0.1), {}, "shape"),
        ([10, 20], _estimate([1.0, -2.0], 0.1), {}, "positive"),
        ([10, 20], _estimate([1.0, 2.0], [0.1, 0.0]), {}, "20"),
        ([10, 20], _estimate([1.0, 2.0], 0.1), {"expected": math.nan}, "expected"),
        ([10, 20], _estimate([1.0, 2.0], 0.1), {"expected": "tau_ee"}, "rouse_ee"),
    ],
)
def test_scaling_refuses_bad_input(lengths, times, kwargs, match):
    with pytest.raises(ValidationError, match=match):
        relaxation_time_scaling(lengths, times, **kwargs)


def test_scaling_exponent_type_checks_compares_and_pickles():
    got = relaxation_time_scaling([10, 20], Estimate([100.0, 400.0], [1.0, 4.0]))
    fields = {name: getattr(got, name) for name in ScalingExponent.__slots__}
    with pytest.raises(ValidationError, match="exponent"):
        ScalingExponent(**{**fields, "exponent": Estimate([2.0, 2.0], 0.1)})
    with pytest.raises(ValidationError, match="degrees_of_freedom"):
        ScalingExponent(**{**fields, "degrees_of_freedom": 3})
    assert got == relaxation_time_scaling(
        [10, 20], Estimate([100.0, 400.0], [1.0, 4.0])
    )
    back = pickle.loads(pickle.dumps(got))
    assert back == got and not back.chain_lengths.flags.writeable


def test_regression_D203_narrow_numpy_n_beads_gives_the_int_result():
    """D-203: N (N - 1) overflowed in an int16 or int32 n_beads."""
    lags = [0.0, 0.5, 2.0]
    for n, kind in ((200, np.int16), (50000, np.int32), (20, np.uint8)):
        np.testing.assert_array_equal(
            rouse_end_to_end_autocorrelation(lags, tau_rouse=1.0, n_beads=kind(n)),
            rouse_end_to_end_autocorrelation(lags, tau_rouse=1.0, n_beads=n),
        )


@given(
    st.sampled_from([np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16]),
    st.integers(2, 127),
)
@example(np.int8, 100)
def test_rouse_curve_of_any_integer_type_is_the_int_result(kind, n_beads):
    """D-203: the type of a valid n_beads does not change the curve."""
    lags = [0.0, 0.5, 2.0]
    np.testing.assert_array_equal(
        rouse_end_to_end_autocorrelation(lags, tau_rouse=1.0, n_beads=kind(n_beads)),
        rouse_end_to_end_autocorrelation(lags, tau_rouse=1.0, n_beads=n_beads),
    )


def _rouse_tau_ee(n):
    """tau_ee of the exact Rouse chain (eigen oracle), tau_R = 1 / (12 sin^2)."""
    chain = discrete_rouse(n)
    return brentq(
        lambda t: chain.c_ee(t) - LEVEL, 0.0, 2 * chain.tau_rouse, xtol=1e-15
    ) / (12 * chain.tau_rouse * math.sin(math.pi / (2 * n)) ** 2)


def test_regression_D204_exact_rouse_tau_ee_is_not_rejected():
    """D-204: tau_ee of an exact Rouse chain scales as N^1.9615 between 20 and 50,
    so z against 2 rejected it (z = -2.5 with 1 % errors)."""
    tau = np.array([_rouse_tau_ee(n) for n in (20, 50)])
    times = Estimate(tau, 0.01 * tau)
    against_two = relaxation_time_scaling([20, 50], times)
    np.testing.assert_allclose(against_two.z, -2.49, atol=0.01)
    got = relaxation_time_scaling([20, 50], times, expected=ROUSE_END_TO_END)
    np.testing.assert_allclose(got.expected, 1.9615, atol=5e-5)
    assert abs(got.z) < 1e-6
    np.testing.assert_allclose(got.exponent.value, against_two.exponent.value)


@given(st.lists(st.integers(2, 120), min_size=2, max_size=4, unique=True))
@example([20, 50])
def test_exact_rouse_tau_ee_matches_its_finite_n_reference(lengths):
    """D-204: for any lengths the exact Rouse tau_ee has z = 0 against "rouse_ee"."""
    lengths = sorted(lengths)
    tau = np.array([_rouse_tau_ee(n) for n in lengths])
    got = relaxation_time_scaling(
        lengths, Estimate(tau, 0.01 * tau), expected=ROUSE_END_TO_END
    )
    assert abs(got.z) < 1e-6


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (
            lambda: relaxation_time_scaling([10, 20], _estimate([1.0, 4.0], 1e-200)),
            "error",
        ),
        (
            lambda: relaxation_time_scaling([10, 20], _estimate([1.0, 4.0], 1e200)),
            "error",
        ),
        (
            lambda: relaxation_time_scaling(
                [10**15, 10**15 + 1], _estimate([1.0, 4.0], 0.1)
            ),
            "distinct",
        ),
        (
            lambda: relaxation_time_scaling([10, 2**70], _estimate([1.0, 4.0], 0.1)),
            "chain_lengths",
        ),
        (
            lambda: rouse_end_to_end_autocorrelation(
                [1.0], tau_rouse=10**400, n_beads=8
            ),
            "tau_rouse",
        ),
    ],
)
def test_regression_D205_extreme_inputs_raise_validation_errors(call, match):
    """D-205: these raised AssertionError or OverflowError."""
    with pytest.raises(ValidationError, match=match):
        call()


@given(st.integers(-300, 300), st.integers(2, 10**20))
@example(-200, 20)
def test_scaling_gives_a_finite_result_or_a_validation_error(decade, second):
    """D-205: no input of real numbers escapes the ValidationError contract."""
    times = _estimate([1.0, 4.0], [10.0**decade, 10.0**decade])
    lengths = [10, 10 + second]
    try:
        got = relaxation_time_scaling(lengths, times)
    except ValidationError:
        return
    assert math.isfinite(got.z) and math.isfinite(got.chi2)
    assert math.isfinite(float(got.exponent.value))


def test_regression_D206_ragged_and_masked_curves_are_refused():
    """D-206: ragged curves raised NumPy's ValueError; a mask was ignored."""
    with pytest.raises(ValidationError, match="rectangular"):
        crossing_time([0.0, 1.0], [[0.0, 10.0], [1.0]], 5.0, direction="rising")
    masked = np.ma.masked_array([[0.0, 10.0]], mask=[[False, True]])
    with pytest.raises(ValidationError, match="masked"):
        crossing_time([0.0, 1.0], masked, 5.0, direction="rising")
    big = np.ones((50, 200))
    big[7, 3] = np.nan
    with pytest.raises(ValidationError, match=r"index \[7, 3\]") as error:
        crossing_time(np.arange(200.0), big, 5.0, direction="rising")
    assert len(str(error.value)) < 200


@given(crossing_cases(), st.sampled_from(["lags", "curves", "level"]))
@example((H1_LAGS, H1_CURVES, np.array([3.0, 3.0]), "rising"), "curves")
def test_a_masked_input_is_refused(case, where):
    """D-206: a masked array is never read as if the mask were not there."""
    lags, curves, level, direction = case
    arrays = {"lags": lags, "curves": curves, "level": level}
    arrays[where] = np.ma.masked_array(arrays[where])
    with pytest.raises(ValidationError, match="masked"):
        crossing_time(**arrays, direction=direction)


def test_rouse_curve_names_a_negative_lag_of_a_2d_grid():
    with pytest.raises(ValidationError, match=r"-1\.0 at flat index 4"):
        rouse_end_to_end_autocorrelation(
            [[0.0, 1.0, 2.0], [3.0, -1.0, 5.0]], tau_rouse=1.0, n_beads=8
        )


@given(crossing_cases())
@example((O1_LAGS, O1_CURVES, O1_LEVEL, "rising"))
def test_chain_relaxation_time_is_crossing_time_for_any_curves(case):
    """The wrapper adds checks and a convention, never a different crossing."""
    lags, curves, level, _ = case
    levels = np.abs(level) + 1.0  # R_g^2 is positive
    got = chain_relaxation_time(_g3(curves, lags), _rg2(levels), interpolation="linear")
    expected = crossing_time(lags, curves, levels, direction="rising")
    _same_but_convention(got, expected, CHAIN_RELAXATION_TIME)


@given(crossing_cases())
@example((O1_LAGS, np.exp(-O1_LAGS / 30.0)[None], np.zeros(1), "falling"))
def test_end_to_end_relaxation_time_is_crossing_time_for_any_curves(case):
    """The level is fixed at 1/e, so only the curves are drawn."""
    lags, curves, _, _ = case
    result = _window_result(curves[None], CEE, lags)
    got = end_to_end_relaxation_time(result, interpolation="linear")
    expected = crossing_time(lags, curves, LEVEL, direction="falling")
    _same_but_convention(got, expected, END_TO_END_RELAXATION_TIME)


def _scaling_fields():
    """The fields of a three-length ScalingExponent (one degree of freedom)."""
    got = relaxation_time_scaling(
        [10, 20, 40], Estimate([100.0, 400.0, 1700.0], [1.0, 4.0, 17.0])
    )
    return {name: getattr(got, name) for name in ScalingExponent.__slots__}


def test_regression_D373_degrees_of_freedom_must_be_an_int():
    """D-373: degrees_of_freedom=1.0 equals K - 2 = 1 and was accepted."""
    fields = _scaling_fields()
    assert fields["degrees_of_freedom"] == 1
    with pytest.raises(
        ValidationError, match=r"degrees_of_freedom must be 1, got 1\.0"
    ):
        ScalingExponent(**{**fields, "degrees_of_freedom": 1.0})


@given(st.integers(-2, 4), st.booleans())
@example(1, True)
def test_scaling_exponent_takes_only_the_int_k_minus_2(dof, as_float):
    fields = {
        **_scaling_fields(),
        "degrees_of_freedom": float(dof) if as_float else dof,
    }
    if dof == 1 and not as_float:
        ScalingExponent(**fields)
    else:
        with pytest.raises(ValidationError, match="degrees_of_freedom must be 1"):
            ScalingExponent(**fields)
