"""Tests of the set-wide volume (polyequil.melts.volume)."""

import math

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.errors import FormatError, ValidationError
from polyequil.melts.volume import (
    box_edges,
    half_mean_drift,
    linear_strain,
    mean_volume,
    read_volume,
    read_volume_halves,
    replica_spread,
)

volumes = st.floats(1.0, 1e9)


@given(st.lists(volumes, min_size=1, max_size=20), st.randoms(use_true_random=False))
def test_mean_volume_is_the_equal_weight_mean(values, random):
    mean = mean_volume(values)
    assert mean == float(np.mean(np.array(values)))  # the documented estimator
    assert min(values) * (1 - 1e-12) <= mean <= max(values) * (1 + 1e-12)
    assert mean == pytest.approx(math.fsum(values) / len(values), rel=1e-12)
    shuffled = list(values)
    random.shuffle(shuffled)
    assert mean_volume(shuffled) == pytest.approx(mean, rel=1e-12)
    assert mean_volume([3.0 * v for v in values]) == pytest.approx(3.0 * mean)


def test_mean_volume_reference_and_validation():
    assert mean_volume([1000.0, 1030.0]) == 1015.0
    assert mean_volume([8.0]) == 8.0
    assert mean_volume(np.array([1.0, 2.0, 6.0])) == 3.0
    for bad in ([], [1.0, 0.0], [1.0, -2.0], [1.0, math.nan], [math.inf]):
        with pytest.raises(ValidationError, match="volume"):
            mean_volume(bad)


@given(volumes, volumes)
@example(1.0000000000000002, 1.0)  # D-055
@example(1.0, 1.0000000000000002)
def test_linear_strain_takes_the_volume_to_the_target(volume, target):
    strain = linear_strain(volume, target)
    assert volume * (1.0 + strain) ** 3 == pytest.approx(target, rel=1e-9)
    if volume == target:
        assert strain == 0.0
    else:  # the exact sign of the change, never zero (D-055)
        assert strain != 0.0
        assert math.copysign(1.0, strain) == math.copysign(1.0, target - volume)
    # going there and back is the identity on the edge length
    back = linear_strain(target, volume)
    assert (1.0 + strain) * (1.0 + back) == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize(
    ("volume", "target"),
    [(1.0000000000000002, 1.0), (1.0, 1.0000000000000002), (1000.0, 999.9999999999999)],
)
def test_regression_D055_strain_has_the_sign_of_the_volume_change(volume, target):
    """D-055: a box that shrinks by one ulp got a positive strain from cbrt."""
    strain = linear_strain(volume, target)
    assert strain != 0.0
    assert math.copysign(1.0, strain) == math.copysign(1.0, target - volume)
    assert abs(strain) <= 4e-16


def test_linear_strain_references_and_validation():
    assert linear_strain(1000.0, 1000.0) == 0.0
    assert linear_strain(1000.0, 8000.0) == pytest.approx(1.0, rel=1e-14)  # edges x 2
    assert linear_strain(1000.0, 1030.301) == pytest.approx(0.01, rel=1e-12)
    assert linear_strain(8.0, 1.0) == pytest.approx(-0.5, rel=1e-14)
    for volume, target in [(0.0, 1.0), (1.0, -1.0), (math.nan, 1.0), (1.0, math.inf)]:
        with pytest.raises(ValidationError, match="positive"):
            linear_strain(volume, target)
    assert linear_strain(1e-100, 1e200) == pytest.approx(1e100, rel=1e-14)
    assert linear_strain(1e30, 1.0) == pytest.approx(-1.0 + 1e-10, rel=1e-15)


@pytest.mark.parametrize(
    ("volume", "target", "match"),
    [
        (1e-300, 1e300, "overflows"),
        (1e-10, 1.7e308, "overflows"),
        (1e300, 1e-300, "-1"),
        (1.0, 1e-50, "-1"),
    ],
)
def test_regression_D095_ratio_beyond_a_strain_raises(volume, target, match):
    """D-095: a ratio that overflowed gave inf; one too small for a strain
    above -1 gave exactly -1.0, a box of zero size (review P1)."""
    with pytest.raises(ValidationError, match=match):
        linear_strain(volume, target)


@given(st.integers(1, 300), st.integers(9, 308))
@example(300, 300)  # D-095 repro: 1e-300 to 1e300
def test_a_ratio_beyond_the_float_range_raises_either_way(small, large):
    """Volumes 10^-small and 10^large with large + small >= 309: the ratio
    overflows one way, and the other way leaves no strain above -1."""
    large = max(large, 309 - small)
    with pytest.raises(ValidationError, match="overflows"):
        linear_strain(10.0**-small, 10.0**large)
    with pytest.raises(ValidationError, match="-1"):
        linear_strain(10.0**large, 10.0**-small)


@given(volumes, st.floats(0.01, 2.0), st.integers(1, 10**7))
def test_read_volume_round_trips_full_precision(tmp_path_factory, volume, density, n):
    path = tmp_path_factory.mktemp("volume") / "volume.txt"
    path.write_text(f"{volume:.17g} {density:.17g} {n}\n")  # as stage.in prints
    assert read_volume(path) == (volume, density, n)


@pytest.mark.parametrize(
    "text",
    ["", "1000.0 0.85", "1000.0 0.85 10 3", "abc 0.85 10", "1000.0 0.85 1.5",
     "-1000.0 0.85 10", "1000.0 0.0 10", "1000.0 0.85 0", "nan 0.85 10",
     "inf 0.85 10"],
)  # fmt: skip
def test_read_volume_rejects_what_is_not_a_volume_file(tmp_path, text):
    path = tmp_path / "volume.txt"
    with pytest.raises(FormatError, match=r"volume\.txt"):
        read_volume(path)  # missing
    path.write_text(text)
    with pytest.raises(FormatError, match=r"volume\.txt"):
        read_volume(path)


# ----- the one box of a set (D-023) -----

edges = st.floats(1.0, 1e3)


@given(volumes, st.tuples(edges, edges, edges))
@example(966.1947885305983, (9.799, 9.799, 9.799))  # the set of D-023
def test_box_edges_have_the_volume_and_the_shape(volume, shape):
    box = box_edges(volume, shape)
    assert len(box) == 3 and all(type(edge) is float for edge in box)
    assert math.prod(box) == pytest.approx(volume, rel=1e-12)
    for edge, side in zip(box, shape, strict=True):  # one factor for the three
        assert edge / side == pytest.approx(box[0] / shape[0], rel=1e-12)
    # a pure function of its arguments, and its repr is the number: what every
    # replica of a set is handed is the same text and the same double
    assert box == box_edges(volume, list(shape))
    assert all(float(repr(edge)) == edge for edge in box)
    # the size of the shape does not matter, only its proportions
    doubled = box_edges(volume, tuple(2.0 * side for side in shape))
    assert doubled == pytest.approx(box, rel=1e-12)


def test_box_edges_reference_and_validation():
    assert box_edges(1000.0, (3.0, 3.0, 3.0)) == (10.0, 10.0, 10.0)
    assert box_edges(8.0 * 6.0, (1.0, 2.0, 3.0)) == pytest.approx((2.0, 4.0, 6.0))
    for volume, shape in [
        (0.0, (1.0, 1.0, 1.0)), (math.inf, (1.0, 1.0, 1.0)), (1.0, (1.0, 1.0)),
        (1.0, (1.0, 0.0, 1.0)), (1.0, (1.0, math.nan, 1.0)), (1.0, (1.0, -2.0, 1.0)),
    ]:  # fmt: skip
        with pytest.raises(ValidationError):
            box_edges(volume, shape)


def test_box_edges_refuse_a_shape_that_overflows():
    """The product of three huge edges is inf: no silent box of zeros."""
    with pytest.raises(ValidationError, match="finite"):
        box_edges(1000.0, (1e150, 1e150, 1e150))
    with pytest.raises(ValidationError, match="finite"):
        box_edges(1e300, (1e-110, 1e-110, 1e-110))
    assert box_edges(1000.0, (1e100, 1e100, 1e100)) == pytest.approx((10.0,) * 3)


# ----- stationarity of the averaged volume -----


@given(volumes, st.floats(0.01, 2.0), st.integers(1, 10**7), volumes, volumes,
       st.floats(0.0, 1e6))  # fmt: skip
def test_the_volume_file_round_trips_its_six_numbers(
    tmp_path_factory, volume, density, n, first, second, variance
):
    path = tmp_path_factory.mktemp("volume") / "volume.txt"
    line = f"{volume:.17g} {density:.17g} {n} {first:.17g} {second:.17g}"
    path.write_text(f"{line} {variance:.17g}\n")  # as stage.in prints
    assert read_volume(path) == (volume, density, n)  # the first three, as before
    assert read_volume_halves(path) == (first, second, variance)


@pytest.mark.parametrize(
    "text",
    ["1000.0 0.85 10", "1000.0 0.85 10 999.0 1001.0", "1000.0 0.85 10 0.0 1001.0 2.0",
     "1000.0 0.85 10 999.0 nan 2.0", "1000.0 0.85 10 999.0 1001.0 -2.0",
     "1000.0 0.85 10 999.0 1001.0 inf", "1000.0 0.85 10 999.0 1001.0 x"],
)  # fmt: skip
def test_read_volume_halves_rejects_a_file_without_them(tmp_path, text):
    path = tmp_path / "volume.txt"
    path.write_text(text + "\n")
    with pytest.raises(FormatError, match=r"volume\.txt"):
        read_volume_halves(path)
    with pytest.raises(FormatError, match=r"volume\.txt"):
        read_volume_halves(tmp_path / "missing" / "volume.txt")


replica_halves = st.lists(st.tuples(volumes, volumes), min_size=1, max_size=12)


@given(replica_halves, st.floats(-1e3, 1e3))
def test_half_mean_drift_is_the_mean_difference_of_the_halves(halves, shift):
    first = [a for a, _ in halves]
    second = [b for _, b in halves]
    drift = half_mean_drift(first, second)
    reference = math.fsum(b - a for a, b in halves) / len(halves)
    scale = max(max(first), max(second))
    assert drift == pytest.approx(reference, rel=1e-9, abs=1e-9 * scale)
    # antisymmetric, and blind to a volume common to both halves
    assert half_mean_drift(second, first) == pytest.approx(-drift, abs=1e-9 * scale)
    moved = half_mean_drift([a + 2e3 + shift for a in first],
                            [b + 2e3 + shift for b in second])  # fmt: skip
    assert moved == pytest.approx(drift, abs=1e-8 * scale)
    assert half_mean_drift(first, first) == 0.0


@given(st.lists(volumes, min_size=2, max_size=12))
def test_replica_spread_is_the_sample_standard_deviation(values):
    spread = replica_spread(values)
    assert spread == pytest.approx(float(np.std(np.array(values), ddof=1)), rel=1e-12)
    # against the definition, written out
    mean = math.fsum(values) / len(values)
    direct = (math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
    assert spread == pytest.approx(direct, rel=1e-9, abs=1e-9 * max(values))
    assert spread >= 0.0
    tripled = replica_spread([3.0 * v for v in values])
    assert tripled == pytest.approx(3.0 * spread, rel=1e-9, abs=1e-9 * max(values))


def test_drift_and_spread_references_and_validation():
    assert half_mean_drift([1000.0, 1010.0], [1004.0, 1012.0]) == 3.0
    assert replica_spread([1000.0, 1002.0]) == pytest.approx(2.0**0.5)
    assert replica_spread([1000.0, 1000.0, 1000.0]) == 0.0
    assert replica_spread([1000.0]) is None  # one replica has no spread
    for first, second in [([], []), ([1.0], [1.0, 2.0]), ([math.nan], [1.0]),
                          ([1.0], [-1.0])]:  # fmt: skip
        with pytest.raises(ValidationError):
            half_mean_drift(first, second)
    for bad in ([], [1.0, math.inf], [0.0, 1.0]):
        with pytest.raises(ValidationError):
            replica_spread(bad)
