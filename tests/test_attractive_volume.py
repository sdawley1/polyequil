"""Tests of the set-wide volume (polyequil.attractive.volume)."""

import math

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.attractive.volume import (
    box_edges,
    linear_strain,
    mean_volume,
    read_volume,
)
from polyequil.errors import FormatError, ValidationError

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
def test_linear_strain_takes_the_volume_to_the_target(volume, target):
    strain = linear_strain(volume, target)
    assert volume * (1.0 + strain) ** 3 == pytest.approx(target, rel=1e-9)
    assert (strain > 0) == (target > volume) or strain == 0.0
    # going there and back is the identity on the edge length
    back = linear_strain(target, volume)
    assert (1.0 + strain) * (1.0 + back) == pytest.approx(1.0, rel=1e-12)


def test_linear_strain_references_and_validation():
    assert linear_strain(1000.0, 1000.0) == 0.0
    assert linear_strain(1000.0, 8000.0) == pytest.approx(1.0, rel=1e-14)  # edges x 2
    assert linear_strain(1000.0, 1030.301) == pytest.approx(0.01, rel=1e-12)
    assert linear_strain(8.0, 1.0) == pytest.approx(-0.5, rel=1e-14)
    for volume, target in [(0.0, 1.0), (1.0, -1.0), (math.nan, 1.0), (1.0, math.inf)]:
        with pytest.raises(ValidationError, match="positive"):
            linear_strain(volume, target)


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


# ----- the one box of a set (D-017) -----

edges = st.floats(1.0, 1e3)


@given(volumes, st.tuples(edges, edges, edges))
@example(966.1947885305983, (9.799, 9.799, 9.799))  # the set of D-017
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
