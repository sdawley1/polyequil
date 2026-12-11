"""Tests of the number density and its profile (observables.number_density)."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from polyequil.box import Box
from polyequil.conventions import DENSITY, UNIT_SYSTEMS
from polyequil.errors import ValidationError
from polyequil.observables import density
from polyequil.topology import linear_chains
from tests.conftest import point_configuration, random_walk_frame
from tests.strategies import boxes, frames

BOX = Box(lo=np.array([-1.0, 0.0, 2.0]), lengths=np.array([4.0, 5.0, 6.0]))


def test_density_is_the_bead_count_over_the_volume():
    rng = np.random.default_rng(0)
    frame = point_configuration(rng.uniform(-20.0, 20.0, size=(37, 3)), BOX)
    result = density(frame)
    assert result.values.shape == ()
    assert float(result.values) == 37 / 120.0
    assert result.convention["units"] == f"{UNIT_SYSTEMS['lj'][0]}^-3"
    assert result.convention["definition"] == DENSITY


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_lattice_has_a_flat_profile(axis):
    """Two points per cell of a 4 x 5 x 6 lattice; slabs hold whole layers."""
    cells = np.stack(
        np.meshgrid(np.arange(4.0), np.arange(5.0), np.arange(6.0), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    points = np.vstack([cells + 0.25, cells + 0.75]) + BOX.lo
    frame = point_configuration(points, BOX)
    n_bins = int(BOX.lengths[axis])
    result = density(frame, axis=axis, n_bins=n_bins)
    np.testing.assert_array_equal(result.values, np.full(n_bins, 2.0))
    np.testing.assert_array_equal(
        result.auxiliary["counts"], np.full(n_bins, 240 // n_bins)
    )
    name, centres = result.coordinates.axes[0]
    assert name == "xyz"[axis]
    np.testing.assert_allclose(
        centres, BOX.lo[axis] + np.arange(n_bins) + 0.5, rtol=0, atol=1e-12
    )


def test_a_profile_finds_an_empty_half():
    points = np.column_stack(
        [np.linspace(-0.9, 0.9, 10), np.full(10, 2.5), np.full(10, 5.0)]
    )
    result = density(point_configuration(points, BOX), axis=0, n_bins=2)
    np.testing.assert_array_equal(result.auxiliary["counts"], [10, 0])


@given(boxes(), st.data(), st.sampled_from([0, 1, 2]), st.integers(1, 20))
def test_the_profile_conserves_the_beads_and_averages_to_the_density(
    box, data, axis, n_bins
):
    frame = data.draw(frames(box))
    profile = density(frame, axis=axis, n_bins=n_bins)
    assert int(profile.auxiliary["counts"].sum()) == frame.topology.n_beads
    np.testing.assert_allclose(profile.values.mean(), density(frame).values, rtol=1e-12)


@given(boxes(), st.data(), st.sampled_from([0, 1, 2]), st.integers(-3, 3))
def test_the_profile_does_not_depend_on_the_image_flags(box, data, axis, shift):
    frame = data.draw(frames(box))
    moved = type(frame)(
        box, frame.positions, frame.images + shift, frame.topology, 0, 0.0
    )
    a = density(frame, axis=axis, n_bins=7)
    b = density(moved, axis=axis, n_bins=7)
    np.testing.assert_array_equal(a.auxiliary["counts"], b.auxiliary["counts"])


def test_the_profile_is_labelled_in_the_frame_units():
    box = Box(lo=np.zeros(3), lengths=np.full(3, 20.0))
    rng = np.random.default_rng(1)
    frame = random_walk_frame(linear_chains([3, 4]), box, rng, units="real")
    for result in (density(frame), density(frame, axis=2, n_bins=4)):
        assert result.convention["units"] == f"{UNIT_SYSTEMS['real'][0]}^-3"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"axis": 3, "n_bins": 2}, "axis"),
        ({"axis": -1, "n_bins": 2}, "axis"),
        ({"axis": True, "n_bins": 2}, "axis"),
        ({"axis": 1.0, "n_bins": 2}, "axis"),
        ({"axis": 0}, "n_bins"),
        ({"n_bins": 4}, "axis"),
        ({"axis": 0, "n_bins": 0}, "n_bins"),
        ({"axis": 0, "n_bins": True}, "n_bins"),
        ({"axis": 0, "n_bins": 2.0}, "n_bins"),
        ({"threads": 0}, "threads"),
    ],
)
def test_density_rejects_bad_input(kwargs, match):
    frame = point_configuration(np.zeros((2, 3)), BOX)
    with pytest.raises(ValidationError, match=match):
        density(frame, **kwargs)
