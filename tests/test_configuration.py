import pickle

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.errors import ValidationError
from polyequil.topology import linear_chains
from tests.conftest import frame_from_unwrapped, point_configuration
from tests.strategies import boxes


def test_unwrapped_adds_images_times_lengths():
    box = Box(lo=np.zeros(3), lengths=np.array([2.0, 3.0, 4.0]))
    config = ChainConfiguration(
        box,
        [[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]],
        [[0, 0, 0], [1, -1, 2]],
        linear_chains([2]),
        5,
        0.05,
    )
    np.testing.assert_array_equal(config.unwrapped()[1], [3.5, -2.5, 8.5])
    assert not config.positions.flags.writeable


@pytest.mark.parametrize(
    "change",
    [
        {"positions": np.zeros((3, 3))},
        {"images": [[0.5, 0, 0], [0, 0, 0]]},
        {"step": 1.5},
        {"time": float("nan")},
        {"positions": [[np.inf, 0, 0], [0, 0, 0]]},
        {"units": "metal"},
        {"units": None},
    ],
)
def test_invalid_frames_are_rejected(change):
    fields = {
        "box": Box(lo=np.zeros(3), lengths=np.ones(3)),
        "positions": np.zeros((2, 3)),
        "images": np.zeros((2, 3)),
        "topology": linear_chains([2]),
        "step": 0,
        "time": 0.0,
    }
    fields.update(change)
    with pytest.raises(ValidationError):
        ChainConfiguration(**fields)


def test_units_default_to_lj_and_survive_pickling():
    box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    fields = (box, np.zeros((2, 3)), np.zeros((2, 3)), linear_chains([2]), 0, 0.0)
    assert ChainConfiguration(*fields).units == "lj"
    real = ChainConfiguration(*fields, units="real")
    assert pickle.loads(pickle.dumps(real)).units == "real"


# ----- the test helpers that store unwrapped positions (D-067) -----

D067_BOX = Box(lo=np.zeros(3), lengths=np.full(3, 3.0))  # the D-065 repro
FACE_BOX = Box(lo=np.full(3, 3.0), lengths=np.full(3, 6.5))
# Cells, a fraction of the box and a nudge: points on and a hair off the faces.
face_offsets = hnp.arrays(
    np.float64,
    (4, 3),
    elements=st.sampled_from([0.0, 1.0, 0.5, 0.999999999]) | st.floats(0.0, 1.0),
)
nudges = hnp.arrays(
    np.float64, (4, 3), elements=st.floats(-1e-12, 1e-12, allow_subnormal=False)
)


@pytest.mark.parametrize("helper", ["frame_from_unwrapped", "point_configuration"])
@pytest.mark.parametrize(
    ("box", "x"),
    [(D067_BOX, -1e-17), (FACE_BOX, float(np.nextafter(3.0, -np.inf)))],
)
def test_regression_D067_helpers_store_positions_below_the_upper_face(helper, box, x):
    """D-067: an unwrapped coordinate a hair below lo was stored as hi."""
    unwrapped = np.array([[x, 1.0 + box.lo[1], 1.0 + box.lo[2]], [*(box.lo + 1.0)]])
    if helper == "frame_from_unwrapped":
        frame = frame_from_unwrapped(unwrapped, linear_chains([2]), box)
    else:
        frame = point_configuration(unwrapped, box)
    assert np.all(frame.positions >= box.lo) and np.all(frame.positions < box.hi)
    ulp = float(np.spacing(np.max(np.abs(box.hi))))  # the clip moves it this far
    np.testing.assert_allclose(frame.unwrapped(), unwrapped, rtol=0, atol=ulp)


@given(boxes(), st.integers(-3, 3), face_offsets, nudges)
@example(D067_BOX, -1, np.ones((4, 3)), np.full((4, 3), -1e-17))
@example(FACE_BOX, 0, np.zeros((4, 3)), np.full((4, 3), -4e-16))
def test_helpers_store_positions_in_the_half_open_box(box, cell, offsets, nudge):
    """Stored positions lie in [lo, hi) and unwrap to the input within an ulp of L."""
    unwrapped = box.lo + (cell + offsets) * box.lengths + nudge
    ulp = np.spacing(np.abs(box.lo) + 4.0 * box.lengths)
    for frame in (
        frame_from_unwrapped(unwrapped, linear_chains([4]), box),
        point_configuration(unwrapped, box),
    ):
        assert np.all(frame.positions >= box.lo), frame.positions
        assert np.all(frame.positions < box.hi), frame.positions
        assert np.all(np.abs(frame.unwrapped() - unwrapped) <= 2.0 * ulp)
