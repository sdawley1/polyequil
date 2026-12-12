import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from polyequil.artifacts import align, stiffen
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.errors import ValidationError
from polyequil.melts.cell.affine import affine_stretch, stretch_factors
from polyequil.topology import linear_chains
from tests.conftest import (
    frame_from_unwrapped,
    frc_msid,
    freely_rotating_frame,
    per_chain_msid,
)
from tests.strategies import equal_chain_frames

# Random walks have bonds of 0.97 sigma: below ln(1.5 / 0.97) = 0.436 every
# stretch along any direction keeps them under the FENE limit (affine.py).
stretches = st.floats(-0.4, 0.4, allow_nan=False, allow_subnormal=False)
amplitudes = st.floats(-0.5, 0.5, allow_nan=False, allow_subnormal=False)
# Two of these add up to a stretch that is still safe.
half_stretches = st.floats(-0.2, 0.2, allow_nan=False, allow_subnormal=False)
axes = st.integers(0, 2)


def _chains(frame):
    """Unwrapped positions, shape (n_chains, n_beads, 3)."""
    n_chains = frame.topology.n_chains
    return frame.unwrapped().reshape(n_chains, -1, 3)


def _same_frame(a, b):
    """Whether two frames store bit-identical arrays, box and topology."""
    return (
        np.array_equal(a.positions, b.positions)
        and np.array_equal(a.images, b.images)
        and a.box == b.box
        and a.topology == b.topology
    )


def _bonds(frame):
    """Bond vectors of every chain, shape (n_chains, n_beads - 1, 3)."""
    return np.diff(_chains(frame), axis=1)


def _bend_cosines(frame):
    """Cosine between consecutive bonds (1 = straight), shape (n_chains, n - 2)."""
    u = _bonds(frame)
    u = u / np.linalg.norm(u, axis=2, keepdims=True)
    return np.sum(u[:, 1:] * u[:, :-1], axis=2)


def _torsions(frame):
    """Dihedral angle of every three consecutive bonds (IUPAC formula), radians."""
    b = _bonds(frame)
    b1, b2, b3 = b[:, :-2], b[:, 1:-1], b[:, 2:]
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    m1 = np.cross(n1, b2 / np.linalg.norm(b2, axis=2, keepdims=True))
    return np.arctan2(np.sum(m1 * n2, axis=2), np.sum(n1 * n2, axis=2))


def _frc_ratio(frame):
    """The freely rotating estimate (1 + c) / (1 - c) of C_inf, c = <cos>."""
    c = float(np.mean(_bend_cosines(frame)))
    return (1.0 + c) / (1.0 - c)


def _scale(frame):
    """A length scale of the frame, for scale-aware absolute tolerances."""
    return float(np.max(np.abs(frame.unwrapped()))) + float(np.max(frame.box.lengths))


# ----- align -----


@given(equal_chain_frames(min_beads=2), axes)
def test_align_at_zero_returns_the_frame_unchanged(frame, axis):
    assert _same_frame(align(frame, 0.0, axis=axis), frame)


@given(equal_chain_frames(min_beads=2), stretches, axes)
def test_align_matches_affine_stretch_about_the_box_corner(frame, stretch, axis):
    out = align(frame, stretch, axis=axis)
    expected, lengths = affine_stretch(
        _chains(frame) - frame.box.lo, frame.box.lengths, stretch, axis=axis
    )
    np.testing.assert_allclose(
        _chains(out), expected + frame.box.lo, rtol=1e-12, atol=1e-12 * _scale(frame)
    )
    np.testing.assert_array_equal(out.box.lengths, lengths)
    np.testing.assert_array_equal(out.box.lo, frame.box.lo)


@given(equal_chain_frames(min_beads=2), stretches, axes)
def test_align_keeps_volume_topology_and_time_and_drops_velocities(
    frame, stretch, axis
):
    out = align(frame, stretch, axis=axis)
    assert out.box.volume == pytest.approx(frame.box.volume, rel=1e-13)
    assert out.topology == frame.topology
    assert (out.step, out.time, out.units) == (frame.step, frame.time, frame.units)
    assert stretch == 0.0 or out.velocities is None


@given(equal_chain_frames(min_beads=2), stretches, axes)
def test_align_leaves_fractional_coordinates_unchanged(frame, stretch, axis):
    # Why S(k) of the deformed cell is S at the deformed wavevectors.
    before = frame.box.to_fractional(frame.unwrapped())
    after = align(frame, stretch, axis=axis)
    out_fractional = after.box.to_fractional(after.unwrapped())
    np.testing.assert_allclose(out_fractional, before, rtol=1e-12, atol=1e-12)


@given(equal_chain_frames(min_beads=2), half_stretches, half_stretches, axes)
def test_two_stretches_compose_by_adding(frame, first, second, axis):
    total = first + second
    twice = align(align(frame, first, axis=axis), second, axis=axis)
    once = align(frame, total, axis=axis)
    tolerance = 1e-10 * _scale(frame)
    np.testing.assert_allclose(_chains(twice), _chains(once), atol=tolerance)
    np.testing.assert_allclose(twice.box.lengths, once.box.lengths, rtol=1e-12)


@given(equal_chain_frames(min_beads=2), stretches, axes, st.integers(-3, 3))
def test_align_follows_a_chain_moved_by_a_box_vector(frame, stretch, axis, shift):
    moved_x = _chains(frame).copy()
    moved_x[0] += shift * frame.box.lengths
    moved = frame_from_unwrapped(
        moved_x.reshape(-1, 3), frame.topology, frame.box, units=frame.units
    )
    a, b = align(frame, stretch, axis=axis), align(moved, stretch, axis=axis)
    difference = _chains(b) - _chains(a)
    tolerance = 1e-10 * (_scale(frame) + abs(shift) * float(np.max(b.box.lengths)))
    np.testing.assert_allclose(
        difference[0],
        np.broadcast_to(shift * b.box.lengths, difference[0].shape),
        atol=tolerance,
    )
    np.testing.assert_allclose(difference[1:], 0.0, atol=tolerance)


def test_align_stretches_one_chain_by_hand():
    box = Box(lo=[1.0, 1.0, 1.0], lengths=[4.0, 4.0, 4.0])
    x = np.array([[2.0, 2.0, 2.0], [2.0, 2.0, 3.0]])
    frame = frame_from_unwrapped(x, linear_chains([2]), box)
    out = align(frame, math.log(1.21))
    # About the corner lo: z - 1 scales by 1.21, x - 1 and y - 1 by 1 / 1.1.
    np.testing.assert_allclose(
        out.unwrapped(),
        [[1 + 1 / 1.1, 1 + 1 / 1.1, 2.21], [1 + 1 / 1.1, 1 + 1 / 1.1, 3.42]],
    )
    np.testing.assert_allclose(out.box.lengths, [4 / 1.1, 4 / 1.1, 4.84])
    assert np.all(out.positions >= out.box.lo) and np.all(out.positions < out.box.hi)


def test_align_in_the_chains_frame_keeps_the_box():
    frame = freely_rotating_frame((6,) * 4, 0.3, seed=1, box_length=30.0)
    out = align(frame, 0.2, frame="chains")
    assert out.box == frame.box
    np.testing.assert_allclose(
        _chains(out).mean(axis=1), _chains(frame).mean(axis=1), atol=1e-12
    )
    factors = stretch_factors(0.2)
    np.testing.assert_allclose(_bonds(out), _bonds(frame) * factors, atol=1e-12)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"stretch": float("nan")}, "stretch"),
        ({"stretch": True}, "stretch"),
        ({"stretch": 0.1, "axis": 3}, "axis"),
        ({"stretch": 0.1, "frame": "box"}, "frame"),
        ({"stretch": 0.5}, "max_bond"),
    ],
)
def test_align_refuses_bad_input(kwargs, match):
    box = Box(lo=[0.0, 0.0, 0.0], lengths=[10.0, 10.0, 10.0])
    x = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 2.0], [1.0, 1.0, 3.0]])
    frame = frame_from_unwrapped(x, linear_chains([3]), box)
    with pytest.raises(ValidationError, match=match):
        align(frame, **kwargs)


def test_operators_refuse_chains_of_different_lengths():
    frame = freely_rotating_frame((5, 4), 0.3, seed=2)
    with pytest.raises(ValidationError, match="same length"):
        align(frame, 0.1)
    with pytest.raises(ValidationError, match="same length"):
        stiffen(frame, 0.1)


# ----- stiffen -----


@given(equal_chain_frames())
def test_stiffen_at_zero_returns_the_frame_unchanged(frame):
    assert _same_frame(stiffen(frame, 0.0), frame)


@given(equal_chain_frames(), amplitudes)
def test_stiffen_reaches_the_target_freely_rotating_ratio(frame, amplitude):
    out = stiffen(frame, amplitude)
    np.testing.assert_allclose(
        _frc_ratio(out), math.exp(amplitude) * _frc_ratio(frame), rtol=1e-9
    )


@given(equal_chain_frames(), amplitudes)
def test_stiffen_keeps_bonds_torsions_centres_and_end_to_end_directions(
    frame, amplitude
):
    out = stiffen(frame, amplitude)
    atol = 1e-9 * _scale(frame)
    np.testing.assert_allclose(
        np.linalg.norm(_bonds(out), axis=2),
        np.linalg.norm(_bonds(frame), axis=2),
        rtol=1e-10,
    )
    # Torsions are periodic: compare on the unit circle.
    np.testing.assert_allclose(
        np.exp(1j * _torsions(out)), np.exp(1j * _torsions(frame)), atol=1e-7
    )
    np.testing.assert_allclose(
        _chains(out).mean(axis=1), _chains(frame).mean(axis=1), atol=atol
    )
    r_in, r_out = (c[:, -1] - c[:, 0] for c in (_chains(frame), _chains(out)))
    cosine = np.sum(r_in * r_out, axis=1) / (
        np.linalg.norm(r_in, axis=1) * np.linalg.norm(r_out, axis=1)
    )
    np.testing.assert_allclose(cosine, 1.0, atol=1e-9)
    assert out.box == frame.box and out.topology == frame.topology
    assert out.velocities is None or amplitude == 0.0


@given(equal_chain_frames(), amplitudes)
def test_stiffen_and_its_inverse_return_the_frame(frame, amplitude):
    back = stiffen(stiffen(frame, amplitude), -amplitude)
    np.testing.assert_allclose(_chains(back), _chains(frame), atol=1e-7 * _scale(frame))


@pytest.mark.parametrize("amplitude", [-0.3, 0.1, 0.4])
def test_stiffened_freely_rotating_chains_follow_the_closed_form(amplitude):
    """T4: a freely rotating chain stays one, at the cosine of the target ratio."""
    c = 0.3
    frame = freely_rotating_frame((40,) * 400, c, seed=4)
    out = stiffen(frame, amplitude)
    ratio = math.exp(amplitude) * (1 + c) / (1 - c)
    c_new = (ratio - 1) / (ratio + 1)
    np.testing.assert_allclose(_bend_cosines(out), c_new, atol=1e-12)
    for n in (1, 5, 20, 39):
        values = per_chain_msid(out, n)
        error = values.std(ddof=1) / math.sqrt(values.size)
        assert abs(values.mean() - frc_msid(n, c_new)) < 4.0 * error + 1e-12


@pytest.mark.parametrize(
    ("amplitude", "match"),
    [
        (float("nan"), "amplitude"),
        (float("inf"), "amplitude"),
        (True, "amplitude"),
        ("0.1", "amplitude"),
        (50.0, "out of reach"),
        (-50.0, "out of reach"),
    ],
)
def test_stiffen_refuses_bad_amplitudes(amplitude, match):
    frame = freely_rotating_frame((6,) * 3, 0.3, seed=5)
    with pytest.raises(ValidationError, match=match):
        stiffen(frame, amplitude)


def test_stiffen_refuses_chains_without_bond_angles():
    frame = freely_rotating_frame((2,) * 3, 0.3, seed=6)
    with pytest.raises(ValidationError, match="three beads"):
        stiffen(frame, 0.1)


def test_stiffen_is_deterministic():
    frame = freely_rotating_frame((8,) * 5, 0.2, seed=7)
    assert _same_frame(stiffen(frame, 0.2), stiffen(frame, 0.2))


def test_operators_return_chain_configurations():
    frame = freely_rotating_frame((6,) * 3, 0.3, seed=8)
    assert isinstance(align(frame, 0.1), ChainConfiguration)
    assert isinstance(stiffen(frame, 0.1), ChainConfiguration)
