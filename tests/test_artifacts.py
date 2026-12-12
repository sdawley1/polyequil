import math

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.artifacts import _with_positions, align, stiffen
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import UNIT_SYSTEMS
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
    atol = 1e-12 * _scale(frame)
    np.testing.assert_allclose(
        _chains(out).mean(axis=1), _chains(frame).mean(axis=1), atol=atol
    )
    factors = stretch_factors(0.2)
    np.testing.assert_allclose(_bonds(out), _bonds(frame) * factors, atol=atol)


@given(st.integers(0, 2**32 - 1), stretches, axes)
def test_align_in_the_chains_frame_keeps_box_and_centres(seed, stretch, axis):
    frame = freely_rotating_frame((8,) * 5, 0.3, seed=seed, box_length=100.0)
    out = align(frame, stretch, axis=axis, frame="chains")
    atol = 1e-12 * _scale(frame)
    assert out.box == frame.box
    np.testing.assert_allclose(
        _chains(out).mean(axis=1), _chains(frame).mean(axis=1), atol=atol
    )
    expected = _bonds(frame) * stretch_factors(stretch, axis)
    np.testing.assert_allclose(_bonds(out), expected, atol=atol)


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


def _centres(frame):
    """Centre of mass of every chain (equal masses), shape (n_chains, 3)."""
    return _chains(frame).mean(axis=1)


def _straight_angle_frame():
    """One chain with an exactly straight bond angle (the D-063 repro)."""
    steps = [[1, 0, 0], [0.3, 0.95, 0.1], [0.3, 0.95, 0.1], [0.2, -0.5, 0.8]]
    steps += [[0.9, 0.1, -0.3]]
    x = np.cumsum(np.vstack([[0.0, 0.0, 0.0], steps]), axis=0)
    box = Box(lo=[-50.0] * 3, lengths=[100.0] * 3)
    return frame_from_unwrapped(x, linear_chains([len(x)]), box)


def _rotation(vector):
    """The rotation matrix about ``vector`` by its length (Rodrigues)."""
    angle = float(np.linalg.norm(vector))
    k = np.cross(np.eye(3), vector / angle)
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


@given(equal_chain_frames())
def test_stiffen_at_zero_returns_the_frame_unchanged(frame):
    assert _same_frame(stiffen(frame, 0.0), frame)


@given(equal_chain_frames(), amplitudes)
def test_stiffen_reaches_the_target_ratio(frame, amplitude):
    out = stiffen(frame, amplitude)
    np.testing.assert_allclose(
        _frc_ratio(out), math.exp(amplitude) * _frc_ratio(frame), rtol=1e-9
    )


@given(equal_chain_frames(), amplitudes)
def test_stiffen_keeps_bonds_torsions_and_centres(frame, amplitude):
    out = stiffen(frame, amplitude)
    np.testing.assert_allclose(
        np.linalg.norm(_bonds(out), axis=2),
        np.linalg.norm(_bonds(frame), axis=2),
        rtol=1e-10,
    )
    # Torsions are periodic: compare on the unit circle.
    np.testing.assert_allclose(
        np.exp(1j * _torsions(out)), np.exp(1j * _torsions(frame)), atol=1e-9
    )
    np.testing.assert_allclose(
        _centres(out), _centres(frame), atol=1e-10 * _scale(frame)
    )
    assert out.box == frame.box and out.topology == frame.topology


@given(equal_chain_frames(), amplitudes, st.integers(0, 2**32 - 1))
def test_stiffen_places_each_chain_closest_to_where_it_was(frame, amplitude, seed):
    """The rigid fit is least squares: no small rigid motion brings a chain closer."""
    old, new = _chains(frame), _chains(stiffen(frame, amplitude))
    rng = np.random.default_rng(seed)
    for chain in range(old.shape[0]):
        best = np.sum((new[chain] - old[chain]) ** 2)
        centre = new[chain].mean(axis=0)
        for _ in range(5):
            turn = _rotation(rng.normal(scale=1e-3, size=3))
            moved = (
                (new[chain] - centre) @ turn.T + centre + rng.normal(scale=1e-3, size=3)
            )
            assert np.sum((moved - old[chain]) ** 2) >= best - 1e-9 * (1 + best)


@given(equal_chain_frames(), amplitudes)
@example(frame=_straight_angle_frame(), amplitude=0.3)  # D-063 repro
@example(frame=_straight_angle_frame(), amplitude=-0.5)
def test_stiffen_and_its_inverse_return_the_frame(frame, amplitude):
    back = stiffen(stiffen(frame, amplitude), -amplitude)
    np.testing.assert_allclose(
        _chains(back), _chains(frame), atol=1e-10 * _scale(frame)
    )


@given(equal_chain_frames(), st.sampled_from([0.0, 0.3]))
def test_operators_store_positions_inside_the_box(frame, amount):
    for out in (align(frame, amount), stiffen(frame, amount)):
        assert np.all(out.positions >= out.box.lo)
        assert np.all(out.positions < out.box.hi)


def test_stiffened_freely_rotating_chains_follow_the_closed_form():
    """T4: a freely rotating chain stays one, at the target cosine."""
    c, amplitude, n_beads = 0.3, 0.2, 40
    frame = freely_rotating_frame((n_beads,) * 2000, c, seed=4)
    out = stiffen(frame, amplitude)
    ratio = math.exp(amplitude) * (1 + c) / (1 - c)
    c_new = (ratio - 1) / (ratio + 1)
    np.testing.assert_allclose(_bend_cosines(out), c_new, atol=1e-12)
    for n in (1, 2, 5, 10, 20, 39):
        msid = per_chain_msid(out, n)
        error = msid.std(ddof=1) / math.sqrt(msid.size)
        assert abs(msid.mean() - frc_msid(n, c_new)) < 4.0 * error + 1e-12


def test_regression_D062_the_fit_moves_long_chains_less():
    """D-062: restoring the end-to-end direction moved N = 500 beads 5.1 sigma rms."""
    frame = freely_rotating_frame(
        (500,) * 100, 0.3, seed=11, bond=0.965, box_length=200.0
    )
    moved = stiffen(frame, 0.1).unwrapped() - frame.unwrapped()
    assert math.sqrt(np.mean(np.sum(moved**2, axis=1))) < 4.0


def test_regression_D063_a_straight_angle_round_trips():
    """D-063: next to a straight angle the round trip was off by 3.4e-3 sigma."""
    frame = _straight_angle_frame()
    back = stiffen(stiffen(frame, 0.3), -0.3)
    np.testing.assert_allclose(back.unwrapped(), frame.unwrapped(), atol=1e-10)


@pytest.mark.parametrize(
    ("steps", "amplitude", "match"),
    [
        ([[0, 0, 1]] * 3, 0.1, "straight"),
        ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], 1e3, "amplitude"),
        ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], 0.1, "zero length"),
        ([[1, 0, 0], [-1, 0, 0], [0, 1, 0]], 0.1, "folded"),
    ],
)
def test_regression_D064_bad_cells_raise_validation_errors(steps, amplitude, match):
    """D-064: ZeroDivisionError, OverflowError and a NaN message before."""
    x = np.cumsum(np.vstack([[0.0, 0.0, 0.0], steps]), axis=0)
    box = Box(lo=[-50.0] * 3, lengths=[100.0] * 3)
    frame = frame_from_unwrapped(x, linear_chains([len(x)]), box)
    with pytest.raises(ValidationError, match=match):
        stiffen(frame, amplitude)


def test_regression_D065_positions_stay_below_the_upper_face():
    """D-065: an unwrapped -1e-17 was stored as lo + L with image -1."""
    box = Box(lo=[0.0] * 3, lengths=[3.0] * 3)
    frame = frame_from_unwrapped(
        np.array([[0.5, 0.0, 0.0], [1.47, 0.0, 0.0]]), linear_chains([2]), box
    )
    out = _with_positions(frame, np.array([[[-1e-17, 0, 0], [0.97, 0, 0]]]), box)
    assert np.all(out.positions < box.hi) and np.all(out.positions >= box.lo)
    np.testing.assert_allclose(out.unwrapped()[0], [-1e-17, 0, 0], atol=1e-15)


@given(
    st.sampled_from(["straight", "zero length", "folded", "amplitude"]),
    st.integers(3, 12),
    st.integers(0, 2**32 - 1),
)
@example(kind="straight", n_beads=4, seed=0)  # D-064 repro: ZeroDivisionError
@example(kind="amplitude", n_beads=4, seed=0)  # D-064 repro: OverflowError
def test_stiffen_refuses_degenerate_cells_by_name(kind, n_beads, seed):
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(n_beads - 1, 3))
    steps /= np.linalg.norm(steps, axis=1, keepdims=True)
    amplitude = 0.1
    where = int(rng.integers(0, n_beads - 2))
    if kind == "straight":
        steps[:] = steps[0]
    elif kind == "zero length":
        steps[where] = 0.0
    elif kind == "folded":
        steps[where + 1] = -steps[where]
    else:
        amplitude = 1e3
    x = np.cumsum(np.vstack([[0.0, 0.0, 0.0], steps]), axis=0)
    box = Box(lo=[-50.0] * 3, lengths=[100.0] * 3)
    frame = frame_from_unwrapped(x, linear_chains([n_beads]), box)
    with pytest.raises(ValidationError, match=kind):
        stiffen(frame, amplitude)


@given(
    equal_chain_frames(min_beads=2),
    st.floats(-1e-12, 1e-12, allow_subnormal=False),
)
@example(
    frame=frame_from_unwrapped(
        np.array([[0.5, 0.0, 0.0], [1.47, 0.0, 0.0]]),
        linear_chains([2]),
        Box(lo=np.zeros(3), lengths=np.full(3, 3.0)),
    ),
    nudge=-1e-17,
)  # D-065 repro
def test_stored_positions_stay_inside_the_box_at_its_faces(frame, nudge):
    """Beads put a hair off a face are stored in [lo, hi), unwrapped within an ulp."""
    chains = _chains(frame).copy()
    chains[0, 0] = frame.box.lo + nudge
    chains[0, -1] = frame.box.hi + nudge
    out = _with_positions(frame, chains, frame.box)
    assert np.all(out.positions >= out.box.lo) and np.all(out.positions < out.box.hi)
    np.testing.assert_allclose(
        out.unwrapped(), chains.reshape(-1, 3), rtol=0, atol=4e-16 * _scale(frame)
    )


@given(
    equal_chain_frames(min_beads=2), st.sampled_from(sorted(set(UNIT_SYSTEMS) - {"lj"}))
)
@example(
    frame=frame_from_unwrapped(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]]),
        linear_chains([2]),
        Box(lo=np.zeros(3), lengths=np.full(3, 100.0)),
    ),
    units="real",
)  # D-066 repro
def test_align_needs_a_bond_limit_outside_lj_units(frame, units):
    other = ChainConfiguration(
        frame.box,
        frame.positions,
        frame.images,
        frame.topology,
        frame.step,
        frame.time,
        units=units,
    )
    with pytest.raises(ValidationError, match="max_bond"):
        align(other, 0.01)
    assert align(other, 0.01, max_bond=1e6).units == units


def test_regression_D066_other_units_need_an_explicit_bond_limit():
    """D-066: real-units frames were held to the Kremer-Grest 1.5 sigma."""
    box = Box(lo=[0.0] * 3, lengths=[100.0] * 3)
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.6], [0.0, 1.5, 2.2]])
    frame = frame_from_unwrapped(x, linear_chains([3]), box, units="real")
    with pytest.raises(ValidationError, match="max_bond"):
        align(frame, 0.01)
    assert align(frame, 0.01, max_bond=3.0).units == "real"
    # stiffen keeps every bond length, so it needs no limit in any units.
    assert stiffen(frame, 0.01).units == "real"


@pytest.mark.parametrize(
    ("amplitude", "match"),
    [
        (float("nan"), "amplitude"),
        (float("inf"), "amplitude"),
        (True, "amplitude"),
        ("0.1", "amplitude"),
        (50.0, "amplitude"),
        (-50.0, "amplitude"),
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
    frame = freely_rotating_frame((20,) * 5, 0.2, seed=7)
    assert _same_frame(stiffen(frame, 0.2), stiffen(frame, 0.2))


def test_operators_return_chain_configurations():
    frame = freely_rotating_frame((6,) * 3, 0.3, seed=8)
    assert isinstance(align(frame, 0.1), ChainConfiguration)
    assert isinstance(stiffen(frame, 0.1), ChainConfiguration)
