import itertools

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from polyequil.box import Box
from polyequil.errors import ValidationError
from polyequil.reciprocal import collective_amplitudes, reciprocal_shells, shell_mean
from tests.conftest import naive_amplitudes

CUBE = Box(lo=np.zeros(3), lengths=np.full(3, 5.0))
BRICK = Box(lo=np.array([-1.0, 0.5, 2.0]), lengths=np.array([4.0, 5.0, 7.0]))


def _brute_force_modes(box, k_max, include_zero):
    n_max = np.floor(k_max * box.lengths / (2 * np.pi)).astype(int)
    out = []
    for n in itertools.product(*(range(-m, m + 1) for m in n_max)):
        k = np.linalg.norm(2 * np.pi * np.array(n) / box.lengths)
        positive = next((c > 0 for c in n if c != 0), include_zero)
        if positive and k <= k_max * (1 + 1e-12):
            out.append((k, n))
    return out


@pytest.mark.parametrize("box", [CUBE, BRICK])
@pytest.mark.parametrize("include_zero", [False, True])
def test_shells_match_brute_force_enumeration(box, include_zero):
    shells = reciprocal_shells(box, 4.0, include_zero=include_zero)
    expected = _brute_force_modes(box, 4.0, include_zero)
    assert shells.modes.shape == (len(expected), 3)
    assert sorted(map(tuple, shells.modes)) == sorted(n for _, n in expected)
    k_of_mode = np.linalg.norm(2 * np.pi * shells.modes / box.lengths, axis=1)
    np.testing.assert_allclose(
        shells.shell_k[shells.shell_index], k_of_mode, rtol=1e-12
    )
    assert np.all(np.diff(shells.shell_k) > 0)
    assert shells.shell_counts.sum() == len(expected)
    assert shells.includes_zero == include_zero
    assert (shells.shell_k[0] == 0.0) == include_zero


def test_half_space_holds_no_opposite_pair():
    modes = {tuple(m) for m in reciprocal_shells(BRICK, 6.0, include_zero=False).modes}
    assert all(tuple(-np.array(m)) not in modes for m in modes)


def test_cubic_shell_degeneracies():
    shells = reciprocal_shells(CUBE, 2 * np.pi / 5.0 * 1.5, include_zero=False)
    # |n|^2 = 1 (3 half-space modes) and |n|^2 = 2 (6 half-space modes)
    np.testing.assert_array_equal(shells.shell_counts, [3, 6])


def test_invalid_k_max_raises():
    with pytest.raises(ValidationError, match="k_max"):
        reciprocal_shells(CUBE, -1.0, include_zero=False)
    with pytest.raises(ValidationError, match="no reciprocal"):
        reciprocal_shells(CUBE, 0.5, include_zero=False)


def _same_shells(a, b):
    return all(
        np.array_equal(getattr(a, name), getattr(b, name))
        for name in ("modes", "shell_index", "shell_k", "shell_counts")
    )


def test_regression_D201_numpy_scalar_k_max_is_accepted_and_bool_refused():
    """D-201: np.int64(2) was refused as not positive; True passed as k_max = 1."""
    assert _same_shells(
        reciprocal_shells(CUBE, np.int64(2), include_zero=False),
        reciprocal_shells(CUBE, 2.0, include_zero=False),
    )
    assert _same_shells(
        reciprocal_shells(CUBE, np.float32(1.5), include_zero=True),
        reciprocal_shells(CUBE, float(np.float32(1.5)), include_zero=True),
    )
    for flag in (True, np.True_):
        with pytest.raises(ValidationError, match="k_max"):
            reciprocal_shells(CUBE, flag, include_zero=False)


@given(
    st.sampled_from([int, float, np.int32, np.int64, np.float32, np.float64]),
    st.sampled_from([2, 3]),
)
@example(np.int64, 2)
def test_k_max_of_any_real_scalar_type_gives_the_float_shells(kind, value):
    """D-201: the type of a valid k_max does not change the shells."""
    assert _same_shells(
        reciprocal_shells(BRICK, kind(value), include_zero=False),
        reciprocal_shells(BRICK, float(value), include_zero=False),
    )


def test_regression_D202_k_max_on_an_axis_shell_keeps_the_whole_shell():
    """D-202: 5 (2 pi / 36.84) rounds one ulp low, and the (5, 0, 0) mode was lost."""
    box = Box(lo=np.zeros(3), lengths=np.full(3, 36.84))
    k_max = 5 * (2 * np.pi / 36.84)
    assert _same_shells(
        reciprocal_shells(box, k_max, include_zero=False),
        reciprocal_shells(box, k_max * (1 + 1e-9), include_zero=False),
    )
    edge = 3 * (2 * np.pi / 20.0) * (1 - 1e-13)  # within the slack below the shell
    box20 = Box(lo=np.zeros(3), lengths=np.full(3, 20.0))
    assert _same_shells(
        reciprocal_shells(box20, edge, include_zero=False),
        reciprocal_shells(box20, edge * (1 + 1e-9), include_zero=False),
    )


@given(
    st.sampled_from([17.3, 18.0, 20.0, 22.0, 25.0, 31.7, 36.84]),
    st.integers(1, 6),
    st.sampled_from(["n * 2 pi / L", "2 pi n / L", "n * (2 pi / L)"]),
)
@example(36.84, 5, "n * (2 pi / L)")
def test_a_k_max_spelled_as_an_axis_shell_keeps_every_mode_of_it(length, n, spelling):
    """D-202: every spelling of n 2 pi / L selects the whole shell."""
    k_max = {
        "n * 2 pi / L": n * 2 * np.pi / length,
        "2 pi n / L": 2 * np.pi * n / length,
        "n * (2 pi / L)": n * (2 * np.pi / length),
    }[spelling]
    box = Box(lo=np.zeros(3), lengths=np.full(3, length))
    assert _same_shells(
        reciprocal_shells(box, k_max, include_zero=False),
        reciprocal_shells(box, k_max * (1 + 1e-9), include_zero=False),
    )


def test_regression_D331_a_huge_k_max_is_refused_before_allocating():
    """D-331: the mode count overflowed int64 and went negative, so the guard
    passed and the mode grid was allocated (an OOM kill on the CI runner)."""
    box = Box(lo=np.zeros(3), lengths=np.array([6.0, 7.0, 8.0]))
    with pytest.raises(ValidationError, match="modes"):
        reciprocal_shells(box, 1e6, include_zero=True)


@given(
    k_max=st.floats(1e3, 1e300, allow_nan=False, allow_infinity=False),
    side=st.floats(1.0, 1e3),
    include_zero=st.booleans(),
)
@example(k_max=1e6, side=6.0, include_zero=True)
@example(k_max=1e9, side=8.0, include_zero=False)
def test_every_k_max_beyond_the_mode_limit_is_refused(k_max, side, include_zero):
    """D-331: past MAX_DIRECT_MODES the refusal holds for any magnitude."""
    box = Box(lo=np.zeros(3), lengths=np.full(3, side))
    with pytest.raises(ValidationError, match="modes"):
        reciprocal_shells(box, k_max, include_zero=include_zero)


def test_zero_only_when_k_max_is_below_the_first_shell():
    shells = reciprocal_shells(CUBE, 0.0, include_zero=True)
    np.testing.assert_array_equal(shells.modes, [[0, 0, 0]])
    np.testing.assert_array_equal(shells.shell_counts, [1])


coords = st.floats(-30, 30, allow_nan=False, allow_subnormal=False)


@given(
    hnp.arrays(np.float64, st.tuples(st.integers(1, 40), st.just(3)), elements=coords),
    st.integers(1, 3),
    st.integers(0, 2**32 - 1),
)
def test_amplitudes_match_a_naive_exponential_sum(positions, c, seed):
    weights = np.random.default_rng(seed).normal(size=(positions.shape[0], c))
    modes = reciprocal_shells(BRICK, 5.0, include_zero=True).modes
    got = collective_amplitudes(positions, weights, BRICK, modes)
    want = naive_amplitudes(positions, weights, BRICK, modes)
    scale = np.abs(weights).sum()
    np.testing.assert_allclose(got, want, atol=1e-9 * scale)


@given(st.integers(0, 2**32 - 1), st.integers(-3, 3))
def test_intensity_invariant_under_translation_images_and_relabelling(seed, shift):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-5, 10, size=(30, 3))
    modes = reciprocal_shells(BRICK, 5.0, include_zero=False).modes
    base = np.abs(collective_amplitudes(x, None, BRICK, modes)) ** 2
    moved = x + rng.normal(size=3)
    images = x + rng.integers(-2, 3, size=x.shape) * BRICK.lengths * shift
    permuted = x[rng.permutation(len(x))]
    for other in (moved, images, permuted):
        got = np.abs(collective_amplitudes(other, None, BRICK, modes)) ** 2
        np.testing.assert_allclose(got, base, atol=1e-8 * len(x) ** 2)


def test_shell_mean_averages_modes_of_each_shell():
    shells = reciprocal_shells(CUBE, 2 * np.pi / 5.0 * 1.5, include_zero=False)
    per_mode = np.arange(shells.modes.shape[0], dtype=float)
    expected = [per_mode[shells.shell_index == s].mean() for s in range(2)]
    np.testing.assert_allclose(shell_mean(per_mode, shells), expected)
    stacked = np.stack([per_mode, 2 * per_mode], axis=1)
    np.testing.assert_allclose(
        shell_mean(stacked, shells)[:, 1], 2 * np.array(expected)
    )


@pytest.mark.parametrize(
    ("positions", "weights", "match"),
    [
        (np.zeros((2, 2)), None, "positions"),
        (np.full((2, 3), np.nan), None, "positions"),
        (np.zeros((2, 3)), np.ones(2), "weights"),
        (np.zeros((2, 3)), np.ones((3, 1)), "weights"),
    ],
)
def test_amplitude_documented_errors_are_raised(positions, weights, match):
    """Every condition in the collective_amplitudes Raises section (D-003)."""
    modes = reciprocal_shells(CUBE, 2.0, include_zero=False).modes
    with pytest.raises(ValidationError, match=match):
        collective_amplitudes(positions, weights, CUBE, modes)


def test_regression_D005_misshapen_modes_raise_validation_error():
    """D-005: a bad ``modes`` shape raises ValidationError, not AssertionError."""
    positions = np.zeros((2, 3))
    box = Box(np.zeros(3), np.full(3, 5.0))
    with pytest.raises(ValidationError, match="modes"):
        collective_amplitudes(positions, None, box, np.array([[1, 0]]))  # the repro
    with pytest.raises(ValidationError, match="modes"):
        collective_amplitudes(positions, None, box, np.array([1, 0, 0]))  # 1-D edge


@given(
    st.one_of(
        st.tuples(st.integers(0, 4)),
        st.tuples(st.integers(0, 4), st.sampled_from([1, 2, 4, 5])),
        st.tuples(st.integers(0, 3), st.integers(0, 3), st.just(3)),
    )
)
@example((1, 2))  # D-005 repro
def test_modes_of_any_shape_but_m_by_3_raise_validation_error(shape):
    modes = np.zeros(shape, dtype=np.int64)
    with pytest.raises(ValidationError, match="modes"):
        collective_amplitudes(np.zeros((2, 3)), None, CUBE, modes)


def test_regression_D261_no_modes_give_an_empty_sum():
    """D-261: an empty ``modes`` raised NumPy's bare ValueError, not a (0, c) sum."""
    modes = np.zeros((0, 3), dtype=np.int64)
    got = collective_amplitudes(np.zeros((2, 3)), None, CUBE, modes)  # the repro
    assert got.shape == (0, 1)
    assert got.dtype == np.complex128
    weights = np.ones((5, 2))
    got = collective_amplitudes(np.ones((5, 3)), weights, CUBE, modes)  # c = 2 edge
    assert got.shape == (0, 2)


@given(
    hnp.arrays(np.float64, st.tuples(st.integers(0, 6), st.just(3)), elements=coords),
    st.integers(1, 3),
    st.integers(0, 4),
)
@example(np.zeros((2, 3)), 1, 0)  # D-261 repro
def test_amplitudes_of_any_mode_count_match_the_naive_sum(positions, c, m):
    weights = np.ones((positions.shape[0], c))
    modes = reciprocal_shells(BRICK, 5.0, include_zero=True).modes[:m]
    got = collective_amplitudes(positions, weights, BRICK, modes)
    assert got.shape == (m, c)
    np.testing.assert_allclose(
        got,
        naive_amplitudes(positions, weights, BRICK, modes),
        atol=1e-9 * (1 + len(positions)),
    )
