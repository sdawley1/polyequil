"""Tests for the mean-squared displacement and end-to-end autocorrelation."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import END_TO_END_AUTOCORRELATION, IMAGES_FROM_BONDS, MSD
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.io.hdf5 import TrajectoryWriter
from polyequil.observables import end_to_end_autocorrelation, msd
from polyequil.topology import linear_chains
from tests.conftest import window_from_unwrapped
from tests.strategies import diffusing_windows

BOX = Box(lo=np.zeros(3), lengths=np.array([6.0, 7.0, 8.0]))
KINDS = ("g1", "g2", "g3")


# ============================================================
# INDEPENDENT REFERENCE: a brute-force loop over origins and beads
# ============================================================


def brute_force(unwrapped, topology, times, lags, kind, subtract_drift=True):
    """Return g1, g2 or g3 at each lag by explicit loops (no vectorization)."""
    n_frames, n = unwrapped.shape[:2]
    lengths = topology.chain_lengths
    values = []
    for lag in lags:
        total, pairs = 0.0, 0
        for a in range(n_frames):
            for b in range(n_frames):
                if abs(times[b] - times[a] - lag) > 1e-9 * max(1.0, abs(times[-1])):
                    continue
                pairs += 1
                total += _pair_value(
                    unwrapped, topology, lengths, a, b, kind, n, subtract_drift
                )
        values.append(total / pairs)
    return np.array(values)


def _pair_value(x, topology, lengths, a, b, kind, n, subtract_drift):
    def position(frame, i):
        r = x[frame, i].copy()
        if subtract_drift:
            r -= sum(x[frame, j] for j in range(n)) / n
        return r

    def centre(frame, c):
        beads = [i for i in range(n) if topology.chain_id[i] == c]
        return sum(position(frame, i) for i in beads) / lengths[c]

    if kind == "g3":
        return (
            sum(
                float(np.sum((centre(b, c) - centre(a, c)) ** 2))
                for c in range(topology.n_chains)
            )
            / topology.n_chains
        )
    total = 0.0
    for i in range(n):
        d = position(b, i) - position(a, i)
        if kind == "g2":
            c = topology.chain_id[i]
            d = d - (centre(b, c) - centre(a, c))
        total += float(np.sum(d**2))
    return total / n


# ============================================================
# EXACT REFERENCES
# ============================================================


@pytest.mark.parametrize("kind", KINDS)
def test_static_frames_give_zero(kind):
    top = linear_chains([3, 2])
    rng = np.random.default_rng(1)
    x = np.repeat(rng.uniform(0, 6, size=(1, 5, 3)), 4, axis=0)
    window = window_from_unwrapped(x, top, BOX, [0.0, 1.0, 2.0, 3.0])
    result = msd(window, lags=[0.0, 1.0, 3.0], kind=kind)
    assert result.values.tolist() == [0.0, 0.0, 0.0]
    corr = end_to_end_autocorrelation(window, lags=[0.0, 2.0])
    np.testing.assert_allclose(corr.values, [1.0, 1.0], rtol=1e-15)


@pytest.mark.parametrize("subtract_drift", [False, True])
def test_ballistic_motion_on_a_non_uniform_grid_is_exact(subtract_drift):
    rng = np.random.default_rng(2)
    top = linear_chains([4, 4, 3])
    v = rng.normal(size=(11, 3))
    times = np.array([0.0, 0.5, 1.0, 1.5, 2.5, 4.5])
    x = rng.uniform(0, 6, size=(11, 3)) + times[:, None, None] * v
    window = window_from_unwrapped(x, top, BOX, times)
    lags = [0.5, 1.0, 2.0, 3.0, 4.5]
    result = msd(window, lags=lags, subtract_drift=subtract_drift)
    u = v - v.mean(axis=0) if subtract_drift else v
    expected = np.mean(np.sum(u**2, axis=1)) * np.square(lags)
    np.testing.assert_allclose(result.values, expected, rtol=1e-12)
    assert result.auxiliary["origin_counts"].tolist() == [3, 3, 2, 1, 1]


def test_rigid_translation_depends_only_on_whether_drift_is_subtracted():
    top = linear_chains([3, 3, 2])
    rng = np.random.default_rng(3)
    d = np.array([0.7, -2.5, 9.1])
    x = rng.uniform(0, 6, size=(1, 8, 3)) + np.arange(3)[:, None, None] * d
    window = window_from_unwrapped(x, top, BOX, [0.0, 1.0, 2.0])
    raw = {k: msd(window, lags=[1.0, 2.0], kind=k, subtract_drift=False) for k in KINDS}
    expected = float(d @ d) * np.array([1.0, 4.0])
    np.testing.assert_allclose(raw["g1"].values, expected, rtol=1e-12)
    np.testing.assert_allclose(raw["g3"].values, expected, rtol=1e-12)
    np.testing.assert_allclose(raw["g2"].values, 0.0, atol=1e-12)
    for kind in KINDS:
        removed = msd(window, lags=[1.0, 2.0], kind=kind)
        np.testing.assert_allclose(removed.values, 0.0, atol=1e-12)


def test_independent_gaussian_steps_give_three_s2_j():
    """E[g1(j)] = 3 s^2 j; g3 = 3 s^2 j / N for N independent beads per chain."""
    rng = np.random.default_rng(4)
    n_chains, n_per, s = 600, 4, 0.3
    top = linear_chains([n_per] * n_chains)
    x = np.cumsum(s * rng.normal(size=(9, n_chains * n_per, 3)), axis=0)
    window = window_from_unwrapped(x, top, BOX, np.arange(9.0))
    lags = np.array([1.0, 2.0, 5.0, 8.0])
    g1 = msd(window, lags=lags.tolist(), subtract_drift=False).values
    g3 = msd(window, lags=lags.tolist(), kind="g3", subtract_drift=False).values
    # |d|^2 / sigma^2 is chi^2_3 (variance 6); averaging over origins can only
    # shrink the variance of one origin's mean over the independent beads.
    expected1 = 3 * s**2 * lags
    np.testing.assert_array_less(
        np.abs(g1 - expected1), 5 * np.sqrt(6 / (n_chains * n_per)) * s**2 * lags
    )
    expected3 = expected1 / n_per
    np.testing.assert_array_less(
        np.abs(g3 - expected3), 5 * np.sqrt(6 / n_chains) * s**2 * lags / n_per
    )


def test_rigid_rotation_of_planar_chains_about_their_centres():
    """g3 = 0, C_ee(k) = cos(k phi), g2 = 2 <r^2> (1 - cos(k phi)) about z."""
    rng = np.random.default_rng(5)
    top = linear_chains([5, 4, 6])
    phi = 0.3
    flat = rng.normal(size=(15, 3))
    flat[:, 2] = 0.0
    starts, lengths = top.chain_starts, top.chain_lengths
    centred = flat - np.repeat(
        np.add.reduceat(flat, starts) / lengths[:, None], lengths, axis=0
    )
    offsets = np.repeat(rng.uniform(0, 6, size=(3, 3)), lengths, axis=0)
    frames = []
    for k in range(4):
        c, s = np.cos(k * phi), np.sin(k * phi)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        frames.append(centred @ rotation.T + offsets)
    window = window_from_unwrapped(np.stack(frames), top, BOX, [0.0, 1.0, 2.0, 3.0])
    lags = [1.0, 2.0, 3.0]
    angles = phi * np.array(lags)
    np.testing.assert_allclose(msd(window, lags=lags, kind="g3").values, 0, atol=1e-12)
    r2 = np.mean(np.sum(centred**2, axis=1))
    g2 = msd(window, lags=lags, kind="g2").values
    np.testing.assert_allclose(g2, 2 * r2 * (1 - np.cos(angles)), rtol=1e-12)
    corr = end_to_end_autocorrelation(window, lags=lags).values
    np.testing.assert_allclose(corr, np.cos(angles), rtol=1e-12)


def test_inner_beads_ignore_moving_ends():
    """Kremer-Grest g1 over the inner beads: ends that move do not count."""
    top = linear_chains([5, 5])
    base = np.repeat(BOX.lo + np.linspace(1, 5, 10)[:, None], 1, axis=1) * np.ones(3)
    x = np.stack([base, base.copy()])
    x[1, [0, 4, 5, 9]] += [1.0, 0.0, 0.0]
    window = window_from_unwrapped(x, top, BOX, [0.0, 1.0])
    assert msd(window, lags=[1.0], inner=3, subtract_drift=False).values == [0.0]
    whole = msd(window, lags=[1.0], subtract_drift=False).values
    np.testing.assert_allclose(whole, [0.4], rtol=1e-12)
    every = msd(window, lags=[1.0], inner=5, subtract_drift=False).values
    np.testing.assert_allclose(every, whole, rtol=1e-15)


def test_replica_error_bars_come_from_the_spread_of_replicas(tmp_path):
    """Two ballistic replicas: mean and standard error across replicas only."""
    top = linear_chains([2])
    box = Box(np.zeros(3), np.full(3, 10.0))
    paths = []
    for r, speed in enumerate([1.0, 3.0]):
        path = tmp_path / f"rep{r}.h5"
        with TrajectoryWriter(path, top, {"dt": 0.01}) as writer:
            for t in range(4):
                # one bead moves at +speed, the other at -speed along x
                x = np.array([[5.0 + speed * t, 5, 5], [5.0 - speed * t, 5, 5]])
                images = box.image_flags(x).astype(np.int32)
                frame = ChainConfiguration(
                    box, x - images * box.lengths, images, top, 100 * t, float(t)
                )
                writer.append(frame)
        paths.append(path)
    result = TrajectoryEnsemble(paths).evaluate_windows(
        msd, windows=[(0.0, 3.0)], lags=[1.0, 2.0]
    )
    # replica values speed^2 lag^2: (1, 9) at lag 1, (4, 36) at lag 2
    np.testing.assert_allclose(result.mean[0], [5.0, 20.0], rtol=1e-12)
    np.testing.assert_allclose(result.standard_error[0], [4.0, 16.0], rtol=1e-12)


def test_result_records_the_convention_and_lag_axis():
    top = linear_chains([2])
    x = np.tile([1.0, 2.0, 3.0], (3, 2, 1))
    x[:, 1, 0] += 1.0
    window = window_from_unwrapped(x, top, BOX, [0.0, 5.0, 10.0])
    result = msd(window, lags=[10.0, 0.0])
    assert result.coordinates.names() == ("lag",)
    assert result.coordinates.axes[0][1].tolist() == [10.0, 0.0]
    assert result.convention["msd"] == MSD
    assert result.convention["kind"] == "g1"
    assert result.convention["units"] == "sigma^2"
    assert result.convention["lag_units"] == "tau"
    corr = end_to_end_autocorrelation(window, lags=[0.0])
    assert corr.convention["correlation"] == END_TO_END_AUTOCORRELATION


# ============================================================
# PROPERTIES
# ============================================================


@given(diffusing_windows(), st.sampled_from(KINDS), st.booleans())
def test_equals_a_brute_force_loop_over_origins(case, kind, subtract_drift):
    window = case["window"]
    result = msd(window, lags=case["lags"], kind=kind, subtract_drift=subtract_drift)
    expected = brute_force(
        case["unwrapped"],
        window.topology,
        case["times"],
        case["lags"],
        kind,
        subtract_drift,
    )
    scale = max(1.0, float(np.max(np.abs(case["unwrapped"]))) ** 2)
    np.testing.assert_allclose(result.values, expected, rtol=1e-9, atol=1e-9 * scale)


@given(diffusing_windows(min_length=2))
def test_end_to_end_correlation_equals_a_brute_force_loop(case):
    window, x, times = case["window"], case["unwrapped"], case["times"]
    first, last = (
        window.topology.chain_starts,
        (window.topology.chain_starts + window.topology.chain_lengths - 1),
    )
    expected = []
    for lag in case["lags"]:
        product, norm = 0.0, 0.0
        for a in range(len(times)):
            for b in range(len(times)):
                if abs(times[b] - times[a] - lag) > 1e-9 * max(1.0, abs(times[-1])):
                    continue
                for i, j in zip(first, last, strict=True):
                    ra, rb = x[a, j] - x[a, i], x[b, j] - x[b, i]
                    product += float(ra @ rb)
                    norm += 0.5 * float(ra @ ra + rb @ rb)
        expected.append(product / norm)
    result = end_to_end_autocorrelation(window, lags=case["lags"])
    np.testing.assert_allclose(result.values, expected, rtol=1e-9, atol=1e-9)


@given(diffusing_windows(), st.sampled_from(KINDS), st.data())
def test_invariant_under_lattice_shifts_with_images_adjusted(case, kind, data):
    window = case["window"]
    shape = case["unwrapped"].shape
    seed = data.draw(st.integers(0, 2**32 - 1))
    shifts = np.random.default_rng(seed).integers(-3, 4, size=shape)
    moved = window_from_unwrapped(
        case["unwrapped"], window.topology, case["box"], case["times"], shifts=shifts
    )
    scale = max(1.0, float(np.max(np.abs(case["unwrapped"]))) ** 2)
    np.testing.assert_allclose(
        msd(moved, lags=case["lags"], kind=kind).values,
        msd(window, lags=case["lags"], kind=kind).values,
        rtol=1e-9,
        atol=1e-9 * scale,
    )


@given(diffusing_windows(), st.sampled_from(KINDS), st.randoms(use_true_random=False))
def test_invariant_under_relabelling_of_chains(case, kind, random):
    window = case["window"]
    top = window.topology
    order = list(range(top.n_chains))
    random.shuffle(order)
    beads = np.concatenate([np.flatnonzero(top.chain_id == c) for c in order])
    relabelled = linear_chains([int(top.chain_lengths[c]) for c in order])
    x = case["unwrapped"][:, beads]
    other = window_from_unwrapped(x, relabelled, case["box"], case["times"])
    scale = max(1.0, float(np.max(np.abs(x))) ** 2)
    np.testing.assert_allclose(
        msd(other, lags=case["lags"], kind=kind).values,
        msd(window, lags=case["lags"], kind=kind).values,
        rtol=1e-9,
        atol=1e-9 * scale,
    )


@given(
    diffusing_windows(min_length=2), st.sampled_from(KINDS), st.integers(0, 2**32 - 1)
)
def test_invariant_under_rotation(case, kind, seed):
    window = case["window"]
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    x = case["unwrapped"] @ q.T
    rotated = window_from_unwrapped(x, window.topology, case["box"], case["times"])
    scale = max(1.0, float(np.max(np.abs(x))) ** 2)
    np.testing.assert_allclose(
        msd(rotated, lags=case["lags"], kind=kind).values,
        msd(window, lags=case["lags"], kind=kind).values,
        rtol=1e-9,
        atol=1e-9 * scale,
    )
    np.testing.assert_allclose(
        end_to_end_autocorrelation(rotated, lags=case["lags"]).values,
        end_to_end_autocorrelation(window, lags=case["lags"]).values,
        rtol=1e-9,
        atol=1e-9,
    )


@given(diffusing_windows(), st.integers(1, 5), st.integers(1, 6), st.booleans())
def test_g1_is_g2_plus_g3_for_equal_chains(case, n_chains, length, subtract_drift):
    x = case["unwrapped"][:, :1].repeat(n_chains * length, axis=1)
    x = x + np.arange(n_chains * length)[None, :, None] * 0.37 * np.sin(
        np.arange(x.shape[0])[:, None, None] + np.arange(3)
    )
    top = linear_chains([length] * n_chains)
    window = window_from_unwrapped(x, top, case["box"], case["times"])
    parts = {
        k: msd(window, lags=case["lags"], kind=k, subtract_drift=subtract_drift).values
        for k in KINDS
    }
    scale = max(1.0, float(np.max(np.abs(x))) ** 2)
    np.testing.assert_allclose(
        parts["g1"], parts["g2"] + parts["g3"], rtol=1e-9, atol=1e-9 * scale
    )


@given(diffusing_windows(), st.sampled_from(KINDS))
def test_zero_at_lag_zero_and_never_negative(case, kind):
    lags = sorted({0.0, *case["lags"]})
    result = msd(case["window"], lags=lags, kind=kind)
    assert result.values[0] == 0.0
    assert np.all(result.values >= 0.0)


@given(diffusing_windows(min_length=2))
def test_end_to_end_correlation_is_one_at_lag_zero_and_bounded(case):
    lags = sorted({0.0, *case["lags"]})
    corr = end_to_end_autocorrelation(case["window"], lags=lags).values
    np.testing.assert_allclose(corr[0], 1.0, rtol=1e-12)
    assert np.all(np.abs(corr) <= 1.0 + 1e-12)


# ============================================================
# ERROR CONTRACT
# ============================================================


def _window(**overrides):
    top = linear_chains([3, 2])
    x = np.random.default_rng(6).uniform(0, 6, size=(3, 5, 3))
    kwargs = {"images_source": "dump", **overrides}
    return window_from_unwrapped(x, top, BOX, [0.0, 1.0, 2.0], **kwargs)


def test_refuses_image_flags_rebuilt_from_bonds():
    window = _window(images_source=IMAGES_FROM_BONDS)
    with pytest.raises(ValidationError, match="reconstructed_from_bonds"):
        msd(window, lags=[1.0])
    with pytest.raises(ValidationError, match="reconstructed_from_bonds"):
        end_to_end_autocorrelation(window, lags=[1.0])


@pytest.mark.parametrize(
    ("lags", "message"),
    [
        ([0.5], "lag 0.5 is not"),
        ([3.0], "lag 3 is not"),
        ([], "must not be empty"),
        ([-1.0], "lag -1"),
        ([float("nan")], "lag nan"),
        ([1.0, 1.0], "distinct"),
        ("1.0", "sequence"),
        ([True], "lag True"),
    ],
)
def test_refuses_lags_off_the_frame_grid(lags, message):
    with pytest.raises(ValidationError, match=message):
        msd(_window(), lags=lags)
    with pytest.raises(ValidationError, match=message):
        end_to_end_autocorrelation(_window(), lags=lags)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"kind": "g4"}, "kind 'g4'"),
        ({"threads": 0}, "threads"),
        ({"inner": 0}, "inner 0"),
        ({"inner": 3}, "inner 3"),
        ({"inner": 1.5}, "inner 1.5"),
        ({"inner": 1, "kind": "g3"}, "inner"),
        ({"subtract_drift": 1}, "subtract_drift"),
    ],
)
def test_refuses_bad_options(kwargs, message):
    with pytest.raises(ValidationError, match=message):
        msd(_window(), lags=[1.0], **kwargs)


def test_refuses_a_non_window_and_unordered_times():
    with pytest.raises(ValidationError, match="WindowData"):
        msd(object(), lags=[1.0])
    top = linear_chains([2])
    x = np.zeros((3, 2, 3))
    window = window_from_unwrapped(x, top, BOX, [0.0, 2.0, 1.0])
    with pytest.raises(ValidationError, match="strictly increasing"):
        msd(window, lags=[1.0])


def test_end_to_end_refuses_one_bead_chains():
    top = linear_chains([3, 1])
    x = np.random.default_rng(7).uniform(0, 6, size=(2, 4, 3))
    window = window_from_unwrapped(x, top, BOX, [0.0, 1.0])
    with pytest.raises(ValidationError, match="one bead"):
        end_to_end_autocorrelation(window, lags=[1.0])


def test_end_to_end_refuses_chains_with_no_extent():
    top = linear_chains([2])
    x = np.zeros((2, 2, 3)) + 1.0
    window = window_from_unwrapped(x, top, BOX, [0.0, 1.0])
    with pytest.raises(ValidationError, match="undefined at lag 1"):
        end_to_end_autocorrelation(window, lags=[1.0])
