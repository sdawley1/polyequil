"""Tests for the mean-squared displacement and end-to-end autocorrelation."""

import dataclasses

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import (
    END_TO_END_AUTOCORRELATION,
    IMAGES_FROM_BONDS,
    LAG_RELATIVE_TOLERANCE,
    MSD,
    MSD_KINDS,
)
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.io.hdf5 import TrajectoryWriter
from polyequil.observables import dynamics, end_to_end_autocorrelation, msd
from polyequil.topology import linear_chains
from polyequil.trajectory import WindowData
from tests.conftest import window_from_unwrapped
from tests.strategies import diffusing_windows

BOX = Box(lo=np.zeros(3), lengths=np.array([6.0, 7.0, 8.0]))
KINDS = ("g1", "g2", "g3")


# ============================================================
# INDEPENDENT REFERENCE: a brute-force loop over origins and beads
# ============================================================


def _apart(times, a, b, lag):
    """Whether frames a and b are ``lag`` apart.

    Deliberately not the package's rule (``LAG_RELATIVE_TOLERANCE``): a
    millionth of the smallest frame spacing, so the oracle stays independent.
    """
    spacing = np.min(np.diff(times)) if len(times) > 1 else 1.0
    return b >= a and abs(times[b] - times[a] - lag) <= 1e-6 * spacing


def _inner_mask(topology, inner):
    """The ``inner`` beads of each chain nearest its middle, ties to the start."""
    if inner is None:
        return [True] * topology.n_beads
    mask = []
    for length in topology.chain_lengths:
        middle = (length - 1) / 2
        chosen = sorted(range(length), key=lambda p: (abs(p - middle), p))[:inner]
        mask.extend(p in chosen for p in range(length))
    return mask


def brute_force(
    unwrapped, topology, times, lags, kind, subtract_drift=True, inner=None
):
    """Return g1, g2 or g3 at each lag by explicit loops (no vectorization)."""
    n_frames = unwrapped.shape[0]
    lengths = topology.chain_lengths
    mask = _inner_mask(topology, inner)
    values = []
    for lag in lags:
        total, pairs = 0.0, 0
        for a in range(n_frames):
            for b in range(n_frames):
                if not _apart(times, a, b, lag):
                    continue
                pairs += 1
                total += _pair_value(
                    unwrapped, topology, lengths, (a, b), kind, mask, subtract_drift
                )
        values.append(total / pairs)
    return np.array(values)


def _pair_value(x, topology, lengths, frames, kind, mask, subtract_drift):
    a, b = frames
    n = x.shape[1]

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
    total, count = 0.0, 0
    for i in range(n):
        if not mask[i]:
            continue
        d = position(b, i) - position(a, i)
        if kind == "g2":
            c = topology.chain_id[i]
            d = d - (centre(b, c) - centre(a, c))
        total += float(np.sum(d**2))
        count += 1
    return total / count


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


def test_inner_block_is_shifted_towards_the_chain_start_on_a_parity_tie():
    """A 4-bead chain, inner=1: bead 1 (not 2) is the middle bead."""
    top = linear_chains([4])
    base = np.tile(np.linspace(1, 4, 4)[:, None], (1, 3))
    for bead, expected in [(1, 1.0), (2, 0.0)]:
        x = np.stack([base, base.copy()])
        x[1, bead, 0] += 1.0
        window = window_from_unwrapped(x, top, BOX, [0.0, 1.0])
        result = msd(window, lags=[1.0], inner=1, subtract_drift=False)
        assert result.values.tolist() == [expected]


def test_inner_beads_of_chains_of_mixed_length_and_parity():
    """Chains of 4, 6 and 5 with inner=3 select beads 0-2, 5-7 and 11-13."""
    top = linear_chains([4, 6, 5])
    base = np.tile(np.linspace(1, 5, 15)[:, None], (1, 3))
    moved = base.copy()
    moved[:, 0] += np.arange(15)  # bead i moves by i along x
    window = window_from_unwrapped(np.stack([base, moved]), top, BOX, [0.0, 1.0])
    result = msd(window, lags=[1.0], inner=3, subtract_drift=False)
    chosen = [0, 1, 2, 5, 6, 7, 11, 12, 13]
    np.testing.assert_allclose(result.values, [np.mean(np.square(chosen))], rtol=1e-12)


def test_dimer_end_to_end_correlation_uses_the_symmetric_norm():
    """R = (1, 0, 0) then (2, 0, 0): C_ee(1) = 2 / ((1 + 4) / 2) = 0.8."""
    top = linear_chains([2])
    x = np.array([[[1.0, 1, 1], [2, 1, 1]], [[1.0, 1, 1], [3, 1, 1]]])
    window = window_from_unwrapped(x, top, BOX, [0.0, 1.0])
    result = end_to_end_autocorrelation(window, lags=[1.0])
    np.testing.assert_allclose(result.values, [0.8], rtol=1e-15)


def test_g3_weights_chains_equally_and_g1_weights_beads_equally():
    """Chains of 1 and 3 beads moved by d1 and d2, drift kept."""
    top = linear_chains([1, 3])
    d1, d2 = np.array([1.0, 0, 0]), np.array([0.0, 2, 0])
    x0 = np.full((4, 3), 1.0)
    x1 = x0 + np.array([d1, d2, d2, d2])
    window = window_from_unwrapped(np.stack([x0, x1]), top, BOX, [0.0, 1.0])
    g3 = msd(window, lags=[1.0], kind="g3", subtract_drift=False).values
    g1 = msd(window, lags=[1.0], subtract_drift=False).values
    np.testing.assert_allclose(g3, [(1.0 + 4.0) / 2], rtol=1e-15)
    np.testing.assert_allclose(g1, [(1.0 + 3 * 4.0) / 4], rtol=1e-15)


def test_chunked_pair_loop_matches_one_chunk(monkeypatch):
    """Many origins split into chunks of one or a few pairs give the same means."""
    rng = np.random.default_rng(8)
    top = linear_chains([3, 2, 4])
    x = np.cumsum(rng.normal(size=(12, 9, 3)), axis=0)
    window = window_from_unwrapped(x, top, BOX, np.arange(12.0))
    lags = [0.0, 1.0, 3.0, 7.0]
    whole = {k: msd(window, lags=lags, kind=k).values for k in KINDS}
    corr = end_to_end_autocorrelation(window, lags=lags).values
    for size in (1, 9, 40):
        monkeypatch.setattr(dynamics, "_CHUNK_ELEMENTS", size)
        for kind in KINDS:
            np.testing.assert_allclose(
                msd(window, lags=lags, kind=kind).values, whole[kind], rtol=1e-12
            )
        np.testing.assert_allclose(
            end_to_end_autocorrelation(window, lags=lags).values, corr, rtol=1e-12
        )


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
    assert result.convention["definition"] == MSD_KINDS["g1"]
    assert result.convention["units"] == "sigma^2"
    assert result.convention["lag_units"] == "tau"
    corr = end_to_end_autocorrelation(window, lags=[0.0])
    assert corr.convention["correlation"] == END_TO_END_AUTOCORRELATION


# ============================================================
# PROPERTIES
# ============================================================


@given(diffusing_windows(), st.sampled_from(KINDS), st.booleans(), st.data())
def test_equals_a_brute_force_loop_over_origins(case, kind, subtract_drift, data):
    window = case["window"]
    shortest = int(np.min(window.topology.chain_lengths))
    inner = None if kind == "g3" else data.draw(st.none() | st.integers(1, shortest))
    options = {"kind": kind, "subtract_drift": subtract_drift, "inner": inner}
    if kind == "g3" and subtract_drift and window.topology.n_chains == 1:
        with pytest.raises(ValidationError, match="one chain"):
            msd(window, lags=case["lags"], **options)
        return
    result = msd(window, lags=case["lags"], **options)
    expected = brute_force(
        case["unwrapped"],
        window.topology,
        case["times"],
        case["lags"],
        kind,
        subtract_drift,
        inner,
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
                if not _apart(times, a, b, lag):
                    continue
                for i, j in zip(first, last, strict=True):
                    ra, rb = x[a, j] - x[a, i], x[b, j] - x[b, i]
                    product += float(ra @ rb)
                    norm += 0.5 * float(ra @ ra + rb @ rb)
        expected.append(product / norm)
    result = end_to_end_autocorrelation(window, lags=case["lags"])
    np.testing.assert_allclose(result.values, expected, rtol=1e-9, atol=1e-9)


@given(diffusing_windows(min_length=2, min_chains=2), st.sampled_from(KINDS), st.data())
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
    np.testing.assert_allclose(
        end_to_end_autocorrelation(moved, lags=case["lags"]).values,
        end_to_end_autocorrelation(window, lags=case["lags"]).values,
        rtol=1e-9,
        atol=1e-9,
    )


@given(
    diffusing_windows(min_length=2, min_chains=2),
    st.sampled_from(KINDS),
    st.randoms(use_true_random=False),
)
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
    np.testing.assert_allclose(
        end_to_end_autocorrelation(other, lags=case["lags"]).values,
        end_to_end_autocorrelation(window, lags=case["lags"]).values,
        rtol=1e-9,
        atol=1e-9,
    )


@given(
    diffusing_windows(min_length=2, min_chains=2),
    st.sampled_from(KINDS),
    st.integers(0, 2**32 - 1),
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


@given(diffusing_windows(), st.integers(2, 5), st.integers(1, 6), st.booleans())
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


@given(diffusing_windows(min_chains=2), st.sampled_from(KINDS))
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
    # the bound holds to round-off in the dot products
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


def test_end_to_end_refuses_a_bad_thread_count():
    with pytest.raises(ValidationError, match="threads"):
        end_to_end_autocorrelation(_window(), lags=[1.0], threads=0)


@pytest.mark.parametrize("observable", [msd, end_to_end_autocorrelation])
@pytest.mark.parametrize(
    ("times", "message"),
    [
        ([0.0, 2.0, 1.0], "strictly increasing"),
        ([0.0, 1.0, float("inf")], "finite"),
        ([0.0, float("nan"), 2.0], "finite"),
    ],
)
def test_refuses_a_non_window_and_bad_times(observable, times, message):
    with pytest.raises(ValidationError, match="WindowData"):
        observable(object(), lags=[1.0])
    top = linear_chains([2])
    x = np.tile([[1.0, 1, 1], [2, 1, 1]], (3, 1, 1))
    window = window_from_unwrapped(x, top, BOX, times)
    with pytest.raises(ValidationError, match=message):
        observable(window, lags=[1.0])


def test_g3_of_one_chain_about_the_system_centre_is_refused():
    """The only chain is the system: g3 is 0 by construction (a placeholder)."""
    top = linear_chains([3])
    x = np.cumsum(np.random.default_rng(9).normal(size=(3, 3, 3)), axis=0)
    window = window_from_unwrapped(x, top, BOX, [0.0, 1.0, 2.0])
    with pytest.raises(ValidationError, match="one chain"):
        msd(window, lags=[1.0], kind="g3")
    assert msd(window, lags=[1.0], kind="g3", subtract_drift=False).values > 0.0


def test_refuses_two_lags_that_select_the_same_frame_pairs():
    with pytest.raises(ValidationError, match="same pairs of frames"):
        msd(_window(), lags=[1.0, 1.0 + 1e-12])


# ----- D-155: a box that changes between frames -----


def _breathing_window(lengths, images):
    """Beads frozen in fractional coordinates of a box of per-frame ``lengths``."""
    lengths = np.asarray(lengths, dtype=np.float64)
    n_frames, n = lengths.shape[0], images.shape[0]
    fractions = np.random.default_rng(10).uniform(0.1, 0.9, size=(n, 3))
    return WindowData(
        topology=linear_chains([n // 2, n - n // 2]),
        steps=np.arange(n_frames, dtype=np.int64),
        times=np.arange(n_frames, dtype=np.float64),
        box_lo=np.zeros((n_frames, 3)),
        box_hi=lengths,
        positions=fractions[None] * lengths[:, None, :],
        images=np.broadcast_to(images, (n_frames, n, 3)).astype(np.int32),
        velocities=None,
        images_source="dump",
    )


def test_regression_D155_msd_refuses_a_box_that_changes():
    """D-155: no bead moves, but x + n L(t) moves by n dL; msd must refuse."""
    lengths = [[18.0] * 3, [18.0 * 1.03] * 3, [18.0] * 3]
    window = _breathing_window(lengths, np.ones((4, 3), dtype=np.int32))
    for kind in KINDS:
        with pytest.raises(ValidationError, match=r"box lengths .*18.*18\.54"):
            msd(window, lags=[1.0], kind=kind)
    # nearby edge: one component changes by one ulp in the last frame
    edge = np.full((3, 3), 18.0)
    edge[2, 1] = np.nextafter(18.0, 19.0)
    with pytest.raises(ValidationError, match="box lengths"):
        msd(_breathing_window(edge, np.zeros((4, 3), dtype=np.int32)), lags=[1.0])


def test_end_to_end_correlation_accepts_a_box_that_changes():
    """C_ee is affine-consistent: intra-chain image differences scale like R."""
    lengths = [[18.0] * 3, [18.0 * 1.03] * 3, [18.0] * 3]
    window = _breathing_window(lengths, np.ones((4, 3), dtype=np.int32))
    result = end_to_end_autocorrelation(window, lags=[0.0, 1.0])
    assert result.values[0] == pytest.approx(1.0)
    assert np.all(np.isfinite(result.values))


@given(
    st.lists(
        st.lists(st.floats(5.0, 30.0), min_size=3, max_size=3), min_size=2, max_size=5
    ),
    st.integers(-3, 3),
)
@example([[18.0] * 3, [18.0 * 1.03] * 3], 1)
def test_msd_runs_only_on_a_constant_box(lengths, image):
    """msd refuses exactly the windows whose box lengths differ between frames."""
    window = _breathing_window(lengths, np.full((4, 3), image, dtype=np.int32))
    if all(row == lengths[0] for row in lengths):
        assert np.all(msd(window, lags=[1.0]).values >= 0.0)
    else:
        with pytest.raises(ValidationError, match="box lengths"):
            msd(window, lags=[1.0])


# ----- D-156: a lag tolerance as wide as the frame spacing -----


def test_regression_D156_lag_tolerance_wider_than_half_the_spacing():
    """D-156: at t = 1e7 with dt = 0.005 the old tolerance (0.01) matched 7 pairs."""
    top = linear_chains([2])
    x = np.cumsum(np.random.default_rng(11).normal(size=(3, 2, 3)), axis=0)
    times = 1e7 + np.array([0.0, 0.005, 0.01])
    window = window_from_unwrapped(x, top, BOX, times)
    for lags in ([0.005], [0.0]):
        with pytest.raises(ValidationError, match="spacing"):
            msd(window, lags=lags)
        with pytest.raises(ValidationError, match="spacing"):
            end_to_end_autocorrelation(window, lags=lags)
    # nearby edge: at t = 1e5 the tolerance (1e-4) is far below 0.0025
    window = window_from_unwrapped(x, top, BOX, times - 1e7 + 1e5)
    result = msd(window, lags=[0.0, 0.005, 0.01])
    assert result.auxiliary["origin_counts"].tolist() == [3, 2, 1]


@pytest.mark.parametrize(("start", "dt"), [(9999999.0, 0.01), (5e6, 0.005)])
def test_regression_D233_lags_closer_than_the_tolerance_are_refused(start, dt):
    """D-233: frames 0, 5 and 11 dt apart have time differences 1 dt apart, which
    the tolerance (1e-9 |t| = dt) could not tell apart: a pair was counted at
    the wrong lag, or two lags were said to select the same pairs."""
    times = start + np.array([0.0, 5.0, 11.0]) * dt
    x = np.cumsum(np.random.default_rng(12).normal(size=(3, 2, 3)), axis=0)
    window = window_from_unwrapped(x, linear_chains([2]), BOX, times)
    with pytest.raises(ValidationError, match="spacing"):
        msd(window, lags=[0.0, 5 * dt, 6 * dt, 11 * dt])
    # nearby edge: 1000 times earlier the tolerance is far below dt
    window = window_from_unwrapped(x, linear_chains([2]), BOX, times - start + 1e4)
    result = msd(window, lags=[0.0, 5 * dt, 6 * dt, 11 * dt])
    assert result.auxiliary["origin_counts"].tolist() == [3, 1, 1, 1]


@pytest.mark.parametrize(
    ("t0", "dt"), [(5e3, 0.005), (2e4, 0.005), (2e4, 0.01), (1e5, 0.005)]
)
def test_regression_D236_windows_shifted_to_their_start_are_counted(t0, dt):
    """D-236: the D-233 rule refused a uniform window whose times were moved to
    start at 0 in floating point (rounding of t0 left between "same lag" and
    "two lags"); main counted it correctly."""
    times = t0 + np.arange(201) * dt
    x = np.cumsum(np.random.default_rng(13).normal(size=(201, 2, 3)), axis=0)
    window = window_from_unwrapped(x, linear_chains([2]), BOX, times - times[0])
    result = msd(window, lags=[0.0, dt, 2 * dt, 10 * dt])
    assert result.auxiliary["origin_counts"].tolist() == [201, 200, 199, 191]


def test_regression_D236_times_rounded_beyond_the_tolerance_are_named():
    """D-236: the D-233 repro moved to start at 0 (the advice of the old
    message) carries the rounding of t = 1e7, above the tolerance at 0.11:
    refused, with advice that works."""
    times = 9999999.0 + np.array([0.0, 5.0, 11.0]) * 0.01
    x = np.cumsum(np.random.default_rng(12).normal(size=(3, 2, 3)), axis=0)
    window = window_from_unwrapped(x, linear_chains([2]), BOX, times - times[0])
    with pytest.raises(ValidationError, match=r"\(step - step0\) \* dt"):
        msd(window, lags=[0.0, 0.05, 0.06, 0.11])


def _tolerance_matching_is_exact(grid, times, lags_in_steps, dt):
    """The oracle of the lag rule, from its definition alone: every lag k dt
    must pick, within LAG_RELATIVE_TOLERANCE x the largest |t|, exactly the
    pairs of frames k steps apart."""
    tolerance = LAG_RELATIVE_TOLERANCE * max(abs(float(t)) for t in times)
    for k in lags_in_steps:
        for a in range(len(grid)):
            for b in range(a, len(grid)):
                near = abs(float(times[b] - times[a]) - k * dt) <= tolerance
                if near != (grid[b] - grid[a] == k):
                    return False
    return True


@given(
    st.floats(0.0, 1e9),
    st.sampled_from([0.005, 0.01, 1.0, 100.0]),
    st.sets(st.integers(1, 30), min_size=1, max_size=5),
    st.booleans(),
)
@example(1e7, 0.005, {1, 2}, False)
@example(9999999.0, 0.01, {11, 5}, False)  # D-233
@example(5e6, 0.005, {11, 5}, False)  # D-233
@example(2e4, 0.005, {1, 2, 3}, True)  # D-236: shifted to start at 0
@example(9999999.0, 0.01, {11, 5}, True)  # D-236: rounding beyond tolerance
def test_lags_match_exactly_the_pairs_of_frames_that_far_apart(start, dt, steps, shift):
    """Either the lags are refused, or every lag counts exactly its step pairs;
    refused exactly when tolerance matching cannot tell the lags apart."""
    grid = [0, *sorted(steps)]
    times = start + np.array(grid, dtype=np.float64) * dt
    if shift:
        times = times - times[0]
    x = np.cumsum(np.random.default_rng(12).normal(size=(len(grid), 2, 3)), axis=0)
    window = window_from_unwrapped(x, linear_chains([2]), BOX, times)
    differences = sorted({b - a for a in grid for b in grid if b >= a})
    lags = [k * dt for k in differences]
    if not _tolerance_matching_is_exact(grid, times, differences, dt):
        with pytest.raises(ValidationError):
            msd(window, lags=lags)
        return
    result = msd(window, lags=lags)
    expected = [sum(b - a == k for a in grid for b in grid) for k in differences]
    assert result.auxiliary["origin_counts"].tolist() == expected


# ----- D-157: bad input raised a bare TypeError, ValueError or AssertionError -----


def _empty_window():
    return WindowData(
        topology=linear_chains([2]),
        steps=np.zeros(0, dtype=np.int64),
        times=np.zeros(0),
        box_lo=np.zeros((0, 3)),
        box_hi=np.zeros((0, 3)),
        positions=np.zeros((0, 2, 3)),
        images=np.zeros((0, 2, 3), dtype=np.int32),
        velocities=None,
        images_source="dump",
    )


def _with_position(window, index, value):
    """The window with one stored coordinate replaced (a blown-up run)."""
    positions = np.array(window.positions)
    positions[index] = value
    return dataclasses.replace(window, positions=positions)


@pytest.mark.parametrize("observable", [msd, end_to_end_autocorrelation])
def test_regression_D157_bad_input_raises_validation_error(observable):
    """D-157: 0-d lags, zero frames, a NaN position raised bare errors."""
    with pytest.raises(ValidationError, match="lags must be a sequence"):
        observable(_window(), lags=np.array(1.0))
    with pytest.raises(ValidationError, match="no frames"):
        observable(_empty_window(), lags=[0.0])
    window = _with_position(_window(), (1, 2, 0), np.nan)
    with pytest.raises(ValidationError, match="frame 1, bead 2"):
        observable(window, lags=[1.0])
    # nearby edge: lags as a 2-d array
    with pytest.raises(ValidationError, match="lags must be a sequence"):
        observable(_window(), lags=np.array([[1.0]]))


def test_regression_D157_kind_that_is_not_a_string():
    with pytest.raises(ValidationError, match="kind"):
        msd(_window(), lags=[1.0], kind=["g1"])


@given(
    st.integers(0, 2),
    st.integers(0, 4),
    st.integers(0, 2),
    st.sampled_from([np.nan, np.inf, -np.inf]),
)
@example(1, 2, 0, np.nan)
def test_a_non_finite_position_is_refused_by_name(frame, bead, axis, bad):
    window = _with_position(_window(), (frame, bead, axis), bad)
    for observable in (msd, end_to_end_autocorrelation):
        with pytest.raises(ValidationError, match=f"frame {frame}, bead {bead}"):
            observable(window, lags=[1.0])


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
