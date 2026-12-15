"""Gyration tensor, shape measures and static end-to-end observables (chain.py)."""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from scipy import integrate, special, stats

from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import (
    END_TO_END_DISTRIBUTION,
    END_TO_END_GYRATION_RATIO,
    END_TO_END_SQUARED,
    GAUSSIAN_END_TO_END,
    GYRATION_SHAPE,
    GYRATION_SHAPE_MEASURES,
)
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.observables import (
    end_to_end_distribution,
    end_to_end_gyration_ratio,
    end_to_end_squared,
    gaussian_end_to_end_distribution,
    gyration_tensor_shape,
    msid,
    radius_of_gyration,
)
from polyequil.observables.chain import (
    per_chain_end_to_end,
    per_chain_gyration_tensor,
    per_chain_rg2,
)
from polyequil.topology import linear_chains
from tests.conftest import (
    frame_from_unwrapped,
    gaussian_chains,
    random_walk_frame,
    write_gaussian_trajectory,
)
from tests.strategies import equal_chain_frames, topologies

BOX = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
SEEDS = st.integers(0, 2**32 - 1)
CHAINS = topologies(min_length=2)
FRAME_OBSERVABLES = [
    gyration_tensor_shape,
    end_to_end_squared,
    end_to_end_gyration_ratio,
]


def _frame(unwrapped, lengths, box=BOX):
    """A frame holding ``unwrapped`` chains of ``lengths``, stored wrapped."""
    return frame_from_unwrapped(
        np.asarray(unwrapped, float), linear_chains(lengths), box
    )


def _walks(top, seed):
    return random_walk_frame(top, BOX, np.random.default_rng(seed), velocities=False)


def _shape(frame):
    """The result of gyration_tensor_shape as a dict keyed by measure name."""
    result = gyration_tensor_shape(frame)
    return dict(zip(result.convention["measures"], result.values.tolist(), strict=True))


def _rotation(angles):
    a, b, g = angles

    def rz(t):
        return np.array(
            [[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]
        )

    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return rz(a) @ ry @ rz(g)


def _rod(n, spacing, direction=(1.0, 2.0, -2.0), start=(9.0, 9.5, 0.5)):
    """A straight rod of ``n`` beads; the default crosses the periodic boundary."""
    unit = np.asarray(direction) / np.linalg.norm(direction)
    return np.asarray(start) + spacing * np.arange(n)[:, None] * unit


def _polygon(m, radius, tilt=(0.3, 0.7, 1.1)):
    """A regular m-gon of circumradius ``radius`` in a tilted plane."""
    phi = 2.0 * np.pi * np.arange(m) / m
    flat = radius * np.column_stack([np.cos(phi), np.sin(phi), np.zeros(m)])
    return flat @ _rotation(tilt).T + 5.0


# ============================================================
# EXACT REFERENCES
# ============================================================


@pytest.mark.parametrize("n", [2, 3, 5, 10])
def test_a_straight_rod_has_one_nonzero_eigenvalue(n):
    """A rod of spacing a: positions a k, k = 0..N-1, so lambda1 is a^2 times
    the variance of 0..N-1, (N^2 - 1) / 12, and R_ee^2 = ((N - 1) a)^2.
    The ratio is ((N - 1) a)^2 / (a^2 (N^2 - 1) / 12) = 12 (N - 1) / (N + 1)."""
    a = 0.7
    frame = _frame(_rod(n, a), [n])
    lam1 = a**2 * (n**2 - 1) / 12.0
    shape = _shape(frame)
    np.testing.assert_allclose(
        [shape[k] for k in GYRATION_SHAPE_MEASURES],
        [lam1, 0.0, 0.0, lam1, 0.0, 1.0],
        rtol=1e-12,
        atol=1e-12,
    )
    assert float(end_to_end_squared(frame).values) == pytest.approx(((n - 1) * a) ** 2)
    assert float(end_to_end_gyration_ratio(frame).values) == pytest.approx(
        12.0 * (n - 1) / (n + 1)
    )


@pytest.mark.parametrize("m", [3, 4, 6, 12])
def test_a_regular_polygon_is_planar_and_symmetric(m):
    """A regular m-gon (m >= 3) of circumradius rho has S = (rho^2 / 2) on its
    plane: lambda1 = lambda2 = rho^2 / 2, lambda3 = 0, kappa^2 = 1 - 3/4 = 1/4,
    b = rho^2 / 4 and c = rho^2 / 2."""
    rho = 1.3
    shape = _shape(_frame(_polygon(m, rho), [m]))
    np.testing.assert_allclose(
        [shape[k] for k in GYRATION_SHAPE_MEASURES],
        [rho**2 / 2, rho**2 / 2, 0.0, rho**2 / 4, rho**2 / 2, 0.25],
        rtol=1e-12,
        atol=1e-12,
    )


def test_the_vertices_of_a_cube_are_isotropic():
    """The 8 vertices of a cube of edge e, as one chain in any order: each
    coordinate is +-e/2, so S = (e^2 / 4) I, kappa^2 = 0 and b = c = 0."""
    e = 1.7
    corners = np.array(
        [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float
    )
    order = [0, 3, 5, 6, 1, 2, 4, 7]
    shape = _shape(_frame(e * corners[order] + 4.0, [8]))
    np.testing.assert_allclose(
        [shape[k] for k in GYRATION_SHAPE_MEASURES],
        [e**2 / 4] * 3 + [0.0, 0.0, 0.0],
        rtol=1e-12,
        atol=1e-12,
    )


def test_a_three_bead_chain_by_hand():
    """Beads (0,0,0), (1,0,0), (1,1,0): centre (2/3, 1/3, 0), S_xx = S_yy = 2/9,
    S_xy = 1/9, so lambda = (1/3, 1/9, 0) and R_g^2 = 4/9; b = 1/3 - 1/18 =
    5/18, c = 1/9, kappa^2 = 1 - 3 (1/27) / (4/9)^2 = 7/16. R_ee^2 = 2, so the
    ratio is 9/2."""
    frame = _frame([[0.0, 0, 0], [1, 0, 0], [1, 1, 0]], [3])
    tensor = per_chain_gyration_tensor(frame.unwrapped(), frame.topology.chain_id)
    np.testing.assert_allclose(
        tensor[0], [[2 / 9, 1 / 9, 0], [1 / 9, 2 / 9, 0], [0, 0, 0]], atol=1e-15
    )
    shape = _shape(frame)
    np.testing.assert_allclose(
        [shape[k] for k in GYRATION_SHAPE_MEASURES],
        [1 / 3, 1 / 9, 0.0, 5 / 18, 1 / 9, 7 / 16],
        rtol=1e-12,
        atol=1e-15,
    )
    assert float(end_to_end_squared(frame).values) == pytest.approx(2.0)
    assert float(end_to_end_gyration_ratio(frame).values) == pytest.approx(4.5)


def test_each_measure_is_averaged_over_chains_not_taken_from_the_mean_tensor():
    """A rod (kappa^2 = 1) and a square (kappa^2 = 1/4) of unequal lengths give
    <kappa^2> = 5/8 with equal weight per chain; R_ee^2 and the ratio of
    averages follow the same per-chain averaging."""
    rod, square = _rod(5, 1.0), _polygon(4, 1.0)
    frame = _frame(np.vstack([rod, square]), [5, 4])
    shape = _shape(frame)
    assert shape["kappa2"] == pytest.approx(0.625)
    assert shape["lambda1"] == pytest.approx((2.0 + 0.5) / 2)
    ree2 = (
        16.0 + 2.0
    ) / 2  # rod: 4^2; square: first and last vertex are neighbours, side sqrt(2)
    assert float(end_to_end_squared(frame).values) == pytest.approx(ree2)
    rg2 = (2.0 + 1.0) / 2
    assert float(end_to_end_gyration_ratio(frame).values) == pytest.approx(ree2 / rg2)


def test_result_layout_and_conventions():
    frame = _frame(_rod(4, 1.0), [4])
    shape = gyration_tensor_shape(frame)
    assert shape.values.shape == (6,)
    assert shape.coordinates.names() == ("measure",)
    assert tuple(shape.convention["measures"]) == GYRATION_SHAPE_MEASURES
    assert shape.convention["definition"] == GYRATION_SHAPE
    assert end_to_end_squared(frame).convention["average"] == END_TO_END_SQUARED
    ratio = end_to_end_gyration_ratio(frame)
    assert ratio.values.shape == ()
    assert ratio.convention["ratio"] == END_TO_END_GYRATION_RATIO
    histogram = end_to_end_distribution(frame, r_max=4.0, n_bins=4)
    assert histogram.convention["normalization"] == END_TO_END_DISTRIBUTION
    assert histogram.convention["reference"] == GAUSSIAN_END_TO_END
    np.testing.assert_array_equal(
        histogram.coordinates.edge_values("r"), [0.0, 1.0, 2.0, 3.0, 4.0]
    )
    assert histogram.coordinates.axes[0][1].tolist() == [0.5, 1.5, 2.5, 3.5]


def test_the_distribution_counts_chains_outside_its_range():
    """Rods with |R_ee| = 1, 2, 3 and 4 on [0, 3): the chain at exactly r_max
    and the one beyond are reported in n_outside, not dropped, and the density
    is normalized over all four chains, so it integrates to 2/4."""
    rods = np.vstack(
        [_rod(2, d, direction=(1, 0, 0), start=(1, 1 + 2 * d, 1)) for d in (1, 2, 3, 4)]
    )
    result = end_to_end_distribution(_frame(rods, [2] * 4), r_max=3.0, n_bins=3)
    assert result.auxiliary["counts"].tolist() == [0, 1, 1]
    assert int(result.auxiliary["n_outside"]) == 2
    assert int(result.auxiliary["n_chains"]) == 4
    np.testing.assert_allclose(result.values, [0.0, 0.25, 0.25])


def test_gaussian_reference_is_the_maxwell_density():
    """P integrates to 1 with second moment <R^2>; one value checked by hand."""
    mean_square = 6.0
    total, _ = integrate.quad(
        lambda r: gaussian_end_to_end_distribution(np.array([r]), mean_square)[0],
        0,
        np.inf,
    )
    second, _ = integrate.quad(
        lambda r: (
            r**2 * gaussian_end_to_end_distribution(np.array([r]), mean_square)[0]
        ),
        0,
        np.inf,
    )
    assert total == pytest.approx(1.0, abs=1e-10)
    assert second == pytest.approx(mean_square, rel=1e-10)
    # r = 2, <R^2> = 6: 4 pi 4 (1 / (4 pi))^(3/2) exp(-1)
    expected = 16.0 * math.pi * (4.0 * math.pi) ** -1.5 * math.exp(-1.0)
    assert gaussian_end_to_end_distribution(
        [0.0, 2.0], mean_square
    ).tolist() == pytest.approx([0.0, expected], rel=1e-14)


# ============================================================
# STATISTICAL REFERENCES (fixed seeds)
# ============================================================


def _maxwell_cdf(r, mean_square):
    x = np.asarray(r) * math.sqrt(1.5 / mean_square)
    return special.erf(x) - 2.0 / math.sqrt(math.pi) * x * np.exp(-(x**2))


def test_gaussian_chains_have_the_ideal_end_to_end_distance():
    """T3: N - 1 independent Gaussian bonds with <b^2> = b^2 give <R_ee^2> =
    (N - 1) b^2, within 4 standard errors of the per-chain spread. The seed
    is fixed, not selected (seed 11 sat at z = -3.4, inside the bound but
    without margin against a change of the random stream)."""
    n, b = 20, 0.9
    frame = gaussian_chains(np.random.default_rng(21), 4000, n, b, BOX)
    x = frame.unwrapped().reshape(4000, n, 3)
    per_chain = np.sum((x[:, -1] - x[:, 0]) ** 2, axis=1)
    se = per_chain.std(ddof=1) / math.sqrt(per_chain.size)
    got = float(end_to_end_squared(frame).values)
    assert got == pytest.approx(per_chain.mean(), rel=1e-12)
    assert abs(got - (n - 1) * b**2) < 4.0 * se


def test_gaussian_chains_have_a_loose_mean_shape_anisotropy():
    """<kappa^2> per chain is about 0.39 for long ideal chains (Cannon,
    Aronovitz & Goldbart 1991), and the ratio of
    averages 1 - 3 <I2> / <I1^2> is 10/19 ~ 0.53 (Aronovitz & Nelson 1986),
    the value often quoted as "0.52". This observable reports the former; at
    N = 64 finite size still shifts it, so only a loose band is asserted."""
    frame = gaussian_chains(np.random.default_rng(12), 2000, 64, 1.0, BOX)
    kappa2 = _shape(frame)["kappa2"]
    assert 0.35 < kappa2 < 0.45


def test_gaussian_end_to_end_histogram_matches_the_reference():
    """T3: |R_ee| of Gaussian chains is Maxwell distributed with <R^2> =
    (N - 1) b^2. The counts of each bin, and the chains past r_max, pass a
    chi-squared test against the exact bin probabilities."""
    n, chains, mean_square = 11, 20000, 10.0
    frame = gaussian_chains(np.random.default_rng(13), chains, n, 1.0, BOX)
    r_max = 2.5 * math.sqrt(mean_square)
    result = end_to_end_distribution(frame, r_max=r_max, n_bins=20)
    edges = result.coordinates.edge_values("r")
    probability = np.diff(_maxwell_cdf(edges, mean_square))
    observed = np.append(result.auxiliary["counts"], result.auxiliary["n_outside"])
    expected = chains * np.append(probability, 1.0 - probability.sum())
    assert np.all(expected > 5.0)
    chi2 = float(np.sum((observed - expected) ** 2 / expected))
    assert stats.chi2.sf(chi2, observed.size - 1) > 1e-3
    np.testing.assert_allclose(
        result.values * np.diff(edges), result.auxiliary["counts"] / chains
    )


def test_ensemble_gives_the_gaussian_ratio_with_a_replica_error(tmp_path):
    """T3: <R_ee^2> / <R_g^2> = (N - 1) b^2 / (b^2 (N^2 - 1) / (6 N)) = 6N/(N+1)
    for ideal chains. Each replica is one frame; the error bar comes from the
    spread across the 12 independent replicas (AGENTS.md rule 2)."""
    n = 16
    paths = [
        write_gaussian_trajectory(
            tmp_path / f"r{k}.h5", n_chains=400, n_beads=n, seed=100 + k
        )
        for k in range(12)
    ]
    result = TrajectoryEnsemble(paths).evaluate(end_to_end_gyration_ratio)
    mean, se = float(result.mean[0]), float(result.standard_error[0])
    assert se > 0.0
    assert abs(mean - 6.0 * n / (n + 1)) < 4.0 * se


# ============================================================
# PROPERTIES
# ============================================================


def _all_scalars(frame):
    """Every scalar these observables report, for one frame."""
    return np.array(
        [
            *gyration_tensor_shape(frame).values,
            float(end_to_end_squared(frame).values),
            float(end_to_end_gyration_ratio(frame).values),
        ]
    )


def _assert_same_scalars(got, expected):
    scale = float(np.max(np.abs(expected)))
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9 * scale)


@given(
    CHAINS,
    SEEDS,
    st.tuples(*[st.floats(0, 2 * np.pi)] * 3),
    st.tuples(*[st.floats(-50, 50, allow_subnormal=False)] * 3),
)
@example(linear_chains([2, 5]), 0, (0.5, 1.0, 2.0), (1.0, -2.0, 3.0))
def test_invariant_under_rigid_rotation_and_translation(top, seed, angles, vector):
    frame = _walks(top, seed)
    moved = frame_from_unwrapped(
        frame.unwrapped() @ _rotation(angles).T + np.array(vector), top, BOX
    )
    _assert_same_scalars(_all_scalars(moved), _all_scalars(frame))


@given(CHAINS, SEEDS, SEEDS)
@example(linear_chains([2, 3]), 0, 1)
def test_invariant_under_periodic_rewrapping(top, seed, shift_seed):
    """Each bead stored k box lengths away (k in -3..3 per axis, drawn from
    ``shift_seed``), with its image flag moved by -k."""
    frame = _walks(top, seed)
    rng = np.random.default_rng(shift_seed)
    shifts = rng.integers(-3, 4, size=(top.n_beads, 3)).astype(np.int32)
    moved = ChainConfiguration(
        BOX,
        frame.positions + shifts * BOX.lengths,
        frame.images - shifts,
        top,
        0,
        0.0,
    )
    _assert_same_scalars(_all_scalars(moved), _all_scalars(frame))


@given(CHAINS, SEEDS)
@example(linear_chains([2]), 0)
def test_eigenvalues_are_sorted_non_negative_and_sum_to_rg2(top, seed):
    frame = _walks(top, seed)
    shape = _shape(frame)
    lam = [shape["lambda1"], shape["lambda2"], shape["lambda3"]]
    assert lam[0] >= lam[1] >= lam[2] >= 0.0
    rg2 = float(radius_of_gyration(frame).values)
    assert sum(lam) == pytest.approx(rg2, rel=1e-12)


@given(CHAINS, SEEDS)
@example(linear_chains([2, 2]), 0)
def test_shape_measures_are_bounded(top, seed):
    shape = _shape(_walks(top, seed))
    assert 0.0 <= shape["kappa2"] <= 1.0
    assert shape["b"] >= 0.0
    assert shape["c"] >= 0.0


@given(CHAINS, SEEDS)
@example(linear_chains([3, 4]), 1)
def test_per_chain_tensor_matches_a_brute_force_loop(top, seed):
    frame = _walks(top, seed)
    x = frame.unwrapped()
    tensor = per_chain_gyration_tensor(x, top.chain_id)
    for c in range(top.n_chains):
        d = x[top.chain_id == c] - x[top.chain_id == c].mean(axis=0)
        expected = sum(np.outer(v, v) for v in d) / d.shape[0]
        np.testing.assert_allclose(tensor[c], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.trace(tensor, axis1=1, axis2=2), per_chain_rg2(x, top.chain_id), rtol=1e-12
    )
    ends = per_chain_end_to_end(x, top)
    first = top.chain_starts
    np.testing.assert_array_equal(ends, x[first + top.chain_lengths - 1] - x[first])


@given(CHAINS, SEEDS, st.floats(0.1, 10.0))
@example(linear_chains([2, 6]), 0, 3.0)
def test_scaling_lengths_by_s(top, seed, s):
    """lambda, b, c and R_ee^2 scale by s^2; kappa^2 and the ratio do not."""
    frame = _walks(top, seed)
    scaled = frame_from_unwrapped(frame.unwrapped() * s, top, BOX)
    got, base = _all_scalars(scaled), _all_scalars(frame)
    factor = np.array([s**2] * 5 + [1.0, s**2, 1.0])
    _assert_same_scalars(got, base * factor)


@given(CHAINS, SEEDS, st.integers(1, 40))
@example(linear_chains([2]), 0, 1)
def test_histogram_integrates_to_one_when_every_chain_is_in_range(top, seed, n_bins):
    frame = _walks(top, seed)
    # a bond is 0.97 long, so |R_ee| <= 0.97 (N - 1) < r_max
    r_max = 0.97 * float(np.max(top.chain_lengths) - 1) + 0.5
    result = end_to_end_distribution(frame, r_max=r_max, n_bins=n_bins)
    width = np.diff(result.coordinates.edge_values("r"))
    assert int(result.auxiliary["n_outside"]) == 0
    assert float(np.sum(result.values * width)) == pytest.approx(1.0, rel=1e-12)
    assert int(result.auxiliary["counts"].sum()) == top.n_chains


@given(equal_chain_frames(min_beads=2))
@example(_frame(_rod(4, 1.0), [4]))
def test_end_to_end_squared_is_msid_at_the_longest_separation(frame):
    """For chains of one length N, <R_ee^2> = <R^2(N - 1)>: one pair per chain."""
    n = int(frame.topology.chain_lengths[0])
    np.testing.assert_allclose(
        end_to_end_squared(frame).values,
        msid(frame, separations=[n - 1]).values[0],
        rtol=1e-12,
    )


@given(
    hnp.arrays(np.float64, st.integers(1, 8), elements=st.floats(0.0, 50.0)),
    st.floats(0.01, 100.0),
    st.floats(0.1, 10.0),
)
@example(np.array([0.0, 1.0]), 1.0, 2.0)
def test_gaussian_reference_is_non_negative_and_scales(r, mean_square, s):
    """P >= 0, and P(s r; s^2 <R^2>) = P(r; <R^2>) / s (a density in r)."""
    p = gaussian_end_to_end_distribution(r, mean_square)
    assert np.all(p >= 0.0)
    np.testing.assert_allclose(
        gaussian_end_to_end_distribution(s * r, s**2 * mean_square),
        p / s,
        rtol=1e-9,
        atol=1e-300,
    )


# ============================================================
# ERROR CONTRACT
# ============================================================


ONE_BEAD = _frame([[1.0, 1, 1], [2, 1, 1], [5, 5, 5]], [2, 1])
COINCIDENT = _frame([[1.0, 1, 1], [2, 1, 1], [5, 5, 5], [5, 5, 5]], [2, 2])
ALL_COINCIDENT = _frame([[5.0, 5, 5], [5, 5, 5]], [2])
# 0.1 is not exact in binary, so the centre of three copies is off by round-off
COINCIDENT_INEXACT = _frame([[1.0, 1, 1], [2, 1, 1], *[[0.1, 0.1, 0.1]] * 3], [2, 3])
ALL_COINCIDENT_INEXACT = _frame([[0.1, 0.1, 0.1]] * 3, [3])
ROD = _frame(_rod(3, 1.0), [3])


def _distribution(frame, **kwargs):
    return end_to_end_distribution(frame, **({"r_max": 2.0, "n_bins": 4} | kwargs))


ALL_OBSERVABLES: list[Callable[..., Any]] = [*FRAME_OBSERVABLES, _distribution]


@pytest.mark.parametrize("observable", ALL_OBSERVABLES)
@pytest.mark.parametrize("threads", [0, -1, 1.5, True, "2"])
def test_threads_that_are_not_a_positive_int_raise(observable, threads):
    with pytest.raises(ValidationError, match=f"threads.*{threads!r}"):
        observable(ROD, threads=threads)


@pytest.mark.parametrize("observable", ALL_OBSERVABLES)
def test_a_chain_of_one_bead_is_refused(observable):
    with pytest.raises(ValidationError, match="chain 1 has one bead"):
        observable(ONE_BEAD)


@pytest.mark.parametrize("frame", [COINCIDENT, COINCIDENT_INEXACT])
def test_a_chain_whose_beads_coincide_has_no_shape(frame):
    with pytest.raises(ValidationError, match=r"chain 1 has R_g\^2 = 0"):
        gyration_tensor_shape(frame)


@pytest.mark.parametrize("frame", [ALL_COINCIDENT, ALL_COINCIDENT_INEXACT])
def test_the_ratio_is_refused_when_every_chain_has_zero_size(frame):
    with pytest.raises(ValidationError, match=r"<R_g\^2> = 0"):
        end_to_end_gyration_ratio(frame)


def test_regression_D383_coincident_beads_off_an_exact_centre_are_refused():
    """D-383: three beads at (0.1, 0.1, 0.1) gave R_g^2 ~ 6e-34 from the
    round-off of their centre, so gyration_tensor_shape returned kappa^2 = 1
    (a rod) and the ratio 0.0. Both are refused, as at (5, 5, 5); beads 1e-6
    apart, far above the round-off floor, are still a rod."""
    with pytest.raises(ValidationError, match=r"chain 0 has R_g\^2 = 0"):
        gyration_tensor_shape(ALL_COINCIDENT_INEXACT)
    with pytest.raises(ValidationError, match=r"<R_g\^2> = 0"):
        end_to_end_gyration_ratio(ALL_COINCIDENT_INEXACT)
    near = _frame([[0.1, 0.1, 0.1], [0.1 + 1e-6, 0.1, 0.1]], [2])
    assert _shape(near)["kappa2"] == pytest.approx(1.0)


@given(
    st.floats(-1e6, 1e6, allow_subnormal=False),
    st.floats(-1e6, 1e6, allow_subnormal=False),
    st.integers(2, 12),
)
@example(0.1, 0.1, 3)  # D-383 repro
@example(0.7, -0.3, 5)
def test_coincident_beads_are_refused_wherever_they_sit(u, v, n):
    frame = _frame([[u, v, 0.5]] * n, [n], box=Box(np.full(3, -2e6), np.full(3, 4e6)))
    with pytest.raises(ValidationError, match=r"chain 0 has R_g\^2 = 0"):
        gyration_tensor_shape(frame)
    with pytest.raises(ValidationError, match=r"<R_g\^2> = 0"):
        end_to_end_gyration_ratio(frame)


def _three_beads(scale):
    """The hand-computed chain (0,0,0), (1,0,0), (1,1,0) times ``scale``."""
    box = Box(lo=np.zeros(3), lengths=np.full(3, 1e300))
    x = scale * np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0]])
    return ChainConfiguration(
        box, x, np.zeros((3, 3), dtype=np.int32), linear_chains([3]), 0, 0.0
    )


def test_regression_D382_kappa2_is_scale_free_far_from_unit_lengths():
    """D-382: kappa^2 came from squares of the eigenvalues, which overflow at
    s = 1e80 and underflow to 0/0 at s = 1e-90, so it was NaN. It is 7/16 at
    any scale, as at s = 1."""
    for scale in (1e80, 1e-90, 1.0):
        assert _shape(_three_beads(scale))["kappa2"] == pytest.approx(7 / 16, rel=1e-12)


@given(st.integers(-140, 140), st.floats(0.5, 2.0))
@example(80, 1.0)  # D-382 repros
@example(-90, 1.0)
def test_kappa2_is_the_same_at_every_scale(exponent, mantissa):
    shape = _shape(_three_beads(mantissa * 10.0**exponent))
    assert shape["kappa2"] == pytest.approx(7 / 16, rel=1e-12)
    lam1 = shape["lambda1"] / (mantissa * 10.0**exponent) ** 2
    assert lam1 == pytest.approx(1 / 3, rel=1e-12)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"r_max": 0.0}, "r_max must be positive and finite, got 0.0"),
        ({"r_max": -1.0}, "r_max must be positive and finite, got -1.0"),
        ({"r_max": math.inf}, "r_max must be positive and finite, got inf"),
        ({"r_max": math.nan}, "r_max must be positive and finite, got nan"),
        ({"r_max": 10**400}, "r_max must be positive and finite, got 1000"),
        ({"r_max": "2"}, "r_max must be positive and finite, got '2'"),
        ({"r_max": True}, "r_max must be positive and finite, got True"),
        ({"n_bins": 0}, "n_bins must be >= 1, got 0"),
        ({"n_bins": 1.5}, "n_bins must be an int, got 1.5"),
        ({"n_bins": True}, "n_bins must be an int, got True"),
        ({"r_max": 5e-324, "n_bins": 2}, "r_max 5e-324 is too small for 2 bins"),
    ],
)
def test_distribution_rejects_bad_bins(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        _distribution(ROD, **kwargs)


@pytest.mark.parametrize(
    ("r", "mean_square", "match"),
    [
        ([-1.0], 1.0, r"r must be finite and >= 0, got -1.0"),
        ([math.nan], 1.0, "every value of r must be finite"),
        (["1"], 1.0, "r must be real numbers"),
        ([1.0], 0.0, "mean_square must be positive and finite, got 0.0"),
        ([1.0], -2.0, "mean_square must be positive and finite, got -2.0"),
        ([1.0], math.inf, "mean_square must be positive and finite, got inf"),
        ([1.0], "1", "mean_square must be positive and finite, got '1'"),
    ],
)
def test_gaussian_reference_rejects_bad_input(r, mean_square, match):
    with pytest.raises(ValidationError, match=match):
        gaussian_end_to_end_distribution(r, mean_square)


@pytest.mark.parametrize(
    "helper",
    [
        lambda x, top: per_chain_gyration_tensor(x, top.chain_id),
        per_chain_end_to_end,
    ],
)
def test_per_chain_helpers_reject_a_wrong_shape(helper):
    top = linear_chains([3])
    with pytest.raises(ValidationError, match=r"positions shape \(2, 3\)"):
        helper(np.zeros((2, 3)), top)


def test_the_gyration_tensor_refuses_an_overflow():
    """Beads 9e299 apart: S_xx overflows, so no eigenvalue is defined."""
    box = Box(lo=np.zeros(3), lengths=np.full(3, 1e300))
    x = np.array([[0.0, 0, 0], [9e299, 0, 0]])
    frame = ChainConfiguration(
        box, x, np.zeros((2, 3), dtype=np.int32), linear_chains([2]), 0, 0.0
    )
    with pytest.raises(ValidationError, match="chain 0 overflows"):
        gyration_tensor_shape(frame)
    with pytest.raises(ValidationError, match="chain 0 overflows"):
        end_to_end_squared(frame)
