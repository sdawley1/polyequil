import itertools
import os
import subprocess
import sys
import threading
from unittest import mock

import numba
import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import PAIR_CORRELATION_NORMALIZATION
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.execution import ExecutionPolicy
from polyequil.observables import _pair_kernels, pair_correlation, window_mean
from polyequil.topology import linear_chains
from polyequil.trajectory import WindowData
from tests.conftest import (
    NUMBA_THREADS,
    THREAD_COUNTS,
    point_configuration,
    random_walk_frame,
    write_trajectory,
)
from tests.strategies import frames, uniform_frames

BOX = Box(lo=np.array([-1.0, 0.0, 2.0]), lengths=np.array([6.0, 7.0, 8.0]))
CUBE = Box(lo=np.zeros(3), lengths=np.full(3, 6.0))
binnings = st.tuples(
    st.floats(0.5, 3.0, allow_nan=False, allow_subnormal=False), st.integers(1, 40)
)


def knife_edge_frame(chain_lengths, seed):
    """A frame of the ``frames(BOX)`` strategy: bonds of 0.97 from a seeded walk."""
    return random_walk_frame(
        linear_chains(chain_lengths), BOX, np.random.default_rng(seed)
    )


# D-011 and D-024: frames with r_max = 0.97, the bond length, so the bonded
# pairs sit on the last bin edge to rounding (seeds found on macOS arm64).
D011_PERMUTED = knife_edge_frame([2, 2, 3], 5)
D024_BRUTE_FORCE = knife_edge_frame([2, 5, 2], 7)
D011_TRANSLATED = knife_edge_frame([2], 1)


def shell_volumes(edges):
    return 4.0 * np.pi / 3.0 * np.diff(edges**3)


# A pair whose distance equals a bin edge to rounding falls on either side,
# depending on the order of the arithmetic (D-011, D-024). Counts are compared
# through this bracket: exact wherever no pair lies within EDGE_TIE of an edge.
# The width is empirical, not a derived bound: the rounding it must cover is
# about 1e-15 relative for the bonds here, and at most about 8e-15 absolute
# after the translations of up to 35 sigma below (measured at the smallest
# edge drawn, 0.0125, that is a margin of 1.5; everywhere else far more).
# The edge-correction lines of _pair_kernels._tally are tested exactly elsewhere
# (test_a_pair_on_or_next_to_an_edge_is_binned_by_the_half_open_rule).
EDGE_TIE = 1e-12


def reference_distances(frame):
    """Every unordered pair distance, by a double loop over minimum images."""
    x, lengths = frame.positions, frame.box.lengths
    r = np.empty(frame.n_beads * (frame.n_beads - 1) // 2)
    for k, (i, j) in enumerate(itertools.combinations(range(len(x)), 2)):
        d = x[j] - x[i]
        r[k] = np.linalg.norm(d - lengths * np.round(d / lengths))
    return r


def assert_counts_bracketed(counts, distances, r_max, n_bins):
    """Below each bin edge e, the counted pairs are those of ``distances``
    below e (1 - EDGE_TIE), plus any number of those within e (1 +- EDGE_TIE).
    """
    edges = np.linspace(0.0, r_max, n_bins + 1)[1:, None]
    below = np.cumsum(counts)
    surely = np.count_nonzero(distances < edges * (1.0 - EDGE_TIE), axis=1)
    possibly = np.count_nonzero(distances < edges * (1.0 + EDGE_TIE), axis=1)
    assert np.all(surely <= below), (below, surely)
    assert np.all(below <= possibly), (below, possibly)


def assert_same_up_to_edge_ties(got, expected, frame, r_max, n_bins, rtol):
    """Two results of one pair set agree, except for pairs tied with an edge;
    g(r) to ``rtol`` in the bins whose counts agree."""
    got_counts = got.auxiliary["pair_counts"]
    expected_counts = expected.auxiliary["pair_counts"]
    distances = reference_distances(frame)
    assert_counts_bracketed(got_counts, distances, r_max, n_bins)
    assert_counts_bracketed(expected_counts, distances, r_max, n_bins)
    same = got_counts == expected_counts
    np.testing.assert_allclose(
        got.values[same], expected.values[same], rtol=rtol, atol=1e-12
    )


THREADS = THREAD_COUNTS  # those of 1, 2 and 4 that numba's pool can run


def brute_force_counts(frame, r_max, n_bins):
    """Every unordered pair i < j once, by a double loop: the separation
    x_j - x_i through ``Box.minimum_image``, the distance sqrt(dx dx + dy dy +
    dz dz), and the half-open bin ``[edges[b], edges[b + 1])`` it lies in."""
    x, box = frame.positions, frame.box
    edges = np.linspace(0.0, r_max, n_bins + 1)
    counts = np.zeros(n_bins, dtype=np.int64)
    for i, j in itertools.combinations(range(len(x)), 2):
        d = box.minimum_image(x[j] - x[i])
        r = np.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        if r < edges[-1]:
            counts[np.searchsorted(edges, r, side="right") - 1] += 1
    return counts


def all_pairs_counts(frame, r_max, n_bins):
    """The all-pairs NumPy histogram pair_correlation used before the cell
    list, vectorized over every pair i < j whatever r_max is, with the squared
    distance summed in the fixed order of the double loop (not einsum, D-280)."""
    x, box = frame.positions, frame.box
    edges = np.linspace(0.0, r_max, n_bins + 1)
    i, j = np.triu_indices(len(x), 1)
    d = box.minimum_image(x[j] - x[i])
    r = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2])
    r = r[r < edges[-1]]
    return np.bincount(
        np.searchsorted(edges, r, side="right") - 1, minlength=n_bins
    ).astype(np.int64)


def counts_for(frame, r_max, n_bins, threads=1):
    return pair_correlation(
        frame, r_max=r_max, n_bins=n_bins, threads=threads
    ).auxiliary["pair_counts"]


def uniform_points(n, box, seed):
    x = box.lo + np.random.default_rng(seed).uniform(size=(n, 3)) * box.lengths
    return point_configuration(x, box)


# ----- exact and independent references -----


@given(frames(BOX), binnings)
@example(D024_BRUTE_FORCE, (0.97, 1))
def test_histogram_matches_a_brute_force_double_loop(frame, binning):
    r_max, n_bins = binning
    result = pair_correlation(frame, r_max=r_max, n_bins=n_bins)
    counts = result.auxiliary["pair_counts"]
    assert_counts_bracketed(counts, reference_distances(frame), r_max, n_bins)
    n = frame.n_beads
    edges = result.coordinates.edge_values("r")
    np.testing.assert_array_equal(edges, np.linspace(0.0, r_max, n_bins + 1))
    np.testing.assert_allclose(
        result.coordinates.axes[0][1], 0.5 * (edges[1:] + edges[:-1]), rtol=1e-15
    )
    np.testing.assert_allclose(
        result.values,
        2 * counts * BOX.volume / (n * (n - 1) * shell_volumes(edges)),
        rtol=1e-12,
    )


@settings(deadline=None)
@given(frames(BOX), binnings)
@example(D024_BRUTE_FORCE, (0.97, 1))
@example(D011_PERMUTED, (0.97, 1))
@example(D011_TRANSLATED, (0.97, 1))
def test_counts_equal_a_brute_force_double_loop_for_every_thread_count(frame, binning):
    """Oracle: the cell-list kernel, the former all-pairs NumPy histogram and
    a double loop bin every pair alike, so the integer counts are equal
    exactly, pairs on a bin edge included, for every thread count."""
    r_max, n_bins = binning
    expected = brute_force_counts(frame, r_max, n_bins)
    np.testing.assert_array_equal(all_pairs_counts(frame, r_max, n_bins), expected)
    for threads in THREADS:
        np.testing.assert_array_equal(
            counts_for(frame, r_max, n_bins, threads), expected
        )


@settings(deadline=None)
@given(uniform_frames(max_beads=60), st.floats(0.05, 1.0), st.integers(1, 40))
def test_counts_equal_a_brute_force_double_loop_in_any_box(frame, fraction, n_bins):
    """Boxes of unequal sides and dense points fill many cells of the grid."""
    r_max = fraction * 0.5 * float(np.min(frame.box.lengths))
    expected = brute_force_counts(frame, r_max, n_bins)
    for threads in THREADS:
        np.testing.assert_array_equal(
            counts_for(frame, r_max, n_bins, threads), expected
        )


@settings(deadline=None)
@given(frames(BOX), binnings, st.floats(1e-3, 1e3))
@example(D024_BRUTE_FORCE, (0.97, 1), 1e-3)
def test_counts_do_not_depend_on_the_cell_grid(frame, binning, cells_per_bead):
    """Coarser grids, down to a single cell, hold the same pairs."""
    r_max, n_bins = binning
    expected = all_pairs_counts(frame, r_max, n_bins)
    with mock.patch.object(_pair_kernels, "CELLS_PER_BEAD", cells_per_bead):
        for threads in THREADS:
            np.testing.assert_array_equal(
                counts_for(frame, r_max, n_bins, threads), expected
            )


def test_large_frames_match_the_all_pairs_histogram_exactly():
    """Thousands of beads in a melt-density box: many cells and every thread
    count, against the vectorized all-pairs histogram (a double loop is too
    slow here), at a short cutoff and at half the box."""
    box = Box(lo=np.array([-2.0, 0.0, 1.0]), lengths=np.array([12.0, 13.0, 14.0]))
    frame = uniform_points(3000, box, 11)
    assert _pair_kernels.cell_grid(box, 2.5, 3000).tolist() == [4, 5, 5]
    assert _pair_kernels.cell_grid(box, 6.0, 3000).tolist() == [1, 1, 1]
    for r_max, n_bins in ((2.5, 50), (6.0, 120)):
        expected = all_pairs_counts(frame, r_max, n_bins)
        for threads in THREADS:
            np.testing.assert_array_equal(
                counts_for(frame, r_max, n_bins, threads), expected
            )


EDGE_BOX = Box(lo=np.zeros(3), lengths=np.full(3, 8.0))


@given(
    st.floats(0.5, 3.0, allow_nan=False, allow_subnormal=False),
    st.integers(1, 40),
    st.integers(1, 40),
    st.sampled_from([-1, 0, 1]),
)
@example(0.7, 3, 1, 0)  # a pair exactly on an inexact edge (review P1)
@example(0.7, 4, 3, 0)
@example(0.7, 5, 3, 0)
@example(0.7, 6, 1, 0)
def test_a_pair_on_or_next_to_an_edge_is_binned_by_the_half_open_rule(
    r_max, n_bins, edge, step
):
    """Two beads ``r`` apart along x from the origin: the separation is exact
    and sqrt(fl(r * r)) == r, so the bin is fixed by ``[edges[b], edges[b+1])``
    with no rounding ambiguity, at an edge and one ulp either side of it.
    Guards the edge correction of ``_pair_kernels._tally``, which the edge-tie
    bracket of the other tests cannot see."""
    edge = min(edge, n_bins)
    edges = np.linspace(0.0, r_max, n_bins + 1)
    r = float(edges[edge])
    if step:
        r = float(np.nextafter(r, np.inf if step > 0 else 0.0))
    frame = point_configuration(np.array([[0.0, 1.0, 1.0], [r, 1.0, 1.0]]), EDGE_BOX)
    counts = pair_correlation(frame, r_max=r_max, n_bins=n_bins).auxiliary[
        "pair_counts"
    ]
    expected = np.zeros(n_bins, dtype=np.int64)
    if r < r_max:
        expected[np.searchsorted(edges, r, side="right") - 1] = 1
    np.testing.assert_array_equal(counts, expected)


def test_two_points_across_the_boundary():
    box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    frame = point_configuration(np.array([[0.5, 5.0, 5.0], [9.5, 5.0, 5.0]]), box)
    result = pair_correlation(frame, r_max=5.0, n_bins=5)
    assert result.auxiliary["pair_counts"].tolist() == [0, 1, 0, 0, 0]
    expected = 1000.0 / (4.0 * np.pi / 3.0 * (2.0**3 - 1.0**3))
    np.testing.assert_allclose(result.values, [0, expected, 0, 0, 0], rtol=1e-14)


def test_simple_cubic_lattice_shell_counts():
    """4^3 sites of spacing 1: 6 neighbours at 1, 12 at sqrt 2, 8 at sqrt 3.

    The edges 0, 0.5, 1, 1.5, 2 are exact, so this also pins the bins as
    [lo, hi): r = 1 falls in [1, 1.5) and r = 2 = r_max is not counted.
    """
    sites = np.array(list(itertools.product(range(4), repeat=3)), dtype=np.float64)
    frame = point_configuration(sites, Box(lo=np.zeros(3), lengths=np.full(3, 4.0)))
    for threads in THREADS:
        assert counts_for(frame, 2.0, 4, threads).tolist() == [0, 0, 576, 256]
    result = pair_correlation(frame, r_max=2.0, n_bins=4)
    density = 64 * 63 / 64.0
    np.testing.assert_allclose(
        result.values[2:],
        [
            2 * 576 / (density * 4 * np.pi / 3 * (1.5**3 - 1.0)),
            2 * 256 / (density * 4 * np.pi / 3 * (2.0**3 - 1.5**3)),
        ],
        rtol=1e-14,
    )


def test_ideal_gas_gives_one_within_sampling_error():
    """T1. Pair indicators of uniform periodic points are pairwise independent,
    so a bin expecting mu pairs has variance mu (1 - p) < mu."""
    n, r_max, n_bins = 2000, 5.0, 25
    box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    assert np.prod(_pair_kernels.cell_grid(box, r_max, n)) == 1  # r_max = L/2
    result = pair_correlation(uniform_points(n, box, 7), r_max=r_max, n_bins=n_bins)
    edges = result.coordinates.edge_values("r")
    mu = 0.5 * n * (n - 1) * shell_volumes(edges) / box.volume
    assert np.all(np.abs(result.values - 1.0) < 5.0 / np.sqrt(mu))


def test_matches_mdanalysis_interrdf():
    """Independent oracle; InterRDF counts ordered pairs and divides by N(N-1).

    MDAnalysis works in single precision. Sites on a 1/16 grid make every
    separation and squared distance exact in float32 too, and no distance is
    within float32 rounding of a bin edge (asserted), so both codes must put
    every pair in the same bin.
    """
    mda = pytest.importorskip("MDAnalysis")
    rdf = pytest.importorskip("MDAnalysis.analysis.rdf")
    n, r_max, n_bins = 1500, 3.9, 61
    box = Box(lo=np.zeros(3), lengths=np.array([8.0, 9.0, 10.0]))
    cells = (16 * box.lengths).astype(np.int64)
    x = np.random.default_rng(3).integers(0, cells, size=(n, 3)) / 16.0
    r = np.linalg.norm(box.minimum_image(x[:, None] - x[None]), axis=2)
    in_bins = r[(r > 0.0) & (r < r_max + 1.0)] * (n_bins / r_max)
    assert np.min(np.abs(in_bins - np.round(in_bins))) * (r_max / n_bins) > 1e-5
    universe = mda.Universe.empty(n, trajectory=True)
    universe.load_new(x[None], order="fac")
    universe.dimensions = [*box.lengths, 90.0, 90.0, 90.0]
    atoms = universe.atoms
    reference = rdf.InterRDF(
        atoms, atoms, nbins=n_bins, range=(0.0, r_max), exclusion_block=(1, 1)
    ).run()
    result = pair_correlation(point_configuration(x, box), r_max=r_max, n_bins=n_bins)
    np.testing.assert_array_equal(
        2 * result.auxiliary["pair_counts"], reference.results.count
    )
    np.testing.assert_allclose(result.values, reference.results.rdf, rtol=1e-12)
    np.testing.assert_allclose(
        result.coordinates.axes[0][1], reference.results.bins, rtol=1e-12
    )


# ----- invariances and bounds -----


@given(
    frames(BOX),
    binnings,
    st.lists(st.floats(-20.0, 20.0), min_size=3, max_size=3),
    st.integers(0, 2**32 - 1),
)
@example(D011_TRANSLATED, (0.97, 1), [0.0, 0.0, 0.0], 0)
def test_invariant_under_translation_and_lattice_shifts(frame, binning, shift, seed):
    r_max, n_bins = binning
    cells = np.random.default_rng(seed).integers(-3, 4, size=frame.positions.shape)
    expected = pair_correlation(frame, r_max=r_max, n_bins=n_bins)
    for moved_x in (frame.positions + shift, frame.positions + cells * BOX.lengths):
        moved = ChainConfiguration(
            BOX, moved_x, frame.images, frame.topology, frame.step, frame.time
        )
        got = pair_correlation(moved, r_max=r_max, n_bins=n_bins)
        assert_same_up_to_edge_ties(got, expected, frame, r_max, n_bins, 1e-9)


@given(frames(BOX), binnings, st.permutations(range(3)), st.integers(-3, 3))
@example(D011_PERMUTED, (0.97, 1), [0, 2, 1], 0)
def test_invariant_under_axis_permutation_reversal_and_images(
    frame, binning, axes, image_shift
):
    """Lattice symmetries of the box, relabelling of chains and beads, and
    image flags leave every pair distance unchanged up to the order of the
    arithmetic, which can move a pair tied with a bin edge (D-011)."""
    r_max, n_bins = binning
    top = frame.topology
    box = Box(lo=BOX.lo[axes], lengths=BOX.lengths[axes])
    permuted = ChainConfiguration(
        box, frame.positions[:, axes], frame.images + image_shift, top, 0, 0.0
    )
    relabelled = ChainConfiguration(
        BOX,
        frame.positions[::-1],
        frame.images,
        linear_chains(top.chain_lengths[::-1]),
        0,
        0.0,
    )
    expected = pair_correlation(frame, r_max=r_max, n_bins=n_bins)
    for other in (permuted, relabelled):
        got = pair_correlation(other, r_max=r_max, n_bins=n_bins)
        assert_same_up_to_edge_ties(got, expected, frame, r_max, n_bins, 1e-12)


@given(frames(CUBE), st.integers(1, 40))
def test_non_negative_and_counts_every_pair_inside_the_inscribed_sphere(frame, n_bins):
    result = pair_correlation(frame, r_max=3.0, n_bins=n_bins)
    d = CUBE.minimum_image(frame.positions[:, None] - frame.positions[None])
    inside = np.count_nonzero(np.linalg.norm(d, axis=2) < 3.0) - frame.n_beads
    assert np.all(result.values >= 0.0)
    assert 2 * int(result.auxiliary["pair_counts"].sum()) == inside


@pytest.mark.parametrize(
    ("frame", "transform"),
    [(D011_PERMUTED, "permute"), (D011_TRANSLATED, "lattice")],
)
def test_regression_D011_bonds_on_the_last_bin_edge(frame, transform):
    """D-011: with r_max equal to the bond length, an exactly invariant
    transformation moves a bonded pair across the last edge; the results
    agree once that tie is allowed for."""
    if transform == "permute":
        axes = [0, 2, 1]
        box = Box(lo=BOX.lo[axes], lengths=BOX.lengths[axes])
        x = frame.positions[:, axes]
    else:
        box = BOX
        cells = np.random.default_rng(0).integers(-3, 4, size=frame.positions.shape)
        x = frame.positions + cells * BOX.lengths
    other = ChainConfiguration(box, x, frame.images, frame.topology, 0, 0.0)
    expected = pair_correlation(frame, r_max=0.97, n_bins=1)
    got = pair_correlation(other, r_max=0.97, n_bins=1)
    assert_same_up_to_edge_ties(got, expected, frame, 0.97, 1, 1e-12)


def test_regression_D024_a_pair_at_r_max_is_counted_on_either_side():
    """D-024: two beads 0.97 apart with r_max = 0.97, in random orientations.
    The count of pair_correlation may differ from the reference's r < r_max
    (on macOS arm64, about 12 of these 500 orientations do; whether any do
    depends on the platform's rounding, so that is not asserted), and lies in
    the bracket for all.
    """
    rng = np.random.default_rng(0)
    for _ in range(500):
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        a = BOX.lo + rng.uniform(size=3) * BOX.lengths
        frame = point_configuration(np.array([a, a + 0.97 * u]), BOX)
        counts = pair_correlation(frame, r_max=0.97, n_bins=1).auxiliary["pair_counts"]
        assert_counts_bracketed(counts, reference_distances(frame), 0.97, 1)


@pytest.mark.parametrize(
    ("frame", "expected"), [(D024_BRUTE_FORCE, [3]), (D011_PERMUTED, [2])]
)
def test_regression_D280_edge_pairs_are_binned_as_a_double_loop_bins_them(
    frame, expected
):
    """D-280: the squared distance was summed by einsum, whose order is not
    the double loop's, so pairs on the last edge (r_max = 0.97, the bond)
    were counted that the double loop excludes: 4 and 3 here."""
    assert brute_force_counts(frame, 0.97, 1).tolist() == expected
    for threads in THREADS:
        assert counts_for(frame, 0.97, 1, threads).tolist() == expected


# ----- conventions and the ensemble -----


def test_convention_names_the_normalization_and_the_length_unit():
    rng = np.random.default_rng(0)
    top = linear_chains([4, 4])
    lj = random_walk_frame(top, BOX, rng)
    real = random_walk_frame(top, BOX, rng, units="real")
    convention = pair_correlation(lj, r_max=2.0, n_bins=4).convention
    assert convention["normalization"] == PAIR_CORRELATION_NORMALIZATION
    assert convention["r_units"] == "sigma"
    assert pair_correlation(real, r_max=2.0, n_bins=4).convention["r_units"] == (
        "angstrom"
    )


def test_window_mean_averages_frames_of_different_volume():
    """NPT: each frame is normalized by its own V; the binning is what must match."""
    rng = np.random.default_rng(1)
    top = linear_chains([5, 5, 5])
    x = rng.uniform(0.0, 6.0, size=(2, 15, 3))
    window = WindowData(
        topology=top,
        steps=np.array([0, 100]),
        times=np.array([0.0, 1.0]),
        box_lo=np.zeros((2, 3)),
        box_hi=np.array([[6.0, 6.0, 6.0], [6.5, 6.5, 6.5]]),
        positions=x,
        images=np.zeros((2, 15, 3), dtype=np.int32),
        velocities=None,
        images_source="dump",
    )
    got = window_mean(window, frame_observable=pair_correlation, r_max=3.0, n_bins=6)
    frames_ = [
        pair_correlation(window.frame(k), r_max=3.0, n_bins=6).values for k in (0, 1)
    ]
    np.testing.assert_allclose(got.values, np.mean(frames_, axis=0), rtol=1e-14)


def test_block_averages_through_the_ensemble(tmp_path):
    paths = [
        write_trajectory(tmp_path / f"r{k}.h5", seed=k, root_seed=k) for k in range(3)
    ]
    result = TrajectoryEnsemble(paths).evaluate_windows(
        window_mean,
        windows=[(0.0, 0.1), (0.2, 0.3)],
        frame_observable=pair_correlation,
        r_max=3.0,
        n_bins=6,
    )
    assert result.mean.shape == (2, 6)
    assert result.has_uncertainty


# ----- error contract -----


@pytest.mark.parametrize("r_max", [0.0, -1.0, np.nan, np.inf, "2", True, None])
def test_r_max_that_is_not_a_positive_finite_number_raises(r_max):
    frame = uniform_points(4, CUBE, 0)
    with pytest.raises(ValidationError, match="r_max"):
        pair_correlation(frame, r_max=r_max, n_bins=4)


@pytest.mark.parametrize("n_bins", [0, -3, 2.0, "4", True, None])
def test_n_bins_that_is_not_a_positive_int_raises(n_bins):
    frame = uniform_points(4, CUBE, 0)
    with pytest.raises(ValidationError, match="n_bins"):
        pair_correlation(frame, r_max=2.0, n_bins=n_bins)


def test_r_max_beyond_half_the_shortest_box_edge_raises():
    frame = uniform_points(4, BOX, 0)
    assert pair_correlation(frame, r_max=3.0, n_bins=4).values.shape == (4,)
    with pytest.raises(ValidationError, match=r"r_max .* half the shortest box"):
        pair_correlation(frame, r_max=np.nextafter(3.0, 4.0), n_bins=4)


@pytest.mark.parametrize(("r_max", "n_bins"), [(1e-300, 3), (5e-324, 3), (1e-110, 10)])
def test_r_max_too_small_for_its_bins_raises(r_max, n_bins):
    """Shell volumes that underflow to zero would give NaN or inf, not g(r)."""
    frame = uniform_points(4, CUBE, 0)
    with pytest.raises(ValidationError, match="r_max"):
        pair_correlation(frame, r_max=r_max, n_bins=n_bins)


def test_a_single_bead_raises():
    frame = uniform_points(1, CUBE, 0)
    with pytest.raises(ValidationError, match="at least two beads"):
        pair_correlation(frame, r_max=2.0, n_bins=4)


@pytest.mark.parametrize("threads", [0, 1.5, True, "2"])
def test_threads_that_are_not_a_positive_int_raise(threads):
    frame = uniform_points(4, CUBE, 0)
    with pytest.raises(ValidationError, match="threads"):
        pair_correlation(frame, r_max=2.0, n_bins=4, threads=threads)


@pytest.mark.parametrize("excess", [1, 100])
def test_threads_beyond_the_numba_pool_raise(excess):
    frame = uniform_points(4, CUBE, 0)
    threads = NUMBA_THREADS + excess
    with pytest.raises(ValidationError, match=f"threads {threads} exceeds"):
        pair_correlation(frame, r_max=2.0, n_bins=4, threads=threads)


# ----- threads and the execution layer -----


def test_the_numba_thread_count_is_restored_after_the_call():
    frame = uniform_points(200, CUBE, 0)
    previous = numba.get_num_threads()
    try:
        for before in THREADS:
            numba.set_num_threads(before)
            for threads in THREADS:
                pair_correlation(frame, r_max=2.0, n_bins=4, threads=threads)
                assert numba.get_num_threads() == before
    finally:
        numba.set_num_threads(previous)


def test_concurrent_calls_from_python_threads_agree():
    """Threaded kernels launched from several Python threads at once (which
    the workqueue threading layer would abort on) give the serial counts."""
    frame = uniform_points(1500, Box(lo=np.zeros(3), lengths=np.full(3, 11.0)), 5)
    expected = counts_for(frame, 3.0, 30)
    results = [None] * 4

    def work(k):
        results[k] = counts_for(frame, 3.0, 30, THREADS[-1])

    workers = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    for got in results:
        np.testing.assert_array_equal(got, expected)


def test_serial_inner_and_hybrid_execution_agree_bit_for_bit(tmp_path):
    """The execution policy's threads reach pair_correlation; the counts, and
    so g(r) and its error bars, do not depend on how the CPUs are split."""
    paths = [
        write_trajectory(tmp_path / f"r{k}.h5", seed=k, root_seed=k) for k in range(2)
    ]
    ensemble = TrajectoryEnsemble(paths)
    threads = THREADS[-1]
    policies = [
        ExecutionPolicy(total_cpus=threads),
        ExecutionPolicy("inner", total_cpus=threads),
        ExecutionPolicy(
            "outer",
            total_cpus=2 * threads,
            ensemble_workers=2,
            threads_per_worker=threads,
        ),
    ]
    results = [
        ensemble.evaluate(pair_correlation, execution=p, r_max=3.0, n_bins=12)
        for p in policies
    ]
    assert results[1].metadata["execution"]["threads_per_worker"] == threads
    for other in results[1:]:
        np.testing.assert_array_equal(other.mean, results[0].mean)
        np.testing.assert_array_equal(
            other.standard_deviation, results[0].standard_deviation
        )


def test_regression_D282_kernels_compile_where_no_cache_is_writable(tmp_path):
    """D-282: ``njit(cache=True)`` raised "cannot cache function" at
    decoration, and so at ``import polyequil.observables``, where neither the
    source directory, the home directory nor NUMBA_CACHE_DIR was writable.
    A kernel defined in a read-only directory, with a read-only home and a
    read-only NUMBA_CACHE_DIR, now compiles in memory and runs."""
    source, home, cache = (tmp_path / name for name in ("src", "home", "cache"))
    for directory in (source, home, cache):
        directory.mkdir()
    (source / "readonly_kernel.py").write_text(
        "from polyequil.observables._pair_kernels import _jit\n\n"
        "@_jit\n"
        "def twice(x):\n"
        "    return 2 * x\n"
    )
    for directory in (source, home, cache):
        directory.chmod(0o555)
    env = {
        **os.environ,
        "HOME": str(home),
        "XDG_CACHE_HOME": str(home),
        "NUMBA_CACHE_DIR": str(cache),
        "PYTHONPATH": os.pathsep.join([str(source), *sys.path]),
    }
    try:
        run = subprocess.run(
            [sys.executable, "-c", "import readonly_kernel as k; print(k.twice(21))"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
    finally:
        for directory in (source, home, cache):
            directory.chmod(0o755)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "42"
