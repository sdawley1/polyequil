import itertools
from unittest import mock

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import PAIR_CORRELATION_NORMALIZATION
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.observables import pair, pair_correlation, window_mean
from polyequil.observables.pair import PAIR_BLOCK
from polyequil.topology import linear_chains
from polyequil.trajectory import WindowData
from tests.conftest import point_configuration, random_walk_frame, write_trajectory
from tests.strategies import frames

BOX = Box(lo=np.array([-1.0, 0.0, 2.0]), lengths=np.array([6.0, 7.0, 8.0]))
CUBE = Box(lo=np.zeros(3), lengths=np.full(3, 6.0))
binnings = st.tuples(
    st.floats(0.5, 3.0, allow_nan=False, allow_subnormal=False), st.integers(1, 40)
)


def shell_volumes(edges):
    return 4.0 * np.pi / 3.0 * np.diff(edges**3)


def brute_force_counts(frame, r_max, n_bins):
    """Unordered pair counts by a double loop, bins [lo, hi) from the edges."""
    x, lengths = frame.positions, frame.box.lengths
    edges = np.linspace(0.0, r_max, n_bins + 1)
    counts = np.zeros(n_bins, dtype=np.int64)
    for i, j in itertools.combinations(range(len(x)), 2):
        d = x[j] - x[i]
        r = np.linalg.norm(d - lengths * np.round(d / lengths))
        if r < r_max:
            counts[np.searchsorted(edges, r, side="right") - 1] += 1
    return counts


def uniform_points(n, box, seed):
    x = box.lo + np.random.default_rng(seed).uniform(size=(n, 3)) * box.lengths
    return point_configuration(x, box)


# ----- exact and independent references -----


@given(frames(BOX), binnings)
def test_histogram_matches_a_brute_force_double_loop(frame, binning):
    r_max, n_bins = binning
    result = pair_correlation(frame, r_max=r_max, n_bins=n_bins)
    counts = brute_force_counts(frame, r_max, n_bins)
    n = frame.n_beads
    edges = result.coordinates.edge_values("r")
    np.testing.assert_array_equal(result.auxiliary["pair_counts"], counts)
    np.testing.assert_array_equal(edges, np.linspace(0.0, r_max, n_bins + 1))
    np.testing.assert_allclose(
        result.coordinates.axes[0][1], 0.5 * (edges[1:] + edges[:-1]), rtol=1e-15
    )
    np.testing.assert_allclose(
        result.values,
        2 * counts * BOX.volume / (n * (n - 1) * shell_volumes(edges)),
        rtol=1e-12,
    )


@given(frames(BOX), binnings, st.integers(1, 64))
def test_counts_do_not_depend_on_the_block_size(frame, binning, block):
    """Small blocks force many row blocks, down to one row each, on small frames."""
    r_max, n_bins = binning
    with mock.patch.object(pair, "PAIR_BLOCK", block):
        result = pair_correlation(frame, r_max=r_max, n_bins=n_bins)
    np.testing.assert_array_equal(
        result.auxiliary["pair_counts"], brute_force_counts(frame, r_max, n_bins)
    )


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
    result = pair_correlation(frame, r_max=2.0, n_bins=4)
    assert result.auxiliary["pair_counts"].tolist() == [0, 0, 64 * 18 // 2, 64 * 4]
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
    assert n * n > 2 * PAIR_BLOCK  # several blocks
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
    assert n * n > 2 * PAIR_BLOCK  # several blocks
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
def test_invariant_under_translation_and_lattice_shifts(frame, binning, shift, seed):
    r_max, n_bins = binning
    cells = np.random.default_rng(seed).integers(-3, 4, size=frame.positions.shape)
    for moved_x in (frame.positions + shift, frame.positions + cells * BOX.lengths):
        moved = ChainConfiguration(
            BOX, moved_x, frame.images, frame.topology, frame.step, frame.time
        )
        np.testing.assert_allclose(
            pair_correlation(moved, r_max=r_max, n_bins=n_bins).values,
            pair_correlation(frame, r_max=r_max, n_bins=n_bins).values,
            rtol=1e-9,
            atol=1e-12,
        )


@given(frames(BOX), binnings, st.permutations(range(3)), st.integers(-3, 3))
def test_invariant_under_axis_permutation_reversal_and_images(
    frame, binning, axes, image_shift
):
    """Lattice symmetries of the box, relabelling of chains and beads, and
    image flags all leave every pair distance bit-identical."""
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
        np.testing.assert_array_equal(
            got.auxiliary["pair_counts"], expected.auxiliary["pair_counts"]
        )
        np.testing.assert_allclose(got.values, expected.values, rtol=1e-12)


@given(frames(CUBE), st.integers(1, 40))
def test_non_negative_and_counts_every_pair_inside_the_inscribed_sphere(frame, n_bins):
    result = pair_correlation(frame, r_max=3.0, n_bins=n_bins)
    d = CUBE.minimum_image(frame.positions[:, None] - frame.positions[None])
    inside = np.count_nonzero(np.linalg.norm(d, axis=2) < 3.0) - frame.n_beads
    assert np.all(result.values >= 0.0)
    assert 2 * int(result.auxiliary["pair_counts"].sum()) == inside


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
