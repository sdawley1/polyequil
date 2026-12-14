"""
Monomer-monomer pair correlation function g(r) of one frame.

A fresh implementation for orthorhombic periodic boxes, written for this
package (not a port): a minimum-image pair histogram over a cell list,
compiled with numba and threaded (:mod:`polyequil.observables._pair_kernels`),
so its cost follows the pairs within ``r_max``. The normalization is
``conventions.PAIR_CORRELATION_NORMALIZATION``. Averaging over frames and
replicas happens elsewhere
(:func:`polyequil.observables.window.window_mean`,
:class:`~polyequil.ensemble.TrajectoryEnsemble`).

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil._validation import check_bin_count, check_threads, is_real
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import PAIR_CORRELATION_NORMALIZATION, UNIT_SYSTEMS
from polyequil.errors import ValidationError
from polyequil.observables._pair_kernels import pair_histogram
from polyequil.results import ObservableResult, SeparableAxes

# ============================================================
# PUBLIC API
# ============================================================


def pair_correlation(
    configuration: ChainConfiguration,
    *,
    r_max: float,
    n_bins: int,
    threads: int = 1,
) -> ObservableResult:
    """Return the monomer-monomer pair correlation function g(r) of one frame.

    Every pair of distinct monomers counts, whether or not the two share a
    chain or a bond, at its minimum-image distance. Each frame is normalized
    by its own volume and bead count, so frames of an NPT run can be averaged:
    ``TrajectoryEnsemble(files).evaluate_windows(window_mean, windows=...,
    frame_observable=pair_correlation, r_max=..., n_bins=...)``.

    Parameters
    ----------
    configuration : ChainConfiguration
        One frame; positions may lie outside the box.
    r_max : float
        Upper end of the histogram, in the frame's length unit; at most half
        the shortest box edge.
    n_bins : int
        Number of bins of equal width ``r_max / n_bins``; bin b covers
        ``[edges[b], edges[b + 1])`` with ``edges = linspace(0, r_max,
        n_bins + 1)``. A pair whose distance equals an edge to rounding is
        binned by its distance as computed here, ``sqrt(dx dx + dy dy + dz
        dz)`` summed in that order over ``Box.minimum_image(x_j - x_i)`` for
        i < j, as a double loop would (D-280), so a symmetry that changes the
        order of the arithmetic (an axis permutation, a translation) may move
        it to the other side of that edge (D-011).
    threads : int
        Threads for the pair loop, at most ``numba.config.NUMBA_NUM_THREADS``
        (the CPU count unless set); the counts are the same for every value.
        :class:`~polyequil.execution.ExecutionPolicy` passes its
        ``threads_per_worker``.

    Returns
    -------
    ObservableResult
        Values (n_bins,) of g(r), dimensionless, on axis ``r`` (bin centres,
        with the bin edges attached), normalized as
        ``conventions.PAIR_CORRELATION_NORMALIZATION``;
        ``auxiliary["pair_counts"]`` holds the number of unordered pairs in
        each bin of this frame (a ``window_mean`` result drops them, as
        they change from frame to frame, D-010).

    Raises
    ------
    ValidationError
        If ``threads`` or ``n_bins`` is not a positive int, ``threads`` exceeds
        the threads numba can start, ``r_max`` is not a
        positive finite number, exceeds half the shortest box edge, or is so
        small that a bin's shell volume is zero, or the frame has fewer than
        two beads.

    Notes
    -----
    The cost follows the pairs within ``r_max``: beads are sorted into a
    periodic grid of cells at least ``r_max`` wide, and only neighbouring
    cells are searched. A box edge shorter than ``3 r_max`` (``r_max``
    between L/6 and L/2) holds fewer than three cells, which collapse to one
    along that edge; with every edge so, the loop runs over all N (N - 1) / 2
    pairs, compiled and threaded but quadratic in N.

    The compiled kernels are cached on disk, beside the package or in
    numba's user cache; set ``NUMBA_CACHE_DIR`` to a writable directory
    where neither is (read-only containers, nodes without a home directory),
    or they are compiled in memory at every start, about a second.

    Examples
    --------
    Two beads one sigma apart across the periodic boundary of a box of side
    10: one pair in the shell 1 <= r < 2, where an ideal gas of the same
    density would have ``(N (N - 1) / 2) v_shell / V`` pairs:

    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.observables import pair_correlation
    >>> from polyequil.topology import linear_chains
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    >>> positions = np.array([[9.5, 5, 5], [0.5, 5, 5]])
    >>> images = np.zeros((2, 3), dtype=np.int32)
    >>> config = ChainConfiguration(box, positions, images, linear_chains([2]), 0, 0.0)
    >>> result = pair_correlation(config, r_max=5.0, n_bins=5)
    >>> result.coordinates.axes[0][1].tolist()  # bin centres, sigma
    [0.5, 1.5, 2.5, 3.5, 4.5]
    >>> result.auxiliary["pair_counts"].tolist()
    [0, 1, 0, 0, 0]
    >>> shell = 4 * np.pi / 3 * (2.0**3 - 1.0**3)
    >>> bool(np.isclose(result.values[1], 1000.0 / shell))
    True
    """
    check_threads(threads)
    n, box = configuration.n_beads, configuration.box
    if n < 2:
        raise ValidationError(f"g(r) needs at least two beads, got {n}")
    edges = _checked_edges(r_max, n_bins, box)
    counts = pair_histogram(configuration.positions, box, edges, threads)
    shell_volumes = (4.0 * np.pi / 3.0) * np.diff(edges**3)
    ideal_pairs = 0.5 * n * (n - 1) / box.volume * shell_volumes
    return ObservableResult(
        values=counts / ideal_pairs,
        coordinates=SeparableAxes(
            (("r", 0.5 * (edges[:-1] + edges[1:])),), edges=(("r", edges),)
        ),
        convention={
            "quantity": "monomer-monomer pair correlation function",
            "r_units": UNIT_SYSTEMS[configuration.units][0],
            "normalization": PAIR_CORRELATION_NORMALIZATION,
        },
        auxiliary={"pair_counts": counts},
    )


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _checked_edges(r_max: float, n_bins: int, box: Box) -> NDArray[np.float64]:
    """Return the bin edges after checking ``r_max`` and ``n_bins`` against ``box``."""
    check_bin_count(n_bins)
    if not is_real(r_max):
        raise ValidationError(f"r_max must be a number, got {r_max!r}")
    try:  # D-370, D-376: NumPy holds an int beyond int64 only as an object
        finite = bool(np.isfinite(float(r_max) if isinstance(r_max, int) else r_max))
    except OverflowError:
        finite = False
    if not (finite and r_max > 0.0):
        raise ValidationError(f"r_max must be positive and finite, got {r_max}")
    half = 0.5 * float(np.min(box.lengths))
    if r_max > half:
        # Beyond L/2 the minimum image no longer holds every pair at distance r.
        raise ValidationError(
            f"r_max {r_max} exceeds half the shortest box edge, {half}"
        )
    edges: NDArray[np.float64] = np.linspace(0.0, float(r_max), int(n_bins) + 1)
    if not np.all(np.diff(edges**3) > 0.0):
        # Shells whose volume underflows to zero would turn g(r) into NaN or inf.
        raise ValidationError(
            f"r_max {r_max} is too small for {n_bins} bins: a shell volume is zero"
        )
    return edges
