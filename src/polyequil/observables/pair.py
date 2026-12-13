"""
Monomer-monomer pair correlation function g(r) of one frame.

A fresh implementation for orthorhombic periodic boxes, written for this
package (not a port): a blocked minimum-image pair histogram in NumPy. The
normalization is ``conventions.PAIR_CORRELATION_NORMALIZATION``. Averaging
over frames and replicas happens elsewhere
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
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import PAIR_CORRELATION_NORMALIZATION, UNIT_SYSTEMS
from polyequil.errors import ValidationError
from polyequil.observables._validation import check_bin_count, check_threads
from polyequil.results import ObservableResult, SeparableAxes

# ============================================================
# CONSTANTS
# ============================================================

# Pair separations held in memory at once (about 6 MB of float64 per array).
PAIR_BLOCK: int = 1 << 18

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
        binned by its distance as computed here, so a symmetry that changes
        the order of the arithmetic (an axis permutation, a translation) may
        move it to the other side of that edge (D-011).
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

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
        If ``threads`` or ``n_bins`` is not a positive int, ``r_max`` is not a
        positive finite number, exceeds half the shortest box edge, or is so
        small that a bin's shell volume is zero, or the frame has fewer than
        two beads.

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
    counts = _pair_counts(configuration.positions, box, edges)
    assert counts.sum() <= n * (n - 1) // 2, "no pair is counted twice"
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
    if isinstance(r_max, (bool, np.bool_)) or not isinstance(
        r_max, (int, float, np.integer, np.floating)
    ):
        raise ValidationError(f"r_max must be a number, got {r_max!r}")
    if not (np.isfinite(r_max) and r_max > 0.0):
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


def _pair_counts(
    positions: NDArray[np.float64], box: Box, edges: NDArray[np.float64]
) -> NDArray[np.int64]:
    """Return how many unordered pairs fall in each bin ``[edges[b], edges[b + 1])``."""
    n, n_bins = positions.shape[0], edges.shape[0] - 1
    counts = np.zeros(n_bins, dtype=np.int64)
    rows = max(1, PAIR_BLOCK // n)
    for start in range(0, n - 1, rows):
        stop = min(n - 1, start + rows)
        later = positions[start + 1 :]
        separations = box.minimum_image(later[None, :, :] - positions[start:stop, None])
        r = np.sqrt(np.einsum("ijk,ijk->ij", separations, separations))
        # Row a is bead start + a and column c is bead start + 1 + c, so c >= a
        # keeps each pair once (j > i).
        once = np.arange(later.shape[0]) >= np.arange(stop - start)[:, None]
        r = r[once & (r < edges[-1])]
        index = np.minimum((r * (n_bins / edges[-1])).astype(np.int64), n_bins - 1)
        # The product can round across an edge; the edges define the bins.
        index -= r < edges[index]
        index += r >= edges[index + 1]
        assert index.size == 0 or (index.min() >= 0 and index.max() < n_bins), (
            "every kept pair lands in a bin"
        )
        counts += np.bincount(index, minlength=n_bins)
    return counts
