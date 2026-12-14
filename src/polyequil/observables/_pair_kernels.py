"""
Cell-list pair histogram for g(r), compiled with numba and threaded with prange.

Beads are sorted into a periodic grid of cells at least ``r_max`` wide, so a
pair closer than ``r_max`` lies in one cell or in two neighbouring cells, and
the cost follows the pairs within the cutoff instead of all N(N - 1)/2. Each
pair is visited once (its own cell, then half of the 26 neighbours) and its
distance is formed as ``Box.minimum_image`` and the former all-pairs
histogram form it: ``d = x_j - x_i`` for bead indices i < j, ``d - L
floor(d / L + 1/2)``, then ``sqrt(dx dx + dy dy + dz dz)``, with no
``fastmath``. The counts are therefore those of a brute-force double loop
exactly, pairs on a bin edge included, whatever the grid or thread count.

Threads split the beads in a strided pattern, each into its own integer
histogram, summed at the end: integer sums do not depend on their order.

The kernels are cached on disk beside this file, else in numba's user cache
directory, else where ``NUMBA_CACHE_DIR`` points; where none is writable they
are compiled in memory at each start (D-282).

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypeVar, cast

# ----- third party -----
import numba
import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

# ----- local -----
from polyequil.box import Box
from polyequil.errors import ValidationError

# ============================================================
# CONSTANTS
# ============================================================

# Most cells per bead: a finer grid (r_max small next to the spacing) only
# adds empty cells to visit.
CELLS_PER_BEAD: float = 2.0
# Relative margin of a cell side over r_max: cells are assigned from wrapped
# positions, distances from unwrapped differences, and the two may disagree
# by rounding (about 1e-16 relative to the coordinates).
CELL_MARGIN: float = 1e-6
# Every offset to a neighbouring cell, lexicographically positive: half of
# the 26, so each pair of distinct cells is visited from one side only.
_HALF_SHELL: NDArray[np.int64] = np.array(
    [o for o in np.ndindex(3, 3, 3) if (np.array(o) - 1).tolist() > [0, 0, 0]],
    dtype=np.int64,
) - np.int64(1)
# Serializes the parallel launches of this module's kernels (only these: a
# parallel kernel elsewhere in the package must take it too). The workqueue
# threading layer aborts the process when two Python threads launch parallel
# kernels at once, and the thread count set per launch is per process.
_LAUNCH_LOCK = threading.Lock()

_F = TypeVar("_F", bound=Callable[..., object])

# ============================================================
# PUBLIC API
# ============================================================


def pair_histogram(
    positions: NDArray[np.float64],
    box: Box,
    edges: NDArray[np.float64],
    threads: int,
) -> NDArray[np.int64]:
    """Return how many unordered pairs fall in each bin ``[edges[b], edges[b + 1])``.

    Parameters
    ----------
    positions : NDArray[np.float64]
        Finite bead positions, shape (n, 3); they may lie outside the box.
    box : Box
        Periodic cell; ``edges[-1]`` must be at most half its shortest edge.
    edges : NDArray[np.float64]
        Equal-width bin edges from 0 (``linspace(0, r_max, n_bins + 1)``),
        shape (n_bins + 1,).
    threads : int
        Threads to use, at most ``numba.config.NUMBA_NUM_THREADS``.

    Returns
    -------
    NDArray[np.int64]
        Pair counts, shape (n_bins,).

    Raises
    ------
    ValidationError
        If ``threads`` exceeds the threads numba can start.

    Examples
    --------
    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    >>> x = np.array([[9.5, 5.0, 5.0], [0.5, 5.0, 5.0], [5.0, 5.0, 5.0]])
    >>> pair_histogram(x, box, np.linspace(0.0, 5.0, 6), threads=1).tolist()
    [0, 1, 0, 0, 2]
    """
    r_max, n, n_bins = float(edges[-1]), positions.shape[0], edges.shape[0] - 1
    assert r_max <= 0.5 * float(np.min(box.lengths)), "minimum image holds"
    grid = cell_grid(box, r_max, n)
    cells, starts, order = _cell_members(positions, box, grid)
    offsets = _neighbour_offsets(grid)
    xs = np.ascontiguousarray(positions[order], dtype=np.float64)
    tables = (xs, order, cells, starts, grid, offsets, box.lengths, edges)
    scale = n_bins / r_max
    if threads == 1:
        counts = np.zeros(n_bins, dtype=np.int64)
        _count_beads(0, 1, *tables, scale, counts)
    else:
        rows = np.zeros((threads, n_bins), dtype=np.int64)
        with _numba_threads(threads):
            _count_beads_parallel(*tables, scale, rows)
        counts = rows.sum(axis=0)
    assert counts.sum() <= n * (n - 1) // 2, "no pair is counted twice"
    return counts


def thread_limit() -> int:
    """Return how many threads numba can start (``NUMBA_NUM_THREADS``)."""
    return int(numba.config.NUMBA_NUM_THREADS)  # type: ignore[attr-defined]


def check_thread_limit(threads: int) -> None:
    """Raise ``ValidationError`` if numba cannot start ``threads`` threads.

    Examples
    --------
    >>> check_thread_limit(1)
    """
    limit = thread_limit()
    if threads > limit:
        raise ValidationError(
            f"threads {threads} exceeds the {limit} threads numba can start "
            "(NUMBA_NUM_THREADS)"
        )


def start_threads() -> None:
    """Start numba's thread pool, loading its OpenMP runtime, if not yet done.

    A ``threadpoolctl`` limit applies only to runtimes already loaded; one
    loaded by a later first launch comes up with every core (D-281). Call
    this before applying the limit.
    """
    with _LAUNCH_LOCK:
        assert _touch_pool(2) == 1, "the pool ran the loop"


def cell_grid(box: Box, r_max: float, n_beads: int) -> NDArray[np.int64]:
    """Return the cells per axis: sides over ``r_max``, at most ``CELLS_PER_BEAD``.

    An axis with fewer than three cells gets one, so that the neighbours of a
    cell along it are distinct cells.

    Examples
    --------
    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> box = Box(lo=np.zeros(3), lengths=np.array([10.0, 20.0, 5.0]))
    >>> cell_grid(box, 2.5, 1000).tolist()
    [3, 7, 1]
    """
    cap = max(1, int(np.cbrt(CELLS_PER_BEAD * n_beads)))
    grid = np.floor(box.lengths / (r_max * (1.0 + CELL_MARGIN))).astype(np.int64)
    grid = np.minimum(grid, cap)
    grid[grid < 3] = 1
    return grid


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _jit(function: _F) -> _F:
    """Compile ``function`` with numba, releasing the GIL, keeping its signature."""
    return _compiled(function, nogil=True)


def _jit_parallel(function: _F) -> _F:
    """Compile ``function`` with numba's prange threading."""
    return _compiled(function, parallel=True)


def _compiled(function: _F, *, nogil: bool = False, parallel: bool = False) -> _F:
    """Compile with a disk cache, or in memory where no cache is writable (D-282)."""
    try:
        dispatcher = njit(cache=True, nogil=nogil, parallel=parallel)(function)
    except RuntimeError:  # "cannot cache function ...: no locator available"
        dispatcher = njit(nogil=nogil, parallel=parallel)(function)
    return cast("_F", dispatcher)


def _cell_members(
    positions: NDArray[np.float64], box: Box, grid: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Return each sorted bead's cell, each cell's first sorted bead, and the order."""
    fractional = box.to_fractional(positions)
    fractional -= np.floor(fractional)
    index = np.minimum((fractional * grid).astype(np.int64), grid - 1)
    flat = (index[:, 0] * grid[1] + index[:, 1]) * grid[2] + index[:, 2]
    order = np.argsort(flat, kind="stable").astype(np.int64)
    sizes = np.bincount(flat, minlength=int(np.prod(grid)))
    starts = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    assert starts[-1] == positions.shape[0], "every bead is in one cell"
    return flat[order], starts, order


def _neighbour_offsets(grid: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return the half-shell offsets, without moves along a one-cell axis."""
    moves = np.all((_HALF_SHELL == 0) | (grid > 1), axis=1)
    return np.ascontiguousarray(_HALF_SHELL[moves])


@contextmanager
def _numba_threads(threads: int) -> Iterator[None]:
    """Run numba's parallel loops with ``threads`` threads, then restore the count."""
    check_thread_limit(threads)
    with _LAUNCH_LOCK:
        previous = numba.get_num_threads()
        numba.set_num_threads(threads)
        try:
            yield
        finally:
            numba.set_num_threads(previous)


@_jit
def _tally(
    p: int,
    q: int,
    xs: NDArray[np.float64],
    order: NDArray[np.int64],
    lengths: NDArray[np.float64],
    edges: NDArray[np.float64],
    scale: float,
    counts: NDArray[np.int64],
) -> None:
    """Bin the pair of sorted beads p and q, from the lower bead index."""
    i, j = (p, q) if order[p] < order[q] else (q, p)
    r2 = 0.0
    for k in range(3):
        d = xs[j, k] - xs[i, k]
        d = d - lengths[k] * np.floor(d / lengths[k] + 0.5)
        r2 += d * d
    r = np.sqrt(r2)
    n_bins = edges.shape[0] - 1
    if r < edges[n_bins]:
        b = min(int(r * scale), n_bins - 1)
        # The product can round across an edge; the edges define the bins.
        if r < edges[b]:
            b -= 1
        if r >= edges[b + 1]:
            b += 1
        counts[b] += 1


@_jit
def _count_beads(
    first: int,
    stride: int,
    xs: NDArray[np.float64],
    order: NDArray[np.int64],
    cells: NDArray[np.int64],
    starts: NDArray[np.int64],
    grid: NDArray[np.int64],
    offsets: NDArray[np.int64],
    lengths: NDArray[np.float64],
    edges: NDArray[np.float64],
    scale: float,
    counts: NDArray[np.int64],
) -> None:
    """Bin the pairs of sorted beads first, first + stride, ... with later partners.

    A bead's partners are the beads after it in its own cell and every bead
    of its half-shell neighbour cells.
    """
    for p in range(first, xs.shape[0], stride):
        a = cells[p]
        for q in range(p + 1, starts[a + 1]):
            _tally(p, q, xs, order, lengths, edges, scale, counts)
        ax, ay, az = a // (grid[1] * grid[2]), (a // grid[2]) % grid[1], a % grid[2]
        for o in range(offsets.shape[0]):
            bx = (ax + offsets[o, 0]) % grid[0]
            by = (ay + offsets[o, 1]) % grid[1]
            bz = (az + offsets[o, 2]) % grid[2]
            b = (bx * grid[1] + by) * grid[2] + bz
            for q in range(starts[b], starts[b + 1]):
                _tally(p, q, xs, order, lengths, edges, scale, counts)


@_jit_parallel
def _count_beads_parallel(
    xs: NDArray[np.float64],
    order: NDArray[np.int64],
    cells: NDArray[np.int64],
    starts: NDArray[np.int64],
    grid: NDArray[np.int64],
    offsets: NDArray[np.int64],
    lengths: NDArray[np.float64],
    edges: NDArray[np.float64],
    scale: float,
    rows: NDArray[np.int64],
) -> None:
    """Bin every pair, one strided share of the beads per row of ``rows``."""
    stride = rows.shape[0]
    for t in prange(stride):
        _count_beads(
            t,
            stride,
            xs,
            order,
            cells,
            starts,
            grid,
            offsets,
            lengths,
            edges,
            scale,
            rows[t],
        )


@_jit_parallel
def _touch_pool(n: int) -> int:
    """Return 0 + 1 + ... + (n - 1), summed by numba's thread pool."""
    total = 0
    for i in prange(n):
        total += i
    return total
