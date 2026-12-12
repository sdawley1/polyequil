"""
Mean-squared displacement and end-to-end autocorrelation of one replica's window.

Window observables (``f(window, *, threads, **params) -> ObservableResult``)
for :meth:`~polyequil.ensemble.TrajectoryEnsemble.evaluate_windows`. Each
value averages over beads or chains and over every pair of frames of the
window that are one lag apart (all time origins). Those origins are
overlapping and correlated, so the average is an estimate only; the error bar
comes from independent replicas (AGENTS.md rule 2). Conventions:
``conventions.MSD`` and ``conventions.END_TO_END_AUTOCORRELATION``.

Displacements across frames need image flags written by the simulation:
flags rebuilt per frame from bonds (``conventions.IMAGES_FROM_BONDS``) cannot
follow a chain that crossed the box between two frames, so both observables
refuse such windows rather than guess.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from collections.abc import Callable, Sequence

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil.conventions import (
    END_TO_END_AUTOCORRELATION,
    IMAGES_FROM_DUMP,
    LAG_RELATIVE_TOLERANCE,
    MSD,
    UNIT_SYSTEMS,
)
from polyequil.errors import ValidationError
from polyequil.observables._validation import check_threads
from polyequil.results import ObservableResult, SeparableAxes
from polyequil.trajectory import WindowData

# ============================================================
# CONSTANTS
# ============================================================

FloatArray = NDArray[np.float64]
Pairs = tuple[NDArray[np.int64], NDArray[np.int64]]

MSD_KINDS: dict[str, str] = {
    "g1": "mean-squared displacement of monomers",
    "g2": "mean-squared displacement of monomers relative to their chain's centre",
    "g3": "mean-squared displacement of chain centres of mass",
}
# bound on the temporary (pairs, items, 3) array of one chunk, in float64s
_CHUNK_ELEMENTS: int = 1 << 21

# ============================================================
# PUBLIC API
# ============================================================


def msd(
    window: WindowData,
    *,
    lags: Sequence[float],
    kind: str = "g1",
    subtract_drift: bool = True,
    inner: int | None = None,
    threads: int = 1,
) -> ObservableResult:
    """Return the mean-squared displacement g1, g2 or g3 at each lag.

    Parameters
    ----------
    window : WindowData
        Frames of one replica, with image flags from the simulation
        (``images_source == "dump"``); any time grid, uniform or not.
    lags : Sequence[float]
        Distinct lags t >= 0 in the window's time unit (tau), each the time
        difference of at least one pair of frames of the window (to
        ``conventions.LAG_RELATIVE_TOLERANCE`` of the largest absolute time). The
        output follows their order.
    kind : {"g1", "g2", "g3"}
        ``"g1"`` monomers (default), ``"g2"`` monomers relative to their
        chain's centre of mass, ``"g3"`` chain centres of mass.
    subtract_drift : bool
        Subtract the system's centre of mass from every frame first (default).
    inner : int or None
        For g1 and g2, average over the ``inner`` middle beads of each chain
        only (Kremer and Grest use 5); ``None`` uses every bead.
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

    Returns
    -------
    ObservableResult
        Values (len(lags),) in the length unit squared on axis ``lag``; mean
        over beads (g1, g2) or chains (g3, equal weight) and over every pair
        of frames one lag apart (``conventions.MSD``);
        ``auxiliary["origin_counts"]`` holds the number of such pairs.

    Raises
    ------
    ValidationError
        If ``window`` is not a ``WindowData``, its image flags were rebuilt
        from bonds, its times do not strictly increase, a lag is not a
        distinct finite number >= 0 found on the frame grid, ``kind`` is
        unknown, ``subtract_drift`` is not a bool, ``inner`` is not an int in
        [1, shortest chain] or is given with ``kind="g3"``, or ``threads`` is
        not a positive int.

    Examples
    --------
    Two beads moving apart at unit speed along x, frames at t = 0, 1, 3:
    every bead moves a distance t, so g1 = t^2 (with or without the drift, which is
    zero here):

    >>> import numpy as np
    >>> from polyequil.observables import msd
    >>> from polyequil.topology import linear_chains
    >>> from polyequil.trajectory import WindowData
    >>> times = np.array([0.0, 1.0, 3.0])
    >>> x = np.zeros((3, 2, 3)) + 5.0
    >>> x[:, 0, 0] += times
    >>> x[:, 1, 0] -= times
    >>> window = WindowData(
    ...     topology=linear_chains([2]),
    ...     steps=np.array([0, 100, 300]),
    ...     times=times,
    ...     box_lo=np.zeros((3, 3)),
    ...     box_hi=np.full((3, 3), 10.0),
    ...     positions=x,
    ...     images=np.zeros((3, 2, 3), dtype=np.int32),
    ...     velocities=None,
    ...     images_source="dump",
    ... )
    >>> result = msd(window, lags=[1.0, 2.0, 3.0])
    >>> result.values.tolist(), result.auxiliary["origin_counts"].tolist()
    ([1.0, 4.0, 9.0], [1, 1, 1])
    >>> msd(window, lags=[2.0], kind="g3").values.tolist()
    [0.0]
    """
    pairs = _checked_window_and_pairs(window, lags)
    check_threads(threads)
    if kind not in MSD_KINDS:
        raise ValidationError(f"kind {kind!r} is not one of {sorted(MSD_KINDS)}")
    if not isinstance(subtract_drift, bool):
        raise ValidationError(f"subtract_drift must be a bool, got {subtract_drift!r}")
    beads = _inner_beads(window, inner, kind)
    x = window.unwrapped()
    if subtract_drift:
        x = x - x.mean(axis=1, keepdims=True)
    if kind == "g3":
        items = _chain_centres(window, x)
    else:
        if kind == "g2":
            x = x - _chain_centres(window, x)[:, window.topology.chain_id]
        items = x if beads is None else x[:, beads]
    values = np.array([_mean_over_pairs(items, p, _squared_step)[0] for p in pairs])
    assert np.all(values >= 0.0), "a mean of squares is never negative"
    length, time = UNIT_SYSTEMS[window.units]
    return _result(
        values,
        lags,
        pairs,
        {
            "quantity": MSD_KINDS[kind],
            "kind": kind,
            "units": f"{length}^2",
            "lag_units": time,
            "msd": MSD,
            "drift_subtracted": subtract_drift,
            "inner": "all" if beads is None else inner,
        },
    )


def end_to_end_autocorrelation(
    window: WindowData, *, lags: Sequence[float], threads: int = 1
) -> ObservableResult:
    """Return the end-to-end vector autocorrelation C_ee at each lag.

    Parameters
    ----------
    window : WindowData
        Frames of one replica, with image flags from the simulation; every
        chain has at least two beads.
    lags : Sequence[float]
        As in :func:`msd`.
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

    Returns
    -------
    ObservableResult
        Dimensionless values (len(lags),) on axis ``lag``, in [-1, 1] and 1
        at lag 0 (``conventions.END_TO_END_AUTOCORRELATION``);
        ``auxiliary["origin_counts"]`` as in :func:`msd`.

    Raises
    ------
    ValidationError
        As in :func:`msd` for the window, lags and threads; also if a chain
        has one bead, or every end-to-end vector of the pairs at a lag is
        zero (C_ee undefined).

    Examples
    --------
    A dimer turning by 90 degrees per unit of time about z:

    >>> import numpy as np
    >>> from polyequil.observables import end_to_end_autocorrelation
    >>> from polyequil.topology import linear_chains
    >>> from polyequil.trajectory import WindowData
    >>> x = np.array([[[5.0, 5, 5], [6, 5, 5]], [[5.0, 5, 5], [5, 6, 5]]])
    >>> window = WindowData(
    ...     topology=linear_chains([2]),
    ...     steps=np.array([0, 100]),
    ...     times=np.array([0.0, 1.0]),
    ...     box_lo=np.zeros((2, 3)),
    ...     box_hi=np.full((2, 3), 10.0),
    ...     positions=x,
    ...     images=np.zeros((2, 2, 3), dtype=np.int32),
    ...     velocities=None,
    ...     images_source="dump",
    ... )
    >>> end_to_end_autocorrelation(window, lags=[0.0, 1.0]).values.tolist()
    [1.0, 0.0]
    """
    pairs = _checked_window_and_pairs(window, lags)
    check_threads(threads)
    topology = window.topology
    if np.any(topology.chain_lengths < 2):
        raise ValidationError(
            "end_to_end_autocorrelation needs chains of at least two beads; "
            f"chain {int(np.argmin(topology.chain_lengths))} has one bead"
        )
    x = window.unwrapped()
    last = topology.chain_starts + topology.chain_lengths - 1
    ends = x[:, last] - x[:, topology.chain_starts]
    values = np.empty(len(pairs), dtype=np.float64)
    for k, p in enumerate(pairs):
        product, norm = _mean_over_pairs(ends, p, _dot_and_norm)
        if norm == 0.0:
            raise ValidationError(
                f"C_ee is undefined at lag {lags[k]:g}: every end-to-end vector "
                "of its frames is zero"
            )
        values[k] = product / norm
    assert np.all(np.abs(values) <= 1.0 + 1e-12), "|R_a . R_b| <= (R_a^2 + R_b^2)/2"
    return _result(
        values,
        lags,
        pairs,
        {
            "quantity": "end-to-end vector autocorrelation",
            "units": "1",
            "lag_units": UNIT_SYSTEMS[window.units][1],
            "correlation": END_TO_END_AUTOCORRELATION,
        },
    )


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _checked_window_and_pairs(window: WindowData, lags: Sequence[float]) -> list[Pairs]:
    """Validate the window and the lags; return the frame pairs of each lag."""
    if not isinstance(window, WindowData):
        raise ValidationError(f"window must be WindowData, not {type(window).__name__}")
    if window.images_source != IMAGES_FROM_DUMP:
        raise ValidationError(
            f"image flags {window.images_source!r} are rebuilt per frame and cannot "
            "track a bead across frames; displacements need flags dumped by the "
            f"simulation ({IMAGES_FROM_DUMP!r})"
        )
    times = window.times
    if np.any(np.diff(times) <= 0.0):
        raise ValidationError(f"window times must be strictly increasing, got {times}")
    checked = _checked_lags(lags)
    tolerance = LAG_RELATIVE_TOLERANCE * float(np.max(np.abs(times)))
    differences = times[None, :] - times[:, None]
    pairs: list[Pairs] = []
    for lag in checked:
        origins, ends = np.nonzero(np.abs(differences - lag) <= tolerance)
        if origins.size == 0:
            raise ValidationError(
                f"lag {lag:g} is not the time difference of any two frames of the "
                f"window (times {times.tolist()})"
            )
        pairs.append((origins.astype(np.int64), ends.astype(np.int64)))
    return pairs


def _checked_lags(lags: Sequence[float]) -> list[float]:
    """Return ``lags`` as floats after checking they are distinct, finite, >= 0."""
    if isinstance(lags, (str, bytes)) or not isinstance(lags, (Sequence, np.ndarray)):
        raise ValidationError(f"lags must be a sequence of numbers, got {lags!r}")
    if len(lags) == 0:
        raise ValidationError("lags must not be empty")
    for lag in lags:
        if isinstance(lag, (bool, np.bool_)) or not isinstance(
            lag, (int, float, np.integer, np.floating)
        ):
            raise ValidationError(f"lag {lag!r} is not a number")
        if not (np.isfinite(lag) and lag >= 0.0):
            raise ValidationError(f"lag {lag!r} must be finite and >= 0")
    checked = [float(lag) for lag in lags]
    if len(set(checked)) != len(checked):
        raise ValidationError(f"lags must be distinct, got {checked}")
    return checked


def _inner_beads(
    window: WindowData, inner: int | None, kind: str
) -> NDArray[np.int64] | None:
    """Return the indices of the ``inner`` middle beads of each chain, or None."""
    if inner is None:
        return None
    if kind == "g3":
        raise ValidationError("inner applies to g1 and g2, not to chain centres (g3)")
    shortest = int(np.min(window.topology.chain_lengths))
    if isinstance(inner, (bool, np.bool_)) or not isinstance(inner, (int, np.integer)):
        raise ValidationError(f"inner {inner!r} must be an int or None")
    if not 1 <= inner <= shortest:
        raise ValidationError(
            f"inner {inner} is out of range: the shortest chain has {shortest} beads"
        )
    topology = window.topology
    # the middle block, shifted towards the chain start when the parity differs
    first = (topology.chain_lengths - inner) // 2
    offset = topology.bead_index_in_chain - first[topology.chain_id]
    return np.flatnonzero((offset >= 0) & (offset < inner)).astype(np.int64)


def _chain_centres(window: WindowData, x: FloatArray) -> FloatArray:
    """Return each chain's centre of mass (equal bead masses), shape (F, C, 3)."""
    topology = window.topology
    sums: FloatArray = np.add.reduceat(x, topology.chain_starts, axis=1)
    return sums / topology.chain_lengths[None, :, None]


def _mean_over_pairs(
    items: FloatArray,
    pairs: Pairs,
    kernel: Callable[[FloatArray, FloatArray], tuple[FloatArray, FloatArray]],
) -> tuple[float, float]:
    """Return two means over pairs and items of ``kernel(origin, end)``.

    Pairs are taken in chunks so the temporary arrays stay bounded.
    """
    origins, ends = pairs
    per_pair = items.shape[1] * 3
    chunk = max(1, _CHUNK_ELEMENTS // max(per_pair, 1))
    first = second = 0.0
    for start in range(0, origins.size, chunk):
        a = items[origins[start : start + chunk]]
        b = items[ends[start : start + chunk]]
        left, right = kernel(a, b)
        first += float(np.sum(left))
        second += float(np.sum(right))
    count = origins.size * items.shape[1]
    return first / count, second / count


def _squared_step(a: FloatArray, b: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return |b - a|^2 per item, and nothing in the second slot."""
    step = b - a
    return np.einsum("pij,pij->pi", step, step), np.zeros(0)


def _dot_and_norm(a: FloatArray, b: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return a . b and (|a|^2 + |b|^2) / 2 per item."""
    norm = 0.5 * (np.einsum("pij,pij->pi", a, a) + np.einsum("pij,pij->pi", b, b))
    return np.einsum("pij,pij->pi", a, b), norm


def _result(
    values: FloatArray,
    lags: Sequence[float],
    pairs: list[Pairs],
    convention: dict[str, object],
) -> ObservableResult:
    """Package values on the ``lag`` axis with the origin count of each lag."""
    counts = np.array([origins.size for origins, _ in pairs], dtype=np.int64)
    return ObservableResult(
        values=values,
        coordinates=SeparableAxes((("lag", np.array(lags, dtype=np.float64)),)),
        convention=convention,
        auxiliary={"origin_counts": counts},
    )
