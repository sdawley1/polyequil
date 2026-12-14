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
refuse such windows rather than guess. ``msd`` also needs a box of constant
size: in a box that changes, ``x + n L`` moves by ``n dL`` with no motion
(D-155).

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
from polyequil._validation import check_threads, is_int, is_real
from polyequil.conventions import (
    END_TO_END_AUTOCORRELATION,
    IMAGES_FROM_DUMP,
    LAG_RELATIVE_TOLERANCE,
    LAG_SAME_FRACTION,
    MSD,
    MSD_KINDS,
    UNIT_SYSTEMS,
)
from polyequil.errors import ValidationError
from polyequil.results import ObservableResult, SeparableAxes
from polyequil.trajectory import WindowData

# ============================================================
# CONSTANTS
# ============================================================

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Pairs = tuple[NDArray[np.int64], NDArray[np.int64]]

# bound on the temporary (pairs, items, 3) array of one chunk, in float64s
_CHUNK_ELEMENTS: int = 1 << 21
# |R_a . R_b| <= (|R_a|^2 + |R_b|^2) / 2 holds exactly; sums of the two sides
# may differ by a few ulp, so the internal check allows this much
_ROUND_OFF: float = 1e-12
# The convention "quantity" of each observable, which readers check.
MSD_QUANTITY: str = "mean-squared displacement"
END_TO_END_QUANTITY: str = "end-to-end vector autocorrelation"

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
        (``images_source == "dump"``), finite positions and finite, strictly
        increasing times on any grid, uniform or not, and the same box lengths
        in every frame: in a box that changes, ``x + n L`` moves by ``n dL``
        without any motion (D-155), so such windows are refused.
    lags : Sequence[float]
        Distinct lags t >= 0 in the window's time unit (tau), each the time
        difference of at least one pair of frames of the window, to
        ``conventions.LAG_RELATIVE_TOLERANCE`` of the largest absolute time.
        Within that tolerance each lag must select exactly the pairs that far
        apart (time differences within ``conventions.LAG_SAME_FRACTION`` of
        the smallest frame spacing are one lag): the times must be
        ``step * dt`` to rounding, so a new origin is built as
        ``(step - step0) * dt``, not ``times - t0``. The output follows their
        order.
    kind : {"g1", "g2", "g3"}
        ``"g1"`` monomers (default), ``"g2"`` monomers relative to their
        chain's centre of mass, ``"g3"`` chain centres of mass
        (``conventions.MSD_KINDS``).
    subtract_drift : bool
        Subtract the system's centre of mass (all beads, equal masses) from
        every frame first (default). For C independent chains this scales g3
        by (1 - 1/C), and makes g3 of one chain zero by construction, so that
        case is refused; g1 of n beads is scaled by (1 - 1/n).
    inner : int or None
        For g1 and g2, average over the ``inner`` middle beads of each chain
        only (Kremer and Grest use 5); ``None`` uses every bead. When the
        chain length and ``inner`` differ in parity the block sits one bead
        nearer the chain start: 50 beads with ``inner=5`` take beads 22-26.
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

    Returns
    -------
    ObservableResult
        Values (len(lags),) in the length unit squared on axis ``lag``; mean
        over beads (g1, g2) or chains (g3, equal weight) and over every pair
        of frames one lag apart (``conventions.MSD``);
        ``auxiliary["origin_counts"]`` holds the number of such pairs.
        ``TrajectoryEnsemble.evaluate_windows`` keeps the values only, so
        replicas whose windows hold different frames are averaged with
        different origin counts; call ``msd`` on one window to see them.

    Raises
    ------
    ValidationError
        If ``window`` is not a ``WindowData`` or has no frames, its image
        flags were rebuilt from bonds, its box lengths change between frames,
        a time or position is not finite, its times do not strictly increase,
        ``lags`` is not a one-dimensional sequence of distinct finite numbers
        >= 0 each found on the frame grid, the tolerance of a lag reaches the
        pairs of another lag or only some of the pairs of its own (times
        rounded more coarsely than the tolerance), two lags select the same
        pairs of frames, ``kind``
        is not one of ``conventions.MSD_KINDS``, ``subtract_drift`` is not a
        bool, ``kind="g3"`` with one chain and ``subtract_drift=True``,
        ``inner`` is not an int in [1, shortest chain] or is given with
        ``kind="g3"``, or ``threads`` is not a positive int.

    Examples
    --------
    Two beads moving apart at unit speed along x, frames at t = 0, 1, 3:
    every bead moves a distance t, so g1 = t^2 (the drift is zero here), and
    the chain's centre does not move:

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
    >>> msd(window, lags=[2.0], kind="g3", subtract_drift=False).values.tolist()
    [0.0]
    """
    pairs = _checked_window_and_pairs(window, lags)
    check_threads(threads)
    _check_constant_box(window)
    beads = _checked_msd_options(window, kind, subtract_drift, inner)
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
            "quantity": MSD_QUANTITY,
            "kind": kind,
            "definition": MSD_KINDS[kind],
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
        As in :func:`msd` for the window (except that its box may change: an
        end-to-end vector's image difference scales with the box like the
        vector), lags and threads; also if a chain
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
    assert np.all(np.abs(values) <= 1.0 + _ROUND_OFF), "|R_a.R_b| <= (R_a^2+R_b^2)/2"
    return _result(
        values,
        lags,
        pairs,
        {
            "quantity": END_TO_END_QUANTITY,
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
    if window.n_frames == 0:
        raise ValidationError("the window has no frames")
    times = _checked_times(window)
    _check_finite_positions(window)
    checked = _checked_lags(lags)
    tolerance = LAG_RELATIVE_TOLERANCE * float(np.max(np.abs(times)))
    # every pair with the end at or after the origin, sorted by time apart
    origins, ends = np.triu_indices(times.shape[0])
    apart = times[ends] - times[origins]
    order = np.argsort(apart, kind="stable")
    sorted_apart = apart[order]
    groups = _lag_groups(sorted_apart, times)
    pairs: list[Pairs] = []
    ranges: dict[tuple[int, int], float] = {}
    for lag in checked:
        lo = int(np.searchsorted(sorted_apart, lag - tolerance, side="left"))
        hi = int(np.searchsorted(sorted_apart, lag + tolerance, side="right"))
        _check_one_whole_group(lag, (lo, hi), groups, sorted_apart, times)
        if (lo, hi) in ranges:
            raise ValidationError(
                f"lags {ranges[(lo, hi)]!r} and {lag!r} select the same pairs of frames"
            )
        ranges[(lo, hi)] = lag
        chosen = np.sort(order[lo:hi])
        pairs.append((origins[chosen].astype(np.int64), ends[chosen].astype(np.int64)))
    return pairs


def _checked_times(window: WindowData) -> FloatArray:
    """Return the window's times after checking they are finite and well spaced."""
    times = window.times
    if not np.all(np.isfinite(times)):
        raise ValidationError(f"window times must be finite, got {times.tolist()}")
    if np.any(np.diff(times) <= 0.0):
        raise ValidationError(f"window times must be strictly increasing, got {times}")
    return times


def _lag_groups(sorted_apart: FloatArray, times: FloatArray) -> IntArray:
    """Label the sorted pair time differences by lag: one label per group.

    Differences within ``LAG_SAME_FRACTION`` of the smallest frame spacing of
    their neighbour are one lag; they differ by rounding of the times only.
    """
    spacing = float(np.min(np.diff(times))) if times.size > 1 else 0.0
    new_group = np.diff(sorted_apart) > LAG_SAME_FRACTION * spacing
    labels: IntArray = np.concatenate(([0], np.cumsum(new_group))).astype(np.int64)
    return labels


def _check_one_whole_group(
    lag: float,
    selected: tuple[int, int],
    groups: IntArray,
    sorted_apart: FloatArray,
    times: FloatArray,
) -> None:
    """Refuse a lag whose +- tolerance selects more or less than one lag group.

    None: not a time difference of the window, unless one lies within the
    rounding band, then the times are rounded more coarsely than the tolerance
    (as are part of one group), as when large times are moved to a new origin
    in floating point (D-236). Two groups: the tolerance reaches the pairs of
    another lag (D-156, D-233).
    """
    lo, hi = selected
    tolerance = LAG_RELATIVE_TOLERANCE * float(np.max(np.abs(times)))
    rounding = (
        f"lag {lag:g}: the time differences of the pairs of frames that far "
        f"apart are spread more widely than the lag tolerance {tolerance:g} "
        "(LAG_RELATIVE_TOLERANCE x the largest |t|): the times are rounded more "
        "coarsely than that, as after moving large times to a new origin in "
        "floating point; build them as (step - step0) * dt"
    )
    if hi == lo:
        spacing = float(np.min(np.diff(times))) if times.size > 1 else 0.0
        if np.min(np.abs(sorted_apart - lag)) <= LAG_SAME_FRACTION * spacing:
            raise ValidationError(rounding)
        raise ValidationError(
            f"lag {lag:g} is not the time difference of any two frames of the "
            f"window (times {times.tolist()})"
        )
    first, last = int(groups[lo]), int(groups[hi - 1])
    if first != last:
        raise ValidationError(
            f"lag {lag:g}: the lag tolerance {tolerance:g} (LAG_RELATIVE_TOLERANCE "
            "x the largest |t|) reaches pairs of frames "
            f"{float(sorted_apart[lo]):g} and {float(sorted_apart[hi - 1]):g} "
            "apart, two lags it cannot separate (their spacing is too small "
            "against the tolerance): give the window times nearer 0, built "
            "exactly as (step - step0) * dt"
        )
    whole = np.flatnonzero(groups == first)
    if lo != int(whole[0]) or hi != int(whole[-1]) + 1:
        raise ValidationError(rounding)


def _check_finite_positions(window: WindowData) -> None:
    """Refuse a window with a non-finite position or box, naming the first."""
    bad = np.argwhere(~np.isfinite(window.positions))
    if bad.size:
        frame, bead, _ = (int(v) for v in bad[0])
        raise ValidationError(
            f"position of frame {frame}, bead {bead} is not finite: "
            f"{window.positions[frame, bead].tolist()}"
        )
    if not np.all(np.isfinite(window.box_lengths)):
        raise ValidationError("the window's box bounds must be finite")


def _check_constant_box(window: WindowData) -> None:
    """Refuse a box whose lengths differ between frames (D-155)."""
    lengths = window.box_lengths
    changed = np.flatnonzero(np.any(lengths != lengths[0], axis=1))
    if changed.size:
        frame = int(changed[0])
        raise ValidationError(
            f"box lengths change within the window, {lengths[0].tolist()} in frame "
            f"0 and {lengths[frame].tolist()} in frame {frame}: with a changing "
            "box, x + n L moves by n dL without any motion, so msd needs a box "
            "of constant size"
        )


def _checked_lags(lags: Sequence[float]) -> list[float]:
    """Return ``lags`` as floats after checking they are distinct, finite, >= 0."""
    if (
        isinstance(lags, (str, bytes))
        or not isinstance(lags, (Sequence, np.ndarray))
        or np.ndim(lags) != 1
    ):
        raise ValidationError(
            f"lags must be a sequence of numbers (one-dimensional), got {lags!r}"
        )
    if len(lags) == 0:
        raise ValidationError("lags must not be empty")
    for lag in lags:
        if not is_real(lag):
            raise ValidationError(f"lag {lag!r} is not a number")
        try:  # D-370, D-376: NumPy holds an int beyond int64 only as an object
            finite = bool(np.isfinite(float(lag) if isinstance(lag, int) else lag))
        except OverflowError:
            finite = False
        if not (finite and lag >= 0.0):
            raise ValidationError(f"lag {lag!r} must be finite and >= 0")
    checked = [float(lag) for lag in lags]
    if len(set(checked)) != len(checked):
        raise ValidationError(f"lags must be distinct, got {checked}")
    return checked


def _checked_msd_options(
    window: WindowData, kind: str, subtract_drift: bool, inner: int | None
) -> NDArray[np.int64] | None:
    """Validate the options of :func:`msd`; return the inner beads or None."""
    if not isinstance(kind, str) or kind not in MSD_KINDS:
        raise ValidationError(f"kind {kind!r} is not one of {sorted(MSD_KINDS)}")
    if not isinstance(subtract_drift, bool):
        raise ValidationError(f"subtract_drift must be a bool, got {subtract_drift!r}")
    if kind == "g3" and subtract_drift and window.topology.n_chains == 1:
        raise ValidationError(
            "g3 of one chain about the system's centre of mass is zero by "
            "construction; pass subtract_drift=False"
        )
    return _inner_beads(window, inner, kind)


def _inner_beads(
    window: WindowData, inner: int | None, kind: str
) -> NDArray[np.int64] | None:
    """Return the indices of the ``inner`` middle beads of each chain, or None."""
    if inner is None:
        return None
    if kind == "g3":
        raise ValidationError("inner applies to g1 and g2, not to chain centres (g3)")
    shortest = int(np.min(window.topology.chain_lengths))
    if not is_int(inner):
        raise ValidationError(f"inner {inner!r} must be an int or None")
    if not 1 <= inner <= shortest:
        raise ValidationError(
            f"inner {inner} is out of range: the shortest chain has {shortest} beads"
        )
    topology = window.topology
    # the middle block; on a parity tie, one bead nearer the chain start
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
