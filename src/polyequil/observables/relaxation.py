"""
Relaxation times read from the dynamics observables, and the Rouse check.

Two chain relaxation times are read off the curves of
:mod:`polyequil.observables.dynamics` (``docs/design.md`` section 8): tau*,
where the centre-of-mass displacement g3 reaches the chain's own size
<R_g^2> (``conventions.CHAIN_RELAXATION_TIME``), and tau_ee, where the
end-to-end autocorrelation C_ee falls to 1/e
(``conventions.END_TO_END_RELAXATION_TIME``). Both are a level crossing
(:func:`crossing_time`, ``conventions.CROSSING_TIME``), found per replica
between two lags of the curve and never extrapolated: a curve that does not
cross within its lags gets a status and a bound instead of a number. The error
bar is the spread of the replicas' crossings.

The Rouse check compares with what the Rouse model, exact for a finite
chain, predicts: the N^2 scaling of the times across chain lengths
(:func:`relaxation_time_scaling`) and the discrete chain's C_ee
(:func:`rouse_end_to_end_autocorrelation`). A test of g1 against t^(1/2) is
not built: the exact discrete Rouse chain has a local log-log slope of g1 of
0.53 to 0.57 between 0.01 and 0.3 tau_R at N = 50 (0.51 to 0.57 at N = 512),
because g1 = g2 + g3 carries the diffusive term, so 1/2 is an asymptote that
a test at the study's chain lengths would wrongly reject.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
from dataclasses import dataclass
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil._arrays import frozen_array
from polyequil.conventions import CROSSING_INTERPOLATIONS, CROSSING_TIME
from polyequil.errors import ValidationError
from polyequil.indices import Estimate

# ============================================================
# CONSTANTS
# ============================================================

CROSSED: str = "crossed"
NOT_REACHED: str = "not_reached"  # tau > last lag: a lower bound only
BEFORE_FIRST_LAG: str = "before_first_lag"  # tau <= first lag: an upper bound only
STATUSES: tuple[str, ...] = (CROSSED, NOT_REACHED, BEFORE_FIRST_LAG)
DIRECTIONS: tuple[str, str] = ("rising", "falling")

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
StrArray = NDArray[np.str_]

# ============================================================
# TYPES
# ============================================================


@dataclass(frozen=True, slots=True, eq=False)
class CrossingTime:
    """Where each replica's curve crosses a level, returned by :func:`crossing_time`.

    ``M`` is the number of replicas. Arrays are stored as read-only copies;
    results compare equal field by field (NaN equal to NaN).

    Parameters
    ----------
    tau : Estimate or None
        The mean over replicas of the crossing times and its standard error
        ``std(ddof=1) / sqrt M`` (0-d), with M - 1 degrees of freedom. None
        unless every replica crossed and M >= 2: an unavailable error is never
        reported as zero. The interpolation error is the same in every replica,
        so it is not in this error; the bracketing lags bound it.
    per_replica : ArrayLike
        (M,) each replica's crossing time; NaN where it did not cross.
    status : ArrayLike
        (M,) one of :data:`STATUSES`.
    lower, upper : ArrayLike
        (M,) the bracketing lags: the lag before the crossing and the lag at
        or past it; (last lag, inf) for :data:`NOT_REACHED`; (0, first lag)
        for :data:`BEFORE_FIRST_LAG`.
    crossing_count : ArrayLike
        (M,) how often the curve changes side of the level between successive
        lags: 1 for one clean crossing, more when it recrosses (the first
        crossing is reported).
    level : ArrayLike
        (M,) the level of each replica.
    direction : str
        ``"rising"`` or ``"falling"``.
    interpolation : str
        A key of ``conventions.CROSSING_INTERPOLATIONS``.
    convention : str
        The convention text, e.g. ``conventions.CROSSING_TIME``.

    Raises
    ------
    ValidationError
        If the arrays are not all (M,) with M >= 1, a status is unknown, a
        value is finite where the status is not crossed (or NaN where it is)
        or outside its bracket, ``tau`` is not an Estimate or None or is given
        when a replica did not cross or M < 2, or ``direction``,
        ``interpolation`` or ``convention`` is invalid.

    Examples
    --------
    Built by :func:`crossing_time`; one of two replicas does not reach the
    level, so there is no estimate, only bounds on the mean:

    >>> from polyequil.observables.relaxation import crossing_time
    >>> got = crossing_time(
    ...     [1.0, 2.0, 4.0], [[1.0, 2.0, 4.0], [1.0, 1.1, 1.2]], 3.0,
    ...     direction="rising",
    ... )
    >>> got.status.tolist(), got.tau is None
    (['crossed', 'not_reached'], True)
    >>> got.lower_bound, got.upper_bound
    (3.5, inf)
    """

    tau: Estimate | None
    per_replica: FloatArray
    status: StrArray
    lower: FloatArray
    upper: FloatArray
    crossing_count: IntArray
    level: FloatArray
    direction: str
    interpolation: str
    convention: str

    def __post_init__(self) -> None:
        shape = np.shape(self.per_replica)
        if len(shape) != 1 or shape[0] < 1:
            raise ValidationError(
                f"per_replica must be (M,) with M >= 1, got shape {shape}"
            )
        for name, dtype in _CROSSING_ARRAYS.items():
            array = frozen_array(
                getattr(self, name), name=name, dtype=dtype, shape=shape
            )
            object.__setattr__(self, name, array)
        status = np.array(self.status, dtype=str)
        if status.shape != shape or not np.isin(status, STATUSES).all():
            raise ValidationError(
                f"status must be (M,) of {STATUSES}, got {self.status!r}"
            )
        status.setflags(write=False)
        object.__setattr__(self, "status", status)
        _check_crossings(self.per_replica, status, self.lower, self.upper)
        if self.tau is not None:
            if not isinstance(self.tau, Estimate) or self.tau.value.shape != ():
                raise ValidationError(
                    f"tau must be a 0-d Estimate or None, got {self.tau!r}"
                )
            if shape[0] < 2 or not np.all(status == CROSSED):
                raise ValidationError(
                    "tau is given only when every replica crossed and M >= 2"
                )
        _checked_choice(self.direction, self.interpolation)
        if not isinstance(self.convention, str) or not self.convention:
            raise ValidationError(
                f"convention must be a non-empty str, got {self.convention!r}"
            )

    @property
    def resolved(self) -> BoolArray:
        """Return where the status is :data:`CROSSED`."""
        return np.asarray(self.status == CROSSED, dtype=np.bool_)

    @property
    def lower_bound(self) -> float:
        """Return a lower bound on the mean crossing time over replicas.

        The mean of each replica's crossing where it crossed and of its
        ``lower`` elsewhere: a bound, with no statistical error.
        """
        return float(np.mean(np.where(self.resolved, self.per_replica, self.lower)))

    @property
    def upper_bound(self) -> float:
        """Return an upper bound on the mean crossing time over replicas.

        As :attr:`lower_bound` with ``upper``, so inf if any replica did not
        reach the level.
        """
        return float(np.mean(np.where(self.resolved, self.per_replica, self.upper)))

    def __eq__(self, other: object) -> bool:
        """Return whether every field is equal, NaN matching NaN."""
        if not isinstance(other, CrossingTime):
            return NotImplemented
        if (self.tau is None) != (other.tau is None) or self.tau != other.tau:
            return False
        arrays_equal = all(
            np.array_equal(
                getattr(self, name), getattr(other, name), equal_nan=dtype is np.float64
            )
            for name, dtype in _CROSSING_ARRAYS.items()
        )
        return bool(
            arrays_equal
            and np.array_equal(self.status, other.status)
            and (self.direction, self.interpolation, self.convention)
            == (other.direction, other.interpolation, other.convention)
        )

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild through the constructor so arrays come back read-only."""
        return (type(self), tuple(getattr(self, name) for name in _CROSSING_FIELDS))


# The array fields of CrossingTime besides status, and their dtypes.
_CROSSING_ARRAYS: dict[str, type] = {
    "per_replica": np.float64,
    "lower": np.float64,
    "upper": np.float64,
    "crossing_count": np.int64,
    "level": np.float64,
}
_CROSSING_FIELDS: tuple[str, ...] = (
    "tau",
    "per_replica",
    "status",
    "lower",
    "upper",
    "crossing_count",
    "level",
    "direction",
    "interpolation",
    "convention",
)

# ============================================================
# PUBLIC API
# ============================================================


def crossing_time(
    lags: ArrayLike,
    curves: ArrayLike,
    level: ArrayLike,
    *,
    direction: str,
    interpolation: str = "linear",
) -> CrossingTime:
    """Return where each replica's curve first reaches a level.

    Per replica, the first lag at which the curve is at or past the level
    (rising: ``y >= level``; falling: ``y <= level``), interpolated between
    that lag and the one before it, so it lies between the two; never
    extrapolated (``conventions.CROSSING_TIME``). The estimate is the mean over
    replicas with its standard error, given only when every replica crossed.

    Parameters
    ----------
    lags : ArrayLike
        (L,) lags, L >= 2, finite, non-negative, strictly increasing; any
        spacing.
    curves : ArrayLike
        (M, L), one row per replica, or (L,) for one replica; finite real
        numbers.
    level : ArrayLike
        A scalar, the same for every replica, or (M,); finite.
    direction : str
        ``"rising"`` or ``"falling"``; required, since a wrong default would
        give a silent :data:`BEFORE_FIRST_LAG`.
    interpolation : str, optional
        A key of ``conventions.CROSSING_INTERPOLATIONS``: ``"linear"``
        (default), ``"log-log"`` (exact for a power law) or ``"log-linear"``
        (exact for one exponential).

    Returns
    -------
    CrossingTime
        Per-replica crossings, statuses and bracketing lags, and the estimate.

    Raises
    ------
    ValidationError
        If ``lags`` is not 1-D real numbers (booleans and strings are
        refused), has fewer than 2 entries, a negative or non-finite one, or
        is not strictly increasing; ``curves`` is not (L,) or (M, L) finite
        real numbers with M >= 1; ``level`` is not finite, scalar or (M,);
        ``direction`` or ``interpolation`` is unknown; or a log interpolation
        meets a level <= 0, a crossing between lag 0 and the next lag
        (``"log-log"``), or a value <= 0 at either bracketing lag.

    Examples
    --------
    Two replicas crossing 3 at t = 3 and t = 1.5:

    >>> from polyequil.observables.relaxation import crossing_time
    >>> got = crossing_time(
    ...     [0.0, 1.0, 2.0, 4.0],
    ...     [[0.0, 1.0, 2.0, 4.0], [0.0, 2.0, 4.0, 8.0]],
    ...     3.0,
    ...     direction="rising",
    ... )
    >>> got.per_replica.tolist(), got.status.tolist()
    ([3.0, 1.5], ['crossed', 'crossed'])
    >>> float(got.tau.value), round(float(got.tau.error), 12)
    (2.25, 0.75)
    """
    return _crossing(lags, curves, level, direction, interpolation, CROSSING_TIME)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _crossing(
    lags: ArrayLike,
    curves: ArrayLike,
    level: ArrayLike,
    direction: str,
    interpolation: str,
    convention: str,
) -> CrossingTime:
    """Return the crossings of ``curves``, recording ``convention``."""
    sign = _checked_choice(direction, interpolation)
    t, y, levels = _checked_curves(lags, curves, level)
    if interpolation != "linear" and np.any(levels <= 0.0):
        raise ValidationError(
            f"a {interpolation} interpolation needs a positive level, got "
            f"{levels.tolist()}"
        )
    m = y.shape[0]
    per_replica = np.full(m, np.nan)
    lower, upper = np.empty(m), np.empty(m)
    status: list[str] = []
    count = np.empty(m, dtype=np.int64)
    for r in range(m):
        found, j, count[r] = _bracket(y[r], levels[r], sign)
        status.append(found)
        if found == NOT_REACHED:
            lower[r], upper[r] = t[-1], math.inf
        elif found == BEFORE_FIRST_LAG:
            lower[r], upper[r] = 0.0, t[0]
        else:
            lower[r], upper[r] = t[j - 1], t[j]
            per_replica[r] = _interpolate(t, y[r], levels[r], j, interpolation, r)
    return CrossingTime(
        tau=_estimate(per_replica, status),
        per_replica=per_replica,
        status=np.array(status, dtype=str),
        lower=lower,
        upper=upper,
        crossing_count=count,
        level=levels,
        direction=direction,
        interpolation=interpolation,
        convention=convention,
    )


def _checked_choice(direction: str, interpolation: str) -> int:
    """Return +1 (rising) or -1 (falling); refuse an unknown option."""
    if not isinstance(direction, str) or direction not in DIRECTIONS:
        raise ValidationError(
            f"direction must be one of {DIRECTIONS}, got {direction!r}"
        )
    if (
        not isinstance(interpolation, str)
        or interpolation not in CROSSING_INTERPOLATIONS
    ):
        raise ValidationError(
            f"interpolation must be one of {sorted(CROSSING_INTERPOLATIONS)}, got "
            f"{interpolation!r}"
        )
    return 1 if direction == "rising" else -1


def _real_array(values: ArrayLike, name: str) -> FloatArray:
    """Return ``values`` as float64; refuse booleans, strings and non-finite."""
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise ValidationError(f"{name} must be real numbers, got dtype {raw.dtype}")
    array = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValidationError(f"{name} must be finite, got {array.tolist()}")
    return array


def _checked_curves(
    lags: ArrayLike, curves: ArrayLike, level: ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return lags (L,), curves (M, L) and levels (M,), validated."""
    t = _real_array(lags, "lags")
    if t.ndim != 1 or t.size < 2:
        raise ValidationError(
            f"lags must be 1-D with at least 2 entries, got {t.shape}"
        )
    if np.any(t < 0.0):
        raise ValidationError(f"lags must not be negative, got {t.tolist()}")
    if np.any(np.diff(t) <= 0.0):
        raise ValidationError(f"lags must be strictly increasing, got {t.tolist()}")
    y = _real_array(curves, "curves")
    if y.ndim == 1:
        y = y[None, :]
    if y.ndim != 2 or y.shape[1] != t.size:
        raise ValidationError(
            f"curves must be ({t.size},) or (M, {t.size}), got {np.shape(curves)}"
        )
    if y.shape[0] < 1:
        raise ValidationError("curves must hold at least one replica")
    levels = _real_array(level, "level")
    if levels.shape not in {(), (y.shape[0],)}:
        raise ValidationError(
            f"level must be a scalar or ({y.shape[0]},), got shape {levels.shape}"
        )
    return t, y, np.array(np.broadcast_to(levels, y.shape[:1]))


def _bracket(y: FloatArray, level: float, sign: int) -> tuple[str, int, int]:
    """Return the status, the first index at or past the level, and the count."""
    past = np.asarray(sign * (y - level) >= 0.0, dtype=np.bool_)
    count = int(np.count_nonzero(past[1:] != past[:-1]))
    if not past.any():
        return NOT_REACHED, -1, count
    if past[0]:
        return BEFORE_FIRST_LAG, 0, count
    j = int(np.argmax(past))
    assert j >= 1 and not past[j - 1], "the point before the crossing is short of it"
    return CROSSED, j, count


def _interpolate(
    t: FloatArray, y: FloatArray, level: float, j: int, interpolation: str, r: int
) -> float:
    """Return the crossing of replica ``r`` between lags ``j - 1`` and ``j``."""
    x0, x1, y0, y1 = float(t[j - 1]), float(t[j]), float(y[j - 1]), float(y[j])
    advice = "add shorter lags or use interpolation='linear'"
    if interpolation == "log-log":
        if x0 <= 0.0:
            raise ValidationError(
                f"replica {r} crosses between lag {x0:g} and lag {x1:g}, which a "
                f"log axis cannot interpolate; {advice}"
            )
        u0, u1 = math.log(x0), math.log(x1)
    else:
        u0, u1 = x0, x1
    if interpolation == "linear":
        # Scaled so that y1 - y0 cannot overflow; nothing else changes.
        scale = max(abs(y0), abs(y1), abs(level))
        v0, v1, target = y0 / scale, y1 / scale, level / scale
    else:
        if y0 <= 0.0 or y1 <= 0.0:
            raise ValidationError(
                f"replica {r} crosses between lag {x0:g} (value {y0:g}) and lag "
                f"{x1:g} (value {y1:g}), and a log of a value <= 0 cannot be "
                f"interpolated; {advice}"
            )
        v0, v1, target = math.log(y0), math.log(y1), math.log(level)
    fraction = 1.0 if v1 == v0 else min(max((target - v0) / (v1 - v0), 0.0), 1.0)
    if fraction == 1.0:
        return x1  # an exact hit (or coincident values) is the lag itself
    u = u0 + fraction * (u1 - u0)
    value = min(max(math.exp(u) if interpolation == "log-log" else u, x0), x1)
    assert x0 <= value <= x1, "the crossing lies in its bracket"
    return value


def _estimate(per_replica: FloatArray, status: list[str]) -> Estimate | None:
    """Return the mean and standard error, or None unless all M >= 2 crossed."""
    m = per_replica.size
    if m < 2 or any(found != CROSSED for found in status):
        return None
    assert np.all(np.isfinite(per_replica)), "every replica crossed"
    error = float(np.std(per_replica, ddof=1)) / math.sqrt(m)
    return Estimate(np.asarray(np.mean(per_replica)), np.asarray(error))


def _check_crossings(
    per_replica: FloatArray, status: StrArray, lower: FloatArray, upper: FloatArray
) -> None:
    """Refuse values that do not match their status or lie outside the bracket."""
    crossed = status == CROSSED
    finite = np.isfinite(per_replica)
    if not np.array_equal(finite, crossed) or np.any(~crossed & ~np.isnan(per_replica)):
        raise ValidationError(
            f"per_replica must be finite exactly where the status is crossed and "
            f"NaN elsewhere, got {per_replica.tolist()} for {status.tolist()}"
        )
    inside = (lower[crossed] <= per_replica[crossed]) & (
        per_replica[crossed] <= upper[crossed]
    )
    if not np.all(inside):
        raise ValidationError(
            f"a crossing lies outside its bracket: {per_replica.tolist()} in "
            f"[{lower.tolist()}, {upper.tolist()}]"
        )
