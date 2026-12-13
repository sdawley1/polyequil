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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

# ----- local -----
from polyequil._arrays import frozen_array
from polyequil.conventions import (
    CHAIN_RELAXATION_TIME,
    CROSSING_INTERPOLATIONS,
    CROSSING_TIME,
    END_TO_END_RELAXATION_LEVEL,
    END_TO_END_RELAXATION_TIME,
    RELAXATION_TIME_SCALING,
    ROUSE_END_TO_END_EXPONENT,
    ROUSE_TIME_EXPONENT,
)
from polyequil.ensemble import TimeResolvedResult
from polyequil.errors import ValidationError
from polyequil.indices import Estimate
from polyequil.observables.chain import RADIUS_OF_GYRATION_QUANTITY
from polyequil.observables.dynamics import END_TO_END_QUANTITY, MSD_QUANTITY
from polyequil.results import SeparableAxes

# ============================================================
# CONSTANTS
# ============================================================

CROSSED: str = "crossed"
NOT_REACHED: str = "not_reached"  # tau > last lag: a lower bound only
BEFORE_FIRST_LAG: str = "before_first_lag"  # tau <= first lag: an upper bound only
STATUSES: tuple[str, ...] = (CROSSED, NOT_REACHED, BEFORE_FIRST_LAG)
DIRECTIONS: tuple[str, str] = ("rising", "falling")
# expected= of relaxation_time_scaling for tau_ee: the exact finite-N Rouse value.
ROUSE_END_TO_END: str = "rouse_ee"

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


@dataclass(frozen=True, slots=True, eq=False)
class ScalingExponent:
    """The exponent nu of tau = A N^nu, returned by :func:`relaxation_time_scaling`.

    Parameters
    ----------
    exponent : Estimate
        nu and its standard error (0-d), propagated from the errors of the
        times and not rescaled by chi2 (``conventions.RELAXATION_TIME_SCALING``).
    expected : float
        The exponent compared with: ``conventions.ROUSE_TIME_EXPONENT``
        unless another was given, or the exact Rouse tau_ee exponent at these
        N for ``expected="rouse_ee"`` (``conventions.ROUSE_END_TO_END_EXPONENT``).
    z : float
        ``(nu - expected) / se``, a normal score; with few replicas per
        length read it against a t quantile (e.g.
        :func:`polyequil.power_analysis.estimate.critical_value`).
    chi2 : float
        Weighted sum of squared residuals of ln tau.
    degrees_of_freedom : int
        K - 2 (0 for two lengths, where chi2 is 0).
    chain_lengths : ArrayLike
        The K chain lengths N, int.
    convention : str
        ``conventions.RELAXATION_TIME_SCALING``.

    Raises
    ------
    ValidationError
        If ``exponent`` is not a 0-d Estimate, a scalar is not finite,
        ``chain_lengths`` is not (K,) ints with K >= 2,
        ``degrees_of_freedom`` is not K - 2, or ``convention`` is empty.

    Examples
    --------
    Built by :func:`relaxation_time_scaling`:

    >>> from polyequil.indices import Estimate
    >>> from polyequil.observables.relaxation import relaxation_time_scaling
    >>> got = relaxation_time_scaling([10, 20], Estimate([100.0, 400.0], [1.0, 4.0]))
    >>> round(float(got.exponent.value), 12), got.degrees_of_freedom
    (2.0, 0)
    """

    exponent: Estimate
    expected: float
    z: float
    chi2: float
    degrees_of_freedom: int
    chain_lengths: IntArray
    convention: str

    def __post_init__(self) -> None:
        if not isinstance(self.exponent, Estimate) or self.exponent.value.shape != ():
            raise ValidationError(
                f"exponent must be a 0-d Estimate, got {self.exponent!r}"
            )
        lengths = frozen_array(
            self.chain_lengths, name="chain_lengths", dtype=np.int64, shape=(None,)
        )
        if lengths.size < 2:
            raise ValidationError(f"chain_lengths needs K >= 2, got {lengths.tolist()}")
        object.__setattr__(self, "chain_lengths", lengths)
        for name in ("expected", "z", "chi2"):
            value = getattr(self, name)
            if not isinstance(value, float) or not math.isfinite(value):
                raise ValidationError(f"{name} must be a finite float, got {value!r}")
        if self.degrees_of_freedom != lengths.size - 2 or isinstance(
            self.degrees_of_freedom, bool
        ):
            raise ValidationError(
                f"degrees_of_freedom must be {lengths.size - 2}, got "
                f"{self.degrees_of_freedom!r}"
            )
        if not isinstance(self.convention, str) or not self.convention:
            raise ValidationError(
                f"convention must be a non-empty str, got {self.convention!r}"
            )

    def __eq__(self, other: object) -> bool:
        """Return whether every field is equal."""
        if not isinstance(other, ScalingExponent):
            return NotImplemented
        return bool(
            self.exponent == other.exponent
            and np.array_equal(self.chain_lengths, other.chain_lengths)
            and (self.expected, self.z, self.chi2, self.degrees_of_freedom)
            == (other.expected, other.z, other.chi2, other.degrees_of_freedom)
            and self.convention == other.convention
        )

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild through the constructor so arrays come back read-only."""
        return (type(self), tuple(getattr(self, name) for name in _SCALING_FIELDS))


_SCALING_FIELDS: tuple[str, ...] = (
    "exponent",
    "expected",
    "z",
    "chi2",
    "degrees_of_freedom",
    "chain_lengths",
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


def chain_relaxation_time(
    g3: TimeResolvedResult,
    rg2: TimeResolvedResult | ArrayLike,
    *,
    window: int = 0,
    interpolation: str = "log-log",
) -> CrossingTime:
    """Return tau*, where each replica's g3 reaches its <R_g^2>.

    ``conventions.CHAIN_RELAXATION_TIME``: the rising crossing of g3, the
    mean-squared displacement of the chain centres, through the chain's own
    size, per replica, in one window. With the system's drift subtracted (the
    default of :func:`~polyequil.observables.dynamics.msd`) g3 of C chains is
    (1 - 1/C) of theirs, so tau* is longer by about 1/(alpha C), alpha the
    local log-log slope of g3 (1/C when diffusive); not corrected.

    Parameters
    ----------
    g3 : TimeResolvedResult
        ``TrajectoryEnsemble.evaluate_windows(msd, windows=..., lags=...,
        kind="g3", retain_samples=True)``.
    rg2 : TimeResolvedResult or ArrayLike
        ``evaluate_windows(window_mean, windows=<the same>,
        frame_observable=radius_of_gyration, retain_samples=True)``, whose
        replica r is replica r of ``g3``; or a positive scalar or (M,) array
        (a literature value, or one computed elsewhere).
    window : int, optional
        Index of the window in both results; default 0.
    interpolation : str, optional
        Default ``"log-log"``, exact for any power law g3 ~ t^alpha, diffusion
        included.

    Returns
    -------
    CrossingTime
        As :func:`crossing_time`, with ``convention`` the text of
        ``conventions.CHAIN_RELAXATION_TIME``.

    Raises
    ------
    ValidationError
        If ``g3`` is not a window ``TimeResolvedResult`` of ``msd`` with
        ``kind="g3"``, retained samples and a single ``lag`` axis; ``window``
        is not an int (a bool is refused) in [0, T); ``rg2`` as a result is
        not a window result of the mean squared radius of gyration with
        retained scalar samples, the same times, replica count, replica files
        and units; ``rg2`` as numbers is not finite and positive, scalar or
        (M,); or :func:`crossing_time` refuses the curves (e.g. a log-log
        crossing between lag 0 and the next lag).

    Examples
    --------
    Two replicas with g3 = 6 D t and R_g^2 = 9, built by hand as
    ``evaluate_windows`` returns them:

    >>> import numpy as np
    >>> from polyequil.ensemble import TimeResolvedResult
    >>> from polyequil.observables.relaxation import chain_relaxation_time
    >>> from polyequil.results import SeparableAxes
    >>> lags = np.array([10.0, 100.0, 1000.0])
    >>> samples = 6.0 * np.array([[[0.01], [0.02]]]) * lags  # (T, M, L)
    >>> sd = samples.std(axis=1, ddof=1)
    >>> convention = {"quantity": "mean-squared displacement", "kind": "g3"}
    >>> g3 = TimeResolvedResult(
    ...     "window", [[0.0, 1000.0]], samples.mean(1), sd, sd / 2**0.5, 2,
    ...     SeparableAxes((("lag", lags),)), {"convention": convention}, samples,
    ... )
    >>> got = chain_relaxation_time(g3, 9.0)
    >>> [round(t, 9) for t in got.per_replica.tolist()]
    [150.0, 75.0]
    """
    lags, curves = _dynamics_curves(g3, MSD_QUANTITY, window)
    levels = _chain_size(rg2, g3, window)
    return _crossing(
        lags, curves, levels, "rising", interpolation, CHAIN_RELAXATION_TIME
    )


def end_to_end_relaxation_time(
    c_ee: TimeResolvedResult,
    *,
    window: int = 0,
    interpolation: str = "log-linear",
) -> CrossingTime:
    """Return tau_ee, where each replica's C_ee falls to 1/e.

    ``conventions.END_TO_END_RELAXATION_TIME``: the falling crossing of the
    end-to-end vector autocorrelation through
    ``conventions.END_TO_END_RELAXATION_LEVEL``, per replica, in one window.

    Parameters
    ----------
    c_ee : TimeResolvedResult
        ``TrajectoryEnsemble.evaluate_windows(end_to_end_autocorrelation,
        windows=..., lags=..., retain_samples=True)``.
    window : int, optional
        Index of the window; default 0.
    interpolation : str, optional
        Default ``"log-linear"``: near 1/e the first Rouse mode carries
        99.98 % of C_ee, and one exponential is exact in it. A log
        interpolation refuses a bracket with C_ee <= 0, so one noisy replica
        on a coarse grid stops the call: keep the lags around tau_ee no
        coarser than a ratio of about 1.5.

    Returns
    -------
    CrossingTime
        As :func:`crossing_time`, with ``convention`` the text of
        ``conventions.END_TO_END_RELAXATION_TIME``.

    Raises
    ------
    ValidationError
        If ``c_ee`` is not a window ``TimeResolvedResult`` of
        ``end_to_end_autocorrelation`` with retained samples and a single
        ``lag`` axis, ``window`` is not an int (a bool is refused) in
        [0, T), or :func:`crossing_time` refuses the curves (e.g. a log-linear
        bracket with a value <= 0).

    Examples
    --------
    One exponential per replica, with times 1 and 2:

    >>> import numpy as np
    >>> from polyequil.ensemble import TimeResolvedResult
    >>> from polyequil.observables.relaxation import end_to_end_relaxation_time
    >>> from polyequil.results import SeparableAxes
    >>> lags = np.array([0.0, 0.5, 1.5, 3.0])
    >>> samples = np.exp(-lags / np.array([[[1.0], [2.0]]]))  # (T, M, L)
    >>> sd = samples.std(axis=1, ddof=1)
    >>> convention = {"quantity": "end-to-end vector autocorrelation"}
    >>> c_ee = TimeResolvedResult(
    ...     "window", [[0.0, 1000.0]], samples.mean(1), sd, sd / 2**0.5, 2,
    ...     SeparableAxes((("lag", lags),)), {"convention": convention}, samples,
    ... )
    >>> got = end_to_end_relaxation_time(c_ee)
    >>> [round(t, 9) for t in got.per_replica.tolist()]
    [1.0, 2.0]
    """
    lags, curves = _dynamics_curves(c_ee, END_TO_END_QUANTITY, window)
    return _crossing(
        lags,
        curves,
        END_TO_END_RELAXATION_LEVEL,
        "falling",
        interpolation,
        END_TO_END_RELAXATION_TIME,
    )


def rouse_end_to_end_autocorrelation(
    lags: ArrayLike, *, tau_rouse: float, n_beads: int
) -> FloatArray:
    """Return C_ee(t) of a discrete Rouse chain of N beads with free ends.

    ``conventions.ROUSE_END_TO_END_AUTOCORRELATION``: a sum over the odd
    normal modes p < N, each weighted by cot^2(p pi / 2N) and relaxing at
    sin^2(p pi / 2N) / sin^2(pi / 2N) times the rate of mode 1, 1 / tau_R.
    The reference curve of the Rouse check, exact at finite N.

    Parameters
    ----------
    lags : ArrayLike
        Lags t >= 0, any shape, in the units of ``tau_rouse``.
    tau_rouse : float
        tau_R, the longest relaxation time (mode 1), positive and finite.
    n_beads : int
        N >= 2.

    Returns
    -------
    FloatArray
        C_ee at each lag, in the shape of ``lags``; 1 at t = 0.

    Raises
    ------
    ValidationError
        If ``lags`` is not finite non-negative real numbers, ``tau_rouse`` is
        not a positive finite number (a bool is refused), or ``n_beads`` is
        not an int >= 2 (a bool is refused).

    Examples
    --------
    Two beads are one spring, one exponential:

    >>> import math
    >>> from polyequil.observables.relaxation import rouse_end_to_end_autocorrelation
    >>> c = rouse_end_to_end_autocorrelation([0.0, 2.0], tau_rouse=2.0, n_beads=2)
    >>> [round(v, 12) for v in c.tolist()], round(math.exp(-1.0), 12)
    ([1.0, 0.367879441171], 0.367879441171)
    """
    t = _real_array(lags, "lags")
    if np.any(t < 0.0):
        i = _first(t < 0.0)
        raise ValidationError(
            f"lags must not be negative, got {t.reshape(-1)[i]} at flat index {i}"
        )
    real = isinstance(tau_rouse, int | float | np.integer | np.floating)
    real = real and not isinstance(tau_rouse, bool | np.bool_)
    try:  # D-205: an int beyond the float range is not finite
        value = float(tau_rouse) if real else math.nan
    except OverflowError:
        value = math.inf
    if not (math.isfinite(value) and value > 0):
        raise ValidationError(
            f"tau_rouse must be positive and finite, got {tau_rouse!r}"
        )
    if isinstance(n_beads, bool) or not isinstance(n_beads, int | np.integer):
        raise ValidationError(f"n_beads must be an int, got {n_beads!r}")
    if n_beads < 2:
        raise ValidationError(f"n_beads must be at least 2, got {n_beads}")
    n_beads = int(n_beads)  # D-203: N (N - 1) overflows in a narrow NumPy int
    angle = np.arange(1, n_beads, 2) * math.pi / (2 * n_beads)
    weights = 1.0 / np.tan(angle) ** 2
    rates = np.sin(angle) ** 2 / math.sin(math.pi / (2 * n_beads)) ** 2
    total = float(weights.sum())
    assert math.isclose(total, n_beads * (n_beads - 1) / 2, rel_tol=1e-9), "weights"
    with np.errstate(over="ignore"):  # t / tau_R beyond the float range: C = 0
        decay = np.exp(-np.multiply.outer(t / value, rates))
    curve = np.asarray(decay @ weights / total, dtype=np.float64)
    # D-207: C_ee(0) = 1 exactly, and rounding never takes C_ee above 1
    return np.where(t == 0.0, 1.0, np.minimum(curve, 1.0))


def relaxation_time_scaling(
    chain_lengths: Sequence[int],
    times: Estimate,
    *,
    expected: float | str = ROUSE_TIME_EXPONENT,
) -> ScalingExponent:
    """Return nu of tau = A N^nu across chain lengths, compared with Rouse.

    Weighted least squares of ln tau on ln N, weights (tau / se)^2
    (``conventions.RELAXATION_TIME_SCALING``). The ensembles of different N
    are independent, so the error of nu is propagated from those of the
    times. The Rouse reference depends on the time: tau* of the exact chain
    scales as N^2 (2.002 between N = 20 and 50), but tau_ee / tau_R falls
    with N, so tau_ee scales as N^1.9615 between 20 and 50: pass
    ``expected=ROUSE_END_TO_END`` for tau_ee, or z rejects an exact Rouse
    chain (``conventions.ROUSE_END_TO_END_EXPONENT``). Either holds below the
    entanglement length only (about 3.4 above it), and a real melt deviates
    below it too when the monomer friction depends on N. z is a normal score
    although each tau has M - 1 degrees of freedom: with few replicas read it
    against a t quantile, e.g.
    :func:`polyequil.power_analysis.estimate.critical_value`.

    Parameters
    ----------
    chain_lengths : Sequence[int]
        K >= 2 distinct chain lengths N >= 2.
    times : Estimate
        One relaxation time per chain length, shape (K,), with its standard
        error, e.g. ``Estimate([t.tau.value for t in results], [t.tau.error
        for t in results])`` for :class:`CrossingTime` results (an unresolved
        one has ``tau is None``, so it cannot be passed by accident).
    expected : float or str, optional
        The exponent z compares with: a number (default
        ``conventions.ROUSE_TIME_EXPONENT``, the reference for tau*), or
        :data:`ROUSE_END_TO_END` (``"rouse_ee"``) for the exact Rouse tau_ee
        at these N, fitted with the same weights.

    Returns
    -------
    ScalingExponent
        nu with its error, z, chi2 and its degrees of freedom.

    Raises
    ------
    ValidationError
        If ``chain_lengths`` is not a 1-D sequence of at least two distinct
        ints >= 2 (a bool is refused); ``times`` is not an Estimate whose
        value has shape (K,), with every value finite and positive and every
        error positive (an error of 0 leaves the weight undefined); or
        ``expected`` is neither a finite number nor ``"rouse_ee"``.

    Examples
    --------
    Times exactly four times longer at twice the length:

    >>> from polyequil.indices import Estimate
    >>> from polyequil.observables.relaxation import relaxation_time_scaling
    >>> got = relaxation_time_scaling([10, 20], Estimate([100.0, 400.0], [1.0, 4.0]))
    >>> round(float(got.exponent.value), 12), round(float(got.exponent.error), 6)
    (2.0, 0.020403)
    >>> times = Estimate([1.0, 6.0], 0.1)
    >>> ee = relaxation_time_scaling([20, 50], times, expected="rouse_ee")
    >>> round(ee.expected, 4)
    1.9615
    >>> abs(got.z) < 1e-9, got.degrees_of_freedom
    (True, 0)
    """
    lengths = _checked_lengths(chain_lengths)
    tau, se = _checked_times(times, lengths)
    with np.errstate(over="ignore", under="ignore"):
        w = (tau / se) ** 2  # out-of-range weights are refused by the fit
    x = np.log(lengths.astype(np.float64))
    nu, error, chi2 = _weighted_slope(x, np.log(tau), w)
    reference, convention = _reference_exponent(expected, lengths, w)
    return ScalingExponent(
        exponent=Estimate(np.asarray(nu), np.asarray(error)),
        expected=reference,
        z=(nu - reference) / error,
        chi2=chi2,
        degrees_of_freedom=lengths.size - 2,
        chain_lengths=lengths,
        convention=convention,
    )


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
            f"{levels[_first(levels <= 0.0)]}"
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
    if isinstance(values, np.ma.MaskedArray):  # D-206: a mask would be ignored
        raise ValidationError(
            f"{name} must not be a masked array; drop the masked lags"
        )
    try:
        raw = np.asarray(values)
    except ValueError as exc:  # D-206: ragged rows
        raise ValidationError(
            f"{name} must be a rectangular array of real numbers"
        ) from exc
    if raw.dtype.kind not in "iuf":
        raise ValidationError(f"{name} must be real numbers, got dtype {raw.dtype}")
    array = np.asarray(raw, dtype=np.float64)
    bad = ~np.isfinite(array)
    if bad.any():
        where = np.argwhere(bad)[0].tolist()
        raise ValidationError(
            f"{name} must be finite: {int(bad.sum())} of {array.size} entries are "
            f"not, the first at index {where} ({array[tuple(where)]})"
        )
    return array


def _first(mask: BoolArray) -> int:
    """Return the flat index of the first True entry of a mask."""
    return int(np.argmax(mask.reshape(-1)))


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
        i = _first(t < 0.0)
        raise ValidationError(
            f"lags must not be negative, got {t.reshape(-1)[i]} at flat index {i}"
        )
    if np.any(np.diff(t) <= 0.0):
        i = _first(np.diff(t) <= 0.0)
        raise ValidationError(
            f"lags must be strictly increasing, got {t[i]} then {t[i + 1]} at index {i}"
        )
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


def _convention_of(result: TimeResolvedResult) -> Mapping[str, Any]:
    """Return the convention mapping of an ensemble result, or an empty one."""
    convention = result.metadata.get("convention")
    return convention if isinstance(convention, Mapping) else {}


def _checked_window_result(
    result: object, name: str, window: int
) -> TimeResolvedResult:
    """Refuse anything but a window result with samples; check the window."""
    if not isinstance(result, TimeResolvedResult):
        raise ValidationError(
            f"{name} must be a TimeResolvedResult, got {type(result).__name__}"
        )
    if result.kind != "window":
        raise ValidationError(
            f"{name} must come from evaluate_windows, got a {result.kind} result"
        )
    if result.samples is None:
        raise ValidationError(
            f"{name} has no samples; evaluate with retain_samples=True"
        )
    count = result.times.shape[0]
    if isinstance(window, bool) or not isinstance(window, int | np.integer):
        raise ValidationError(f"window must be an int, got {window!r}")
    if not 0 <= window < count:
        raise ValidationError(f"window {window} is not in [0, {count})")
    return result


def _dynamics_curves(
    result: TimeResolvedResult, quantity: str, window: int
) -> tuple[FloatArray, FloatArray]:
    """Return the lags (increasing) and the (M, L) curves of one window."""
    checked = _checked_window_result(result, "the dynamics result", window)
    axes = checked.coordinates
    if not isinstance(axes, SeparableAxes) or axes.names() != ("lag",):
        found = axes.names() if isinstance(axes, SeparableAxes) else type(axes).__name__
        raise ValidationError(f"the result must be on a single lag axis, got {found}")
    convention = _convention_of(checked)
    if convention.get("quantity") != quantity:
        raise ValidationError(
            f"expected a result of the {quantity}, got "
            f"{convention.get('quantity')!r}; pass bare arrays to crossing_time"
        )
    if quantity == MSD_QUANTITY and convention.get("kind") != "g3":
        raise ValidationError(
            f"tau* needs g3 (msd kind='g3'), got kind {convention.get('kind')!r}"
        )
    lags = np.asarray(axes.axes[0][1], dtype=np.float64)
    order = np.argsort(lags, kind="stable")
    assert checked.samples is not None, "checked above"
    curves = np.asarray(checked.samples[window], dtype=np.float64)[:, order]
    assert curves.shape == (checked.replica_count, lags.size), "(M, L) curves"
    return lags[order], curves


def _chain_size(
    rg2: TimeResolvedResult | ArrayLike, g3: TimeResolvedResult, window: int
) -> FloatArray:
    """Return the level <R_g^2> of each replica of ``g3``."""
    m = g3.replica_count
    if not isinstance(rg2, TimeResolvedResult):
        levels = np.asarray(rg2)
        ok = levels.dtype.kind in "iuf" and levels.shape in {(), (m,)}
        if not ok or not np.all(np.isfinite(levels)) or np.any(levels <= 0):
            raise ValidationError(
                f"rg2 must be positive and finite, a scalar or ({m},), got "
                f"{np.array2string(levels, threshold=6)} of shape {levels.shape}"
            )
        return np.array(np.broadcast_to(levels.astype(np.float64), (m,)))
    checked = _checked_window_result(rg2, "rg2", window)
    convention, reference = _convention_of(checked), _convention_of(g3)
    pairs = {
        "quantity": (convention.get("quantity"), RADIUS_OF_GYRATION_QUANTITY),
        "times": (checked.times.tolist(), g3.times.tolist()),
        "replica_count": (checked.replica_count, m),
        "units": (convention.get("units"), reference.get("units")),
    }
    if "replica_files" in checked.metadata and "replica_files" in g3.metadata:
        files = (checked.metadata["replica_files"], g3.metadata["replica_files"])
        pairs["replica_files"] = files
    for name, (mine, theirs) in pairs.items():
        if mine != theirs:
            raise ValidationError(f"rg2 {name} {mine!r} does not match {theirs!r}")
    assert checked.samples is not None, "checked above"
    levels = np.asarray(checked.samples[window], dtype=np.float64)
    if levels.shape != (m,):
        raise ValidationError(f"rg2 must be a scalar per replica, got {levels.shape}")
    return levels


def _checked_lengths(chain_lengths: Sequence[int]) -> IntArray:
    """Return K >= 2 distinct chain lengths >= 2 as int64."""
    if isinstance(chain_lengths, str | bytes) or np.ndim(chain_lengths) != 1:
        raise ValidationError(
            f"chain_lengths must be a 1-D sequence of ints, got {chain_lengths!r}"
        )
    entries = list(chain_lengths)
    for n in entries:
        if (
            isinstance(n, bool | np.bool_)
            or not isinstance(n, int | np.integer)
            or n < 2
        ):
            raise ValidationError(f"chain_lengths must be ints >= 2, got {n!r}")
    if len(entries) < 2:
        raise ValidationError(
            f"the scaling needs at least two chain lengths, got {entries}"
        )
    if len(set(entries)) != len(entries):
        raise ValidationError(f"chain lengths are repeated: {entries}")
    try:
        return np.array(entries, dtype=np.int64)
    except OverflowError as exc:  # D-205
        raise ValidationError(
            f"chain_lengths must fit in int64, got {entries}"
        ) from exc


def _checked_times(times: Estimate, lengths: IntArray) -> tuple[FloatArray, FloatArray]:
    """Return the times and their errors, (K,) each, finite and positive."""
    if not isinstance(times, Estimate):
        raise ValidationError(f"times must be an Estimate, got {type(times).__name__}")
    if times.value.shape != lengths.shape:
        raise ValidationError(
            f"times must have shape {lengths.shape}, one per chain length, got "
            f"{times.value.shape}"
        )
    tau = np.asarray(times.value, dtype=np.float64)
    se = np.array(np.broadcast_to(times.error, tau.shape), dtype=np.float64)
    if not np.all(np.isfinite(tau)) or np.any(tau <= 0.0):
        raise ValidationError(f"times must be finite and positive, got {tau.tolist()}")
    for n, error in zip(lengths.tolist(), se.tolist(), strict=True):
        if error <= 0.0:
            raise ValidationError(
                f"the time at N = {n} has a zero error, so its weight is undefined"
            )
    return tau, se


def _weighted_slope(
    x: FloatArray, y: FloatArray, w: FloatArray
) -> tuple[float, float, float]:
    """Return the slope of y on x, its error 1 / sqrt(S), and chi2."""
    # D-205: extreme weights over- or underflow; refused below, not warned.
    with np.errstate(all="ignore"):
        x_mean = float(np.sum(w * x) / np.sum(w))
        y_mean = float(np.sum(w * y) / np.sum(w))
        spread = float(np.sum(w * (x - x_mean) ** 2))
        # y centred too: the same slope, without the cancellation of a large mean.
        slope = float(np.sum(w * (x - x_mean) * (y - y_mean)) / spread)
        intercept = y_mean - slope * x_mean
        chi2 = float(np.sum(w * (y - intercept - slope * x) ** 2))
    if not (math.isfinite(spread) and spread > 0.0):
        raise ValidationError(
            f"the chain lengths are not distinct in ln N, or the weights (tau / "
            f"se)^2 = {w.tolist()} over- or underflow: relative errors out of range"
        )
    if not (math.isfinite(slope) and math.isfinite(chi2)):
        raise ValidationError(
            f"the fit is not finite with weights (tau / se)^2 = {w.tolist()}: "
            f"relative errors out of range"
        )
    return slope, 1.0 / math.sqrt(spread), chi2


def _rouse_tau_ee(lengths: IntArray) -> FloatArray:
    """Return tau_ee of the exact Rouse chain at each N, up to one constant.

    ``conventions.ROUSE_END_TO_END_EXPONENT``: tau_ee / tau_R from the root of
    the discrete C_ee at 1/e, times tau_R / (zeta b^2 / 12 k_B T) =
    1 / sin^2(pi / 2N).
    """
    times = np.empty(lengths.size)
    for i, n in enumerate(lengths.tolist()):

        def excess(t: float, n: int = n) -> float:
            curve = rouse_end_to_end_autocorrelation([t], tau_rouse=1.0, n_beads=n)
            return float(curve[0]) - END_TO_END_RELAXATION_LEVEL

        # C_ee(2 tau_R) <= exp(-2) < 1/e for every N, so [0, 2] brackets it.
        ratio = float(brentq(excess, 0.0, 2.0, xtol=1e-15))
        times[i] = ratio / math.sin(math.pi / (2 * n)) ** 2
    return times


def _reference_exponent(
    expected: float | str, lengths: IntArray, w: FloatArray
) -> tuple[float, str]:
    """Return the exponent z compares with, and the convention that names it."""
    if isinstance(expected, str) and expected == ROUSE_END_TO_END:
        x = np.log(lengths.astype(np.float64))
        reference, *_ = _weighted_slope(x, np.log(_rouse_tau_ee(lengths)), w)
        return reference, f"{RELAXATION_TIME_SCALING}; {ROUSE_END_TO_END_EXPONENT}"
    real = isinstance(expected, int | float | np.integer | np.floating)
    if isinstance(expected, str) or not real or isinstance(expected, bool):
        raise ValidationError(
            f"expected must be a finite number or {ROUSE_END_TO_END!r}, got "
            f"{expected!r}"
        )
    if not math.isfinite(expected):
        raise ValidationError(f"expected must be finite, got {expected!r}")
    return float(expected), RELAXATION_TIME_SCALING
