"""
Integrated autocorrelation times of a diagnostic, from independent replicas.

Frames of one trajectory are correlated, so the number of independent
samples in a window is the window over the integrated autocorrelation time
tau_int (``conventions.AUTOCORRELATION_TIME``). :func:`autocorrelation`
averages the autocovariance of M replicas, each centred on the pooled mean of
all replicas (centring each replica on its own mean biases the autocovariance
by -sigma^2 g / n, largest exactly when tau is large; pooled, the bias is M
times smaller). :func:`autocorrelation_time` sums it up to Sokal's
self-consistent window, with a delete-one-replica jackknife error, and
cross-checks the result against the block scan of
:mod:`polyequil.observables.blocking`.

Frames are never treated as independent: the autocorrelation is a sum over
lags within each replica, and the error comes from the spread across
replicas. The input is the layout of ``TimeResolvedResult.samples``: (T, M)
for a scalar diagnostic, (T, M, ...) for a vector one, handled one component
at a time.

A decorrelation time is not always measurable, and is never returned as if
it were (:data:`RESOLVED` against five other statuses). A window that does
not close, a series shorter than ``AUTOCORRELATION_MIN_LENGTH`` times
(tau_int + ``AUTOCORRELATION_LENGTH_MARGIN`` s.e.), or, with fewer than
``AUTOCORRELATION_PLATEAU_REPLICAS`` replicas, one in which no replica's
block scan finds a plateau (D-115) raises unless asked to report it. An
oscillating autocorrelation, which makes tau(W) swing beyond Sokal's window,
and a time below one sampling interval are reported, not refused.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from dataclasses import dataclass
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import fft

# ----- local -----
from polyequil._arrays import frozen_array
from polyequil.conventions import (
    AUTOCORRELATION_LENGTH_MARGIN,
    AUTOCORRELATION_MIN_LENGTH,
    AUTOCORRELATION_PLATEAU_REPLICAS,
    AUTOCORRELATION_TIME,
    AUTOCORRELATION_WINDOW,
    BLOCK_PLATEAU_MIN_COUNT,
    DETECTION_Z,
)
from polyequil.ensemble import TimeResolvedResult
from polyequil.errors import ValidationError
from polyequil.indices import Estimate
from polyequil.observables.blocking import block_average
from polyequil.power_analysis.estimate import critical_value

# ============================================================
# CONSTANTS
# ============================================================

# Statuses of a decorrelation time, one per component.
RESOLVED: str = "resolved"
BELOW_SPACING: str = "below_spacing"  # only tau_int < spacing is supported
WINDOW_SENSITIVE: str = "window_sensitive"  # tau(W) swings beyond W: oscillation
TOO_SHORT: str = "too_short"  # n spacing < 20 (tau_int + 2 se)
NO_PLATEAU: str = "no_plateau"  # M < 8 and no replica's block scan has a plateau
WINDOW_OPEN: str = "window_open"  # no W <= n // 2 closes the window
STATUSES: tuple[str, ...] = (
    RESOLVED,
    BELOW_SPACING,
    WINDOW_SENSITIVE,
    TOO_SHORT,
    NO_PLATEAU,
    WINDOW_OPEN,
)
REFUSED: tuple[str, ...] = (TOO_SHORT, NO_PLATEAU, WINDOW_OPEN)  # raise by default

# Relative tolerance on the uniformity of a TimeResolvedResult's frame times.
SPACING_TOLERANCE: float = 1e-9

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
StrArray = NDArray[np.str_]
_BlockTau = tuple[FloatArray, FloatArray]  # value and error, per component


@dataclass(frozen=True, slots=True, eq=False)
class AutocorrelationTime:
    """The integrated autocorrelation time of each component of a diagnostic.

    Arrays have the diagnostic's value shape (0-d for a scalar) unless noted,
    and are read-only.

    Parameters
    ----------
    tau : Estimate
        tau_int in the time units of ``spacing``, and its delete-one-replica
        jackknife error, with M - 1 degrees of freedom (use t_(M-1)
        quantiles; for one replica the Madras-Sokal ``|tau| sqrt(2 (2W + 1)
        / n)``, which overstates the s.d. by about a quarter). Unless
        ``status`` is :data:`RESOLVED` it is not a decorrelation time: under
        :data:`BELOW_SPACING` only tau_int < spacing is supported (the value
        may even be negative for an anticorrelated series); otherwise it is
        an overestimate (:data:`WINDOW_SENSITIVE`), the sum at ``W = n // 2``
        (window open), or a value the series is too short for.
    window : IntArray
        W, the last lag summed, in samples (``n // 2`` if the window is open).
    autocorrelation : FloatArray
        rho_j for j = 0 .. n // 2, shape (n // 2 + 1, ...).
    status : StrArray
        One of :data:`STATUSES`; those in :data:`REFUSED` raise unless
        ``allow_unresolved``.
    window_sensitivity : FloatArray
        ``max |tau(W') - tau(W)|`` over W' in [W, 2W] (capped at n // 2), in
        jackknife errors; above ``DETECTION_Z`` the status is
        :data:`WINDOW_SENSITIVE`. About 1 for a monotone decay.
    drift_z : FloatArray
        Paired t (M - 1 degrees of freedom) of the second half's mean minus
        the first half's, across replicas; a stationarity guard (beyond the
        ``DETECTION_Z`` quantile it is a drift). NaN for one replica, which
        has no spread.
    block : Estimate or None
        tau_int from the block scan, ``(spacing / 2) n se^2 / C_0`` averaged
        over replicas (se each replica's ``block_average`` error), with the
        error of that mean across replicas (from the scan's own error for one
        replica); None when n < ``BLOCK_PLATEAU_MIN_COUNT``.
    block_converged : BoolArray or None
        Whether every replica's scan found a plateau; where it did not, the
        block value is a lower bound. With fewer than
        ``AUTOCORRELATION_PLATEAU_REPLICAS`` replicas, where no replica's scan
        found one, the status is :data:`NO_PLATEAU` (with fewer than
        ``BLOCK_PLATEAU_MIN_COUNT`` samples there is no scan and no such
        check).
    consistent : BoolArray or None
        Whether the scan converged, the window is not sensitive, and the two
        values differ by at most the ``DETECTION_Z`` t_(M-1) quantile of their
        combined standard error. A hidden slow mode makes Sokal's window close
        early and the block value larger; for an oscillating rho neither value
        is tau_int and both overestimate it.
    spacing : float
        Time between the samples used (after the stride).
    length : int
        Samples per replica used, n.
    replica_count : int
        M.
    convention : str
        ``conventions.AUTOCORRELATION_TIME``.

    Raises
    ------
    ValidationError
        If ``tau`` (or a ``block`` that is not None) is not an Estimate, an
        array field does not have the shape of ``tau`` (with a leading lag
        axis for ``autocorrelation``) or its dtype, ``status`` holds a value
        not in :data:`STATUSES`, ``spacing`` is not positive and finite,
        ``length`` (>= 2) or ``replica_count`` (>= 1) is not such an integer,
        or ``convention`` is not a string.

    Examples
    --------
    Built by :func:`autocorrelation_time`:

    >>> import numpy as np
    >>> from polyequil.observables import autocorrelation_time
    >>> x = np.random.default_rng(0).normal(size=(1024, 4))
    >>> result = autocorrelation_time(x)
    >>> str(result.status), bool(result.resolved)
    ('below_spacing', False)
    """

    tau: Estimate
    window: IntArray
    autocorrelation: FloatArray
    status: StrArray
    window_sensitivity: FloatArray
    drift_z: FloatArray
    block: Estimate | None
    block_converged: BoolArray | None
    consistent: BoolArray | None
    spacing: float
    length: int
    replica_count: int
    convention: str

    def __post_init__(self) -> None:
        if not isinstance(self.tau, Estimate):
            raise ValidationError(f"tau must be an Estimate, got {self.tau!r}")
        if self.block is not None and not isinstance(self.block, Estimate):
            raise ValidationError(f"block must be an Estimate, got {self.block!r}")
        shape = self.tau.value.shape
        for name, (dtype, rows) in _ARRAY_FIELDS.items():
            value = getattr(self, name)
            if value is not None:
                wanted = (None, *shape) if rows else shape
                array = frozen_array(value, name=name, dtype=dtype, shape=wanted)
                object.__setattr__(self, name, array)
        status = np.array(self.status, dtype=str)
        if status.shape != shape or not np.isin(status, STATUSES).all():
            raise ValidationError(f"status must hold {STATUSES}, got {self.status!r}")
        status.setflags(write=False)
        object.__setattr__(self, "status", status)
        _check_scalars(self.spacing, self.length, self.replica_count, self.convention)

    @property
    def resolved(self) -> BoolArray:
        """Return where the status is :data:`RESOLVED`."""
        return np.asarray(self.status == RESOLVED)

    def __eq__(self, other: object) -> bool:
        """Return whether every field is equal, NaN matching NaN."""
        if not isinstance(other, AutocorrelationTime):
            return NotImplemented
        for name in (*_ARRAY_FIELDS, "status"):
            mine, theirs = getattr(self, name), getattr(other, name)
            if (mine is None) != (theirs is None):
                return False
            if mine is not None and (
                mine.dtype != theirs.dtype
                or not np.array_equal(mine, theirs, equal_nan=mine.dtype.kind == "f")
            ):
                return False
        return bool(
            self.tau == other.tau
            and self.block == other.block
            and (self.spacing, self.length, self.replica_count, self.convention)
            == (other.spacing, other.length, other.replica_count, other.convention)
        )

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild through the constructor so arrays come back read-only."""
        return (type(self), tuple(getattr(self, name) for name in _FIELDS))


# The array fields, their dtype and whether they have a lag axis first.
_ARRAY_FIELDS: dict[str, tuple[type, bool]] = {
    "window": (np.int64, False),
    "autocorrelation": (np.float64, True),
    "window_sensitivity": (np.float64, False),
    "drift_z": (np.float64, False),
    "block_converged": (np.bool_, False),
    "consistent": (np.bool_, False),
}
_FIELDS: tuple[str, ...] = (
    "tau",
    "window",
    "autocorrelation",
    "status",
    "window_sensitivity",
    "drift_z",
    "block",
    "block_converged",
    "consistent",
    "spacing",
    "length",
    "replica_count",
    "convention",
)

# ============================================================
# PUBLIC API
# ============================================================


def autocorrelation(samples: ArrayLike, *, max_lag: int | None = None) -> FloatArray:
    """Return the replica-averaged autocorrelation rho_j of a diagnostic.

    ``C_j = (1/M) sum_i (1/(n - j)) sum_t (x_it - mu)(x_i,t+j - mu)``, mu the
    mean over every replica and time, and ``rho_j = C_j / C_0``
    (``conventions.AUTOCORRELATION_TIME``); computed by FFT, one component at
    a time.

    Parameters
    ----------
    samples : ArrayLike
        (n,) for one replica, or (n, M, ...) as in
        ``TimeResolvedResult.samples``; finite real numbers, n >= 2.
    max_lag : int, optional
        Last lag, in [0, n - 1]. Default n // 2.

    Returns
    -------
    FloatArray
        rho_0 .. rho_max_lag, shape (max_lag + 1, ...) (the value shape);
        rho_0 = 1.

    Raises
    ------
    ValidationError
        If ``samples`` is not finite real numbers with a time axis of at
        least 2, if a component is constant over every replica and time, or
        if ``max_lag`` is not an integer in [0, n - 1].

    Examples
    --------
    A series that alternates in sign:

    >>> from polyequil.observables.autocorrelation import autocorrelation
    >>> autocorrelation([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], max_lag=2).tolist()
    [1.0, -1.0, 1.0]
    """
    x, shape = _samples(samples)
    lag = x.shape[0] // 2 if max_lag is None else _lag(max_lag, x.shape[0])
    cov = _autocovariance(x, lag)
    return np.asarray((cov / cov[0]).reshape(lag + 1, *shape), dtype=np.float64)


def autocorrelation_time(
    samples: ArrayLike | TimeResolvedResult,
    *,
    spacing: float | None = None,
    stride: int = 1,
    window: float = AUTOCORRELATION_WINDOW,
    allow_unresolved: bool = False,
) -> AutocorrelationTime:
    """Return the integrated autocorrelation time of each component.

    ``tau(W) = 1/2 + sum_{j=1}^{W} rho_j`` (:func:`autocorrelation`), summed
    up to the smallest W with ``W >= window * tau(W)`` (Sokal), times the
    spacing; the error is the delete-one-replica jackknife at that W
    (``conventions.AUTOCORRELATION_TIME``). Below one spacing the value is
    reported as :data:`BELOW_SPACING`, never as a decorrelation time.

    Parameters
    ----------
    samples : ArrayLike or TimeResolvedResult
        (n, M, ...) samples, or (n,) for one replica; or a frame
        ``TimeResolvedResult`` evaluated with ``retain_samples=True`` on a
        uniform time grid, which supplies the spacing.
    spacing : float, optional
        Time between samples. Default: from the result's times, else 1 (tau
        in samples).
    stride : int, optional
        Use every stride-th sample (the spacing grows by the same factor).
        Default 1.
    window : float, optional
        Sokal's factor c. Default ``conventions.AUTOCORRELATION_WINDOW``.
    allow_unresolved : bool, optional
        Report the :data:`REFUSED` statuses (a window that does not close by
        n // 2, a series too short for its tau_int, or, for M <
        ``AUTOCORRELATION_PLATEAU_REPLICAS``, no block plateau in any
        replica) in ``status`` instead of raising. Default False.

    Returns
    -------
    AutocorrelationTime
        tau_int with its error, the window, rho, the status, a drift check
        and the block cross-check, per component.

    Raises
    ------
    ValidationError
        If the samples are not as :func:`autocorrelation` needs (after the
        stride), a result kept no samples, is not a frame result, or has
        non-uniform times or times that contradict ``spacing``; if
        ``spacing``, ``stride`` or ``window`` is not a positive number (and
        finite, and an integer for ``stride``), or ``allow_unresolved`` not a
        bool; if the replicas left after deleting one are constant; or,
        unless ``allow_unresolved``, if a window does not close, the series is
        too short, or (M < ``AUTOCORRELATION_PLATEAU_REPLICAS``) no replica's
        block scan finds a plateau.

    Examples
    --------
    Sixteen replicas of an AR(1) with phi = 0.8 sampled every 0.5 tau; the
    exact value is 0.5 (1 + phi) / (2 (1 - phi)) = 2.25:

    >>> import numpy as np
    >>> from scipy.signal import lfilter
    >>> from polyequil.observables import autocorrelation_time
    >>> noise = np.random.default_rng(1).normal(size=(4096, 16))
    >>> noise[0] /= np.sqrt(1 - 0.8**2)
    >>> x = lfilter([1.0], [1.0, -0.8], noise, axis=0)
    >>> result = autocorrelation_time(x, spacing=0.5)
    >>> str(result.status), round(float(result.tau.value), 1)
    ('resolved', 2.3)
    >>> bool(abs(result.tau.value - 2.25) < 3 * result.tau.error)
    True
    """
    x, shape, step = _input(samples, spacing)
    _positive_int(stride, "stride")
    factor = _window_factor(window)
    if not isinstance(allow_unresolved, bool | np.bool_):
        raise ValidationError(
            f"allow_unresolved must be a bool, got {allow_unresolved!r}"
        )
    x, _ = _samples(x[::stride])
    step *= stride
    n, replicas, _ = x.shape
    lag = n // 2
    cov = _autocovariance(x, lag)
    rho = cov / cov[0]
    tau, w, closed = _sokal(rho, factor)
    # D-116: |tau|, since tau(W) < 0 for an anticorrelated replica
    error = (
        _jackknife(x, w) if replicas > 1 else np.abs(tau) * np.sqrt(2 * (2 * w + 1) / n)
    )
    sensitivity = _window_sensitivity(rho, w, error)
    block, converged, plateau = _block_tau(x, cov[0])
    gate = plateau if replicas < AUTOCORRELATION_PLATEAU_REPLICAS else None
    status = _status(tau, error, closed, n, gate, sensitivity)
    if not allow_unresolved:
        _require_resolved(status, tau, error, w, n, shape)
    consistent = None
    if block is not None and converged is not None:
        agree = _consistent(block, converged, tau, error, sensitivity, replicas)
        consistent = agree.reshape(shape)
    return AutocorrelationTime(
        tau=Estimate((step * tau).reshape(shape), (step * error).reshape(shape)),
        window=w.reshape(shape),
        autocorrelation=rho.reshape(lag + 1, *shape),
        status=status.reshape(shape),
        window_sensitivity=sensitivity.reshape(shape),
        drift_z=_drift_z(x).reshape(shape),
        block=None
        if block is None
        else Estimate(
            (step * block[0]).reshape(shape), (step * block[1]).reshape(shape)
        ),
        block_converged=None if converged is None else converged.reshape(shape),
        consistent=consistent,
        spacing=step,
        length=n,
        replica_count=replicas,
        convention=AUTOCORRELATION_TIME,
    )


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _samples(
    samples: ArrayLike, *, normalise: bool = True
) -> tuple[FloatArray, tuple[int, ...]]:
    """Return samples as (n, M, K) floats and the value shape; raise if unusable."""
    try:
        array = np.asarray(samples)
    except (TypeError, ValueError):
        array = np.asarray(None)
    if array.dtype.kind not in "iuf":
        raise ValidationError(f"samples must be real numbers, got dtype {array.dtype}")
    if array.ndim == 0:
        raise ValidationError("samples need a time axis, got a scalar")
    if array.ndim == 1:
        array = array[:, None]
    if array.shape[0] < 2:
        raise ValidationError(f"samples need at least 2 times, got {array.shape[0]}")
    shape = tuple(int(s) for s in array.shape[2:])
    if array.size == 0:  # D-121: before the reshape, which cannot infer -1
        raise ValidationError(f"samples have no values, shape {array.shape}")
    x = np.asarray(array, dtype=np.float64).reshape(*array.shape[:2], -1)
    if not np.all(np.isfinite(x)):
        raise ValidationError("every sample must be finite")
    flat = x.reshape(-1, x.shape[2])
    constant = np.flatnonzero(np.ptp(flat, axis=0) == 0.0)
    if constant.size:
        index = np.unravel_index(int(constant[0]), shape) if shape else ()
        raise ValidationError(
            f"component {tuple(int(i) for i in index)} is constant over every "
            "replica and time: it has no autocorrelation"
        )
    return (_normalised(x) if normalise else x), shape


def _input(
    samples: ArrayLike | TimeResolvedResult, spacing: float | None
) -> tuple[FloatArray, tuple[int, ...], float]:
    """Return the raw samples, their value shape and the spacing."""
    if spacing is not None and not (
        isinstance(spacing, int | float | np.number)
        and not isinstance(spacing, bool | np.bool_)
        and np.isfinite(spacing)
        and spacing > 0
    ):
        raise ValidationError(f"spacing must be positive and finite, got {spacing!r}")
    if not isinstance(samples, TimeResolvedResult):
        x, shape = _samples(samples, normalise=False)
        return x, shape, 1.0 if spacing is None else float(spacing)
    if samples.kind != "frame":
        raise ValidationError(f"need a frame result, got kind {samples.kind!r}")
    if samples.samples is None:
        raise ValidationError(
            "the result kept no samples; evaluate with retain_samples=True"
        )
    x, shape = _samples(samples.samples, normalise=False)
    times = samples.times
    step = float(times[-1] - times[0]) / (times.size - 1)
    if step <= 0 or np.max(np.abs(np.diff(times) - step)) > SPACING_TOLERANCE * step:
        raise ValidationError(
            f"the frame times are not uniform and increasing: {times.tolist()[:8]}"
        )
    if spacing is not None and not np.isclose(spacing, step, rtol=SPACING_TOLERANCE):
        raise ValidationError(f"spacing {spacing} contradicts the frame times ({step})")
    return x, shape, step


def _lag(max_lag: object, n: int) -> int:
    """Return ``max_lag`` as an int; raise unless an integer in [0, n - 1]."""
    if (
        isinstance(max_lag, bool)
        or not isinstance(max_lag, int | np.integer)
        or not 0 <= max_lag <= n - 1
    ):
        raise ValidationError(
            f"max_lag must be an integer in [0, {n - 1}], got {max_lag!r}"
        )
    return int(max_lag)


def _positive_int(value: object, name: str) -> int:
    """Return ``value`` as an int; raise unless a positive integer."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
        raise ValidationError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _autocovariance(x: FloatArray, lag: int) -> FloatArray:
    """Return C_0 .. C_lag, shape (lag + 1, K), of (n, M, K) samples, pooled mean."""
    n = x.shape[0]
    centred = x - x.mean(axis=(0, 1))
    size = fft.next_fast_len(2 * n, real=True)
    spectrum = fft.rfft(centred, n=size, axis=0)
    sums = fft.irfft(spectrum * spectrum.conj(), n=size, axis=0)[: lag + 1]
    counts = (n - np.arange(lag + 1, dtype=np.float64))[:, None]
    cov: FloatArray = sums.mean(axis=1) / counts
    if np.any(cov[0] <= 0.0):  # a constant subset (normalised, so no underflow)
        raise ValidationError("a component has zero variance")
    return cov


def _sokal(rho: FloatArray, c: float) -> tuple[FloatArray, IntArray, BoolArray]:
    """Return tau(W) in samples, W, and whether the window closed, per component."""
    lag = rho.shape[0] - 1
    partial = 0.5 + np.cumsum(rho[1:], axis=0)  # tau(W) for W = 1 .. lag
    lags = np.arange(1, lag + 1, dtype=np.float64)[:, None]
    ok = lags >= c * partial
    closed: BoolArray = np.asarray(ok.any(axis=0), dtype=np.bool_)
    w: IntArray = np.asarray(
        np.where(closed, np.argmax(ok, axis=0) + 1, lag), dtype=np.int64
    )
    tau: FloatArray = np.asarray(
        partial[w - 1, np.arange(rho.shape[1])], dtype=np.float64
    )
    return tau, w, closed


def _status(
    tau: FloatArray,
    error: FloatArray,
    closed: BoolArray,
    n: int,
    plateau: BoolArray | None,
    sensitivity: FloatArray,
) -> StrArray:
    """Return the status of each component (``conventions.AUTOCORRELATION_TIME``).

    D-115: with few replicas a run about as long as its correlation time can
    close the window on the false decay of a self-centred autocovariance; the
    block scans then find no plateau, so ``plateau`` (given for M <
    ``AUTOCORRELATION_PLATEAU_REPLICAS``) refuses it. With more replicas the
    pooled centring prevents that, and the length rule with its margin of
    se decides alone (D-119).
    """
    status = np.full(tau.shape, RESOLVED, dtype="<U16")
    status[tau < 1.0] = BELOW_SPACING
    status[sensitivity > DETECTION_Z] = WINDOW_SENSITIVE
    margin = tau + AUTOCORRELATION_LENGTH_MARGIN * error
    status[closed & (n < AUTOCORRELATION_MIN_LENGTH * margin)] = TOO_SHORT
    if plateau is not None:
        status[closed & ~plateau] = NO_PLATEAU
    status[~closed] = WINDOW_OPEN
    return status


def _require_resolved(
    status: StrArray,
    tau: FloatArray,
    error: FloatArray,
    w: IntArray,
    n: int,
    shape: tuple[int, ...],
) -> None:
    """Raise for the first component whose status is one of :data:`REFUSED`."""
    needed = AUTOCORRELATION_MIN_LENGTH * (tau + AUTOCORRELATION_LENGTH_MARGIN * error)
    for k, label in enumerate(status):
        if label not in REFUSED:
            continue
        where = tuple(int(i) for i in np.unravel_index(k, shape)) if shape else ()
        reason = {
            WINDOW_OPEN: f"the window does not close by lag {w[k]} = n // 2 "
            f"(tau({w[k]}) = {tau[k]:.4g} samples); the series is correlated "
            "over its whole length",
            TOO_SHORT: f"the series is too short: {n} samples < "
            f"{AUTOCORRELATION_MIN_LENGTH:g} (tau_int + "
            f"{AUTOCORRELATION_LENGTH_MARGIN:g} se) = {needed[k]:.4g}",
            NO_PLATEAU: "no plateau in any replica's block scan, so with "
            f"fewer than {AUTOCORRELATION_PLATEAU_REPLICAS} replicas the run is "
            f"not shown to be long against its correlation (tau_int = {tau[k]:.4g} "
            "samples is likely an underestimate)",
        }[str(label)]
        raise ValidationError(
            f"component {where}: {reason}. Run longer, add replicas, or pass "
            "allow_unresolved=True"
        )


def _window_factor(window: object) -> float:
    """Return Sokal's factor as a float; raise unless a positive finite number."""
    if (
        isinstance(window, bool | np.bool_)
        or not isinstance(window, int | float | np.number)
        or not (np.isfinite(window) and window > 0.0)
    ):
        raise ValidationError(f"window must be positive and finite, got {window!r}")
    return float(window)


def _normalised(x: FloatArray) -> FloatArray:
    """Return x centred on its pooled mean and scaled to unit range (D-121).

    Every estimate here is invariant under an affine map, and this keeps the
    products of the autocovariance away from overflow and underflow.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        centred = x - x.mean(axis=(0, 1))
        scale = np.max(np.abs(centred), axis=(0, 1))
        result: FloatArray = centred / scale
    if not np.all(np.isfinite(result)):
        raise ValidationError("the samples are too large to average (overflow)")
    return result


def _window_sensitivity(rho: FloatArray, w: IntArray, error: FloatArray) -> FloatArray:
    """Return max |tau(W') - tau(W)| over W' in [W, min(2W, n // 2)], in errors."""
    lag = rho.shape[0] - 1
    partial = 0.5 + np.cumsum(rho[1:], axis=0)  # tau(W') for W' = 1 .. lag
    lags = np.arange(1, lag + 1)[:, None]
    inside = (lags >= w) & (lags <= np.minimum(2 * w, lag))
    at_w = partial[w - 1, np.arange(rho.shape[1])]
    swing = np.where(inside, np.abs(partial - at_w), 0.0).max(axis=0)
    sensitivity = np.where(swing > 0.0, np.inf, 0.0)
    np.divide(swing, error, out=sensitivity, where=error > 0.0)
    return sensitivity


def _consistent(
    block: _BlockTau,
    converged: BoolArray,
    tau: FloatArray,
    error: FloatArray,
    sensitivity: FloatArray,
    replicas: int,
) -> BoolArray:
    """Return where the block value agrees with tau at the DETECTION_Z quantile."""
    quantile = critical_value(replicas) if replicas > 1 else DETECTION_Z
    gap = np.abs(block[0] - tau) <= quantile * np.hypot(block[1], error)
    return np.asarray(converged & gap & (sensitivity <= DETECTION_Z))


def _check_scalars(
    spacing: object, length: object, replicas: object, convention: object
) -> None:
    """Raise unless the scalar fields of :class:`AutocorrelationTime` are valid."""
    if (
        isinstance(spacing, bool)
        or not isinstance(spacing, int | float | np.number)
        or not (np.isfinite(spacing) and spacing > 0)
    ):
        raise ValidationError(f"spacing must be positive and finite, got {spacing!r}")
    for name, value, low in (("length", length, 2), ("replica_count", replicas, 1)):
        if (
            isinstance(value, bool)
            or not isinstance(value, int | np.integer)
            or value < low
        ):
            raise ValidationError(f"{name} must be an integer >= {low}, got {value!r}")
    if not isinstance(convention, str):
        raise ValidationError(f"convention must be a string, got {convention!r}")


def _jackknife(x: FloatArray, w: IntArray) -> FloatArray:
    """Return the delete-one-replica jackknife error of tau at fixed W, in samples."""
    replicas = x.shape[1]
    components = np.arange(x.shape[2])
    taus = np.empty((replicas, x.shape[2]))
    for i in range(replicas):
        rest = np.delete(x, i, axis=1)
        if np.any(np.ptp(rest.reshape(-1, x.shape[2]), axis=0) == 0.0):
            raise ValidationError(
                f"the replicas other than replica {i} are constant; the jackknife "
                "needs variance in every subset"
            )
        cov = _autocovariance(rest, int(np.max(w)))
        partial = 0.5 + np.cumsum(cov[1:] / cov[0], axis=0)
        taus[i] = partial[w - 1, components]
    spread = np.sum((taus - taus.mean(axis=0)) ** 2, axis=0)
    error: FloatArray = np.sqrt((replicas - 1) / replicas * spread)
    return error


def _drift_z(x: FloatArray) -> FloatArray:
    """Return the paired t of second-half minus first-half means; NaN for M = 1."""
    n, replicas, _ = x.shape
    half = n // 2
    if replicas < 2:
        return np.full(x.shape[2], np.nan)
    d = x[n - half :].mean(axis=0) - x[:half].mean(axis=0)
    mean = d.mean(axis=0)
    se = d.std(axis=0, ddof=1) / np.sqrt(replicas)
    z: FloatArray = np.asarray(np.copysign(np.inf, mean), dtype=np.float64)
    z[mean == 0.0] = 0.0
    np.divide(mean, se, out=z, where=se > 0.0)
    return z


def _block_tau(
    x: FloatArray, variance: FloatArray
) -> tuple[_BlockTau | None, BoolArray | None, BoolArray | None]:
    """Return block tau (value, error) in samples and every / any plateau.

    The two flags say whether every replica's scan, and whether any, found a
    plateau.
    """
    n, replicas, components = x.shape
    if n < BLOCK_PLATEAU_MIN_COUNT:
        return None, None, None
    taus = np.empty((replicas, components))
    counts = np.empty((replicas, components))
    plateaus = np.empty((replicas, components), dtype=bool)
    for k in range(components):
        for i in range(replicas):
            scan = block_average(x[:, i, k], allow_unconverged=True)
            se = float(scan.estimate.error)
            taus[i, k] = 0.5 * n * se**2 / variance[k]
            counts[i, k] = scan.block_counts[scan.plateau_level]
            plateaus[i, k] = scan.converged
    value: FloatArray = np.asarray(taus.mean(axis=0), dtype=np.float64)
    if replicas > 1:
        spread = taus.std(axis=0, ddof=1) / np.sqrt(replicas)
    else:  # se^2 has relative error 2 / sqrt(2 (m - 1)) at m blocks
        spread = value * np.sqrt(2.0 / (counts[0] - 1.0))
    error: FloatArray = np.asarray(spread, dtype=np.float64)
    every: BoolArray = np.asarray(plateaus.all(axis=0), dtype=np.bool_)
    some: BoolArray = np.asarray(plateaus.any(axis=0), dtype=np.bool_)
    return (value, error), every, some
