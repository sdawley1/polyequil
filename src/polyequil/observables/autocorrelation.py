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
it were (:data:`RESOLVED` against the other three statuses): below one
sampling interval it is only a bound; a window that does not close, a
series shorter than ``AUTOCORRELATION_MIN_LENGTH`` times tau_int, or one
in which no replica's block scan finds a plateau (a run not long against its
correlation; D-115) raises unless asked to report it.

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
from polyequil.conventions import (
    AUTOCORRELATION_MIN_LENGTH,
    AUTOCORRELATION_TIME,
    AUTOCORRELATION_WINDOW,
    BLOCK_PLATEAU_MIN_COUNT,
    DETECTION_Z,
)
from polyequil.ensemble import TimeResolvedResult
from polyequil.errors import ValidationError
from polyequil.indices import Estimate
from polyequil.observables.blocking import block_average

# ============================================================
# CONSTANTS
# ============================================================

# Statuses of a decorrelation time, one per component.
RESOLVED: str = "resolved"
BELOW_SPACING: str = "below_spacing"  # tau_int < spacing: only a bound
WINDOW_OPEN: str = "window_open"  # no W <= n // 2 closes the window
TOO_SHORT: str = "too_short"  # n spacing < AUTOCORRELATION_MIN_LENGTH tau_int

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
        jackknife error (Madras-Sokal ``tau sqrt(2 (2W + 1) / n)`` for one
        replica). Unless ``status`` is :data:`RESOLVED` it is not a
        decorrelation time: a bound below one spacing, or the sum at
        ``W = n // 2`` (window open), or a value the series is too short for.
    window : IntArray
        W, the last lag summed, in samples (``n // 2`` if the window is open).
    autocorrelation : FloatArray
        rho_j for j = 0 .. n // 2, shape (n // 2 + 1, ...).
    status : StrArray
        :data:`RESOLVED`, :data:`BELOW_SPACING`, :data:`WINDOW_OPEN` or
        :data:`TOO_SHORT`.
    drift_z : FloatArray
        Paired t (M - 1 degrees of freedom) of the second half's mean minus
        the first half's, across replicas; a stationarity guard (``|z| > 3`` is a
        drift). NaN for one replica, which has no spread.
    block : Estimate or None
        tau_int from the block scan, ``(spacing / 2) n se^2 / C_0`` averaged
        over replicas (se each replica's ``block_average`` error), with the
        error of that mean across replicas (from the scan's own error for one
        replica); None when n < ``BLOCK_PLATEAU_MIN_COUNT``.
    block_converged : BoolArray or None
        Whether every replica's scan found a plateau; where it did not, the
        block value is a lower bound. Where no replica's scan found one, the
        status is :data:`TOO_SHORT` (with fewer than
        ``BLOCK_PLATEAU_MIN_COUNT`` samples there is no scan and no such
        check).
    consistent : BoolArray or None
        Whether the scan converged and the two values differ by at most
        ``DETECTION_Z`` combined standard errors. For an oscillating or
        hidden slow correlation Sokal's window closes early and the block
        value is the better one.
    spacing : float
        Time between the samples used (after the stride).
    length : int
        Samples per replica used, n.
    replica_count : int
        M.
    convention : str
        ``conventions.AUTOCORRELATION_TIME``.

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
    drift_z: FloatArray
    block: Estimate | None
    block_converged: BoolArray | None
    consistent: BoolArray | None
    spacing: float
    length: int
    replica_count: int
    convention: str

    def __post_init__(self) -> None:
        for name in _ARRAY_FIELDS:
            value = getattr(self, name)
            if value is not None:
                array = np.array(value)
                array.setflags(write=False)
                object.__setattr__(self, name, array)

    @property
    def resolved(self) -> BoolArray:
        """Return where the status is :data:`RESOLVED`."""
        return np.asarray(self.status == RESOLVED)

    def __eq__(self, other: object) -> bool:
        """Return whether every field is equal, NaN matching NaN."""
        if not isinstance(other, AutocorrelationTime):
            return NotImplemented
        for name in _ARRAY_FIELDS:
            mine, theirs = getattr(self, name), getattr(other, name)
            if (mine is None) != (theirs is None):
                return False
            if mine is not None and not np.array_equal(
                mine, theirs, equal_nan=mine.dtype.kind == "f"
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


_ARRAY_FIELDS: tuple[str, ...] = (
    "window",
    "autocorrelation",
    "status",
    "drift_z",
    "block_converged",
    "consistent",
)
_FIELDS: tuple[str, ...] = (
    "tau",
    "window",
    "autocorrelation",
    "status",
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
        Report a window that does not close by n // 2, or a series shorter
        than ``AUTOCORRELATION_MIN_LENGTH`` tau_int or without a block
        plateau in any replica, in ``status`` instead of raising. Default False.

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
        ``spacing``, ``stride`` or ``window`` is not positive (and finite,
        and an integer for ``stride``); if the replicas left after deleting
        one are constant; or, unless ``allow_unresolved``, if a window does
        not close or the series is too short.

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
    if not (np.isfinite(window) and window > 0.0):
        raise ValidationError(f"window must be positive and finite, got {window!r}")
    x, _ = _samples(x[::stride])
    step *= stride
    n, replicas, _ = x.shape
    lag = n // 2
    cov = _autocovariance(x, lag)
    rho = cov / cov[0]
    tau, w, closed = _sokal(rho, float(window))
    block, converged, plateau = _block_tau(x, cov[0])
    status = _status(tau, closed, n, plateau)
    if not allow_unresolved:
        _require_resolved(status, tau, w, n)
    error = _jackknife(x, w) if replicas > 1 else tau * np.sqrt(2 * (2 * w + 1) / n)
    consistent = None
    if block is not None and converged is not None:
        gap = np.abs(block[0] - tau) <= DETECTION_Z * np.hypot(block[1], error)
        consistent = (converged & gap).reshape(shape)
    return AutocorrelationTime(
        tau=Estimate((step * tau).reshape(shape), (step * error).reshape(shape)),
        window=w.reshape(shape),
        autocorrelation=rho.reshape(lag + 1, *shape),
        status=status.reshape(shape),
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


def _samples(samples: ArrayLike) -> tuple[FloatArray, tuple[int, ...]]:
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
    x = np.asarray(array, dtype=np.float64).reshape(*array.shape[:2], -1)
    if x.size == 0:
        raise ValidationError(f"samples have no values, shape {array.shape}")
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
    return x, shape


def _input(
    samples: ArrayLike | TimeResolvedResult, spacing: float | None
) -> tuple[FloatArray, tuple[int, ...], float]:
    """Return the raw samples, their value shape and the spacing."""
    if spacing is not None and not (
        isinstance(spacing, int | float | np.number)
        and np.isfinite(spacing)
        and spacing > 0
    ):
        raise ValidationError(f"spacing must be positive and finite, got {spacing!r}")
    if not isinstance(samples, TimeResolvedResult):
        x, shape = _samples(samples)
        return x, shape, 1.0 if spacing is None else float(spacing)
    if samples.kind != "frame":
        raise ValidationError(f"need a frame result, got kind {samples.kind!r}")
    if samples.samples is None:
        raise ValidationError(
            "the result kept no samples; evaluate with retain_samples=True"
        )
    x, shape = _samples(samples.samples)
    times = samples.times
    step = float(times[-1] - times[0]) / (times.size - 1)
    if step <= 0 or np.max(np.abs(np.diff(times) - step)) > SPACING_TOLERANCE * step:
        raise ValidationError(f"the frame times are not uniform: {times.tolist()[:8]}")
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
    if np.any(cov[0] <= 0.0):  # cannot happen once _samples refused constants
        raise ValidationError("a component has zero variance")
    return cov


def _sokal(rho: FloatArray, c: float) -> tuple[FloatArray, IntArray, BoolArray]:
    """Return tau(W) in samples, W, and whether the window closed, per component."""
    lag = rho.shape[0] - 1
    partial = 0.5 + np.cumsum(rho[1:], axis=0)  # tau(W) for W = 1 .. lag
    lags = np.arange(1, lag + 1, dtype=np.float64)[:, None]
    ok = lags >= c * partial
    closed = ok.any(axis=0)
    w = np.where(closed, np.argmax(ok, axis=0) + 1, lag).astype(np.int64)
    tau = partial[w - 1, np.arange(rho.shape[1])]
    return tau, w, closed


def _status(
    tau: FloatArray, closed: BoolArray, n: int, plateau: BoolArray | None
) -> StrArray:
    """Return the status of each component (``conventions.AUTOCORRELATION_TIME``).

    D-115: a run about as long as its correlation time can close the window
    on the false decay of a self-centred autocovariance; the block scans then
    find no plateau, so a component where no replica's scan has one is too
    short. (Requiring every replica's plateau would refuse ~15 % of sixteen
    good AR(1) replicas, since the scan misses ~1 % of plateaus.)
    """
    status = np.full(tau.shape, RESOLVED, dtype="<U16")
    status[tau < 1.0] = BELOW_SPACING
    status[closed & (n < AUTOCORRELATION_MIN_LENGTH * tau)] = TOO_SHORT
    if plateau is not None:
        status[closed & ~plateau] = TOO_SHORT
    status[~closed] = WINDOW_OPEN
    return status


def _require_resolved(status: StrArray, tau: FloatArray, w: IntArray, n: int) -> None:
    """Raise for the first component whose window is open or series too short."""
    for k, label in enumerate(status):
        if label == WINDOW_OPEN:
            raise ValidationError(
                f"component {k}: the window does not close by lag {w[k]} = n // 2 "
                f"(tau({w[k]}) = {tau[k]:.4g} samples); the series is correlated "
                "over its whole length. Run longer or pass allow_unresolved=True"
            )
        if label == TOO_SHORT:
            raise ValidationError(
                f"component {k}: the series is too short for its correlation "
                f"({n} samples; {AUTOCORRELATION_MIN_LENGTH:g} tau_int = "
                f"{AUTOCORRELATION_MIN_LENGTH * tau[k]:.4g}, or no replica's block "
                "scan has a plateau); run longer or pass allow_unresolved=True"
            )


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
    z = np.copysign(np.inf, mean)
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
    value = taus.mean(axis=0)
    if replicas > 1:
        error = taus.std(axis=0, ddof=1) / np.sqrt(replicas)
    else:  # se^2 has relative error 2 / sqrt(2 (m - 1)) at m blocks
        error = value * np.sqrt(2.0 / (counts[0] - 1.0))
    return (value, error), plateaus.all(axis=0), plateaus.any(axis=0)
