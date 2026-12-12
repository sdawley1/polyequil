"""
Small-k limit of a shell-averaged structure factor: S(k) = S0 + a k^2.

S(0) itself is zero at fixed N, so the density channel needs S0 from the
k -> 0 limit (``docs/design.md`` section 3, item 1). The fit is weighted least
squares with weights fixed by geometry (shell mode counts), which makes S0 a
linear function of S(k). Fitting each replica and averaging across replicas
therefore gives the same mean as fitting the ensemble mean, and the
across-replica standard error of S0 is honest: it carries the shell-to-shell
covariance and the fit error without any further modelling. The same fit
applied to S_Q(k > 0) cross-checks the direct S_Q(0).

How S0 depends on k_fit is measured by :func:`small_k_scan` (S0 and a at
several k_fit from one evaluation, ``conventions.SMALL_K_SCAN``) and
:func:`small_k_sensitivity` (the paired shift of each replica's S0 from the
smallest k_fit, ``conventions.SMALL_K_SENSITIVITY``).

Sam Dawley
10/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil._arrays import frozen_array
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import (
    SMALL_K_FORM,
    SMALL_K_SCAN,
    SMALL_K_SENSITIVITY,
    SMALL_K_WEIGHTS,
)
from polyequil.ensemble import TimeResolvedResult
from polyequil.errors import ValidationError
from polyequil.indices import Estimate, paired_estimate
from polyequil.observables.window import window_mean
from polyequil.power_analysis.estimate import critical_value
from polyequil.reciprocal import K_MAX_RELATIVE_SLACK
from polyequil.results import ObservableResult, SeparableAxes
from polyequil.trajectory import WindowData

# ============================================================
# CONSTANTS
# ============================================================

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

PARAMETERS: tuple[str, str] = ("S0", "a")
# The shells reciprocal_shells keeps at k_max = k_fit (D-202).
K_FIT_RELATIVE_SLACK: float = K_MAX_RELATIVE_SLACK

# ============================================================
# TYPES
# ============================================================


@dataclass(frozen=True, slots=True, eq=False)
class SmallKSensitivity:
    """How S0 moves with k_fit, returned by :func:`small_k_sensitivity`.

    ``T`` is the number of time slices and ``K`` of k_fit. Arrays are stored
    as read-only copies; results compare equal field by field (NaN equal to
    NaN).

    Parameters
    ----------
    k_fit : ArrayLike
        The k_fit of the scan, (K,), in 1/sigma.
    s0 : Estimate
        S0 at each k_fit, (T, K): the mean over replicas and its standard
        error ``std(ddof=1) / sqrt M``.
    shift : Estimate
        (T, K): the mean over replicas of ``S0_i(k_fit) - S0_i(k_ref)`` and
        its paired standard error (``conventions.SMALL_K_SENSITIVITY``);
        exactly (0, 0) at the reference.
    significant : ArrayLike
        Bool (T, K): where ``abs(shift)`` exceeds ``critical_value`` times its
        error. A shift that grows with k_fit beyond its paired errors is a
        term beyond k^2. An unflagged k_fit is not shown to be unbiased: the
        test detects only shifts above :attr:`detectable_shift`. Each flag is
        one test at ``DETECTION_Z``, not corrected for the (K - 1) T
        comparisons; the shifts share k_ref, so they are positively correlated
        and equal signs across k_fit are expected by chance.
    spread : ArrayLike
        (T,): max - min over k_fit of the mean S0. Descriptive only: a range
        over correlated fits grows with noise and has no error bar; judge each
        k_fit by ``shift``.
    reference : int
        Index of k_ref in ``k_fit``.
    replica_count : int
        M, at least 2.
    critical_value : float
        t_c, the two-sided t_(M-1) quantile at ``DETECTION_Z``.
    convention : str
        ``conventions.SMALL_K_SENSITIVITY``.

    Raises
    ------
    ValidationError
        If a field has the wrong type or shape, ``reference`` is not in
        [0, K), ``replica_count`` is below 2, ``critical_value`` is not
        positive and finite, or ``convention`` is empty.

    Examples
    --------
    Built by :func:`small_k_sensitivity`; by hand, one slice and two k_fit:

    >>> from polyequil.indices import Estimate
    >>> from polyequil.observables.extrapolation import SmallKSensitivity
    >>> result = SmallKSensitivity(
    ...     k_fit=[0.7, 1.0],
    ...     s0=Estimate([[2.0, 2.5]], [[0.5, 0.5]]),
    ...     shift=Estimate([[0.0, 0.5]], [[0.0, 0.1]]),
    ...     significant=[[False, True]],
    ...     spread=[0.5],
    ...     reference=0,
    ...     replica_count=16,
    ...     critical_value=3.586,
    ...     convention="by hand",
    ... )
    >>> result.significant.tolist()
    [[False, True]]
    """

    k_fit: FloatArray
    s0: Estimate
    shift: Estimate
    significant: BoolArray
    spread: FloatArray
    reference: int
    replica_count: int
    critical_value: float
    convention: str

    def __post_init__(self) -> None:
        k_fit = frozen_array(self.k_fit, name="k_fit", dtype=np.float64, shape=(None,))
        object.__setattr__(self, "k_fit", k_fit)
        for name in ("s0", "shift"):
            estimate = getattr(self, name)
            if not isinstance(estimate, Estimate) or estimate.value.ndim != 2:
                raise ValidationError(
                    f"{name} must be a 2-D Estimate, got {estimate!r}"
                )
        shape = self.s0.value.shape
        if shape[1] != k_fit.size or self.shift.value.shape != shape:
            raise ValidationError(
                f"s0 {shape} and shift {self.shift.value.shape} must both be "
                f"(T, {k_fit.size})"
            )
        for name, dtype, wanted in (
            ("significant", np.bool_, shape),
            ("spread", np.float64, shape[:1]),
        ):
            array = frozen_array(
                getattr(self, name), name=name, dtype=dtype, shape=wanted
            )
            object.__setattr__(self, name, array)
        _check_sensitivity_scalars(
            self.reference, k_fit.size, self.replica_count, self.critical_value
        )
        if not isinstance(self.convention, str) or not self.convention:
            raise ValidationError(
                f"convention must be a non-empty str, got {self.convention!r}"
            )

    @property
    def detectable_shift(self) -> FloatArray:
        """Return the smallest shift the rule flags, (T, K).

        ``critical_value * shift.error``: compare it with ``s0.error`` before
        widening the fit, since a bias of S0 below it goes unflagged.
        """
        return np.asarray(self.critical_value * self.shift.error, dtype=np.float64)

    def __eq__(self, other: object) -> bool:
        """Return whether every field is equal, NaN matching NaN."""
        if not isinstance(other, SmallKSensitivity):
            return NotImplemented
        return bool(
            np.array_equal(self.k_fit, other.k_fit)
            and self.s0 == other.s0
            and self.shift == other.shift
            and np.array_equal(self.significant, other.significant)
            and np.array_equal(self.spread, other.spread, equal_nan=True)
            and (self.reference, self.replica_count, self.convention)
            == (other.reference, other.replica_count, other.convention)
            and self.critical_value == other.critical_value
        )

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild through the constructor so arrays come back read-only."""
        return (type(self), tuple(getattr(self, name) for name in _SENSITIVITY_FIELDS))


_SENSITIVITY_FIELDS: tuple[str, ...] = (
    "k_fit",
    "s0",
    "shift",
    "significant",
    "spread",
    "reference",
    "replica_count",
    "critical_value",
    "convention",
)

# ============================================================
# PUBLIC API
# ============================================================


def fit_small_k(
    k: ArrayLike, values: ArrayLike, counts: ArrayLike, *, k_fit: float
) -> NDArray[np.float64]:
    """Return ``[S0, a]`` from a weighted fit of ``S0 + a k^2`` over 0 < k <= k_fit.

    Parameters
    ----------
    k : ArrayLike
        (S,) shell wavenumbers.
    values : ArrayLike
        (S,) shell values.
    counts : ArrayLike
        (S,) half-space mode counts per shell, used as weights.
    k_fit : float
        Largest wavenumber in the fit, in 1/sigma.

    Returns
    -------
    NDArray[np.float64]
        Intercept and curvature.

    Raises
    ------
    ValidationError
        If the shapes differ, ``k_fit`` is not positive and finite, fewer than
        two shells lie in the fit range, or a shell count in the fit range is
        not positive.

    Examples
    --------
    Noiseless shells of ``S(k) = 2 + 0.3 k^2`` are fitted exactly; the shell
    beyond ``k_fit`` is ignored:

    >>> import numpy as np
    >>> from polyequil.observables.extrapolation import fit_small_k
    >>> k = np.array([0.5, 1.0, 1.5, 3.0])
    >>> values = 2.0 + 0.3 * k**2
    >>> values[-1] = 99.0
    >>> s0, a = fit_small_k(k, values, [3, 6, 4, 12], k_fit=1.5)
    >>> round(float(s0), 12), round(float(a), 12)
    (2.0, 0.3)
    """
    k_array = np.asarray(k, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    w = np.asarray(counts, dtype=np.float64)
    if k_array.ndim != 1 or y.shape != k_array.shape or w.shape != k_array.shape:
        raise ValidationError(
            f"k, values, and counts need one equal 1-D shape, got "
            f"{k_array.shape}, {y.shape}, {w.shape}"
        )
    inside = _fit_mask(k_array, k_fit)
    if np.any(w[inside] <= 0):
        raise ValidationError("shell counts in the fit range must be positive")
    root_w = np.sqrt(w[inside])
    design = np.stack([np.ones(inside.sum()), k_array[inside] ** 2], axis=1)
    solution, *_ = np.linalg.lstsq(design * root_w[:, None], y[inside] * root_w)
    assert solution.shape == (2,), "two fit parameters"
    fitted: NDArray[np.float64] = solution
    return fitted


def small_k_limit(
    item: ChainConfiguration | WindowData,
    *,
    frame_observable: Callable[..., ObservableResult],
    k_fit: float,
    threads: int = 1,
    **parameters: Any,
) -> ObservableResult:
    """Return ``[S0, a]`` for one frame or one window of one replica.

    The observable (e.g. ``structure_factor``) is evaluated with
    ``k_max = k_fit``; for a window it is first averaged over the frames.
    Evaluate over replicas with ``TrajectoryEnsemble.evaluate`` or
    ``evaluate_windows`` to get S0 with its standard error.

    Parameters
    ----------
    item : ChainConfiguration | WindowData
        One frame, or one replica's window.
    frame_observable : Callable[..., ObservableResult]
        Shell-averaged observable with a single ``k`` axis and
        ``auxiliary["shell_counts"]``.
    k_fit : float
        Largest wavenumber in the fit (the q_max of the design doc).
    threads : int
        Passed through to the observable.
    **parameters : Any
        Passed through to the observable (not ``k_max``).

    Returns
    -------
    ObservableResult
        Values (2,) on axis ``parameter`` = (S0, a); the convention records
        the form, weights, k_fit, the fitted shells, and the source convention.

    Raises
    ------
    ValidationError
        If ``k_max`` is passed, ``k_fit`` is not positive and finite, ``item``
        is neither a ``ChainConfiguration`` nor a ``WindowData``, the
        observable's result lacks a single ``k`` axis or
        ``auxiliary["shell_counts"]``, fewer than two shells lie in
        0 < k <= k_fit, or (for a window) :func:`window_mean` rejects the
        frames. Errors raised by ``frame_observable`` propagate unchanged.

    Examples
    --------
    A perfect lattice has no long-wavelength density fluctuations, so the
    structure factor vanishes on every shell below its first Bragg peak and
    S0 = 0. Here eight single-bead chains sit on a cubic lattice of spacing 2
    in a box of side 4, and three shells lie below ``k_fit``:

    >>> import itertools
    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.observables.extrapolation import small_k_limit
    >>> from polyequil.observables.structure import structure_factor
    >>> from polyequil.topology import linear_chains
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 4.0))
    >>> lattice = np.array(list(itertools.product([0.0, 2.0], repeat=3)))
    >>> images = np.zeros((8, 3), dtype=np.int32)
    >>> topology = linear_chains([1] * 8)
    >>> config = ChainConfiguration(box, lattice, images, topology, 0, 0.0)
    >>> result = small_k_limit(config, frame_observable=structure_factor, k_fit=3.0)
    >>> result.convention["fit_shells"].round(4).tolist()
    [1.5708, 2.2214, 2.7207]
    >>> bool(np.allclose(result.values, [0.0, 0.0], atol=1e-12))  # [S0, a]
    True
    """
    source = _source(item, frame_observable, k_fit, threads, parameters)
    k, counts = _shells_of(source)
    inside = _fit_mask(k, k_fit)
    return ObservableResult(
        values=fit_small_k(k, source.values, counts, k_fit=k_fit),
        coordinates=SeparableAxes((("parameter", np.arange(2.0)),)),
        convention={
            "quantity": "small-k limit",
            "parameters": PARAMETERS,
            "form": SMALL_K_FORM,
            "weights": SMALL_K_WEIGHTS,
            "k_fit": float(k_fit),
            "fit_shells": k[inside],
            "fit_counts": counts[inside],
            "source": source.convention,
        },
    )


def small_k_scan(
    item: ChainConfiguration | WindowData,
    *,
    frame_observable: Callable[..., ObservableResult],
    k_fits: Sequence[float],
    threads: int = 1,
    **parameters: Any,
) -> ObservableResult:
    """Return ``[S0, a]`` at each of several k_fit, for one frame or window.

    The observable is evaluated once, with ``k_max`` the largest k_fit (for a
    window, averaged over the frames first), and :func:`fit_small_k` is
    applied to the shells up to each k_fit. The fit is linear in S(k), so row
    i equals :func:`small_k_limit` at ``k_fits[i]`` to round-off
    (``conventions.SMALL_K_SCAN``). Evaluate it over replicas with
    ``retain_samples=True`` and pass the result to
    :func:`small_k_sensitivity`.

    Parameters
    ----------
    item : ChainConfiguration | WindowData
        One frame, or one replica's window.
    frame_observable : Callable[..., ObservableResult]
        Shell-averaged observable with a single ``k`` axis and
        ``auxiliary["shell_counts"]``.
    k_fits : Sequence[float]
        At least two k_fit in 1/sigma, strictly increasing, each adding at
        least one shell to the one before it.
    threads : int
        Passed through to the observable.
    **parameters : Any
        Passed through to the observable (not ``k_max`` or ``k_fit``).

    Returns
    -------
    ObservableResult
        Values (K, 2) on axes ``k_fit`` (the k_fits) and ``parameter``
        (S0, a); the convention records the form, weights, the shells in each
        fit (``fit_shell_counts``), and the source convention.

    Raises
    ------
    ValidationError
        If ``k_fit`` or ``k_max`` is passed; ``k_fits`` is not a 1-D
        sequence of at least two numbers, an entry is not positive and
        finite (a bool is refused), or they are not strictly increasing;
        fewer than two shells lie in 0 < k <= the smallest k_fit; two
        consecutive k_fit select the same shells; ``item`` is neither a
        ``ChainConfiguration`` nor a ``WindowData``; the observable's result
        lacks a single ``k`` axis or ``auxiliary["shell_counts"]``, or a
        shell count is not positive; or (for a window) :func:`window_mean`
        rejects the frames. Errors raised by ``frame_observable`` propagate
        unchanged.

    Examples
    --------
    The lattice of :func:`small_k_limit` has S = 0 on its first three shells
    (1.5708, 2.2214 and 2.7207), so both fits give S0 = 0:

    >>> import itertools
    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.observables.extrapolation import small_k_scan
    >>> from polyequil.observables.structure import structure_factor
    >>> from polyequil.topology import linear_chains
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 4.0))
    >>> lattice = np.array(list(itertools.product([0.0, 2.0], repeat=3)))
    >>> images = np.zeros((8, 3), dtype=np.int32)
    >>> topology = linear_chains([1] * 8)
    >>> config = ChainConfiguration(box, lattice, images, topology, 0, 0.0)
    >>> result = small_k_scan(
    ...     config, frame_observable=structure_factor, k_fits=[2.3, 3.0]
    ... )
    >>> result.convention["fit_shell_counts"].tolist()
    [2, 3]
    >>> bool(np.allclose(result.values, 0.0, atol=1e-12))  # rows [S0, a]
    True
    """
    if "k_fit" in parameters:
        raise ValidationError("pass k_fits, not k_fit")
    fits = _checked_k_fits(k_fits)
    source = _source(item, frame_observable, fits[-1], threads, parameters)
    k, counts = _shells_of(source)
    shell_counts = np.array([_fit_mask(k, k_fit).sum() for k_fit in fits], np.int64)
    for i in range(1, len(fits)):
        if shell_counts[i] == shell_counts[i - 1]:
            raise ValidationError(
                f"k_fit {fits[i - 1]} and {fits[i]} select the same "
                f"{shell_counts[i]} shells, so their fits are identical; drop one"
            )
    rows = np.empty((len(fits), 2))
    for i, k_fit in enumerate(fits):
        rows[i] = fit_small_k(k, source.values, counts, k_fit=k_fit)
    assert np.all(np.diff(shell_counts) > 0), "each k_fit adds a shell"
    return ObservableResult(
        values=rows,
        coordinates=SeparableAxes(
            (("k_fit", np.array(fits)), ("parameter", np.arange(2.0)))
        ),
        convention={
            "quantity": "small-k limit scan",
            "parameters": PARAMETERS,
            "form": SMALL_K_FORM,
            "weights": SMALL_K_WEIGHTS,
            "scan": SMALL_K_SCAN,
            "fit_shell_counts": shell_counts,
            "source": source.convention,
        },
    )


def small_k_sensitivity(
    result: TimeResolvedResult, *, reference: int = 0
) -> SmallKSensitivity:
    """Return how S0 moves with k_fit, judged by paired per-replica shifts.

    The fits of one replica share its shells, so S0 at two k_fit are strongly
    correlated and their difference is far better determined than either. If
    S0 + a k^2 holds over the range every fit is unbiased and the shifts are
    zero within their paired errors; a k^4 term shows as a shift that grows
    with k_fit (``conventions.SMALL_K_SENSITIVITY``). The default reference is
    the smallest k_fit: fewest shells, so the noisiest fit but the least
    biased.

    The reported sensitivity is the shift with its error. A flag is a strict
    detection rule, so its absence does not license a larger k_fit: the rule
    detects only shifts above ``detectable_shift`` (``critical_value`` times
    the paired error, which the noisy reference dominates), and an S0 several
    of its own standard errors off can go unflagged; compare
    ``detectable_shift`` with ``s0.error``. The shift is relative to k_ref,
    itself slightly biased, not to the true S0. Each flag is one test per
    k_fit and time slice, not corrected for the (K - 1) T comparisons; the
    shifts share k_ref and are positively correlated, so equal signs across
    k_fit are expected by chance, and with one frame per replica false flags
    lean negative, the sign a positive k^4 term gives.

    Parameters
    ----------
    result : TimeResolvedResult
        :func:`small_k_scan` over replicas with ``retain_samples=True``
        (``TrajectoryEnsemble.evaluate`` or ``evaluate_windows``): samples
        (T, M, K, 2) on axes ``k_fit`` and ``parameter``.
    reference : int, optional
        Index of k_ref among the k_fit; default 0, the smallest.

    Returns
    -------
    SmallKSensitivity
        S0 with its across-replica error, the paired shift from k_ref with
        its error, where the shift is significant at ``DETECTION_Z``, and the
        descriptive spread, per time slice and k_fit.

    Raises
    ------
    ValidationError
        If ``result`` is not a ``TimeResolvedResult``, has no samples, is
        not on axes ``("k_fit", "parameter")`` with two parameters, has fewer
        than two replicas or a non-finite sample, or ``reference`` is not an
        int (a bool is refused) in [0, K).

    Examples
    --------
    Three replicas whose S0 rises by exactly 0.5 from the first k_fit to the
    second: a shift with zero paired error, so it is significant:

    >>> import numpy as np
    >>> from polyequil.ensemble import TimeResolvedResult
    >>> from polyequil.observables.extrapolation import small_k_sensitivity
    >>> from polyequil.results import SeparableAxes
    >>> s0 = np.array([[[1.0, 1.5], [2.0, 2.5], [3.0, 3.5]]])  # (T, M, K)
    >>> samples = np.stack([s0, np.ones_like(s0)], axis=-1)
    >>> axes = SeparableAxes((("k_fit", [0.7, 1.0]), ("parameter", [0.0, 1.0])))
    >>> sd = samples.std(axis=1, ddof=1)
    >>> result = TimeResolvedResult(
    ...     "frame", [0.0], samples.mean(1), sd, sd / 3**0.5, 3, axes, {}, samples
    ... )
    >>> got = small_k_sensitivity(result)
    >>> got.shift.value.tolist(), got.significant.tolist()
    ([[0.0, 0.5]], [[False, True]])
    """
    s0, k_fit = _scan_samples(result)
    count = k_fit.size
    _check_reference(reference, count)
    m = s0.shape[1]
    s0_estimate = Estimate(s0.mean(axis=1), s0.std(axis=1, ddof=1) / math.sqrt(m))
    shift = paired_estimate(s0, np.repeat(s0[:, :, [reference]], count, axis=2))
    t_c = critical_value(m)
    significant = np.asarray(np.abs(shift.value) > t_c * shift.error, dtype=np.bool_)
    assert not significant[:, reference].any(), "the reference never moves"
    spread = np.asarray(s0_estimate.value.max(axis=1) - s0_estimate.value.min(axis=1))
    return SmallKSensitivity(
        k_fit=k_fit,
        s0=s0_estimate,
        shift=shift,
        significant=significant,
        spread=spread,
        reference=int(reference),
        replica_count=m,
        critical_value=t_c,
        convention=SMALL_K_SENSITIVITY,
    )


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _fit_mask(
    k: NDArray[np.float64], k_fit: float, *, require_two: bool = True
) -> NDArray[np.bool_]:
    """Return the shells with 0 < k <= k_fit; validate k_fit and the count."""
    # D-200: NumPy scalars (from an array of k_fit) are real numbers too.
    valid = isinstance(k_fit, (int, float, np.integer, np.floating)) and not (
        isinstance(k_fit, (bool, np.bool_))
    )
    if not valid or not np.isfinite(k_fit) or k_fit <= 0:
        raise ValidationError(f"k_fit must be positive and finite, got {k_fit!r}")
    inside: NDArray[np.bool_] = (k > 0.0) & (k <= k_fit * (1.0 + K_FIT_RELATIVE_SLACK))
    if require_two and inside.sum() < 2:
        raise ValidationError(
            f"fewer than two shells with 0 < k <= {k_fit}; raise k_fit"
        )
    return inside


def _shells_of(
    source: ObservableResult,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the k axis and shell counts of a shell-averaged result."""
    axes = source.coordinates
    if not isinstance(axes, SeparableAxes) or axes.names() != ("k",):
        raise ValidationError("the observable must return values on a single k axis")
    if "shell_counts" not in source.auxiliary:
        raise ValidationError("the observable must report auxiliary['shell_counts']")
    counts = np.asarray(source.auxiliary["shell_counts"], dtype=np.float64)
    return axes.axes[0][1], counts


def _source(
    item: ChainConfiguration | WindowData,
    frame_observable: Callable[..., ObservableResult],
    k_max: float,
    threads: int,
    parameters: dict[str, Any],
) -> ObservableResult:
    """Return the observable on one frame, or averaged over one window."""
    if "k_max" in parameters:
        raise ValidationError("k_max is set to k_fit; do not pass it")
    _fit_mask(np.zeros(1), k_max, require_two=False)
    k_max = float(k_max)  # D-200: the observable sees the float, whatever came in
    if isinstance(item, WindowData):
        return window_mean(
            item,
            frame_observable=frame_observable,
            threads=threads,
            k_max=k_max,
            **parameters,
        )
    if isinstance(item, ChainConfiguration):
        return frame_observable(item, threads=threads, k_max=k_max, **parameters)
    raise ValidationError(f"cannot fit a {type(item).__name__}")


def _checked_k_fits(k_fits: Sequence[float]) -> list[float]:
    """Return the k_fits as floats; refuse fewer than two, bad or unordered."""
    if isinstance(k_fits, str | bytes) or np.ndim(k_fits) != 1:
        raise ValidationError(
            f"k_fits must be a 1-D sequence of numbers, got {k_fits!r}"
        )
    entries = list(k_fits)
    if len(entries) < 2:
        raise ValidationError(f"k_fits needs at least two entries, got {entries!r}")
    for k_fit in entries:
        _fit_mask(np.zeros(1), k_fit, require_two=False)
    fits = [float(k_fit) for k_fit in entries]
    for before, after in itertools.pairwise(fits):
        if not after > before:
            raise ValidationError(
                f"k_fits must be strictly increasing, got {before} then {after}"
            )
    return fits


def _scan_samples(
    result: TimeResolvedResult,
) -> tuple[FloatArray, FloatArray]:
    """Return the S0 samples (T, M, K) and the k_fit of a scan result."""
    if not isinstance(result, TimeResolvedResult):
        raise ValidationError(
            f"result must be a TimeResolvedResult, got {type(result).__name__}"
        )
    if result.samples is None:
        raise ValidationError(
            "result has no samples; evaluate with retain_samples=True"
        )
    axes = result.coordinates
    names = axes.names() if isinstance(axes, SeparableAxes) else None
    if (
        not isinstance(axes, SeparableAxes)
        or names != ("k_fit", "parameter")
        or axes.axes[1][1].size != 2
    ):
        raise ValidationError(
            f"result must be a small_k_scan on axes ('k_fit', 'parameter') with "
            f"two parameters, got axes {names}"
        )
    if result.replica_count < 2:
        raise ValidationError(
            f"the sensitivity needs at least two replicas, got {result.replica_count}"
        )
    samples = np.asarray(result.samples, dtype=np.float64)
    bad = ~np.isfinite(samples)
    if bad.any():
        where = np.argwhere(bad)[0].tolist()
        raise ValidationError(
            f"result samples must be finite, got {samples[tuple(where)]} at "
            f"(time, replica, k_fit, parameter) index {where}"
        )
    s0: FloatArray = samples[..., 0]
    return s0, np.asarray(axes.axes[0][1], dtype=np.float64)


def _check_sensitivity_scalars(
    reference: int, count: int, replica_count: int, t_c: float
) -> None:
    """Refuse a bad reference, replica count, or critical value."""
    _check_reference(reference, count)
    if isinstance(replica_count, bool) or not isinstance(replica_count, int):
        raise ValidationError(f"replica_count must be an int, got {replica_count!r}")
    if replica_count < 2:
        raise ValidationError(f"replica_count must be at least 2, got {replica_count}")
    if not isinstance(t_c, float) or not math.isfinite(t_c) or t_c <= 0:
        raise ValidationError(
            f"critical_value must be positive and finite, got {t_c!r}"
        )


def _check_reference(reference: int, count: int) -> None:
    """Refuse a reference that is not an int in [0, count)."""
    if isinstance(reference, bool) or not isinstance(reference, int | np.integer):
        raise ValidationError(f"reference must be an int, got {reference!r}")
    if not 0 <= reference < count:
        raise ValidationError(f"reference {reference} is not in [0, {count})")
