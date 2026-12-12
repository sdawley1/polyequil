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

Sam Dawley
10/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import itertools
from collections.abc import Callable, Sequence
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import SMALL_K_FORM, SMALL_K_SCAN, SMALL_K_WEIGHTS
from polyequil.errors import ValidationError
from polyequil.observables.window import window_mean
from polyequil.results import ObservableResult, SeparableAxes
from polyequil.trajectory import WindowData

# ============================================================
# CONSTANTS
# ============================================================

PARAMETERS: tuple[str, str] = ("S0", "a")
K_FIT_RELATIVE_SLACK: float = 1e-12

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
