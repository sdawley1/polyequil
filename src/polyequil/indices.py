"""
Equilibrium indices from the fluctuation and response sides of each relation.

``X_rho = S0 / (rho T kappa_T) - 1`` (Hopkins, Stillinger, and Torquato 2012)
and ``X_Q = S_Q(0) / (T chi) - 1`` (``docs/design.md`` section 1), with
k_B = 1 in LJ units. Both vanish in equilibrium. The fluctuation side comes
from :class:`~polyequil.ensemble.TrajectoryEnsemble` (via
:func:`estimate_from`); kappa_T and chi come from separate response runs and
are supplied as measured inputs. Errors are propagated to first order,
treating the two sides as independent.

The module also holds the normalized MSID and its worm-like-chain reference
(``conventions.MSID_NORMALIZATION``, ``conventions.WLC_NORMALIZED_MSID``),
which, like the indices, act on results rather than on frames, and
:func:`detection_threshold`, the smallest artifact amplitude lambda* at which a
diagnostic departs from its equilibrium reference (``docs/design.md``
section 2; ``conventions.DETECTION_THRESHOLD``).

Sam Dawley
10/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil.conventions import DETECTION_Z
from polyequil.ensemble import TimeResolvedResult
from polyequil.errors import ValidationError

# ============================================================
# CONSTANTS
# ============================================================

# Below this x the WLC reference uses its Taylor series: 1 + expm1(-2x) / (2x)
# loses relative accuracy as eps / x, while the 4-term series' truncation is
# under 1e-13 relative here (the next term is 2 x^5 / 45).
WLC_SERIES_BELOW: float = 1e-3

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True, eq=False)
class Estimate:
    """A value and its standard error; arrays broadcast (e.g. over time).

    The input and output type of the equilibrium indices. Both arrays are
    stored as read-only float64.

    Parameters
    ----------
    value : ArrayLike
        The estimate, a scalar or an array (e.g. one entry per time slice).
    error : ArrayLike
        Its standard error; broadcastable against ``value``, finite, and
        non-negative.

    Raises
    ------
    ValidationError
        If ``value`` and ``error`` do not broadcast, or any error is negative
        or not finite.

    Examples
    --------
    >>> from polyequil.indices import Estimate
    >>> s0 = Estimate([0.30, 0.26], 0.01)
    >>> s0.value.tolist(), float(s0.error)
    ([0.3, 0.26], 0.01)
    >>> Estimate(0.30, -0.01)
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: an error must be finite and non-negative
    """

    value: FloatArray
    error: FloatArray

    def __post_init__(self) -> None:
        value = np.array(self.value, dtype=np.float64)
        error = np.array(self.error, dtype=np.float64)
        try:
            np.broadcast_shapes(value.shape, error.shape)
        except ValueError as exc:
            raise ValidationError(
                f"value {value.shape} and error {error.shape} do not broadcast"
            ) from exc
        if not np.all(np.isfinite(error)) or np.any(error < 0.0):
            raise ValidationError("an error must be finite and non-negative")
        for name, array in (("value", value), ("error", error)):
            array.setflags(write=False)
            object.__setattr__(self, name, array)


@dataclass(frozen=True, slots=True, eq=False)
class Detection:
    """The scores and threshold amplitude returned by :func:`detection_threshold`.

    All arrays are read-only. ``L`` is the number of amplitudes and ``S`` the
    shape of one diagnostic (e.g. one entry per time slice).

    Attributes
    ----------
    amplitudes : FloatArray
        Artifact amplitudes, shape (L,), ascending; ``amplitudes[0] == 0`` is
        the control.
    z : FloatArray
        Score of each level against the reference, shape ``(L, *S)``
        (``conventions.DETECTION_SCORE``).
    detected : BoolArray
        ``z > z_threshold``, shape ``(L, *S)``.
    lambda_star : FloatArray
        Shape S. A tested amplitude, or ``inf`` where the largest amplitude
        is not detected, or NaN where the control is detected (lambda* is
        undefined there) (``conventions.DETECTION_THRESHOLD``).
    false_positive : BoolArray
        ``detected[0]``: the control departs from the reference, shape S.
    z_threshold : float
        The number of standard errors that counts as a detection.
    """

    amplitudes: FloatArray
    z: FloatArray
    detected: BoolArray
    lambda_star: FloatArray
    false_positive: BoolArray
    z_threshold: float

    def __post_init__(self) -> None:
        for name in ("amplitudes", "z", "detected", "lambda_star", "false_positive"):
            getattr(self, name).setflags(write=False)


# ============================================================
# PUBLIC API
# ============================================================


def estimate_from(
    result: TimeResolvedResult, component: tuple[int, ...] = ()
) -> Estimate:
    """Return the mean and standard error of one value component at every slice.

    For a :func:`~polyequil.observables.extrapolation.small_k_limit` result,
    ``component=(0,)`` is S0; for an orientational structure factor,
    ``component=(0,)`` is S_Q(0).

    Parameters
    ----------
    result : TimeResolvedResult
        An ensemble result with at least two replicas.
    component : tuple[int, ...], optional
        Index into one value, i.e. into ``mean[t]``; ``()`` (the default)
        takes the whole value.

    Returns
    -------
    Estimate
        ``mean[:, *component]`` and ``standard_error[:, *component]``, one
        entry per time slice.

    Raises
    ------
    ValidationError
        If the result has a single replica (no standard error).

    Examples
    --------
    S0 at two times from a ``small_k_limit`` evaluation over four replicas
    (values ``[S0, a]`` per time slice):

    >>> import numpy as np
    >>> from polyequil.ensemble import TimeResolvedResult
    >>> from polyequil.indices import estimate_from
    >>> from polyequil.results import SeparableAxes
    >>> result = TimeResolvedResult(
    ...     kind="frame",
    ...     times=np.array([0.0, 100.0]),
    ...     mean=np.array([[0.30, 1.2], [0.26, 1.1]]),
    ...     standard_deviation=np.array([[0.04, 0.2], [0.02, 0.2]]),
    ...     standard_error=np.array([[0.02, 0.1], [0.01, 0.1]]),
    ...     replica_count=4,
    ...     coordinates=SeparableAxes((("parameter", np.arange(2.0)),)),
    ...     metadata={},
    ... )
    >>> s0 = estimate_from(result, component=(0,))
    >>> s0.value.tolist(), s0.error.tolist()
    ([0.3, 0.26], [0.02, 0.01])
    """
    if result.standard_error is None:
        raise ValidationError("a single-replica result has no standard error")
    index: tuple[Any, ...] = (slice(None), *component)
    return Estimate(result.mean[index], result.standard_error[index])


def density_index(
    s0: Estimate, *, density: float, temperature: float, kappa_t: Estimate
) -> Estimate:
    """Return ``X_rho = S0 / (rho T kappa_T) - 1`` with its propagated error.

    Parameters
    ----------
    s0 : Estimate
        Small-k limit of the monomer structure factor.
    density : float
        Monomer number density, sigma^-3 (exact; set by the simulation).
    temperature : float
        Temperature, epsilon / k_B (exact; set by the thermostat).
    kappa_t : Estimate
        Isothermal compressibility from the response measurement.

    Returns
    -------
    Estimate
        The index; zero in equilibrium.

    Raises
    ------
    ValidationError
        If ``density`` or ``temperature`` is not positive and finite, or any
        value of ``kappa_t`` is not positive and finite.

    Examples
    --------
    S0 = 0.26 +/- 0.01 against rho T kappa_T = 0.85 x 1.0 x (0.30 +/- 0.006)
    gives an index consistent with zero, as expected in equilibrium:

    >>> from polyequil.indices import Estimate, density_index
    >>> index = density_index(
    ...     Estimate(0.26, 0.01),
    ...     density=0.85,
    ...     temperature=1.0,
    ...     kappa_t=Estimate(0.30, 0.006),
    ... )
    >>> print(f"{float(index.value):.3f} +/- {float(index.error):.3f}")
    0.020 +/- 0.044
    """
    scale = _positive(density, "density") * _positive(temperature, "temperature")
    return _ratio_index(s0, scale, kappa_t, "kappa_t")


def orientational_index(
    sq0: Estimate, *, temperature: float, chi: Estimate
) -> Estimate:
    """Return ``X_Q = S_Q(0) / (T chi) - 1`` with its propagated error.

    The orientational counterpart of :func:`density_index`: in equilibrium
    the fluctuation-response relation gives ``S_Q(0) = T chi``, so the index
    is zero.

    Parameters
    ----------
    sq0 : Estimate
        The direct k = 0 value of the orientational structure factor (or, as
        a cross-check, its small-k extrapolation).
    temperature : float
        Temperature, epsilon / k_B (exact; set by the thermostat).
    chi : Estimate
        Per-segment susceptibility d<P2>/dh from the aligning-field response.

    Returns
    -------
    Estimate
        The index with first-order propagated error; zero in equilibrium.

    Raises
    ------
    ValidationError
        If ``temperature`` is not a positive, finite number, or any value of
        ``chi`` is not positive and finite.

    Examples
    --------
    S_Q(0) = 0.5 +/- 0.02 against T chi = 1.0 x (0.5 +/- 0.01):

    >>> from polyequil.indices import Estimate, orientational_index
    >>> index = orientational_index(
    ...     Estimate(0.5, 0.02), temperature=1.0, chi=Estimate(0.5, 0.01)
    ... )
    >>> print(f"{float(index.value):.3f} +/- {float(index.error):.3f}")
    0.000 +/- 0.045
    """
    return _ratio_index(sq0, _positive(temperature, "temperature"), chi, "chi")


def normalized_msid(
    r2: ArrayLike,
    separations: ArrayLike,
    *,
    contour_per_bond: float,
    kuhn_length: float,
) -> tuple[FloatArray, FloatArray]:
    """Return the MSID as contour distance and normalized value, both in Kuhn units.

    ``x = n l / l_K`` and ``y = <R^2(n)> / (n l l_K)``
    (``conventions.MSID_NORMALIZATION``), the axes of Metcalfe, Szukalo, and
    Webb, J. Chem. Theory Comput. 2026, 22, 441, Figs. 8-10. ``y`` plateaus
    at 1 when ``l l_K`` equals the large-``n`` limit of ``<R^2(n)> / n``;
    compare it with :func:`wlc_normalized_msid`.

    Parameters
    ----------
    r2 : ArrayLike
        ``<R^2(n)>`` with ``n`` along the last axis, shape (..., k): e.g. the
        ``values`` of :func:`~polyequil.observables.msid`, or the ``mean`` or
        ``standard_error`` of an ensemble result (errors scale by the same
        factor). Lengths in any unit, squared; NaN entries propagate.
    separations : ArrayLike
        Bond separations ``n``, shape (k,), in the order of ``r2``'s last axis
        (``msid``'s ``"n"`` axis); positive and finite, floats allowed, in
        any order, duplicates allowed.
    contour_per_bond : float
        Contour length per bond, ``l``: the bond length of a bead-spring
        chain, or ``l_K M_mon / M_K`` for one bead per monomer.
    kuhn_length : float
        Kuhn length ``l_K`` to compare against, in the unit of ``l``.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        ``x`` with shape (k,) and ``y`` with the shape of ``r2``.

    Raises
    ------
    ValidationError
        If ``contour_per_bond`` or ``kuhn_length`` is not a positive, finite
        real number; if ``separations`` is not a non-empty 1-D array of
        positive, finite real numbers; or if ``r2`` is missing, not real
        numbers, or its last axis does not match ``separations``.

    Examples
    --------
    Freely jointed chains of unit bonds (``<R^2(n)> = n``, ``l_K = l = 1``):

    >>> from polyequil.indices import normalized_msid
    >>> x, y = normalized_msid([1.0, 2.0, 4.0], [1, 2, 4],
    ...                        contour_per_bond=1.0, kuhn_length=1.0)
    >>> x.tolist(), y.tolist()
    ([1.0, 2.0, 4.0], [1.0, 1.0, 1.0])

    Polystyrene, one bead per monomer, in angstrom (Metcalfe et al. 2026,
    Table 2: ``l_K = 17.8``, ``M_K = 725.34``; ``M_mon = 104.15`` g/mol):

    >>> l_mon = 17.8 * 104.15 / 725.34
    >>> x, y = normalized_msid([300.0], [10], contour_per_bond=l_mon,
    ...                        kuhn_length=17.8)
    >>> round(float(x[0]), 4), round(float(y[0]), 4)
    (1.4359, 0.6594)
    """
    length = _positive(contour_per_bond, "contour_per_bond")
    kuhn = _positive(kuhn_length, "kuhn_length")
    n = _numeric(separations, "separations")
    if n.ndim != 1 or n.size == 0 or not np.all(np.isfinite(n)) or np.any(n <= 0):
        raise ValidationError(
            f"separations must be a non-empty 1-D array of positive, finite n "
            f"(duplicates allowed), got shape {n.shape}"
        )
    values = _numeric(r2, "r2")
    if values.ndim == 0 or values.shape[-1] != n.size:
        raise ValidationError(
            f"r2 has shape {values.shape}; its last axis must hold {n.size} values"
        )
    contour = n * length
    return contour / kuhn, values / (contour * kuhn)


def wlc_normalized_msid(x: ArrayLike) -> FloatArray:
    """Return the worm-like-chain normalized MSID at ``x`` = contour / Kuhn length.

    ``y = 1 - (1 - exp(-2x)) / (2x)`` (``conventions.WLC_NORMALIZED_MSID``):
    0 at ``x = 0``, about ``x`` for small ``x``, 1 as ``x -> inf``. Accurate
    to about 1e-13 relative for every ``x >= 0`` (a series below
    ``WLC_SERIES_BELOW``, where the closed form cancels).

    Parameters
    ----------
    x : ArrayLike
        Contour distance in Kuhn lengths, any shape; ``0`` and ``inf`` allowed.

    Returns
    -------
    FloatArray
        ``y`` with the shape of ``x`` (a 0-d array for a scalar).

    Raises
    ------
    ValidationError
        If any ``x`` is negative or NaN, or ``x`` is not real numbers.

    Examples
    --------
    >>> import numpy as np
    >>> from polyequil.indices import wlc_normalized_msid
    >>> [round(float(y), 4) for y in wlc_normalized_msid(np.array([0.1, 1.0, 10.0]))]
    [0.0937, 0.5677, 0.95]
    """
    contour = _numeric(x, "x")
    if np.any(np.isnan(contour)) or np.any(contour < 0.0):
        raise ValidationError(f"x must be non-negative and not NaN, got {x!r}")
    y = np.empty_like(contour)
    small = contour < WLC_SERIES_BELOW
    s = contour[small]
    y[small] = s * (1.0 + s * (-2.0 / 3.0 + s * (1.0 / 3.0 - s * 2.0 / 15.0)))
    large = contour[~small]
    y[~small] = 1.0 + np.expm1(-2.0 * large) / (2.0 * large)
    return y


def detection_threshold(
    diagnostics: Sequence[Estimate],
    amplitudes: ArrayLike,
    *,
    reference: Estimate,
    z: float = DETECTION_Z,
) -> Detection:
    """Return the smallest artifact amplitude lambda* that a diagnostic detects.

    Each diagnostic, measured on replicas prepared with artifact amplitude
    lambda, is scored against the equilibrium reference as
    ``|d - d_ref| / sqrt(se^2 + se_ref^2)`` (``conventions.DETECTION_SCORE``).
    lambda* is the smallest tested lambda > 0 from which every larger tested
    lambda scores above ``z``; tested levels only, without interpolation
    (``conventions.DETECTION_THRESHOLD``). The lambda = 0 control is
    required: where it scores above ``z`` (a false positive, at a rate of
    about 0.27 % for z = 3 in equilibrium), lambda* is NaN.

    Parameters
    ----------
    diagnostics : Sequence[Estimate]
        One diagnostic per amplitude (e.g. ``X_Q`` from
        :func:`orientational_index`), in the order of ``amplitudes``.
    amplitudes : ArrayLike
        Artifact amplitudes, 1-D, finite, non-negative and distinct, in any
        order; must contain 0 (the control) and a level above 0.
    reference : Estimate
        The diagnostic of the equilibrium reference, from replicas independent
        of those of ``diagnostics``; broadcastable against each of them.
    z : float, optional
        Standard errors that count as a detection (default
        ``conventions.DETECTION_Z`` = 3).

    Returns
    -------
    Detection
        Sorted amplitudes, scores, detections, lambda* (``inf`` where the
        largest amplitude is not detected, NaN where the control is) and the
        false positives.

    Raises
    ------
    ValidationError
        If ``amplitudes`` is not as described, its length differs from that
        of ``diagnostics``, the diagnostics and the reference do not
        broadcast, any combined standard error is zero, or ``z`` is not
        positive and finite.

    Examples
    --------
    An orientational index at four amplitudes, two time slices, against
    ``X_Q = 0 +/- 0.01``. In the second slice, lambda = 0.1 departs but 0.2
    does not, so lambda* is the start of the detected tail, 0.4:

    >>> from polyequil.indices import Estimate, detection_threshold
    >>> result = detection_threshold(
    ...     [Estimate([0.00, 0.01], 0.02), Estimate([0.03, 0.08], 0.02),
    ...      Estimate([0.09, 0.05], 0.02), Estimate([0.20, 0.15], 0.02)],
    ...     [0.0, 0.1, 0.2, 0.4],
    ...     reference=Estimate(0.0, 0.01),
    ... )
    >>> result.lambda_star.tolist(), result.false_positive.tolist()
    ([0.2, 0.4], [False, False])
    """
    levels = _amplitudes(amplitudes)
    if len(diagnostics) != levels.size:
        raise ValidationError(
            f"{len(diagnostics)} diagnostics for {levels.size} amplitudes"
        )
    threshold = _positive(z, "z")
    try:
        shape = np.broadcast_shapes(
            reference.value.shape, *(d.value.shape for d in diagnostics)
        )
    except ValueError as exc:
        raise ValidationError(
            "the diagnostics and the reference do not broadcast"
        ) from exc
    order = np.argsort(levels)
    scores = np.empty((levels.size, *shape))
    for row, index in enumerate(order):
        scores[row] = _score(diagnostics[index], reference)
    detected = scores > threshold
    return Detection(
        amplitudes=levels[order],
        z=scores,
        detected=detected,
        lambda_star=_monotone_onset(levels[order], detected),
        false_positive=detected[0].copy(),
        z_threshold=threshold,
    )


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _positive(value: ArrayLike, name: str) -> float:
    """Return ``value`` as a float; raise unless a positive, finite real number."""
    array = _numeric(value, name)  # D-007: never a bare ValueError/TypeError
    if array.ndim != 0:
        raise ValidationError(f"{name} must be a single number, got {value!r}")
    number = float(array)
    if not np.isfinite(number) or number <= 0.0:
        raise ValidationError(f"{name} must be positive and finite, got {value!r}")
    return number


def _numeric(values: ArrayLike, name: str) -> FloatArray:
    """Return ``values`` as a float array; raise unless they are real numbers.

    Booleans, complex numbers, strings, ``None``, and ragged nesting are
    refused rather than coerced (NumPy would turn ``"1"`` into 1.0 and drop an
    imaginary part with only a warning).
    """
    try:
        array = np.asarray(values)
    except (TypeError, ValueError):
        array = np.asarray(None)
    if array.dtype.kind not in "iuf":
        raise ValidationError(f"{name} must be real numbers, got {values!r}")
    return np.asarray(array, dtype=np.float64)


def _ratio_index(
    fluctuation: Estimate, scale: float, response: Estimate, name: str
) -> Estimate:
    """Return ``fluctuation / (scale * response) - 1`` with first-order errors."""
    if not np.all(np.isfinite(response.value)) or np.any(response.value <= 0.0):
        raise ValidationError(f"{name} must be positive and finite")
    denominator = scale * response.value
    ratio = fluctuation.value / denominator
    error = np.hypot(
        fluctuation.error / denominator, ratio * response.error / response.value
    )
    return Estimate(ratio - 1.0, error)


def _amplitudes(amplitudes: ArrayLike) -> FloatArray:
    """Return the artifact amplitudes; raise unless valid for detection."""
    levels = _numeric(amplitudes, "amplitudes")
    if levels.ndim != 1:
        raise ValidationError(f"amplitudes must be 1-D, got shape {levels.shape}")
    if not np.all(np.isfinite(levels)):
        raise ValidationError(f"amplitudes must be finite, got {amplitudes!r}")
    if np.any(levels < 0.0):
        raise ValidationError(f"amplitudes must be non-negative, got {amplitudes!r}")
    if np.unique(levels).size != levels.size:
        raise ValidationError(f"amplitudes must be distinct, got {amplitudes!r}")
    if not np.any(levels == 0.0):
        raise ValidationError(
            f"amplitudes must include 0, the control, got {amplitudes!r}"
        )
    if levels.size < 2:
        raise ValidationError("amplitudes need a level above 0, not the control alone")
    return levels


def _score(diagnostic: Estimate, reference: Estimate) -> FloatArray:
    """Return ``|d - d_ref| / sqrt(se^2 + se_ref^2)``; raise on a zero error."""
    combined = np.hypot(diagnostic.error, reference.error)
    if np.any(combined == 0.0):
        raise ValidationError(
            "a combined standard error is zero, so the score is undefined"
        )
    score: FloatArray = np.abs(diagnostic.value - reference.value) / combined
    return score


def _monotone_onset(levels: FloatArray, detected: BoolArray) -> FloatArray:
    """Return lambda*: the first level of the detected tail; inf or NaN otherwise.

    ``levels`` is ascending with the control first; ``detected`` has the
    level axis first.
    """
    # tail[k] is true when level k and every larger level are detected.
    tail = np.logical_and.accumulate(detected[::-1], axis=0)[::-1]
    tail[0] = False  # the control is never lambda*
    onset = np.argmax(tail, axis=0)
    star = np.where(tail[-1], levels[onset], np.inf)
    star[detected[0]] = np.nan
    return star
