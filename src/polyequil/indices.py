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
section 2; ``conventions.DETECTION_THRESHOLD``; its onset rule is
:func:`onset_amplitude`), with its two WP8 inputs:
:func:`paired_estimate`, the per-parent difference between two branches of
the same parent frames, and :func:`centred_orientational_fluctuation`,
S_Q(0) about the ensemble mean order.

Sam Dawley
10/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import t as student_t

# ----- local -----
from polyequil._arrays import frozen_array
from polyequil.conventions import (
    DETECTION_Z,
    S_Q_CENTRED,
    S_Q_CENTRED_ERROR,
    S_Q_CENTRED_MIN_PARENTS,
    S_Q_PREFACTOR,
)
from polyequil.ensemble import TimeResolvedResult
from polyequil.errors import ValidationError
from polyequil.results import SeparableAxes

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
        If either is not real numbers (booleans, complex numbers, and strings
        are refused), ``value`` and ``error`` do not broadcast, or any error
        is negative or not finite.

    Examples
    --------
    >>> from polyequil.indices import Estimate
    >>> s0 = Estimate([0.30, 0.26], 0.01)
    >>> s0.value.tolist(), float(s0.error)
    ([0.3, 0.26], 0.01)
    >>> s0 == Estimate([0.30, 0.26], [0.01, 0.01])
    False
    >>> s0 == Estimate([0.30, 0.26], 0.01)
    True
    >>> Estimate(0.30, -0.01)
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: an error must be finite and non-negative
    """

    value: FloatArray
    error: FloatArray

    def __post_init__(self) -> None:
        # D-068: through _numeric, so True is not 1.0 and "x" is not a bare error.
        value = np.array(_numeric(self.value, "value"))
        error = np.array(_numeric(self.error, "error"))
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

    def __eq__(self, other: object) -> bool:
        """Return whether values and errors are equal, NaN matching NaN."""
        if not isinstance(other, Estimate):
            return NotImplemented
        return bool(
            np.array_equal(self.value, other.value, equal_nan=True)
            and np.array_equal(self.error, other.error)
        )

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild through the constructor so arrays come back read-only."""
        return (type(self), (self.value, self.error))


@dataclass(frozen=True, slots=True, eq=False)
class Detection:
    """The scores and threshold amplitude returned by :func:`detection_threshold`.

    ``L`` is the number of amplitudes and ``S`` the shape of one diagnostic
    (e.g. one entry per time slice). Every array is stored as a read-only
    copy; results compare equal field by field (NaN equal to NaN).

    Parameters
    ----------
    amplitudes : ArrayLike
        Artifact amplitudes, shape (L,), ascending; ``amplitudes[0] == 0`` is
        the control.
    score : ArrayLike
        ``|d - d_ref| / sqrt(se^2 + se_ref^2)`` of each level, shape
        ``(L, *S)`` (``conventions.DETECTION_SCORE``).
    critical : ArrayLike
        The two-sided Welch t quantile at ``alpha`` each score is compared
        with, shape ``(L, *S)``; above ``z`` for any finite replica count.
    detected : ArrayLike
        ``score > critical``, shape ``(L, *S)``.
    lambda_star : ArrayLike
        Shape S. A tested amplitude, or ``inf`` where the largest amplitude
        is not detected, or NaN where the control is detected (lambda* is
        undefined there) (``conventions.DETECTION_THRESHOLD``).
    false_positive : ArrayLike
        ``detected[0]``: the control departs from the reference, shape S.
    alpha : float
        The two-sided false-positive probability of each comparison, in (0, 1).

    Raises
    ------
    ValidationError
        If a field has the wrong shape or is not numeric, any amplitude is
        not finite, or ``alpha`` is not in (0, 1).

    Examples
    --------
    >>> from polyequil.indices import Detection
    >>> result = Detection(
    ...     amplitudes=[0.0, 0.1], score=[0.5, 4.0], critical=[3.6, 3.6],
    ...     detected=[False, True], lambda_star=0.1, false_positive=False,
    ...     alpha=0.0027,
    ... )
    >>> float(result.lambda_star), result.score.flags.writeable
    (0.1, False)
    """

    amplitudes: FloatArray
    score: FloatArray
    critical: FloatArray
    detected: BoolArray
    lambda_star: FloatArray
    false_positive: BoolArray
    alpha: float

    def __post_init__(self) -> None:
        amplitudes = frozen_array(
            self.amplitudes,
            name="amplitudes",
            dtype=np.float64,
            shape=(None,),
            finite=True,
        )
        alpha = _positive(self.alpha, "alpha")
        if alpha >= 1.0:
            raise ValidationError(f"alpha must be below 1, got {self.alpha!r}")
        levels = (amplitudes.size, *np.shape(self.score)[1:])
        fields = (
            ("score", np.float64, levels),
            ("critical", np.float64, levels),
            ("detected", np.bool_, levels),
            ("lambda_star", np.float64, levels[1:]),
            ("false_positive", np.bool_, levels[1:]),
        )
        for name, dtype, shape in fields:
            array = frozen_array(
                getattr(self, name), name=name, dtype=dtype, shape=shape
            )
            object.__setattr__(self, name, array)
        object.__setattr__(self, "amplitudes", amplitudes)
        object.__setattr__(self, "alpha", alpha)

    def __eq__(self, other: object) -> bool:
        """Return whether every field is equal, NaN matching NaN."""
        if not isinstance(other, Detection):
            return NotImplemented
        floats = ("amplitudes", "score", "critical", "lambda_star")
        return bool(
            self.alpha == other.alpha
            and all(
                np.array_equal(getattr(self, n), getattr(other, n), equal_nan=True)
                for n in floats
            )
            and np.array_equal(self.detected, other.detected)
            and np.array_equal(self.false_positive, other.false_positive)
        )

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild through the constructor so arrays come back read-only."""
        return (
            type(self),
            (
                self.amplitudes,
                self.score,
                self.critical,
                self.detected,
                self.lambda_star,
                self.false_positive,
                self.alpha,
            ),
        )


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


def centred_orientational_fluctuation(
    order: TimeResolvedResult, *, n_segments: int
) -> TimeResolvedResult:
    """Return S_Q(0) about the ensemble mean order, at every time slice.

    Per frame, S_Q(0) is ``(3/10) N_seg |q|^2`` with ``q = Q / N_seg`` the
    mean segment order tensor (``conventions.S_Q_NORMALIZATION``). An aligned
    or relaxing melt has a nonzero mean ``<q>``, which S_Q(0) counts as a
    fluctuation; this returns the fluctuation about ``<q>`` instead, the
    numerator of X_Q (``docs/design.md`` section 3, item 4). ``<q>`` is the
    mean across the replicas of each slice, so the ``M / (M - 1)`` factor
    makes the result unbiased (``conventions.S_Q_CENTRED``); ``|<q>|`` is
    the separate anisotropy diagnostic.

    Parameters
    ----------
    order : TimeResolvedResult
        :func:`~polyequil.observables.structure.order_tensor` evaluated
        frame by frame with ``retain_samples=True``. Not a window average:
        averaging ``q`` in time before squaring removes the fluctuation.
        Centre every branch the same way, the lambda = 0 ones included.
    n_segments : int
        N_seg, the number of segments ``order_tensor`` averaged, e.g.
        ``topology.pairs_at_separation(n_s)[0].size``.

    Returns
    -------
    TimeResolvedResult
        Scalar values: ``samples`` holds each replica's contribution
        ``(3/10) N_seg M / (M - 1) |q_i - <q>|^2``, and ``mean`` and the
        deviations are taken over them, ready for :func:`estimate_from` or
        :func:`paired_estimate`. The contributions share ``<q>``, so their
        spread understates the error of their mean by
        ``sqrt((M - 2) / (M - 1))``; ``standard_deviation`` and
        ``standard_error`` are corrected by the inverse factor
        (``conventions.S_Q_CENTRED_ERROR``), so the deviation is the
        effective one, ``sqrt(M)`` times the error, not the plain spread of
        the contributions; ``metadata["uncertainty"]`` says so.
        :func:`paired_estimate` of the ``samples`` does not apply the
        factor: multiply its error by ``sqrt((M - 1) / (M - 2))``, as the
        artifact and power analyses do (``conventions.S_Q_CENTRED_PAIRED``).
        The estimate is a scaled chi-squared, so even the corrected error
        gives an absolute interval below its nominal coverage at small M.

    Raises
    ------
    ValidationError
        If ``order`` is not a frame result of 3 x 3 tensors with retained,
        finite samples from at least 3 replicas (at M = 2 both contributions
        are equal and the error is undefined), or ``n_segments`` is not a
        positive int.

    Examples
    --------
    Three replicas along one uniaxial direction, with ``q`` scaled by 0, 1/2
    and 1, see ``tests/test_indices.py``; with no spread there is nothing:

    >>> import numpy as np
    >>> from polyequil.ensemble import TimeResolvedResult
    >>> from polyequil.indices import centred_orientational_fluctuation
    >>> from polyequil.results import SeparableAxes
    >>> q = np.diag([-1.0, -1.0, 2.0]) / 3.0
    >>> samples = np.array([[q, q, q]])  # one slice, three replicas, all aligned
    >>> order = TimeResolvedResult(
    ...     kind="frame", times=np.array([0.0]), mean=samples.mean(axis=1),
    ...     standard_deviation=np.zeros((1, 3, 3)),
    ...     standard_error=np.zeros((1, 3, 3)), replica_count=3,
    ...     coordinates=SeparableAxes((("i", np.arange(3.0)), ("j", np.arange(3.0)))),
    ...     metadata={}, samples=samples,
    ... )
    >>> centred_orientational_fluctuation(order, n_segments=100).mean.tolist()
    [0.0]
    """
    contribution = _centred_contributions(order, n_segments)
    m = contribution.shape[1]
    if m < S_Q_CENTRED_MIN_PARENTS:
        raise ValidationError(
            f"the centred S_Q(0) needs at least {S_Q_CENTRED_MIN_PARENTS} "
            f"replicas for a standard error, got M = {m}: the contributions "
            "share <q>, so at M = 2 they are equal"
        )
    spread = _centred_error_factor(m) * contribution.std(axis=1, ddof=1)
    metadata = dict(order.metadata) | {
        "quantity": "centred orientational fluctuation S_Q(0) about <Q>",
        "normalization": S_Q_CENTRED,
        "standard_error": S_Q_CENTRED_ERROR,
        "uncertainty": {
            "standard_deviation": "effective: sqrt(replica_count) x standard_error",
            "standard_error": S_Q_CENTRED_ERROR,
            "assumption": "independent replicas; Gaussian q",
        },
        "n_segments": int(n_segments),
    }
    return TimeResolvedResult(
        kind=order.kind,
        times=order.times,
        mean=contribution.mean(axis=1),
        standard_deviation=spread,
        standard_error=spread / math.sqrt(m),
        replica_count=m,
        coordinates=SeparableAxes(()),
        metadata=metadata,
        samples=contribution,
    )


def paired_estimate(samples: ArrayLike, control: ArrayLike) -> Estimate:
    """Return the mean and standard error of per-parent differences.

    WP8 branches every artifact level and the control from the same M parent
    frames, so the two branches of one parent share its slow conformation:
    the difference ``samples[:, i] - control[:, i]`` cancels it, and the
    differences of independent parents are independent
    (``conventions.PAIRED_ESTIMATE``). Pass the result to
    :func:`detection_threshold` with an exact zero reference,
    ``Estimate(0.0, 0.0)``, and ``replicas=M``: the score is then the paired
    t statistic with M - 1 degrees of freedom.

    Parameters
    ----------
    samples, control : ArrayLike
        One value per parent, shape ``(T, M, *S)``, the layout of
        :attr:`~polyequil.ensemble.TimeResolvedResult.samples`: replica
        ``i`` of both arrays must come from parent ``i``, and each parent
        must appear once (several frames of one parent are not independent
        pairs). For a time window, average each parent over the window
        first, e.g. ``samples[sel].mean(axis=0, keepdims=True)``.

    Returns
    -------
    Estimate
        Mean difference and its standard error (``ddof=1``, divided by
        sqrt M), shape ``(T, *S)``. Identical branches give an error of zero,
        which :func:`detection_threshold` refuses by name.

    Raises
    ------
    ValidationError
        If either is not real numbers or not finite, has fewer than two
        axes or fewer than two parents, or the shapes differ (no
        broadcasting, which would pair one control with every parent).

    Examples
    --------
    >>> from polyequil.indices import paired_estimate
    >>> d = paired_estimate([[1.0, 2.0, 4.0]], [[0.0, 0.0, 1.0]])
    >>> d.value.tolist(), round(float(d.error[0]) ** 2, 12)
    ([2.0], 0.333333333333)
    """
    first = _numeric(samples, "samples")
    second = _numeric(control, "control")
    if first.ndim < 2:
        raise ValidationError(
            f"samples must be at least 2-D (time, parent, ...), got shape {first.shape}"
        )
    if first.shape != second.shape:
        raise ValidationError(
            f"samples {first.shape} and control {second.shape} must have the same shape"
        )
    if first.shape[1] < 2:
        raise ValidationError(
            f"a paired estimate needs at least 2 parents, got {first.shape[1]}"
        )
    if not (np.all(np.isfinite(first)) and np.all(np.isfinite(second))):
        raise ValidationError("samples and control must be finite")
    difference = first - second
    error = difference.std(axis=1, ddof=1) / math.sqrt(first.shape[1])
    return Estimate(difference.mean(axis=1), error)


def detection_threshold(
    diagnostics: Iterable[Estimate],
    amplitudes: ArrayLike,
    *,
    reference: Estimate,
    replicas: int,
    reference_replicas: int,
    z: float = DETECTION_Z,
) -> Detection:
    """Return the smallest artifact amplitude lambda* that a diagnostic detects.

    Each diagnostic, measured on ``replicas`` replicas prepared with artifact
    amplitude lambda, is scored against the equilibrium reference as
    ``|d - d_ref| / sqrt(se^2 + se_ref^2)`` (``conventions.DETECTION_SCORE``).
    Because both errors are estimated from few replicas, the score is a Welch
    t, so it is compared with the two-sided t quantile at
    ``alpha = erfc(z / sqrt 2)`` (the normal tail beyond ``z``) with
    Welch-Satterthwaite degrees of freedom; the false-positive rate of each
    comparison is then ``alpha`` at any replica count. lambda* is the smallest
    tested lambda > 0 from which every larger tested lambda is detected,
    without interpolation (``conventions.DETECTION_THRESHOLD``): the true
    threshold lies between the level below lambda* and lambda* itself. The
    lambda = 0 control is required; where it is detected (a false positive),
    lambda* is NaN.

    Parameters
    ----------
    diagnostics : Iterable[Estimate]
        One diagnostic per amplitude (e.g. ``S_Q(0)`` from
        :func:`estimate_from`), in the order of ``amplitudes``; each a mean
        and standard error over ``replicas`` replicas.
    amplitudes : ArrayLike
        Artifact amplitudes, 1-D, finite, non-negative and distinct, in any
        order; must contain 0 (the control) and a level above 0.
    reference : Estimate
        The diagnostic of the equilibrium reference over ``reference_replicas``
        replicas disjoint from those of ``diagnostics``; broadcastable against
        each of them.
    replicas, reference_replicas : int
        Replicas behind each diagnostic and behind the reference, at least 2.
    z : float, optional
        Standard errors that would count as a detection for a normal score
        (default ``conventions.DETECTION_Z``); sets ``alpha``.

    Returns
    -------
    Detection
        Sorted amplitudes, scores, critical values, detections, lambda*
        (``inf`` where the largest amplitude is not detected, NaN where the
        control is) and the false positives.

    Raises
    ------
    ValidationError
        If ``amplitudes`` is not as described or its length differs from the
        number of diagnostics; a diagnostic or the reference is not an
        :class:`Estimate`, has a non-finite value, or does not broadcast; a
        combined standard error is zero; a replica count is not an integer of
        at least 2; or ``z`` is not positive and finite.

    Notes
    -----
    Each slice is a separate comparison: over T slices about ``alpha * T``
    controls fire by chance, so a summary of lambda*(t) must report how many
    slices are NaN and ``inf`` rather than drop them. The score is unpaired:
    an error that the diagnostic and the reference share, such as that of one
    measured response (kappa_T or chi) in indices, or a parent's conformation
    in branches of the same parent frames, would be counted twice (D-060).
    Score such branches by :func:`paired_estimate` against an exact zero
    reference instead (``conventions.DETECTION_PAIRED_SCORE``), as
    :func:`polyequil.artifact_response.analysis.paired_detection` does.

    Examples
    --------
    ``S_Q(0)`` at four amplitudes and two time slices, 16 replicas each,
    against a reference of ``0 +/- 0.01``. In the second slice lambda = 0.1
    departs but 0.2 does not, so lambda* is the start of the detected tail:

    >>> from polyequil.indices import Estimate, detection_threshold
    >>> result = detection_threshold(
    ...     [Estimate([0.00, 0.01], 0.02), Estimate([0.03, 0.10], 0.02),
    ...      Estimate([0.09, 0.05], 0.02), Estimate([0.20, 0.15], 0.02)],
    ...     [0.0, 0.1, 0.2, 0.4],
    ...     reference=Estimate(0.0, 0.01),
    ...     replicas=16,
    ...     reference_replicas=16,
    ... )
    >>> result.lambda_star.tolist(), result.false_positive.tolist()
    ([0.2, 0.4], [False, False])
    """
    estimates = tuple(diagnostics)
    levels = _amplitudes(amplitudes)
    if len(estimates) != levels.size:
        raise ValidationError(
            f"{len(estimates)} diagnostics for {levels.size} amplitudes"
        )
    counts = (
        _replica_count(replicas, "replicas"),
        _replica_count(reference_replicas, "reference_replicas"),
    )
    alpha = math.erfc(_positive(z, "z") / math.sqrt(2.0))
    if alpha == 0.0:
        raise ValidationError(f"z = {z!r} leaves no false-positive probability")
    shape = _detection_shape(estimates, levels, reference)
    order = np.argsort(levels)
    score = np.empty((levels.size, *shape))
    critical = np.empty_like(score)
    for row, index in enumerate(order):
        score[row], critical[row] = _welch(
            estimates[index], reference, counts, alpha, levels[index]
        )
    detected = score > critical
    return Detection(
        amplitudes=levels[order],
        score=score,
        critical=critical,
        detected=detected,
        lambda_star=onset_amplitude(levels[order], detected),
        false_positive=detected[0],
        alpha=alpha,
    )


def onset_amplitude(amplitudes: ArrayLike, detected: ArrayLike) -> FloatArray:
    """Return lambda*, the first amplitude of the detected tail, per slice.

    The rule of ``conventions.DETECTION_THRESHOLD``, shared by
    :func:`detection_threshold` and the vector rule
    (:func:`polyequil.artifact_response.analysis.paired_vector_detection`):
    lambda* is the smallest tested amplitude above 0 from which every larger
    one is detected; ``inf`` where the largest amplitude is not detected;
    NaN where the control (amplitude 0) is detected.

    Parameters
    ----------
    amplitudes : ArrayLike
        Tested amplitudes, shape (L,), finite and strictly ascending from 0
        (the control), with at least one level above 0.
    detected : ArrayLike
        Booleans, shape ``(L, *S)``: row ``l`` is amplitude ``l``.

    Returns
    -------
    FloatArray
        lambda*, shape S.

    Raises
    ------
    ValidationError
        If ``amplitudes`` is not as described, or ``detected`` is not
        booleans with one row per amplitude.

    Examples
    --------
    >>> from polyequil.indices import onset_amplitude
    >>> onset_amplitude(
    ...     [0.0, 0.1, 0.2],
    ...     [[False, False, True], [False, True, True], [True, False, True]],
    ... ).tolist()
    [0.2, inf, nan]
    """
    levels = _numeric(amplitudes, "amplitudes")
    if levels.ndim != 1:
        raise ValidationError(f"amplitudes must be 1-D, got shape {levels.shape}")
    if not np.all(np.isfinite(levels)):
        raise ValidationError(f"amplitudes must be finite, got {levels.tolist()}")
    if levels.size < 2:
        raise ValidationError("amplitudes need a level above 0, not the control alone")
    if levels[0] != 0.0 or np.any(np.diff(levels) <= 0.0):
        raise ValidationError(
            f"amplitudes must start at 0 and be strictly ascending, got "
            f"{levels.tolist()}"
        )
    flags = np.asarray(detected)
    if flags.dtype != np.bool_:
        raise ValidationError(f"detected must be booleans, got dtype {flags.dtype}")
    if flags.ndim < 1 or flags.shape[0] != levels.size:
        raise ValidationError(
            f"detected must have {levels.size} rows, one per amplitude, got "
            f"{flags.shape[0] if flags.ndim else 0} rows"
        )
    # tail[k] is true when level k and every larger level are detected.
    tail = np.logical_and.accumulate(flags[::-1], axis=0)[::-1]
    tail[0] = False  # the control is never lambda*
    onset = np.argmax(tail, axis=0)
    star: FloatArray = np.where(tail[-1], levels[onset], np.inf)
    star[flags[0]] = np.nan
    return star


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


def _centred_contributions(order: object, n_segments: object) -> FloatArray:
    """Return each replica's centred S_Q(0) contribution, (T, M); validate.

    ``(3/10) N_seg M / (M - 1) |q_i - <q>|^2`` (``conventions.S_Q_CENTRED``),
    defined from M = 2. The paired scoring uses these alone and corrects its
    own error (``conventions.S_Q_CENTRED_PAIRED``).
    """
    q = _order_samples(order)
    if isinstance(n_segments, bool) or not isinstance(n_segments, int | np.integer):
        raise ValidationError(f"n_segments must be an int, got {n_segments!r}")
    if n_segments < 1:
        raise ValidationError(f"n_segments must be positive, got {n_segments}")
    m = q.shape[1]
    deviation = q - q.mean(axis=1, keepdims=True)
    scale = S_Q_PREFACTOR * int(n_segments) * m / (m - 1)
    contribution: FloatArray = scale * np.sum(deviation**2, axis=(2, 3))
    return contribution


def _centred_error_factor(m: int) -> float:
    """Return sqrt((M - 1) / (M - 2)), the centred S_Q(0) error's correction.

    The M contributions share ``<q>``, so their spread understates the error
    of their mean (``conventions.S_Q_CENTRED_ERROR``); M >= 3.
    """
    assert m >= S_Q_CENTRED_MIN_PARENTS, "callers refuse M = 2 first"
    return math.sqrt((m - 1) / (m - 2))


def _order_samples(order: object) -> FloatArray:
    """Return the ``(T, M, 3, 3)`` samples of an order-tensor result; validate."""
    if not isinstance(order, TimeResolvedResult):
        raise ValidationError(f"order must be a TimeResolvedResult, got {order!r}")
    if order.kind != "frame":
        raise ValidationError(
            f"order must be evaluated frame by frame, got kind {order.kind!r}: "
            "a window average of q before squaring removes the fluctuation"
        )
    if order.samples is None:
        raise ValidationError(
            "order has no samples; evaluate order_tensor with retain_samples=True"
        )
    q = np.asarray(order.samples, dtype=np.float64)
    if q.shape[2:] != (3, 3):
        raise ValidationError(f"order values must be (3, 3) tensors, got {q.shape[2:]}")
    if q.shape[1] < 2:
        raise ValidationError(f"centring needs at least 2 replicas, got {q.shape[1]}")
    if not np.all(np.isfinite(q)):
        raise ValidationError("order samples must be finite")
    return q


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
    return levels + 0.0  # a -0.0 control becomes 0.0


def _replica_count(count: object, name: str) -> int:
    """Return ``count`` as an int; raise unless an integer of at least 2."""
    if isinstance(count, bool) or not isinstance(count, int | np.integer) or count < 2:
        raise ValidationError(f"{name} must be an integer of at least 2, got {count!r}")
    return int(count)


def _detection_shape(
    estimates: tuple[Any, ...], levels: FloatArray, reference: Any
) -> tuple[int, ...]:
    """Return the shape of one score; raise unless every estimate is usable."""
    for item in (*estimates, reference):
        if not isinstance(item, Estimate):
            raise ValidationError(
                f"diagnostics and the reference must be Estimate, got {item!r}"
            )
    for level, estimate in zip(levels, estimates, strict=True):
        if not np.all(np.isfinite(estimate.value)):
            raise ValidationError(
                f"the diagnostic at amplitude {level} has a non-finite value"
            )
    if not np.all(np.isfinite(reference.value)):
        raise ValidationError("the reference has a non-finite value")
    shapes = [a.shape for e in (*estimates, reference) for a in (e.value, e.error)]
    try:
        return np.broadcast_shapes(*shapes)
    except ValueError as exc:
        raise ValidationError(
            f"the diagnostics and the reference do not broadcast: shapes "
            f"{sorted(set(shapes))}"
        ) from exc


def _welch(
    diagnostic: Estimate,
    reference: Estimate,
    counts: tuple[int, int],
    alpha: float,
    level: float,
) -> tuple[FloatArray, FloatArray]:
    """Return the score and its two-sided Welch t critical value at ``alpha``."""
    combined = np.hypot(diagnostic.error, reference.error)
    if np.any(combined == 0.0):
        raise ValidationError(
            f"the combined standard error at amplitude {level} is zero, so its "
            "score is undefined"
        )
    score: FloatArray = np.abs(diagnostic.value - reference.value) / combined
    # Welch-Satterthwaite in fractions of the combined variance, which stay
    # finite for errors of any magnitude.
    share = (diagnostic.error / combined) ** 2
    rest = (reference.error / combined) ** 2
    dof = 1.0 / (share**2 / (counts[0] - 1) + rest**2 / (counts[1] - 1))
    critical: FloatArray = np.asarray(student_t.isf(alpha / 2.0, dof), dtype=np.float64)
    return score, critical
