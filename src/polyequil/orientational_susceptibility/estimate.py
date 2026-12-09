"""
The orientational susceptibility chi from aligning-field response runs.

Each replica is run at several field strengths h of both signs; its
time-averaged order p(h) = <sum_s P2(u_s.n)> / N_seg is fitted by a quadratic
whose slope at h = 0 is that replica's chi (``conventions.CHI_RESPONSE``).
Replicas with the field along a box axis and along a body diagonal give two
susceptibilities, combined as ``conventions.CHI_COMBINATION``. Error bars
come from the spread across replicas only (AGENTS.md rule 2).

The fit needs both signs because P2 is not odd in the field: for independent
bonds ``<P2> = a/5 + a^2/35 - a^3/175 + ...`` with ``a = h / T``
(``docs/design.md`` T8), so a one-sided slope is biased by a/7 and the
quadratic term must be fitted, not assumed away.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from dataclasses import dataclass

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil.conventions import CHI_WEIGHTS
from polyequil.errors import ValidationError
from polyequil.indices import Estimate

# ============================================================
# CONSTANTS
# ============================================================

FIT_DEGREE: int = 2  # conventions.CHI_RESPONSE
CHECK_DEGREE: int = 3  # the nonlinearity check: one order more

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class ResponseFit:
    """The response of the replicas of one field direction.

    Every :class:`~polyequil.indices.Estimate` is a mean and standard error
    across replicas.

    Parameters
    ----------
    chi : Estimate
        Slope at h = 0 of the quadratic fit: the susceptibility, 1/epsilon.
    offset : Estimate
        The fit's value at h = 0; zero in an isotropic melt.
    curvature : Estimate
        The fit's h^2 coefficient c2 (1/35 T^2 for independent bonds).
    chi_cubic : Estimate | None
        Slope at h = 0 of a cubic fit, which must agree with ``chi`` if the
        fields are in the range a quadratic describes; None with fewer than
        five field strengths.
    chi_pair : Estimate | None
        ``[p(+h) - p(-h)] / 2h`` at the weakest field with both signs, which
        must agree too; None if no strength has both signs.
    per_replica : FloatArray
        chi of each replica, shape (R,), read-only.

    Examples
    --------
    Built by :func:`response_fit`:

    >>> import numpy as np
    >>> from polyequil.orientational_susceptibility.estimate import response_fit
    >>> h = np.array([-0.1, 0.0, 0.1])
    >>> fit = response_fit(h, [0.19 * h, 0.21 * h])
    >>> [round(float(c), 12) for c in fit.per_replica], fit.chi_cubic is None
    ([0.19, 0.21], True)
    """

    chi: Estimate
    offset: Estimate
    curvature: Estimate
    chi_cubic: Estimate | None
    chi_pair: Estimate | None
    per_replica: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class Susceptibility:
    """chi and what it was combined from (``conventions.CHI_COMBINATION``).

    Parameters
    ----------
    chi : Estimate
        ``(2 chi_axis + 3 chi_diagonal) / 5``, the value to pass to
        :func:`~polyequil.indices.orientational_index`.
    axis, diagonal : ResponseFit
        The response to a field along a box axis and along a body diagonal.
    isotropy_z : float
        ``(chi_axis - chi_diagonal)`` over its standard error: beyond about
        3 in size, the periodic box makes the two classes differ, and only
        the combined chi matches the five-component S_Q(0).

    Examples
    --------
    Built by :func:`chi_from_response`; chi goes into the orientational index:

    >>> import numpy as np
    >>> from polyequil.indices import Estimate, orientational_index
    >>> from polyequil.orientational_susceptibility.estimate import chi_from_response
    >>> h = np.array([-0.1, 0.0, 0.1])
    >>> result = chi_from_response(h, [0.19 * h, 0.21 * h], [0.19 * h, 0.21 * h])
    >>> index = orientational_index(
    ...     Estimate(0.2, 0.004), temperature=1.0, chi=result.chi
    ... )
    >>> print(f"{float(index.value):.3f} +/- {float(index.error):.3f}")
    0.000 +/- 0.041
    """

    chi: Estimate
    axis: ResponseFit
    diagonal: ResponseFit
    isotropy_z: float


# ============================================================
# PUBLIC API
# ============================================================


def run_means(
    time: ArrayLike, values: ArrayLike, *, discard: float
) -> tuple[float, float, float]:
    """Return the mean of a logged quantity after a transient, and of each half.

    Parameters
    ----------
    time : ArrayLike
        Times of the samples since the field was switched on, shape (n,),
        increasing, in tau.
    values : ArrayLike
        The samples, shape (n,).
    discard : float
        Samples with ``time < discard`` are dropped, in tau.

    Returns
    -------
    tuple[float, float, float]
        The mean of the kept samples, of their first half and of their second
        half. The halves differ by more than their noise if the response had
        not reached its plateau.

    Raises
    ------
    ValidationError
        If the arrays are not one-dimensional real numbers of equal length,
        ``discard`` is negative or not finite, or fewer than two samples are
        kept.

    Examples
    --------
    >>> from polyequil.orientational_susceptibility.estimate import run_means
    >>> run_means([0, 1, 2, 3, 4], [9.0, 1.0, 2.0, 3.0, 4.0], discard=1)
    (2.5, 1.5, 3.5)
    """
    t, v = _real(time, "time"), _real(values, "values")
    if t.ndim != 1 or t.shape != v.shape:
        raise ValidationError(f"time {t.shape} and values {v.shape} must be equal, 1-D")
    if not np.isfinite(discard) or discard < 0.0:
        raise ValidationError(f"discard must be finite and >= 0, got {discard!r}")
    kept = v[t >= discard]
    if kept.size < 2:
        raise ValidationError(
            f"only {kept.size} samples at or after discard = {discard}; need two"
        )
    half = kept.size // 2
    return float(kept.mean()), float(kept[:half].mean()), float(kept[half:].mean())


def fit_response(
    strengths: ArrayLike, order: ArrayLike, *, degree: int = FIT_DEGREE
) -> FloatArray:
    """Return the polynomial coefficients of p(h) for every replica.

    An equal-weight least-squares fit of ``p0 + chi h + c2 h^2 + ...`` to each
    row of ``order``.

    Parameters
    ----------
    strengths : ArrayLike
        Field strengths h, shape (H,), in epsilon; distinct, either sign.
    order : ArrayLike
        Time-averaged p of every replica at every strength, shape (R, H).
    degree : int, optional
        Degree of the polynomial; at least 1 and below the number of
        strengths.

    Returns
    -------
    FloatArray
        Coefficients, shape (R, degree + 1), lowest power first: column 1 is
        each replica's chi.

    Raises
    ------
    ValidationError
        If the shapes do not match, a value is not a finite real number, the
        strengths repeat, or ``degree`` is not an int in [1, H - 1].

    Examples
    --------
    One replica that responds as p = 0.01 + 0.2 h + 0.03 h^2:

    >>> import numpy as np
    >>> from polyequil.orientational_susceptibility.estimate import fit_response
    >>> h = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])
    >>> fit = fit_response(h, [0.01 + 0.2 * h + 0.03 * h**2])
    >>> [round(float(c), 12) for c in fit[0]]
    [0.01, 0.2, 0.03]
    """
    h, p = _real(strengths, "strengths"), _real(order, "order")
    if h.ndim != 1 or p.ndim != 2 or p.shape[1] != h.size:
        raise ValidationError(
            f"order {p.shape} must be (replicas, {h.size}) for strengths {h.shape}"
        )
    if not np.all(np.isfinite(h)) or not np.all(np.isfinite(p)):
        raise ValidationError("strengths and order must be finite")
    if np.unique(h).size != h.size:
        raise ValidationError(f"strengths repeat: {h.tolist()}")
    if isinstance(degree, bool) or not isinstance(degree, int):
        raise ValidationError(f"degree must be an int, got {degree!r}")
    if not 1 <= degree < h.size:
        raise ValidationError(
            f"degree {degree} needs between 1 and {h.size - 1} for {h.size} strengths"
        )
    # scale h so that the columns of the design matrix are of similar size
    scale = float(np.max(np.abs(h)))
    design = (h[:, None] / scale) ** np.arange(degree + 1)
    solution, *_ = np.linalg.lstsq(design, p.T, rcond=None)
    coefficients: FloatArray = solution.T / scale ** np.arange(degree + 1)
    return coefficients


def response_fit(strengths: ArrayLike, order: ArrayLike) -> ResponseFit:
    """Return chi of one field direction, with its checks, across replicas.

    Parameters
    ----------
    strengths : ArrayLike
        Field strengths h, shape (H,), H >= 3, in epsilon; distinct.
    order : ArrayLike
        Time-averaged p of every replica at every strength, shape (R, H),
        R >= 2.

    Returns
    -------
    ResponseFit
        Means and standard errors across the R replicas.

    Raises
    ------
    ValidationError
        If there are fewer than two replicas or three strengths, or
        :func:`fit_response` refuses the input.

    Examples
    --------
    Two replicas with susceptibilities 0.19 and 0.21:

    >>> import numpy as np
    >>> from polyequil.orientational_susceptibility.estimate import response_fit
    >>> h = np.array([-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2])
    >>> fit = response_fit(h, [0.19 * h + 0.03 * h**2, 0.21 * h + 0.03 * h**2])
    >>> round(float(fit.chi.value), 12), round(float(fit.chi.error), 12)
    (0.2, 0.01)
    >>> round(float(fit.chi_pair.value), 12), round(float(fit.curvature.value), 12)
    (0.2, 0.03)
    """
    h, p = _real(strengths, "strengths"), _real(order, "order")
    if p.ndim != 2 or p.shape[0] < 2:
        raise ValidationError(
            f"order {p.shape} must hold at least two replicas for an error bar"
        )
    if h.size <= FIT_DEGREE:
        raise ValidationError(f"need more than {FIT_DEGREE} strengths, got {h.size}")
    quadratic = fit_response(h, p)
    cubic = None
    if h.size > CHECK_DEGREE + 1:  # at least one degree of freedom left
        cubic = _across(fit_response(h, p, degree=CHECK_DEGREE)[:, 1])
    per_replica = quadratic[:, 1].copy()
    per_replica.setflags(write=False)
    return ResponseFit(
        chi=_across(quadratic[:, 1]),
        offset=_across(quadratic[:, 0]),
        curvature=_across(quadratic[:, 2]),
        chi_cubic=cubic,
        chi_pair=_pair_slope(h, p),
        per_replica=per_replica,
    )


def chi_from_response(
    strengths: ArrayLike, order_axis: ArrayLike, order_diagonal: ArrayLike
) -> Susceptibility:
    """Return chi from replicas with the field along an axis and a diagonal.

    ``chi = (2 chi_axis + 3 chi_diagonal) / 5`` (``conventions.CHI_COMBINATION``),
    each from :func:`response_fit`; the two errors add in quadrature.

    Parameters
    ----------
    strengths : ArrayLike
        Field strengths h, shape (H,), H >= 3, in epsilon; distinct.
    order_axis : ArrayLike
        Time-averaged p of the replicas with the field along a box axis, at
        every strength, shape (R_axis, H), R_axis >= 2.
    order_diagonal : ArrayLike
        The same for the replicas with the field along a body diagonal,
        shape (R_diagonal, H), R_diagonal >= 2.

    Returns
    -------
    Susceptibility
        chi, the two fits and the z-score of their difference.

    Raises
    ------
    ValidationError
        If :func:`response_fit` refuses either set.

    Examples
    --------
    Axis replicas with chi = 0.19 and 0.21, diagonal ones with 0.24 and 0.26:

    >>> import numpy as np
    >>> from polyequil.orientational_susceptibility.estimate import chi_from_response
    >>> h = np.array([-0.1, 0.0, 0.1])
    >>> result = chi_from_response(h, [0.19 * h, 0.21 * h], [0.24 * h, 0.26 * h])
    >>> round(float(result.chi.value), 12)  # (2 x 0.20 + 3 x 0.25) / 5
    0.23
    >>> round(float(result.chi.error), 12), round(result.isotropy_z, 6)
    (0.007211102551, -3.535534)
    """
    axis = response_fit(strengths, order_axis)
    diagonal = response_fit(strengths, order_diagonal)
    w_axis, w_diagonal = CHI_WEIGHTS["axis"], CHI_WEIGHTS["diagonal"]
    value = w_axis * axis.chi.value + w_diagonal * diagonal.chi.value
    error = np.hypot(w_axis * axis.chi.error, w_diagonal * diagonal.chi.error)
    spread = float(np.hypot(axis.chi.error, diagonal.chi.error))
    difference = float(axis.chi.value - diagonal.chi.value)
    if spread == 0.0:  # identical replicas: no scale to compare against
        z = 0.0 if difference == 0.0 else float(np.copysign(np.inf, difference))
    else:
        z = difference / spread
    return Susceptibility(Estimate(value, error), axis, diagonal, z)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _real(values: ArrayLike, name: str) -> FloatArray:
    """Return ``values`` as a float array; raise unless they are real numbers."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError):
        array = np.asarray(None)
    if array.dtype.kind not in "iuf":
        raise ValidationError(f"{name} must be real numbers, got {values!r}")
    return np.asarray(array, dtype=np.float64)


def _across(per_replica: FloatArray) -> Estimate:
    """Return the mean and standard error of one value per replica."""
    count = per_replica.size
    error = per_replica.std(ddof=1) / np.sqrt(count)
    return Estimate(np.asarray(per_replica.mean()), np.asarray(error))


def _pair_slope(h: FloatArray, p: FloatArray) -> Estimate | None:
    """Return [p(+h) - p(-h)] / 2h at the weakest h present with both signs."""
    paired = sorted(x for x in h[h > 0.0].tolist() if np.any(h == -x))
    if not paired:
        return None
    weakest = paired[0]
    plus = p[:, int(np.flatnonzero(h == weakest)[0])]
    minus = p[:, int(np.flatnonzero(h == -weakest)[0])]
    return _across((plus - minus) / (2.0 * weakest))
