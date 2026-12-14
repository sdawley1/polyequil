"""
Score a vector diagnostic of the branched runs by its largest paired ``|t|``.

A diagnostic of B bins, such as g(r), has per-parent differences D (M
parents by B bins) from ``zero0``. Each bin has the paired t of
``conventions.PAIRED_ESTIMATE``; the vector is scored by ``T = max_b |t_b|``
and detected at a family-wise false-positive probability alpha, the alpha of
every scalar diagnostic (``conventions.DETECTION_VECTOR_SCORE``, a
prototype). Two critical values are built. :func:`bonferroni_critical`, the
two-sided Student t quantile at alpha / B, holds for any dependence between
bins and any M >= 2, and is conservative when bins are correlated.
:func:`sign_flip_critical` enumerates the 2^(M - 1) sign patterns of whole
parents (under the null each parent's difference vector is symmetric about
zero), which is exact for any dependence but needs 2^(M - 1) >= 1 / alpha
and attains the level ``floor(alpha n) / n`` (:func:`sign_flip_level`). On
synthetic data it gains power over Bonferroni only when many bins move
together; for a change in one bin the two agree.

The sign-flip null uses that a flip leaves each bin's sum of squares
unchanged: with ``U = D / sqrt(sum_i D_ib^2)`` and ``s = signs @ U``,
``|t| = |s| sqrt(M - 1) / sqrt(M - s^2)``.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import t as student_t

# ----- local -----
from polyequil._validation import is_int
from polyequil.conventions import SIGN_FLIP_MAX_PARENTS
from polyequil.errors import ValidationError

# ============================================================
# CONSTANTS
# ============================================================

# Floats of each temporary of the enumeration (16 MB): a chunk holds
# SIGN_FLIP_CHUNK_ELEMENTS // B sign patterns, at least one (D-222).
SIGN_FLIP_CHUNK_ELEMENTS: int = 1 << 21
# A null value within this relative distance of the observed score is the
# same pattern value computed by another formula, so it counts as reaching it
# (the conservative side): exact ties arise when a parent did not move (D-220).
SIGN_FLIP_TIE_RTOL: float = 1e-12

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]

# ============================================================
# PUBLIC API
# ============================================================


def max_abs_t(differences: ArrayLike) -> tuple[FloatArray, IntArray, FloatArray]:
    """Return the largest paired ``|t|`` over bins, its bin, and every bin's ``|t|``.

    Parameters
    ----------
    differences : ArrayLike
        Per-parent differences, shape (T, M, B): slice, parent, bin; finite,
        M >= 2 and B >= 1, every bin with some spread over parents.

    Returns
    -------
    tuple[FloatArray, IntArray, FloatArray]
        ``T = max_b |t_b|``, shape (T,); the bin of the maximum (the first
        on a tie), shape (T,); and ``|t_b| = |mean| / (std / sqrt(M))``
        (std with M - 1), shape (T, B), as
        :func:`~polyequil.indices.paired_estimate` computes them.

    Raises
    ------
    ValidationError
        If ``differences`` is not a finite (T, M, B) array of real numbers
        with M >= 2 and B >= 1, or a bin has zero spread (the message names
        the slice and bin).

    Examples
    --------
    >>> from polyequil.artifact_response.vector import max_abs_t
    >>> score, where, per_bin = max_abs_t([[[1.0, 0.0], [2.0, 1.0], [3.0, -1.0]]])
    >>> round(float(score[0]), 6), where.tolist()
    (3.464102, [0])
    """
    d = _differences(differences)
    m = d.shape[1]
    error = d.std(axis=1, ddof=1) / math.sqrt(m)
    flat = np.argwhere(error == 0.0)
    if flat.size:
        t, b = (int(i) for i in flat[0])
        raise ValidationError(
            f"bin {b} of slice {t} has paired differences with zero spread, so "
            "its t is undefined; mask such bins first"
        )
    per_bin: FloatArray = np.abs(d.mean(axis=1)) / error
    where: IntArray = np.argmax(per_bin, axis=1)
    score: FloatArray = np.take_along_axis(per_bin, where[:, None], axis=1)[:, 0]
    return score, where, per_bin


def bonferroni_critical(alpha: float, parents: int, family: int) -> float:
    """Return the two-sided Student t quantile at ``alpha / family``.

    ``t_{M-1}^{-1}(1 - alpha / (2 B))``: a vector of B bins whose largest
    paired ``|t|`` exceeds it is detected with a family-wise false-positive
    probability of at most alpha, for any dependence between bins. At B = 1
    it is the critical value of the scalar paired score.

    Parameters
    ----------
    alpha : float
        The family-wise level, in (0, 1).
    parents : int
        M, at least 2.
    family : int
        B, the bins scored, at least 1.

    Returns
    -------
    float
        The critical value.

    Raises
    ------
    ValidationError
        If an argument is out of range.

    Examples
    --------
    >>> from polyequil.artifact_response.vector import bonferroni_critical
    >>> round(bonferroni_critical(0.0027, 16, 30), 3)
    5.294
    """
    level = _alpha(alpha)
    m = _count(parents, "parents", 2)
    b = _count(family, "family", 1)
    return float(student_t.isf(level / (2.0 * b), m - 1))


def sign_flip_min_parents(alpha: float) -> int:
    """Return the fewest parents at which the sign-flip rule can reach ``alpha``.

    The smallest M >= 2 with ``2^(M - 1) >= 1 / alpha``, so that at least
    one sign pattern besides the identity may lie beyond the observed score.

    Examples
    --------
    >>> from polyequil.artifact_response.vector import sign_flip_min_parents
    >>> sign_flip_min_parents(0.0027)
    10
    """
    level = _alpha(alpha)
    # -log2, not log2(1 / alpha), which overflows below about 5.6e-309 (D-223)
    m = max(2, 1 + math.ceil(-math.log2(level)))
    # the logarithm may round across an integer: settle on floor(alpha n) >= 1;
    # ldexp scales by a power of 2 exactly
    if m > 2 and math.ldexp(level, m - 2) >= 1.0:
        m -= 1
    if math.ldexp(level, m - 1) < 1.0:
        m += 1
    return m


def sign_flip_level(alpha: float, parents: int) -> float:
    """Return the level the sign-flip rule attains, ``floor(alpha n) / n``.

    With ``n = 2^(M - 1)`` sign patterns the test rejects when at most
    ``k = floor(alpha n)`` of them reach the observed score, so its
    false-positive probability is ``k / n <= alpha``: 0 below
    :func:`sign_flip_min_parents`, 1/512 at M = 10 and z = 3, and close to
    alpha only as M grows.

    Examples
    --------
    >>> from polyequil.artifact_response.vector import sign_flip_level
    >>> sign_flip_level(0.0027, 10) * 512
    1.0
    """
    level = _alpha(alpha)
    m = _count(parents, "parents", 2)
    return math.floor(math.ldexp(level, m - 1)) / 2.0 ** (m - 1)


def sign_flip_critical(differences: ArrayLike, alpha: float) -> FloatArray:
    """Return the exact sign-flip critical value of max ``|t|`` per slice.

    Every sign pattern of whole parents, up to a global sign (n =
    2^(M - 1), the identity included), gives a null value of
    ``T = max_b |t_b|``; the critical value is the (k + 1)-th largest, with
    ``k = floor(alpha n)``, so that ``T > critical`` exactly when at most k
    patterns reach the observed T: a test at level ``k / n <= alpha``
    (:func:`sign_flip_level`) for any dependence between bins. Every null
    value within ``SIGN_FLIP_TIE_RTOL`` of the observed T of
    :func:`max_abs_t`, the identity's among them, is set to it, so that the
    identity and any pattern tying with it (a parent that did not move)
    count as reaching it whatever the rounding (D-220).

    Parameters
    ----------
    differences : ArrayLike
        As in :func:`max_abs_t`, with ``sign_flip_min_parents(alpha) <= M
        <= SIGN_FLIP_MAX_PARENTS``.
    alpha : float
        The family-wise level, in (0, 1).

    Returns
    -------
    FloatArray
        The critical value of each slice, shape (T,).

    Raises
    ------
    ValidationError
        As :func:`max_abs_t`; or if alpha is not in (0, 1), or M is outside
        the range above.

    Examples
    --------
    Ten parents whose bins all shift by about 1: the observed T exceeds the
    critical value, since no sign pattern but the identity reaches it.

    >>> import numpy as np
    >>> from polyequil.artifact_response.vector import (
    ...     max_abs_t, sign_flip_critical,
    ... )
    >>> d = 1.0 + 0.1 * np.random.default_rng(0).standard_normal((1, 10, 3))
    >>> bool(max_abs_t(d)[0][0] > sign_flip_critical(d, 0.0027)[0])
    True
    """
    level = _alpha(alpha)
    observed = max_abs_t(differences)[0]
    d = _differences(differences)
    m = d.shape[1]
    least = sign_flip_min_parents(level)
    if m < least:
        raise ValidationError(
            f"sign_flip needs M = {least} parents or more at alpha = {level:g} "
            f"(2^(M - 1) >= 1 / alpha), got M = {m}"
        )
    if m > SIGN_FLIP_MAX_PARENTS:
        raise ValidationError(
            f"sign_flip enumerates patterns of at most {SIGN_FLIP_MAX_PARENTS} "
            f"parents, got M = {m}"
        )
    n = 1 << (m - 1)
    k = math.floor(level * n)
    critical = np.empty(d.shape[0])
    for t in range(d.shape[0]):
        null = _null_scores(d[t])
        # the identity (row 0) and any pattern tying with it become the
        # observed score itself, so each counts as reaching it
        tie = np.abs(null - observed[t]) <= SIGN_FLIP_TIE_RTOL * observed[t]
        null[tie] = observed[t]
        critical[t] = -np.partition(-null, k)[k]
    return critical


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _differences(differences: ArrayLike) -> FloatArray:
    """Return the differences as a (T, M, B) float array; validate."""
    try:
        array = np.asarray(differences)
    except (TypeError, ValueError):  # D-367: ragged; refused below as dtype object
        array = np.asarray(None)
    if array.dtype.kind not in "iuf":
        raise ValidationError(f"differences must be real numbers, got {array.dtype}")
    if array.ndim != 3:
        raise ValidationError(
            f"differences must have shape (T, M, B), got shape {array.shape}"
        )
    if array.shape[1] < 2:
        raise ValidationError(f"need at least 2 parents, got {array.shape[1]}")
    if array.shape[2] < 1:
        raise ValidationError("differences need at least one bin")
    if not np.all(np.isfinite(array)):
        raise ValidationError("differences must be finite")
    return np.asarray(array, dtype=np.float64)


def _null_scores(d: FloatArray) -> FloatArray:
    """Return max ``|t|`` of every sign pattern of one (M, B) slice, identity first."""
    m, b = d.shape
    u = d / np.sqrt(np.sum(d * d, axis=0))
    n = 1 << (m - 1)
    out = np.empty(n)
    bits = np.arange(m - 1)
    # Two (rows, B) buffers, reused: memory is bounded by elements, whatever
    # B (D-222); at most 2^19 chunks, one pattern each, when B is huge.
    size = min(n, max(1, SIGN_FLIP_CHUNK_ELEMENTS // b))
    s_buffer, q_buffer = np.empty((size, b)), np.empty((size, b))
    for start in range(0, n, size):
        rows = np.arange(start, min(start + size, n))
        signs = np.ones((rows.size, m))
        signs[:, 1:] = 1.0 - 2.0 * ((rows[:, None] >> bits) & 1)  # parent 0 fixed
        s, q = s_buffer[: rows.size], q_buffer[: rows.size]
        np.matmul(signs, u, out=s)
        # |t| = |s| sqrt(M - 1) / sqrt(M - s^2); |s| <= sqrt(M) by
        # Cauchy-Schwarz, equality needing zero spread
        np.multiply(s, s, out=q)
        np.subtract(m, q, out=q)
        np.maximum(q, 1e-300, out=q)
        np.sqrt(q, out=q)
        np.abs(s, out=s)
        np.divide(s, q, out=s)
        out[rows] = s.max(axis=1) * math.sqrt(m - 1)
    return out


def _alpha(alpha: float) -> float:
    """Return alpha as a float; raise unless a real number in (0, 1)."""
    number = isinstance(alpha, int | float | np.floating) and not isinstance(
        alpha, bool
    )
    if not number or not 0.0 < float(alpha) < 1.0:
        raise ValidationError(f"alpha must be in (0, 1), got {alpha!r}")
    return float(alpha)


def _count(value: int, name: str, least: int) -> int:
    """Return ``value`` as an int; raise unless an integer of at least ``least``."""
    if not is_int(value) or value < least:
        raise ValidationError(f"{name} must be an int >= {least}, got {value!r}")
    return int(value)
