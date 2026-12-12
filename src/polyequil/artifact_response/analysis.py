"""
Score the branched artifact runs of WP8 and find each diagnostic's lambda*.

Every artifact level and both lambda = 0 branches grow from the same M parent
frames (``polyequil.artifact_response``), so the branches of one parent share
its slow conformation. Each diagnostic is therefore scored by the per-parent
differences from the first lambda = 0 branch, ``zero0``
(:func:`polyequil.indices.paired_estimate`), and the second, ``zero1``, is
the false-positive control (``conventions.ARTIFACT_CONTROL``,
``conventions.DETECTION_PAIRED_SCORE``). The score is then a paired t
statistic with M - 1 degrees of freedom, and a factor or offset that every
branch of a parent shares, such as a response measured once (kappa_T, chi),
cancels from it (DEFECTS.md D-060). lambda* is in nominal lambda.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil.conventions import DETECTION_Z
from polyequil.errors import ValidationError
from polyequil.indices import Detection, Estimate, detection_threshold, paired_estimate

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]

# ============================================================
# PUBLIC API
# ============================================================


def paired_detection(
    levels: ArrayLike,
    base: ArrayLike,
    control: ArrayLike,
    amplitudes: ArrayLike,
    *,
    z: float = DETECTION_Z,
) -> Detection:
    """Return lambda* of one diagnostic from per-parent values of every branch.

    The control and each level are scored by their per-parent differences
    from ``base`` (:func:`~polyequil.indices.paired_estimate`), against an
    exact zero reference with M replicas on both sides, so each score is the
    paired t statistic and its critical value the Student t quantile with
    M - 1 degrees of freedom (``conventions.DETECTION_PAIRED_SCORE``).

    Parameters
    ----------
    levels : ArrayLike
        The artifact levels, shape ``(L, T, M, *S)``: level ``l``, time slice
        or window ``t``, parent ``i``. Parent ``i`` must be the same parent
        frame in every branch, and appear once.
    base : ArrayLike
        The first lambda = 0 branch (``zero0``), the reference every level is
        paired with, shape ``(T, M, *S)``.
    control : ArrayLike
        The second lambda = 0 branch (``zero1``), with its own seeds, scored
        like a level: the false-positive control. Shape ``(T, M, *S)``.
    amplitudes : ArrayLike
        The nominal amplitude of each level, shape (L,), positive, finite and
        distinct, in any order.
    z : float, optional
        As in :func:`~polyequil.indices.detection_threshold`.

    Returns
    -------
    Detection
        With amplitudes ``[0, *sorted(amplitudes)]``; row 0 is the control.

    Raises
    ------
    ValidationError
        If the shapes do not match as above, there are fewer than two
        parents, any value is not a finite real number, an amplitude is not
        positive and finite, the amplitudes repeat, ``z`` is not positive and
        finite, or a branch's per-parent differences from ``base`` have no
        spread (its standard error is zero).

    Examples
    --------
    Four parents; the level adds 1, 2, 3 and 6 to its parents' values, so
    its score is the paired t of mean 3 and standard error sqrt(14/3) / 2:

    >>> import numpy as np
    >>> from polyequil.artifact_response.analysis import paired_detection
    >>> base = np.array([[0.0, 1.0, -1.0, 2.0]])
    >>> control = base + np.array([0.1, -0.1, 0.2, -0.2])
    >>> level = base + np.array([1.0, 2.0, 3.0, 6.0])
    >>> result = paired_detection(level[None], base, control, [0.5])
    >>> round(float(result.score[1, 0]), 6), result.lambda_star.tolist()
    (2.77746, [inf])
    """
    stack, reference, spare, amplitude = _branches(levels, base, control, amplitudes)
    parents = reference.shape[1]
    return detection_threshold(
        _paired_estimates(stack, reference, spare),
        np.concatenate([[0.0], amplitude]),
        reference=Estimate(np.zeros(()), np.zeros(())),
        replicas=parents,
        reference_replicas=parents,
        z=z,
    )


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _branches(
    levels: ArrayLike, base: ArrayLike, control: ArrayLike, amplitudes: ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return the branches and amplitudes as float arrays; validate their shapes."""
    reference = _real(base, "base")
    spare = _real(control, "control")
    stack = _real(levels, "levels")
    amplitude = _real(amplitudes, "amplitudes", finite=False)
    if reference.ndim < 2 or spare.shape != reference.shape:
        raise ValidationError(
            f"base {reference.shape} and control {spare.shape} must have one "
            "shape (T, M, ...)"
        )
    if stack.ndim < 1 or stack.shape[1:] != reference.shape:
        raise ValidationError(
            f"levels must have shape (L, *{reference.shape}), got {stack.shape}"
        )
    if amplitude.ndim != 1 or amplitude.size != stack.shape[0]:
        raise ValidationError(
            f"{amplitude.size} amplitudes for {stack.shape[0]} levels"
        )
    if not np.all(np.isfinite(amplitude)) or np.any(amplitude <= 0.0):
        raise ValidationError(
            f"every level's amplitude must be positive and finite, got "
            f"{amplitude.tolist()}"
        )
    return stack, reference, spare, amplitude


def _paired_estimates(
    levels: FloatArray, base: FloatArray, control: FloatArray
) -> list[Estimate]:
    """Return the control's and each level's paired difference from ``base``."""
    return [paired_estimate(branch, base) for branch in (control, *levels)]


def _real(values: ArrayLike, name: str, *, finite: bool = True) -> FloatArray:
    """Return ``values`` as a float array; raise unless (finite) real numbers."""
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValidationError(f"{name} must be real numbers, got dtype {array.dtype}")
    if finite and not np.all(np.isfinite(array)):
        raise ValidationError(f"{name} must be finite")
    return np.asarray(array, dtype=np.float64)
