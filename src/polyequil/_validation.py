"""
Argument checks shared across the package: counts, real numbers, real arrays.

A bool is never a count or a real number here, though Python makes ``True``
an int equal to 1. ``numpy=True`` (the default) also accepts NumPy integer
and floating scalars; complex NumPy scalars are refused, since
``np.number`` would admit them and ``float()`` drops the imaginary part
(D-365). Neither is ``np.timedelta64``, though NumPy makes it a signed
integer: a duration with a unit is not a count or a reduced-unit number
(D-371). Each check raises :class:`~polyequil.errors.ValidationError` with
a message naming the bad value; callers whose messages differ use the
predicates :func:`is_int` and :func:`is_real` and raise their own.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
from typing import Any, Literal, TypeGuard, overload

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil.errors import ValidationError

# ============================================================
# CONSTANTS
# ============================================================

# Subclasses of int or np.integer that are not numbers here: True is 1, and
# np.timedelta64 subclasses np.signedinteger (D-371).
_NOT_NUMBERS = (bool, np.timedelta64)

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]

# ============================================================
# PUBLIC API
# ============================================================


@overload
def is_int(value: object, *, numpy: Literal[False]) -> TypeGuard[int]: ...
@overload
def is_int(
    value: object, *, numpy: bool = True
) -> TypeGuard[int | np.integer[Any]]: ...
def is_int(value: object, *, numpy: bool = True) -> bool:
    """Return whether ``value`` is an integer and not a bool.

    Parameters
    ----------
    value : object
        The value to test.
    numpy : bool
        Whether a NumPy integer scalar counts; if False only a Python int does.

    Returns
    -------
    bool
        True for an int (or a NumPy integer, with ``numpy``), False otherwise;
        False for a bool and for ``np.timedelta64``.

    Examples
    --------
    >>> import numpy as np
    >>> is_int(3), is_int(True), is_int(np.int64(3)), is_int(np.int64(3), numpy=False)
    (True, False, True, False)
    >>> is_int(np.timedelta64(3, "s"))
    False
    """
    kinds = (int, np.integer) if numpy else int
    return isinstance(value, kinds) and not isinstance(value, _NOT_NUMBERS)


@overload
def is_real(value: object, *, numpy: Literal[False]) -> TypeGuard[float]: ...
@overload
def is_real(
    value: object, *, numpy: bool = True
) -> TypeGuard[float | np.integer[Any] | np.floating[Any]]: ...
def is_real(value: object, *, numpy: bool = True) -> bool:
    """Return whether ``value`` is a real number (an int or a float), not a bool.

    Parameters
    ----------
    value : object
        The value to test.
    numpy : bool
        Whether NumPy integer and floating scalars count; if False only a
        Python int or float does (``np.float64`` subclasses float, so it does).

    Returns
    -------
    bool
        True for a real number, False for a bool, a complex number, an
        ``np.timedelta64``, or any other type. NaN and infinity are real
        numbers here.

    Examples
    --------
    >>> import numpy as np
    >>> is_real(2.5), is_real(np.float32(2.5)), is_real(np.complex128(2.5))
    (True, True, False)
    """
    kinds = (int, float, np.integer, np.floating) if numpy else (int, float)
    return isinstance(value, kinds) and not isinstance(value, _NOT_NUMBERS)


def check_int(value: object, name: str, *, least: int) -> int:
    """Return ``value`` as an int; raise unless an integer of at least ``least``.

    Parameters
    ----------
    value : object
        A Python or NumPy integer; a bool is refused.
    name : str
        The argument's name, for the message.
    least : int
        The smallest accepted value.

    Returns
    -------
    int
        ``value`` as a Python int.

    Raises
    ------
    ValidationError
        If ``value`` is not an integer or is below ``least``.

    Examples
    --------
    >>> check_int(3, "nodes", least=2)
    3
    >>> check_int(True, "nodes", least=0)
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: nodes must be an integer of at least 0, got True
    """
    if not is_int(value) or value < least:
        raise ValidationError(
            f"{name} must be an integer of at least {least}, got {value!r}"
        )
    return int(value)


def positive_real(value: object, name: str, *, numpy: bool = True) -> float:
    """Return ``value`` as a float; raise unless a positive, finite real number.

    Parameters
    ----------
    value : object
        A real number (see :func:`is_real`).
    name : str
        The argument's name, for the message.
    numpy : bool
        Passed to :func:`is_real`.

    Returns
    -------
    float
        ``value`` as a float.

    Raises
    ------
    ValidationError
        If ``value`` is not a real number, is not above 0, or is not finite
        (an int beyond the float range included, D-366).

    Examples
    --------
    >>> positive_real(2, "k_fit")
    2.0
    >>> positive_real(float("inf"), "k_fit")
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: k_fit must be positive and finite, got inf
    """
    try:
        number = float(value) if is_real(value, numpy=numpy) else math.nan
    except OverflowError:
        number = math.inf
    if not (math.isfinite(number) and number > 0.0):
        raise ValidationError(f"{name} must be positive and finite, got {value!r}")
    return number


def real_array(values: ArrayLike, name: str, *, finite: bool = False) -> FloatArray:
    """Return ``values`` as a float array; raise unless they are real numbers.

    Booleans, complex numbers, strings, ``None``, and ragged nesting are
    refused rather than coerced (NumPy would turn ``"1"`` into 1.0 and drop an
    imaginary part with only a warning; D-007).

    Parameters
    ----------
    values : ArrayLike
        Numbers of any shape.
    name : str
        The argument's name, for the message.
    finite : bool
        Whether NaN and infinity are refused too.

    Returns
    -------
    FloatArray
        The values as float64, of the input's shape.

    Raises
    ------
    ValidationError
        If the values are not real numbers, or, with ``finite``, one is not
        finite.

    Examples
    --------
    >>> real_array([1, 2.5], "x").tolist()
    [1.0, 2.5]
    >>> real_array([True], "x")
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: x must be real numbers, got [True]
    """
    try:
        array = np.asarray(values)
    except (TypeError, ValueError):
        array = np.asarray(None)
    if array.dtype.kind not in "iuf":
        raise ValidationError(f"{name} must be real numbers, got {values!r}")
    result = np.asarray(array, dtype=np.float64)
    if finite and not np.all(np.isfinite(result)):
        raise ValidationError(f"every value of {name} must be finite")
    return result


def check_threads(threads: int) -> None:
    """Reject a thread count that is not a positive Python int."""
    if not is_int(threads, numpy=False) or threads < 1:
        raise ValidationError(f"threads must be a positive int, got {threads!r}")


def check_bin_count(n_bins: int, name: str = "n_bins") -> None:
    """Reject a bin count that is not a positive int (a bool included)."""
    if not is_int(n_bins):
        raise ValidationError(f"{name} must be an int, got {n_bins!r}")
    if n_bins < 1:
        raise ValidationError(f"{name} must be >= 1, got {n_bins}")
