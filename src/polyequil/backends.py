"""
The array-namespace switch between NumPy (CPU) and CuPy (CUDA GPU).

Kernels that can run on a GPU take ``backend: str`` and do their array work
through the namespace :func:`array_namespace` returns, so one code path serves
both devices (``docs/design.md`` section 5.4). CuPy is imported lazily: it is
not a dependency of the package, and a requested backend that cannot run
raises :class:`~polyequil.errors.BackendUnavailableError`; nothing ever falls
back to the CPU (AGENTS.md rule 4). Results return to the host through
:func:`to_numpy`. The CPU/GPU tolerance is
:data:`polyequil.conventions.GPU_TOLERANCE`.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import contextlib
import importlib
from collections.abc import Iterator
from typing import Any, Protocol, cast

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil.errors import BackendUnavailableError, PolyequilError, ValidationError

# ============================================================
# CONSTANTS
# ============================================================

BACKENDS: tuple[str, ...] = ("numpy", "cupy")
_CUPY_INSTALL_HINT: str = (
    "install the CuPy wheel for the machine's CUDA version, e.g. "
    "`uv pip install cupy-cuda12x`"
)

# ============================================================
# TYPES
# ============================================================


class ArrayNamespace(Protocol):
    """The functions a backend kernel may call: the subset NumPy and CuPy share.

    Kernels are type-checked against this protocol, so a call outside it (one
    that might exist in NumPy only) is a mypy error. Arrays are ``Any``: a
    device array has no NumPy type.
    """

    def asarray(self, a: Any, dtype: Any = None) -> Any:
        """Return ``a`` as an array on this backend's device."""

    def exp(self, x: Any, /) -> Any:
        """Return the elementwise exponential."""

    def outer(self, a: Any, b: Any, /) -> Any:
        """Return the outer product of two vectors."""

    def arange(self, start: int, stop: int, /) -> Any:
        """Return the integers ``start, ..., stop - 1``."""

    def zeros(self, shape: tuple[int, ...], dtype: Any = None) -> Any:
        """Return an array of zeros."""

    def empty(self, shape: tuple[int, ...], dtype: Any = None) -> Any:
        """Return an uninitialised array."""


# ============================================================
# PUBLIC API
# ============================================================


def array_namespace(backend: str) -> ArrayNamespace:
    """Return the array module of ``backend``, checking that it can run.

    Parameters
    ----------
    backend : str
        One of :data:`BACKENDS`: ``"numpy"`` (CPU) or ``"cupy"`` (CUDA GPU).

    Returns
    -------
    ArrayNamespace
        The ``numpy`` or ``cupy`` module.

    Raises
    ------
    ValidationError
        If ``backend`` is not one of :data:`BACKENDS`.
    BackendUnavailableError
        If ``backend`` is ``"cupy"`` and CuPy cannot be imported, the CUDA
        device query fails, or it finds no device. Never falls back to NumPy.

    Examples
    --------
    >>> import numpy as np
    >>> from polyequil.backends import array_namespace
    >>> array_namespace("numpy") is np
    True
    >>> array_namespace("torch")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: backend must be one of (...), got 'torch'
    """
    if not isinstance(backend, str) or backend not in BACKENDS:
        raise ValidationError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend == "numpy":
        return cast(ArrayNamespace, np)
    return _cupy()


def to_numpy(array: Any) -> NDArray[Any]:
    """Return a host NumPy array: ``array`` itself, or the host copy of a device one.

    Parameters
    ----------
    array : numpy.ndarray or device array
        Exactly a ``numpy.ndarray`` (subclasses and NumPy scalars are refused),
        or an array with a ``get()`` method returning its host copy (a CuPy
        array).

    Returns
    -------
    numpy.ndarray
        ``array`` unchanged when it is already a NumPy array.

    Raises
    ------
    ValidationError
        If ``array`` is neither a NumPy array nor a device array.

    Examples
    --------
    >>> import numpy as np
    >>> from polyequil.backends import to_numpy
    >>> host = np.arange(3.0)
    >>> to_numpy(host) is host
    True
    """
    if type(array) is np.ndarray:
        return array
    get = getattr(array, "get", None)
    if not callable(get):
        raise ValidationError(
            f"expected a NumPy or device array, got {type(array).__name__}"
        )
    host = get()
    if not isinstance(host, np.ndarray):
        raise ValidationError(
            f"{type(array).__name__}.get() returned {type(host).__name__}, "
            "not a NumPy array"
        )
    return host


@contextlib.contextmanager
def device_errors(backend: str) -> Iterator[None]:
    """Re-raise a device failure inside the block as ``BackendUnavailableError``.

    The availability check cannot foresee every failure: a device can run out
    of memory, or a CUDA library (NVRTC, cuBLAS) can fail to load at the first
    kernel. Such an error from the ``backend`` computation is raised as a
    package error that keeps the original as its cause. Package errors pass
    unchanged, and so does everything on the ``"numpy"`` backend.

    Parameters
    ----------
    backend : str
        The backend the block computes on.

    Yields
    ------
    None
        Run the device computation inside the ``with`` block.

    Raises
    ------
    BackendUnavailableError
        If the block raises anything but a package error on a device backend.

    Examples
    --------
    >>> from polyequil.backends import device_errors
    >>> with device_errors("cupy"):  # doctest: +ELLIPSIS
    ...     raise MemoryError("out of memory")
    Traceback (most recent call last):
    ...
    polyequil.errors.BackendUnavailableError: backend 'cupy' failed on the device (...)
    """
    try:
        yield
    except PolyequilError:
        raise
    except Exception as exc:
        if backend == "numpy":
            raise
        raise BackendUnavailableError(
            f"backend {backend!r} failed on the device ({type(exc).__name__}: {exc})"
        ) from exc


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _cupy() -> ArrayNamespace:
    """Import CuPy and check that it sees a CUDA device; raise if either fails."""
    try:
        module = importlib.import_module("cupy")
    except Exception as exc:  # ImportError, or a CUDA library that fails to load
        raise BackendUnavailableError(
            f"backend 'cupy' is unavailable: CuPy could not be imported "
            f"({type(exc).__name__}: {exc}); {_CUPY_INSTALL_HINT}"
        ) from exc
    try:
        count = int(module.cuda.runtime.getDeviceCount())
    except Exception as exc:  # CuPy raises CUDARuntimeError without a driver
        raise BackendUnavailableError(
            f"backend 'cupy' is unavailable: the CUDA device query failed "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    if count < 1:
        raise BackendUnavailableError(
            "backend 'cupy' is unavailable: CuPy found no CUDA device "
            f"(getDeviceCount() = {count})"
        )
    return cast(ArrayNamespace, module)
