"""
The C++ kernel of the aligning field, called from Python through ctypes.

``fix_orient_field/orient_kernel.cpp`` holds the per-segment arithmetic of
``fix orient/field`` with no LAMMPS header, behind a C ABI
(``orient_kernel.h``). This module compiles that one file into a shared
library with the system C++ compiler (:func:`build_kernel`), loads it with
:mod:`ctypes` (:func:`load_kernel`), and calls it on NumPy arrays
(:meth:`OrientKernel.segment_forces`). The test suite uses it to check the
C++ of the LAMMPS fix against the Python reference ``field.py`` without a
LAMMPS executable.

polyequil stays a pure-Python wheel: the library is built on demand, like
the LAMMPS plugin, and nothing falls back to Python when there is no
compiler; :func:`build_kernel` raises instead.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil.errors import PolyequilError, ValidationError
from polyequil.orientational_susceptibility.field import unit_direction

# ============================================================
# CONSTANTS
# ============================================================

# The C++ source shared with fix orient/field.
KERNEL_SOURCE: Path = Path(__file__).parent / "fix_orient_field" / "orient_kernel.cpp"

# Compilers tried in order when neither the argument nor $CXX names one.
COMPILERS: tuple[str, ...] = ("c++", "clang++", "g++")

# No -ffast-math: the kernel must keep IEEE arithmetic to match field.py.
COMPILE_FLAGS: tuple[str, ...] = ("-std=c++17", "-O2", "-fPIC", "-shared")

_LIBRARY_NAME = "liborient_kernel" + (".dylib" if sys.platform == "darwin" else ".so")
_DOUBLES = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]


class OrientKernel:
    """The loaded kernel library, with typed calls; made by :func:`load_kernel`.

    Parameters
    ----------
    library : ctypes.CDLL
        The library, with ``argtypes`` and ``restype`` of ``orient_segments``
        already set.
    path : Path
        The file it was loaded from.

    Raises
    ------
    ValidationError
        If ``library`` is not a ``ctypes.CDLL``.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from polyequil.orientational_susceptibility.native import (
    ...     OrientKernel, build_kernel, load_kernel)
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     kernel = load_kernel(build_kernel(Path(tmp)))
    >>> isinstance(kernel, OrientKernel)
    True
    """

    __slots__ = ("_library", "path")

    def __init__(self, library: ctypes.CDLL, path: Path) -> None:
        if not isinstance(library, ctypes.CDLL):
            raise ValidationError(f"library must be a ctypes.CDLL, got {library!r}")
        self._library = library
        self.path = Path(path)

    def segment_forces(
        self, spans: ArrayLike, direction: ArrayLike, strength: float
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return the field's force, energy and orientation products per segment.

        Parameters
        ----------
        spans : ArrayLike
            Separations ``x_last - x_first`` of the segments, shape (S, 3), in
            sigma, already minimum-imaged; finite and non-zero.
        direction : ArrayLike
            Field axis n, shape (3,); normalized here.
        strength : float
            Field strength h, in epsilon; either sign.

        Returns
        -------
        tuple[FloatArray, FloatArray, FloatArray]
            The force on each segment's last bead, shape (S, 3), in
            epsilon/sigma (the first bead gets the opposite); the energy
            ``-h P2(u . n)`` of each segment, shape (S,), in epsilon; and the
            products ``u_a u_b`` of its unit vector, shape (S, 6), in the
            order of ``field.TENSOR_COMPONENTS``.

        Raises
        ------
        ValidationError
            If ``spans`` is not a non-empty finite (S, 3) array, ``direction``
            is not a non-zero finite 3-vector, ``strength`` is not a finite
            number, or a segment has zero length.

        Examples
        --------
        A segment along x in a field along z: ``P2 = -1/2``, no force.

        >>> import tempfile
        >>> from pathlib import Path
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     kernel = load_kernel(build_kernel(Path(tmp)))
        ...     force, energy, uu = kernel.segment_forces(
        ...         [[1.0, 0.0, 0.0]], [0, 0, 1], 0.2)
        >>> force.tolist(), energy.tolist(), uu[0, :3].tolist()
        ([[0.0, 0.0, 0.0]], [0.1], [1.0, 0.0, 0.0])
        """
        del_, axis, h = _checked_inputs(spans, direction, strength)
        count = del_.shape[0]
        force = np.empty((count, 3))
        energy = np.empty(count)
        products = np.empty((count, 6))
        done = self._library.orient_segments(
            count, del_, axis, h, force, energy, products
        )
        if done != count:
            raise ValidationError(
                f"spans: segment {done} has zero length; its orientation is undefined"
            )
        return force, energy, products


# ============================================================
# PUBLIC API
# ============================================================


def default_compiler() -> str | None:
    """Return ``$CXX``, else the first of :data:`COMPILERS` on PATH, else None."""
    named = os.environ.get("CXX")
    if named:
        return named
    for name in COMPILERS:
        found = shutil.which(name)
        if found is not None:
            return found
    return None


def build_kernel(build_dir: Path, *, compiler: str | None = None) -> Path:
    """Compile :data:`KERNEL_SOURCE` into a shared library in ``build_dir``.

    Parameters
    ----------
    build_dir : Path
        Directory for the library; created if missing.
    compiler : str | None
        C++ compiler command; :func:`default_compiler` when None.

    Returns
    -------
    Path
        The library, ``liborient_kernel.so`` (``.dylib`` on macOS).

    Raises
    ------
    ValidationError
        If ``build_dir`` exists and is not a directory.
    PolyequilError
        If there is no compiler, it cannot be run, or the compilation fails;
        the message gives the command and the compiler's error output.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     build_kernel(Path(tmp)).name.startswith("liborient_kernel")
    True
    """
    build_dir = Path(build_dir)
    if build_dir.exists() and not build_dir.is_dir():
        raise ValidationError(f"build_dir {build_dir} exists and is not a directory")
    command = compiler if compiler is not None else default_compiler()
    if command is None:
        raise PolyequilError(
            "no C++ compiler to build the orient kernel: set CXX or put one of "
            f"{', '.join(COMPILERS)} on PATH"
        )
    build_dir.mkdir(parents=True, exist_ok=True)
    library = build_dir / _LIBRARY_NAME
    args = [command, *COMPILE_FLAGS, "-o", str(library), str(KERNEL_SOURCE)]
    try:
        done = subprocess.run(args, capture_output=True, text=True, check=False)
    except OSError as error:
        raise PolyequilError(f"cannot run {' '.join(args)}: {error}") from error
    if done.returncode != 0:
        raise PolyequilError(
            f"{' '.join(args)} failed with exit status {done.returncode}:\n"
            f"{done.stderr.strip()}"
        )
    return library


def load_kernel(path: Path) -> OrientKernel:
    """Load a library built by :func:`build_kernel` and declare its C types.

    Parameters
    ----------
    path : Path
        The shared library.

    Returns
    -------
    OrientKernel
        The library, ready to call.

    Raises
    ------
    ValidationError
        If ``path`` does not exist.
    PolyequilError
        If it is not a loadable library or lacks ``orient_segments``.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     kernel = load_kernel(build_kernel(Path(tmp)))
    >>> kernel.path.suffix in (".so", ".dylib")
    True
    """
    path = Path(path)
    if not path.is_file():
        raise ValidationError(f"no such file: kernel library {path}")
    try:
        library = ctypes.CDLL(str(path))
    except OSError as error:
        raise PolyequilError(f"cannot load {path} as a library: {error}") from error
    try:
        function = library.orient_segments
    except AttributeError as error:
        raise PolyequilError(f"{path} has no function orient_segments") from error
    function.argtypes = [ctypes.c_size_t, _DOUBLES, _DOUBLES, ctypes.c_double]
    function.argtypes += [_DOUBLES, _DOUBLES, _DOUBLES]
    function.restype = ctypes.c_size_t
    return OrientKernel(library, path)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _checked_inputs(
    spans: ArrayLike, direction: ArrayLike, strength: float
) -> tuple[FloatArray, FloatArray, float]:
    """Return C-contiguous float64 spans, the unit axis and h, or raise."""
    del_ = np.ascontiguousarray(spans, dtype=np.float64)
    if del_.ndim != 2 or del_.shape[1] != 3 or del_.shape[0] == 0:
        raise ValidationError(f"spans must have shape (S, 3), S >= 1, got {del_.shape}")
    if not np.all(np.isfinite(del_)):
        raise ValidationError("spans must be finite")
    try:
        axis = np.ascontiguousarray(unit_direction(direction))
    except ValueError as error:
        raise ValidationError(str(error)) from error
    if isinstance(strength, bool) or not isinstance(
        strength, (int, float, np.floating)
    ):
        raise ValidationError(f"strength must be a real number, got {strength!r}")
    if not np.isfinite(strength):
        raise ValidationError(f"strength must be finite, got {strength!r}")
    return del_, axis, float(strength)
