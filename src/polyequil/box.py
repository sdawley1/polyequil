"""
Orthorhombic periodic simulation box.

Reduced from heteromorph's ``cell.py``/``domain.py``: MD boxes here are
orthorhombic, so triclinic lattice reduction is dropped and the minimum image
is closed-form. Conventions are in :mod:`polyequil.conventions`.

Sam Dawley
10/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from dataclasses import dataclass
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil._arrays import frozen_array
from polyequil.conventions import SPATIAL_DIMENSION
from polyequil.errors import ValidationError

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True, eq=False)
class Box:
    """A periodic orthorhombic box ``[lo, lo + lengths)`` in three dimensions."""

    lo: FloatArray
    lengths: FloatArray

    def __post_init__(self) -> None:
        dim = (SPATIAL_DIMENSION,)
        lo = frozen_array(
            self.lo, name="box lo", dtype=np.float64, shape=dim, finite=True
        )
        lengths = frozen_array(
            self.lengths, name="box lengths", dtype=np.float64, shape=dim, finite=True
        )
        if np.any(lengths <= 0.0):
            raise ValidationError(f"box lengths must be positive, got {lengths}")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "lengths", lengths)

    @classmethod
    def from_bounds(cls, lo: ArrayLike, hi: ArrayLike) -> "Box":
        """Build a box from its lower and upper corners.

        Parameters
        ----------
        lo : ArrayLike
            Lower corner, shape (3,), in sigma.
        hi : ArrayLike
            Upper corner, shape (3,), in sigma; every component must exceed
            the matching component of ``lo``.

        Returns
        -------
        Box
            The box ``[lo, hi)`` with ``lengths = hi - lo``.

        Raises
        ------
        ValidationError
            If either corner is not shape (3,) or is not finite, or if any
            component of ``hi`` is not greater than ``lo``.
        ValueError
            If ``lo`` and ``hi`` cannot be broadcast together (raised by
            NumPy before validation).

        Examples
        --------
        A box from a LAMMPS-style ``xlo xhi`` header:

        >>> box = Box.from_bounds([-2.0, -2.0, -2.0], [2.0, 2.0, 2.0])
        >>> box.lengths.tolist(), box.volume
        ([4.0, 4.0, 4.0], 64.0)
        """
        lo_array = np.asarray(lo, dtype=np.float64)
        return cls(lo=lo_array, lengths=np.asarray(hi, dtype=np.float64) - lo_array)

    @property
    def hi(self) -> FloatArray:
        """Return the upper corner ``lo + lengths``."""
        return self.lo + self.lengths

    @property
    def volume(self) -> float:
        """Return the box volume."""
        return float(np.prod(self.lengths))

    def to_fractional(self, positions: ArrayLike) -> FloatArray:
        """Return fractional coordinates ``(x - lo) / L`` (not wrapped)."""
        return (_points(positions) - self.lo) / self.lengths

    def to_cartesian(self, fractional: ArrayLike) -> FloatArray:
        """Return Cartesian coordinates ``lo + s * L``."""
        return self.lo + _points(fractional) * self.lengths

    def image_flags(self, positions: ArrayLike) -> IntArray:
        """Return the integer image of each position: ``floor((x - lo) / L)``."""
        return np.floor(self.to_fractional(positions)).astype(np.int64)

    def wrap(self, positions: ArrayLike) -> FloatArray:
        """Return positions mapped into the primary cell ``[lo, lo + L)``.

        Each coordinate is shifted by a whole number of box lengths, so
        wrapping is idempotent and leaves positions already inside the box
        unchanged, to within an ulp of the box: the round trip through
        fractional coordinates can move a point by one ulp (D-238). Where
        rounding in ``lo + f L`` would land a coordinate on ``lo + L``
        itself, it is returned as the largest float below ``lo + L``, an
        error of one ulp. A non-finite coordinate stays NaN
        (or becomes NaN) rather than raising.

        Parameters
        ----------
        positions : ArrayLike
            Cartesian positions in sigma, any shape whose last axis has
            length 3, such as (n_atoms, 3).

        Returns
        -------
        FloatArray
            Wrapped positions, same shape as ``positions``, with every finite
            coordinate in ``[lo, lo + L)``.

        Raises
        ------
        ValidationError
            If the last axis of ``positions`` does not have length 3.

        Examples
        --------
        Beads that left a box of side 4 through opposite faces come back in:

        >>> box = Box(lo=[0.0, 0.0, 0.0], lengths=[4.0, 4.0, 4.0])
        >>> box.wrap([[5.0, -1.0, 2.0]]).tolist()
        [[1.0, 3.0, 2.0]]
        """
        fractional = self.to_fractional(positions)
        fractional -= np.floor(fractional)
        # floor() can leave exactly 1.0 when x is a hair below lo.
        fractional[fractional >= 1.0] = 0.0
        # A fraction just below 1 can still round onto hi in lo + f L; such a
        # coordinate is stored one ulp below hi (D-097). NaN passes through.
        return np.minimum(self.to_cartesian(fractional), np.nextafter(self.hi, self.lo))

    def minimum_image(self, separations: ArrayLike) -> FloatArray:
        """Return the nearest periodic image of each separation vector.

        Each component is mapped into ``[-L/2, L/2)``; a separation of
        exactly ``+L/2`` maps to ``-L/2`` (the tie rule in
        :mod:`polyequil.conventions`). A non-finite component becomes NaN
        rather than raising.

        Parameters
        ----------
        separations : ArrayLike
            Separation vectors ``r_j - r_i`` in sigma, any shape whose last
            axis has length 3.

        Returns
        -------
        FloatArray
            Minimum-image separations, same shape as ``separations``.

        Raises
        ------
        ValidationError
            If the last axis of ``separations`` does not have length 3.

        Examples
        --------
        In a box of side 4, a separation of 3 is closer as -1 through the
        boundary, and the tie at 2 maps to -2:

        >>> box = Box(lo=[0.0, 0.0, 0.0], lengths=[4.0, 4.0, 4.0])
        >>> box.minimum_image([[3.0, -3.0, 2.0]]).tolist()
        [[-1.0, 1.0, -2.0]]
        """
        d = _points(separations)
        return d - self.lengths * np.floor(d / self.lengths + 0.5)

    def __eq__(self, other: object) -> bool:
        """Return whether two boxes have identical corners and lengths."""
        if not isinstance(other, Box):
            return NotImplemented
        return bool(
            np.array_equal(self.lo, other.lo)
            and np.array_equal(self.lengths, other.lengths)
        )

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild through the constructor so arrays come back read-only."""
        return (type(self), (self.lo, self.lengths))


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _points(values: ArrayLike) -> FloatArray:
    """Return a float64 array whose last axis is the spatial dimension."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0 or array.shape[-1] != SPATIAL_DIMENSION:
        raise ValidationError(
            f"last axis must have length {SPATIAL_DIMENSION}, got shape {array.shape}"
        )
    return array
