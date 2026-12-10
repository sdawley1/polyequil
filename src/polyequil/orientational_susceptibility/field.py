"""
The aligning field of the orientational susceptibility, and its LAMMPS hooks.

The field is ``U = -h sum_s P2(u_s . n)`` over the segments of every chain,
of one bond by default (``conventions.ALIGNING_FIELD``). :func:`field_forces`
is the reference implementation: a pure function of the positions. The
``lammps_*`` functions apply it inside a LAMMPS run through
``fix python/invoke`` (field.in in this directory), and the C++ fix in
``fix_orient_field/`` is checked against it.

This file is also imported by the Python interpreter embedded in LAMMPS, where
polyequil is usually not installed. It therefore imports NumPy only, never
polyequil, and its exceptions are built-in ones. The module-level ``_STATE``
exists for the same reason: LAMMPS calls plain functions, so the field
settings and the last measurement have to be kept between calls.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ============================================================
# CONSTANTS
# ============================================================

# Order of the six components of the mean order tensor in every output.
TENSOR_COMPONENTS: tuple[str, ...] = ("xx", "yy", "zz", "xy", "xz", "yz")
TENSOR_ROWS: tuple[int, ...] = (0, 1, 2, 0, 0, 1)
TENSOR_COLUMNS: tuple[int, ...] = (0, 1, 2, 1, 2, 2)

# Field settings and last measurement of the LAMMPS run this interpreter
# serves (see the module docstring); written by lammps_setup and
# lammps_post_force only.
_STATE: dict[str, Any] = {}

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]

# ============================================================
# PUBLIC API
# ============================================================


def unit_direction(direction: ArrayLike) -> FloatArray:
    """Return ``direction`` as a unit vector, shape (3,).

    Raises
    ------
    ValueError
        If ``direction`` is not three finite numbers or has zero length.

    Examples
    --------
    >>> from polyequil.orientational_susceptibility.field import unit_direction
    >>> [round(float(c), 6) for c in unit_direction([1, 1, 1])]
    [0.57735, 0.57735, 0.57735]
    """
    n = np.asarray(direction, dtype=np.float64)
    if n.shape != (3,) or not np.all(np.isfinite(n)):
        raise ValueError(f"direction must be three finite numbers, got {direction!r}")
    length = float(np.linalg.norm(n))
    if length == 0.0:
        raise ValueError("direction must not be the zero vector")
    unit: FloatArray = n / length
    return unit


def field_forces(
    positions: ArrayLike,
    first: ArrayLike,
    last: ArrayLike,
    lengths: ArrayLike,
    *,
    strength: float,
    direction: ArrayLike,
) -> tuple[FloatArray, float, FloatArray]:
    """Return the forces, the energy and the mean order tensor of the field.

    ``U = -h sum_s P2(u_s . n)``, with ``u_s`` the unit vector from bead
    ``first[s]`` to bead ``last[s]`` by minimum image. The force on the last
    bead of a segment of length r is ``3 h c (n - c u) / r`` with
    ``c = u . n``, and the opposite on the first: perpendicular to the
    segment, so the field adds nothing to the scalar pressure.

    Parameters
    ----------
    positions : ArrayLike
        Bead positions, shape (n, 3), wrapped or not, in sigma.
    first, last : ArrayLike
        Bead indices of the two ends of every segment, each shape (S,).
    lengths : ArrayLike
        Edge lengths of the orthorhombic periodic box, shape (3,), in sigma.
    strength : float
        Field strength h, in epsilon; either sign.
    direction : ArrayLike
        Field axis n, shape (3,); normalized here.

    Returns
    -------
    tuple[FloatArray, float, FloatArray]
        Forces, shape (n, 3), in epsilon/sigma; the energy U, in epsilon; and
        the mean order tensor ``sum_s (u_s u_s - I/3) / S``, shape (3, 3).
        The mean of P2 along n is ``(3/2) n . tensor . n``
        (:func:`mean_p2`), and ``U = -h S`` times it.

    Raises
    ------
    ValueError
        If ``direction`` is not a non-zero vector of three finite numbers, the
        shapes are inconsistent, a box length is not positive and finite, an
        index is out of range, there is no segment, or a segment has zero
        length.

    Examples
    --------
    One bond along x in a field along z: ``P2 = -1/2``, so ``U = h / 2``, and
    there is no force because the bond sits at the maximum of U:

    >>> from polyequil.orientational_susceptibility.field import field_forces
    >>> forces, energy, tensor = field_forces(
    ...     [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [0], [1], [10.0, 10.0, 10.0],
    ...     strength=0.2, direction=[0, 0, 1])
    >>> forces.tolist(), round(energy, 12)
    ([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], 0.1)
    >>> [round(float(t), 6) for t in tensor.diagonal()]
    [0.666667, -0.333333, -0.333333]
    """
    n = unit_direction(direction)
    x = np.asarray(positions, dtype=np.float64)
    i, j = np.asarray(first, dtype=np.intp), np.asarray(last, dtype=np.intp)
    box = np.asarray(lengths, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or box.shape != (3,):
        raise ValueError(f"positions {x.shape} must be (n, 3) and lengths (3,)")
    if not np.all(np.isfinite(box)) or np.any(box <= 0.0):
        raise ValueError(f"lengths must be positive and finite, got {box.tolist()}")
    if i.ndim != 1 or i.shape != j.shape or i.size == 0:
        raise ValueError(f"first {i.shape} and last {j.shape} must be equal, non-empty")
    ends = np.concatenate([i, j])
    if ends.min() < 0 or ends.max() >= x.shape[0]:
        raise ValueError(f"first and last must index the {x.shape[0]} positions")
    span = x[j] - x[i]
    span -= box * np.floor(span / box + 0.5)  # conventions: minimum image
    r = np.linalg.norm(span, axis=1, keepdims=True)
    if np.any(r == 0.0):
        raise ValueError("a segment has zero length; its orientation is undefined")
    u = span / r
    c = u @ n
    pair = (3.0 * strength) * c[:, None] * (n - c[:, None] * u) / r
    forces = np.zeros_like(x)
    np.add.at(forces, j, pair)
    np.add.at(forces, i, -pair)
    tensor = u.T @ u / u.shape[0] - np.eye(3) / 3.0
    energy = -strength * u.shape[0] * mean_p2(tensor, n)
    return forces, energy, tensor


def mean_p2(tensor: ArrayLike, direction: ArrayLike) -> float:
    """Return the mean of P2(u . n) from a mean order tensor: (3/2) n.tensor.n.

    Raises
    ------
    ValueError
        If ``direction`` is not a non-zero vector of three finite numbers.

    Examples
    --------
    Every segment along z gives the tensor diag(-1/3, -1/3, 2/3):

    >>> from polyequil.orientational_susceptibility.field import mean_p2
    >>> round(mean_p2([[-1 / 3, 0, 0], [0, -1 / 3, 0], [0, 0, 2 / 3]], [0, 0, 1]), 12)
    1.0
    """
    n = unit_direction(direction)
    return float(1.5 * n @ np.asarray(tensor, dtype=np.float64) @ n)


def component_weights(direction: ArrayLike) -> FloatArray:
    """Return w with ``w . q = (3/2) n.tensor.n`` for the six stored components.

    ``q`` holds the tensor as ``TENSOR_COMPONENTS`` orders it, so the mean of
    P2 along n can be taken from rows of a LAMMPS log without rebuilding the
    3 x 3 tensor: off-diagonal components count twice.

    Raises
    ------
    ValueError
        If ``direction`` is not a non-zero vector of three finite numbers.

    Examples
    --------
    >>> from polyequil.orientational_susceptibility.field import component_weights
    >>> component_weights([0, 0, 2]).tolist()
    [0.0, 0.0, 1.5, 0.0, 0.0, 0.0]
    """
    n = unit_direction(direction)
    rows, columns = np.array(TENSOR_ROWS), np.array(TENSOR_COLUMNS)
    weights: FloatArray = 1.5 * n[rows] * n[columns] * np.where(rows == columns, 1, 2)
    return weights


def chain_segments(
    molecule: ArrayLike, segment_bonds: int = 1
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return the two bead indices of every segment of linear chains.

    Beads are in backbone order and a chain's beads are contiguous (the
    polyequil topology convention), so bead k and bead k + n_s are the ends
    of a segment of n_s bonds exactly when both carry the same molecule
    number: every such k, so segments of more than one bond overlap
    (``conventions.SEGMENT_DEFINITION``).

    Parameters
    ----------
    molecule : ArrayLike
        Molecule number of every bead, in bead order, shape (n,).
    segment_bonds : int
        Bonds spanned by one segment, n_s.

    Returns
    -------
    tuple[NDArray[np.intp], NDArray[np.intp]]
        First and last bead index of every segment, each shape (S,); empty if
        no chain is long enough.

    Raises
    ------
    ValueError
        If ``segment_bonds`` is not a positive integer, ``molecule`` is not
        one-dimensional, or the beads of a molecule are not contiguous (the
        segments could then not be told from the molecule numbers).

    Examples
    --------
    >>> from polyequil.orientational_susceptibility.field import chain_segments
    >>> first, last = chain_segments([1, 1, 1, 2, 2])
    >>> first.tolist(), last.tolist()
    ([0, 1, 3], [1, 2, 4])
    >>> first, last = chain_segments([1, 1, 1, 2, 2], 2)
    >>> first.tolist(), last.tolist()
    ([0], [2])
    """
    if isinstance(segment_bonds, bool) or not isinstance(
        segment_bonds, (int, np.integer)
    ):
        raise ValueError(f"segment_bonds must be an integer, got {segment_bonds!r}")
    if segment_bonds < 1:
        raise ValueError(f"segment_bonds must be at least 1, got {segment_bonds}")
    mol = np.asarray(molecule)
    if mol.ndim != 1:
        raise ValueError(f"molecule must be one-dimensional, got shape {mol.shape}")
    runs = 1 + int(np.count_nonzero(mol[:-1] != mol[1:])) if mol.size else 0
    if runs != np.unique(mol).size:
        raise ValueError(
            "the beads of a molecule are not contiguous: segments need chains "
            "whose beads follow one another"
        )
    n = int(segment_bonds)
    first = np.flatnonzero(mol[:-n] == mol[n:])
    return first, first + n


# ============================================================
# LAMMPS HOOKS (called by the interpreter embedded in LAMMPS; see field.in)
# ============================================================


def lammps_setup(
    strength: float, nx: float, ny: float, nz: float, segment_bonds: int = 1
) -> None:
    """Set the field of this LAMMPS run: strength h, axis (nx, ny, nz) and n_s.

    It raises ValueError if the axis is not a non-zero vector of three finite
    numbers or ``segment_bonds`` is not a positive integer.
    """
    chain_segments([], segment_bonds)  # refuses a bad segment_bonds
    _STATE.clear()
    _STATE["strength"] = float(strength)
    _STATE["direction"] = unit_direction([nx, ny, nz])
    _STATE["segment_bonds"] = int(segment_bonds)


def lammps_post_force(pointer: Any, vflag: int) -> None:
    """Add the field's forces to the atoms of a serial LAMMPS run.

    The callback of ``fix python/invoke ... post_force``. It also stores the
    energy and the mean order tensor of this step for :func:`lammps_value`.
    It raises RuntimeError if :func:`lammps_setup` was not called, or if
    LAMMPS runs on more than one MPI process (a segment's two beads may then
    sit on different processes; use the C++ fix), and ValueError if the atoms
    of a molecule do not have consecutive IDs (:func:`chain_segments`).
    """
    from lammps import lammps  # type: ignore[import-not-found,unused-ignore]

    if "strength" not in _STATE:
        raise RuntimeError("lammps_setup must be called before the first step")
    lmp = lammps(ptr=pointer)
    if lmp.extract_setting("world_size") != 1:
        raise RuntimeError("the Python aligning field runs on one MPI process only")
    count = lmp.extract_setting("nlocal")
    order = np.argsort(lmp.numpy.extract_atom("id")[:count])
    molecule = lmp.numpy.extract_atom("molecule")[:count][order]
    low, high = lmp.extract_box()[:2]
    first, last = chain_segments(molecule, _STATE["segment_bonds"])
    forces, energy, tensor = field_forces(
        lmp.numpy.extract_atom("x")[:count][order],
        first,
        last,
        np.subtract(high, low),
        strength=_STATE["strength"],
        direction=_STATE["direction"],
    )
    lmp.numpy.extract_atom("f")[order] += forces
    _STATE["values"] = (energy, *tensor[TENSOR_ROWS, TENSOR_COLUMNS].tolist())


def lammps_value(index: int) -> float:
    """Return a stored value of the last force call: 0 the energy, 1-6 the tensor.

    The tensor components come in the order of ``TENSOR_COMPONENTS``.
    """
    return float(_STATE["values"][index])


def lammps_energy() -> float:
    """Return the field energy of the last force call, in epsilon."""
    return lammps_value(0)


def lammps_qxx() -> float:
    """Return the xx component of the mean order tensor of the last force call."""
    return lammps_value(1)


def lammps_qyy() -> float:
    """Return the yy component of the mean order tensor of the last force call."""
    return lammps_value(2)


def lammps_qzz() -> float:
    """Return the zz component of the mean order tensor of the last force call."""
    return lammps_value(3)


def lammps_qxy() -> float:
    """Return the xy component of the mean order tensor of the last force call."""
    return lammps_value(4)


def lammps_qxz() -> float:
    """Return the xz component of the mean order tensor of the last force call."""
    return lammps_value(5)


def lammps_qyz() -> float:
    """Return the yz component of the mean order tensor of the last force call."""
    return lammps_value(6)
