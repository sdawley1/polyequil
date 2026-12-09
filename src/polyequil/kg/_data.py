"""
Read and write the LAMMPS data files of the Kremer-Grest scripts.

Reading goes through polyequil.io.lammps.read_data; this module adds what the
preparation scripts share on top of it: the checks that a file is a cell as
build_melt writes it (orthorhombic box from 0, atoms numbered chain by chain),
the
wrapping of unwrapped positions into the box, and the Atoms lines.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import json
import os
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil.errors import ValidationError
from polyequil.io.lammps import LammpsData, read_data

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# ============================================================
# PUBLIC API
# ============================================================


def box_lengths(box: float | FloatArray) -> FloatArray:
    """Return the three edge lengths of a box given as one length or three.

    Parameters
    ----------
    box : float or np.ndarray
        One length (a cubic box) or the three lengths (L_x, L_y, L_z), sigma.

    Returns
    -------
    np.ndarray
        The lengths (L_x, L_y, L_z), shape (3,), sigma.

    Raises
    ------
    ValidationError
        If box is not one or three finite, positive lengths.

    Examples
    --------
    >>> box_lengths(4.0).tolist()
    [4.0, 4.0, 4.0]
    >>> box_lengths(np.array([4.0, 4.0, 9.0])).tolist()
    [4.0, 4.0, 9.0]
    """
    lengths = np.asarray(box, dtype=np.float64)
    if lengths.shape not in ((), (3,)) or not np.all(
        np.isfinite(lengths) & (lengths > 0.0)
    ):
        raise ValidationError(f"need one or three positive box lengths, got {box}")
    return np.array(np.broadcast_to(lengths, (3,)))


def read_cell(path: Path) -> tuple[FloatArray, FloatArray, LammpsData]:
    """Return the unwrapped positions and box lengths of an orthorhombic cell.

    Parameters
    ----------
    path : Path
        LAMMPS data file (atom_style angle) with image flags.

    Returns
    -------
    x : np.ndarray
        Unwrapped positions in atom-id order, shape (n_atoms, 3), sigma.
    box : np.ndarray
        Box lengths (L_x, L_y, L_z), shape (3,), sigma.
    data : LammpsData
        The file as polyequil.io.lammps.read_data returns it (topology).

    Raises
    ------
    ValidationError
        If the box does not start at the origin.
    FormatError
        If the box is tilted (triclinic); raised by read_data.

    Examples
    --------
    >>> import tempfile
    >>> from polyequil.kg.build_melt import write_data
    >>> cell = np.array([[[0.5, 0.5, 0.5], [1.5, 0.5, 0.5], [4.5, 0.5, 0.5]]])
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     write_data(Path(tmp) / "initial.data", cell, 4.0)
    ...     x, box, data = read_cell(Path(tmp) / "initial.data")
    >>> x[:, 0].tolist(), box.tolist(), data.topology.angles.tolist()
    ([0.5, 1.5, 4.5], [4.0, 4.0, 4.0], [[0, 1, 2]])
    """
    data = read_data(path)
    if not np.all(data.box.lo == 0.0):
        raise ValidationError(f"{path}: need a box from 0, got lo {data.box.lo}")
    box = box_lengths(data.box.lengths)
    return data.positions + data.images * box, box, data


def wrap(x: FloatArray, box: float | FloatArray) -> tuple[FloatArray, IntArray]:
    """Wrap positions into the box from 0 as they print with 10 decimals.

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, shape (n, 3), sigma.
    box : float or np.ndarray
        Box length, or the three lengths (L_x, L_y, L_z), sigma.

    Returns
    -------
    wrapped : np.ndarray
        Positions in the box, shape (n, 3).
    images : np.ndarray
        Image flags, shape (n, 3): x = wrapped + images * box.

    Raises
    ------
    ValidationError
        If x does not have shape (n, 3), or as box_lengths.

    Examples
    --------
    >>> wrapped, images = wrap(np.array([[5.5, -0.5, 1.0]]), 4.0)
    >>> wrapped.tolist(), images.tolist()
    ([[1.5, 3.5, 1.0]], [[1, -1, 0]])
    """
    box = box_lengths(box)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValidationError(f"need x of shape (n, 3), got {x.shape}")
    images = np.floor(x / box).astype(np.int64)
    wrapped = np.maximum(x - images * box, 0.0)
    # A coordinate that would print as the box length belongs to the next image.
    over = np.round(wrapped, 10) >= box
    wrapped[over] = 0.0
    images[over] += 1
    return wrapped, images


def atom_lines(x: FloatArray, box: float | FloatArray, n_beads: int) -> list[str]:
    """Return the Atoms lines (atom_style angle) of chains of n_beads beads.

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, chain after chain, shape (n, 3), sigma.
    box : float or np.ndarray
        Box length, or the three lengths (L_x, L_y, L_z), sigma.
    n_beads : int
        Beads per chain; atom i (from 0) is in molecule i // n_beads + 1.

    Returns
    -------
    list[str]
        One line per atom: id, molecule, type 1, wrapped position, image flags.

    Raises
    ------
    ValidationError
        If n_beads < 1, or as wrap.

    Examples
    --------
    >>> atom_lines(np.array([[0.5, 0.5, 0.5], [1.5, 0.5, -0.5]]), 4.0, 2)[1]
    '2 1 1 1.5000000000 0.5000000000 3.5000000000 0 0 -1'
    """
    if n_beads < 1:
        raise ValidationError(f"n_beads must be at least 1, got {n_beads}")
    wrapped, images = wrap(x, box)
    return [
        f"{i + 1} {i // n_beads + 1} 1 {p[0]:.10f} {p[1]:.10f} {p[2]:.10f} "
        f"{im[0]} {im[1]} {im[2]}"
        for i, (p, im) in enumerate(zip(wrapped, images, strict=True))
    ]


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write data to path as JSON, replacing the file in one step.

    Parameters
    ----------
    path : Path
        File to write.
    data : dict[str, Any]
        JSON-serialisable content.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     write_json(Path(tmp) / "seeds.json", {"n_chains": 4})
    ...     sorted(path.name for path in Path(tmp).iterdir())
    ['seeds.json']
    """
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temporary, path)
