"""
Read and write the cubic-cell LAMMPS data files of the Kremer-Grest scripts.

Reading goes through polyequil.io.lammps.read_data; this module adds what the
preparation scripts share on top of it: the checks that a file is a cell as
build_melt writes it (cubic box from 0, atoms numbered chain by chain), the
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


def read_cell(path: Path) -> tuple[FloatArray, float, LammpsData]:
    """Return the unwrapped positions and box length of a cubic cell.

    Parameters
    ----------
    path : Path
        LAMMPS data file (atom_style angle) with image flags.

    Returns
    -------
    x : np.ndarray
        Unwrapped positions in atom-id order, shape (n_atoms, 3), sigma.
    box : float
        Box length, sigma.
    data : LammpsData
        The file as polyequil.io.lammps.read_data returns it (topology).

    Raises
    ------
    ValidationError
        If the box is not cubic or does not start at the origin.

    Examples
    --------
    >>> import tempfile
    >>> from polyequil.kg.build_melt import write_data
    >>> cell = np.array([[[0.5, 0.5, 0.5], [1.5, 0.5, 0.5], [4.5, 0.5, 0.5]]])
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     write_data(Path(tmp) / "initial.data", cell, 4.0)
    ...     x, box, data = read_cell(Path(tmp) / "initial.data")
    >>> x[:, 0].tolist(), box, data.topology.angles.tolist()
    ([0.5, 1.5, 4.5], 4.0, [[0, 1, 2]])
    """
    data = read_data(path)
    lengths = data.box.lengths
    if not (np.all(lengths == lengths[0]) and np.all(data.box.lo == 0.0)):
        raise ValidationError(
            f"{path}: need a cubic box from 0, got lo {data.box.lo}, lengths {lengths}"
        )
    box = float(lengths[0])
    return data.positions + data.images * box, box, data


def wrap(x: FloatArray, box: float) -> tuple[FloatArray, IntArray]:
    """Wrap positions into [0, box)^3 as they print with 10 decimals.

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, shape (n, 3), sigma.
    box : float
        Box length, sigma.

    Returns
    -------
    wrapped : np.ndarray
        Positions in the box, shape (n, 3).
    images : np.ndarray
        Image flags, shape (n, 3): x = wrapped + images * box.

    Raises
    ------
    ValidationError
        If x does not have shape (n, 3) or box <= 0.

    Examples
    --------
    >>> wrapped, images = wrap(np.array([[5.5, -0.5, 1.0]]), 4.0)
    >>> wrapped.tolist(), images.tolist()
    ([[1.5, 3.5, 1.0]], [[1, -1, 0]])
    """
    if x.ndim != 2 or x.shape[1] != 3 or not box > 0.0:
        raise ValidationError(
            f"need x of shape (n, 3) and box > 0, got {x.shape}, {box}"
        )
    images = np.floor(x / box).astype(np.int64)
    wrapped = np.maximum(x - images * box, 0.0)
    # A coordinate that would print as the box length belongs to the next image.
    over = np.round(wrapped, 10) >= box
    wrapped[over] = 0.0
    images[over] += 1
    return wrapped, images


def atom_lines(x: FloatArray, box: float, n_beads: int) -> list[str]:
    """Return the Atoms lines (atom_style angle) of chains of n_beads beads.

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, chain after chain, shape (n, 3), sigma.
    box : float
        Box length, sigma.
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
