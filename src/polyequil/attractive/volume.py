"""
The one volume the replicas of a set share in NVT production.

Each replica ends a constant-pressure stage with its own time-averaged volume
(stage.in's volume file). Production is run in one box for the whole set, the
arithmetic mean of the replicas' volumes with equal weights, so that the
replicas have the same wavevectors and S(k) can be averaged mode by mode. A
replica is brought to that volume by scaling its three box edges by one
factor; the linear strain is that factor minus one. The box itself is computed
once per set (box_edges), from the mean volume and the shape of the set's
cell, so that every replica has the same edges bit for bit: averaging over
replicas needs exactly equal wavevectors.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
from collections.abc import Sequence
from pathlib import Path

# ----- third party -----
import numpy as np

# ----- local -----
from polyequil.errors import FormatError, ValidationError

# ============================================================
# PUBLIC API
# ============================================================


def read_volume(path: Path) -> tuple[float, float, int]:
    r"""Return the mean volume, mean density and sample count of a volume file.

    Parameters
    ----------
    path : Path
        File written by stage.in: one line, `<mean volume> <mean density>
        <n samples>`.

    Returns
    -------
    volume : float
        Time-averaged volume, sigma^3.
    density : float
        Time-averaged number density, sigma^-3.
    n_samples : int
        Number of steps averaged.

    Raises
    ------
    FormatError
        If the file is missing or is not three numbers, a positive finite
        volume and density and a positive count.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     _ = (Path(tmp) / "volume.txt").write_text("1000.5 0.8 5000\n")
    ...     read_volume(Path(tmp) / "volume.txt")
    (1000.5, 0.8, 5000)
    """
    try:
        words = path.read_text().split()
        volume, density, n_samples = float(words[0]), float(words[1]), int(words[2])
    except (OSError, ValueError, IndexError) as error:
        raise FormatError(f"{path}: not a volume file ({error})") from None
    good = math.isfinite(volume) and math.isfinite(density)
    if len(words) != 3 or not (good and volume > 0 and density > 0 and n_samples > 0):
        raise FormatError(f"{path}: not a volume file: {' '.join(words)!r}")
    return volume, density, n_samples


def mean_volume(volumes: Sequence[float]) -> float:
    """Return the arithmetic mean of the replicas' volumes.

    Parameters
    ----------
    volumes : Sequence[float]
        One volume per replica, sigma^3; positive and finite.

    Returns
    -------
    float
        numpy.mean of the volumes: every replica has the same weight.

    Raises
    ------
    ValidationError
        If there is no volume, or one is not positive and finite.

    Examples
    --------
    >>> mean_volume([1000.0, 1030.0])
    1015.0
    """
    values = np.asarray(volumes, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValidationError(f"need at least one volume, got {volumes!r}")
    if not np.all(np.isfinite(values) & (values > 0.0)):
        raise ValidationError(f"volumes must be positive and finite, got {volumes!r}")
    return float(np.mean(values))


def box_edges(volume: float, shape: Sequence[float]) -> tuple[float, float, float]:
    """Return the edges of the box of a given volume and a given shape.

    Parameters
    ----------
    volume : float
        Volume of the box, sigma^3; positive and finite.
    shape : Sequence[float]
        Three edge lengths in the proportions wanted (the cell the replicas
        of a set were built with); positive and finite.

    Returns
    -------
    tuple[float, float, float]
        shape scaled by the one factor (volume / product of shape)^(1/3):
        the product of the edges is volume to rounding. The edges depend on
        the arguments only, so every replica handed them (as repr, which
        gives the same double back) has the same box.

    Raises
    ------
    ValidationError
        If volume or an edge of shape is not positive and finite, or shape
        does not have three edges.

    Examples
    --------
    >>> box_edges(1000.0, (3.0, 3.0, 3.0))
    (10.0, 10.0, 10.0)
    >>> [round(edge, 12) for edge in box_edges(48.0, (1.0, 2.0, 3.0))]
    [2.0, 4.0, 6.0]
    """
    sides = [float(side) for side in shape]
    if len(sides) != 3:
        raise ValidationError(f"shape must have three edges, got {shape!r}")
    for name, value in (("volume", volume), *(("an edge", side) for side in sides)):
        if not (math.isfinite(value) and value > 0.0):
            raise ValidationError(f"{name} must be positive and finite, got {value}")
    scale = math.cbrt(volume / math.prod(sides))
    return (scale * sides[0], scale * sides[1], scale * sides[2])


def linear_strain(volume: float, target: float) -> float:
    """Return the strain of each box edge that takes volume to target.

    Parameters
    ----------
    volume : float
        The replica's own volume, sigma^3; positive and finite.
    target : float
        The volume it is given, sigma^3; positive and finite.

    Returns
    -------
    float
        (target / volume)^(1/3) - 1: positive if the box grows.

    Raises
    ------
    ValidationError
        If a volume is not positive and finite.

    Examples
    --------
    A box of volume 1000 given 1030.301 has every edge stretched by 1 %:

    >>> round(linear_strain(1000.0, 1030.301), 12)
    0.01
    """
    for name, value in (("volume", volume), ("target", target)):
        if not (math.isfinite(value) and value > 0.0):
            raise ValidationError(f"{name} must be positive and finite, got {value}")
    return math.cbrt(target / volume) - 1.0
