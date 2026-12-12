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
replicas needs exactly equal wavevectors. Whether the averaged volume was
stationary is judged from the two halves of each replica's averaging window
(read_volume_halves, half_mean_drift) against the spread of the replicas'
means (replica_spread).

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
        <n samples>`, alone or followed by the three numbers
        read_volume_halves returns.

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
    sized = len(words) in (3, 6)
    if not (sized and good and volume > 0 and density > 0 and n_samples > 0):
        raise FormatError(f"{path}: not a volume file: {' '.join(words)!r}")
    return volume, density, n_samples


def read_volume_halves(path: Path) -> tuple[float, float, float]:
    r"""Return the half means and the variance of the volume of a volume file.

    Parameters
    ----------
    path : Path
        File written by stage.in: one line of six numbers, `<mean volume>
        <mean density> <n samples> <mean volume, first half> <mean volume,
        second half> <variance of the volume>`.

    Returns
    -------
    first : float
        Mean volume over the first floor(n / 2) steps of the averaging
        window, sigma^3.
    second : float
        Mean volume over the rest of the window, sigma^3.
    variance : float
        Mean squared deviation of the volume from its mean over the window
        (divided by n), sigma^6. Successive steps are correlated: it is the
        size of the fluctuations, not the square of an error bar.

    Raises
    ------
    FormatError
        If the file is missing, is not a volume file (read_volume) or lacks
        the three numbers: positive finite half means and a finite variance
        of at least 0.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = Path(tmp) / "volume.txt"
    ...     _ = path.write_text("1000.5 0.8 5000 1000.0 1001.0 2.25\n")
    ...     read_volume_halves(path)
    (1000.0, 1001.0, 2.25)
    """
    read_volume(path)
    words = path.read_text().split()
    try:
        first, second, variance = (float(word) for word in words[3:])
    except ValueError as error:
        raise FormatError(f"{path}: no half means and variance ({error})") from None
    good = all(map(math.isfinite, (first, second, variance)))
    if not (good and first > 0 and second > 0 and variance >= 0):
        raise FormatError(
            f"{path}: not half means and a variance: {' '.join(words[3:])!r}"
        )
    return first, second, variance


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
        If volume or an edge of shape is not positive and finite, shape does
        not have three edges, or the product of the shape or an edge of the
        box is not finite and positive (edges near the limits of a float).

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
    product = math.prod(sides)
    if not (math.isfinite(product) and product > 0.0):
        raise ValidationError(
            f"the product of the shape {shape!r} is not finite and positive "
            f"({product}): scale the shape, only its proportions matter"
        )
    scale = math.cbrt(volume / product)
    edges = (scale * sides[0], scale * sides[1], scale * sides[2])
    if not all(math.isfinite(edge) and edge > 0.0 for edge in edges):
        raise ValidationError(
            f"the box of volume {volume} and shape {shape!r} has no finite "
            "positive edges"
        )
    return edges


def half_mean_drift(first: Sequence[float], second: Sequence[float]) -> float:
    """Return the mean over replicas of second-half minus first-half volume.

    Parameters
    ----------
    first, second : Sequence[float]
        Per replica, the mean volume over the first and the second half of
        the averaging window (read_volume_halves), sigma^3; positive and
        finite, one pair per replica.

    Returns
    -------
    float
        numpy.mean(second - first), sigma^3: positive if the volume was
        still growing in the window. Zero, within the replicas' noise, for a
        volume that is stationary.

    Raises
    ------
    ValidationError
        If there is no replica, the lengths differ, or a volume is not
        positive and finite.

    Examples
    --------
    >>> half_mean_drift([1000.0, 1010.0], [1004.0, 1012.0])
    3.0
    """
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or a.shape != b.shape:
        raise ValidationError(
            f"need one pair of half means per replica, got {first!r} and {second!r}"
        )
    if not np.all(np.isfinite(a) & np.isfinite(b) & (a > 0.0) & (b > 0.0)):
        raise ValidationError(
            f"half means must be positive and finite, got {first!r} and {second!r}"
        )
    return float(np.mean(b - a))


def replica_spread(volumes: Sequence[float]) -> float | None:
    """Return the spread of the replicas' mean volumes, None for one replica.

    Parameters
    ----------
    volumes : Sequence[float]
        One mean volume per replica, sigma^3; positive and finite.

    Returns
    -------
    float or None
        The sample standard deviation numpy.std(volumes, ddof=1), sigma^3;
        None if there is one replica, which has no spread.

    Raises
    ------
    ValidationError
        If there is no volume, or one is not positive and finite.

    Examples
    --------
    >>> replica_spread([1000.0, 1000.0, 1003.0, 1003.0]) == 3.0 ** 0.5
    True
    >>> replica_spread([1000.0]) is None
    True
    """
    values = np.asarray(volumes, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValidationError(f"need at least one volume, got {volumes!r}")
    if not np.all(np.isfinite(values) & (values > 0.0)):
        raise ValidationError(f"volumes must be positive and finite, got {volumes!r}")
    if values.size == 1:
        return None
    return float(np.std(values, ddof=1))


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
        (target / volume)^(1/3) - 1: positive if the box grows, negative if
        it shrinks, and exactly 0.0 if the volumes are equal. It is computed
        as ``(target - volume) / volume / (c^2 + c + 1)`` with ``c`` the cube
        root of the ratio, so the sign holds to the last bit whatever the
        rounding of the platform's cube root (D-055).

    Raises
    ------
    ValidationError
        If a volume is not positive and finite, their ratio overflows, or it
        is so small (below about 1e-48) that the strain rounds to -1.

    Examples
    --------
    A box of volume 1000 given 1030.301 has every edge stretched by 1 %:

    >>> round(linear_strain(1000.0, 1030.301), 12)
    0.01
    """
    for name, value in (("volume", volume), ("target", target)):
        if not (math.isfinite(value) and value > 0.0):
            raise ValidationError(f"{name} must be positive and finite, got {value}")
    root = math.cbrt(target / volume)
    if not math.isfinite(root):
        raise ValidationError(f"target / volume overflows: {target} / {volume}")
    # cbrt(r) - 1 cancels near r = 1 and can round to the wrong sign; the
    # identity c - 1 = (c^3 - 1) / (c^2 + c + 1) keeps the exact sign of
    # target - volume in the numerator.
    strain = (target - volume) / volume / (root * root + root + 1.0)
    if strain <= -1.0:  # an edge scale factor 1 + strain of zero
        raise ValidationError(
            f"target / volume is too small for a strain above -1: {target} / {volume}"
        )
    return strain
