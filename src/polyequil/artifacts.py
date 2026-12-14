"""
Artifact operators: controlled preparation errors of amplitude lambda (WP8).

Each operator maps one frame of an equilibrated melt to a frame carrying a
known artifact, to be relaxed briefly and then followed in time; the
smallest lambda that a diagnostic detects is its sensitivity
(:func:`polyequil.indices.detection_threshold`, ``docs/design.md`` sections
2 and 4). Both act on frames, not on files, so the same functions serve a
run set branched off finished productions; lambda = 0 returns the frame
itself, bit for bit (velocities included), and draws no random numbers.

:func:`align` (``conventions.ALIGNMENT_OPERATOR``) is the volume-preserving
uniaxial affine stretch of :mod:`polyequil.melts.cell.affine`, applied about
the box corner: the math, its closed forms and its refusals live there once.
It orients the chains without changing the density; the box becomes
orthorhombic, so wavevector shells differ between amplitudes.

:func:`stiffen` (``conventions.STIFFNESS_OPERATOR``) changes the chains'
stiffness. Every bond angle theta (0 is straight) is mapped by
``tan(theta' / 2) = s tan(theta / 2)`` with one s for the cell, chosen so
that the freely rotating estimate of C_inf, ``(1 + c) / (1 - c)`` with
c = <cos theta> over all the angles, changes by the factor ``exp(lambda)``.
The map takes [0, pi] onto itself and keeps the order of the angles (not
the shape of their distribution), and it is a one-parameter group, so
``-lambda`` undoes ``lambda``.

Each chain is rebuilt whole from its bond lengths, mapped angles and
torsions, then fitted rigidly (least squares, Kabsch) onto where it was: its
centre of mass stays, and its beads move as little as a rigid motion can
make them. They still move: a stiffness mismatch that outlasts the
relaxation has to change the chain's large-scale shape, so the displacement
grows with the chain (rms 0.4 sigma at lambda = 0.1 and 1.5 sigma at 0.4 for
Kremer-Grest chains of 50 beads; D-062). Stiffening blocks of a few bonds
instead, each fitted back, changes only the bend angles, and a pilot on
those melts saw that relax within 0.2 tau, faster than any diagnostic is
sampled.

A freely rotating chain stays one, with exactly the target C_inf. In a
melt, torsion correlations make the achieved change in the Kuhn length
differ from exp(lambda), which is why the run set measures it.
This is a stiffness mismatch (Auhl et al. 2003 varied the starting
stiffness, before packing, by -4 % to +12 %), not the short-scale stretching
that a fast push-off leaves. The two signs are not alike: softening
(lambda < 0) opens angles past the melt's excluded-volume cut-off and so adds
overlaps of beads two apart, while stiffening does not; the study uses
lambda > 0.

Both operators need chains of one length, as the melt cells of
:mod:`polyequil.melts` have, and drop the velocities, which the relaxation
draws afresh. :func:`align` refuses a stretch that reaches the bond limit:
the Kremer-Grest FENE extension, 1.5 sigma, for frames in LJ units; in other
units the limit must be given. :func:`stiffen` keeps every bond length.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math

# ----- third party -----
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

# ----- local -----
from polyequil._validation import is_real
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.errors import ValidationError
from polyequil.melts.cell.affine import FENE_MAX_BOND, MAX_STRETCH, affine_stretch

# ============================================================
# CONSTANTS
# ============================================================

# Bracket of ln s for the bond-angle map: at |ln s| = 60 every angle is within
# 1e-26 rad of straight or of fully folded, beyond any reachable target.
_LOG_SCALE_BRACKET = 60.0
# 1 + cos(theta) below this is a bond folded back onto the one before it
# (theta within 1.4e-6 rad of pi), where the transport of the torsion frame
# is undefined; no melt has one.
_FOLDED = 1e-12

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]

# ============================================================
# PUBLIC API
# ============================================================


def align(
    configuration: ChainConfiguration,
    stretch: float,
    *,
    axis: int = 2,
    frame: str = "cell",
    max_bond: float | None = None,
) -> ChainConfiguration:
    """Return the frame stretched uniaxially at fixed volume (the alignment artifact).

    Every vector between two beads of a chain is multiplied by
    ``exp(stretch)`` along ``axis`` and by ``exp(-stretch / 2)`` across it
    (``conventions.ALIGNMENT_OPERATOR``). In frame ``"cell"`` the unwrapped
    positions are mapped about the box corner, ``x -> lo + F (x - lo)``, and
    the box lengths by F, so fractional coordinates and the density are
    unchanged; in frame ``"chains"`` each chain is deformed about its own
    centre of mass inside the unchanged box. The deformation itself is
    :func:`polyequil.melts.cell.affine.affine_stretch`.

    Parameters
    ----------
    configuration : ChainConfiguration
        One frame; all chains of one length, at least two beads each.
    stretch : float
        Hencky strain lambda along ``axis``; 0 returns ``configuration``
        itself.
    axis : int, optional
        Stretch axis: 0, 1 or 2 for x, y or z (default z).
    frame : str, optional
        ``"cell"`` (default; orientation only) or ``"chains"``.
    max_bond : float or None, optional
        Refuse a stretch whose longest bond reaches this, in the frame's
        length unit. None (default) is the FENE limit, 1.5 sigma, and is
        allowed only for frames in LJ units.

    Returns
    -------
    ChainConfiguration
        The deformed frame, positions wrapped into its box ``[lo, hi)`` with
        matching image flags; same topology, step, time and units; no
        velocities (unless ``stretch`` is 0).

    Raises
    ------
    ValidationError
        If the chains differ in length, ``max_bond`` is None for a frame not
        in LJ units, or as
        :func:`~polyequil.melts.cell.affine.affine_stretch`: a stretch that is
        not a finite real number, an unknown axis or frame, a bond reaching
        the FENE limit, or (frame ``"chains"``) a chain that no longer fits.

    Examples
    --------
    One chain of two beads with its bond along z, stretched by 1.21:

    >>> import math
    >>> from polyequil.artifacts import align
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.topology import linear_chains
    >>> frame = ChainConfiguration(
    ...     Box(lo=[0, 0, 0], lengths=[4, 4, 4]), [[1, 1, 1], [1, 1, 2]],
    ...     [[0, 0, 0], [0, 0, 0]], linear_chains([2]), step=0, time=0.0,
    ... )
    >>> out = align(frame, math.log(1.21))
    >>> [round(v, 6) for v in out.box.lengths.tolist()]
    [3.636364, 3.636364, 4.84]
    >>> [round(v, 6) for v in (out.positions[1] - out.positions[0]).tolist()]
    [0.0, 0.0, 1.21]
    """
    limit = _bond_limit(configuration, max_bond)
    chains = _chains(configuration)
    lo = configuration.box.lo
    deformed, lengths = affine_stretch(
        chains - lo,
        configuration.box.lengths,
        stretch,
        axis=axis,
        frame=frame,
        max_bond=limit,
    )
    if stretch == 0.0:
        return configuration
    return _with_positions(configuration, deformed + lo, Box(lo=lo, lengths=lengths))


def stiffen(configuration: ChainConfiguration, amplitude: float) -> ChainConfiguration:
    """Return the frame with its chains stiffened by ``exp(amplitude)`` in C_inf.

    Every bond angle theta (0 is straight) becomes theta' with
    ``tan(theta' / 2) = s tan(theta / 2)``, where the one s of the cell makes
    ``(1 + c') / (1 - c') = exp(amplitude) (1 + c) / (1 - c)`` for the mean
    cosines c and c' of all bond angles (``conventions.STIFFNESS_OPERATOR``).
    Each chain is rebuilt with its bond lengths and torsions kept, then
    fitted rigidly onto where it was (least squares), so its centre of mass
    stays.

    Parameters
    ----------
    configuration : ChainConfiguration
        One frame; all chains of one length, at least three beads each.
    amplitude : float
        lambda, the natural log of the change in the freely rotating C_inf:
        positive stiffens, negative softens (and adds overlaps; module
        docstring); at most ``melts.cell.affine.MAX_STRETCH`` in size;
        0 returns ``configuration`` itself.

    Returns
    -------
    ChainConfiguration
        The stiffened frame, positions wrapped into the box ``[lo, hi)`` with
        matching image flags; same box, topology, step, time and units; no
        velocities (unless ``amplitude`` is 0).

    Raises
    ------
    ValidationError
        If ``amplitude`` is not a finite real number within the bound, the
        chains differ in length or have fewer than three beads, a bond has
        zero length, a bond angle is folded back, every bond angle is
        straight, or the target is out of reach.

    Examples
    --------
    A freely rotating chain with bond-angle cosine 0.3 stays one, at the
    cosine with ``(1 + c') / (1 - c') = exp(0.1) (1.3 / 0.7)``:

    >>> import numpy as np
    >>> from polyequil.artifacts import stiffen
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.topology import linear_chains
    >>> s = np.sqrt(1 - 0.3**2)
    >>> x = np.cumsum([[0, 0, 0], [1, 0, 0], [0.3, s, 0], [-0.82, 0.6 * s, 0]], 0)
    >>> frame = ChainConfiguration(
    ...     Box(lo=[-5, -5, -5], lengths=[10, 10, 10]), x, np.zeros((4, 3)),
    ...     linear_chains([4]), step=0, time=0.0,
    ... )
    >>> u = np.diff(stiffen(frame, 0.1).unwrapped(), axis=0)
    >>> u /= np.linalg.norm(u, axis=1, keepdims=True)
    >>> [round(float(c), 6) for c in np.sum(u[1:] * u[:-1], axis=1)]
    [0.344791, 0.344791]
    """
    _check_amplitude(amplitude)
    chains = _chains(configuration)
    if chains.shape[1] < 3:
        raise ValidationError(
            f"stiffen needs chains of at least three beads (bond angles), "
            f"got {chains.shape[1]}"
        )
    bonds = np.diff(chains, axis=1)
    lengths = np.linalg.norm(bonds, axis=2)
    if np.any(lengths == 0.0):
        chain, bond = (int(k) for k in np.argwhere(lengths == 0.0)[0])
        raise ValidationError(
            f"bond {bond} of chain {chain} has zero length; its direction is undefined"
        )
    unit = bonds / lengths[..., None]
    half_cos, half_sin, azimuth = _internal(unit)
    scale = _angle_scale(half_cos, half_sin, float(amplitude))
    if amplitude == 0.0:
        return configuration
    bend = 2.0 * np.arctan2(scale * half_sin, half_cos)
    rebuilt = _rebuild(unit[:, 0], bend, azimuth, lengths, chains[:, 0])
    return _with_positions(configuration, _fit(chains, rebuilt), configuration.box)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _chains(configuration: ChainConfiguration) -> FloatArray:
    """Return unwrapped positions (n_chains, n_beads, 3); raise unless equal chains."""
    lengths = configuration.topology.chain_lengths
    if np.any(lengths != lengths[0]):
        raise ValidationError(
            "artifact operators need chains of the same length, got lengths "
            f"{sorted({int(n) for n in lengths})}"
        )
    return configuration.unwrapped().reshape(lengths.size, int(lengths[0]), 3)


def _with_positions(
    configuration: ChainConfiguration, chains: FloatArray, box: Box
) -> ChainConfiguration:
    """Return ``configuration`` with new unwrapped positions in ``box``, no velocities.

    Positions are stored in ``[lo, hi)``. Rounding in ``x - n L`` can land a
    coordinate a hair below ``lo`` on ``hi`` itself, which no image fixes; it
    is then stored as the largest float below ``hi``, an error of one ulp
    (D-065).
    """
    unwrapped = chains.reshape(-1, 3)
    images = box.image_flags(unwrapped)
    wrapped = np.clip(
        unwrapped - images * box.lengths, box.lo, np.nextafter(box.hi, box.lo)
    )
    return ChainConfiguration(
        box,
        wrapped,
        images.astype(np.int32),
        configuration.topology,
        configuration.step,
        configuration.time,
        units=configuration.units,
    )


def _bond_limit(configuration: ChainConfiguration, max_bond: float | None) -> float:
    """Return the bond limit; the FENE extension only for frames in LJ units."""
    if max_bond is None:
        if configuration.units != "lj":
            raise ValidationError(
                f"max_bond must be given for a frame in {configuration.units!r} "
                f"units; the default is the FENE limit, {FENE_MAX_BOND} sigma"
            )
        return FENE_MAX_BOND
    try:
        limit = float(max_bond) if is_real(max_bond, numpy=False) else math.nan
    except OverflowError:  # an int beyond the float range is infinite (D-374)
        limit = math.inf if max_bond > 0 else -math.inf
    if not limit > 0.0:  # D-372: not True
        raise ValidationError(f"max_bond must be a positive number, got {max_bond!r}")
    return limit


def _check_amplitude(amplitude: float) -> None:
    """Raise ValidationError unless ``amplitude`` is a usable stiffness amplitude.

    The same rule as ``melts.cell.affine`` applies to a stretch, with this
    parameter's name in the message.
    """
    if not is_real(amplitude):
        raise ValidationError(f"amplitude must be a real number, got {amplitude!r}")
    if not abs(amplitude) <= MAX_STRETCH:  # also refuses NaN
        raise ValidationError(
            f"amplitude must be finite with |amplitude| <= {MAX_STRETCH:g}, "
            f"got {amplitude!r}"
        )


def _perpendicular(b: FloatArray) -> FloatArray:
    """Return a unit vector normal to each unit row of ``b``, fixed by ``b`` alone."""
    axis = np.eye(3)[np.argmin(np.abs(b), axis=-1)]
    normal = axis - np.sum(axis * b, axis=-1, keepdims=True) * b
    out: FloatArray = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    return out


def _transport(v: FloatArray, start: FloatArray, end: FloatArray) -> FloatArray:
    """Rotate ``v`` by the smallest rotation that takes unit ``start`` to ``end``.

    Rodrigues with w = start x end: ``R v = v cos + w x v + w (w . v) / (1 + cos)``,
    continuous through a straight angle (no special case), and re-normalised
    normal to ``end``.
    """
    w = np.cross(start, end)
    cosine = np.sum(start * end, axis=-1, keepdims=True)
    moved = v * cosine + np.cross(w, v)
    moved += w * np.sum(w * v, axis=-1, keepdims=True) / (1.0 + cosine)
    moved -= np.sum(moved * end, axis=-1, keepdims=True) * end
    out: FloatArray = moved / np.linalg.norm(moved, axis=-1, keepdims=True)
    return out


def _internal(u: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return cos and sin of half of every bond angle, and every torsion azimuth.

    ``u`` holds the unit bonds of each chain, shape (n_chains, n_bonds, 3).
    The azimuth of bond i + 1 is measured about bond i in a frame carried
    along the chain by the smallest rotations between bonds
    (rotation-minimising), which is defined at straight angles too; the
    torsion of three bonds is the difference of two azimuths, so keeping the
    azimuths keeps the torsions (D-063).
    """
    previous, current = u[:, :-1], u[:, 1:]
    cosine = np.sum(previous * current, axis=2)
    if np.any(1.0 + cosine < _FOLDED):
        raise ValidationError(
            "a bond is folded back onto the one before it (bond angle of pi); "
            "its torsion is undefined"
        )
    sine = np.linalg.norm(np.cross(previous, current), axis=2)
    half = 0.5 * np.arctan2(sine, cosine)
    azimuth = np.empty_like(cosine)
    a = _perpendicular(u[:, 0])
    for i in range(cosine.shape[1]):
        c = np.cross(u[:, i], a)
        azimuth[:, i] = np.arctan2(
            np.sum(u[:, i + 1] * c, axis=1), np.sum(u[:, i + 1] * a, axis=1)
        )
        a = _transport(a, u[:, i], u[:, i + 1])
    return np.cos(half), np.sin(half), azimuth


def _angle_scale(half_cos: FloatArray, half_sin: FloatArray, amplitude: float) -> float:
    """Return the s that changes (1 + c) / (1 - c) by exp(amplitude)."""
    c = float(np.mean(half_cos**2 - half_sin**2))
    if not c < 1.0:
        raise ValidationError(
            "every bond angle is straight, so the stiffness cannot change"
        )
    ratio = math.exp(amplitude) * (1.0 + c) / (1.0 - c)
    target = (ratio - 1.0) / (ratio + 1.0)
    cos2, sin2 = half_cos**2, half_sin**2

    def excess(log_scale: float) -> float:
        k = math.exp(2.0 * log_scale)
        return float(np.mean((cos2 - k * sin2) / (cos2 + k * sin2))) - target

    low, high = excess(-_LOG_SCALE_BRACKET), excess(_LOG_SCALE_BRACKET)
    if not (-1.0 < target < 1.0 and low > 0.0 > high):
        raise ValidationError(
            f"amplitude {amplitude!r} is out of reach for these bond angles "
            f"(mean cosine {target!r} wanted)"
        )
    root = brentq(excess, -_LOG_SCALE_BRACKET, _LOG_SCALE_BRACKET, xtol=1e-15)
    return math.exp(float(root))


def _rebuild(
    first: FloatArray,
    bend: FloatArray,
    azimuth: FloatArray,
    lengths: FloatArray,
    start: FloatArray,
) -> FloatArray:
    """Return positions (n_chains, n_beads, 3) from internal coordinates."""
    n_chains, n_bonds = lengths.shape
    u = np.empty((n_chains, n_bonds, 3))
    u[:, 0] = first
    a = _perpendicular(first)
    for i in range(n_bonds - 1):
        c = np.cross(u[:, i], a)
        side = np.cos(azimuth[:, i, None]) * a + np.sin(azimuth[:, i, None]) * c
        u[:, i + 1] = (
            np.cos(bend[:, i, None]) * u[:, i] + np.sin(bend[:, i, None]) * side
        )
        a = _transport(a, u[:, i], u[:, i + 1])
    steps = np.cumsum(u * lengths[..., None], axis=1)
    return np.concatenate([start[:, None], start[:, None] + steps], axis=1)


def _fit(old: FloatArray, new: FloatArray) -> FloatArray:
    """Return each chain of ``new`` moved rigidly onto ``old`` (least squares).

    Kabsch: the rotation from the SVD of the covariance of the centred
    chains, with the sign of the last axis set so it is proper. Fitting is
    symmetric, which keeps -lambda the inverse of lambda.
    """
    old_centre = old.mean(axis=1, keepdims=True)
    p = new - new.mean(axis=1, keepdims=True)
    covariance = np.einsum("bki,bkj->bij", p, old - old_centre)
    left, _, right_t = np.linalg.svd(covariance)
    right = np.transpose(right_t, (0, 2, 1))
    sign = np.sign(np.linalg.det(right @ np.transpose(left, (0, 2, 1))))
    right[:, :, 2] *= np.where(sign == 0.0, 1.0, sign)[:, None]
    rotation = right @ np.transpose(left, (0, 2, 1))
    fitted: FloatArray = np.einsum("bij,bkj->bki", rotation, p) + old_centre
    return fitted
