"""
Artifact operators: controlled preparation errors of amplitude lambda (WP8).

Each operator maps one frame of an equilibrated melt to a frame carrying a
known artifact, to be relaxed briefly and then followed in time; the
smallest lambda that a diagnostic detects is its sensitivity
(:func:`polyequil.indices.detection_threshold`, ``docs/design.md`` sections
2 and 4). Both act on frames, not on files, so the same functions serve a
run set branched off finished productions; lambda = 0 returns the frame
itself, bit for bit, and draws no random numbers.

:func:`align` (``conventions.ALIGNMENT_OPERATOR``) is the volume-preserving
uniaxial affine stretch of :mod:`polyequil.melts.cell.affine`, applied about
the box corner: the math, its closed forms and its refusals live there once.
It orients the chains without changing the density; the box becomes
orthorhombic.

:func:`stiffen` (``conventions.STIFFNESS_OPERATOR``) changes the chains'
stiffness on the scale of a few bonds: every bond angle theta (0 is
straight) is mapped by ``tan(theta' / 2) = s tan(theta / 2)`` with one s for
the cell, chosen so that the freely rotating estimate of C_inf,
``(1 + c) / (1 - c)`` with c = <cos theta>, changes by the factor
``exp(lambda)``. The map takes [0, pi] onto itself, keeps the order of the
angles, and is a one-parameter group, so ``-lambda`` undoes ``lambda``. Bond
lengths and torsions are kept; each chain is rebuilt from its first bond and
then rotated and translated back onto its own end-to-end direction and
centre of mass, so the density is exact and only the local shape changes.
For freely rotating chains the result is again freely rotating, with exactly
the target C_inf; in a melt, torsion correlations make the achieved change in
the Kuhn length differ from exp(lambda), which is why the run set measures
it. This is a stiffness mismatch (Auhl et al. 2003 varied the starting
stiffness by -4 % to +12 %), not the short-scale stretching that a fast
push-off leaves.

Both operators need chains of one length, as the melt cells of
:mod:`polyequil.melts` have, and drop the velocities, which the relaxation
draws afresh.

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
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.errors import ValidationError
from polyequil.melts.cell.affine import affine_stretch

# ============================================================
# CONSTANTS
# ============================================================

# Bracket of ln s for the bond-angle map: at |ln s| = 60 every angle is within
# 1e-26 rad of straight or of fully folded, beyond any reachable target.
_LOG_SCALE_BRACKET = 60.0
# A plane through two bonds this close to parallel is undefined; the torsion
# frame then falls back to a fixed perpendicular (an exactly straight angle,
# which the map keeps straight).
_PARALLEL = 1e-12

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]

# ============================================================
# PUBLIC API
# ============================================================


def align(
    config: ChainConfiguration,
    stretch: float,
    *,
    axis: int = 2,
    frame: str = "cell",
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
    config : ChainConfiguration
        One frame; all chains of one length, at least two beads each.
    stretch : float
        Hencky strain lambda along ``axis``; 0 returns ``config`` itself.
    axis : int, optional
        Stretch axis: 0, 1 or 2 for x, y or z (default z).
    frame : str, optional
        ``"cell"`` (default; orientation only) or ``"chains"``.

    Returns
    -------
    ChainConfiguration
        The deformed frame, positions wrapped into its box with matching
        image flags; same topology, step, time and units; no velocities.

    Raises
    ------
    ValidationError
        If the chains differ in length, or as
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
    chains = _chains(config)
    lo = config.box.lo
    deformed, lengths = affine_stretch(
        chains - lo, config.box.lengths, stretch, axis=axis, frame=frame
    )
    if stretch == 0.0:
        return config
    return _with_positions(config, deformed + lo, Box(lo=lo, lengths=lengths))


def stiffen(config: ChainConfiguration, amplitude: float) -> ChainConfiguration:
    """Return the frame with its chains stiffened by ``exp(amplitude)`` in C_inf.

    Every bond angle theta (0 is straight) becomes theta' with
    ``tan(theta' / 2) = s tan(theta / 2)``, where the one s of the cell makes
    ``(1 + c') / (1 - c') = exp(amplitude) (1 + c) / (1 - c)`` for the mean
    bond-angle cosines c before and c' after
    (``conventions.STIFFNESS_OPERATOR``). Bond lengths and torsions are
    kept; each chain is rebuilt from its first bond, then rotated onto its
    old end-to-end direction and moved back to its old centre of mass. The
    box and the bead count are unchanged, so the density is exact.

    Parameters
    ----------
    config : ChainConfiguration
        One frame; all chains of one length, at least three beads each.
    amplitude : float
        lambda, the natural log of the change in the freely rotating C_inf:
        positive stiffens, negative softens; 0 returns ``config`` itself.

    Returns
    -------
    ChainConfiguration
        The stiffened frame, positions wrapped with matching image flags;
        same box, topology, step, time and units; no velocities.

    Raises
    ------
    ValidationError
        If ``amplitude`` is not a finite real number, the chains differ in
        length or have fewer than three beads, or the target is out of reach
        (a mean cosine that rounds to +1 or -1, or that no s attains).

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
    chains = _chains(config)
    if chains.shape[1] < 3:
        raise ValidationError(
            f"stiffen needs chains of at least three beads (bond angles), "
            f"got {chains.shape[1]}"
        )
    if amplitude == 0.0:
        return config
    bonds = np.diff(chains, axis=1)
    lengths = np.linalg.norm(bonds, axis=2)
    u = bonds / lengths[..., None]
    half_cos, half_sin, torsion = _internal(u)
    scale = _angle_scale(half_cos, half_sin, float(amplitude))
    bend = 2.0 * np.arctan2(scale * half_sin, half_cos)
    rebuilt = _rebuild(u[:, 0], bend, torsion, lengths, chains[:, 0])
    return _with_positions(config, _restore(chains, rebuilt), config.box)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _chains(config: ChainConfiguration) -> FloatArray:
    """Return unwrapped positions (n_chains, n_beads, 3); raise unless equal chains."""
    lengths = config.topology.chain_lengths
    if np.any(lengths != lengths[0]):
        raise ValidationError(
            "artifact operators need chains of the same length, got lengths "
            f"{sorted({int(n) for n in lengths})}"
        )
    return config.unwrapped().reshape(lengths.size, int(lengths[0]), 3)


def _with_positions(
    config: ChainConfiguration, chains: FloatArray, box: Box
) -> ChainConfiguration:
    """Return ``config`` with new unwrapped positions in ``box``, no velocities."""
    unwrapped = chains.reshape(-1, 3)
    images = box.image_flags(unwrapped)
    return ChainConfiguration(
        box,
        unwrapped - images * box.lengths,
        images.astype(np.int32),
        config.topology,
        config.step,
        config.time,
        units=config.units,
    )


def _check_amplitude(amplitude: float) -> None:
    """Raise ValidationError unless ``amplitude`` is a finite real number."""
    real = isinstance(amplitude, int | float | np.integer | np.floating)
    if not real or isinstance(amplitude, bool | np.bool_):
        raise ValidationError(f"amplitude must be a real number, got {amplitude!r}")
    if not math.isfinite(amplitude):
        raise ValidationError(f"amplitude must be finite, got {amplitude!r}")


def _perpendicular(b: FloatArray) -> FloatArray:
    """Return a unit vector normal to each unit row of ``b``, fixed by ``b`` alone."""
    axis = np.eye(3)[np.argmin(np.abs(b), axis=-1)]
    normal = axis - np.sum(axis * b, axis=-1, keepdims=True) * b
    out: FloatArray = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    return out


def _frame(
    before: FloatArray | None, current: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return the unit vectors (a, c) normal to ``current`` that measure torsions.

    ``a`` points along the part of the bond ``before`` normal to ``current``
    (the fixed perpendicular when there is no such bond or it is parallel),
    and ``c = current x a``.
    """
    fallback = _perpendicular(current)
    if before is None:
        return fallback, np.cross(current, fallback)
    normal = before - np.sum(before * current, axis=-1, keepdims=True) * current
    size = np.linalg.norm(normal, axis=-1, keepdims=True)
    a = np.where(size > _PARALLEL, normal / np.maximum(size, _PARALLEL), fallback)
    return a, np.cross(current, a)


def _internal(u: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return cos and sin of half of every bond angle, and every torsion.

    ``u`` holds the unit bonds, shape (n_chains, n_bonds, 3); angle i and
    torsion i belong to bond i + 1, relative to bonds i and i - 1.
    """
    previous, current = u[:, :-1], u[:, 1:]
    cosine = np.sum(previous * current, axis=2)
    sine = np.linalg.norm(np.cross(previous, current), axis=2)
    half = 0.5 * np.arctan2(sine, cosine)
    torsion = np.empty_like(cosine)
    for i in range(cosine.shape[1]):
        before = u[:, i - 1] if i > 0 else None
        a, c = _frame(before, u[:, i])
        torsion[:, i] = np.arctan2(
            np.sum(u[:, i + 1] * c, axis=1), np.sum(u[:, i + 1] * a, axis=1)
        )
    return np.cos(half), np.sin(half), torsion


def _angle_scale(half_cos: FloatArray, half_sin: FloatArray, amplitude: float) -> float:
    """Return the s that changes (1 + c) / (1 - c) by exp(amplitude)."""
    c = float(np.mean(half_cos**2 - half_sin**2))
    ratio = math.exp(amplitude) * (1.0 + c) / (1.0 - c)
    target = (ratio - 1.0) / (ratio + 1.0)
    if not -1.0 < target < 1.0:
        raise ValidationError(
            f"amplitude {amplitude!r} is out of reach: the mean bond-angle cosine "
            f"would have to be {target!r}"
        )
    cos2, sin2 = half_cos**2, half_sin**2

    def excess(log_scale: float) -> float:
        k = math.exp(2.0 * log_scale)
        return float(np.mean((cos2 - k * sin2) / (cos2 + k * sin2))) - target

    low, high = excess(-_LOG_SCALE_BRACKET), excess(_LOG_SCALE_BRACKET)
    if not low > 0.0 > high:
        raise ValidationError(
            f"amplitude {amplitude!r} is out of reach for these bond angles "
            f"(mean cosine {target!r} wanted)"
        )
    root = brentq(excess, -_LOG_SCALE_BRACKET, _LOG_SCALE_BRACKET, xtol=1e-15)
    return math.exp(float(root))


def _rebuild(
    first: FloatArray,
    bend: FloatArray,
    torsion: FloatArray,
    lengths: FloatArray,
    start: FloatArray,
) -> FloatArray:
    """Return positions (n_chains, n_beads, 3) from internal coordinates."""
    n_chains, n_bonds = lengths.shape
    u = np.empty((n_chains, n_bonds, 3))
    u[:, 0] = first
    for i in range(n_bonds - 1):
        before = u[:, i - 1] if i > 0 else None
        a, c = _frame(before, u[:, i])
        side = np.cos(torsion[:, i, None]) * a + np.sin(torsion[:, i, None]) * c
        u[:, i + 1] = (
            np.cos(bend[:, i, None]) * u[:, i] + np.sin(bend[:, i, None]) * side
        )
    steps = np.cumsum(u * lengths[..., None], axis=1)
    return np.concatenate([start[:, None], start[:, None] + steps], axis=1)


def _restore(old: FloatArray, new: FloatArray) -> FloatArray:
    """Rotate each new chain onto the old end-to-end direction, then re-centre it."""
    r_old, r_new = old[:, -1] - old[:, 0], new[:, -1] - new[:, 0]
    a = r_new / np.linalg.norm(r_new, axis=1, keepdims=True)
    b = r_old / np.linalg.norm(r_old, axis=1, keepdims=True)
    v, cosine = np.cross(a, b), np.sum(a * b, axis=1)
    k = np.zeros((a.shape[0], 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    k -= np.transpose(k, (0, 2, 1))
    # Rodrigues: R = I + K + K^2 / (1 + cos), unstable only near cos = -1,
    # where a half turn about a normal of a is used instead.
    with np.errstate(divide="ignore", invalid="ignore"):
        rotation = np.eye(3) + k + (k @ k) / (1.0 + cosine)[:, None, None]
    flipped = cosine < -1.0 + 1e-12
    if np.any(flipped):
        n = _perpendicular(a[flipped])
        rotation[flipped] = 2.0 * n[:, :, None] * n[:, None, :] - np.eye(3)
    centred = new - new.mean(axis=1, keepdims=True)
    turned = np.einsum("cij,cnj->cni", rotation, centred)
    restored: FloatArray = turned + old.mean(axis=1, keepdims=True)
    return restored
