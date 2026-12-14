"""
How much of an artifact survives the relaxation: the retained amplitude lambda_eff.

An artifact operator (:mod:`polyequil.artifacts`) sets the nominal amplitude
lambda of a branch; the relaxation that removes its overlaps also relaxes
part of the artifact. The amplitude left is measured on the branch's frames
(at t = 0, the end of the relaxation, and at the end of the production) at
two scales per operator, each as a paired difference from the zero0 branch
of the same parent (``conventions.RETAINED_AMPLITUDE``):

=========  ======  ===================================================
operator   scale   measure g of one frame
=========  ======  ===================================================
align      chain   (1/3) ln(<R_a^2> / <R_perp^2>), end-to-end vectors
align      bond    <P2(u . e_a)> of the bonds
stiffen    angle   ln((1 + c) / (1 - c)), c the mean bond-angle cosine
stiffen    chain   ln <R^2(N - 1)>
=========  ======  ===================================================

lambda_eff of a parent is g(branch) - g(zero0) in units of lambda: for
align on the bond scale times ``lambda / isotropic_bond_order(lambda)``,
the order a stretch of isotropic bonds by lambda gives. ``align(frame,
lambda)`` moves the chain measure by exactly lambda, and ``stiffen(frame,
lambda)`` the angle measure; the other two scales show how far the artifact
reaches beyond what the operator fixes. lambda_eff is reported next to the
nominal lambda; it never rescales lambda* (the threshold stays in nominal
lambda).

The functions are pure: positions in, numbers out, no files and no LAMMPS.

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
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil._validation import is_real
from polyequil.errors import ValidationError
from polyequil.indices import Estimate, paired_estimate
from polyequil.melts.cell.affine import isotropic_bond_order
from polyequil.melts.cell.build_melt import bond_order_tensor, chain_statistics

# ============================================================
# CONSTANTS
# ============================================================

# The scales lambda_eff is measured at, per operator.
SCALES: dict[str, tuple[str, ...]] = {
    "align": ("chain", "bond"),
    "stiffen": ("angle", "chain"),
}

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]

# ============================================================
# PUBLIC API
# ============================================================


def amplitude_measure(
    chains: FloatArray, operator: str, scale: str, *, axis: int = 2
) -> float:
    """Return the measure g of one frame whose branch difference is lambda_eff.

    Parameters
    ----------
    chains : np.ndarray
        Unwrapped positions of chains of one length, shape (n_chains,
        n_beads, 3), sigma.
    operator : str
        ``"align"`` or ``"stiffen"``.
    scale : str
        One of ``SCALES[operator]``.
    axis : int, optional
        The stretch axis of align: 0, 1 or 2 (default z); not used by
        stiffen.

    Returns
    -------
    float
        align, chain: (1/3) ln(<R_a^2> / <R_perp^2>) over the end-to-end
        vectors R, with <R_perp^2> per transverse component; align, bond:
        <P2(u . e_a)> over all bonds; stiffen, angle: ln((1 + c) / (1 - c))
        with c the mean cosine between consecutive bonds (1 straight);
        stiffen, chain: ln <R^2> (module docstring).

    Raises
    ------
    ValidationError
        If the operator, the scale or the axis is unknown, ``chains`` is not
        finite or not of shape (n_chains >= 1, n_beads >= 2, 3), the angle
        scale has chains of fewer than three beads, a bond has zero length
        (build_melt.chain_statistics, bond_order_tensor; on any scale for
        chains of three beads or more), or the measure is not finite (e.g.
        no transverse extent, every angle straight, or every chain closed on
        itself).

    Examples
    --------
    One chain of three beads bent at a right angle in the xz plane:

    >>> x = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]]])
    >>> amplitude_measure(x, "align", "bond"), amplitude_measure(x, "stiffen", "angle")
    (0.25, 0.0)
    >>> round(amplitude_measure(x, "stiffen", "chain"), 12)  # ln 2
    0.69314718056
    """
    _check_scale(operator, scale)
    if axis not in (0, 1, 2):
        raise ValidationError(f"axis must be 0, 1 or 2, got {axis!r}")
    x = np.asarray(chains, dtype=np.float64)
    if x.ndim != 3 or x.shape[2] != 3 or x.shape[0] < 1 or x.shape[1] < 2:
        raise ValidationError(
            f"need chains of shape (n_chains, n_beads >= 2, 3), got {x.shape}"
        )
    if not np.all(np.isfinite(x)):
        chain, bead, _ = (int(k) for k in np.argwhere(~np.isfinite(x))[0])
        raise ValidationError(
            f"the positions must be finite; chain {chain}, bead {bead} is at "
            f"{x[chain, bead].tolist()}"
        )
    if scale == "angle" and x.shape[1] < 3:
        raise ValidationError(
            f"the angle scale needs chains of at least three beads, got {x.shape[1]}"
        )
    # chain_statistics measures along z: put the axis there.
    last = [i for i in range(3) if i != axis] + [axis]
    try:
        stats = chain_statistics(x[:, :, last])
    except ValidationError as exc:  # every chain closes: <R^2> = 0 (D-071)
        raise ValidationError(
            f"the {operator} measure on the {scale} scale is not finite for "
            f"these chains ({exc})"
        ) from exc
    value = _measure(x, operator, scale, axis, stats)
    if not math.isfinite(value):
        raise ValidationError(
            f"the {operator} measure on the {scale} scale is not finite for "
            f"these chains (got {value!r})"
        )
    return value


def retained_amplitude(
    level: ArrayLike, base: ArrayLike, operator: str, scale: str, amplitude: float
) -> Estimate:
    """Return lambda_eff over parents: the paired difference of the measures.

    Parameters
    ----------
    level, base : ArrayLike
        :func:`amplitude_measure` of one frame of every parent, in the
        branch of the level and in its zero0 branch, shape (M,); entry i of
        both from parent i.
    operator, scale : str
        As for :func:`amplitude_measure`.
    amplitude : float
        The nominal lambda of the level, positive.

    Returns
    -------
    Estimate
        Mean and standard error over parents of ``level - base``
        (:func:`polyequil.indices.paired_estimate`), in units of lambda: for
        align on the bond scale times ``amplitude /
        isotropic_bond_order(amplitude)``.

    Raises
    ------
    ValidationError
        If the operator or the scale is unknown, ``amplitude`` is not a
        positive finite number within ``melts.cell.affine.MAX_STRETCH``, the
        measures are not one finite value per parent of the same shape, or
        there are fewer than two parents.

    Examples
    --------
    >>> got = retained_amplitude([0.21, 0.19, 0.2], [0.0, 0.0, 0.0], "stiffen",
    ...                          "angle", 0.2)
    >>> round(float(got.value), 12), round(float(got.error), 12)
    (0.2, 0.005773502692)
    """
    _check_scale(operator, scale)
    if not (is_real(amplitude, numpy=False) and amplitude > 0.0):  # refuses NaN
        raise ValidationError(f"amplitude must be a positive number, got {amplitude!r}")
    factor = 1.0
    if scale == "bond":
        factor = amplitude / isotropic_bond_order(amplitude)
    first, second = np.asarray(level), np.asarray(base)
    if first.ndim != 1 or second.ndim != 1:
        raise ValidationError(
            f"need one value per parent, shape (M,), got {first.shape} and "
            f"{second.shape}"
        )
    pair = paired_estimate(first[None], second[None])
    return Estimate(factor * pair.value[0], factor * pair.error[0])


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _check_scale(operator: str, scale: str) -> None:
    """Raise ValidationError unless the operator and its scale are known."""
    if operator not in SCALES:
        raise ValidationError(
            f"unknown operator {operator!r}; known: {', '.join(SCALES)}"
        )
    if scale not in SCALES[operator]:
        raise ValidationError(
            f"unknown scale {scale!r} for {operator}; known: "
            f"{', '.join(SCALES[operator])}"
        )


def _measure(
    x: FloatArray,
    operator: str,
    scale: str,
    axis: int,
    stats: dict[str, float | None],
) -> float:
    """Return the measure; NaN or infinity where it is undefined."""
    r2 = stats["mean_square_end_to_end"]
    assert r2 is not None, "chain_statistics always measures R^2"
    if operator == "align" and scale == "bond":
        return float(bond_order_tensor(x)[axis, axis])
    if operator == "align":
        fraction = stats["end_to_end_z_fraction"]
        assert fraction is not None, "R^2 is measured"
        if not 0.0 < fraction < 1.0:
            return math.nan
        return math.log(2.0 * fraction / (1.0 - fraction)) / 3.0
    if scale == "angle":
        c = stats["mean_bond_cosine"]
        assert c is not None, "checked: three beads"
        return math.log((1.0 + c) / (1.0 - c)) if -1.0 < c < 1.0 else math.nan
    assert r2 > 0.0, "chain_statistics refuses <R^2> = 0"
    return math.log(r2)
