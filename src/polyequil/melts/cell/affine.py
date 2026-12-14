r"""
Align a Kremer-Grest cell by a volume-preserving uniaxial affine stretch.

This is the alignment artifact of docs/design.md, section 4 ("Artifact
operators"): "volume-preserving uniaxial affine deformation of chain
conformations by stretch lambda at fixed density", applied to a reference
cell and followed by a short local relaxation (the preparation protocol)
that removes the overlaps it creates. It is an optional step between
build_melt (and prepack) and make_protocol, and it is a different state from
build_melt --alignment, which biases the growth of single bonds.

The operator
------------
lambda (--stretch) is the Hencky (true) strain along the axis a (--axis,
default z). The stretch ratio is Lambda = exp(lambda), and every length is
multiplied by

    f_a = Lambda = exp(lambda)             along the axis,
    f_t = Lambda^(-1/2) = exp(-lambda / 2) along the two transverse axes,

so f_a f_t^2 = 1: the deformation gradient F = diag(f_t, f_t, f_a) (for
a = z) has determinant 1. lambda = 0 is the identity, bit for bit;
lambda < 0 compresses along the axis; two stretches along one axis compose
by adding their lambda. For small lambda, Lambda = 1 + lambda, the
engineering strain.

Two frames (--frame) apply the same F to every chain conformation and differ
in what happens between chains:

- cell (default): the whole periodic cell is deformed, r -> F r for every
  unwrapped bead position and L -> F L for the box (the origin stays at 0).
  The volume, and so the density, is kept to round-off; the box becomes
  orthorhombic. Fractional coordinates are unchanged, so the cell stays as
  homogeneous as it was: a density wave of wavevector q moves to F^-1 q
  with the same amplitude. This is the step strain of melt rheology.
- chains: every chain is deformed about its own centre of mass,
  r -> c + F (r - c), and the box and the centres c stay where they were.
  The density is kept exactly, and all cells of a series share one box, but
  the chains no longer fill space as evenly as before (the correlation
  between where a chain is and what shape it has is broken), so this frame
  adds a density artifact to the orientational one.

In both frames every vector between two beads of one chain transforms as
d -> F d. With <.> the average over chains:

    <R_a^2> -> Lambda^2 <R_a^2>,    <R_t^2> -> <R_t^2> / Lambda
    (the same for the components of R_g^2 and of every internal distance),
    a bond of length b at angle theta to the axis gets the length
    b sqrt(Lambda^2 cos^2 theta + sin^2 theta / Lambda)
    and the angle theta' with tan theta' = Lambda^(-3/2) tan theta.

Bond order. For bonds that start isotropic, the bond order about the axis,
S = <P2(cos theta')>, P2(c) = (3 c^2 - 1) / 2, follows from averaging
cos^2 theta' = A c^2 / (1 + (A - 1) c^2), A = Lambda^3, over c = cos theta
uniform on [0, 1] (isotropic_bond_order)::

    <cos^2 theta'> = A / (A - 1) (1 - arctan(k) / k),    k = sqrt(A - 1),  A > 1
                   = A / (1 - A) (artanh(k) / k - 1),    k = sqrt(1 - A),  A < 1
    S = (3 <cos^2 theta'> - 1) / 2 = 3 lambda / 5 + O(lambda^2).

Every bond counts once, whatever its length, as in
build_melt.bond_order_tensor. seeds.json records this value next to the
measured one.

What the deformation does not preserve
--------------------------------------
- Bond lengths. An affine map changes them (factor between
  min(f_a, f_t) and max(f_a, f_t)); restoring them is the job of the local
  relaxation that follows, which is fast, while the deformation of the
  chain on larger scales relaxes slowly. Bonds are not rescaled here,
  because that would make the large-scale deformation non-affine. FENE
  bonds do not exist at or beyond R0 = 1.5 sigma, so a deformation whose
  longest bond reaches max_bond (--max-bond, default 1.5) is refused. With
  the longest bond b_max before, every 0 <= lambda < ln(max_bond / b_max)
  and every 0 >= lambda > -2 ln(max_bond / b_max) is safe: lambda < 0.441
  for build_melt --start-kuhn-length cells (b = 0.965), less for an
  equilibrated melt, whose bonds reach about 1.1 to 1.2. Bonds near 1.5
  carry very large FENE forces: protocols that start with other bonds
  (fast_pushoff.in, harmonic) tolerate them better than those that do not.
- Distances between chains. Beads move closer across the compressed
  directions, which is why a relaxation must follow.
- The box, in frame cell: the shortest edge is L exp(-``|lambda|`` / 2) or
  L exp(-lambda). The rule "box >= 3 R_g" (docs/design.md, section 4) is
  meant for the relaxed melt, so it needs lambda <= 2 ln(L / (3 R_g)) for
  lambda > 0; the command line warns if the deformed box breaks it. Chains
  and their periodic images deform together, so a chain that fitted the box
  still fits it.
- In frame chains the box does not follow, so a chain lengthened beyond the
  box would overlap its own periodic image: the deformation is refused if,
  along a direction that it lengthens, a chain's extent plus 2^(1/6) sigma
  exceeds the box edge (the rule of build_melt.aligned_box).

Usage
-----
    python -m polyequil.melts.cell.affine REPLICA_DIR --stretch LAMBDA
        [--axis x|y|z] [--frame cell|chains] [--max-bond 1.5]

reads REPLICA_DIR/initial.data (as written by build_melt.write_data, or by
prepack) and seeds.json, unwraps every chain with its image flags, deforms
the cell and writes initial.data again with the new box, positions wrapped
into it and new image flags; bonds and angles are the same. The original is
kept as initial_undeformed.data. --stretch 0 is the control: initial.data
is rewritten unchanged. The step is refused if the cell is already deformed,
if make_protocol has run (its files would describe the undeformed cell) and
for cells built with build_melt --alignment > 0 (two alignment artifacts in
one cell). No random numbers are used.

seeds.json
----------
An "affine" entry is added: "stretch" (lambda), "stretch_ratio" (Lambda),
"factors" (the three length factors), "axis", "frame", "max_bond",
"undeformed" (the name of the kept file), "bond_order_if_isotropic" (S
above) and "before" / "after", each the measurements of cell_measurements:
"bond_order" (<P2> about the axis), "bond_order_eigenvalues",
"mean_square_end_to_end" (<R^2>), "end_to_end_axis_fraction"
(<R_a^2> / <R^2>), "radius_of_gyration", "mean_bond_cosine",
"shortest_bond", "longest_bond", "max_chain_extent" (per axis),
"box_lengths", "min_box_edge_over_rg_estimate", "same_chain_close_pairs"
and "same_chain_close_pairs_through_image". The top-level "box_lengths" is
set to the new box ("box_length" is dropped when the box is no longer
cubic); the other top-level entries of build_melt (chain statistics,
alignment) still describe the cell as built.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
import math
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

from polyequil._run import write_json

# ----- local -----
from polyequil.errors import ValidationError
from polyequil.melts.cell._data import box_lengths, read_cell
from polyequil.melts.cell.build_melt import (
    BOX_PER_RG,
    WCA_CUTOFF,
    bond_order_tensor,
    chain_statistics,
    close_pairs,
    write_data,
)

# ============================================================
# CONSTANTS
# ============================================================

# Maximum extension R0 of the Kremer-Grest FENE bond, sigma (the .in files).
FENE_MAX_BOND = 1.5
AXES = ("x", "y", "z")
FRAMES = ("cell", "chains")
# Largest |lambda| accepted: a stretch ratio of 2e4, far beyond any chain.
MAX_STRETCH = 10.0
# Below this |Lambda^3 - 1| the closed form of isotropic_bond_order cancels.
_SERIES_BELOW = 1e-2
_SERIES_TERMS = 8
UNDEFORMED = "initial_undeformed.data"

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]

# ============================================================
# PUBLIC API
# ============================================================


def stretch_factors(stretch: float, axis: int = 2) -> FloatArray:
    """Return the three length factors of a uniaxial stretch at fixed volume.

    Parameters
    ----------
    stretch : float
        Hencky strain lambda along the axis; 0 is the identity.
    axis : int
        Stretch axis: 0, 1 or 2 for x, y or z.

    Returns
    -------
    np.ndarray
        Factors, shape (3,): exp(lambda) along the axis, exp(-lambda / 2)
        along the other two, so their product is 1.

    Raises
    ------
    ValidationError
        If stretch is not a finite real number with ``|stretch|`` <= MAX_STRETCH,
        or axis is not 0, 1 or 2.

    Examples
    --------
    >>> [round(f, 12) for f in stretch_factors(math.log(4.0)).tolist()]
    [0.5, 0.5, 4.0]
    >>> stretch_factors(0.0, axis=0).tolist()
    [1.0, 1.0, 1.0]
    """
    return np.exp(_exponents(stretch, axis))


def affine_stretch(
    x: FloatArray,
    box: float | FloatArray,
    stretch: float,
    *,
    axis: int = 2,
    frame: str = "cell",
    max_bond: float = FENE_MAX_BOND,
) -> tuple[FloatArray, FloatArray]:
    """Deform a cell by a uniaxial affine stretch at fixed volume.

    Every vector between beads of one chain is multiplied by
    stretch_factors(stretch, axis). In frame "cell" the bead positions and
    the box are too, so the cell stays as homogeneous as it was and only the
    orientation changes. In frame "chains" each chain is deformed about its
    centre of mass and the box is unchanged; the chains then fill space less
    evenly, which disturbs the density as well (module docstring).

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma, in a box
        from 0.
    box : float or np.ndarray
        Box length, or the three lengths (L_x, L_y, L_z), sigma.
    stretch : float
        Hencky strain lambda along the axis; 0 returns the input bit for bit.
    axis : int
        Stretch axis: 0, 1 or 2 for x, y or z.
    frame : str
        "cell" (orientation only) or "chains" (orientation and density).
    max_bond : float
        Refuse a deformation whose longest bond reaches this, sigma
        (math.inf: no limit). Not checked at stretch 0.

    Returns
    -------
    x_new : np.ndarray
        Deformed unwrapped positions, shape (n_chains, n_beads, 3), sigma.
    box_new : np.ndarray
        Box lengths after the deformation, shape (3,), sigma.

    Raises
    ------
    ValidationError
        If x is not finite or does not have shape (n_chains >= 1,
        n_beads >= 2, 3); if frame is unknown or max_bond is not positive; as
        stretch_factors and box_lengths; if the longest deformed bond is
        max_bond or longer; or if, in frame "chains", a chain lengthened by
        the deformation no longer fits the box edge less 2^(1/6) sigma.

    Examples
    --------
    One chain of two beads, with a bond along z, stretched by a factor 1.21:

    >>> x = np.array([[[1.0, 1.0, 1.0], [1.0, 1.0, 2.0]]])
    >>> x_new, box_new = affine_stretch(x, 4.0, math.log(1.21))
    >>> [round(v, 12) for v in box_new.tolist()]
    [3.636363636364, 3.636363636364, 4.84]
    >>> [round(v, 12) for v in (x_new[0, 1] - x_new[0, 0]).tolist()]
    [0.0, 0.0, 1.21]
    >>> x_new, box_new = affine_stretch(x, 4.0, math.log(1.21), frame="chains")
    >>> box_new.tolist(), [round(v, 12) for v in x_new[0, :, 2].tolist()]
    ([4.0, 4.0, 4.0], [0.895, 2.105])
    """
    lengths = box_lengths(box)
    _check_cell(x)
    if frame not in FRAMES:
        raise ValidationError(f"frame must be one of {FRAMES}, got {frame!r}")
    if not max_bond > 0.0:
        raise ValidationError(f"max_bond must be positive, got {max_bond}")
    exponents = _exponents(stretch, axis)
    if frame == "cell":
        factors = np.exp(exponents)
        x_new, box_new = x * factors, lengths * factors
    else:
        # x + (F - 1)(x - c) rather than c + F (x - c): exact at stretch 0.
        centres = x.mean(axis=1, keepdims=True)
        x_new, box_new = x + np.expm1(exponents) * (x - centres), lengths.copy()
    if stretch != 0.0:
        _check_bonds(x, x_new, stretch, max_bond)
        if frame == "chains":
            _check_fits(x_new, box_new, exponents)
    return x_new, box_new


def isotropic_bond_order(stretch: float) -> float:
    """Return the bond order about the axis of stretched isotropic bonds.

    The directions of isotropic bonds after a uniaxial affine stretch at
    fixed volume have S = <P2(cos theta')> = (3 <cos^2 theta'> - 1) / 2 with,
    for A = exp(3 stretch) and k = sqrt(``|A - 1|``),
    <cos^2 theta'> = A / (A - 1) (1 - arctan(k) / k) for A > 1 and
    A / (1 - A) (artanh(k) / k - 1) for A < 1 (module docstring). Near
    A = 1 the series A sum_j (1 - A)^j / (2 j + 3) is used instead.

    Parameters
    ----------
    stretch : float
        Hencky strain lambda along the axis.

    Returns
    -------
    float
        S, in (-1/2, 1): 0 at stretch 0, 3 stretch / 5 to first order.

    Raises
    ------
    ValidationError
        If stretch is not a finite real number with ``|stretch|`` <= MAX_STRETCH.

    Examples
    --------
    >>> isotropic_bond_order(0.0)
    0.0
    >>> round(isotropic_bond_order(0.1), 6), round(isotropic_bond_order(-0.1), 6)
    (0.061153, -0.05859)
    """
    _check_stretch(stretch)
    excess = math.expm1(3.0 * stretch)  # A - 1
    if abs(excess) < _SERIES_BELOW:
        cos2 = sum((-excess) ** j / (2 * j + 3) for j in range(_SERIES_TERMS))
    elif excess > 0.0:
        k = math.sqrt(excess)
        cos2 = (1.0 - math.atan(k) / k) / excess
    else:
        k = math.sqrt(-excess)
        cos2 = (math.atanh(k) / k - 1.0) / -excess
    return 1.5 * (1.0 + excess) * cos2 - 0.5


def bond_length_range(x: FloatArray) -> tuple[float, float]:
    """Return the shortest and the longest bond length of a cell, sigma.

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.

    Returns
    -------
    shortest : float
        Shortest bond, sigma.
    longest : float
        Longest bond, sigma.

    Raises
    ------
    ValidationError
        If x is not finite or does not have shape (n_chains >= 1,
        n_beads >= 2, 3).

    Examples
    --------
    >>> x = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 3.0, 5.0]]])
    >>> bond_length_range(x)
    (1.0, 5.0)
    """
    _check_cell(x)
    lengths = np.linalg.norm(np.diff(x, axis=1), axis=2)
    return float(np.min(lengths)), float(np.max(lengths))


def cell_measurements(
    x: FloatArray, box: float | FloatArray, axis: int = 2
) -> dict[str, Any]:
    """Measure what is needed to interpret a cell before or after a stretch.

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.
    box : float or np.ndarray
        Box length, or the three lengths (L_x, L_y, L_z), sigma.
    axis : int
        Axis a the order and the chain shape refer to: 0, 1 or 2.

    Returns
    -------
    dict[str, Any]
        "bond_order": <P2(cos theta_a)> over all bonds, the element Q_aa of
        build_melt.bond_order_tensor; "bond_order_eigenvalues": the
        eigenvalues of that tensor, ascending; "mean_square_end_to_end":
        <R^2>, sigma^2; "end_to_end_axis_fraction": <R_a^2> / <R^2> (1/3 when
        isotropic); "radius_of_gyration": sqrt(<R_g^2>), sigma;
        "mean_bond_cosine": mean cosine between successive bonds (None for
        chains of one bond); "shortest_bond", "longest_bond", sigma;
        "max_chain_extent": the largest extent of any chain along x, y and
        z, sigma; "box_lengths", sigma; "same_chain_close_pairs" and
        "same_chain_close_pairs_through_image" (build_melt.close_pairs).

    Raises
    ------
    ValidationError
        If x is not finite or does not have shape (n_chains >= 1,
        n_beads >= 2, 3), axis is not 0, 1 or 2, every chain ends where it
        starts (build_melt.chain_statistics), a bond has zero length
        (build_melt.chain_statistics, bond_order_tensor), or as box_lengths.

    Examples
    --------
    One straight chain of three beads along x, one sigma apart:

    >>> x = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    >>> along, across = cell_measurements(x, 8.0, 0), cell_measurements(x, 8.0)
    >>> along["bond_order"], across["bond_order"]
    (1.0, -0.5)
    >>> along["end_to_end_axis_fraction"], across["end_to_end_axis_fraction"]
    (1.0, 0.0)
    >>> along["longest_bond"], along["max_chain_extent"]
    (1.0, [2.0, 0.0, 0.0])
    """
    lengths = box_lengths(box)
    _check_cell(x)
    _check_axis(axis)
    q = bond_order_tensor(x)
    # chain_statistics measures along z: put the axis there.
    last = [i for i in range(3) if i != axis] + [axis]
    stats = chain_statistics(x[:, :, last])
    shortest, longest = bond_length_range(x)
    # Only the two totals: build_melt may return more detail after them.
    close, through_image = close_pairs(x, lengths)[:2]
    return {
        "bond_order": float(q[axis, axis]),
        "bond_order_eigenvalues": np.linalg.eigvalsh(q).tolist(),
        "mean_square_end_to_end": stats["mean_square_end_to_end"],
        "end_to_end_axis_fraction": stats["end_to_end_z_fraction"],
        "radius_of_gyration": stats["radius_of_gyration"],
        "mean_bond_cosine": stats["mean_bond_cosine"],
        "shortest_bond": shortest,
        "longest_bond": longest,
        "max_chain_extent": np.ptp(x, axis=1).max(axis=0).tolist(),
        "box_lengths": lengths.tolist(),
        "same_chain_close_pairs": close,
        "same_chain_close_pairs_through_image": through_image,
    }


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _check_stretch(stretch: float) -> None:
    """Raise ValidationError unless stretch is a usable Hencky strain."""
    real = isinstance(stretch, int | float | np.integer | np.floating)
    if not real or isinstance(stretch, bool | np.bool_):
        raise ValidationError(f"stretch must be a real number, got {stretch!r}")
    if not abs(stretch) <= MAX_STRETCH:  # also refuses NaN
        raise ValidationError(
            f"stretch must be finite with |stretch| <= {MAX_STRETCH:g}, got {stretch}"
        )


def _check_axis(axis: int) -> None:
    """Raise ValidationError unless axis is 0, 1 or 2."""
    if isinstance(axis, bool) or axis not in (0, 1, 2):
        raise ValidationError(f"axis must be 0, 1 or 2, got {axis!r}")


def _check_cell(x: FloatArray) -> None:
    """Raise ValidationError unless x is finite, (n_chains, n_beads >= 2, 3)."""
    shape = np.shape(x)
    if len(shape) != 3 or shape[2] != 3 or shape[0] < 1 or shape[1] < 2:
        raise ValidationError(
            f"need x of shape (n_chains, n_beads >= 2, 3), got {shape}"
        )
    if not np.all(np.isfinite(x)):
        raise ValidationError("x has positions that are not finite")


def _exponents(stretch: float, axis: int) -> FloatArray:
    """Return ln of the length factors: lambda on the axis, -lambda / 2 off it."""
    _check_stretch(stretch)
    _check_axis(axis)
    exponents = np.full(3, -0.5 * float(stretch))
    exponents[axis] = float(stretch)
    return exponents


def _check_bonds(
    x: FloatArray, x_new: FloatArray, stretch: float, max_bond: float
) -> None:
    """Raise ValidationError if the longest deformed bond reaches max_bond."""
    longest = bond_length_range(x_new)[1]
    if longest < max_bond:
        return
    before = bond_length_range(x)[1]
    message = (
        f"stretch {stretch:g} makes the longest bond {longest:.4f} sigma "
        f"(was {before:.4f}), not below max_bond = {max_bond:g}"
    )
    if before < max_bond:
        room = math.log(max_bond / before)
        safe = room if stretch > 0.0 else -2.0 * room
        message += f"; any stretch between 0 and {safe:.4f} is safe"
    raise ValidationError(message)


def _check_fits(x_new: FloatArray, box: FloatArray, exponents: FloatArray) -> None:
    """Raise ValidationError if a lengthened chain can touch its own image."""
    extent = np.ptp(x_new, axis=1).max(axis=0)
    too_long = np.flatnonzero((exponents > 0.0) & (extent + WCA_CUTOFF > box))
    if too_long.size:
        k = int(too_long[0])
        raise ValidationError(
            f"frame 'chains': a chain is {extent[k]:.4f} sigma long along "
            f"{AXES[k]} after the deformation, more than the box edge "
            f"{box[k]:.4f} less {WCA_CUTOFF:.4f}; use frame 'cell' or a "
            "smaller stretch"
        )


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "replica", type=Path, help="directory with initial.data, seeds.json"
    )
    ap.add_argument(
        "--stretch",
        type=float,
        required=True,
        help="Hencky strain lambda along the axis (0: no deformation)",
    )
    ap.add_argument("--axis", choices=AXES, default="z", help="stretch axis")
    ap.add_argument(
        "--frame",
        choices=FRAMES,
        default="cell",
        help="cell: deform the whole cell with its box, which changes only "
        "the orientation; chains: deform each chain about its centre of mass "
        "in the unchanged box, which also disturbs the density",
    )
    ap.add_argument(
        "--max-bond",
        type=float,
        default=FENE_MAX_BOND,
        help="refuse a deformation whose longest bond reaches this, sigma",
    )
    return ap


def _refusal(replica: Path, seeds: dict[str, Any]) -> str | None:
    """Return why the replica must not be deformed, or None if it may be."""
    if "affine" in seeds:
        return f"{replica} is already deformed"
    if "protocol_parameters" in seeds:
        return (
            f"{replica}: make_protocol has already run; deform before it, "
            "or its files would describe the undeformed cell"
        )
    if seeds.get("alignment", 0.0) > 0.0:
        return (
            f"{replica} was built with --alignment {seeds['alignment']:g}: an "
            "affine stretch is meant for an isotropic reference cell"
        )
    return None


def _measure(
    x: FloatArray, box: FloatArray, axis: int, rg: float | None
) -> dict[str, Any]:
    """Return cell_measurements plus the shortest box edge in units of rg."""
    measured = cell_measurements(x, box, axis)
    ratio = None if rg is None else float(np.min(box)) / rg
    return measured | {"min_box_edge_over_rg_estimate": ratio}


def _record(
    a: argparse.Namespace, before: dict[str, Any], after: dict[str, Any]
) -> dict[str, Any]:
    """Return the "affine" entry of seeds.json."""
    axis = AXES.index(a.axis)
    return {
        "operator": "volume-preserving uniaxial affine deformation "
        "(docs/design.md, section 4): lengths times exp(stretch) along the "
        "axis and exp(-stretch / 2) across it",
        "stretch": a.stretch,
        "stretch_ratio": math.exp(a.stretch),
        "factors": stretch_factors(a.stretch, axis).tolist(),
        "axis": a.axis,
        "frame": a.frame,
        "max_bond": a.max_bond,
        "undeformed": UNDEFORMED,
        "bond_order_if_isotropic": isotropic_bond_order(a.stretch),
        "before": before,
        "after": after,
    }


def _report(replica: Path, record: dict[str, Any]) -> None:
    """Print the result, and a warning if the box is now short of 3 R_g."""
    before, after = record["before"], record["after"]
    print(
        f"{replica}: affine stretch {record['stretch']:g} along {record['axis']} "
        f"(frame {record['frame']}), bond order {before['bond_order']:.4f} -> "
        f"{after['bond_order']:.4f}, <R^2> {before['mean_square_end_to_end']:.3f}"
        f" -> {after['mean_square_end_to_end']:.3f}, bonds "
        f"{after['shortest_bond']:.4f} to {after['longest_bond']:.4f} sigma, box "
        + " ".join(f"{edge:.4f}" for edge in after["box_lengths"]),
        flush=True,
    )
    ratio, old = (
        after["min_box_edge_over_rg_estimate"],
        before["min_box_edge_over_rg_estimate"],
    )
    if ratio is not None and ratio < min(BOX_PER_RG, old):
        print(
            f"warning: the shortest box edge is now {ratio:.2f} R_g (estimate "
            f"of the undeformed melt), less than {BOX_PER_RG:g} R_g",
            file=sys.stderr,
            flush=True,
        )


# ============================================================
# __main__
# ============================================================


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line (argv, default sys.argv) and deform one replica."""
    ap = _parser()
    a = ap.parse_args(argv)
    seeds_path = a.replica / "seeds.json"
    data, undeformed = a.replica / "initial.data", a.replica / UNDEFORMED
    seeds = json.loads(seeds_path.read_text())
    refusal = _refusal(a.replica, seeds)
    if refusal is not None:
        ap.error(refusal)
    n_chains, n_beads = seeds["n_chains"], seeds["n_beads_per_chain"]
    flat, box, cell = read_cell(data)
    if not np.array_equal(cell.topology.chain_id, np.arange(len(flat)) // n_beads):
        ap.error(f"{data}: not {n_chains} chains of {n_beads} beads, chain by chain")
    x = flat.reshape(n_chains, n_beads, 3)
    axis, rg = AXES.index(a.axis), seeds.get("rg_estimate")
    try:
        x_new, box_new = affine_stretch(
            x, box, a.stretch, axis=axis, frame=a.frame, max_bond=a.max_bond
        )
    except ValidationError as error:
        ap.error(f"{a.replica}: {error}")
    record = _record(a, _measure(x, box, axis, rg), _measure(x_new, box_new, axis, rg))

    shutil.copyfile(data, undeformed)
    write_data(data, x_new, box_new)
    seeds["affine"] = record
    seeds["box_lengths"] = box_new.tolist()
    if "box_length" in seeds and not np.all(box_new == box_new[0]):
        del seeds["box_length"]  # build_melt records it for cubic boxes only
    write_json(seeds_path, seeds)
    _report(a.replica, record)


if __name__ == "__main__":
    main()
