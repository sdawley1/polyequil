r"""
Pre-pack a random-walk melt: move whole chains to even out the bead density.

Optional step between build_melt and the LAMMPS preparation protocol
(any of the .in files of ../protocols).
build_melt places chains at uniformly random positions, so the bead density
fluctuates strongly on the scale of a chain; the push-off then has to squeeze
those fluctuations out, which deforms the chains. Pre-packing reduces the
fluctuations first, while beads may still overlap. Chain conformations never
change: every move is a rigid-body move of a whole chain. Two methods are
offered (--method): auhl, a published one, and gamers_style, ours.

Usage
-----
    python -m polyequil.melts.cell.prepack REPLICA_DIR [--method auhl|gamers_style]
        [options]

reads REPLICA_DIR/initial.data (as written by build_melt.write_data) and
seeds.json, unwraps every chain with its image flags, moves chains, re-wraps
into [0, L)^3 with new image flags and writes initial.data again. The original
is kept as initial_unpacked.data. Only the coordinates and image flags of the
Atoms section change; every other line (header, Bonds, Angles) is copied
unchanged. polyequil-kg does this for every new replica when --prepack is given.

Random numbers come from
np.random.default_rng(np.random.SeedSequence(root_seed, spawn_key=(1,))), a
stream separate from build_melt's, so the walk, velocity and Langevin seeds
of the replica are untouched. The same root seed and options give a
byte-identical initial.data.

Method "auhl"
-------------
Auhl, Everaers, Grest, Kremer and Plimpton, "Equilibration of long chain
polymer melts in computer simulations", J. Chem. Phys. 119, 12718 (2003),
section VI.A.

From the paper:

- Chains are phantom (no excluded volume) and rigid. Every move changes the
  position or orientation of an entire chain, so single-chain statistics are
  untouched.
- Merit function E = <n^2> - <n>^2, where n_i is the number of particles
  within distance d of particle i and the averages run over all particles i.
  E = 0 for a homogeneous system.
- Zero-temperature Monte Carlo: a move is accepted only if it lowers E.
- d is decreased from 4 sigma to 2 sigma during the run (--d-start, --d-end).
- Five move types: translation of a chain in a random direction; rotation by
  a random angle about a random axis through the chain's centre of mass;
  reflection in a random mirror plane through the centre of mass; inversion
  through the centre of mass; exchange of two chains, each moved rigidly so
  that its centre of mass lands where the other's was.
- A linked-cell structure gives the n_i efficiently.

Our choices (the paper does not specify them; all are listed under
"our_choices" in seeds.json, and all but the first two are command-line
options):

- n_i does not count particle i itself. (Counting it would add 1 to every
  n_i, which leaves E unchanged.)
- Periodic boundaries: n_i uses the minimum-image distance.
- d schedule (--n-stages, default 5): d is constant within a stage and equally
  spaced between stages, 4, 3.5, 3, 2.5, 2 sigma by default.
- Stopping rule (--sweeps-per-stage, default 100; --min-acceptance, default
  0, i.e. off): a sweep is one attempted move per chain. A stage ends after
  --sweeps-per-stage sweeps, or earlier after a sweep in which fewer than
  --min-acceptance of the attempts were accepted. With N = 50, 1000 chains,
  the low-q S(q) stopped improving by 100 sweeps (20, 50, 100, 200 tested),
  although E still falls slowly and 1-5% of moves are still accepted.
- Choice of move: each attempt picks a chain uniformly at random and a move
  type at random with the relative weights --move-weights (default equal, in
  the order translation rotation reflection inversion exchange). The partner
  of an exchange is uniform among the other chains.
- Translation (--max-translation, default half the shortest box edge): direction
  uniform on the sphere, length uniform in [0, max). Chains are phantom, so
  long steps cost nothing, and they are what removes the longest-wavelength
  fluctuations: in tests (N = 50, 5e4 beads, kappa = 0) steps of up to 4 sigma
  left the lowest-q S(q) several times higher than steps of up to L / 2.
- Rotation (--max-rotation, default 180 degrees): axis uniform on the sphere,
  angle uniform in [-max, max).
- Reflection: plane normal uniform on the sphere.
- Aligned cells (build_melt --alignment, or deformed by affine with a
  stretch other than 0): rotations and reflections turn chains away from the
  alignment axis, so such a cell is
  refused unless both have weight 0 (--move-weights 1 0 0 1 1); translation,
  inversion and exchange keep every bond on its axis. (gamers_style only
  translates chains.)
- "Centre of mass" is the mean bead position (all masses are 1).

E is updated incrementally. A move changes n_j only for beads j within d of
the old or new positions of the moved beads, found through the linked cells
(cell edge >= d, rebuilt for each stage). The sums S1 = sum n_i and S2 = sum
n_i^2 are integers, so the test "E decreases" is exact, with no round-off. At
the end of each stage all n_i are recounted from scratch and compared with the
incrementally updated ones.

Method "gamers_style"
---------------------
The GAMERS code (github.com/webbtheosim/GAMERS; Metcalfe, Szukalo and Webb,
J. Chem. Theory Comput. 22, 441, 2026) evens out the density of its randomly
placed Kremer-Grest chains before its push-off. The paper does not describe
that step. This method takes its idea and nothing else: a zero-temperature
Monte Carlo that moves one random whole chain to a random place, without
turning it, and keeps the move if the bead counts in probe spheres become more
even (their variance drops). It is our own implementation of that idea and
does not reproduce the GAMERS code or its results; every choice below is
ours:

- Probes are fixed: a lattice of spheres at the middles of m_x m_y m_z equal
  cells of the box, m_a = ceil(L_a / R) along each edge L_a (the box may be
  orthorhombic), so the spacing is at most the radius R along every axis
  and the spheres cover the whole box. The merit is the variance of the bead
  counts over these probes (minimum-image distances, a bead counts if its
  distance is below R). Because the probes never change, the merit is a
  property of the configuration, and "lower" is decided exactly, on the
  integer p sum n^2 - (sum n)^2 over the p probes.
- R (--probe-radius) defaults to the root-mean-square radius of gyration of
  the chains in the cell: random placement creates density fluctuations on
  the scale of a chain. If that exceeds half the shortest box edge, the
  largest radius allowed (aligned chains in the narrow box of build_melt
  --alignment), the default is a sixth of that edge (default_probe_radius):
  probes as wide as half the box hardly respond to a density wave across it,
  and the pre-packing would leave it in place (DEFECTS.md, D-014). The radius
  sets what is evened: wavelengths above about three radii.
- A move puts the chain's centre (mean bead position) at a point uniform in
  the box. --attempts-per-chain (default 30) times the number of chains moves
  are attempted.
- Only the moved chain's contribution to the counts is recomputed; at the end
  all counts are recounted and compared with the updated ones.

Cost: each attempt is n_beads x p distance evaluations in NumPy, so the run
time grows as the square of the system size (seconds at 5 x 10^4 beads).

seeds.json
----------
A "prepack" entry is added: "method", "citation", and every parameter value
used, labelled by origin ("from_paper" and "our_choices" for auhl; "idea" and
"our_choices" for gamers_style). Then come "attempted" and "accepted" (per
move type for auhl), "merit_before" and "merit_after" (for auhl E of the
initial and final configuration at every d of the schedule, for gamers_style
the variance of the probe counts), for auhl "stages"
(E at the start and end of each stage), and "structure_factor_before" /
"structure_factor_after": the bead-density structure factor
S(q) = ``|sum_j exp(-i q.r_j)|^2`` / n_beads at the lowest wavevectors
q = 2 pi (n_x / L_x, n_y / L_y, n_z / L_z), every n_a in {-1, 0, 1}, averaged
over groups of wavevectors of equal ``|q|`` (shell_structure_factor). In a cubic
box these are the three shells ``|n|^2`` = 1, 2, 3, each with "n_squared", "q"
and "S"; the first entry is the lowest shell. In any other box (build_melt
--alignment) one ``|n|^2`` holds wavevectors of different length, and S differs
along z, the alignment axis, and across it, so the groups are also split by
``|n_z|`` and each entry adds "q_axial" (``|q_z|``), "q_transverse"
(sqrt(q_x^2 + q_y^2)) and "n_modes" (the number of modes averaged, q and -q
counted once). Entries with q_axial = 0 (across z) come first, then those
with ``|n_z|`` = 1, each by increasing q; S along z is the entry with
q_transverse = 0. The line printed at the end gives S of the first entry
before and after: the lowest shell of a cubic box, otherwise the longest
wavelength across z. The lowest wavevector along z is not the one printed
because chains that span L_z, as straight aligned chains do, have almost no
density wave along z wherever they are placed. (Before 12/2026 a box that is
not cubic was also recorded by ``|n|^2``, with "q" the mean ``|q|`` of wavevectors of
different length; those entries have no "q_axial".)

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
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar, cast

# ----- third party -----
import numpy as np
from numba import njit
from numpy.typing import NDArray

from polyequil._run import write_json

# ----- local -----
from polyequil.box import Box
from polyequil.errors import ValidationError
from polyequil.melts.cell._data import atom_lines, box_lengths, read_cell
from polyequil.reciprocal import collective_amplitudes, reciprocal_shells

# ============================================================
# CONSTANTS
# ============================================================

MOVES = ("translation", "rotation", "reflection", "inversion", "exchange")
# gamers_style's default probe radius, as a fraction of the shortest box edge,
# for chains whose radius of gyration exceeds half that edge: the largest of
# the fractions tried (1/2, 1/3, 1/4, 1/6) that evened the four longest
# density waves across the box (DEFECTS.md, D-014).
PROBE_EDGE_FRACTION = 1 / 6
AUHL = (
    "Auhl, Everaers, Grest, Kremer and Plimpton, J. Chem. Phys. 119, 12718 "
    "(2003), section VI.A"
)
GAMERS_STYLE = (
    "Our implementation of the idea behind the chain pre-packing step of the "
    "GAMERS code (github.com/webbtheosim/GAMERS; Metcalfe, Szukalo and Webb, "
    "J. Chem. Theory Comput. 22, 441, 2026; the step is not described in the "
    "paper). It does not reproduce the GAMERS code or its results."
)

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
_F = TypeVar("_F", bound=Callable[..., Any])
# Scratch arrays of _try_move: delta, moving, seen, touched, out.
_Work = tuple[IntArray, BoolArray, BoolArray, IntArray, IntArray]

# ============================================================
# PUBLIC API
# ============================================================


def shell_structure_factor(
    x: FloatArray, box: float | FloatArray
) -> list[dict[str, float]]:
    """Return the bead structure factor S(q) of the lowest wavevectors, by group.

    The wavevectors are q = 2 pi (n_x / L_x, n_y / L_y, n_z / L_z) with every
    n_a in {-1, 0, 1} (not all 0), and S(q) = ``|sum_j exp(-i q.r_j)|^2`` / n_beads
    (polyequil.conventions.S_K_NORMALIZATION). S is averaged over groups of
    wavevectors of equal ``|q|``, the shells of polyequil.reciprocal (SHELLS). In
    a box that is not cubic a shell is split further by ``|n_z|``, so that a
    group never mixes wavevectors along z, the axis of build_melt
    --alignment, with wavevectors across it, even where their lengths agree.

    Parameters
    ----------
    x : np.ndarray
        Positions, shape (n_chains, n_beads, 3), sigma (wrapped or not).
    box : float or np.ndarray
        Box length L, or the three lengths (L_x, L_y, L_z), sigma.

    Returns
    -------
    list[dict[str, float]]
        One entry per group. Cubic box: the three shells ``|n|^2`` = 1, 2, 3 in
        this order, each with "n_squared", "q" (the common ``|q|``, sigma^-1) and
        "S" (the mean over the group); they hold 3, 6 and 4 modes. Any other
        box: the same keys and "q_axial" (``|q_z|``), "q_transverse"
        (sqrt(q_x^2 + q_y^2)), both sigma^-1, and "n_modes", the number of
        modes averaged (q and -q are one mode; the S of a single mode
        scatters by about its own size). The groups with q_axial = 0 come
        first, then those with ``|n_z|`` = 1, each block by increasing q: five
        groups if L_x = L_y, seven otherwise. S along z is the entry with
        q_transverse = 0. In every box the first entry is the one
        prepack prints: the lowest shell of a cubic box, otherwise the
        longest wavelength across z.

    Raises
    ------
    ValidationError
        As box_lengths; if x does not hold at least one bead, shape (..., 3);
        if a position is not finite.

    Examples
    --------
    Two beads half a box apart along x cancel for n = (+-1, 0, 0):

    >>> x = np.array([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    >>> [round(shell["S"], 6) for shell in shell_structure_factor(x, 4.0)]
    [1.333333, 0.666667, 0.0]

    In a box twice as long along z, two beads half a box apart along z cancel
    in every group with n_z = +-1 and add up across z, which the ``|n|^2`` = 1
    shell of a cubic box would average into one number:

    >>> x = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]]])
    >>> for group in shell_structure_factor(x, np.array([4.0, 4.0, 8.0])):
    ...     axial, transverse = group["q_axial"], group["q_transverse"]
    ...     print(f"{axial:.3f} {transverse:.3f} {group['n_modes']} {group['S']:.3f}")
    0.000 1.571 2 2.000
    0.000 2.221 2 2.000
    0.785 0.000 1 0.000
    0.785 1.571 4 0.000
    0.785 2.221 4 0.000
    """
    beads = np.asarray(x, dtype=np.float64)
    if beads.ndim < 1 or beads.shape[-1] != 3 or beads.size == 0:
        raise ValidationError(
            f"x must hold at least one bead, shape (..., 3); got shape {beads.shape}"
        )
    flat = beads.reshape(-1, 3)
    cell = Box(lo=np.zeros(3), lengths=box_lengths(box))
    unit = 2.0 * np.pi / cell.lengths
    # every mode up to n = (1, 1, 1) in length, then those with all |n_a| <= 1
    shells = reciprocal_shells(cell, float(np.linalg.norm(unit)), include_zero=False)
    low = np.abs(shells.modes).max(axis=1) == 1
    modes, shell = shells.modes[low], shells.shell_index[low]
    s = np.abs(collective_amplitudes(flat, None, cell, modes)[:, 0]) ** 2 / len(flat)
    # cubic: the modes along the three axes share one shell
    cubic = np.unique(shell[np.abs(modes).sum(axis=1) == 1]).size == 1
    n_z = np.zeros_like(shell) if cubic else np.abs(modes[:, 2])
    key = n_z * (int(shell.max()) + 1) + shell
    groups: list[dict[str, float]] = []
    for k in np.unique(key):
        n, n2 = modes[key == k][0], (modes[key == k] ** 2).sum(axis=1)
        assert np.all(n2 == n2[0]), "a group holds one |n|^2"
        q = float(shells.shell_k[shell[key == k][0]])
        group = {"n_squared": int(n2[0]), "q": q, "S": float(s[key == k].mean())}
        if not cubic:
            group["q_axial"] = float(unit[2] * abs(n[2]))
            group["q_transverse"] = float(np.hypot(*(unit[:2] * n[:2])))
            group["n_modes"] = len(n2)
        groups.append(group)
    assert groups[0]["n_squared"] == 1, "the first group is the lowest shell"
    return groups


def _lowest_q_line(
    before: list[dict[str, float]], after: list[dict[str, float]]
) -> str:
    """Return the first group of shell_structure_factor before and after, as text."""
    name = "lowest-shell S(q)"
    if "q_axial" in before[0]:
        name = f"S(q) at the lowest q perpendicular to z (q = {before[0]['q']:.3f})"
    return f"{name} {before[0]['S']:.3f} -> {after[0]['S']:.3f}"


# ----- auhl -----


def random_direction(rng: np.random.Generator) -> FloatArray:
    """Return a unit vector uniform on the sphere."""
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def merit(n: IntArray) -> float:
    """Return E = <n^2> - <n>^2 from the neighbour counts n_i."""
    s1, s2 = int(n.sum()), int((n * n).sum())
    return s2 / len(n) - (s1 / len(n)) ** 2


def auhl_merit(x: FloatArray, box: float | FloatArray, d: float) -> float:
    """Return E of unwrapped positions x for neighbour distance d.

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.
    box : float or np.ndarray
        Box length, or the three lengths (L_x, L_y, L_z), sigma.
    d : float
        Neighbour distance, sigma.

    Returns
    -------
    float
        E = <n^2> - <n>^2, with n_i the number of other beads within d of
        bead i (minimum image).

    Raises
    ------
    ValidationError
        If d <= 0 or the box is shorter than 3 d.

    Examples
    --------
    Two beads one sigma apart and a third far away: n = 1, 1, 0.

    >>> x = np.array([[[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [6.0, 6.0, 6.0]]])
    >>> round(auhl_merit(x, 10.0, 2.0), 4)
    0.2222
    """
    if not d > 0.0:
        raise ValidationError(f"d must be positive, got {d}")
    box = box_lengths(box)
    # Fewer than 3 cells along an edge: _neighbours would revisit cells.
    if np.min(box) < 3 * d:
        raise ValidationError(
            f"the linked cells need a box of at least 3 d = {3 * d:g}, got {box}"
        )
    pos = x.reshape(-1, 3) % box
    n_side = (box / d).astype(np.int64)
    return merit(_count_all(pos, box, d, n_side, *_link_cells(pos, box, n_side)))


def auhl_prepack(
    x: FloatArray,
    box: float | FloatArray,
    rng: np.random.Generator,
    d_values: list[float],
    sweeps_per_stage: int,
    min_acceptance: float,
    max_translation: float,
    max_rotation: float,
    move_weights: list[float],
    trace: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Pre-pack unwrapped positions x (n_chains, n_beads, 3) in place.

    One stage per d in d_values (see the module docstring, method "auhl").

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma; changed in
        place.
    box : float or np.ndarray
        Box length, or the three lengths (L_x, L_y, L_z), sigma.
    rng : np.random.Generator
        Source of the chains, move types and move parameters.
    d_values : list[float]
        Neighbour distance d of each stage, sigma.
    sweeps_per_stage : int
        Most sweeps per stage; a sweep is one attempt per chain.
    min_acceptance : float
        A stage ends after a sweep that accepts less than this fraction.
    max_translation : float
        Longest translation, sigma.
    max_rotation : float
        Largest rotation angle, radians.
    move_weights : list[float]
        Relative frequency of each move type, in the order of MOVES.
    trace : list[tuple[float, float]] or None
        If a list, (d, E) is appended at the start of each stage and after
        every accepted move.

    Returns
    -------
    dict[str, Any]
        "attempted" and "accepted" (moves per type) and "stages" (d, E at the
        start and end, sweeps and move counts of each stage), for seeds.json.

    Raises
    ------
    ValidationError
        If d_values is empty or has a d <= 0, the box is shorter than 3 d,
        move_weights is not five weights >= 0 with a positive sum, or
        sweeps_per_stage < 0.
    RuntimeError
        If the incrementally updated neighbour counts differ from a recount
        (a bug).

    Examples
    --------
    Twenty rigid chains of five beads; E falls in each stage:

    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(0.0, 12.0, (20, 1, 3)) + rng.normal(size=(20, 5, 3))
    >>> result = auhl_prepack(x, 12.0, rng, [4.0, 3.0], 5, 0.0, 6.0, np.pi, [1.0] * 5)
    >>> [stage["E_end"] < stage["E_start"] for stage in result["stages"]]
    [True, True]
    >>> sum(result["attempted"].values())
    200
    """
    n_chains, n_beads, _ = x.shape
    m = n_chains * n_beads
    box = box_lengths(box)
    if not d_values or min(d_values) <= 0.0 or np.min(box) < 3 * max(d_values):
        raise ValidationError(
            f"need positive d values and a box of at least 3 d, got d = {d_values}, "
            f"box = {box}"
        )
    if len(move_weights) != len(MOVES) or min(move_weights) < 0.0:
        raise ValidationError(f"need {len(MOVES)} weights >= 0, got {move_weights}")
    if not sum(move_weights) > 0.0 or sweeps_per_stage < 0:
        raise ValidationError("need a positive move weight and sweeps_per_stage >= 0")
    weights = np.array(move_weights) / np.sum(move_weights)
    if n_chains < 2:
        weights[4] = 0.0  # no partner to exchange with
        weights /= weights.sum()
    work = (
        np.zeros(m, np.int64),
        np.zeros(m, np.bool_),
        np.zeros(m, np.bool_),
        np.empty(m, np.int64),
        np.empty(m, np.int64),
    )
    attempted = dict.fromkeys(MOVES, 0)
    accepted = dict.fromkeys(MOVES, 0)
    stages = [
        _auhl_stage(
            x,
            box,
            rng,
            d,
            sweeps_per_stage,
            min_acceptance,
            max_translation,
            max_rotation,
            weights,
            work,
            attempted,
            accepted,
            trace,
        )
        for d in d_values
    ]
    return {"attempted": attempted, "accepted": accepted, "stages": stages}


# ----- gamers_style -----


def probe_centres(box: float | FloatArray, radius: float) -> FloatArray:
    """Return the probe-sphere centres: a lattice with spacing <= radius.

    Parameters
    ----------
    box : float or np.ndarray
        Box length, or the three lengths (L_x, L_y, L_z), sigma.
    radius : float
        Probe radius, sigma, in (0, shortest box edge / 2].

    Returns
    -------
    np.ndarray
        Centres, shape (m_x m_y m_z, 3) with m_a = ceil(L_a / radius) along
        each edge, at the middles of the equal cells of the box; the spheres
        cover the whole box.

    Raises
    ------
    ValidationError
        If radius is not in (0, shortest box edge / 2].

    Examples
    --------
    >>> probe_centres(4.0, 2.0).tolist()[:3]
    [[1.0, 1.0, 1.0], [1.0, 1.0, 3.0], [1.0, 3.0, 1.0]]
    """
    box = box_lengths(box)
    if not 0.0 < radius <= np.min(box) / 2:
        raise ValidationError(
            f"the probe radius must be in (0, box / 2 = {np.min(box) / 2:g}], "
            f"got {radius}"
        )
    lines = [
        (np.arange(m) + 0.5) * (edge / m)
        for edge, m in ((edge, math.ceil(edge / radius)) for edge in box.tolist())
    ]
    grid = np.meshgrid(*lines, indexing="ij")
    return np.stack(grid, axis=-1).reshape(-1, 3)


def default_probe_radius(x: FloatArray, box: float | FloatArray) -> float:
    """Return the probe radius gamers_style uses when none is given.

    This is the root-mean-square radius of gyration of the chains, the scale
    of the density fluctuations that random placement creates. Chains longer
    than the box is wide (build_melt --alignment) can have a radius of
    gyration above half the shortest edge, the largest radius probe_centres
    allows; the radius is then PROBE_EDGE_FRACTION of that edge, because
    probes near half the box width leave the density wave across the box in
    place (DEFECTS.md, D-014).

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.
    box : float or np.ndarray
        Box length, or the three lengths (L_x, L_y, L_z), sigma.

    Returns
    -------
    float
        Probe radius, sigma, in (0, shortest box edge / 2].

    Raises
    ------
    ValidationError
        If x does not have shape (n_chains, n_beads, 3); as box_lengths.

    Examples
    --------
    Rods of 3 beads have R_g = sqrt(2 / 3), which fits a box of 4 but not a
    box 1 wide:

    >>> x = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]]])
    >>> round(default_probe_radius(x, 4.0), 4)
    0.8165
    >>> default_probe_radius(x, np.array([1.0, 1.0, 6.0])) == 1.0 / 6
    True
    """
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValidationError(f"need x of shape (n_chains, n_beads, 3), got {x.shape}")
    shortest = float(np.min(box_lengths(box)))
    spread = x - x.mean(axis=1, keepdims=True)
    radius = float(np.sqrt((spread**2).sum(axis=2).mean()))
    return radius if radius <= shortest / 2 else shortest * PROBE_EDGE_FRACTION


def probe_counts(
    beads: FloatArray, centres: FloatArray, radius: float, box: float | FloatArray
) -> IntArray:
    """Count, for every probe sphere, the beads inside it (minimum image).

    Parameters
    ----------
    beads : np.ndarray
        Positions, wrapped or not, shape (n, 3), sigma.
    centres : np.ndarray
        Probe centres, shape (p, 3), sigma.
    radius : float
        Probe radius, sigma; a bead counts if its distance is below it.
    box : float or np.ndarray
        Box length, or the three lengths (L_x, L_y, L_z), sigma.

    Returns
    -------
    np.ndarray
        Number of beads in each probe, shape (p,).

    Examples
    --------
    One bead next to the first of two probes, seen through the boundary:

    >>> centres = np.array([[0.5, 0.5, 0.5], [2.5, 2.5, 2.5]])
    >>> probe_counts(np.array([[3.9, 0.5, 0.5]]), centres, 1.0, 4.0).tolist()
    [1, 0]
    """
    separation = beads[:, None, :] - centres[None, :, :]
    separation -= box * np.round(separation / box)
    inside = np.einsum("ijk,ijk->ij", separation, separation) < radius**2
    counts: IntArray = np.count_nonzero(inside, axis=0).astype(np.int64)
    return counts


def gamers_style_prepack(
    x: FloatArray,
    box: float | FloatArray,
    rng: np.random.Generator,
    n_attempts: int,
    radius: float,
) -> dict[str, Any]:
    """Move whole chains to random places, keeping the moves that even the density.

    Each attempt puts the centre of one random chain at a uniformly random
    point of the box, without turning the chain, and is kept only if it
    lowers the variance of the bead counts over the fixed probe spheres of
    probe_centres. The variance is compared exactly, as the integer
    p sum n^2 - (sum n)^2 over the p probes.

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma; changed in
        place.
    box : float or np.ndarray
        Box length, or the three lengths (L_x, L_y, L_z), sigma.
    rng : np.random.Generator
        Random stream.
    n_attempts : int
        Number of attempted moves, at least 0.
    radius : float
        Probe radius, sigma, in (0, shortest box edge / 2].

    Returns
    -------
    dict[str, Any]
        "attempted", "accepted", "n_probes", and the variance of the probe
        counts as "merit_before" and "merit_after".

    Raises
    ------
    ValidationError
        If x does not have shape (n_chains, n_beads, 3), n_attempts < 0, or
        as probe_centres.

    Examples
    --------
    Two chains on top of each other in one half of the box are moved apart:

    >>> chain = np.array([[0.5, 1.0, 1.0], [1.5, 1.0, 1.0]])
    >>> x = np.array([chain, chain])
    >>> record = gamers_style_prepack(x, 4.0, np.random.default_rng(1), 50, 2.0)
    >>> record["merit_after"] < record["merit_before"]
    True
    >>> np.allclose(x[:, 1] - x[:, 0], [1.0, 0.0, 0.0])  # chains stay rigid
    True
    """
    if x.ndim != 3 or x.shape[2] != 3 or n_attempts < 0:
        raise ValidationError(
            f"need x of shape (n_chains, n_beads, 3) and n_attempts >= 0, got "
            f"{x.shape}, {n_attempts}"
        )
    box = box_lengths(box)
    centres = probe_centres(box, radius)
    p = len(centres)
    counts = np.zeros(p, dtype=np.int64)
    for chain in x:
        counts += probe_counts(chain, centres, radius, box)
    s1, s2 = int(counts.sum()), int((counts * counts).sum())
    before = (p * s2 - s1 * s1) / p**2
    accepted = 0
    for _ in range(n_attempts):
        c = int(rng.integers(len(x)))
        shift = rng.uniform(0.0, box, size=3) - x[c].mean(axis=0)
        change = probe_counts(x[c] + shift, centres, radius, box)
        change -= probe_counts(x[c], centres, radius, box)
        t1 = s1 + int(change.sum())
        t2 = s2 + int((2 * counts * change + change * change).sum())
        if p * t2 - t1 * t1 < p * s2 - s1 * s1:
            x[c] += shift
            counts += change
            s1, s2, accepted = t1, t2, accepted + 1
    recount = sum(probe_counts(chain, centres, radius, box) for chain in x)
    if not np.array_equal(recount, counts):
        raise RuntimeError("incrementally updated probe counts are wrong")
    return {
        "attempted": n_attempts,
        "accepted": accepted,
        "n_probes": p,
        "merit_before": before,
        "merit_after": (p * s2 - s1 * s1) / p**2,
    }


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _jit(function: _F) -> _F:
    """Compile function with numba.njit, keeping its signature for type checkers."""
    return cast("_F", njit(function))


# ----- auhl -----


@_jit
def _cell_of(p: FloatArray, box: FloatArray, n_side: IntArray) -> int:
    """Return the linked-cell index of wrapped position p.

    Parameters
    ----------
    p : np.ndarray
        Wrapped position, shape (3,), sigma.
    box : np.ndarray
        Box lengths, shape (3,), sigma.
    n_side : np.ndarray
        Linked cells along each box edge, shape (3,).

    Returns
    -------
    int
        Cell index in [0, n_side^3).
    """
    c = 0
    for a in range(3):
        c = c * n_side[a] + min(int(p[a] / box[a] * n_side[a]), n_side[a] - 1)
    return c


@_jit
def _link_cells(
    pos: FloatArray, box: FloatArray, n_side: IntArray
) -> tuple[IntArray, IntArray]:
    """Build the linked cells: head[cell] -> bead -> nxt[bead] -> ... -> -1.

    Parameters
    ----------
    pos : np.ndarray
        Wrapped positions, shape (m, 3), sigma.
    box : np.ndarray
        Box lengths, shape (3,), sigma.
    n_side : np.ndarray
        Linked cells along each box edge, shape (3,).

    Returns
    -------
    head : np.ndarray
        First bead of each cell (-1 if empty), shape (n_side^3,).
    nxt : np.ndarray
        Next bead in the same cell (-1 at the end), shape (m,).
    """
    head = np.full(n_side[0] * n_side[1] * n_side[2], -1, np.int64)
    nxt = np.empty(len(pos), np.int64)
    for i in range(len(pos)):
        c = _cell_of(pos[i], box, n_side)
        nxt[i] = head[c]
        head[c] = i
    return head, nxt


@_jit
def _close(p: FloatArray, q: FloatArray, box: FloatArray, d2: float) -> bool:
    """Return whether the minimum-image distance between p and q is below d.

    Parameters
    ----------
    p, q : np.ndarray
        Wrapped positions, shape (3,), sigma.
    box : np.ndarray
        Box lengths, shape (3,), sigma.
    d2 : float
        Squared distance d^2, sigma^2.

    Returns
    -------
    bool
        Whether |p - q| < d.
    """
    r2 = 0.0
    for a in range(3):
        dx = abs(p[a] - q[a])
        if dx > 0.5 * box[a]:
            dx = box[a] - dx
        r2 += dx * dx
    return r2 < d2


@_jit
def _neighbours(
    p: FloatArray,
    pos: FloatArray,
    box: FloatArray,
    d2: float,
    n_side: IntArray,
    head: IntArray,
    nxt: IntArray,
    out: IntArray,
) -> int:
    """Write the beads within d of point p into out and return their number.

    Parameters
    ----------
    p : np.ndarray
        Wrapped position, shape (3,), sigma.
    pos : np.ndarray
        Wrapped positions of all beads, shape (m, 3), sigma.
    box : float or np.ndarray
        Box length, or the three lengths, sigma; at least 3 cells a side.
    d2 : float
        Squared distance d^2, sigma^2.
    n_side : np.ndarray
        Linked cells along each box edge, shape (3,).
    head, nxt : np.ndarray
        The linked cells (_link_cells).
    out : np.ndarray
        Receives the bead indices, shape (m,).

    Returns
    -------
    int
        Number of beads found (a bead at p itself included).
    """
    count = 0
    cx = min(int(p[0] / box[0] * n_side[0]), n_side[0] - 1)
    cy = min(int(p[1] / box[1] * n_side[1]), n_side[1] - 1)
    cz = min(int(p[2] / box[2] * n_side[2]), n_side[2] - 1)
    for ox in range(-1, 2):
        for oy in range(-1, 2):
            for oz in range(-1, 2):
                c = (cx + ox) % n_side[0]
                c = c * n_side[1] + (cy + oy) % n_side[1]
                c = c * n_side[2] + (cz + oz) % n_side[2]
                j = head[c]
                while j >= 0:  # ends: a cell's list holds each bead once
                    if _close(p, pos[j], box, d2):
                        out[count] = j
                        count += 1
                    j = nxt[j]
    return count


@_jit
def _count_all(
    pos: FloatArray,
    box: FloatArray,
    d: float,
    n_side: IntArray,
    head: IntArray,
    nxt: IntArray,
) -> IntArray:
    """Return n_i, the number of other beads within d of bead i, for all i.

    Parameters
    ----------
    pos : np.ndarray
        Wrapped positions, shape (m, 3), sigma.
    box : np.ndarray
        Box lengths, shape (3,), sigma.
    d : float
        Neighbour distance, sigma.
    n_side : np.ndarray
        Linked cells along each box edge, shape (3,).
    head, nxt : np.ndarray
        The linked cells (_link_cells).

    Returns
    -------
    np.ndarray
        Neighbour counts, shape (m,).
    """
    n = np.zeros(len(pos), np.int64)
    out = np.empty(len(pos), np.int64)
    for i in range(len(pos)):
        n[i] = _neighbours(pos[i], pos, box, d * d, n_side, head, nxt, out) - 1
    return n


@_jit
def _move_changes(
    idx: IntArray,
    new: FloatArray,
    pos: FloatArray,
    box: FloatArray,
    d2: float,
    n_side: IntArray,
    head: IntArray,
    nxt: IntArray,
    n: IntArray,
    work: _Work,
) -> tuple[int, int, int, IntArray]:
    """Return what moving beads idx to wrapped positions new does to the counts.

    Nothing but the scratch space changes: delta[j] is set to the change of
    n_j for every bead j that stays, and those beads are listed in touched.

    Parameters
    ----------
    idx : np.ndarray
        Indices of the moved beads.
    new : np.ndarray
        Their new wrapped positions, shape (len(idx), 3).
    pos : np.ndarray
        Wrapped positions of all beads, shape (m, 3).
    box : np.ndarray
        Box lengths, shape (3,), sigma.
    d2 : float
        Squared neighbour distance, sigma^2.
    n_side : np.ndarray
        Linked cells along each box edge, shape (3,).
    head, nxt : np.ndarray
        The linked cells (_link_cells).
    n : np.ndarray
        Current neighbour counts n_i.
    work : _Work
        Scratch space (delta, moving, seen, touched, out); delta, moving and
        seen are all zero (False) on entry.

    Returns
    -------
    ds1 : int
        Change of s1 = sum n_i.
    ds2 : int
        Change of s2 = sum n_i^2.
    n_touched : int
        Number of beads listed in touched.
    new_n : np.ndarray
        Neighbour counts of the moved beads at their new positions.
    """
    delta, moving, seen, touched, out = work
    ds1 = ds2 = n_touched = 0
    new_n = np.zeros(len(idx), np.int64)
    for i in idx:
        moving[i] = True
    # Beads that stay: lose the moved beads' old positions, gain the new ones.
    for k in range(len(idx)):
        for sign in (-1, 1):
            p = pos[idx[k]] if sign < 0 else new[k]
            for t in range(_neighbours(p, pos, box, d2, n_side, head, nxt, out)):
                j = out[t]
                if moving[j]:
                    continue
                ds1 += sign
                ds2 += sign * 2 * (n[j] + delta[j]) + 1
                delta[j] += sign
                if sign > 0:
                    new_n[k] += 1
                if not seen[j]:
                    seen[j] = True
                    touched[n_touched] = j
                    n_touched += 1
    # Moved beads: neighbours among the beads that stay (above) and each other.
    for k in range(len(idx)):
        for k2 in range(k):
            if _close(new[k], new[k2], box, d2):
                new_n[k] += 1
                new_n[k2] += 1
    for k in range(len(idx)):
        ds1 += new_n[k] - n[idx[k]]
        ds2 += new_n[k] ** 2 - n[idx[k]] ** 2
    for i in idx:
        moving[i] = False
    return ds1, ds2, n_touched, new_n


@_jit
def _relink(
    i: int,
    p: FloatArray,
    pos: FloatArray,
    box: FloatArray,
    n_side: IntArray,
    head: IntArray,
    nxt: IntArray,
) -> None:
    """Move bead i to wrapped position p, from its old linked cell to the new one.

    Parameters
    ----------
    i : int
        Bead index.
    p : np.ndarray
        New wrapped position, shape (3,).
    pos : np.ndarray
        Wrapped positions of all beads, shape (m, 3); row i is overwritten.
    box : np.ndarray
        Box lengths, shape (3,), sigma.
    n_side : np.ndarray
        Linked cells along each box edge, shape (3,).
    head, nxt : np.ndarray
        The linked cells (_link_cells), updated in place.
    """
    c = _cell_of(pos[i], box, n_side)  # unlink from the old cell
    if head[c] == i:
        head[c] = nxt[i]
    else:
        j = head[c]
        while nxt[j] != i:  # ends: bead i is in the list of its cell
            j = nxt[j]
        nxt[j] = nxt[i]
    pos[i] = p
    c = _cell_of(pos[i], box, n_side)
    nxt[i] = head[c]
    head[c] = i


@_jit
def _try_move(
    idx: IntArray,
    new: FloatArray,
    pos: FloatArray,
    box: FloatArray,
    d: float,
    n_side: IntArray,
    head: IntArray,
    nxt: IntArray,
    n: IntArray,
    s1: int,
    s2: int,
    work: _Work,
) -> tuple[bool, int, int]:
    """Move beads idx to wrapped positions new if that lowers E.

    E = s2 / m - (s1 / m)^2 with s1 = sum n_i, s2 = sum n_i^2 and m beads.
    Only the n_j of beads near the old and new positions are updated; pos, n
    and the cells change only on acceptance.

    Parameters
    ----------
    idx : np.ndarray
        Indices of the moved beads.
    new : np.ndarray
        Their new wrapped positions, shape (len(idx), 3).
    pos : np.ndarray
        Wrapped positions of all beads, shape (m, 3).
    box : np.ndarray
        Box lengths, shape (3,), sigma.
    d : float
        Neighbour distance, sigma.
    n_side : np.ndarray
        Linked cells along each box edge, shape (3,).
    head, nxt : np.ndarray
        The linked cells (_link_cells).
    n : np.ndarray
        Neighbour counts n_i.
    s1, s2 : int
        Current sums of n_i and n_i^2.
    work : _Work
        Scratch space (delta, moving, seen, touched, out); delta, moving and
        seen are all zero (False) on entry and exit.

    Returns
    -------
    accepted : bool
        Whether the beads were moved.
    s1, s2 : int
        The sums after the attempt.
    """
    delta, _, seen, touched, _ = work
    m = len(pos)
    ds1, ds2, n_touched, new_n = _move_changes(
        idx, new, pos, box, d * d, n_side, head, nxt, n, work
    )
    # Integers (below 2^63 for m * <n> < 3e9), so the comparison is exact.
    accept = m * (s2 + ds2) - (s1 + ds1) ** 2 < m * s2 - s1**2
    if accept:
        for k in range(len(idx)):
            n[idx[k]] = new_n[k]
            _relink(idx[k], new[k], pos, box, n_side, head, nxt)
    for t in range(n_touched):
        j = touched[t]
        if accept:
            n[j] += delta[j]
        delta[j] = 0
        seen[j] = False
    if accept:
        return True, s1 + ds1, s2 + ds2
    return False, s1, s2


def _propose(
    rng: np.random.Generator,
    x: FloatArray,
    c: int,
    move: str,
    max_translation: float,
    max_rotation: float,
) -> tuple[list[int], list[FloatArray]]:
    """Return the chains a move of chain c displaces and their new positions.

    Parameters
    ----------
    rng : np.random.Generator
        Source of the move's direction, length, angle or partner.
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.
    c : int
        Chain to move.
    move : str
        One of MOVES.
    max_translation : float
        Longest translation, sigma.
    max_rotation : float
        Largest rotation angle, radians.

    Returns
    -------
    chains : list[int]
        c, and for an exchange its partner.
    new : list[np.ndarray]
        Unwrapped new positions of each of those chains, shape (n_beads, 3).
    """
    n_chains = len(x)
    com = x[c].mean(axis=0)
    rel = x[c] - com
    if move == "translation":
        step = random_direction(rng) * rng.uniform(0.0, max_translation)
        return [c], [x[c] + step]
    if move == "rotation":
        u = random_direction(rng)
        angle = rng.uniform(-max_rotation, max_rotation)
        return [c], [  # Rodrigues' rotation formula
            com
            + rel * np.cos(angle)
            + np.cross(u, rel) * np.sin(angle)
            + np.outer(rel @ u, u) * (1.0 - np.cos(angle))
        ]
    if move == "reflection":
        u = random_direction(rng)
        return [c], [x[c] - 2.0 * np.outer(rel @ u, u)]
    if move == "inversion":
        return [c], [com - rel]
    # exchange: each centre of mass lands on the other's
    c2 = int(rng.integers(n_chains - 1))
    c2 += c2 >= c
    step = x[c2].mean(axis=0) - com
    return [c, c2], [x[c] + step, x[c2] - step]


def _auhl_stage(
    x: FloatArray,
    box: FloatArray,
    rng: np.random.Generator,
    d: float,
    sweeps_per_stage: int,
    min_acceptance: float,
    max_translation: float,
    max_rotation: float,
    weights: FloatArray,
    work: _Work,
    attempted: dict[str, int],
    accepted: dict[str, int],
    trace: list[tuple[float, float]] | None,
) -> dict[str, Any]:
    """Run one stage of auhl_prepack, at neighbour distance d, and return its record.

    Parameters
    ----------
    x, box, rng, sweeps_per_stage, min_acceptance, max_translation, max_rotation
        As in auhl_prepack; x is changed in place.
    d : float
        Neighbour distance of the stage, sigma.
    weights : np.ndarray
        Probability of each move type, in the order of MOVES.
    work : _Work
        Scratch space of _try_move.
    attempted, accepted : dict[str, int]
        Moves per type over all stages, updated in place.
    trace : list[tuple[float, float]] or None
        As in auhl_prepack.

    Returns
    -------
    dict[str, Any]
        d, E_start, sweeps, attempted, accepted and E_end of the stage.

    Raises
    ------
    RuntimeError
        If the incrementally updated neighbour counts differ from a recount.
    """
    n_chains, n_beads, _ = x.shape
    m = n_chains * n_beads
    beads = np.arange(m).reshape(n_chains, n_beads)
    pos = x.reshape(-1, 3) % box
    n_side = (box / d).astype(np.int64)
    head, nxt = _link_cells(pos, box, n_side)
    n = _count_all(pos, box, d, n_side, head, nxt)
    s1, s2 = int(n.sum()), int((n * n).sum())
    stage = {"d": d, "E_start": merit(n), "sweeps": 0, "attempted": 0, "accepted": 0}
    if trace is not None:
        trace.append((d, stage["E_start"]))
    for _ in range(sweeps_per_stage):
        accepted_in_sweep = 0
        for _ in range(n_chains):
            c = int(rng.integers(n_chains))
            move = MOVES[rng.choice(5, p=weights)]
            chains, new = _propose(rng, x, c, move, max_translation, max_rotation)
            ok, s1, s2 = _try_move(
                beads[chains].ravel(),
                np.concatenate(new) % box,
                pos, box, d, n_side, head, nxt, n, s1, s2, work,
            )  # fmt: skip
            attempted[move] += 1
            if ok:
                for ci, xi in zip(chains, new, strict=True):
                    x[ci] = xi
                accepted[move] += 1
                accepted_in_sweep += 1
                if trace is not None:
                    trace.append((d, s2 / m - (s1 / m) ** 2))
        stage["sweeps"] += 1
        stage["attempted"] += n_chains
        stage["accepted"] += accepted_in_sweep
        if accepted_in_sweep < min_acceptance * n_chains:
            break
    # The incrementally updated counts must equal a count from scratch.
    pos = x.reshape(-1, 3) % box
    recount = _count_all(pos, box, d, n_side, *_link_cells(pos, box, n_side))
    if not np.array_equal(recount, n):
        raise RuntimeError(f"incremental neighbour counts are wrong at d = {d}")
    stage["E_end"] = merit(n)
    return stage


# ----- command line -----


def _add_auhl_arguments(ap: argparse.ArgumentParser) -> None:
    """Add the options of method auhl to the parser."""
    g = ap.add_argument_group("auhl (the paper's values)")
    g.add_argument("--d-start", type=float, default=4.0, help="first d, sigma")
    g.add_argument("--d-end", type=float, default=2.0, help="last d, sigma")
    g = ap.add_argument_group("auhl (our choices, not in the paper)")
    g.add_argument(
        "--n-stages", type=int, default=5, help="values of d, equally spaced"
    )
    g.add_argument(
        "--sweeps-per-stage", type=int, default=100, help="most sweeps per d"
    )
    g.add_argument(
        "--min-acceptance",
        type=float,
        default=0.0,
        help="end a stage after a sweep that accepts less than this fraction",
    )
    g.add_argument("--max-translation", type=float, help="sigma (default: L_min / 2)")
    g.add_argument("--max-rotation", type=float, default=180.0, help="degrees")
    g.add_argument(
        "--move-weights",
        type=float,
        nargs=5,
        default=[1.0] * 5,
        metavar="W",
        help="relative frequency of " + ", ".join(MOVES),
    )


def _add_gamers_style_arguments(ap: argparse.ArgumentParser) -> None:
    """Add the options of method gamers_style to the parser (all our choices)."""
    g = ap.add_argument_group("gamers_style (our choices)")
    g.add_argument(
        "--attempts-per-chain",
        type=float,
        default=30.0,
        help="attempted moves = this times the number of chains",
    )
    g.add_argument(
        "--probe-radius",
        type=float,
        help="probe radius, sigma (default: the chains' radius of gyration, or "
        "a sixth of the shortest box edge if that exceeds half the edge)",
    )


def _run_gamers_style(
    a: argparse.Namespace, x: FloatArray, box: FloatArray, rng: np.random.Generator
) -> dict[str, Any]:
    """Pre-pack x with method gamers_style and return its record.

    Parameters
    ----------
    a : argparse.Namespace
        Parsed command line.
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma; changed in
        place.
    box : np.ndarray
        Box lengths, shape (3,), sigma.
    rng : np.random.Generator
        Random stream of the pre-packing.

    Returns
    -------
    dict[str, Any]
        Entries of the "prepack" record of seeds.json.
    """
    radius = a.probe_radius
    if radius is None:
        radius = default_probe_radius(x, box)
    n_attempts = round(a.attempts_per_chain * len(x))
    record: dict[str, Any] = {
        "citation": GAMERS_STYLE,
        "idea": "zero-temperature Monte Carlo: move a random whole chain to a "
        "random place, keep the move if the variance of the bead counts in "
        "probe spheres drops; translations only",
        "our_choices": {
            "probes": "fixed lattice of spheres, spacing <= radius; the "
            "variance is exact and compared between the same probes",
            "probe_radius": radius,
            "probe_radius_default": "radius of gyration of the chains, or a "
            "sixth of the shortest box edge if that exceeds half the edge",
            "attempts_per_chain": a.attempts_per_chain,
            "move": "chain centre to a uniformly random point of the box",
        },
    }
    return record | gamers_style_prepack(x, box, rng, n_attempts, radius)


def _check_aligned(
    ap: argparse.ArgumentParser, a: argparse.Namespace, seeds: dict[str, Any]
) -> None:
    """Exit with a usage error if the moves would undo the cell's alignment."""
    turning = a.move_weights[1] + a.move_weights[2]  # rotation, reflection
    if a.method != "auhl" or not turning > 0.0:
        return
    aligned = ""
    if seeds.get("alignment", 0.0) > 0.0:
        aligned = f"alignment {seeds['alignment']:g}"
    elif seeds.get("affine", {}).get("stretch", 0.0) != 0.0:
        aligned = f"affine stretch {seeds['affine']['stretch']:g}"
    if aligned:
        ap.error(
            f"{a.replica} is an aligned cell ({aligned}): "
            "rotations and reflections would turn its chains away from the "
            "axis. Use --move-weights 1 0 0 1 1 or --method gamers_style"
        )


def _check(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Exit with a usage error if an option is out of range."""
    for name in ("d_start", "d_end", "max_rotation", "n_stages", "sweeps_per_stage"):
        if not getattr(a, name) > 0:
            flag = "--" + name.replace("_", "-")
            ap.error(f"{flag} must be positive, got {getattr(a, name)}")
    if a.max_translation is not None and not a.max_translation > 0.0:
        ap.error(f"--max-translation must be positive, got {a.max_translation}")
    if not 0.0 <= a.min_acceptance <= 1.0:
        ap.error(f"--min-acceptance must be in [0, 1], got {a.min_acceptance}")
    if min(a.move_weights) < 0.0 or not sum(a.move_weights) > 0.0:
        ap.error(f"--move-weights must be >= 0 and not all 0, got {a.move_weights}")
    if not a.attempts_per_chain >= 0.0:
        ap.error(f"--attempts-per-chain must be >= 0, got {a.attempts_per_chain}")
    if a.probe_radius is not None and not a.probe_radius > 0.0:
        ap.error(f"--probe-radius must be positive, got {a.probe_radius}")


def _run_auhl(
    a: argparse.Namespace, x: FloatArray, box: FloatArray, rng: np.random.Generator
) -> dict[str, Any]:
    """Pre-pack x with method auhl and return its record.

    Parameters
    ----------
    a : argparse.Namespace
        Parsed command line.
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma; changed in
        place.
    box : np.ndarray
        Box lengths, shape (3,), sigma.
    rng : np.random.Generator
        Random stream of the pre-packing.

    Returns
    -------
    dict[str, Any]
        Entries of the "prepack" record of seeds.json.
    """
    record: dict[str, Any] = {}
    if a.max_translation is None:
        a.max_translation = float(np.min(box)) / 2
    d_values = [float(d) for d in np.linspace(a.d_start, a.d_end, a.n_stages)]
    record |= {
        "citation": AUHL,
        "from_paper": {
            "merit": "E = <n^2> - <n>^2, n_i = particles within d of particle i",
            "acceptance": "zero temperature: only moves that lower E",
            "d_start": a.d_start,
            "d_end": a.d_end,
            "moves": list(MOVES),
        },
        "our_choices": {
            "self_counted_in_n": False,
            "periodic_minimum_image": True,
            "d_values": d_values,
            "sweeps_per_stage": a.sweeps_per_stage,
            "min_acceptance": a.min_acceptance,
            "move_weights": dict(zip(MOVES, a.move_weights, strict=True)),
            "max_translation": a.max_translation,
            "max_rotation_degrees": a.max_rotation,
        },
        "merit_before": {f"{d:g}": auhl_merit(x, box, d) for d in d_values},
    }
    record |= auhl_prepack(
        x, box, rng, d_values, a.sweeps_per_stage, a.min_acceptance,
        a.max_translation, np.radians(a.max_rotation), a.move_weights,
    )  # fmt: skip
    record["merit_after"] = {f"{d:g}": auhl_merit(x, box, d) for d in d_values}
    return record


# ============================================================
# __main__
# ============================================================

METHODS = {"auhl": _run_auhl, "gamers_style": _run_gamers_style}


def main() -> None:
    """Parse the command line and pre-pack one replica directory."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "replica", type=Path, help="directory with initial.data, seeds.json"
    )
    ap.add_argument("--method", choices=tuple(METHODS), default="auhl")
    _add_auhl_arguments(ap)
    _add_gamers_style_arguments(ap)
    a = ap.parse_args()
    _check(ap, a)

    seeds_path = a.replica / "seeds.json"
    data, unpacked = a.replica / "initial.data", a.replica / "initial_unpacked.data"
    seeds = json.loads(seeds_path.read_text())
    if "prepack" in seeds:
        ap.error(f"{a.replica} is already pre-packed")
    if "protocol_parameters" in seeds:
        ap.error(
            f"{a.replica}: make_protocol has already run; pre-pack before it, "
            "or its files would describe the unpacked cell"
        )
    _check_aligned(ap, a, seeds)
    n_chains, n_beads = seeds["n_chains"], seeds["n_beads_per_chain"]
    flat, box, cell = read_cell(data)
    if not np.array_equal(cell.topology.chain_id, np.arange(len(flat)) // n_beads):
        ap.error(f"{data}: not {n_chains} chains of {n_beads} beads, chain by chain")
    x = flat.reshape(n_chains, n_beads, 3)
    rng = np.random.default_rng(
        np.random.SeedSequence(seeds["root_seed"], spawn_key=(1,))
    )
    sq_before = shell_structure_factor(x, box)
    t0 = time.perf_counter()
    try:
        record: dict[str, Any] = {"method": a.method} | METHODS[a.method](
            a, x, box, rng
        )
    except ValueError as error:  # e.g. a box too small for the linked cells
        raise SystemExit(f"{a.replica}: {error}") from error
    elapsed = time.perf_counter() - t0
    record["structure_factor_before"] = sq_before
    record["structure_factor_after"] = shell_structure_factor(x, box)

    shutil.copyfile(data, unpacked)
    lines = unpacked.read_text().split("\n")
    start = lines.index("Atoms # angle") + 2
    lines[start : start + len(flat)] = atom_lines(x.reshape(-1, 3), box, n_beads)
    data.write_text("\n".join(lines))
    seeds["prepack"] = record
    write_json(seeds_path, seeds)
    print(
        f"{a.replica}: prepack {a.method}, {elapsed:.1f} s, "
        + _lowest_q_line(sq_before, record["structure_factor_after"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
