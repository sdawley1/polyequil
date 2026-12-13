r"""
Build a random-walk Kremer-Grest melt as a LAMMPS data file.

Chains are ideal random walks (bond length 0.97 sigma, as reported by Kremer and
Grest in the introduction of the KG model: "Dynamics of entangled linear polymer
melts: A molecular-dynamics simulation," J. Chem. Phys. 92 (8), 5057-5086, 1990)
with uniformly random start points, so beads overlap heavily: the soft push-off
in fast_pushoff.in removes the overlaps. This is the deliberately crude preparation of
trajectories/ex, built by default as freely jointed chains, and early
production frames are out of equilibrium by design.

Users can opt for --start-kuhn-length to start the chains at the melt Kuhn
length instead: steps of l_b = 0.965 sigma, an isotropic first bond, then each
bond at an angle Theta to the previous one (Theta = 0 is straight) and a
uniformly random azimuth around it, with mean bond cosine

    c = <cos Theta> = (l_K - l_b) / (l_K + l_b),    l_K = l_K(kappa)

(Svaneborg and Everaers 2020, eq. 7; frc_cos_theta). --angle-distribution
(only with --start-kuhn-length; default fixed) chooses how cos Theta is spread
around that mean:

- fixed: every bond at cos Theta = c, a freely rotating chain (FRC).
- cone: bonds uniform in solid angle within a cone of half-angle theta_max
  around the previous bond, so cos Theta is uniform on [cos theta_max, 1], with
  cos theta_max = 2 c - 1. This is the stiff-chain starting ensemble of Auhl
  et al. (J. Chem. Phys. 119, 12718, 2003). For flexible chains Auhl et al.
  used non-reversal random walks with next-nearest-neighbour exclusion, which
  the cone approximates.
- boltzmann: cos Theta has density proportional to exp(kappa_tilde cos Theta),
  the bending Boltzmann weight at an effective stiffness kappa_tilde > kappa
  chosen so that the bare Kuhn length equals the melt's,
  l_K^(0)(kappa_tilde) = l_K(kappa) (phantom_kappa). This follows the phantom
  KG chains of Svaneborg and Everaers 2020, section 2.4. The paper uses them
  as a dynamics reference; using them as starting configurations is our
  extension.

All three give identical <R^2(n)> at every n and identical <R_g^2>: bond
angles are independent and the azimuth is uniform, so <u_i . u_(i+k)> = c^k
for unit bonds u, whatever the distribution of cos Theta. They differ only
locally, in the spread of bond angles. At kappa = 0 the cone (cos Theta in
[2 c - 1, 1] = [-0.368, 1]) is closest to the melt, whose angles are cut
off by the repulsion between beads i and i + 2; at larger kappa boltzmann is
closer.

None of the three is an equilibrated melt. l_K(kappa) is the asymptotic melt
value, so short flexible chains may start slightly larger than their
equilibrated melt. Beads still overlap, within and between chains: a
preparation protocol must follow (polyequil-kg --protocol; pre-packing is
prepack). The default, fast_pushoff.in's fast push-off (run with the bare
kappa), may partly undo these statistics before production starts.
seeds.json then records "preparation"
("msid_matching_<distribution>": all three match the melt's mean-square
internal distances <R^2(n)>), "angle_distribution", "mean_cos_theta" (c),
"cone_cos_theta_max" (cone) or "phantom_kappa" (boltzmann), and
"initial_step_length" (0.965), which polyequil-kg passes to the protocol as
r0push so fast_pushoff.in's push-off holds bonds at that length.

Two bond lengths: INITIAL_WALK_STEP_LENGTH (0.97 sigma, Kremer and Grest 1990)
is only the step length of the default freely jointed walks; once LAMMPS runs,
the FENE + WCA potential sets the real bond lengths. MELT_MEAN_BOND_LENGTH
(0.965 sigma, the mean melt bond length of Svaneborg and Everaers 2020,
section 2.1) is used in the Kuhn-length and R_g estimates, because their
Kuhn-length fit (eqs. 8, 56 and 57) uses it; it also defines c and kappa_tilde
and is the step length of the --start-kuhn-length walks, so those start with
exactly the target asymptotic Kuhn length.

Box size (docs/design.md, section 4): the box must be at least 3 R_g across,
which limits how often a chain meets its own periodic image (it does not
exclude it: a coil's span along one axis is about 2.3 R_g on average and
exceeds 3 R_g for some chains, noticeably so when 3 R_g sets the box, i.e.
for long chains), and hold at least --min-beads
beads (default 5e4, a [PILOT] value), so S(q -> 0) has enough low-q modes.
Without --n-chains, the script uses the fewest chains that meet both, with R_g
estimated from the KG Kuhn length l_K(kappa) of Svaneborg and Everaers
(Macromolecules 2020, 53, 1917, eqs. 8, 56 and 57) and the worm-like-chain R^2,
taking R_g^2 = R^2/6. That estimate is an upper bound for stiff chains (a rod
has R_g^2 = R^2/12), so the rule errs on the large side. An explicit --n-chains
that breaks the rule is allowed with a warning.

Alignment (--alignment S, default 0): for the stiffness-ceiling pilot
(docs/design.md, [PILOT]) and for testing the orientational index on an
anisotropic artifact, the chains can start with their bonds aligned along z
and relax from there. S is the target bond orientational order of the built
cell,

    S = <P2(cos theta_z)> over all bonds,    P2(c) = (3 c^2 - 1) / 2,

with theta_z the angle between a bond and z. Aligned starts are deliberately
non-equilibrium states. S = 0 is the ordinary isotropic melt, built exactly
as without the option (same random numbers, same cubic box).

- 0 < S < 1, biased growth: the first bond and every later bond are picked
  among ALIGNMENT_CANDIDATES (8) candidates drawn from the active sampler
  (the default walk, or --start-kuhn-length with its --angle-distribution),
  with probability proportional to exp(eta P2(cos theta_z)) (choose_aligned).
  P2 is even, so +z and -z count the same. The bias eta is not an input:
  stiff chains respond much more to a given eta than flexible ones, so eta is
  searched (find_eta) until the built cell's bond order is within
  ALIGNMENT_TOLERANCE (0.01) of S.
- S is a bond-level, nematic order: it says how close the bonds lie to the
  z axis, not which way they point and not how far the chains are stretched.
  What the same S does to a chain depends on the sampler:

  - Default walks: bonds are independent, so each one picks up or down
    afresh. The chain keeps its unbiased size, <R^2> = n b^2; only the share
    of R^2 along z rises, <R_z^2> / <R^2> = (1 + 2 S) / 3. The order sits in
    single bonds and in fold-backs (beads i and i + 2 on top of each other
    more often than without the bias), so it can relax by local
    rearrangement.
  - --start-kuhn-length walks: candidates are drawn around the previous
    bond, so a chain that heads up keeps heading up, and the bias stretches
    the whole chain along z (<R^2> several times to tens of times the
    unbiased value). The less a distribution lets a bond turn back (fixed
    and cone less than boltzmann), the stronger the stretch at a given S.

  Cells with the same S from different samplers are therefore different
  states. seeds.json records what was built: the measured <R^2>, its share
  along z, the mean cosine between successive bonds and R_g
  (chain_statistics). The bias also changes the local bond-angle
  distribution (cone and boltzmann: straighter candidates are picked more
  often; fixed keeps its one angle and is steered through the azimuth only)
  and, for the Kuhn-length walks, the internal distances, so an
  aligned cell does not match the melt's <R^2(n)>: its "preparation" is
  "aligned_fjc" or "aligned_<distribution>", not "msid_matching_<...>", and the
  sampler's own mean cosine is recorded as "sampler_mean_cos_theta" (the
  measured one is "mean_bond_cosine"). rg_estimate still sizes the box and
  is the unaligned estimate. All of this is acceptable for a deliberate
  non-equilibrium artifact, but it must be known when one is interpreted.
- Not every S is in reach: each bond is at best the most aligned of 8
  candidates. The default walks reach S = 0.70; --start-kuhn-length walks
  reach less the narrower their angle distribution is (fixed: 0.40 at
  kappa = 0, 0.60 at kappa = 2, because two successive bonds at a fixed
  angle cannot both lie along z; boltzmann and cone reach further, and all
  three reach further for stiffer chains). A target out of reach is refused
  with the largest bond order found. That value, the bond order of the
  cell's chains grown at the largest bias (eta = 4096), is always reported:
  --dry-run prints it and seeds.json records it as "alignment_ceiling", so
  --dry-run without --alignment shows how far a later --alignment can go. It
  is the largest S that this growth rule reaches (each bond the best of 8
  candidates, chosen one bond at a time), not the largest order the sampler
  allows: fixed-angle chains at kappa = 0 could zigzag in a plane at
  P2 = 0.49, and the rule reaches 0.40. It varies by about 0.01 with the
  seed (--dry-run without --root-seed uses seed 0 for it).
- S = 1: straight chains along +z or -z (a random sign per chain), with the
  bond length of the active sampler.

Box of aligned cells (S > 0; aligned_box): orthorhombic, L_x = L_y, with L_z
along the alignment axis, L_z = max(L_iso, E + 2^(1/6)). E is the contour
length (N - 1) b of a chain, which no chain's z-extent can exceed, and L_iso
the cubic edge of the rule above, so no chain wraps onto itself along z or
touches its own periodic image end to start, whatever S is. E is the bound
and not the largest extent of the chains actually grown, so that the box
and the chain count depend only on the options: every replica of a run set
has the same box, hence the same wavevectors, and their S(q) can be averaged
mode by mode. L_x = L_y keeps both rules above (>= 3 R_g, >= --min-beads
beads), the chain count is rounded up, and L_x = L_y is reset so the density
is exact. With --n-chains, L_x = L_y follows from the density; a box
narrower than 3 R_g gets a warning and one narrower than
MIN_ALIGNED_BOX_EDGE (4 sigma) is refused. At N = 50 this is L_z ~ 49 sigma
and still 5e4 beads; at N = 200, L_z ~ 194 sigma and 0.9e5 (kappa = 0) to
1.4e5 (kappa = 1.5) beads. --max-beads (default 5e5) refuses larger cells.
At S = 0 the box stays the cubic box above. Across x and y (and along every
axis at S = 0) only the 3 R_g rule applies, so a chain can still reach its
own image there: a warning says so when the largest extent of any chain
plus 2^(1/6) exceeds the box along an axis. After placement, the pairs of
beads of one chain more than 2 bonds apart and closer than 0.8 sigma under
the minimum image are counted and reported (close_pairs), together with how
many of them are close only through a periodic image, in total and through
each axis; phantom walks cross themselves, so only the through-image numbers
can be expected to vanish.

--dry-run prints the R_g estimate, chain count, box size and the rest of the
system parameters without writing anything; OUTDIR and --root-seed are then
optional. With --alignment > 0 it needs --root-seed, because the box depends
on the chains grown.

seeds.json: --root-seed is split (numpy SeedSequence) into three seeds: one
for the random walks here, plus velocity_seed and langevin_seed for LAMMPS.
seeds.json records the two LAMMPS seeds, the root seed and the system
parameters (n_chains, n_beads_per_chain, density, box_lengths
[L_x, L_y, L_z], plus box_length only when the box is cubic, for older
readers, kappa, kuhn_length_estimate, rg_estimate, min_beads,
min_chains_default), the alignment (alignment, the target S;
alignment_achieved, the measured bond order about z; alignment_bias, how
the bonds were chosen: null for S = 0, the weight exp(eta P2) among
candidates for 0 < S < 1, straight chains for S = 1; alignment_eta and
alignment_candidates, the eta and the number of candidates of that weight,
null unless 0 < S < 1; alignment_ceiling, the largest S that this growth
rule reaches for these chains; alignment_axis, "z"; max_chain_z_extent, the
largest z-extent of any chain as built;
bond_order_eigenvalues, the eigenvalues of Q = <(3 u u - I) / 2> over the
unit bonds u, ascending: about (0, 0, 0) when isotropic, (-S/2, -S/2, S) when
aligned; same_chain_close_pairs, same_chain_close_pairs_through_image and
same_chain_close_pairs_through_image_by_axis),
the measured chain statistics of the built cell (chain_statistics:
mean_square_end_to_end, end_to_end_z_fraction, mean_bond_cosine,
radius_of_gyration) and the
preparation ("fjc" for the default freely jointed walks; for
--start-kuhn-length, "msid_matching_<distribution>" plus angle_distribution,
mean_cos_theta, cone_cos_theta_max or phantom_kappa, and initial_step_length;
with --alignment > 0, "aligned_fjc" or "aligned_<distribution>", and
sampler_mean_cos_theta in place of mean_cos_theta).
Later steps add "protocol" (polyequil-kg), "prepack" (prepack) and
"protocol_parameters" (make_protocol). The rest of the pipeline reads it:

- polyequil-kg passes velocity_seed and langevin_seed to the protocol file
  (-var vseed, -var lseed) for the initial velocities and the Langevin
  thermostat, so one root seed fixes every random choice in a run. It also
  passes initial_step_length, when recorded, as -var r0push, the bond length
  of fast_pushoff.in's push-off (whose default, 0.97, applies otherwise).
- polyequil-kg, when --n-chains is not given, reuses n_chains from an existing
  replica of the same run set (same N, k_theta, preparation, pre-packing and
  protocol), so all replicas in a set have the same size even if the default
  rule has changed.
- A conversion of the runs to HDF5 can copy the whole file into the
  attributes, so every trajectory records the seeds and parameters that
  produced it.

Usage::

    python -m polyequil.melts.cell.build_melt OUTDIR --n-beads 50 --kappa 1.5 \
        --root-seed 20261202
    python -m polyequil.melts.cell.build_melt OUTDIR --n-beads 50 --kappa 1.5 \
        --n-chains 100 --root-seed 20261202
    python -m polyequil.melts.cell.build_melt OUTDIR --n-beads 50 --kappa 1.5 \
        --start-kuhn-length --root-seed 20261202
    python -m polyequil.melts.cell.build_melt OUTDIR --n-beads 50 --kappa 1.5 \
        --start-kuhn-length --angle-distribution cone --root-seed 20261202
    python -m polyequil.melts.cell.build_melt OUTDIR --n-beads 50 --kappa 1.5 \
        --alignment 0.5 --root-seed 20261202
    python -m polyequil.melts.cell.build_melt --n-beads 50 --kappa 1.5 --dry-run

Writes OUTDIR/initial.data and OUTDIR/seeds.json (seeds, chain count, R_g
estimate).

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import functools
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

from polyequil._run import MAX_SEED, write_json

# ----- local -----
from polyequil.errors import ValidationError
from polyequil.melts.cell._data import atom_lines, box_lengths

# ============================================================
# CONSTANTS
# ============================================================

# Initial random-walk step, sigma (Kremer and Grest, J. Chem. Phys. 92, 5057 (1990)).
INITIAL_WALK_STEP_LENGTH = 0.97
# Mean FENE + WCA bond length, sigma (Svaneborg and Everaers 2020, sec. 2.1).
MELT_MEAN_BOND_LENGTH = 0.965
BOX_PER_RG = 3.0  # box edge >= 3 R_g (docs/design.md, section 4)
# ~5e4 beads (docs/design.md, section 4; [PILOT], to be fixed by WP9).
MIN_BEADS = 50_000
# --angle-distribution choices (bond_cosine_sampler); the first is the default.
ANGLE_DISTRIBUTIONS = ("fixed", "cone", "boltzmann")
# --alignment: candidate bonds per growth step of the biased walks.
ALIGNMENT_CANDIDATES = 8
# --alignment: allowed |achieved - target| bond order of the built cell.
ALIGNMENT_TOLERANCE = 0.01
# --alignment: the largest bias eta tried is 2^ALIGNMENT_DOUBLINGS, where the
# pick is the best of the candidates; then ALIGNMENT_BISECTIONS halvings.
ALIGNMENT_DOUBLINGS = 12
ALIGNMENT_BISECTIONS = 60
# seeds.json "alignment_bias": how the bonds of each kind of cell were chosen.
ALIGNMENT_BIAS = (
    "each bond picked among alignment_candidates candidates of the sampler "
    "with probability proportional to exp(alignment_eta P2(cos theta_z))"
)
ALIGNMENT_STRAIGHT = "straight chains along +z or -z, sign random per chain"
ALIGNMENT_MAX_ETA = 2.0**ALIGNMENT_DOUBLINGS
WCA_CUTOFF = 2.0 ** (1.0 / 6.0)  # range of the bead repulsion, sigma
MAX_BEADS = 500_000  # --max-beads default
# Narrowest aligned box allowed, sigma: twice the 2 sigma that the protocol
# files communicate between processors (comm_modify cutoff 2.0).
MIN_ALIGNED_BOX_EDGE = 4.0
# Stiffness range of the simulations behind the Kuhn-length fit (Svaneborg
# and Everaers 2020, eq. 57); outside it l_K(kappa) is an extrapolation.
KUHN_FIT_KAPPA_RANGE = (-1.0, 2.5)
# Same-chain beads closer than this count as overlapping (close_pairs), sigma.
CLOSE_PAIR_DISTANCE = 0.8

# ============================================================
# TYPES
# ============================================================

# Draws cos Theta for one bond of each chain: sampler(rng, n_chains).
FloatArray = NDArray[np.float64]
CosineSampler = Callable[[np.random.Generator, int], FloatArray]

# ============================================================
# PUBLIC API
# ============================================================


def kuhn_length(kappa: float) -> float:
    """KG melt Kuhn length (sigma) at bending stiffness kappa (in k_B T).

    Svaneborg and Everaers, Macromolecules 2020, 53, 1917, eqs. 8, 56 and 57
    (published numbering; bending potential eq. 3, l_b section 2.1). Everaers
    et al., Macromolecules 2020, 53, 1901 restate the same relation::

        (eq. 56)  l_K(kappa) = l_K^(0)(kappa) + Delta l_K(kappa)

        (eq. 8)   l_K^(0)(kappa) / sigma = (l_b / sigma) * f(kappa), with
                  f(kappa) = (2 kappa + exp(-2 kappa) - 1)
                             / (1 - exp(-2 kappa) (2 kappa + 1))   if kappa != 0
                  f(kappa) = 1                                     if kappa == 0

        (eq. 57)  Delta l_K(kappa) / sigma
                      = 0.77 * (tanh(-0.03 kappa^2 - 0.41 kappa + 0.16) + 1)

    with l_b = 0.965 sigma (MELT_MEAN_BOND_LENGTH) and the bending potential
    U_bend = kappa k_B T (1 - cos theta). l_K^(0) is the bare worm-like
    (freely rotating chain) Kuhn length; Delta l_K is the paper's empirical
    fit to the extra stiffness from excluded volume in the melt (section 5.1:
    next-nearest-neighbour repulsion and incompressibility-induced long-range
    bond correlations). kuhn_length(0) is about 1.86, not the bond length,
    because of that correction. f(kappa) is bare_kuhn_ratio.

    Parameters
    ----------
    kappa : float
        Bending stiffness, k_B T.

    Returns
    -------
    float
        Melt Kuhn length l_K(kappa), sigma.

    Examples
    --------
    >>> round(kuhn_length(0.0), 2)
    1.86
    >>> round(kuhn_length(1.5), 2)
    2.87
    """
    correction = 0.77 * (math.tanh(-0.03 * kappa**2 - 0.41 * kappa + 0.16) + 1.0)
    return MELT_MEAN_BOND_LENGTH * bare_kuhn_ratio(kappa) + correction


def bare_kuhn_ratio(kappa: float) -> float:
    """Bare Kuhn length in bond lengths, l_K^(0)(kappa) / l_b (eq. 8's f(kappa)).

    For a chain with independent bond angles and only the bending potential,
    eq. 7 gives f = (1 + <cos Theta>) / (1 - <cos Theta>), and eq. 8 is its
    closed form. The exact f increases monotonically from 0 (kappa -> -inf) to
    infinity (kappa -> inf), so phantom_kappa can invert it.

    Near kappa = 0 the numerator and denominator both vanish like 2 kappa^2,
    so the closed form loses precision (and is 0/0 at kappa = 0). For
    ``|kappa|`` < 1e-3 the code instead uses the Taylor series of the ratio,
    1 + 2 kappa / 3 + 2 kappa^2 / 9 + ..., truncated after the linear term
    (error ~2e-7 at the cutoff). It equals the paper's kappa = 0 value of 1 and
    meets the closed form to within that error, leaving a ~2e-7 step at
    kappa = -1e-3 (harmless for the bisection in phantom_kappa).

    Parameters
    ----------
    kappa : float
        Bending stiffness, k_B T.

    Returns
    -------
    float
        l_K^(0)(kappa) / l_b, dimensionless.

    Examples
    --------
    >>> bare_kuhn_ratio(0.0)
    1.0
    >>> round(bare_kuhn_ratio(1.5), 3)
    2.56
    """
    # Series 1 + 2 kappa / 3: the closed form cancels badly near 0.
    if abs(kappa) < 1e-3:
        return 1.0 + 2.0 * kappa / 3.0
    e = math.exp(-2.0 * kappa)
    return (2.0 * kappa + e - 1.0) / (1.0 - e * (2.0 * kappa + 1.0))


def phantom_kappa(kappa: float) -> float:
    """Effective stiffness kappa_tilde of phantom chains that match the melt.

    Svaneborg and Everaers 2020, section 2.4: phantom KG chains keep the
    bonded interactions but drop all non-bonded excluded volume, so their
    Kuhn length is the bare l_K^(0). Their stiffness kappa_tilde is set so
    that the bare Kuhn length reproduces the melt's:

        l_K^(0)(kappa_tilde) = l_K(kappa),
        i.e. bare_kuhn_ratio(kappa_tilde) = kuhn_length(kappa) / l_b

    with l_b = MELT_MEAN_BOND_LENGTH. bare_kuhn_ratio is monotonic, so the
    root is unique; it is found by bisection. kappa_tilde > kappa, because the
    phantom chain must make up Delta l_K with extra bending stiffness, e.g.
    kappa = 0 -> 1.01, kappa = 1.5 -> 1.78, kappa = 2.5 -> 2.60.

    Parameters
    ----------
    kappa : float
        Bending stiffness of the melt, k_B T.

    Returns
    -------
    float
        kappa_tilde, k_B T.

    Raises
    ------
    ValidationError
        If kappa is not finite, or no kappa_tilde within +-256 matches it.

    Examples
    --------
    >>> round(phantom_kappa(0.0), 2)
    1.01
    >>> round(phantom_kappa(1.5), 2)
    1.78
    """
    if not math.isfinite(kappa):
        raise ValidationError(f"kappa must be finite, got {kappa}")
    target = kuhn_length(kappa) / MELT_MEAN_BOND_LENGTH
    lo, hi = -1.0, 1.0
    # Widen the bracket; |kappa_tilde| <= 256 keeps exp(-2 kappa_tilde) finite.
    for _ in range(8):
        if bare_kuhn_ratio(lo) <= target:
            break
        lo *= 2.0
    for _ in range(8):
        if bare_kuhn_ratio(hi) >= target:
            break
        hi *= 2.0
    if not bare_kuhn_ratio(lo) <= target <= bare_kuhn_ratio(hi):
        raise ValidationError(f"no kappa_tilde within +-256 matches kappa = {kappa}")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if bare_kuhn_ratio(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


def frc_cos_theta(kappa: float) -> float:
    """Return the mean bond cosine c of walks that match the melt Kuhn length.

    A freely rotating chain with bond length l_b and a fixed angle Theta
    between successive bonds (Theta = 0 is straight) has Kuhn length
    l_b (1 + c) / (1 - c), with c = cos Theta (Svaneborg and Everaers 2020,
    eq. 7, with <cos Theta> = c). Setting that to l_K(kappa) (kuhn_length)
    with l_b = MELT_MEAN_BOND_LENGTH gives

        c = (l_K - l_b) / (l_K + l_b),

    equivalently Theta = 2 arctan sqrt(l_b / l_K). Eq. 7 only needs
    independent bond angles with <cos Theta> = c, so c is also the mean of the
    cone and boltzmann distributions (bond_cosine_sampler); for boltzmann it
    is <cos Theta> at kappa_tilde = phantom_kappa(kappa).
    c is positive whenever l_K > l_b, which holds for every kappa of
    interest (eq. 57 keeps l_K above 1.5 sigma down to kappa = -8), e.g.
    kappa = -1 -> 0.26, kappa = 0 -> 0.32, kappa = 1.5 -> 0.50,
    kappa = 3 -> 0.68.

    Parameters
    ----------
    kappa : float
        Bending stiffness, k_B T.

    Returns
    -------
    float
        Mean bond cosine c = <cos Theta>.

    Examples
    --------
    >>> round(frc_cos_theta(0.0), 2)
    0.32
    >>> round(frc_cos_theta(1.5), 2)
    0.5
    """
    lk = kuhn_length(kappa)
    return (lk - MELT_MEAN_BOND_LENGTH) / (lk + MELT_MEAN_BOND_LENGTH)


def rg_estimate(n_beads: int, kappa: float) -> float:
    """Estimate R_g (sigma) as worm-like-chain R^2 / 6, for sizing the box.

    Kratky-Porod worm-like chain, as written in Svaneborg and Everaers,
    Macromolecules 2020, 53, 1917, eq. 9 (Kratky and Porod 1949, their ref. 72):

        (eq. 9)   <R^2(N_K)> / (l_K^2 N_K) = 1 - (1 / (2 N_K)) (1 - exp(-2 N_K))

    with N_K = L / l_K Kuhn segments and contour length L = (N_b - 1) l_b
    (section 2.1). Multiplying through by l_K^2 N_K = l_K L gives the form the
    code uses:

                  <R^2> = l_K L - (l_K^2 / 2) (1 - exp(-2 L / l_K))

    with l_K from kuhn_length (eqs. 8, 56 and 57) and
    l_b = MELT_MEAN_BOND_LENGTH. It runs from a rigid rod, <R^2> -> L^2 for
    L << l_K, to a random walk, <R^2> -> l_K L for L >> l_K (the paper's
    definition of l_K, eq. 10).

    Then R_g^2 = <R^2> / 6 (section 2.2), which holds for random walks. A rod
    has R_g^2 = <R^2> / 12, so for short or stiff chains this overestimates
    R_g, but that just means a bigger, more conservative box. Compared with
    the exact R_g of the discrete freely rotating chain with the same l_K,
    the estimate is

        N       kappa = -1     0      1.5     2.5      3
        10          -2.0%   -0.8%   +3.9%   +8.2%  +10.2%
        50          -0.2%   +0.1%   +1.4%   +2.8%   +3.6%
        200         -0.0%   +0.0%   +0.4%   +0.7%   +1.0%
        1000        -0.0%   +0.0%   +0.1%   +0.1%   +0.2%

    so it is not a strict upper bound: it is slightly low for short chains
    at kappa <= 0, and high, by more the shorter and stiffer the chain,
    otherwise.

    Parameters
    ----------
    n_beads : int
        Beads per chain, N_b.
    kappa : float
        Bending stiffness, k_B T.

    Returns
    -------
    float
        Estimated radius of gyration, sigma.

    Examples
    --------
    >>> round(rg_estimate(50, 1.5), 2)
    4.68
    """
    contour, lk = (n_beads - 1) * MELT_MEAN_BOND_LENGTH, kuhn_length(kappa)
    r2 = lk * contour - 0.5 * lk**2 * (1.0 - math.exp(-2.0 * contour / lk))
    return math.sqrt(r2 / 6.0)


def min_chains(
    n_beads: int, kappa: float, density: float, min_beads: int = MIN_BEADS
) -> int:
    """Fewest chains with box >= BOX_PER_RG * R_g and >= min_beads beads in total.

    Both rules are from docs/design.md, section 4. With n chains of N beads at
    bead density rho, the cubic box has volume n N / rho and edge
    L = (n N / rho)^(1/3). Each rule is a lower bound on n:

        L >= 3 R_g        =>  n >= rho (3 R_g)^3 / N
        n N >= min_beads  =>  n >= min_beads / N

    Each bound is rounded up to a whole number of chains, and the larger of
    the two is the fewest chains that meets both. R_g > 0, so the box bound is
    always at least 1.

    Parameters
    ----------
    n_beads : int
        Beads per chain.
    kappa : float
        Bending stiffness, k_B T (sets R_g).
    density : float
        Bead density, sigma^-3.
    min_beads : int
        Smallest allowed number of beads in the box.

    Returns
    -------
    int
        Number of chains.

    Raises
    ------
    ValidationError
        If n_beads < 2, density <= 0 or min_beads < 1.

    Examples
    --------
    >>> min_chains(50, 1.5, 0.85)
    1000
    >>> min_chains(50, 1.5, 0.85, min_beads=100)
    48
    """
    if n_beads < 2 or not density > 0.0 or min_beads < 1:
        raise ValidationError(
            f"need n_beads >= 2, density > 0 and min_beads >= 1, got {n_beads}, "
            f"{density}, {min_beads}"
        )
    edge = BOX_PER_RG * rg_estimate(n_beads, kappa)
    return max(math.ceil(density * edge**3 / n_beads), math.ceil(min_beads / n_beads))


def random_walks(
    rng: np.random.Generator,
    n_chains: int,
    n_beads: int,
    box: float,
    eta: float = 0.0,
) -> FloatArray:
    """Return unwrapped positions, shape (n_chains, n_beads, 3).

    Each chain is a random walk: a start point uniform in the box, then
    n_beads - 1 bonds of length INITIAL_WALK_STEP_LENGTH in independent,
    uniformly random directions. "Unwrapped" means chains may run outside the
    box; write_data folds them back in and records image flags, so bonds stay
    connected across the periodic boundary.

    This is deliberately crude (see the module docstring):

    - It ignores kappa. Bond directions are independent (a freely jointed
      chain), so the starting Kuhn length is the step length, 0.97 sigma, not
      kuhn_length(kappa).
    - It ignores excluded volume. Chains are placed independently, so beads
      overlap heavily within and between chains.

    The soft push-off in fast_pushoff.in removes the overlaps, and MD then relaxes the
    chains toward the target stiffness. --start-kuhn-length
    (kuhn_length_walks) starts the chains at the right large-scale size
    instead.

    rng is seeded from --root-seed, so the same root seed gives the same chains.

    With eta > 0 (--alignment) every bond is instead picked among
    ALIGNMENT_CANDIDATES such directions with the bias of choose_aligned
    towards the z axis. eta = 0 draws exactly the random numbers of the
    unbiased walk, in the same order.

    Parameters
    ----------
    rng : np.random.Generator
        Source of the bond directions and start points.
    n_chains : int
        Number of chains.
    n_beads : int
        Beads per chain.
    box : float
        Box length, sigma.
    eta : float
        Alignment bias (choose_aligned), at least 0; 0 is no bias.

    Returns
    -------
    np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.

    Raises
    ------
    ValidationError
        If n_chains < 1, n_beads < 1, box <= 0 or eta < 0.

    Examples
    --------
    >>> x = random_walks(np.random.default_rng(0), 4, 10, 5.0)
    >>> x.shape
    (4, 10, 3)
    >>> bonds = np.linalg.norm(np.diff(x, axis=1), axis=-1)
    >>> bool(np.allclose(bonds, INITIAL_WALK_STEP_LENGTH))
    True
    """
    _check_walk(n_chains, n_beads, box, eta)
    # One random 3D Gaussian vector per bond: shape (n_chains, n_beads - 1, 3).
    steps = _biased(rng, eta, lambda: rng.normal(size=(n_chains, n_beads - 1, 3)))
    # Rescale each to the step length. A 3D Gaussian vector points in a uniformly
    # random direction, so this gives fixed-length bonds in random directions.
    steps *= INITIAL_WALK_STEP_LENGTH / np.linalg.norm(steps, axis=-1, keepdims=True)
    # First bead of each chain, uniform in the box: shape (n_chains, 1, 3).
    start = rng.uniform(0.0, box, size=(n_chains, 1, 3))
    # Bead i = start + sum of the first i bonds; prepend the start bead itself.
    return np.concatenate([start, start + np.cumsum(steps, axis=1)], axis=1)


def sample_bond_cosines(
    rng: np.random.Generator, kappa_tilde: float, size: int
) -> FloatArray:
    """Draw cos Theta between successive bonds for bending stiffness kappa_tilde.

    Theta is the angle between successive bond vectors (Theta = 0 is straight),
    as in eq. 3, U_bend = kappa k_B T (1 - cos Theta). With independent angles
    the Boltzmann weight in solid angle is exp(kappa cos Theta) sin Theta dTheta,
    so c = cos Theta has density proportional to exp(kappa c) on [-1, 1].
    Inverting its CDF with v uniform on [0, 1) gives

        c = 1 + log(1 + v (exp(-2 kappa) - 1)) / kappa,

    written with log1p and expm1 so it stays accurate for small ``|kappa|`` and
    large positive kappa. (It overflows for kappa below about -355;
    phantom_kappa returns kappa_tilde of about 0.8 or more for kappa >= -1.)
    For ``|kappa|`` < 1e-8 the density is flat and c = 2 v - 1.

    Parameters
    ----------
    rng : np.random.Generator
        Source of the uniform numbers v.
    kappa_tilde : float
        Bending stiffness of the weight exp(kappa_tilde cos Theta), k_B T.
    size : int
        Number of cosines to draw.

    Returns
    -------
    np.ndarray
        cos Theta in [-1, 1], shape (size,).

    Examples
    --------
    The mean is coth(kappa_tilde) - 1 / kappa_tilde, 0.313 at kappa_tilde = 1:

    >>> c = sample_bond_cosines(np.random.default_rng(0), 1.0, 100_000)
    >>> round(float(c.mean()), 2)
    0.31
    >>> bool(np.all(np.abs(c) <= 1.0))
    True
    """
    v = rng.random(size)
    if abs(kappa_tilde) < 1e-8:
        return 2.0 * v - 1.0
    c: FloatArray = 1.0 + np.log1p(v * np.expm1(-2.0 * kappa_tilde)) / kappa_tilde
    # Guard against rounding just outside [-1, 1], which would make sin Theta NaN.
    return np.clip(c, -1.0, 1.0, out=c)


def tilt_bonds(u: FloatArray, c: float | FloatArray, phi: FloatArray) -> FloatArray:
    """Return unit bonds at angle Theta to the unit bonds u, shape (n_chains, 3).

    c is cos Theta (one number, or shape (n_chains, 1)) and phi, shape
    (n_chains, 1), is the azimuth of each new bond around its previous bond u.
    The orthonormal frame (e1, e2) perpendicular to u is built from a helper
    axis: x, unless u is nearly along x, then y. The helper is never parallel
    to u, so the frame is defined for every direction of u.

    Parameters
    ----------
    u : np.ndarray
        Previous unit bonds, shape (n_chains, 3).
    c : float or np.ndarray
        cos Theta: one number, or shape (n_chains, 1).
    phi : np.ndarray
        Azimuth around u, radians, shape (n_chains, 1).

    Returns
    -------
    np.ndarray
        New unit bonds, shape (n_chains, 3).

    Examples
    --------
    >>> u = np.array([[0.0, 0.0, 1.0]])
    >>> new = tilt_bonds(u, 0.5, np.array([[0.3]]))
    >>> round(float(new[0] @ u[0]), 12)
    0.5
    >>> round(float(np.linalg.norm(new[0])), 12)
    1.0
    """
    n_chains = len(u)
    helper = np.zeros((n_chains, 3))
    along_x = np.abs(u[:, 0]) > 0.9
    helper[~along_x, 0] = 1.0
    helper[along_x, 1] = 1.0
    e1 = np.cross(helper, u)
    e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)
    e2 = np.cross(u, e1)
    # Tilt by Theta from u, at azimuth phi around u.
    s = np.sqrt(1.0 - c**2)
    new: FloatArray = c * u + s * (np.cos(phi) * e1 + np.sin(phi) * e2)
    # Renormalize to stop rounding error building up along the chain.
    new /= np.linalg.norm(new, axis=-1, keepdims=True)
    return new


def sample_cone_cosines(
    rng: np.random.Generator, cos_theta: float, size: int
) -> FloatArray:
    """Draw cos Theta between successive bonds, uniform in a cone, mean cos_theta.

    A bond uniform in solid angle within a cone of half-angle theta_max around
    the previous bond has cos Theta uniform on [cos theta_max, 1], with mean
    (1 + cos theta_max) / 2. Setting the mean to cos_theta gives
    cos theta_max = 2 cos_theta - 1, and with v uniform on [0, 1)

        cos Theta = 1 - 2 (1 - cos_theta) v.

    cos_theta must be at least 0 (theta_max at most 180 degrees).

    Parameters
    ----------
    rng : np.random.Generator
        Source of the uniform numbers v.
    cos_theta : float
        Mean of cos Theta, at least 0.
    size : int
        Number of cosines to draw.

    Returns
    -------
    np.ndarray
        cos Theta in [2 cos_theta - 1, 1], shape (size,).

    Raises
    ------
    ValidationError
        If cos_theta is negative.

    Examples
    --------
    >>> c = sample_cone_cosines(np.random.default_rng(0), 0.5, 100_000)
    >>> round(float(c.mean()), 2)
    0.5
    >>> bool(c.min() >= 0.0)
    True
    """
    if cos_theta < 0.0:
        raise ValidationError(f"cone needs a mean bond cosine >= 0, got {cos_theta}")
    c: FloatArray = 1.0 - 2.0 * (1.0 - cos_theta) * rng.random(size)
    return c


def bond_cosine_sampler(
    distribution: str, kappa: float
) -> tuple[CosineSampler, dict[str, str | float]]:
    """Return the cos Theta sampler of an --angle-distribution, and its record.

    The sampler, called as sampler(rng, size), draws cos Theta between
    successive bonds for kuhn_length_walks. Every distribution has the mean
    c = frc_cos_theta(kappa), so the walks start with the melt Kuhn length
    l_K(kappa):

    - "fixed": cos Theta = c for every bond (no random numbers), a freely
      rotating chain (FRC). Beads i and i + 2 are always
      0.965 sqrt(2 (1 + c)) sigma apart, 1.57 sigma at kappa = 0.
    - "cone": cos Theta uniform on [2 c - 1, 1] (sample_cone_cosines), i.e.
      bonds uniform in solid angle within a cone around the previous bond.
      The stiff-chain starting ensemble of Auhl et al. (J. Chem. Phys. 119,
      12718, 2003). For flexible chains Auhl et al. used non-reversal random
      walks with next-nearest-neighbour exclusion, which the cone
      approximates: beads i and i + 2 are never closer than
      0.965 sqrt(4 c) sigma, 1.09 sigma at kappa = 0.
    - "boltzmann": cos Theta with density proportional to
      exp(kappa_tilde cos Theta) (sample_bond_cosines), with
      kappa_tilde = phantom_kappa(kappa). A static, fixed-bond analogue of the
      phantom KG chains of Svaneborg and Everaers 2020, section 2.4 (whose
      FENE bonds fluctuate, changing <R^2>/L by ~0.1%). The paper uses phantom
      chains as a reference for the dynamics; using them as starting
      configurations is our extension. kappa_tilde is only used to grow the
      walks; the MD run keeps the bare kappa. About 6% of angles at
      kappa_tilde ~ 1 bring beads i and i + 2 within 0.8 sigma.

    The mean is the same, so <R^2(n)> and <R_g^2> are too (kuhn_length_walks);
    only the local bond-angle distribution differs. At kappa = 0 the cone
    (cos Theta in [-0.368, 1]) is closest to the melt, whose angles are
    cut off by the repulsion between beads i and i + 2; at larger kappa
    boltzmann is closer.

    The dict is what seeds.json records: "preparation"
    ("msid_matching_<distribution>", since every distribution matches the
    melt's mean-square internal distances), "angle_distribution",
    "mean_cos_theta" (c), the distribution's own parameter
    ("cone_cos_theta_max" or "phantom_kappa"; none for fixed) and
    "initial_step_length", which polyequil-kg passes to fast_pushoff.in as r0push.

    Parameters
    ----------
    distribution : str
        One of ANGLE_DISTRIBUTIONS: "fixed", "cone" or "boltzmann".
    kappa : float
        Bending stiffness of the melt, k_B T.

    Returns
    -------
    sampler : CosineSampler
        sampler(rng, size) draws size values of cos Theta.
    record : dict[str, str | float]
        The entries for seeds.json described above.

    Raises
    ------
    ValidationError
        If distribution is not in ANGLE_DISTRIBUTIONS, or if it is "cone" and
        the mean bond cosine at kappa is negative.

    Examples
    --------
    >>> sampler, record = bond_cosine_sampler("fixed", 0.0)
    >>> record["preparation"]
    'msid_matching_fixed'
    >>> sampler(np.random.default_rng(0), 2).round(2).tolist()
    [0.32, 0.32]
    """
    cos_theta = frc_cos_theta(kappa)
    record: dict[str, str | float] = {
        "preparation": f"msid_matching_{distribution}",
        "angle_distribution": distribution,
        "mean_cos_theta": cos_theta,
    }
    if distribution == "fixed":

        def sampler(rng: np.random.Generator, size: int) -> FloatArray:
            return np.full(size, cos_theta)

    elif distribution == "cone":
        if cos_theta < 0.0:
            raise ValidationError(f"cone needs l_K >= l_b, not so at kappa = {kappa}")
        record["cone_cos_theta_max"] = 2.0 * cos_theta - 1.0

        def sampler(rng: np.random.Generator, size: int) -> FloatArray:
            return sample_cone_cosines(rng, cos_theta, size)

    elif distribution == "boltzmann":
        kappa_tilde = phantom_kappa(kappa)
        record["phantom_kappa"] = kappa_tilde

        def sampler(rng: np.random.Generator, size: int) -> FloatArray:
            return sample_bond_cosines(rng, kappa_tilde, size)

    else:
        raise ValidationError(f"unknown angle distribution {distribution!r}")
    record["initial_step_length"] = MELT_MEAN_BOND_LENGTH
    return sampler, record


def kuhn_length_walks(
    rng: np.random.Generator,
    n_chains: int,
    n_beads: int,
    box: float,
    sample_cosines: CosineSampler,
    eta: float = 0.0,
) -> FloatArray:
    """Return unwrapped positions of walks with correlated bonds.

    Shape (n_chains, n_beads, 3). Like random_walks, but each bond is tilted
    from the previous one by an angle Theta (Theta = 0 is straight), with
    cos Theta from sample_cosines(rng, n_chains), at a uniformly random
    azimuth about the previous bond (tilt_bonds). The first bond direction is
    uniform. bond_cosine_sampler gives sample_cosines for each
    --angle-distribution (fixed, cone, boltzmann).

    Steps have length MELT_MEAN_BOND_LENGTH (0.965 sigma), the same l_b that
    frc_cos_theta and phantom_kappa use, so the walks start with the melt's
    mean bond length and with Kuhn length exactly l_K(kappa). With 0.97 sigma
    steps both the contour length and the Kuhn length would be 0.5% too long,
    so <R^2> about 1% too large.

    Successive angles and azimuths are independent, so
    <u_i . u_(i+k)> = c^k for unit bonds u and c = <cos Theta>, whatever the
    distribution of cos Theta. That gives exactly

        <R^2(n)> = n l_b^2 [(1 + c)/(1 - c) - 2 c (1 - c^n) / (n (1 - c)^2)]

        <R_g^2> = (1 / N^2) sum_(i<j) <R^2(j - i)>

    for n bonds and N = n_beads. With c = frc_cos_theta(kappa),
    <R^2(n)> -> n l_b l_K(kappa) for n >> 1 / (1 - c): the chains start with
    the asymptotic melt Kuhn length of eq. 57, instead of the freely jointed
    0.97 sigma. The three angle distributions have the same c, so the same
    <R^2(n)> and <R_g^2>; they differ only in the local spread of bond angles.

    The first bond is isotropic (a normalized 3D Gaussian vector), the frame
    for the azimuth (tilt_bonds) is defined for every bond direction, and
    chains are built once and placed independently.
    Pre-packing is a separate step (prepack), as are the push-offs of
    Auhl et al. and of GAMERS (auhl2003.in, gamers.in).

    Still not equilibrated: this is the ideal chain with the asymptotic melt
    l_K(kappa), so short flexible chains may start slightly larger than their
    equilibrated melt (the melt approaches its plateau slowly, from below;
    eq. 40); the local bond-angle distribution is not the melt's; and beads
    still overlap, between chains and within a chain, so a preparation
    protocol is still needed. The default, fast_pushoff.in, runs ~100 tau
    with the bare kappa and
    harmonic bonds at r0push, which polyequil-kg sets to 0.965 sigma for these
    walks (from seeds.json initial_step_length; fast_pushoff.in run by hand defaults to
    0.97, stretching the bonds 0.5%, ~0.003 k_B T per bond). It may partly
    undo these statistics, locally and at large scales, before production
    starts.

    With eta > 0 (--alignment) the first bond and every later bond are each
    picked among ALIGNMENT_CANDIDATES bonds drawn as above, with the bias of
    choose_aligned towards the z axis; the statistics above then no longer
    hold. eta = 0 draws exactly the random numbers of the unbiased walk, in
    the same order.

    Parameters
    ----------
    rng : np.random.Generator
        Source of the bond directions and start points.
    n_chains : int
        Number of chains.
    n_beads : int
        Beads per chain.
    box : float
        Box length, sigma.
    sample_cosines : CosineSampler
        sample_cosines(rng, n_chains) draws cos Theta for one bond of each
        chain (bond_cosine_sampler).
    eta : float
        Alignment bias (choose_aligned), at least 0; 0 is no bias.

    Returns
    -------
    np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.

    Raises
    ------
    ValidationError
        If n_chains < 1, n_beads < 1, box <= 0 or eta < 0.

    Examples
    --------
    With the fixed distribution every angle has the same cosine:

    >>> sampler, _ = bond_cosine_sampler("fixed", 0.0)
    >>> x = kuhn_length_walks(np.random.default_rng(0), 4, 10, 5.0, sampler)
    >>> x.shape
    (4, 10, 3)
    >>> bonds = np.diff(x, axis=1) / MELT_MEAN_BOND_LENGTH
    >>> cosines = (bonds[:, 1:] * bonds[:, :-1]).sum(axis=-1)
    >>> bool(np.allclose(cosines, frc_cos_theta(0.0)))
    True
    """
    _check_walk(n_chains, n_beads, box, eta)
    n_bonds = n_beads - 1
    bonds = np.empty((n_chains, n_bonds, 3))
    # First bond of each chain: uniform direction.
    u = _biased(rng, eta, lambda: rng.normal(size=(n_chains, 3)))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    if n_bonds > 0:
        bonds[:, 0] = u
    for i in range(1, n_bonds):
        # Tilt by Theta from the previous bond u, at a uniform azimuth phi
        # around u (_tilted). Cosines are drawn before the azimuths.
        u = _biased(rng, eta, functools.partial(_tilted, rng, u, sample_cosines))
        bonds[:, i] = u
    steps = MELT_MEAN_BOND_LENGTH * bonds
    # First bead of each chain, uniform in the box; then cumulative bonds.
    start = rng.uniform(0.0, box, size=(n_chains, 1, 3))
    return np.concatenate([start, start + np.cumsum(steps, axis=1)], axis=1)


def choose_aligned(
    rng: np.random.Generator, candidates: FloatArray, eta: float
) -> FloatArray:
    """Pick one candidate bond per chain, biased towards the z axis.

    Among the k candidates of a bond, candidate j is picked with probability
    proportional to exp(eta P2(cos theta_z)), with P2(c) = (3 c^2 - 1) / 2 and
    theta_z the angle between the candidate and z. P2 is even, so +z and -z
    count the same: the bias aligns bonds with the axis, not with a direction.
    eta = 0 picks uniformly; a large eta picks the candidate closest to the
    axis. One uniform number is drawn per bond.

    This is the biased growth of --alignment (random_walks and
    kuhn_length_walks with eta > 0). The bias also distorts the local
    bond-angle distribution of the sampler the candidates come from:
    successive bonds that both lean towards z are straighter than the sampler
    makes them. That is acceptable here, because an aligned start is a
    deliberate non-equilibrium artifact.

    Parameters
    ----------
    rng : np.random.Generator
        Source of the uniform numbers.
    candidates : np.ndarray
        Candidate bonds, shape (k, ..., 3); they need not be unit vectors.
    eta : float
        Strength of the bias, at least 0.

    Returns
    -------
    np.ndarray
        The picked bonds, shape (..., 3).

    Raises
    ------
    ValidationError
        If candidates does not have shape (k, ..., 3) with k >= 1, or eta < 0.

    Examples
    --------
    A strong bias picks the candidate along the axis, whatever its sign:

    >>> candidates = np.array([[[1.0, 0.0, 0.0]], [[0.0, 0.0, -2.0]]])
    >>> choose_aligned(np.random.default_rng(0), candidates, 1e3).tolist()
    [[0.0, 0.0, -2.0]]
    """
    if candidates.ndim < 2 or candidates.shape[-1] != 3 or len(candidates) < 1:
        raise ValidationError(
            f"need candidates of shape (k, ..., 3), got {candidates.shape}"
        )
    if not eta >= 0.0:
        raise ValidationError(f"eta must be at least 0, got {eta}")
    p2 = 1.5 * candidates[..., 2] ** 2 / (candidates**2).sum(axis=-1) - 0.5
    # Weights relative to the best candidate, so a large eta cannot overflow.
    cumulative = np.cumsum(np.exp(eta * (p2 - p2.max(axis=0))), axis=0)
    threshold = rng.random(p2.shape[1:]) * cumulative[-1]
    pick = np.minimum((cumulative <= threshold).sum(axis=0), len(candidates) - 1)
    picked: FloatArray = np.take_along_axis(candidates, pick[None, ..., None], axis=0)[
        0
    ]
    return picked


def bond_directions(x: FloatArray) -> FloatArray:
    """Return the unit vector of every bond of a cell.

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), n_beads >= 2.

    Returns
    -------
    np.ndarray
        Unit bond vectors x[:, i + 1] - x[:, i] normalized, shape
        (n_chains, n_beads - 1, 3).

    Raises
    ------
    ValidationError
        If a bond has zero length (two successive beads coincide), so its
        direction is undefined; the message names the first such chain and
        bond (D-098).

    Examples
    --------
    >>> x = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 3.0, 2.0]]])
    >>> bond_directions(x).tolist()
    [[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]]
    """
    bonds = np.diff(x, axis=1)
    length = np.linalg.norm(bonds, axis=-1, keepdims=True)
    if np.any(length == 0.0):
        chain, bond = (int(k) for k in np.argwhere(length[..., 0] == 0.0)[0])
        raise ValidationError(
            f"bond {bond} of chain {chain} has zero length (beads {bond} and "
            f"{bond + 1} coincide at {x[chain, bond].tolist()}), so its "
            "direction is undefined"
        )
    u: FloatArray = bonds / length
    return u


def bond_order_tensor(x: FloatArray) -> FloatArray:
    """Return the bond order tensor Q = <(3 u u - I) / 2> of a cell.

    The average runs over the unit vectors u of all bonds. Q is symmetric and
    traceless; Q_zz = <P2(cos theta_z)> is the bond orientational order about
    z that --alignment targets. Its eigenvalues are (0, 0, 0) for isotropic
    bonds and (-1/2, -1/2, 1) for bonds all along one axis.

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), n_beads >= 2.

    Returns
    -------
    np.ndarray
        Q, shape (3, 3), dimensionless.

    Raises
    ------
    ValidationError
        If x does not have shape (n_chains >= 1, n_beads >= 2, 3), or a bond
        has zero length (bond_directions).

    Examples
    --------
    >>> x = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 3.0]]])
    >>> np.diag(bond_order_tensor(x)).tolist()
    [-0.5, -0.5, 1.0]
    """
    if x.ndim != 3 or x.shape[2] != 3 or x.shape[0] < 1 or x.shape[1] < 2:
        raise ValidationError(
            f"need x of shape (n_chains, n_beads >= 2, 3), got {x.shape}"
        )
    u = bond_directions(x).reshape(-1, 3)
    q: FloatArray = 1.5 * (u.T @ u) / len(u) - 0.5 * np.eye(3)
    return q


def chain_statistics(x: FloatArray) -> dict[str, float | None]:
    """Measure the size and stiffness of the chains of a cell as built.

    These describe the chains themselves, whatever sampler and bias grew
    them, so cells with the same bond order but different chain shapes
    (module docstring, Alignment) can be told apart.

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), n_beads >= 2, sigma.

    Returns
    -------
    dict[str, float | None]
        "mean_square_end_to_end": <R^2> over chains, sigma^2.
        "end_to_end_z_fraction": <R_z^2> / <R^2>; 1/3 when isotropic, 1 for
        chains along z.
        "mean_bond_cosine": mean cosine of the angle between successive
        bonds (1 is straight); None for chains of one bond.
        "radius_of_gyration": sqrt(<R_g^2>) over chains, sigma.

    Raises
    ------
    ValidationError
        If x does not have shape (n_chains >= 1, n_beads >= 2, 3), every
        chain ends where it starts (<R^2> = 0, so the z fraction is
        undefined), or, for chains of three beads or more, a bond has zero
        length (bond_directions).

    Examples
    --------
    One straight chain of three beads along z, one sigma apart:

    >>> x = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]]])
    >>> stats = chain_statistics(x)
    >>> stats["mean_square_end_to_end"], stats["end_to_end_z_fraction"]
    (4.0, 1.0)
    >>> stats["mean_bond_cosine"], round(stats["radius_of_gyration"] ** 2, 12)
    (1.0, 0.666666666667)
    """
    if x.ndim != 3 or x.shape[2] != 3 or x.shape[0] < 1 or x.shape[1] < 2:
        raise ValidationError(
            f"need x of shape (n_chains, n_beads >= 2, 3), got {x.shape}"
        )
    end_to_end = x[:, -1] - x[:, 0]
    r2 = float((end_to_end**2).sum(axis=1).mean())
    if r2 == 0.0:
        raise ValidationError(
            "<R^2> = 0: every chain ends where it starts, so <R_z^2> / <R^2> "
            "is undefined"
        )
    cosine = None
    if x.shape[1] > 2:
        u = bond_directions(x)
        cosine = float((u[:, 1:] * u[:, :-1]).sum(axis=-1).mean())
    spread = x - x.mean(axis=1, keepdims=True)
    return {
        "mean_square_end_to_end": r2,
        "end_to_end_z_fraction": float((end_to_end[:, 2] ** 2).mean()) / r2,
        "mean_bond_cosine": cosine,
        "radius_of_gyration": math.sqrt(float((spread**2).sum(axis=2).mean())),
    }


def find_eta(order: Callable[[float], float], target: float) -> tuple[float, float]:
    """Return the bias eta at which a cell has the bond order target.

    order(eta) is the bond order <P2(cos theta_z)> of the cell grown with the
    bias eta from fixed random numbers. It rises with eta apart from the noise
    of a finite cell, so eta is doubled from 1 until order(eta) passes the
    target (up to 2^ALIGNMENT_DOUBLINGS, where the pick is the best of the
    candidates) and then found by bisection. The search stops at the first
    eta within ALIGNMENT_TOLERANCE of the target.

    The random numbers are fixed, so order(eta) is a step function: it
    changes only where one bond's pick changes, and in walks with memory
    that one pick changes the rest of its chain, a step of up to about
    1.5 / n_chains. The bisection closes in on one such step, and if the
    tolerance window lies inside it no eta can meet the target: the search
    then stalls and fails after ALIGNMENT_BISECTIONS halvings. That needs a
    small cell (steps comparable to the tolerance); more chains make the
    steps smaller, and another seed moves them.

    The target, not eta, is the input of --alignment because stiff chains
    respond much more strongly to a given eta than flexible ones.

    Parameters
    ----------
    order : Callable[[float], float]
        Bond order of the cell grown with bias eta.
    target : float
        Wanted bond order, in (0, 1).

    Returns
    -------
    eta : float
        The bias.
    achieved : float
        order(eta), within ALIGNMENT_TOLERANCE of target.

    Raises
    ------
    ValidationError
        If target is not in (0, 1); if the largest eta does not reach it (the
        growth rule cannot align these chains that far); or if the bisection
        stalls on a step of order(eta) without meeting the tolerance (see
        above). Errors raised by order propagate unchanged.

    Examples
    --------
    >>> eta, achieved = find_eta(lambda eta: eta / (1.0 + eta), 0.75)
    >>> round(eta, 1), round(achieved, 2)
    (3.0, 0.75)
    """
    if not 0.0 < target < 1.0:
        raise ValidationError(f"the target bond order must be in (0, 1), got {target}")
    tolerance = ALIGNMENT_TOLERANCE
    lo, hi, value = 0.0, 1.0, order(1.0)
    for _ in range(ALIGNMENT_DOUBLINGS):
        if value >= target - tolerance:
            break
        lo, hi = hi, 2.0 * hi
        value = order(hi)
    if value < target - tolerance:
        raise ValidationError(
            f"--alignment {target:g} is out of reach: the bond order is "
            f"{value:.3f} at eta = {hi:g}, where each bond is the most aligned "
            f"of {ALIGNMENT_CANDIDATES} candidates of this conformation sampler: "
            "the largest this growth rule reaches for these chains"
        )
    eta = hi
    for _ in range(ALIGNMENT_BISECTIONS):
        if abs(value - target) <= tolerance:
            return eta, value
        if value < target:
            lo = eta
        else:
            hi = eta
        eta = 0.5 * (lo + hi)
        value = order(eta)
    raise ValidationError(
        f"--alignment {target:g}: no eta gives a bond order within {tolerance:g} "
        f"(last tried: {value:.4f} at eta = {eta:g}): the bond order of so "
        "small a cell changes in steps larger than that. Use more chains or "
        "another --root-seed"
    )


def aligned_box(
    extent: float,
    n_beads: int,
    kappa: float,
    density: float,
    min_beads: int = MIN_BEADS,
    n_chains: int | None = None,
) -> tuple[FloatArray, int]:
    """Return the orthorhombic box (L_x = L_y, L_z) of an aligned cell.

    Chains aligned along z are longer along z than the cubic box of
    min_chains allows, so the box is stretched along z until no chain can
    wrap onto itself or touch its own periodic image end to start:

        L_z = max(L_iso, E + 2^(1/6))

    with E an upper bound of the z-extent of any chain (extent; the builder
    passes the contour length, so the box does not depend on the chains
    grown and is the same for every replica), 2^(1/6)
    sigma the range of the bead repulsion and L_iso the edge of the cubic
    box the same arguments give without alignment: (n N / rho)^(1/3) for
    n = min_chains(...) chains, or for the explicit n_chains.

    Without n_chains, the cross-section keeps both rules of min_chains:
    L_x = L_y is the larger of 3 R_g and the side that gives min_beads beads
    at the density, the chain count is rounded up to a whole number,
    n = ceil(rho L_x L_y L_z / N), and L_x = L_y is then reset so that the
    density is exactly rho. With n_chains, L_x = L_y follows from the density
    alone (it may then be below 3 R_g; the caller warns). If the chains are
    short enough along z (L_z = L_iso), the result is the cubic box.

    Parameters
    ----------
    extent : float
        Upper bound of the z-extent of any chain, E, sigma.
    n_beads : int
        Beads per chain, N.
    kappa : float
        Bending stiffness, k_B T (sets R_g).
    density : float
        Bead density rho, sigma^-3.
    min_beads : int
        Smallest allowed number of beads in the box.
    n_chains : int or None
        Explicit chain count; None applies the two rules.

    Returns
    -------
    box : np.ndarray
        (L_x, L_y, L_z), sigma, with L_x = L_y.
    n_chains : int
        Number of chains; n_chains N / (L_x L_y L_z) = rho.

    Raises
    ------
    ValidationError
        If extent < 0 or n_chains < 1, or as min_chains.

    Examples
    --------
    Rods of 50 beads (E = 49 x 0.97 sigma) need a longer, narrower box than
    the cubic cell of 1000 chains (38.89 sigma), with as many chains:

    >>> box, n_chains = aligned_box(49 * 0.97, 50, 1.5, 0.85)
    >>> box.round(2).tolist(), n_chains
    ([34.77, 34.77, 48.65], 1000)
    """
    needed = min_chains(n_beads, kappa, density, min_beads)
    if not extent >= 0.0 or (n_chains is not None and n_chains < 1):
        raise ValidationError(
            f"need extent >= 0 and n_chains >= 1, got {extent}, {n_chains}"
        )
    cubic_chains = needed if n_chains is None else n_chains
    l_iso = (cubic_chains * n_beads / density) ** (1.0 / 3.0)
    lz = max(l_iso, extent + WCA_CUTOFF)
    if n_chains is None:
        side = max(
            BOX_PER_RG * rg_estimate(n_beads, kappa),
            math.sqrt(min_beads / (density * lz)),
        )
        # Rounded first: a count that is whole up to rounding error stays whole.
        n_chains = math.ceil(round(density * side * side * lz / n_beads, 9))
    side = math.sqrt(n_chains * n_beads / (density * lz))
    if lz == l_iso and n_chains == cubic_chains:
        side = lz  # the cubic box, exactly
    return np.array([side, side, lz]), n_chains


def close_pairs(
    x: FloatArray, box: float | FloatArray, distance: float = CLOSE_PAIR_DISTANCE
) -> tuple[int, int, list[int]]:
    """Count the pairs of beads of one chain that overlap in the periodic box.

    A pair counts if its beads are more than 2 bonds apart along the chain
    and closer than distance under the minimum image. The second count is the
    part that is close only through a periodic image (farther than distance
    in unwrapped coordinates): a chain wrapped onto itself. Phantom walks
    cross themselves, so the first count is large for them. The third result
    splits the second by the axis the image lies along (a pair whose image
    is displaced along two axes counts for both); the box rule of aligned
    cells (aligned_box) keeps its z entry at zero.
    A diagnostic: nothing is rejected.

    Parameters
    ----------
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.
    box : float or np.ndarray
        Box length, or the three lengths (L_x, L_y, L_z), sigma.
    distance : float
        Pairs closer than this count, sigma.

    Returns
    -------
    close : int
        Pairs closer than distance under the minimum image.
    through_image : int
        Those of them farther apart than distance in unwrapped coordinates.
    by_axis : list[int]
        Of through_image, the pairs whose nearest image is displaced along
        x, y and z.

    Raises
    ------
    ValidationError
        If x does not have shape (n_chains, n_beads, 3), or as box_lengths.

    Examples
    --------
    The ends of a straight chain of 6 beads, 5 sigma apart, coincide through
    the periodic image in a box of 5 sigma along the chain, not in one of 9:

    >>> x = np.zeros((1, 6, 3))
    >>> x[0, :, 2] = np.arange(6)
    >>> close_pairs(x, np.array([9.0, 9.0, 5.0]))
    (1, 1, [0, 0, 1])
    >>> close_pairs(x, 9.0)
    (0, 0, [0, 0, 0])
    """
    lengths = box_lengths(box)
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValidationError(f"need x of shape (n_chains, n_beads, 3), got {x.shape}")
    i, j = np.triu_indices(x.shape[1], k=3)
    close = through_image = 0
    by_axis = np.zeros(3, dtype=np.int64)
    for chain in x:
        free = chain[i] - chain[j]
        shift = np.round(free / lengths)
        image = free - lengths * shift
        near = (image**2).sum(axis=1) < distance**2
        wrapped = near & ((free**2).sum(axis=1) >= distance**2)
        close += int(near.sum())
        through_image += int(wrapped.sum())
        by_axis += (shift[wrapped] != 0.0).sum(axis=0)
    return close, through_image, by_axis.tolist()


def write_data(path: Path, x: FloatArray, box: float | FloatArray) -> None:
    """Write unwrapped positions x as a LAMMPS data file (atom_style angle).

    Positions are wrapped into the box, [0, L_x) x [0, L_y) x [0, L_z), with
    integer image flags, and every chain gets consecutive bonds and angles of
    type 1.

    Parameters
    ----------
    path : Path
        File to write.
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.
    box : float or np.ndarray
        Box length, or the three lengths (L_x, L_y, L_z), sigma.

    Raises
    ------
    ValidationError
        If x does not have shape (n_chains, n_beads, 3), or as box_lengths.

    Examples
    --------
    One chain of three beads; the last bead is one box length out:

    >>> import tempfile
    >>> x = np.array([[[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [5.5, 1.0, 1.0]]])
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     write_data(Path(tmp) / "initial.data", x, 5.0)
    ...     lines = (Path(tmp) / "initial.data").read_text().splitlines()
    >>> lines[2:5]
    ['3 atoms', '2 bonds', '1 angles']
    >>> lines[21]
    '3 1 1 0.5000000000 1.0000000000 1.0000000000 1 0 0'
    """
    lx, ly, lz = box_lengths(box).tolist()
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValidationError(f"need x of shape (n_chains, n_beads, 3), got {x.shape}")
    n_chains, n_beads, _ = x.shape
    flat = x.reshape(-1, 3)
    n = len(flat)
    bonds = [
        (c * n_beads + i, c * n_beads + i + 1)
        for c in range(n_chains)
        for i in range(n_beads - 1)
    ]
    angles = [
        (c * n_beads + i, c * n_beads + i + 1, c * n_beads + i + 2)
        for c in range(n_chains)
        for i in range(n_beads - 2)
    ]
    lines = [
        f"Kremer-Grest random-walk melt: {n_chains} chains x {n_beads} beads",
        "",
        f"{n} atoms",
        f"{len(bonds)} bonds",
        f"{len(angles)} angles",
        "1 atom types",
        "1 bond types",
        "1 angle types",
        "",
        f"0.0 {lx!r} xlo xhi",
        f"0.0 {ly!r} ylo yhi",
        f"0.0 {lz!r} zlo zhi",
        "",
        "Masses",
        "",
        "1 1.0",
        "",
        "Atoms # angle",
        "",
    ]
    lines += atom_lines(flat, box, n_beads)
    lines += ["", "Bonds", ""]
    lines += [f"{k + 1} 1 {a + 1} {b + 1}" for k, (a, b) in enumerate(bonds)]
    lines += ["", "Angles", ""]
    lines += [
        f"{k + 1} 1 {a + 1} {b + 1} {c + 1}" for k, (a, b, c) in enumerate(angles)
    ]
    path.write_text("\n".join(lines) + "\n")


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _check_walk(n_chains: int, n_beads: int, box: float, eta: float) -> None:
    """Raise ValidationError unless the arguments of a walk are valid."""
    if n_chains < 1 or n_beads < 1 or not box > 0.0 or not eta >= 0.0:
        raise ValidationError(
            f"need n_chains >= 1, n_beads >= 1, box > 0 and eta >= 0, got "
            f"{n_chains}, {n_beads}, {box}, {eta}"
        )


def _biased(
    rng: np.random.Generator, eta: float, propose: Callable[[], FloatArray]
) -> FloatArray:
    """Return propose(), or for eta > 0 the biased pick among several proposals.

    eta = 0 calls propose once and draws nothing else, so the unbiased walks
    use exactly the random numbers they used before --alignment existed.
    """
    if eta == 0.0:
        return propose()
    candidates = np.stack([propose() for _ in range(ALIGNMENT_CANDIDATES)])
    return choose_aligned(rng, candidates, eta)


def _tilted(
    rng: np.random.Generator, u: FloatArray, sample_cosines: CosineSampler
) -> FloatArray:
    """Return one next bond per chain after the unit bonds u (kuhn_length_walks)."""
    c = sample_cosines(rng, len(u))[:, None]
    phi = rng.uniform(0.0, 2.0 * np.pi, size=(len(u), 1))
    return tilt_bonds(u, c, phi)


def _z_extent(x: FloatArray) -> float:
    """Return the largest z-extent of any chain of x, sigma."""
    return float(np.max(np.ptp(x[:, :, 2], axis=1)))


def _seeds(root_seed: int) -> tuple[int, int, int]:
    """Split the root seed into the walk seed and LAMMPS's two seeds."""
    walk_state, vseed, lseed = np.random.SeedSequence(root_seed).generate_state(
        3, dtype=np.uint32
    )
    # LAMMPS's Marsaglia RNG (fix langevin) accepts seeds 1..900000000.
    return int(walk_state), int(vseed % MAX_SEED) + 1, int(lseed % MAX_SEED) + 1


def _check_size(n_chains: int, n_beads: int, max_beads: int) -> None:
    """Raise ValidationError if the cell has more than max_beads beads."""
    if n_chains * n_beads > max_beads:
        raise ValidationError(
            f"the cell needs {n_chains * n_beads} beads ({n_chains} chains of "
            f"{n_beads}), more than --max-beads {max_beads}; raise --max-beads "
            "to build it"
        )


def _stream(walk_state: int, key: int) -> np.random.Generator:
    """Return one of the independent random streams of an aligned cell.

    Key 0 places the chains and key 1 grows them. The streams are spawned
    from the walk seed, so neither is the stream of the walks of a cell
    without alignment (default_rng(walk_state)).
    """
    return np.random.default_rng(np.random.SeedSequence(walk_state, spawn_key=(key,)))


def _step_length(sample_cosines: CosineSampler | None) -> float:
    """Return the bond length of the active walks, sigma."""
    return INITIAL_WALK_STEP_LENGTH if sample_cosines is None else MELT_MEAN_BOND_LENGTH


def _shapes(
    a: argparse.Namespace,
    walk_state: int,
    sample_cosines: CosineSampler | None,
    eta: float | None,
    n_chains: int,
) -> FloatArray:
    """Grow aligned chains in free space, first beads at the origin.

    Parameters
    ----------
    a : argparse.Namespace
        Parsed command line (n_beads).
    walk_state : int
        Walk seed (_seeds); the same seed gives the same random numbers for
        every eta.
    sample_cosines : CosineSampler or None
        Bond cosine sampler of the --start-kuhn-length walks, or None.
    eta : float or None
        Bias of the walks; None builds straight chains (--alignment 1).
    n_chains : int
        Number of chains.

    Returns
    -------
    np.ndarray
        Positions relative to each chain's first bead, shape
        (n_chains, n_beads, 3), sigma.
    """
    rng = _stream(walk_state, 1)
    if eta is None:
        # Straight chains along +z or -z, with the bond length of the walks.
        step = _step_length(sample_cosines)
        x = np.zeros((n_chains, a.n_beads, 3))
        signs = rng.choice([-step, step], size=(n_chains, 1))
        x[:, :, 2] = signs * np.arange(a.n_beads)
        return x
    if sample_cosines is None:
        x = random_walks(rng, n_chains, a.n_beads, 1.0, eta)
    else:
        x = kuhn_length_walks(rng, n_chains, a.n_beads, 1.0, sample_cosines, eta)
    return x - x[:, :1]


def _aligned_size(
    a: argparse.Namespace, sample_cosines: CosineSampler | None
) -> tuple[FloatArray, int]:
    """Return the box and chain count of an aligned cell (--alignment > 0).

    aligned_box with the contour length as the bound on the z-extent, so the
    result depends only on the options, not on the chains grown.

    Raises
    ------
    ValidationError
        If the cell exceeds --max-beads, or --n-chains makes the box
        narrower than MIN_ALIGNED_BOX_EDGE.
    """
    contour = (a.n_beads - 1) * _step_length(sample_cosines)
    box, n_chains = aligned_box(
        contour, a.n_beads, a.kappa, a.density, a.min_beads, a.n_chains
    )
    _check_size(n_chains, a.n_beads, a.max_beads)
    if box[0] < MIN_ALIGNED_BOX_EDGE:
        enough = math.ceil(a.density * MIN_ALIGNED_BOX_EDGE**2 * box[2] / a.n_beads)
        raise ValidationError(
            f"--n-chains {n_chains} gives an aligned box {box[0]:.2f} sigma "
            f"across (L_x = L_y; L_z = {box[2]:.2f}), narrower than "
            f"{MIN_ALIGNED_BOX_EDGE:g} sigma; use at least {enough} chains"
        )
    return box, n_chains


def _ceiling(
    a: argparse.Namespace,
    n_chains: int,
    walk_state: int,
    sample_cosines: CosineSampler | None,
) -> float:
    """Return the largest bond order that this growth rule reaches for a cell.

    The bond order about z of n_chains chains grown at ALIGNMENT_MAX_ETA,
    where each bond is the most aligned of its candidates: the value at
    which find_eta gives up. It is not the largest order the sampler allows
    (module docstring). Its random stream is an aligned cell's, so it does
    not disturb the walks of a cell without alignment.
    """
    x = _shapes(a, walk_state, sample_cosines, ALIGNMENT_MAX_ETA, n_chains)
    return float(bond_order_tensor(x)[2, 2])


def _aligned_cell(
    a: argparse.Namespace, walk_state: int, sample_cosines: CosineSampler | None
) -> tuple[FloatArray, FloatArray, float | None]:
    """Grow and place the chains of an aligned cell (--alignment > 0).

    The box and the chain count are fixed first (_aligned_size); then the
    chains are grown in free space, with the bias that gives the target bond
    order (find_eta), and placed at uniformly random points of the box.

    Returns
    -------
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.
    box : np.ndarray
        Box lengths (L_x, L_y, L_z), sigma.
    eta : float or None
        Bias of the walks (find_eta); None for straight chains.

    Raises
    ------
    ValidationError
        As _aligned_size and find_eta.
    """
    box, n_chains = _aligned_size(a, sample_cosines)
    shapes = functools.partial(_shapes, a, walk_state, sample_cosines)
    eta = None
    if a.alignment < 1.0:
        eta, _ = find_eta(
            lambda eta: float(bond_order_tensor(shapes(eta, n_chains))[2, 2]),
            a.alignment,
        )
    x = shapes(eta, n_chains)
    start = _stream(walk_state, 0).uniform(0.0, box, size=(n_chains, 1, 3))
    return x + start, box, eta


def _aligned_labels(preparation: dict[str, str | float]) -> dict[str, str | float]:
    """Return the preparation entries of seeds.json for an aligned cell.

    The bias changes the internal distances (and, except for the fixed
    angle, the mean bond cosine), so the cell is not "msid_matching": the
    preparation names the sampler the candidates came from, and its mean
    cosine is marked as the sampler's.
    """
    labels = dict(preparation)
    sampler = labels.get("angle_distribution", "fjc")
    labels["preparation"] = f"aligned_{sampler}"
    if "mean_cos_theta" in labels:
        labels["sampler_mean_cos_theta"] = labels.pop("mean_cos_theta")
    return labels


def _cubic_cell(a: argparse.Namespace, needed: int) -> tuple[int, float]:
    """Return the chain count and edge of the cubic box (no alignment)."""
    n_chains = needed if a.n_chains is None else a.n_chains
    _check_size(n_chains, a.n_beads, a.max_beads)
    return n_chains, (n_chains * a.n_beads / a.density) ** (1.0 / 3.0)


def _cell(
    a: argparse.Namespace,
    needed: int,
    walk_state: int,
    sample_cosines: CosineSampler | None,
) -> tuple[FloatArray, FloatArray, dict[str, Any]]:
    """Grow and place the chains.

    Parameters
    ----------
    a : argparse.Namespace
        Parsed command line.
    needed : int
        Default chain count of min_chains.
    walk_state : int
        Walk seed (_seeds).
    sample_cosines : CosineSampler or None
        Bond cosine sampler of the --start-kuhn-length walks; None for the
        freely jointed walks.

    Returns
    -------
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.
    box : np.ndarray
        Box lengths (L_x, L_y, L_z), sigma.
    record : dict[str, Any]
        The alignment entries of seeds.json (module docstring).
    """
    eta = None
    if a.alignment > 0.0:
        x, box, eta = _aligned_cell(a, walk_state, sample_cosines)
    else:
        # Exactly the builder without --alignment: one stream, cubic box.
        n_chains, edge = _cubic_cell(a, needed)
        rng = np.random.default_rng(walk_state)
        if sample_cosines is not None:
            x = kuhn_length_walks(rng, n_chains, a.n_beads, edge, sample_cosines)
        else:
            x = random_walks(rng, n_chains, a.n_beads, edge)
        box = box_lengths(edge)
    q = bond_order_tensor(x)
    close, through_image, by_axis = close_pairs(x, box)
    biased = eta is not None
    record = {
        "alignment": a.alignment,
        "alignment_achieved": float(q[2, 2]),
        "alignment_bias": ALIGNMENT_BIAS if biased else None,
        "alignment_eta": eta,
        "alignment_candidates": ALIGNMENT_CANDIDATES if biased else None,
        "alignment_ceiling": _ceiling(a, len(x), walk_state, sample_cosines),
        "alignment_axis": "z",
        "max_chain_z_extent": _z_extent(x),
        "bond_order_eigenvalues": np.linalg.eigvalsh(q).tolist(),
        "same_chain_close_pairs": close,
        "same_chain_close_pairs_through_image": through_image,
        "same_chain_close_pairs_through_image_by_axis": by_axis,
    }
    if a.alignment == 1.0:
        record["alignment_bias"] = ALIGNMENT_STRAIGHT
    _warn_images(x, box, by_axis)
    return x, box, record | chain_statistics(x)


def _parameters(
    a: argparse.Namespace, n_chains: int, box: FloatArray, rg: float, needed: int
) -> dict[str, Any]:
    """Return the system parameters that seeds.json and --dry-run share.

    "box_length" is kept only for a cubic box, for readers older than
    "box_lengths".
    """
    lengths = box.tolist()
    cubic = {"box_length": lengths[0]} if lengths[0] == lengths[1] == lengths[2] else {}
    return {
        "n_chains": n_chains,
        "n_beads_per_chain": a.n_beads,
        "density": a.density,
        **cubic,
        "box_lengths": lengths,
        "kappa": a.kappa,
        "kuhn_length_estimate": kuhn_length(a.kappa),
        "rg_estimate": rg,
        "min_beads": a.min_beads,
        "min_chains_default": needed,
    }


def _dry_run(
    a: argparse.Namespace, n_chains: int, box: FloatArray, rg: float, needed: int
) -> dict[str, Any]:
    """Return the parameters that --dry-run prints for a box."""
    return _parameters(a, n_chains, box, rg, needed) | {
        "box_side_length_divided_by_estimated_Rg": float(np.min(box)) / rg,
        "total_beads": n_chains * a.n_beads,
    }


def _add_alignment_arguments(ap: argparse.ArgumentParser) -> None:
    """Add --alignment and --max-beads."""
    ap.add_argument(
        "--alignment",
        type=float,
        default=0.0,
        help="target bond orientational order <P2(cos theta_z)> of the built "
        "cell, in [0, 1]: 0 (default) is the ordinary isotropic melt, 1 is "
        "straight chains along z; the box is then longer along z",
    )
    ap.add_argument(
        "--max-beads",
        type=int,
        default=MAX_BEADS,
        help="refuse to build a cell with more beads than this",
    )


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("outdir", type=Path, nargs="?")
    ap.add_argument(
        "--n-beads", type=int, required=True, help="beads per chain, at least 2"
    )
    ap.add_argument(
        "--kappa", type=float, default=0.0, help="bending stiffness, k_B T (sets R_g)"
    )
    ap.add_argument(
        "--min-beads",
        type=int,
        default=MIN_BEADS,
        help="smallest system for the default chain count",
    )
    ap.add_argument(
        "--n-chains",
        type=int,
        help="default: the fewest chains with box >= 3 R_g and >= --min-beads beads",
    )
    # Standard KG bead density: Kremer and Grest, J. Chem. Phys. 92, 5057 (1990);
    # Svaneborg and Everaers, Macromolecules 53, 1917 (2020), sec. 2.1. Their
    # Kuhn-length fit (eqs. 56, 57) was measured at this density.
    ap.add_argument(
        "--density",
        type=float,
        default=0.85,
        help="bead density, sigma^-3 (default 0.85, the standard KG value; "
        "the R_g estimate is calibrated only at 0.85)",
    )
    ap.add_argument("--root-seed", type=int, help="required unless --dry-run")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="print the system parameters and write nothing",
    )
    ap.add_argument(
        "--start-kuhn-length",
        "--start_kuhn_length",  # the earlier spelling, still accepted
        action="store_true",
        help="grow walks whose mean bond cosine gives the melt Kuhn length, "
        "instead of freely jointed walks",
    )
    ap.add_argument(
        "--angle-distribution",
        choices=ANGLE_DISTRIBUTIONS,
        help="bond-angle distribution of the --start-kuhn-length walks: fixed "
        "(default; one angle, a freely rotating chain (FRC)), cone "
        "(uniform in a cone, as Auhl et al. for stiff chains) or boltzmann "
        "(phantom chains at kappa_tilde, Svaneborg and Everaers 2020, "
        "section 2.4)",
    )
    _add_alignment_arguments(ap)
    return ap


def _check(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Exit with a usage error unless the options are valid."""
    if not a.dry_run and (a.outdir is None or a.root_seed is None):
        ap.error("OUTDIR and --root-seed are required unless --dry-run")
    if a.angle_distribution is not None and not a.start_kuhn_length:
        ap.error("--angle-distribution is only valid with --start-kuhn-length")
    if a.n_beads < 2:
        ap.error("--n-beads must be at least 2 (a chain needs a bond)")
    if not (math.isfinite(a.kappa) and math.isfinite(a.density) and a.density > 0.0):
        ap.error(
            f"--kappa must be finite and --density positive, got {a.kappa}, {a.density}"
        )
    if a.min_beads < 1 or (a.n_chains is not None and a.n_chains < 1):
        ap.error("--min-beads and --n-chains must be at least 1")
    if not 0.0 <= a.alignment <= 1.0 or a.max_beads < 1:
        ap.error(
            f"--alignment must be in [0, 1] and --max-beads at least 1, got "
            f"{a.alignment}, {a.max_beads}"
        )
    if a.alignment > 0.0 and a.root_seed is None:
        ap.error(
            "--dry-run with --alignment grows the chains to size the box, so it "
            "needs --root-seed"
        )


def _write_replica(
    a: argparse.Namespace,
    x: FloatArray,
    box: FloatArray,
    seeds: dict[str, Any],
) -> None:
    """Write initial.data and seeds.json into a.outdir and report the cell.

    Parameters
    ----------
    a : argparse.Namespace
        Parsed command line.
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.
    box : np.ndarray
        Box lengths (L_x, L_y, L_z), sigma.
    seeds : dict[str, Any]
        Content of seeds.json.
    """
    a.outdir.mkdir(parents=True, exist_ok=True)
    write_data(a.outdir / "initial.data", x, box)
    write_json(a.outdir / "seeds.json", seeds)
    rg = seeds["rg_estimate"]
    size = f"L = {box[0]:.4f} ({box[0] / rg:.2f} R_g)"
    if "box_length" not in seeds:
        size = (
            f"L_x = L_y = {box[0]:.4f} ({box[0] / rg:.2f} R_g), L_z = {box[2]:.4f}, "
            f"largest chain z-extent {seeds['max_chain_z_extent']:.4f}"
        )
    print(
        f"{a.outdir}: {len(x)} chains, {size}, "
        f"vseed = {seeds['velocity_seed']}, lseed = {seeds['langevin_seed']}",
        flush=True,
    )
    if a.alignment > 0.0:
        print(
            f"{a.outdir}: alignment {seeds['alignment_achieved']:.4f} (target "
            f"{a.alignment:g}, eta = {seeds['alignment_eta']}); same-chain pairs "
            f"more than 2 bonds apart within {CLOSE_PAIR_DISTANCE:g} sigma: "
            f"{seeds['same_chain_close_pairs']}, of which "
            f"{seeds['same_chain_close_pairs_through_image']} through a periodic "
            f"image (x, y, z: {seeds['same_chain_close_pairs_through_image_by_axis']})",
            flush=True,
        )


def _warn_images(x: FloatArray, box: FloatArray, by_axis: list[int]) -> None:
    """Warn about each axis along which a chain can reach its own image."""
    extents = np.ptp(x, axis=1).max(axis=0)
    for axis in range(3):
        if extents[axis] + WCA_CUTOFF > box[axis]:
            print(
                f"warning: a chain spans {extents[axis]:.2f} sigma along "
                f"{'xyz'[axis]}, where the box is {box[axis]:.2f}: chains can "
                f"reach their own periodic image there ({by_axis[axis]} "
                f"same-chain pairs within {CLOSE_PAIR_DISTANCE:g} sigma through it)",
                file=sys.stderr,
                flush=True,
            )


def _warn_kappa(kappa: float) -> None:
    """Warn if kappa is outside the range the Kuhn-length fit was made for."""
    low, high = KUHN_FIT_KAPPA_RANGE
    if not low <= kappa <= high:
        print(
            f"warning: kappa = {kappa:g} is outside {low:g} <= kappa <= {high:g}, "
            "the range of the Kuhn-length fit (Svaneborg and Everaers 2020, "
            "eq. 57): the Kuhn length, R_g and box size are extrapolated",
            file=sys.stderr,
            flush=True,
        )


def _warn_small(a: argparse.Namespace, box: FloatArray, rg: float, needed: int) -> None:
    """Warn if an explicit --n-chains breaks the box rules (it is allowed)."""
    if a.n_chains is None:
        return
    if a.n_chains < needed:
        print(
            f"warning: {a.n_chains} chains are fewer than the {needed} needed for a "
            f"box >= {BOX_PER_RG:g} R_g (R_g ~ {rg:.2f} sigma) and >= "
            f"{a.min_beads} beads",
            file=sys.stderr,
            flush=True,
        )
    if a.alignment > 0.0 and box[0] < BOX_PER_RG * rg:
        print(
            f"warning: with {a.n_chains} chains the aligned box is "
            f"{box[0]:.2f} sigma across (L_x = L_y), less than {BOX_PER_RG:g} R_g "
            f"(R_g ~ {rg:.2f} sigma)",
            file=sys.stderr,
            flush=True,
        )


# ============================================================
# __main__
# ============================================================


def main() -> None:
    """Parse the command line, then build the melt or print a dry run."""
    ap = _parser()
    a = ap.parse_args()
    _check(ap, a)
    _warn_kappa(a.kappa)
    rg = rg_estimate(a.n_beads, a.kappa)
    needed = min_chains(a.n_beads, a.kappa, a.density, a.min_beads)
    # The preparation names the run set (polyequil-kg). polyequil-kg passes
    # initial_step_length, when recorded, as fast_pushoff.in's r0push.
    sample_cosines: CosineSampler | None = None
    preparation: dict[str, str | float] = {"preparation": "fjc"}
    if a.start_kuhn_length:
        sample_cosines, preparation = bond_cosine_sampler(
            a.angle_distribution or ANGLE_DISTRIBUTIONS[0], a.kappa
        )
    if a.alignment > 0.0:
        preparation = _aligned_labels(preparation)
    try:
        if a.dry_run and a.alignment == 0.0:  # nothing is grown: no seed needed
            n_chains, edge = _cubic_cell(a, needed)
            _warn_small(a, box_lengths(edge), rg, needed)
            params = _dry_run(a, n_chains, box_lengths(edge), rg, needed)
            state = 0 if a.root_seed is None else _seeds(a.root_seed)[0]
            ceiling = _ceiling(a, n_chains, state, sample_cosines)
            params |= preparation | {"alignment_ceiling": ceiling}
            print(json.dumps(params, indent=2), flush=True)
            return
        walk_state, vseed, lseed = _seeds(a.root_seed)
        x, box, record = _cell(a, needed, walk_state, sample_cosines)
    except ValidationError as error:
        ap.error(str(error))
    _warn_small(a, box, rg, needed)
    if a.dry_run:
        params = _dry_run(a, len(x), box, rg, needed)
        print(json.dumps(params | preparation | record, indent=2), flush=True)
        return
    seeds = {"root_seed": a.root_seed, "velocity_seed": vseed, "langevin_seed": lseed}
    seeds |= _parameters(a, len(x), box, rg, needed) | preparation | record
    _write_replica(a, x, box, seeds)


if __name__ == "__main__":
    main()
