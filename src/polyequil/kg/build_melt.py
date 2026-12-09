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
so a chain cannot meet its own periodic image, and hold at least --min-beads
beads (default 5e4, a [PILOT] value), so S(q -> 0) has enough low-q modes.
Without --n-chains, the script uses the fewest chains that meet both, with R_g
estimated from the KG Kuhn length l_K(kappa) of Svaneborg and Everaers
(Macromolecules 2020, 53, 1917, eqs. 8, 56 and 57) and the worm-like-chain R^2,
taking R_g^2 = R^2/6. That estimate is an upper bound for stiff chains (a rod
has R_g^2 = R^2/12), so the rule errs on the large side. An explicit --n-chains
that breaks the rule is allowed with a warning.

--dry-run prints the R_g estimate, chain count, box size and the rest of the
system parameters without writing anything; OUTDIR and --root-seed are then
optional.

seeds.json: --root-seed is split (numpy SeedSequence) into three seeds: one
for the random walks here, plus velocity_seed and langevin_seed for LAMMPS.
seeds.json records the two LAMMPS seeds, the root seed and the system
parameters (n_chains, n_beads_per_chain, density, box_length, kappa,
kuhn_length_estimate, rg_estimate, min_beads, min_chains_default) and the
preparation ("fjc" for the default freely jointed walks; for
--start-kuhn-length, "msid_matching_<distribution>" plus angle_distribution,
mean_cos_theta, cone_cos_theta_max or phantom_kappa, and initial_step_length).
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

Usage:
    python -m polyequil.kg.build_melt OUTDIR --n-beads 50 --kappa 1.5 \
        --root-seed 20261202
    python -m polyequil.kg.build_melt OUTDIR --n-beads 50 --kappa 1.5 \
        --n-chains 100 --root-seed 20261202
    python -m polyequil.kg.build_melt OUTDIR --n-beads 50 --kappa 1.5 \
        --start-kuhn-length --root-seed 20261202
    python -m polyequil.kg.build_melt OUTDIR --n-beads 50 --kappa 1.5 \
        --start-kuhn-length --angle-distribution cone --root-seed 20261202
    python -m polyequil.kg.build_melt --n-beads 50 --kappa 1.5 --dry-run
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
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil.errors import ValidationError
from polyequil.kg._data import atom_lines, write_json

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
    et al., Macromolecules 2020, 53, 1901 restate the same relation:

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
    |kappa| < 1e-3 the code instead uses the Taylor series of the ratio,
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
    R_g, but that just means a bigger, more conservative box. For flexible
    chains it is not a strict upper bound: compared with the exact R_g of the
    discrete freely rotating chain with the same l_K, it is 0.04% low at
    kappa = -1 (N = 200) and 0.03-1% high for kappa = 0 to 3.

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
    rng: np.random.Generator, n_chains: int, n_beads: int, box: float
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

    Returns
    -------
    np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.

    Raises
    ------
    ValidationError
        If n_chains < 1, n_beads < 1 or box <= 0.

    Examples
    --------
    >>> x = random_walks(np.random.default_rng(0), 4, 10, 5.0)
    >>> x.shape
    (4, 10, 3)
    >>> bonds = np.linalg.norm(np.diff(x, axis=1), axis=-1)
    >>> bool(np.allclose(bonds, INITIAL_WALK_STEP_LENGTH))
    True
    """
    if n_chains < 1 or n_beads < 1 or not box > 0.0:
        raise ValidationError(
            f"need n_chains >= 1, n_beads >= 1 and box > 0, got {n_chains}, "
            f"{n_beads}, {box}"
        )
    # One random 3D Gaussian vector per bond: shape (n_chains, n_beads - 1, 3).
    steps = rng.normal(size=(n_chains, n_beads - 1, 3))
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

    written with log1p and expm1 so it stays accurate for small |kappa| and
    large positive kappa. (It overflows for kappa below about -355;
    phantom_kappa returns kappa_tilde of about 0.8 or more for kappa >= -1.)
    For |kappa| < 1e-8 the density is flat and c = 2 v - 1.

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

    Returns
    -------
    np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.

    Raises
    ------
    ValidationError
        If n_chains < 1, n_beads < 1 or box <= 0.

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
    if n_chains < 1 or n_beads < 1 or not box > 0.0:
        raise ValidationError(
            f"need n_chains >= 1, n_beads >= 1 and box > 0, got {n_chains}, "
            f"{n_beads}, {box}"
        )
    n_bonds = n_beads - 1
    bonds = np.empty((n_chains, n_bonds, 3))
    # First bond of each chain: uniform direction.
    u = rng.normal(size=(n_chains, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    if n_bonds > 0:
        bonds[:, 0] = u
    for i in range(1, n_bonds):
        # Tilt by Theta from the previous bond u, at a uniform azimuth phi
        # around u (tilt_bonds). Cosines are drawn before the azimuths.
        c = sample_cosines(rng, n_chains)[:, None]
        phi = rng.uniform(0.0, 2.0 * np.pi, size=(n_chains, 1))
        u = tilt_bonds(u, c, phi)
        bonds[:, i] = u
    steps = MELT_MEAN_BOND_LENGTH * bonds
    # First bead of each chain, uniform in the box; then cumulative bonds.
    start = rng.uniform(0.0, box, size=(n_chains, 1, 3))
    return np.concatenate([start, start + np.cumsum(steps, axis=1)], axis=1)


def write_data(path: Path, x: FloatArray, box: float) -> None:
    """Write unwrapped positions x as a LAMMPS data file (atom_style angle).

    Positions are wrapped into the box [0, box)^3 with integer image flags,
    and every chain gets consecutive bonds and angles of type 1.

    Parameters
    ----------
    path : Path
        File to write.
    x : np.ndarray
        Unwrapped positions, shape (n_chains, n_beads, 3), sigma.
    box : float
        Box length, sigma.

    Raises
    ------
    ValidationError
        If x does not have shape (n_chains, n_beads, 3) or box <= 0.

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
    if x.ndim != 3 or x.shape[2] != 3 or not box > 0.0:
        raise ValidationError(
            f"need x of shape (n_chains, n_beads, 3) and box > 0, got {x.shape}, {box}"
        )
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
        f"0.0 {box!r} xlo xhi",
        f"0.0 {box!r} ylo yhi",
        f"0.0 {box!r} zlo zhi",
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
    return ap


def _write_replica(
    a: argparse.Namespace,
    box: float,
    rg: float,
    needed: int,
    sample_cosines: CosineSampler | None,
    preparation: dict[str, str | float],
) -> None:
    """Grow the walks and write initial.data and seeds.json into a.outdir.

    Parameters
    ----------
    a : argparse.Namespace
        Parsed command line, with n_chains set.
    box : float
        Box length, sigma.
    rg : float
        Estimated radius of gyration, sigma (recorded).
    needed : int
        Default chain count of min_chains (recorded).
    sample_cosines : CosineSampler or None
        Bond cosine sampler of the --start-kuhn-length walks; None for the
        freely jointed walks.
    preparation : dict[str, str | float]
        Preparation entries for seeds.json (bond_cosine_sampler).
    """
    walk_state, vseed, lseed = np.random.SeedSequence(a.root_seed).generate_state(
        3, dtype=np.uint32
    )
    # LAMMPS's Marsaglia RNG (fix langevin) accepts seeds 1..900000000.
    vseed, lseed = int(vseed % 900_000_000) + 1, int(lseed % 900_000_000) + 1
    walk_rng = np.random.default_rng(walk_state)
    if sample_cosines is not None:
        x = kuhn_length_walks(walk_rng, a.n_chains, a.n_beads, box, sample_cosines)
    else:
        x = random_walks(walk_rng, a.n_chains, a.n_beads, box)

    a.outdir.mkdir(parents=True, exist_ok=True)
    write_data(a.outdir / "initial.data", x, box)
    seeds = {
        "root_seed": a.root_seed,
        "velocity_seed": vseed,
        "langevin_seed": lseed,
        "n_chains": a.n_chains,
        "n_beads_per_chain": a.n_beads,
        "density": a.density,
        "box_length": box,
        "kappa": a.kappa,
        "kuhn_length_estimate": kuhn_length(a.kappa),
        "rg_estimate": rg,
        "min_beads": a.min_beads,
        "min_chains_default": needed,
    }
    seeds |= preparation
    write_json(a.outdir / "seeds.json", seeds)
    print(
        f"{a.outdir}: {a.n_chains} chains, L = {box:.4f} ({box / rg:.2f} R_g), "
        f"vseed = {vseed}, lseed = {lseed}",
        flush=True,
    )


# ============================================================
# __main__
# ============================================================


def main() -> None:
    """Parse the command line, then build the melt or print a dry run."""
    ap = _parser()
    a = ap.parse_args()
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

    rg = rg_estimate(a.n_beads, a.kappa)
    needed = min_chains(a.n_beads, a.kappa, a.density, a.min_beads)
    if a.n_chains is None:
        a.n_chains = needed
    elif a.n_chains < needed:
        print(
            f"warning: {a.n_chains} chains are fewer than the {needed} needed for a "
            f"box >= {BOX_PER_RG:g} R_g (R_g ~ {rg:.2f} sigma) and >= "
            f"{a.min_beads} beads",
            file=sys.stderr,
            flush=True,
        )
    box = (a.n_chains * a.n_beads / a.density) ** (1.0 / 3.0)
    params = {
        "n_chains": a.n_chains,
        "n_beads_per_chain": a.n_beads,
        "density": a.density,
        "box_length": box,
        "kappa": a.kappa,
        "kuhn_length_estimate": kuhn_length(a.kappa),
        "rg_estimate": rg,
        "box_side_length_divided_by_estimated_Rg": box / rg,
        "total_beads": a.n_chains * a.n_beads,
        "min_beads": a.min_beads,
        "min_chains_default": needed,
    }
    # The preparation names the run set (polyequil-kg). polyequil-kg passes
    # initial_step_length, when recorded, as fast_pushoff.in's r0push.
    sample_cosines: CosineSampler | None = None
    preparation: dict[str, str | float] = {"preparation": "fjc"}
    if a.start_kuhn_length:
        sample_cosines, preparation = bond_cosine_sampler(
            a.angle_distribution or ANGLE_DISTRIBUTIONS[0], a.kappa
        )
    params |= preparation
    if a.dry_run:
        print(json.dumps(params, indent=2), flush=True)
        return

    _write_replica(a, box, rg, needed, sample_cosines, preparation)


if __name__ == "__main__":
    main()
