"""
Single home for the physical and storage conventions of polyequil.

Every module imports these names instead of restating them (AGENTS.md rule 3).

Conventions
-----------
- Units: Lennard-Jones reduced units (sigma, epsilon, tau, bead mass 1) unless
  a file or frame says ``units = "real"`` (LAMMPS real units: angstrom, fs,
  g/mol), which atomistic conversions write. ``UNIT_SYSTEMS`` names the
  length and time unit of each system; results are labelled from it.
- Boxes are orthorhombic, described by a lower corner ``lo`` and edge lengths.
- Positions are stored wrapped into ``[lo, lo + L)`` together with integer
  image flags; the unwrapped position is ``x + images * L``.
- Minimum image: ``d - L * floor(d / L + 1/2)``, so a separation of exactly
  ``+L/2`` maps to ``-L/2`` (heteromorph's tie rule).
- Time is in tau (fs in ``real`` units); ``t = 0`` is wherever the producing
  protocol put it, recorded in the ``time_origin`` file attribute.
- Topology indices are zero-based; chains are linear and their beads are
  contiguous and ordered along the backbone.

Sam Dawley
10/2026
"""

# ============================================================
# CONSTANTS
# ============================================================

SPATIAL_DIMENSION: int = 3
UNITS: str = "lj"
# unit system -> (length unit, time unit); "lj" is the default everywhere
UNIT_SYSTEMS: dict[str, tuple[str, str]] = {
    "lj": ("sigma", "tau"),
    "real": ("angstrom", "fs"),
}

SCHEMA: str = "polyequil-1"
READABLE_SCHEMAS: tuple[str, ...] = ("polyequil-1", "kg_template-1")

IMAGES_FROM_DUMP: str = "dump"
IMAGES_FROM_BONDS: str = "reconstructed_from_bonds"
IMAGES_SOURCES: tuple[str, ...] = (IMAGES_FROM_DUMP, IMAGES_FROM_BONDS)

POSITIONS_CONVENTION: str = "wrapped into [lo, hi); unwrapped = x + image * L"

FRAME_CHUNK_COMPRESSION: str = "gzip"
FRAME_CHUNK_COMPRESSION_LEVEL: int = 4

# ----- reciprocal space and structure factors -----
FOURIER_KERNEL: str = "exp(-i k.r)"
RECIPROCAL_VECTORS: str = (
    "k = 2 pi n / L, n integer; half-space (k and -k counted once)"
)
SHELLS: str = "modes grouped by exactly equal |k|; shell value = mean over its modes"
SHELL_RELATIVE_TOLERANCE: float = 1e-10
S_K_NORMALIZATION: str = "|sum_j exp(-i k.r_j)|^2 / N over monomers; k = 0 excluded"

# ----- array backends (WP6) -----
# CPU/GPU agreement, float64 on both. The bound is on the amplitudes, per unit
# of summed weight: the backends differ by about one ulp per phase table entry
# and in summation order, so the error grows with sum_j |w_j|, not with |A|.
# 1e-13 is about 50 times the coherent worst case at N = 5e4; proposed, not yet
# measured on a device (D-260). Intensities inherit it: with
# delta = GPU_ATOL_PER_TERM sum_j |w_j|, ||A|^2 - |A'|^2| <= 2 delta |A| +
# delta^2, so S(k) = |A|^2 / N (unit weights) moves by at most
# 2 eps sqrt(N S) + eps^2 N. Q / N_seg (entries of mean u u, |u_i u_j| <= 1)
# moves by at most GPU_ATOL_PER_TERM.
GPU_ATOL_PER_TERM: float = 1e-13
GPU_TOLERANCE: str = (
    f"float64 on host and device; amplitudes |dA_c(k)| <= {GPU_ATOL_PER_TERM:g} "
    f"sum_j |w_jc|; intensities |d|A|^2| <= 2 delta |A| + delta^2 with that "
    f"delta, so |dS(k)| <= 2 eps sqrt(N S) + eps^2 N; Q / N_seg within "
    f"{GPU_ATOL_PER_TERM:g}; eps = {GPU_ATOL_PER_TERM:g} (proposed, unmeasured "
    "on a device)"
)

# ----- orientation -----
SEGMENT_DEFINITION: str = (
    "unit vector from bead i to bead i + n_s of the same chain, for every such i "
    "(overlapping), located at the midpoint; the aligning field must use this set"
)
Q_BASIS: str = (
    "orthonormal traceless symmetric basis: (xx-yy)/sqrt2, (2zz-xx-yy)/sqrt6, "
    "sqrt2 xy, sqrt2 xz, sqrt2 yz; so Q:Q = sum_a q_a^2"
)
# One order tensor of unit segment vectors u, in two normalizations (DEFECTS.md
# D-342): q for the fluctuation side, the Saupe tensor for P2 about an axis.
# orientational_susceptibility/field.py runs inside LAMMPS without polyequil,
# so it applies ORDER_TENSOR_P2_SCALE as a literal 1.5 (mean_p2).
ORDER_TENSOR: str = (
    "q = <u u> - I/3 over the unit segments u (observables.order_tensor): "
    "traceless, q = Q / N_seg of Q_BASIS"
)
ORDER_TENSOR_SAUPE: str = (
    "S = <(3 u u - I) / 2> = ORDER_TENSOR_P2_SCALE q (build_melt.bond_order_tensor, "
    "bonds): n.S.n = <P2(u.n)>; eigenvalues (0, 0, 0) isotropic, (-1/2, -1/2, 1) "
    "aligned"
)
ORDER_TENSOR_P2_SCALE: float = 1.5
S_Q_PREFACTOR: float = 3.0 / 10.0
S_Q_NORMALIZATION: str = (
    "(3/10) sum_a |sum_s q_a(u_s) exp(-i k.r_s)|^2 / N_seg; equals "
    "<(sum_s P2(u_s.n))^2>/N_seg averaged over directions n; k = 0 included"
)
# design section 3, item 4: X_Q uses fluctuations about the ensemble mean <Q>
S_Q_CENTRED: str = (
    "(3/10) N_seg sum_jk (q_i - <q>)_jk^2 summed over replicas i and divided by "
    "M - 1, q = Q / N_seg per replica at one time slice, <q> its mean across "
    "the M replicas of that slice (unbiased); replica i contributes "
    "(3/10) N_seg M / (M - 1) |q_i - <q>|^2"
)

# ----- chain statistics -----
MSID_AVERAGE: str = (
    "mean over every same-chain bead pair (i, i + n), equal weight per pair"
)
# Metcalfe, Szukalo, and Webb, J. Chem. Theory Comput. 2026, 22, 441, Figs. 8-10 (axes)
MSID_NORMALIZATION: str = (
    "x = n l / l_K, y = <R^2(n)> / (n l l_K); l = contour length per bond, "
    "l_K = Kuhn length"
)
WLC_NORMALIZED_MSID: str = (
    "y = 1 - (1 - exp(-2x)) / (2x): worm-like chain with persistence length l_K / 2"
)

# ----- single-chain form factor (T3) -----
FORM_FACTOR_NORMALIZATION: str = (
    "P(q) = (1/N^2) sum_ij sin(q r_ij) / (q r_ij) over the N beads of one "
    "chain, unwrapped (the exact orientational average; sin(0)/0 = 1), so "
    "P(0) = 1 and N P(q) is the single-chain scattering per bead; the mean "
    "over chains with equal weight; chains of unequal length are refused; q "
    "is the wavenumber, the same quantity as the axis k of structure_factor, "
    "not the order tensor q"
)

# ----- chain shape and static end-to-end distance -----
GYRATION_TENSOR: str = (
    "S = (1/N) sum_i (r_i - r_cm)(r_i - r_cm)^T over the N beads of one chain, "
    "unwrapped, equal bead masses; eigenvalues lambda1 >= lambda2 >= lambda3 "
    ">= 0 (round-off below 0 clipped to 0), lambda1 + lambda2 + lambda3 = R_g^2"
)
# Theodorou and Suter, Macromolecules 1985, 18, 1206 (b and c); kappa^2 is the
# standard relative shape anisotropy (e.g. Arkin and Janke, J. Chem. Phys.
# 2013, 138, 054904). <kappa^2> per chain is about 0.39 for long ideal chains
# (Cannon, Aronovitz and Goldbart, J. Phys. I 1991, 1, 629), while
# 1 - 3 <I2> / <I1^2>, a ratio of chain averages, is 10/19 (Aronovitz and
# Nelson, J. Phys. (Paris) 1986, 47, 1445): the two are not interchangeable.
GYRATION_SHAPE: str = (
    "per chain from the eigenvalues of GYRATION_TENSOR: asphericity b = "
    "lambda1 - (lambda2 + lambda3) / 2, acylindricity c = lambda2 - lambda3, "
    "relative shape anisotropy kappa^2 = 1 - 3 (lambda1 lambda2 + lambda2 "
    "lambda3 + lambda3 lambda1) / (lambda1 + lambda2 + lambda3)^2 in [0, 1] "
    "(0 isotropic, 1/4 a regular planar ring, 1 a rod); each eigenvalue and "
    "measure is computed per chain, then averaged over the chains of the frame "
    "with equal weight, so <kappa^2> differs from kappa^2 of the averaged "
    "tensor <S> and from the ratio of averages 1 - 3 <I2> / <I1^2>"
)
# The order of the values of gyration_tensor_shape, on its axis "measure":
# the sorted eigenvalues, asphericity b, acylindricity c and kappa^2.
GYRATION_SHAPE_MEASURES: tuple[str, ...] = (
    "lambda1",
    "lambda2",
    "lambda3",
    "b",
    "c",
    "kappa2",
)
END_TO_END_VECTOR: str = (
    "R_ee = r_last - r_first of each chain, from unwrapped positions; chains "
    "need at least two beads"
)
END_TO_END_SQUARED: str = "|R_ee|^2 averaged over the chains of the frame, equal weight"
END_TO_END_DISTRIBUTION: str = (
    "probability density counts / (n_chains * bin width) of |R_ee| over equal "
    "bins [r_lo, r_hi) of [0, r_max); n_chains counts every chain of the frame, "
    "and chains with |R_ee| >= r_max are reported in n_outside, not dropped, so "
    "the density integrates to 1 - n_outside / n_chains over [0, r_max) and "
    "compares bin by bin with GAUSSIAN_END_TO_END"
)
GAUSSIAN_END_TO_END: str = (
    "P(R) = 4 pi R^2 (3 / (2 pi <R^2>))^(3/2) exp(-3 R^2 / (2 <R^2>)), the "
    "ideal (Gaussian) chain, a density in R normalized over [0, inf)"
)
END_TO_END_GYRATION_RATIO: str = (
    "<R_ee^2> / <R_g^2>, each averaged over the chains of one frame with equal "
    "weight (a ratio of averages, not the mean of per-chain ratios); "
    "6 N / (N + 1) for ideal Gaussian chains of N beads, tending to 6, and "
    "12 (N - 1) / (N + 1) for straight rods; the ratio of one frame's averages "
    "is biased by O(1/n_chains) (-0.75 % at 10 Gaussian chains of N = 16), so "
    "with few chains per frame divide the ensemble means of <R_ee^2> and "
    "<R_g^2> instead"
)

# ----- single-chain scattering: references, the vector form factor, Guinier -----
DEBYE_FUNCTION: str = (
    "P(x) = 2 (exp(-x) + x - 1) / x^2, x = q^2 R_g^2: the continuous Gaussian "
    "chain; P -> 1 - x/3 + x^2/12 as x -> 0 (summed as its series below x = 1)"
)
GAUSSIAN_CHAIN_FORM_FACTOR: str = (
    "P(q) = (1/N^2) [N + 2 sum_(k=1)^(N-1) (N - k) a^k], a = exp(-q^2 b^2 / 6), b "
    "the RMS bond length: the exact discrete Gaussian chain of N beads, as "
    "FORM_FACTOR_NORMALIZATION; tends to DEBYE_FUNCTION with R_g^2 = b^2 (N^2 - "
    "1) / (6N) as N -> inf at fixed q^2 R_g^2"
)
FORM_FACTOR_VECTOR: str = (
    "P(q) = (1/N^2) |sum_j exp(-i q.r_j)|^2 over the N beads of one chain, "
    "unwrapped, at each given wavevector q (any real vector, not restricted to "
    "the reciprocal lattice of the box: one chain, no periodic images); the "
    "mean over chains with equal weight; chains of unequal length are refused; "
    "P(0) = 1, P(q) = P(-q), 0 <= P <= 1; not orientationally averaged, and its "
    "average over the directions of q is FORM_FACTOR_NORMALIZATION"
)
GUINIER_Q_RG_MAX: float = 1.0  # the Guinier range q R_g <= 1
GUINIER_MIN_POINTS: int = 3  # fewest q > 0 in range: one parameter, two checks
# Smallest 1 - P(q) a Guinier point may have in any replica (D-390): P is
# computed to an absolute round-off of about 1e-16 (up to about 1e-13 when
# its pair sum runs over millions of terms), so above 1e-8 the error of
# ln P, and of that point's R_g^2, is below about 1e-5 relative; 1 - P = 1e-8
# is q R_g of about 2e-4, far below any useful Guinier grid.
GUINIER_MIN_DROP: float = 1e-8
GUINIER_FIT: str = (
    "R_g^2 = mean over the K used q of -3 ln P(q) / q^2 (least squares of ln P "
    "= -q^2 R_g^2 / 3 through the origin, P(0) = 1 exactly, weights 1 / q^4: "
    "the leading replica noise of ln P is q^2 dR_g^2 / 3), per replica, then "
    "mean and standard error std(ddof 1) / sqrt M across replicas; the used q "
    "are the smallest positive q, the largest set with q^2 R_g^2 <= "
    "GUINIER_Q_RG_MAX^2 at the fitted R_g^2 (shrunk from all q below the first "
    "where a replica has P <= 0), and at least GUINIER_MIN_POINTS of them or "
    "refused; GUINIER_Q_RG_MAX below sqrt(3), where P can first reach 0; a q "
    "where any replica has 1 - P < GUINIER_MIN_DROP is refused, as P is at "
    "round-off of 1 there; truncation bias per point -x (<r^4> / (10 <r^2>^2) - 1/6) + "
    "O(x^2), x = q^2 R_g^2, <> over all bead pairs: -x/12 for the Debye "
    "function (in [-x/12, 0] for x <= 1), -x Var(s) / (6 <s>^2) for Gaussian "
    "chains (s = <r_ij^2>, at most x/6, at N = 2), so the fit underestimates "
    "R_g^2 of Gaussian chains"
)

# ----- dynamics: mean-squared displacement and end-to-end autocorrelation -----
# A lag matches a pair of frames when their time difference is within this
# fraction of the window's largest |t| (times are step * dt in floating point).
# Not trajectory.TIME_TOLERANCE_IN_STEPS: a window carries no timestep.
LAG_RELATIVE_TOLERANCE: float = 1e-9
# Time differences of pairs of frames that lie within this fraction of the
# smallest frame spacing of each other are one lag (they differ by rounding of
# the times). A lag must select, within the tolerance above, exactly one such
# group and all of it; otherwise it is refused: the tolerance reaches another
# lag's pairs (D-156, D-233), or the times are rounded more coarsely than the
# tolerance, as after moving the origin of large times in floating point
# (D-236).
LAG_SAME_FRACTION: float = 1e-3
MSD_KINDS: dict[str, str] = {
    "g1": "<|r_i(t0 + t) - r_i(t0)|^2>, equal-weight mean over beads",
    "g2": (
        "<|(r_i - r_cm,c)(t0 + t) - (r_i - r_cm,c)(t0)|^2>, equal-weight mean "
        "over beads; r_cm,c the centre of mass of bead i's whole chain"
    ),
    "g3": (
        "<|r_cm,c(t0 + t) - r_cm,c(t0)|^2>, equal-weight mean over chains, "
        "whatever their length"
    ),
}
MSD: str = (
    "positions unwrapped with image flags dumped by the simulation, x + n L, in "
    "a box of the same lengths in every frame of the window (a box that changes "
    "adds n dL, which is not motion, so such windows are refused); the system's "
    "centre of mass (equal bead masses, all beads) subtracted per frame unless "
    "disabled, which scales g3 of C independent chains by (1 - 1/C) and g1 of n "
    "beads by (1 - 1/n); for g1 and g2 optionally only the inner beads of each "
    "chain, the middle block, one bead nearer the chain start when the block "
    "and the chain differ in parity; equal-weight mean over every pair of "
    "frames of one window that are t apart (to "
    f"{LAG_RELATIVE_TOLERANCE:g} of the largest |t|; all time origins, "
    "overlapping and correlated: an estimate, never an error bar, which comes "
    "from replicas)"
)
END_TO_END_AUTOCORRELATION: str = (
    "C_ee(t) = sum <R_c(t0 + t) . R_c(t0)> / sum <(|R_c(t0 + t)|^2 + "
    "|R_c(t0)|^2) / 2>, R_c = last minus first bead, unwrapped; both sums over "
    "chains and every pair of frames of one window that are t apart (to "
    f"{LAG_RELATIVE_TOLERANCE:g} of the largest |t|), so |C_ee| <= 1 and "
    "C_ee(0) = 1; a ratio per replica, with a negative bias of order "
    "1 / (chains x independent origins) that averaging over replicas does not "
    "remove, so not for one or a few chains"
)

# ----- relaxation times read from the dynamics, and the Rouse check (WP5) -----
CROSSING_INTERPOLATIONS: dict[str, str] = {
    "linear": "y linear in t between the two lags",
    "log-log": (
        "log y linear in log t, exact for a power law; both lags and both "
        "values (and the level) must be positive"
    ),
    "log-linear": (
        "log y linear in t, exact for one exponential; both values (and the "
        "level) must be positive"
    ),
}
CROSSING_TIME: str = (
    "per replica, the first lag at which the curve is at or past the level "
    "(rising: y >= level; falling: y <= level), interpolated between that lag "
    "and the one before it (CROSSING_INTERPOLATIONS), so it lies between those "
    "two lags; never extrapolated: a curve that does not reach the level within "
    "the lags gives the last lag as a lower bound (not_reached), and one at or "
    "past the level at the first lag gives that lag as an upper bound "
    "(before_first_lag); the estimate is the mean over replicas with standard "
    "error std(ddof 1) / sqrt M, given only when every replica crossed and "
    "M >= 2; it is the mean of the replicas' crossings, which differs from the "
    "crossing of the mean curve at second order in the replica noise; the "
    "interpolation error is the same in every replica, so it is not in the "
    "standard error: the bracketing lags bound it; on a noisy curve the first "
    "crossing is a first-passage time, early when replicas recross "
    "(crossing_count > 1), and more so the denser the lags"
)
END_TO_END_RELAXATION_LEVEL: float = 0.36787944117144233  # exp(-1)
CHAIN_RELAXATION_TIME: str = (
    "tau*: g3(tau*) = <R_g^2> (CROSSING_TIME, rising); g3 as msd returns it "
    "(MSD_KINDS, MSD) and <R_g^2> the same replica's mean over chains and over "
    "the frames of the same window; with the system's centre of mass subtracted "
    "g3 is (1 - 1/C) of the chains' own for C independent chains, so tau* is "
    "longer by about 1/(alpha C), alpha the local log-log slope of g3 (1/C "
    "when diffusive), not corrected; a Rouse chain of N beads has tau* = "
    "tau_R (N^2 - 1) sin^2(pi / 2N) / 3, which tends to (pi^2 / 12) tau_R"
)
END_TO_END_RELAXATION_TIME: str = (
    "tau_ee: C_ee(tau_ee) = exp(-1) (CROSSING_TIME, falling), C_ee of "
    "END_TO_END_AUTOCORRELATION, whose negative bias makes tau_ee slightly "
    "short; a Rouse chain has tau_ee = 0.8097 tau_R at N = 50 and 0.7902 tau_R "
    "for long chains (ROUSE_END_TO_END_AUTOCORRELATION)"
)
ROUSE_END_TO_END_AUTOCORRELATION: str = (
    "discrete Rouse chain of N beads with free ends: C_ee(t) = sum over odd "
    "p < N of cot^2(p pi / 2N) exp(-(t / tau_R) sin^2(p pi / 2N) / sin^2(pi / "
    "2N)), divided by N (N - 1) / 2 (the sum of the weights); tau_R is the "
    "longest relaxation time (mode 1), zeta b^2 / (12 k_B T sin^2(pi / 2N)), "
    "which tends to zeta N^2 b^2 / (3 pi^2 k_B T); for N -> infinity C_ee(t) = "
    "sum over odd p of (8 / (p^2 pi^2)) exp(-p^2 t / tau_R) (Doi and Edwards, "
    "The Theory of Polymer Dynamics, section 4.1)"
)
ROUSE_TIME_EXPONENT: float = 2.0  # tau ~ N^2 for unentangled chains
RELAXATION_TIME_SCALING: str = (
    "tau = A N^nu by weighted least squares of ln tau on ln N over K >= 2 chain "
    "lengths, weights (tau / se)^2 (first-order error of ln tau); se of nu = "
    "1 / sqrt(sum w (ln N - weighted mean)^2), propagated from the errors of "
    "the independent ensembles and not rescaled by chi2; chi2 = sum w "
    "residual^2 with K - 2 degrees of freedom (none for two lengths); z = (nu - "
    "expected) / se; for tau* expected is ROUSE_TIME_EXPONENT (the exact Rouse "
    "chain gives 2.002 between N = 20 and 50), for tau_ee the same fit of the "
    "exact discrete Rouse tau_ee at the given N (ROUSE_END_TO_END_EXPONENT), "
    "since tau_ee / tau_R itself falls with N; the Rouse values hold below the "
    "entanglement length only (about 3.4 above), and a real melt deviates there "
    "too when the monomer friction depends on N (chain ends); z is a normal "
    "score although each tau has M - 1 degrees of freedom, so with few replicas "
    "read it against a t quantile"
)
ROUSE_END_TO_END_EXPONENT: str = (
    "the exponent of RELAXATION_TIME_SCALING, with the same weights, for the "
    "exact tau_ee of a discrete Rouse chain at each N: the root of "
    "ROUSE_END_TO_END_AUTOCORRELATION = END_TO_END_RELAXATION_LEVEL in units "
    "of tau_R, times 1 / sin^2(pi / 2N); 1.9615 between N = 20 and 50, 1.9824 "
    "between 50 and 100, tending to 2"
)

BOND_ANGLES: dict[str, str] = {
    "bond": (
        "angle between consecutive bond vectors b1 = r_j - r_i, b2 = r_k - r_j of "
        "each angle (i, j, k) of the topology; 0 for a straight chain"
    ),
    "vertex": (
        "angle at the middle bead j between r_i - r_j and r_k - r_j, as LAMMPS "
        "measures it; pi for a straight chain, so cos = -cos of the bond angle"
    ),
}
BOND_ANGLE_DISTRIBUTION: str = (
    "probability density counts / (n_angles * bin width) over equal bins of cos "
    "on [-1, 1] or of the angle on [0, pi] (radians), cosines clipped to [-1, 1], "
    "each angle of the frame's topology counted once, from unwrapped positions"
)

# ----- density -----
DENSITY: str = (
    "number of beads (monomers) over the box volume; a profile along an axis "
    "counts the wrapped positions in equal slabs of [lo, lo + L) and divides by "
    "the slab volume V / n_bins"
)

# ----- block averaging (within one trajectory) -----
# The plateau rule was chosen by a sweep over AR(1) and fast + slow series
# (2^14 samples): it misses the plateau of about 1 % of series with >= 100
# effective samples, and accepts too small an error for at most ~6 % of series
# that hide a slow mode of 16-40 effective samples, which only replicas reveal.
BLOCK_PLATEAU_MIN_COUNT: int = 64  # fewest blocks at the plateau level
BLOCK_PLATEAU_LEVELS: int = 2  # deeper levels that must not rise past it
BLOCK_PLATEAU_TOLERANCE: float = 1.5  # in units of each deeper level's error
BLOCK_AVERAGE: str = (
    "Flyvbjerg-Petersen: level l has the last m_l 2^l samples in m_l = n >> l "
    "blocks of 2^l (an odd count drops its oldest block); se_l = std(block means, "
    "ddof 1) / sqrt(m_l), err_l = se_l / sqrt(2 (m_l - 1)); the plateau is the "
    f"first l with m_l >= {BLOCK_PLATEAU_MIN_COUNT} and se_(l+k) <= se_l + "
    f"{BLOCK_PLATEAU_TOLERANCE:g} err_(l+k) for k = 1..{BLOCK_PLATEAU_LEVELS}; "
    "the error is the largest se over levels l..l+"
    f"{BLOCK_PLATEAU_LEVELS} and the value the mean of the whole series"
)
# Replicas whose block errors disagree with the spread of their means at this
# level hide correlation longer than one trajectory shows.
REPLICA_SIGNIFICANCE: float = 0.01
REPLICA_CONSISTENCY: str = (
    "chi2 = sum_i (mean_i - mu)^2 / se_i^2 over M independent replicas, mu their "
    "inverse-variance weighted mean, against chi2(M - 1); consistent unless the "
    f"upper tail probability is below {REPLICA_SIGNIFICANCE:g}"
)

# ----- decorrelation times and power analysis (WP9) -----
# Sokal's self-consistent window factor c (Madras and Sokal, J. Stat. Phys. 50,
# 109 (1988)): 5 suits a decay close to exponential; an oscillating
# autocorrelation makes tau(W) swing beyond W, which the window-sensitivity
# check reports.
AUTOCORRELATION_WINDOW: float = 5.0
# A series shorter than this many (tau_int + AUTOCORRELATION_LENGTH_MARGIN
# s.e.) has no usable decorrelation time (Sokal's n >~ 1000 tau, relaxed for
# the replica average; the margin removes the selection of a low tau_hat at
# the boundary). Measured on AR(1), M = 8-16: nothing passes at tau >= n / 8,
# 80-94 % pass at n = 33 tau with 93 % coverage, all pass from n = 50 tau.
AUTOCORRELATION_MIN_LENGTH: float = 20.0
AUTOCORRELATION_LENGTH_MARGIN: float = 2.0
# Below this many replicas pooled centring does not prevent the false decay of
# a run shorter than tau (D-115), so a block plateau in some replica is also
# required; it needs n of roughly 64 x a few tau_int, and more near n = 2^k - 1
# than at n = 2^k (the scan's levels), so it is strict: 100-400 tau_int.
AUTOCORRELATION_PLATEAU_REPLICAS: int = 8
AUTOCORRELATION_TIME: str = (
    "tau_int = spacing (1/2 + sum_{j=1}^{W} rho_j), so white noise has "
    "spacing / 2 and the statistical inefficiency is g = 2 tau_int / spacing; "
    "rho_j = C_j / C_0, C_j = (1/M) sum_i (1/(n - j)) sum_t (x_it - mu)(x_i,t+j - "
    "mu) over M replicas centred on the pooled mean mu; W the smallest lag with "
    f"W >= {AUTOCORRELATION_WINDOW:g} tau_int / spacing (Sokal), at most n // 2; "
    "error se by the delete-one-replica jackknife at fixed W, M - 1 degrees of "
    "freedom (one replica: Madras-Sokal |tau| sqrt(2 (2W + 1) / n), "
    "conservative); refused (window_open, too_short, no_plateau) when no W <= "
    f"n // 2 closes the window, when n spacing < {AUTOCORRELATION_MIN_LENGTH:g} "
    f"(tau_int + {AUTOCORRELATION_LENGTH_MARGIN:g} se), or, for M < "
    f"{AUTOCORRELATION_PLATEAU_REPLICAS}, when no replica's BLOCK_AVERAGE scan "
    "finds a plateau; reported unresolved (window_sensitive) when max |tau(W') - "
    "tau(W)| over W' in [W, 2W] exceeds DETECTION_Z se (an oscillating rho: "
    "both tau and the block value overestimate), and (below_spacing) when "
    "tau_int < spacing, which is the only statement then supported; drift_z is "
    "the paired t of second- minus first-half means; the block value is "
    "consistent when within the DETECTION_Z t_(M-1) quantile of the combined se"
)
DETECTION_POWER: float = 0.5  # the threshold sense of lambda*; 0.8 for planning
POWER_ANALYSIS: str = (
    "paired test of M parents at DETECTION_Z: t_c = t_(M-1)^-1(1 - alpha / 2), "
    "alpha = erfc(z / sqrt 2); power = P(|T'_(M-1)(nu)| > t_c), nu = delta sqrt(M) "
    "/ sigma_d (noncentral t); the detectable effect is the delta with the given "
    f"power (default {DETECTION_POWER:g})"
)
WINDOW_VARIANCE: str = (
    "window means of an exponentially correlated (Ornstein-Uhlenbeck) "
    "observable, rho(t) = exp(-t / tau), sampled at the frame times t_i of the "
    "window (n frames): var = (sigma^2 / n^2) sum_ij exp(-|t_i - t_j| / tau); two "
    "branches of one parent frame at t = 0 have sigma_d^2 = (2 sigma^2 / n^2) "
    "sum_ij exp(-|t_i - t_j| / tau)(1 - exp(-2 min(t_i, t_j) / tau)); tau is the "
    "exponential time of the measured tau_int on its sampling spacing dt, tau = "
    "dt / (2 atanh(dt / (2 tau_int))); exact for one mode, approximate for "
    "several (R_g^2, the MSID, the order tensor): in a window much shorter "
    "than tau_int the single-tau sigma_d is too small when a fast mode with "
    "part of the variance decorrelates within the window (the branches part "
    "sooner), and in a window comparable with tau_int it is too large (the "
    "fast modes average out), so the power it implies is approximate in either "
    "direction; long after the branch in a window much longer than every mode "
    "it is close; a measured sigma_d (the zero1 - zero0 control) has no such "
    "bias"
)
POWER_ANALYSIS_SPREAD: str = (
    "sigma, the single-frame standard deviation of a diagnostic: the root of "
    "the mean over frames of its across-replica variance (ddof = 1); frames of "
    "one replica are never pooled as independent"
)
POWER_ANALYSIS_MEASURED: str = (
    "measured sigma_d = (paired standard error of the zero1 - zero0 control "
    "in a window) sqrt(M) for M parents, the centred S_Q(0) error first divided "
    "by its S_Q_CENTRED_PAIRED factor at the detection's M; a table at M' "
    "multiplies sigma_d of the centred S_Q(0) by sqrt((M' - 1) / (M' - 2)) and "
    "is null below M' = 3"
)
POWER_ANALYSIS_WINDOW: str = (
    "required window: the fewest frames n, spaced as the production's last "
    "frames and long after the branch (no shared noise, sigma_d^2 = 2 var), "
    "whose paired test of M parents detects the effect; reported as (n - 1) "
    "spacing"
)
POWER_ANALYSIS_PARENTS: str = (
    "chain-scale diagnostics (R_g^2, the MSID at N - 1, q_aa, the centred "
    "S_Q(0)) from the parent productions of the set (D-165): the frames of each "
    "production in the window [t_eq, t1] the user records, which must be "
    "uniformly spaced (the slow part of the two-rate grid; a window holding "
    "frames of both rates is refused, never subsampled); tau_int, sigma and "
    "the model then come from that series, the continuation's own tau_int "
    "being kept for comparison"
)
# |drift_z| (second- minus first-half mean of a diagnostic's series, in
# standard errors across replicas) at or above which power.json warns that the
# series may not be stationary. The ordinary two-sided 5 % level for many
# replicas, not the critical value at DETECTION_Z (3.59 at M = 16): t_eq is
# the user's choice, and a transient left in the window must be flagged
# (D-251; R_g^2 of the N = 50, k_theta = 1.5 set at t_eq = 4000 tau has 2.75).
POWER_ANALYSIS_DRIFT_Z: float = 2.0

# ----- pair correlation -----
PAIR_CORRELATION_NORMALIZATION: str = (
    "g(r) = 2 n(r) V / (N (N - 1) v_shell): n(r) unordered pairs of distinct "
    "monomers (same-chain and bonded pairs included) at minimum-image distance in "
    "[r_lo, r_hi), v_shell = (4 pi / 3)(r_hi^3 - r_lo^3), V and N of the frame"
)

# ----- small-k extrapolation -----
SMALL_K_FORM: str = "S(k) = S0 + a k^2, weighted least squares over 0 < k <= k_fit"
SMALL_K_WEIGHTS: str = "shell mode counts (geometry only, so the fit is linear in S)"
SMALL_K_SCAN: str = (
    "S0 and a by SMALL_K_FORM for each of several k_fit, from one evaluation of "
    "the shells at the largest; k_fit strictly increasing, each adding at least "
    "one shell; each row equals the fit at that k_fit alone"
)
SMALL_K_SENSITIVITY: str = (
    "shift(k_fit) = mean over replicas of S0_i(k_fit) - S0_i(k_ref), with the "
    "paired standard error std(ddof 1) / sqrt M of those differences "
    "(PAIRED_ESTIMATE: the fits of one replica share its shells); k_ref the "
    "smallest k_fit unless another is named, the fit least biased by terms "
    "beyond k^2; significant where |shift| exceeds the two-sided t_(M-1) "
    "quantile at DETECTION_Z (POWER_ANALYSIS) times that error; spread = max - "
    "min over k_fit of the mean S0, descriptive only: a range over correlated "
    "fits grows with noise and has no error bar; the shift with its error is "
    "the reported sensitivity, and an unflagged k_fit is not shown to be "
    "unbiased: the smallest detectable shift is the quantile times the paired "
    "error, to compare with the error of S0; the shift is relative to k_ref, "
    "not to the true S0; one test per k_fit and time slice, not corrected for "
    "the (K - 1) T comparisons, and the shifts share k_ref, so they are "
    "positively correlated and equal signs are expected by chance"
)

# ----- equilibrium indices (k_B = 1, LJ units) -----
DENSITY_INDEX: str = "X_rho = S0 / (rho T kappa_T) - 1"
ORIENTATIONAL_INDEX: str = "X_Q = S_Q(0) / (T chi) - 1"
INDEX_ERROR_PROPAGATION: str = (
    "first order, independent errors in numerator and response"
)

# ----- detection of preparation artifacts (docs/design.md section 2) -----
DETECTION_Z: float = 3.0  # normal standard errors; sets alpha = erfc(z / sqrt 2)
DETECTION_SCORE: str = (
    "t = |d(lambda) - d_ref| / sqrt(se^2 + se_ref^2); detected when t exceeds the "
    "two-sided Student t quantile at alpha with Welch-Satterthwaite degrees of "
    "freedom from the replica counts; valid as an unpaired test only when the "
    "two estimates share no error (independent replicas, no common response)"
)
DETECTION_PAIRED_SCORE: str = (
    "branches of the same M parents are scored by DETECTION_SCORE applied to "
    "PAIRED_ESTIMATE against the first lambda = 0 branch, with an exact zero "
    "reference and M replicas on both sides: the paired t with M - 1 degrees of "
    "freedom; the second lambda = 0 branch is scored the same way, as the "
    "control; a factor or offset shared by every branch of a parent (e.g. one "
    "measured kappa_T or chi) cancels"
)
DETECTION_THRESHOLD: str = (
    "lambda* = smallest tested lambda > 0 from which every larger tested lambda "
    "is detected; inf if the largest is not detected; NaN where the lambda = 0 "
    "control is detected (a false positive)"
)

# ----- artifact operators (docs/design.md section 4; WP8) -----
ALIGNMENT_OPERATOR: str = (
    "lambda = Hencky strain along one axis; F = exp(lambda) along it and "
    "exp(-lambda / 2) across, det F = 1 (melts.cell.affine); frame 'cell' maps "
    "every unwrapped position about the box corner, x -> lo + F (x - lo), and "
    "the box lengths L -> F L"
)
STIFFNESS_OPERATOR: str = (
    "lambda = ln of the change in C_inf, with C_inf estimated as (1 + c) / (1 - c), "
    "c = <cos theta> over every bond angle of the cell (theta = 0 straight); "
    "every angle is mapped by tan(theta' / 2) = s tan(theta / 2), with one s for "
    "the cell; bond lengths and torsions kept; each chain rebuilt whole and "
    "fitted rigidly onto where it was (least squares, Kabsch)"
)
ARTIFACT_CONTROL: str = (
    "every amplitude branches from the same parent frames, one per independent "
    "replica; every branch draws its own velocity and Langevin seeds, the two "
    "lambda = 0 branches included, so these are independent from the branch "
    "point; the first (zero0) is the reference every level is paired against "
    "(per-parent differences, PAIRED_ESTIMATE), the second (zero1) the "
    "false-positive control; t = 0 is the end of the relaxation, dumped (the "
    "retained amplitude is measured on it) and excluded from scoring"
)
# The relaxation of every branch (polyequil-artifacts, relax.in), [PILOT]
# 12/2026 on the Kremer-Grest melts of N = 50, k_theta = 0 and 1.5, 100
# chains, 8 parents (4 of each), every branch then 100 tau of production.
# The cap is a speed, sigma / tau (fix nve/limit takes speed x dt per step),
# so that it does not change with the timestep. A cap below the thermal rms
# speed (sqrt(3 T) = 1.73 at T = 1) quenches every branch, lambda = 0
# included: 1 sigma / tau took T to 0.17 in the capped stage, back to 1 some
# 8 tau into the free stage; 2 sigma / tau to 0.47; 3 sigma / tau to 0.79.
# 2 sigma / tau is the least-quenching cap that kept the free stage and the
# production free of FENE warnings at align 0.2 and stiffen 0.1 to 0.2 (peak
# T 1.25): at 3 sigma / tau stiffen heated the melt to T = 2.2 to 2.6 and
# left a production warning at 0.125, 0.175 and 0.2, and at 1 sigma / tau
# stiffen 0.2 left one too.
ARTIFACT_CAP_SPEED: float = 2.0  # sigma / tau
ARTIFACT_CAPPED_TIME: float = 2.0  # tau
ARTIFACT_FREE_TIME: float = 18.0  # tau
ARTIFACT_RELAXATION: str = (
    "fresh velocities at the production's temperature, then capped steps of "
    "fix nve/limit (no bead moving faster than the cap speed: speed x dt per "
    "step) and free steps of fix nve, both under the production's Langevin "
    "thermostat, force field and timestep; FENE warnings allowed in the capped "
    "stage only; a cap below the thermal rms speed quenches the melt (the lowest "
    f"temperature is recorded); defaults {ARTIFACT_CAPPED_TIME:g} tau capped at "
    f"{ARTIFACT_CAP_SPEED:g} sigma / tau and {ARTIFACT_FREE_TIME:g} tau free"
)
# The longest bond a relaxed branch may hold at t = 0 and at the end of its
# production, sigma, for the FENE models (R0 = 1.5, warning beyond 0.95 R0 =
# 1.425). [PILOT] In 15 251 frames of the 151 pilot runs above without a
# locked bond (lambda = 0, align 0.2, stiffen up to 0.1), at caps of 1 to 3
# sigma / tau, the longest bond never passed 1.235 (1.18 at t = 0 and at the
# end); stiffen 0.125 to 0.2 locked 2 to 9 bonds at 1.32 to 1.38 at t = 0 in
# 1 to 3 of the 8 parents at every cap, never below 1.313 in any frame
# through the production, which no FENE warning sees.
ARTIFACT_BOND_BOUND: float = 1.25
# The relaxation of each zero0 branch is compared with its parent's
# production: the mean T and P over the last END_WINDOW of the free stage
# against the production's means, in standard deviations of the
# production's own means over windows of that length; beyond ARTIFACT_END_Z
# the run is reported (not refused). [PILOT] The 24 lambda = 0 runs of the
# pilot stayed within 2.2 of them, every branch within 2.4.
ARTIFACT_END_Z: float = 4.0
ARTIFACT_END_CHECK: str = (
    "zero0's mean temperature and pressure over the last window of its free "
    "stage minus the parent production's means, divided by the standard "
    "deviation (ddof = 1) of the production's means over consecutive windows "
    "of the same length; reported beyond ARTIFACT_END_Z"
)
# Amplitudes polyequil-artifacts runs by default, per operator. [PILOT] align:
# doubling up to 0.2, which left no FENE warning at any cap and keeps 0.18 to
# 0.19 on the chain scale at t = 0 (0.04 and 0.10 on the bond scale at
# k_theta = 0 and 1.5); align is refused above about 0.27 on these frames (the
# FENE limit). stiffen: the levels clean of locked bonds (ARTIFACT_BOND_BOUND)
# at the default relaxation; above 0.1 every level tried (0.125 to 0.2) locked
# bonds in some parent. These keep little: lambda_eff at t = 0 is within 0.02
# of 0 on the angle scale and at most 0.05 on the chain scale, so lambda*
# of stiffen is likely to be "undetected"; 0.3 and 0.4 also left FENE
# warnings 60 to 80 tau into the production (an earlier pilot).
ARTIFACT_DEFAULT_AMPLITUDES: dict[str, tuple[float, ...]] = {
    "align": (0.025, 0.05, 0.1, 0.2),
    "stiffen": (0.025, 0.05, 0.075, 0.1),
}
RETAINED_AMPLITUDE: str = (
    "lambda_eff, in units of the nominal lambda, from a per-parent difference "
    "against the zero0 branch of the same parent, mean and standard error over "
    "parents (PAIRED_ESTIMATE); align, chain: (1/3) ln(<R_a^2> / <R_perp^2>) of "
    "the end-to-end vectors, R_perp^2 per transverse component; align, bond: "
    "lambda <P2(u.e_a)> / isotropic_bond_order(lambda) of the bonds; stiffen, "
    "angle: ln((1 + c) / (1 - c)), c the mean bond-angle cosine; stiffen, chain: "
    "ln <R^2(N - 1)>; exact for the operator's own output on chain (align) and "
    "angle (stiffen)"
)

PAIRED_ESTIMATE: str = (
    "mean and standard error (ddof = 1, / sqrt M) over parents i of "
    "d_i(lambda) - d_i(0), replica i of both branches from parent i, one value "
    "per parent; a Student t with M - 1 degrees of freedom"
)

# ----- analysis of the branched artifact runs (WP8, analysis.analyse) -----
# [PILOT] Bonds n of the short-n MSID scored beside n = N - 1: our choice, a
# separation local enough to answer within the relaxation.
ARTIFACT_SHORT_SEPARATION: int = 2
# The centred S_Q(0) contribution of parent i, (3/10) N_seg M/(M-1)|q_i - <q>|^2,
# depends on every parent through <q>. Per-parent paired differences of two
# branches are then correlated pairwise by 1/(M-1)^2, which leaves the sample
# variance low and the variance of the mean high: their ratio (1 + (M-1) rho) /
# (1 - rho) is (M - 1) / (M - 2). At M = 2 the two differences are equal and
# their spread is zero (DEFECTS.md D-085, D-086).
S_Q_CENTRED_MIN_PARENTS: int = 3
S_Q_CENTRED_PAIRED: str = (
    "PAIRED_ESTIMATE of the window-mean per-parent centred S_Q(0) contributions "
    "(S_Q_CENTRED), its standard error multiplied by sqrt((M - 1) / (M - 2)) "
    "because the contributions share <q>; not scored below M = 3"
)
# The same factor corrects the absolute standard error: the spread of the M
# contributions understates the error of their mean by sqrt((M - 2) / (M - 1))
# (DEFECTS.md D-341). Applied once per path: by
# indices.centred_orientational_fluctuation for an absolute X_Q, and by the
# paired scoring (S_Q_CENTRED_PAIRED), which uses the contributions alone.
S_Q_CENTRED_ERROR: str = (
    "standard error of the mean of the M centred contributions (S_Q_CENTRED): "
    "their sample standard deviation / sqrt(M), times sqrt((M - 1) / (M - 2)), "
    "exact in variance for Gaussian q; "
    f"undefined below M = {S_Q_CENTRED_MIN_PARENTS}"
)
AXIAL_ORDER: str = (
    "q_aa = <(u.e_a)^2> - 1/3 = (2/3) <P2(u.e_a)> of the order tensor q = Q / "
    "N_seg (order_tensor, segment_bonds), a the align axis of the manifest; per "
    "parent, the mean over a window's frames; signed and first order in the "
    "align lambda; scored for align only (stiffen has no axis)"
)
# The jackknife variance of a symmetric statistic is high in expectation
# (Efron and Stein, Ann. Stat. 9, 586, 1981): by about 4 % at M = 4 when <q> is
# resolved, up to a factor 3 to 4 when <q> = 0 at M = 3 or 4 (our simulation),
# so the error bar is conservative. Reported, never scored.
MEAN_ORDER_SQUARED: str = (
    "|<q>|^2 estimated by |q_bar|^2 - tr Cov(q) / M of the window-mean q of M "
    "parents (Cov with M - 1), equal to sum_{i != j} q_i:q_j / (M (M - 1)), "
    "unbiased; standard error by the jackknife over parents (leave one out, "
    "variance (M - 1) / M sum_i (D_(i) - D_mean)^2), from M = 3; conservative"
)
# [PILOT] The vector rule and g(r) in the branched-run analysis are a
# prototype (P11-C): the max-|t| score, a family-wise level equal to the
# scalar alpha, Bonferroni as the default (sign-flip reported beside it from
# M = sign_flip_min_parents(alpha) to SIGN_FLIP_MAX_PARENTS), "any bin
# detected" for lambda*, every monomer pair in g(r), and the bin mask below
# are defaults awaiting a science decision, not settled choices. On synthetic
# data sign-flip gains power over Bonferroni only when many bins move
# together (0.71 against 0.47 at M = 16, B = 30, every bin shifted by one sd
# with bins correlated at 0.9); for a change in one bin the two agree. Below
# about M = 10 the Bonferroni critical |t| of g(r) is large (25.7 on the
# M = 4 pilot set at B = 21, against 9.2 for a scalar), so an "undetected"
# g(r) there cannot test H1; detection.json reports the smallest detectable
# per-bin difference to show it.
# [PILOT] Mean pairs per frame of zero0 below which a bin of g(r) is not
# scored: the excluded-volume core holds none (a t is undefined), and bins
# of a handful of pairs are far from Gaussian. The mask is taken from zero0,
# so it cannot depend on a level's effect; zero0's own noise enters every
# difference, which biases the t of a bin right at the threshold but left the
# family-wise rate unchanged in simulation. The count uses the first parent's
# box: the sets share one box, which the operators keep.
ARTIFACT_G_R_MIN_PAIRS: float = 100.0
VECTOR_RULES: tuple[str, ...] = ("bonferroni", "sign_flip")
VECTOR_RULE: str = "bonferroni"
# Exact sign-flip enumeration costs 2^(M - 1) patterns; above this many
# parents a Monte Carlo sample of flips would be needed, which this prototype
# does not build.
SIGN_FLIP_MAX_PARENTS: int = 20
DETECTION_VECTOR_SCORE: str = (
    "a vector diagnostic of B bins is scored by T = max_b |t_b|, t_b the paired t "
    "of PAIRED_ESTIMATE in bin b, and detected at the family-wise level alpha = "
    "erfc(z / sqrt 2): bonferroni compares T with the two-sided Student t "
    "quantile at alpha / B with M - 1 degrees of freedom (valid for any "
    "dependence between bins, conservative when they are correlated); sign_flip "
    "compares T with its distribution over the n = 2^(M - 1) sign patterns of "
    "whole parents, ties with T counted as reaching it (exact for any "
    "dependence; it attains the level floor(alpha n) / n <= alpha, reported; "
    f"needs n >= 1 / alpha and M <= {SIGN_FLIP_MAX_PARENTS}); lambda* as "
    "DETECTION_THRESHOLD, a level counting as detected when any bin is; "
    "provisional"
)
ARTIFACT_G_R: str = (
    "g(r) of PAIR_CORRELATION_NORMALIZATION (every pair of distinct monomers, "
    "bonded pairs included), averaged over a window's frames within each parent; "
    "scored by DETECTION_VECTOR_SCORE over the bins whose mean pair count per "
    f"frame in zero0 is at least {ARTIFACT_G_R_MIN_PAIRS:g}; below about M = 10 "
    "parents too insensitive to test H1; provisional"
)

# ----- responses measured on finished productions -----
# A response run has the thermostat of the production it branches from. The
# kinetic temperature averaged over all runs of a set may differ from the
# thermostat's by this fraction before the command says so
# (polyequil._run.temperature_offset); the result is reported either way. Our
# choice: single runs of 800 beads over 80 tau scatter by 0.5 % (measured on
# a Kremer-Grest set), so the mean of a set is far inside it unless the
# thermostat is not the production's.
RESPONSE_TEMPERATURE_TOLERANCE: float = 0.02

# ----- isothermal compressibility as a response (k_B = 1, LJ units) -----
KAPPA_T_RESPONSE: str = (
    "kappa_T = 1 / K, K = dP/dln(rho) at rho0: slope at 0 of a quadratic fitted, "
    "with equal weights, to the mean NVT pressures against ln(rho / rho0), at "
    "densities reached by an affine rescaling of one configuration, at the "
    "production's temperature"
)
KAPPA_T_POOLING: str = (
    "mean and standard error across independent parents; a parent's values at "
    "several ages are averaged before pooling"
)
# Glassy and late-window kappa_T below T_g (docs/design.md section 3, item 3).
# [PILOT] marks a default chosen on one pilot and still to be re-piloted.
# The early window, tau after the density step [PILOT]: from the Kremer-Grest
# pilot at T = 1 (the overshoot after the affine step was gone within 10 tau;
# 50 tau is the default discard); to be re-piloted near and below T_g for
# each model.
KAPPA_T_GLASSY_START: float = 10.0
KAPPA_T_GLASSY_STOP: float = 50.0
KAPPA_T_GLASSY: str = (
    "glassy kappa_T: KAPPA_T_RESPONSE over the mean pressures in the early "
    "window [T0, T1) tau after the density step (glassy.window_tau; default "
    "KAPPA_T_GLASSY_START to KAPPA_T_GLASSY_STOP, a [PILOT] default), the "
    "response at fixed structure; late-window kappa_T: the same over t >= discard"
)
KAPPA_T_RELAXATION_TEST: str = (
    "relaxation between the windows: a paired t over parents (M - 1 degrees of "
    "freedom, at the level of the age test) of the late minus the glassy "
    "modulus, and one of the second minus the first half of the late window; "
    "no_relaxation_detected if neither is significant, which is not evidence "
    "of relaxation (a glass on its plateau reads the same), with the relative "
    "difference the test could detect; not_tested below MIN_VERDICT_PARENTS "
    "parents [PILOT] or when the windows overlap; a relaxation slower than the "
    "run is not detected"
)
KAPPA_T_FLUCTUATION: str = (
    "cross-check only: kappa_T = <dV^2> / (T <V>) from a constant-pressure run "
    "(fix nph, Nose-Hoover/MTK, with the production's Langevin thermostat) at "
    "the mean pressure of the same parent's unstrained response run at the "
    "last age; <dV^2> = mean squared deviation plus the squared block standard "
    "error of the mean volume (the finite-run bias), with a block standard "
    "error of kappa_T from block means of (V - <V>)^2; NPT defaults are [PILOT]"
)
KAPPA_T_FLUCTUATION_CHECK: str = (
    "the NPT kappa_T against the response at the same age: mean and standard "
    "error over parents, a paired t over parents, the ratio with its standard "
    "error and the relative difference the test could detect; inconclusive "
    "below MIN_VERDICT_PARENTS parents; never changes a reported kappa_T"
)

# ----- virial equation of state of the dilute WCA fluid (test T9) -----
# Prototype (WP7, T9): the definitions are exact; the state point, run
# lengths and acceptance of T9 are provisional defaults (tests/test_virial.py,
# docs/design.md section 7.1).
VIRIAL_EOS: str = (
    "P = rho T Z, Z = 1 + B2 rho + B3 rho^2 + B4 rho^3, k_B = 1; "
    "B2 = -2 pi int f r^2 dr, "
    "B3 = -(8 pi^2 / 3) int int int f(r) f(s) f(t) r s t dr ds dt over triangles "
    "|r - s| <= t <= r + s, f = exp(-u / T) - 1 the Mayer function, B4 of the "
    "WCA fluid a Monte Carlo constant at T = 1; hence rho T kappa_T = S(0) = "
    "1 / (1 + 2 B2 rho + 3 B3 rho^2 + 4 B4 rho^3); truncated after B4"
)
WCA_FLUID: str = (
    "u(r) = 4 (r^-12 - r^-6) + 1 for r < 2^(1/6), 0 beyond (epsilon = sigma = 1): "
    "the non-bonded interaction of the Kremer-Grest model"
)
# LAMMPS's thermo pressure counts the kinetic energy of 3N - 3 degrees of
# freedom (the centre of mass is fixed by velocity ... mom yes and fix
# langevin ... zero yes), so its ideal part is rho T (1 - 1 / N): 0.09 % of
# P for N = 1000, five standard errors of T9's pooled pressure residual.
# Every run's pressure is compared through it (virial.lammps_pressure), so
# the bulk modulus of the residuals carries it too (rho T / N, 0.08 % of K);
# S(0) is measured at k > 0 and is left alone.
VIRIAL_CHECK_PRESSURE: str = (
    "the logged pressure of N atoms is compared with the virial P minus "
    "rho T / N, the kinetic term of the 3 of 3N degrees of freedom that "
    "LAMMPS leaves out (3N - 3 counted), at the run's logged mean temperature"
)

# ----- orientational susceptibility as a response (k_B = 1, LJ units) -----
ALIGNING_FIELD: str = (
    "U = -h sum_s P2(u_s.n) over the segments of SEGMENT_DEFINITION, of n_s bonds "
    "(n_s = 1 unless stated), each taken by minimum image; "
    "chi = d<p>/dh at h = 0, p = sum_s P2(u_s.n) / N_seg, at the production's "
    "temperature"
)
# The response depends on the field through a = h / T (for independent
# segments <P2> = a/5 + a^2/35 - ...), so the strengths are chosen as h / T:
# the defaults keep the bias of the quadratic fit, about a^2/35, at 0.1 %
# whatever the temperature, and no strength may exceed the cap, far beyond
# any linear response. h itself is in epsilon.
CHI_DEFAULT_FIELD_OVER_T: tuple[float, ...] = (0.05, 0.1, 0.2)
CHI_MAX_FIELD_OVER_T: float = 1.0
# A field strength is kept to this many significant digits, so that a
# default (a ratio times the temperature, 0.05 x 0.7 = 0.034999999999999996)
# equals the same strength typed or read back (0.035) (DEFECTS.md D-054).
CHI_STRENGTH_DIGITS: int = 12
CHI_FIELD_STRENGTHS: str = (
    "default field strengths h = ("
    + ", ".join(f"{ratio:g}" for ratio in CHI_DEFAULT_FIELD_OVER_T)
    + ") T, each with both signs, and h = 0; a strength is at most "
    f"{CHI_MAX_FIELD_OVER_T:g} T (h in epsilon, T the production's temperature, "
    f"k_B = 1), kept to {CHI_STRENGTH_DIGITS} significant digits"
)
CHI_RESPONSE: str = (
    "slope at h = 0 of p0 + chi h + c2 h^2 fitted, with equal weights, to one "
    "replica's time-averaged p at fields of both signs, the runs being at the "
    "production's temperature; mean and standard error across the independent "
    "replicas of one field direction"
)
# In a cubic periodic box the five components of Q fall into two classes that
# need not be equal at finite size: a field along a box axis probes the two
# axis components of Q_BASIS, one along a body diagonal the three off-diagonal
# ones. S_Q(0) averages all five, hence the weights.
CHI_DIRECTIONS: dict[str, tuple[int, int, int]] = {
    "axis": (0, 0, 1),
    "diagonal": (1, 1, 1),
}
CHI_WEIGHTS: dict[str, float] = {"axis": 2.0 / 5.0, "diagonal": 3.0 / 5.0}
CHI_COMBINATION: str = (
    "chi = (2 chi_axis + 3 chi_diagonal) / 5, the response that S_Q(0) = T chi "
    "holds for in a cubic periodic box; errors of the two added in quadrature"
)

# ----- chi(N) extrapolated from the chain lengths (prototype; WP7) -----
# For entangled melts chi cannot be measured by response (docs/design.md
# section 3, item 8), so it is extrapolated from the brute-force chain
# lengths (polyequil.orientational_susceptibility.chain_length). Provisional
# defaults, not settled. chi is static, so smooth in N through N_e; it is
# normalised per segment, and for intra-chain correlations shorter than the
# chain the end correction is exactly of order 1/M, M = N - n_s segments per
# chain (n_s bonds per segment), so the forms are written in M. Each form is
# chi_inf plus one term a_p M^(-p) per power p; 1/sqrt(N) is the melt's
# long-range bond correlation (Wittmer et al.), kept as an alternative, not a
# claim. The level is that of the replica and age checks, and is nominal only
# for exact input errors: with errors from two parents per direction it is
# reached 6 to 10 times as often (hence the parent floor and pooled weights).
CHI_EXTRAPOLATION_FORMS: dict[str, tuple[float, ...]] = {
    "1/N": (1.0,),
    "1/N + 1/N^2": (1.0, 2.0),
    "1/sqrt(N)": (0.5,),
    "constant": (),
}
CHI_EXTRAPOLATION_DEFAULT_FORM: str = "1/N"
CHI_EXTRAPOLATION_SIGNIFICANCE: float = 0.01
# An alternative form that the data do not reject (dof > 0, p at least the
# level) and that differs from the chosen one by more than this many of its
# errors makes the result form-limited: the data cannot tell the forms apart.
CHI_EXTRAPOLATION_FORM_ERRORS: float = 2.0
# Weights: "inverse-variance" (1 / se^2 of each set) or "pooled" (one
# relative error for the series, the rms of the sets', sigma_k = r chi_k).
CHI_EXTRAPOLATION_WEIGHTS: tuple[str, ...] = ("inverse-variance", "pooled")
CHI_EXTRAPOLATION_DEFAULT_WEIGHTS: str = "inverse-variance"
# Fewer parents than this per field direction in a set: its error is itself
# too noisy for the weights and the level (about where the level is met).
CHI_EXTRAPOLATION_MIN_PARENTS: int = 8
# A set's own check (plateau, isotropy, nonlinearity) beyond this z warns.
CHI_EXTRAPOLATION_CHECK_Z: float = 3.0
CHI_CHAIN_LENGTH: str = (
    "provisional: chi(N) = chi_inf + a / M by default, M = N - n_s segments per "
    "chain (N beads, n_s bonds per segment), fitted by weighted least squares "
    "over run sets of one model, temperature, stiffness, segment length and "
    "(Kremer-Grest) density; weights 1 / se^2 (or one pooled relative error); "
    "errors from the input errors, multiplied by max(1, sqrt(chi2 / dof)); "
    "chi2 probability below "
    f"{CHI_EXTRAPOLATION_SIGNIFICANCE:g} (nominal for exact input errors) is "
    "inconsistent, dof = 0 unchecked, an alternative form (1/N + 1/N^2, "
    "1/sqrt(N), constant) that is not rejected and differs by more than "
    f"{CHI_EXTRAPOLATION_FORM_ERRORS:g} errors form-limited, else consistent; "
    "the spread over the alternatives not rejected is reported beside the "
    "error, not added to it; the constant form's probability tests whether "
    "any N dependence is resolved"
)

# ----- power analysis: the dense continuation (WP7) -----
# polyequil-power-analysis continues a finished production to resolve the
# time correlation of the fast collective observables. It must sample the
# production's own ensemble, so nothing is perturbed and nothing but the
# random force's seed is new; t = 0 is the parent's last state, which is
# frame 0, so every replica has one time grid whatever its production length.
POWER_ANALYSIS_STAGE: str = (
    "equilibrium continuation of a finished production from its final.restart: "
    "the production's force field, neighbour settings, box, timestep and "
    "Langevin thermostat (temperature, damping time), a new Langevin seed; "
    "step counter reset to 0 at the parent's last state (frame 0); positions "
    "and image flags only, no velocities; the trajectory keeps the parent's "
    "root_seed, so it is never an independent replica of its parent"
)
POWER_ANALYSIS_TIME_ORIGIN: str = (
    "t = 0 at the end of the parent production (its last state is frame 0)"
)
