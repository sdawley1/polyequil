"""S(k), g(r) and the small-k limit on systems with an exact answer (WP15).

Each system is correlated, not an ideal gas, and has a closed form at fixed N
in a periodic box, so every tolerance is statistical: several standard errors
over independent configurations (docs/dev/testing.md section 3).

- Gaussian clusters: S(k) = 1 + (n - 1) exp(-k^2 s^2), and the matching g(r).
- Einstein crystal: Debye-Waller S(k), a Bragg peak, hyperuniform S(k -> 0) = 0.
- Gaussian chains: the discrete Debye sum (T3) through structure_factor.
- Mode statistics: a shell of S(k) has variance (1 - 1/N) / modes, and S_Q(0)
  of independent segments (2/125)(1 - 1/N): the noise model of design section 3.
"""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from polyequil.box import Box
from polyequil.indices import Estimate, density_index
from polyequil.observables.extrapolation import fit_small_k, small_k_limit
from polyequil.observables.pair import pair_correlation
from polyequil.observables.structure import (
    orientational_structure_factor,
    structure_factor,
)
from tests.conftest import (
    chain_frame,
    cluster_pair_correlation,
    cluster_structure_factor,
    debye_structure_factor,
    einstein_crystal,
    gaussian_chains,
    gaussian_clusters,
    point_configuration,
    replica_mean,
)

SIGMAS = 5.0  # standard errors allowed; each test compares tens of shells
BOX = Box(lo=np.zeros(3), lengths=np.full(3, 12.0))


def _shells(frames, k_max):
    """Shell wavenumbers, mode counts and per-frame S(k), (frames, shells)."""
    results = [structure_factor(frame, k_max=k_max) for frame in frames]
    k = results[0].coordinates.axes[0][1]
    counts = np.asarray(results[0].auxiliary["shell_counts"], dtype=np.float64)
    return k, counts, np.array([r.values for r in results])


# ----- Gaussian clusters -----


@settings(max_examples=12, deadline=None)
@given(
    size=st.integers(2, 6),
    sigma=st.floats(0.15, 0.9),
    seed=st.integers(0, 2**32 - 1),
)
def test_gaussian_clusters_have_their_exact_structure_factor(size, sigma, seed):
    """S(k) = 1 + (n - 1) exp(-k^2 s^2) at every shell, any cluster size and width."""
    rng = np.random.default_rng(seed)
    frames = [gaussian_clusters(rng, 60, size, sigma, BOX) for _ in range(120)]
    k, _, values = _shells(frames, 3.0)
    mean, error = replica_mean(values)
    exact = cluster_structure_factor(k, size, sigma)
    assert np.all(np.abs(mean - exact) < SIGMAS * error)
    assert np.all(error < 0.2 * exact)  # the test can fail: 20 % per shell at most


def test_small_k_limit_of_gaussian_clusters_is_the_cluster_size():
    """S0 -> n (the cluster gas's 'compressibility') and a -> -(n - 1) s^2.

    The fit of the exact curve is the estimator's own truncation bias (the
    k^4 term), so the sampled fit is compared with it, and the bias is the
    small negative number the convexity of S in k^2 implies.
    """
    size, sigma, k_fit = 4, 0.35, 1.3
    rng = np.random.default_rng(20261213)
    fits = np.array(
        [
            small_k_limit(
                gaussian_clusters(rng, 80, size, sigma, BOX),
                frame_observable=structure_factor,
                k_fit=k_fit,
            ).values
            for _ in range(400)
        ]
    )
    mean, error = replica_mean(fits)
    k, counts, _ = _shells([gaussian_clusters(rng, 80, size, sigma, BOX)], k_fit)
    reference = fit_small_k(
        k, cluster_structure_factor(k, size, sigma), counts, k_fit=k_fit
    )
    assert np.all(np.abs(mean - reference) < SIGMAS * error)
    assert error[0] < 0.03 * size  # resolves a 15 % error of normalization
    assert -0.02 * size < reference[0] - size < 0.0  # the line undershoots at k = 0
    assert reference[1] == pytest.approx(-(size - 1) * sigma**2, rel=0.15)


def test_gaussian_clusters_have_their_exact_pair_correlation():
    """<g(r)> per bin: Maxwell-distributed cluster pairs on a uniform background."""
    size, sigma, n_clusters = 3, 0.3, 70
    rng = np.random.default_rng(7)
    results = [
        pair_correlation(
            gaussian_clusters(rng, n_clusters, size, sigma, BOX), r_max=3.0, n_bins=30
        )
        for _ in range(150)
    ]
    mean, error = replica_mean([r.values for r in results])
    edges = np.linspace(0.0, 3.0, 31)
    exact = cluster_pair_correlation(edges, n_clusters, size, sigma, BOX.volume)
    assert np.all(np.abs(mean - exact) < SIGMAS * error)
    assert exact[0] > 10.0 and abs(exact[-1] - 1.0) < 0.01  # a real peak, a flat tail


# ----- Einstein crystal -----


@settings(max_examples=10, deadline=None)
@given(sigma=st.floats(0.05, 0.3), seed=st.integers(0, 2**32 - 1))
def test_einstein_crystal_has_debye_waller_shells_and_a_bragg_peak(sigma, seed):
    """Diffuse S(k) = 1 - exp(-k^2 s^2); the (100) shell adds N exp(-k^2 s^2)."""
    cells, spacing = 4, 1.5
    rng = np.random.default_rng(seed)
    frames = [einstein_crystal(rng, cells, spacing, sigma) for _ in range(150)]
    bragg = 2.0 * math.pi / spacing
    k, _, values = _shells(frames, bragg)
    mean, error = replica_mean(values)
    damping = np.exp(-(k**2) * sigma**2)
    exact = 1.0 - damping
    # |n|^2 = 16 has only the three (4, 0, 0) half-space modes: all Bragg
    exact[-1] += cells**3 * damping[-1]
    assert k[-1] == pytest.approx(bragg)
    assert np.all(np.abs(mean - exact) < SIGMAS * error)


def test_einstein_crystal_is_hyperuniform_so_its_density_index_is_minus_one():
    """S0 = 0 and a = s^2: the far-from-equilibrium limit X_rho = -1 for any kappa_T."""
    cells, spacing, sigma, k_fit = 6, 1.5, 0.12, 2.2
    rng = np.random.default_rng(99)
    fits = np.array(
        [
            small_k_limit(
                einstein_crystal(rng, cells, spacing, sigma),
                frame_observable=structure_factor,
                k_fit=k_fit,
            ).values
            for _ in range(200)
        ]
    )
    mean, error = replica_mean(fits)
    k, counts, _ = _shells([einstein_crystal(rng, cells, spacing, sigma)], k_fit)
    reference = fit_small_k(k, 1.0 - np.exp(-(k**2) * sigma**2), counts, k_fit=k_fit)
    assert np.all(np.abs(mean - reference) < SIGMAS * error)
    assert abs(reference[0]) < 1e-3
    assert reference[1] == pytest.approx(sigma**2, rel=0.05)
    index = density_index(
        Estimate(mean[0] - reference[0], error[0]),  # the fit's truncation removed
        density=cells**3 / (cells * spacing) ** 3,
        temperature=1.0,
        kappa_t=Estimate(0.05, 0.0),
    )
    assert abs(float(index.value) + 1.0) < SIGMAS * float(index.error) + 0.01
    # power guard: the index error is 0.042-0.054 over seeds (median 0.049,
    # Fable review of #71); 0.08 keeps head-room and still tells -1 from 0
    assert float(index.error) < 0.08


# ----- Gaussian chains: the Debye sum (T3) -----


@settings(max_examples=10, deadline=None)
@given(
    n_beads=st.integers(2, 24),
    bond=st.floats(0.6, 1.4),
    seed=st.integers(0, 2**32 - 1),
)
def test_gaussian_chains_have_the_debye_structure_factor(n_beads, bond, seed):
    """Monomer S(k) of ideal chains is n P(k), the discrete Debye sum, per shell."""
    rng = np.random.default_rng(seed)
    frames = [gaussian_chains(rng, 40, n_beads, bond, BOX) for _ in range(120)]
    k, _, values = _shells(frames, 2.5)
    mean, error = replica_mean(values)
    exact = debye_structure_factor(k, n_beads, bond)
    assert np.all(np.abs(mean - exact) < SIGMAS * error)


def test_debye_sum_has_the_guinier_and_continuous_limits():
    """The oracle: Guinier n (1 - k^2 Rg^2 / 3), and Debye for long chains."""
    n, b = 400, 1.0
    rg2 = b * b * (n * n - 1) / (6.0 * n)
    k = np.array([1e-3, 0.02, 0.1, 0.3])
    exact = debye_structure_factor(k, n, b)
    assert exact[0] == pytest.approx(n * (1 - k[0] ** 2 * rg2 / 3), rel=1e-9)
    x = k**2 * n * b * b / 6.0
    debye = 2.0 * n * (np.exp(-x) + x - 1.0) / x**2
    np.testing.assert_allclose(exact[1:], debye[1:], rtol=5.0 / n)


# ----- mode statistics behind the error model -----


@settings(max_examples=8, deadline=None)
@given(n=st.integers(20, 400), seed=st.integers(0, 2**32 - 1))
def test_ideal_gas_shell_variance_is_one_minus_one_over_n_per_mode(n, seed):
    """var of a shell mean of S(k) over frames = (1 - 1/N) / (half-space modes).

    Exact at fixed N for uniform points: <|rho_k|^4> = 2 N^2 - N, and distinct
    half-space modes are uncorrelated. This is the 'relative standard
    deviation 1 per mode' of design section 3 item 2, and why shell counts
    are the right weights of the small-k fit.
    """
    rng = np.random.default_rng(seed)
    box = Box(lo=np.zeros(3), lengths=np.full(3, 9.0))
    frames = [point_configuration(rng.uniform(0, 9, (n, 3)), box) for _ in range(1500)]
    _, counts, values = _shells(frames, 2.2)
    variance, error = replica_mean((values - 1.0) ** 2)  # the mean is exactly 1
    assert np.all(np.abs(variance - (1.0 - 1.0 / n) / counts) < SIGMAS * error)


def test_sixteen_replicas_resolve_the_lowest_shell_to_fourteen_percent():
    """Design section 3 item 2: three modes, one frame, M = 16 gives 1 / sqrt 48."""
    rng = np.random.default_rng(3)
    box = Box(lo=np.zeros(3), lengths=np.full(3, 9.0))
    lowest = np.array(
        [
            structure_factor(
                point_configuration(rng.uniform(0, 9, (300, 3)), box), k_max=0.75
            ).values[0]
            for _ in range(16 * 400)
        ]
    ).reshape(400, 16)
    spread = lowest.mean(axis=1).std(ddof=1)
    assert spread == pytest.approx(1.0 / math.sqrt(48.0), rel=5.0 / math.sqrt(2 * 399))


def test_orientational_fluctuation_of_isotropic_bonds_has_variance_two_over_125():
    """S_Q(0) of N independent isotropic segments: mean 1/5, var (2/125)(1 - 1/N).

    Five equivalent components (chi-squared with 5 degrees of freedom at
    large N): the 'fivefold gain' of design section 3 item 4.
    """
    n_seg = 40 * 19
    values = np.array(
        [
            orientational_structure_factor(chain_frame(seed), k_max=0.0).values[0]
            for seed in range(3000)
        ]
    )
    mean, error = replica_mean(values)
    assert abs(mean - 0.2) < SIGMAS * error
    variance, variance_error = replica_mean((values - 0.2) ** 2)
    exact = (2.0 / 125.0) * (1.0 - 1.0 / n_seg)
    assert abs(variance - exact) < SIGMAS * variance_error
    assert variance_error < 0.05 * variance  # resolves 2/125 from 2/25 (one component)
