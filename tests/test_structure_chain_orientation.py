"""S_Q(0) with intra-chain orientational correlations (WP15).

Freely rotating chains with free torsions have <P2(u_i . u_j)> =
P2(cos gamma)^|i - j| (Legendre addition theorem; Flory, Statistical
Mechanics of Chain Molecules), so for independent chains of n bonds

    S_Q(0) = (1/5) (1/n) sum_ij p^|i-j|,   p = P2(cos gamma),

which is T chi of the non-interacting chain gas. The other S_Q references
have independent segments (S_Q = 1/5); this one reaches several times 1/5
and has an exact chain-length dependence

    S_Q(0) = S_inf - [2 p / (5 (1 - p)^2)] / M + O(p^M / M),   M = n = N - 1,

the 1/M law that conventions.CHI_CHAIN_LENGTH assumes (M = N - n_s).
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from polyequil.indices import Estimate, centred_orientational_fluctuation
from polyequil.observables.structure import order_tensor, orientational_structure_factor
from polyequil.orientational_susceptibility.chain_length import fit_chain_length
from tests.conftest import (
    frc_orientational_s0,
    freely_rotating_frame,
    replica_mean,
    time_resolved,
)

SIGMAS = 5.0


@settings(max_examples=8, deadline=None)
@given(
    n_beads=st.integers(3, 30),
    cos_gamma=st.floats(-0.9, 0.95),
    seed=st.integers(0, 10**6),
)
def test_freely_rotating_chains_have_their_exact_orientational_fluctuation(
    n_beads, cos_gamma, seed
):
    values = [
        orientational_structure_factor(
            freely_rotating_frame(
                (n_beads,) * 60, cos_gamma, seed + i, box_length=25.0
            ),
            k_max=0.0,
        ).values[0]
        for i in range(400)
    ]
    mean, error = replica_mean(values)
    assert abs(mean - frc_orientational_s0(n_beads - 1, cos_gamma)) < SIGMAS * error


def test_stiff_chains_are_far_from_independent_segments_and_centring_agrees():
    """cos gamma = 0.9, 20 bonds: S_Q(0) = 0.90, 4.5 times 1/5; centred = uncentred."""
    n_beads, cos_gamma, chains = 21, 0.9, 50
    exact = frc_orientational_s0(n_beads - 1, cos_gamma)
    assert exact > 4.0 * 0.2
    frames = [
        freely_rotating_frame((n_beads,) * chains, cos_gamma, s, box_length=40.0)
        for s in range(2000)
    ]
    direct = [orientational_structure_factor(f, k_max=0.0).values[0] for f in frames]
    mean, error = replica_mean(direct)
    assert abs(mean - exact) < SIGMAS * error and error < 0.02 * exact
    # the same frames as 100 time slices of M = 20 replicas, about the ensemble mean
    q = np.array([order_tensor(f).values for f in frames]).reshape(100, 20, 3, 3)
    centred = centred_orientational_fluctuation(
        time_resolved(q, np.arange(100.0)), n_segments=chains * (n_beads - 1)
    )
    slices, slice_error = replica_mean(centred.mean)
    assert abs(slices - exact) < SIGMAS * slice_error


@settings(max_examples=50, deadline=None)
@given(cos_gamma=st.floats(-0.5, 0.8))
def test_chain_length_law_is_exactly_one_over_m_for_freely_rotating_chains(cos_gamma):
    """fit_chain_length recovers chi_inf = (1/5)(1 + p)/(1 - p) and the 1/M slope."""
    p = 1.5 * cos_gamma**2 - 0.5
    lengths = [30, 50, 100, 200]
    chi = np.array([frc_orientational_s0(n - 1, cos_gamma) for n in lengths])
    exact = Estimate(chi, 1e-6 * np.ones(4))
    fit = fit_chain_length(lengths, exact, form="1/N")
    infinity = 0.2 * (1 + p) / (1 - p)
    assert float(fit.chi_infinity.value) == pytest.approx(infinity, rel=1e-7)
    assert float(fit.coefficients[1]) == pytest.approx(
        -2.0 * p / (5.0 * (1.0 - p) ** 2), rel=1e-6, abs=1e-9
    )
    # in N instead of M = N - 1 the same data leave a 1/N^2 residual
    in_n = fit_chain_length(lengths, exact, form="1/N", segment_bonds=0)
    if abs(p) > 0.05:
        assert in_n.chi2 > 1e3 * max(fit.chi2, 1e-12)
