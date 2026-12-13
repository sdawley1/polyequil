"""The density channel end to end on an interacting fluid, without LAMMPS (WP15).

Hard spheres at packing fraction 0.2 by Metropolis Monte Carlo, against
Percus-Yevick S(k) and the Carnahan-Starling compressibility
S(k -> 0) = rho k_B T kappa_T = (1 - eta)^4 / (1 + 4 eta + 4 eta^2 - 4 eta^3 + eta^4).
T9 checks the same on the dilute WCA fluid but needs LAMMPS; this runs
anywhere. Error bars come from independent Monte Carlo replicas, and the
frames of one replica are averaged first (AGENTS.md hard rule 2).

Tolerance: 4 standard errors across replicas, plus a model allowance. PY
differs from the fluid by 1.6 % in S(0) at eta = 0.2 (PY 0.2090, CS 0.2123),
so S(k) is compared with PY to 4 s.e. + 3 %, and S0 with CS shifted by the
fit's truncation bias taken from the PY curve, to 4 s.e. + 1 %.
"""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from polyequil.indices import Estimate, density_index
from polyequil.observables.extrapolation import fit_small_k
from polyequil.observables.pair import pair_correlation
from polyequil.observables.structure import structure_factor
from tests.conftest import (
    carnahan_starling_s0,
    hard_sphere_frames,
    percus_yevick_s0,
    percus_yevick_structure_factor,
    point_configuration,
    replica_mean,
)

ETA = 0.2
CELLS = 7
K_FIT = 2.0
REPLICAS = 12


@given(st.floats(0.01, 0.45))
def test_percus_yevick_oracle_has_its_closed_form_compressibility(eta):
    """The quadrature reaches PY S(0) = (1 - eta)^4 / (1 + 2 eta)^2, and S -> 1."""
    s = percus_yevick_structure_factor(np.array([1e-4, 60.0]), eta)
    assert s[0] == pytest.approx(percus_yevick_s0(eta), rel=1e-6)
    assert s[1] == pytest.approx(1.0, abs=0.02)


def test_carnahan_starling_is_the_derivative_of_its_pressure():
    """The reference: rho T kappa_T = 1 / (d(rho Z)/d rho), by finite difference."""

    def pressure(eta: float) -> float:
        return eta * (1 + eta + eta**2 - eta**3) / (1 - eta) ** 3

    h = 1e-5
    slope = (pressure(ETA + h) - pressure(ETA - h)) / (2 * h)
    assert carnahan_starling_s0(ETA) == pytest.approx(1.0 / slope, rel=1e-8)
    assert math.isclose(carnahan_starling_s0(0.0), 1.0)


@pytest.fixture(scope="module")
def fluid():
    """Box, shells, counts, and per replica the window-mean S(k) and g(r)."""
    shells, pairs = [], []
    for replica in range(REPLICAS):
        box, frames = hard_sphere_frames(
            CELLS, ETA, seed=1000 + replica, equilibration=300, frames=60, every=20
        )
        configs = [point_configuration(x, box) for x in frames]
        results = [structure_factor(c, k_max=K_FIT) for c in configs]
        shells.append(np.mean([r.values for r in results], axis=0))
        sparse = configs[::6]
        pairs.append(
            np.mean(
                [pair_correlation(c, r_max=2.0, n_bins=40).values for c in sparse],
                axis=0,
            )
        )
    k = results[0].coordinates.axes[0][1]
    counts = np.asarray(results[0].auxiliary["shell_counts"], dtype=np.float64)
    return box, k, counts, np.array(shells), np.array(pairs)


def test_hard_sphere_structure_factor_follows_percus_yevick(fluid):
    _, k, _, shells, _ = fluid
    mean, error = replica_mean(shells)
    exact = percus_yevick_structure_factor(k, ETA)
    assert np.all(np.abs(mean - exact) < 4.0 * error + 0.03 * exact)
    assert np.all(mean < 0.5)  # far from the ideal gas (S = 1): the test has power


def test_hard_sphere_density_index_vanishes(fluid):
    """S0 of the small-k fit against rho T kappa_T of Carnahan-Starling: X_rho = 0."""
    box, k, counts, shells, _ = fluid
    s0 = np.array([fit_small_k(k, row, counts, k_fit=K_FIT)[0] for row in shells])
    mean, error = replica_mean(s0)
    py = percus_yevick_structure_factor(k, ETA)
    truncation = fit_small_k(k, py, counts, k_fit=K_FIT)[0] - percus_yevick_s0(ETA)
    target = carnahan_starling_s0(ETA)
    assert abs(mean - (target + truncation)) < 4.0 * error + 0.01 * target
    # power guard: the replica error is typically 0.023 of the target and up to
    # 0.038 over seeds (Fable review of #71), so 0.05 leaves head-room while a
    # 15 % error of normalization is still 3 standard errors
    assert error < 0.05 * target
    density = CELLS**3 / box.volume
    index = density_index(
        Estimate(mean - truncation, error),
        density=density,
        temperature=1.0,
        kappa_t=Estimate(target / density, 0.0),  # T = 1: rho T kappa_T = S(0)
    )
    assert abs(float(index.value)) < 4.0 * float(index.error) + 0.01
    assert float(index.error) < 0.05  # the same relative error as S0: same head-room


def test_hard_sphere_pair_correlation_has_a_core_and_the_contact_value(fluid):
    """g = 0 inside the core; g(1+) from the virial route of Carnahan-Starling.

    Z = 1 + 4 eta g(1+), so g(1+) = (1 - eta / 2) / (1 - eta)^3 = 1.758 at
    eta = 0.2. The first bins outside the core are extrapolated linearly to
    contact; 4 s.e. + 3 % for the curvature of g near contact.
    """
    *_, pairs = fluid
    edges = np.linspace(0.0, 2.0, 41)
    centres = 0.5 * (edges[:-1] + edges[1:])
    assert np.all(pairs[:, centres < 1.0] == 0.0)
    outside = (centres > 1.0) & (centres < 1.2)
    contact = [
        np.polyval(np.polyfit(centres[outside], row[outside], 1), 1.0) for row in pairs
    ]
    mean, error = replica_mean(contact)
    exact = (1.0 - ETA / 2.0) / (1.0 - ETA) ** 3
    assert abs(mean - exact) < 4.0 * error + 0.03 * exact
