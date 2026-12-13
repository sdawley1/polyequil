"""msd and end_to_end_autocorrelation on exact Rouse trajectories (WP15).

``rouse_window`` samples every normal mode of a free discrete Rouse chain
from its exact transition density (Doi and Edwards, The Theory of Polymer
Dynamics, 4.1), so the observables have closed forms with no time-step
error: g3 = 6 D t with D = k_B T / (N zeta), g1 from the mode sum,
g2 = g1 - g3, and C_ee of ``rouse_end_to_end_autocorrelation``. The other
tests check the closed forms against the eigen-oracle; these drive the
dynamics observables with a Rouse trajectory. Error bars: independent
windows (replicas), 5 standard errors.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from polyequil.box import Box
from polyequil.observables.dynamics import end_to_end_autocorrelation, msd
from polyequil.observables.relaxation import (
    crossing_time,
    rouse_end_to_end_autocorrelation,
)
from tests.conftest import discrete_rouse, replica_mean, rouse_window

BOX = Box(lo=np.zeros(3), lengths=np.full(3, 15.0))
SIGMAS = 5.0


def _curves(rouse, n_chains, replicas, seed, times, lags):
    """Per replica: g1, g2, g3 without drift removal, g3 with it, and C_ee."""
    rng = np.random.default_rng(seed)
    out = {name: [] for name in ("g1", "g2", "g3", "g3_drift", "c_ee")}
    for _ in range(replicas):
        window = rouse_window(rng, rouse, n_chains, times, BOX)
        for kind in ("g1", "g2", "g3"):
            out[kind].append(
                msd(window, lags=lags, kind=kind, subtract_drift=False).values
            )
        out["g3_drift"].append(msd(window, lags=lags, kind="g3").values)
        out["c_ee"].append(end_to_end_autocorrelation(window, lags=lags).values)
    return {name: replica_mean(rows) for name, rows in out.items()}


@settings(max_examples=6, deadline=None)
@given(n_beads=st.integers(2, 20), seed=st.integers(0, 2**32 - 1))
def test_rouse_trajectory_gives_the_exact_displacements_and_correlation(n_beads, seed):
    rouse, n_chains = discrete_rouse(n_beads), 30
    times = np.linspace(0.0, 4.0 * rouse.tau_rouse, 41)
    t = times[[1, 2, 5, 10, 20]]
    curves = _curves(rouse, n_chains, 24, seed, times, t.tolist())
    # the system's centre of mass removed: (1 - 1/C) of g3 (conventions.MSD)
    exact = {
        "g1": rouse.g1(t),
        "g2": rouse.g1(t) - rouse.g3(t),
        "g3": rouse.g3(t),
        "g3_drift": (1.0 - 1.0 / n_chains) * rouse.g3(t),
    }
    for name, expected in exact.items():
        mean, error = curves[name]
        assert np.all(np.abs(mean - expected) < SIGMAS * error), name
    mean, error = curves["c_ee"]
    c_ee = rouse_end_to_end_autocorrelation(
        t, tau_rouse=rouse.tau_rouse, n_beads=n_beads
    )
    # the ratio estimator's bias is negative, of order 1 / (chains x origins)
    assert np.all(np.abs(mean - c_ee) < SIGMAS * error + 0.25 / n_chains)


def test_rouse_end_to_end_time_is_point_eight_one_tau_rouse_at_fifty_beads():
    """conventions.END_TO_END_RELAXATION_TIME: tau_ee = 0.8097 tau_R at N = 50."""
    rouse = discrete_rouse(50)
    times = np.linspace(0.0, 3.0 * rouse.tau_rouse, 61)
    lags = times[1:31].tolist()
    rng = np.random.default_rng(50)
    curves = np.array(
        [
            end_to_end_autocorrelation(
                rouse_window(rng, rouse, 60, times, BOX), lags=lags
            ).values
            for _ in range(16)
        ]
    )
    result = crossing_time(
        lags, curves, np.exp(-1.0), direction="falling", interpolation="log-linear"
    )
    assert result.tau is not None
    ratio = float(result.tau.value) / rouse.tau_rouse
    assert (
        abs(ratio - 0.8097) < SIGMAS * float(result.tau.error) / rouse.tau_rouse + 0.01
    )
    assert float(result.tau.error) / rouse.tau_rouse < 0.05


@given(st.integers(2, 80))
def test_rouse_time_of_the_oracle_is_the_documented_closed_form(n):
    """tau_R = zeta b^2 / (12 k_B T sin^2(pi / 2N)) (conventions), from eigenvalues."""
    expected = 1.0 / (12.0 * np.sin(np.pi / (2 * n)) ** 2)
    assert discrete_rouse(n).tau_rouse == pytest.approx(expected, rel=1e-10)
