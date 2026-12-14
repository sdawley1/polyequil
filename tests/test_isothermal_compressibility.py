"""Tests of the kappa_T response protocol (polyequil.isothermal_compressibility).

The test marked ``lammps`` runs the protocol end to end and needs ``lmp`` on
PATH.
"""

import contextlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import scipy.stats
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil import _run, conventions
from polyequil._run import MAX_SEED
from polyequil.errors import FormatError, ValidationError
from polyequil.indices import Estimate, density_index
from polyequil.io.lammps import read_log
from polyequil.isothermal_compressibility import driver, estimate, fluctuation
from polyequil.melts import runset
from polyequil.melts.volume import read_volume, read_volume_halves
from tests.conftest import (
    MELT_MODELS,
    MODEL_VARIABLES,
    PROTOCOLS,
    SET_BEADS,
    STAGES,
    dump_text,
    lammps_settings,
    lammps_variables,
    make_run_set,
    make_set,
    passed_variables,
    strict_json,
    with_kg_forcefield,
    with_model_forcefield,
)

HERE = Path(driver.__file__).resolve().parent
STRAINS = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
moduli = st.floats(1.0, 100.0)
curvatures = st.floats(-500.0, 500.0)
pressures = st.floats(-10.0, 10.0)
compressibilities = st.lists(
    st.lists(st.floats(0.01, 0.1), min_size=3, max_size=3), min_size=2, max_size=6
)
# How a log LAMMPS finished ends: the closing line the driver looks for.
CLOSED = "Loop time of 1 on 1 procs\nTotal wall time: 0:00:01\n"


# ============================================================
# run_average
# ============================================================


def test_run_average_drops_the_rows_before_discard():
    time = np.array([0.0, 1.0, 2.0, 3.0])
    assert estimate.run_average(time, [9.0, 9.0, 1.0, 3.0], discard=2.0) == 2.0


@given(st.lists(pressures, min_size=3, max_size=30), st.floats(-5.0, 5.0))
def test_run_average_shifts_with_the_values(values, shift):
    time = np.arange(len(values), dtype=float)
    shifted = estimate.run_average(time, np.array(values) + shift, discard=1.0)
    plain = estimate.run_average(time, values, discard=1.0)
    np.testing.assert_allclose(shifted, plain + shift, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    ("time", "values", "discard"),
    [
        ([0.0, 1.0], [1.0, 2.0], 1.0),  # one row left
        ([0.0, 1.0, 2.0], [1.0, 2.0], 0.0),  # shapes differ
        ([0.0, 1.0, 2.0], [1.0, np.nan, 2.0], 0.0),
        ([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], -1.0),
    ],
)
def test_run_average_rejects_bad_input(time, values, discard):
    with pytest.raises(ValidationError):
        estimate.run_average(time, values, discard=discard)


def test_run_average_until_keeps_the_rows_inside_the_window():
    """[discard, until): the row at until is left out, so a window ending
    where the late one (t >= discard) starts shares no row with it."""
    time = np.arange(6.0)
    values = [9.0, 1.0, 2.0, 3.0, 4.0, 9.0]
    assert estimate.run_average(time, values, discard=1.0, until=5.0) == 2.5
    assert estimate.run_average(time, values, discard=1.0, until=4.0) == 2.0


@given(
    st.lists(pressures, min_size=3, max_size=30),
    st.floats(0.0, 5.0),
)
def test_run_average_without_until_is_unchanged(values, discard):
    """until=None (and an until past the last row) keep the plain mean bit for bit."""
    time = np.arange(len(values), dtype=float) * 0.25
    kept = np.asarray(values)[time >= discard]
    if kept.size < 2:
        return
    plain = estimate.run_average(time, values, discard=discard)
    assert plain == float(kept.mean())
    assert estimate.run_average(time, values, discard=discard, until=None) == plain
    late = estimate.run_average(
        time, values, discard=discard, until=float(time[-1]) + 1.0
    )
    assert late == plain


@pytest.mark.parametrize(
    ("discard", "until", "message"),
    [
        (2.0, 1.0, "until"),  # the window ends before it starts
        (2.0, 2.0, "until"),  # an empty window
        (0.0, np.nan, "until"),
        (0.0, np.inf, "until"),
        (2.0, 2.5, "rows remain"),  # one row inside
    ],
)
def test_run_average_rejects_a_bad_window(discard, until, message):
    with pytest.raises(ValidationError, match=message):
        estimate.run_average(
            np.arange(5.0), np.arange(5.0), discard=discard, until=until
        )


# ============================================================
# bulk_modulus
# ============================================================


@given(moduli, curvatures, pressures)
def test_bulk_modulus_recovers_the_slope_of_a_quadratic(modulus, curvature, p0):
    density = 0.85 * (1.0 + STRAINS)
    x = np.log(density / 0.85)
    pressure = p0 + modulus * x + curvature * x**2
    fitted = estimate.bulk_modulus(density, pressure, reference_density=0.85)
    np.testing.assert_allclose(fitted, modulus, rtol=1e-8, atol=1e-8)


@given(moduli, curvatures, st.floats(0.1, 10.0), pressures)
def test_bulk_modulus_is_linear_in_the_pressure(modulus, curvature, scale, shift):
    density = 0.85 * (1.0 + STRAINS)
    x = np.log(density / 0.85)
    pressure = modulus * x + curvature * x**2
    plain = estimate.bulk_modulus(density, pressure, reference_density=0.85)
    moved = estimate.bulk_modulus(
        density, scale * pressure + shift, reference_density=0.85
    )
    np.testing.assert_allclose(moved, scale * plain, rtol=1e-7, atol=1e-7)


def test_bulk_modulus_of_an_ideal_gas_is_its_pressure():
    """P = rho T, so K = rho dP/drho = rho T and kappa_T = 1 / (rho T)."""
    density = 0.85 * (1.0 + STRAINS)
    fitted = estimate.bulk_modulus(density, density * 1.3, reference_density=0.85)
    # the quadratic leaves the cubic term of rho0 T exp(x): (0.02^2 / 6) relative
    np.testing.assert_allclose(fitted, 0.85 * 1.3, rtol=1e-4)


def test_two_points_give_the_central_difference():
    density = np.array([0.84, 0.86])
    pressure = np.array([4.7, 5.2])
    fitted = estimate.bulk_modulus(density, pressure, reference_density=0.85, degree=1)
    np.testing.assert_allclose(fitted, 0.5 / np.log(0.86 / 0.84), rtol=1e-12)


@pytest.mark.parametrize(
    ("density", "pressure", "kwargs"),
    [
        ([0.84, 0.85], [4.7, 5.0], {}),  # too few for a quadratic
        ([0.84, 0.85, 0.85], [4.7, 5.0, 5.0], {}),  # two distinct densities
        ([0.84, 0.85, -0.86], [4.7, 5.0, 5.2], {}),
        ([0.84, 0.85, 0.86], [4.7, np.inf, 5.2], {}),
        ([0.84, 0.85, 0.86], [4.7, 5.0], {}),
        ([0.84, 0.85, 0.86], [4.7, 5.0, 5.2], {"degree": 0}),
        ([0.84, 0.85, 0.86], [4.7, 5.0, 5.2], {"reference_density": 0.0}),
    ],
)
def test_bulk_modulus_rejects_bad_input(density, pressure, kwargs):
    kwargs = {"reference_density": 0.85, **kwargs}
    with pytest.raises(ValidationError):
        estimate.bulk_modulus(density, pressure, **kwargs)


# ============================================================
# pool_ages
# ============================================================


@given(compressibilities)
def test_pool_ages_matches_plain_numpy(rows):
    kappa = np.array(rows)
    pooled = estimate.pool_ages(kappa)
    root = np.sqrt(kappa.shape[0])
    np.testing.assert_allclose(pooled.per_age.value, kappa.mean(0), rtol=1e-12)
    np.testing.assert_allclose(
        pooled.per_age.error, kappa.std(0, ddof=1) / root, rtol=1e-9, atol=1e-15
    )
    parents = kappa.mean(1)
    np.testing.assert_allclose(pooled.pooled.value, parents.mean(), rtol=1e-12)
    np.testing.assert_allclose(
        pooled.pooled.error, parents.std(ddof=1) / root, rtol=1e-9, atol=1e-15
    )
    assert pooled.parent_count == kappa.shape[0]
    assert pooled.age_t[-1] == 0.0


@given(compressibilities, st.randoms(use_true_random=False))
def test_pool_ages_does_not_depend_on_the_order_of_the_parents(rows, random):
    kappa = np.array(rows)
    order = list(range(len(rows)))
    random.shuffle(order)
    a, b = estimate.pool_ages(kappa), estimate.pool_ages(kappa[order])
    np.testing.assert_allclose(a.pooled.value, b.pooled.value, rtol=1e-12)
    np.testing.assert_allclose(a.pooled.error, b.pooled.error, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(a.age_t, b.age_t, rtol=1e-6, atol=1e-9)
    assert a.consistent == b.consistent


def test_pool_ages_flags_an_age_that_differs_in_every_parent():
    """A shift of 0.01 against a scatter of 1e-4 over four parents: t ~ 100."""
    last = np.array([0.0449, 0.0450, 0.0451, 0.0450])
    early = last + 0.01 + np.array([1e-4, -1e-4, 2e-4, -2e-4])
    pooled = estimate.pool_ages(np.stack([early, last], axis=1))
    assert not pooled.consistent
    assert pooled.age_t[0] > 50.0
    same = estimate.pool_ages(np.stack([last, last], axis=1))
    assert same.consistent
    assert same.age_t == (0.0, 0.0)


def test_pool_ages_feeds_the_density_index():
    kappa = np.array([[0.0449, 0.0450], [0.0451, 0.0450], [0.0450, 0.0449]])
    pooled = estimate.pool_ages(kappa).pooled
    index = density_index(
        Estimate(0.0382, 0.0006), density=0.85, temperature=1.0, kappa_t=pooled
    )
    assert abs(float(index.value)) < 2 * float(index.error)


@pytest.mark.parametrize(
    "kappa",
    [
        [[0.045, 0.045]],  # one parent
        [0.045, 0.045],  # not two-dimensional
        [[0.045], [-0.045]],
        [[0.045], [np.nan]],
        [[], []],
    ],
)
def test_pool_ages_rejects_bad_input(kappa):
    with pytest.raises(ValidationError):
        estimate.pool_ages(kappa)


def test_pool_ages_keeps_each_parents_values_read_only():
    kappa = np.array([[0.044, 0.046], [0.046, 0.044], [0.045, 0.045]])
    pooled = estimate.pool_ages(kappa)
    np.testing.assert_array_equal(pooled.per_parent, kappa)
    with pytest.raises(ValueError, match="read-only"):
        pooled.per_parent[0, 0] = 1.0


# ============================================================
# kappa_T_from_response
# ============================================================


def _response(moduli_by_run, curvature=50.0, rho0=0.85, strains=STRAINS):
    """Run means of an equation of state P = 5 + K x + c x^2, x = ln(rho/rho0)."""
    k = np.asarray(moduli_by_run, dtype=float)[..., None]
    density = np.broadcast_to(
        rho0 * (1.0 + np.asarray(strains)), (*k.shape[:-1], len(strains))
    )
    x = np.log(density / rho0)
    return density.copy(), 5.0 + k * x + curvature * x**2


def test_kappa_t_from_response_recovers_each_modulus_and_pools_them():
    moduli_by_run = 22.0 + 0.1 * np.arange(3)[:, None] + 0.01 * np.arange(2)
    density, pressure = _response(moduli_by_run)
    result = estimate.kappa_T_from_response(STRAINS, density, pressure)
    np.testing.assert_allclose(result.per_parent, 1.0 / moduli_by_run, rtol=1e-9)
    expected = estimate.pool_ages(1.0 / moduli_by_run)
    np.testing.assert_allclose(result.pooled.value, expected.pooled.value, rtol=1e-9)
    np.testing.assert_allclose(result.pooled.error, expected.pooled.error, rtol=1e-6)
    assert result.parent_count == 3


def test_kappa_t_from_response_of_an_ideal_gas_is_one_over_the_density():
    """At T = 1, P = rho, so K = rho0 and kappa_T = 1 / rho0.

    P = rho0 exp(x) is not a quadratic in x: the fit is off by its cubic term,
    about 1e-4 at strains of 2 % (as in the bulk_modulus example).
    """
    density = np.broadcast_to(0.85 * (1.0 + STRAINS), (2, 1, STRAINS.size))
    result = estimate.kappa_T_from_response(STRAINS, density, density)
    np.testing.assert_allclose(result.per_parent, 1.0 / 0.85, rtol=2e-4)


@given(
    st.lists(st.lists(moduli, min_size=2, max_size=2), min_size=2, max_size=4),
    curvatures,
)
def test_kappa_t_from_response_is_a_fit_per_run_then_pool_ages(rows, curvature):
    density, pressure = _response(rows, curvature)
    noise = np.random.default_rng(len(rows)).normal(0.0, 0.01, pressure.shape)
    pressure = pressure + noise
    result = estimate.kappa_T_from_response(STRAINS, density, pressure)
    kappa = np.empty(density.shape[:2])
    for m in range(kappa.shape[0]):
        for a in range(kappa.shape[1]):
            modulus = estimate.bulk_modulus(
                density[m, a], pressure[m, a], reference_density=density[m, a, 2]
            )
            kappa[m, a] = 1.0 / modulus
    expected = estimate.pool_ages(kappa)
    np.testing.assert_array_equal(result.per_parent, kappa)
    for got, want in (
        (result.pooled, expected.pooled),
        (result.per_age, expected.per_age),
    ):
        np.testing.assert_array_equal(got.value, want.value)
        np.testing.assert_array_equal(got.error, want.error)
    assert result.age_t == expected.age_t


@given(
    st.lists(st.lists(moduli, min_size=1, max_size=1), min_size=2, max_size=4),
    curvatures,
    st.permutations(range(STRAINS.size)),
)
def test_kappa_t_from_response_does_not_depend_on_the_order_of_the_strains(
    rows, curvature, order
):
    density, pressure = _response(rows, curvature)
    a = estimate.kappa_T_from_response(STRAINS, density, pressure)
    b = estimate.kappa_T_from_response(
        STRAINS[order], density[..., order], pressure[..., order]
    )
    np.testing.assert_allclose(a.per_parent, b.per_parent, rtol=1e-9)


@pytest.mark.parametrize(
    ("strains", "shape", "message"),
    [
        ([-0.01, 0.01, 0.02], (2, 1, 3), "0"),  # no reference run
        ([-0.01, 0.0, 0.0], (2, 1, 3), "repeat"),
        ([-0.01, 0.0, 0.01], (2, 1, 4), "shape"),
        ([-0.01, 0.0, 0.01], (2, 3), "shape"),
        ([-0.01, 0.0, 0.01], (1, 1, 3), "parents"),
    ],
)
def test_kappa_t_from_response_rejects_bad_input(strains, shape, message):
    density = np.full(shape, 0.85)
    with pytest.raises(ValidationError, match=message):
        estimate.kappa_T_from_response(strains, density, density)


def test_kappa_t_from_response_rejects_values_that_are_not_finite():
    density, pressure = _response([[22.0], [22.0]])
    pressure[1, 0, 3] = np.nan
    with pytest.raises(ValidationError, match="finite"):
        estimate.kappa_T_from_response(STRAINS, density, pressure)


def test_kappa_t_from_response_names_the_run_with_a_modulus_that_is_not_positive():
    density, pressure = _response([[22.0, 22.0], [22.0, -3.0]], curvature=0.0)
    with pytest.raises(ValidationError, match=r"parent 1, age 1"):
        estimate.kappa_T_from_response(STRAINS, density, pressure)


# ============================================================
# kappa_T_windows: the glassy and the late window
# ============================================================

GLASSY = (10.0, 50.0)  # tau after the density step
RUN_END = 2000.0  # tau


def _two_timescale(late, glassy, relaxation, *, parents=8, noise=0.001, seed=1):
    """Window means of P(t, eps) = 5 + K(t) ln(1 + eps) + noise per run mean.

    A noise of 0.001 (half a standard error of the pilot's runs) puts
    0.03 / K of scatter on each fitted K, 0.15 % at K = 20: the tests compare
    with rtol 6e-3, four times it.

    K(t) = late_m + (glassy - late) exp(-t / relaxation), late_m = late plus a
    spread across parents; logged every 0.1 tau. Returns the arguments of
    kappa_T_windows and the exact window means of K(t) per parent, (M, 3):
    early, late, and late halves.
    """
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, RUN_END + 1e-9, 0.1)
    late_m = late * (1.0 + 0.01 * rng.standard_normal(parents))
    shape = np.exp(-time / relaxation)
    kept = time >= GLASSY[1]
    half = int(kept.sum()) // 2
    windows = [
        (time >= GLASSY[0]) & (time <= GLASSY[1]),
        kept,
        np.flatnonzero(kept)[:half],
        np.flatnonzero(kept)[half:],
    ]
    excess = np.array([shape[w].mean() for w in windows]) * (glassy - late)
    exact = late_m[:, None] + excess  # (M, 4) window means of K(t)
    density = np.broadcast_to(0.85 * (1.0 + STRAINS), (parents, 1, STRAINS.size))
    x = np.log(1.0 + STRAINS)
    means = 5.0 + exact[:, None, :, None] * x  # (M, 1, 4, S)
    means = means + rng.normal(0.0, noise, means.shape)
    early, late_p = means[:, :, 0], means[:, :, 1]
    halves = np.moveaxis(means[:, :, 2:], 2, -1)  # (M, 1, S, 2)
    return (STRAINS, density.copy(), early, late_p, halves), exact


def test_windows_of_a_slow_relaxation_detect_it():
    """Relaxation time 300 tau in a 2000 tau run: the early window gives the
    stiffer, glassy modulus, and the late window is still relaxing."""
    arguments, exact = _two_timescale(20.0, 40.0, 300.0)
    result = estimate.kappa_T_windows(*arguments)
    np.testing.assert_allclose(
        result.glassy.per_parent[:, 0], 1.0 / exact[:, 0], rtol=6e-3
    )
    np.testing.assert_allclose(
        result.late.per_parent[:, 0], 1.0 / exact[:, 1], rtol=6e-3
    )
    assert float(result.glassy.pooled.value) < float(result.late.pooled.value)
    critical = scipy.stats.t.ppf(1.0 - estimate.AGE_SIGNIFICANCE / 2.0, 7)
    assert result.window_t > 10.0 * critical  # late minus early kappa_T > 0
    assert result.drift_t < -critical  # K falls from the first half to the second
    assert result.relaxation_status.startswith("relaxation_detected: ")
    assert "glassy" in result.relaxation_status and "halves" in result.relaxation_status


def test_windows_of_a_fast_relaxation_agree_and_detect_none():
    arguments, exact = _two_timescale(20.0, 40.0, 1.0)
    result = estimate.kappa_T_windows(*arguments)
    np.testing.assert_allclose(
        result.glassy.per_parent, result.late.per_parent, rtol=6e-3
    )
    np.testing.assert_allclose(
        result.late.per_parent[:, 0], 1.0 / exact[:, 1], rtol=6e-3
    )
    assert result.relaxation_status == "no_relaxation_detected"


def test_windows_of_one_modulus_differ_by_zero_within_the_error():
    arguments, _ = _two_timescale(20.0, 20.0, 300.0, noise=0.01)
    result = estimate.kappa_T_windows(*arguments)
    difference = result.difference
    assert float(difference.error) > 0.0
    assert abs(float(difference.value)) < 3.0 * float(difference.error)
    assert result.relaxation_status == "no_relaxation_detected"


def test_window_t_is_the_paired_t_over_parents():
    """window_t against scipy's paired t test of the per-parent kappa_T means
    over ages; drift_t against it on the bulk moduli of the halves."""
    arguments, _ = _two_timescale(20.0, 30.0, 100.0, noise=0.05, seed=3)
    strains, density, early, late, halves = arguments
    two_ages = [np.concatenate([a, a * 1.001], axis=1) for a in (density, early, late)]
    halves = np.concatenate([halves, halves], axis=1)
    result = estimate.kappa_T_windows(strains, *two_ages, halves)
    glassy = result.glassy.per_parent.mean(axis=1)
    late = result.late.per_parent.mean(axis=1)
    expected = scipy.stats.ttest_rel(late, glassy).statistic
    np.testing.assert_allclose(result.window_t, expected, rtol=1e-9)
    np.testing.assert_allclose(float(result.difference.value), np.mean(glassy - late))
    moduli = [
        1.0
        / estimate.kappa_T_from_response(
            strains, two_ages[0], halves[..., h]
        ).per_parent
        for h in (0, 1)
    ]
    expected_drift = scipy.stats.ttest_rel(
        moduli[1].mean(axis=1), moduli[0].mean(axis=1)
    ).statistic
    np.testing.assert_allclose(result.drift_t, expected_drift, rtol=1e-9)


@given(
    st.lists(st.lists(moduli, min_size=2, max_size=2), min_size=2, max_size=4),
    curvatures,
    st.floats(0.5, 2.0),
)
@example([[22.0, 22.0], [22.0, 22.0]], 0.0, 1.0)  # identical windows: t = 0
@example([[22.0, 22.0]] * 4, 0.0, 1.0)  # and enough parents for a verdict
def test_the_late_window_is_kappa_t_from_response(rows, curvature, factor):
    """The late field is kappa_T_from_response's result, field by field,
    whatever the early window and the halves hold."""
    density, late = _response(rows, curvature)
    _, early = _response(np.asarray(rows) * factor, curvature)
    halves = np.stack([late, late], axis=-1)
    result = estimate.kappa_T_windows(STRAINS, density, early, late, halves)
    expected = estimate.kappa_T_from_response(STRAINS, density, late)
    np.testing.assert_array_equal(result.late.per_parent, expected.per_parent)
    for got, want in (
        (result.late.pooled, expected.pooled),
        (result.late.per_age, expected.per_age),
    ):
        np.testing.assert_array_equal(got.value, want.value)
        np.testing.assert_array_equal(got.error, want.error)
    assert result.late.age_t == expected.age_t
    assert result.late.consistent == expected.consistent
    assert result.drift_t == 0.0
    if factor == 1.0:
        assert result.window_t == 0.0
        assert result.relaxation_status == (
            "no_relaxation_detected"
            if len(rows) >= estimate.MIN_VERDICT_PARENTS
            else f"not_tested: too few parents ({len(rows)}; a verdict needs 4)"
        )


def test_a_difference_equal_in_every_parent_has_an_infinite_t():
    """As age_t: a nonzero difference without spread is +-inf, never 0."""
    density, late = _response([[20.0], [22.0], [24.0], [26.0]], curvature=0.0)
    _, early = _response([[40.0], [44.0], [48.0], [52.0]], curvature=0.0)
    halves = np.stack([late, late], axis=-1)
    result = estimate.kappa_T_windows(STRAINS, density, early, late, halves)
    # kappa_late - kappa_early = 1 / (2 K): not equal across parents, finite
    assert math.isfinite(result.window_t) and result.window_t > 0.0
    _, same = _response([[40.0]] * 4, curvature=0.0)
    density, late = _response([[20.0]] * 4, curvature=0.0)
    result = estimate.kappa_T_windows(STRAINS, density, same, late, halves)
    assert result.window_t == np.inf
    assert result.relaxation_status.startswith("relaxation_detected: ")


@pytest.mark.parametrize("parents", [2, 3])
def test_regression_D230_few_parents_give_no_verdict(parents):
    """D-230: with two parents a 20 % glassy/late gap was called "relaxed"
    three times in four (the 0.01 quantile of t with one degree of freedom
    is 63.7). Below MIN_VERDICT_PARENTS the status is not_tested, whatever
    the data; the t values are still reported."""
    arguments, _ = _two_timescale(20.0, 20.0, 1.0, parents=parents)
    result = estimate.kappa_T_windows(*arguments)
    assert result.relaxation_status.startswith("not_tested: too few parents")
    assert math.isfinite(result.window_t)
    assert "relaxed" not in result.relaxation_status.replace("relaxation", "")


@given(st.integers(2, 12), st.floats(0.0, 0.5), st.integers(0, 2**16))
@example(2, 0.2, 0)  # the repro: two parents, a 20 % gap
def test_a_status_never_claims_relaxation_and_names_its_resolution(parents, gap, seed):
    """D-230: the accepting status says what was shown, no relaxation
    detected, never "relaxed"; it is given only from MIN_VERDICT_PARENTS on,
    and `detectable` is the smallest relative glassy/late difference the
    test could reject: critical t times the paired standard error over the
    mean late kappa_T."""
    late_modulus = 20.0
    arguments, _ = _two_timescale(
        late_modulus, late_modulus * (1.0 + gap), 300.0, parents=parents, seed=seed
    )
    result = estimate.kappa_T_windows(*arguments)
    status = result.relaxation_status
    if parents < estimate.MIN_VERDICT_PARENTS:
        assert status.startswith("not_tested: ")
    else:
        assert status == "no_relaxation_detected" or status.startswith(
            "relaxation_detected: "
        )
    critical = scipy.stats.t.ppf(1.0 - estimate.AGE_SIGNIFICANCE / 2.0, parents - 1)
    window = (result.late.per_parent - result.glassy.per_parent).mean(axis=1)
    expected = (
        critical
        * window.std(ddof=1)
        / math.sqrt(parents)
        / result.late.per_parent.mean()
    )
    assert result.detectable == pytest.approx(expected, rel=1e-9, abs=1e-15)


def test_window_t_per_age_is_the_paired_t_at_each_age():
    """The age average hides an age dependence: window_t is also given per
    age, each a paired t over parents at that age."""
    arguments, _ = _two_timescale(20.0, 30.0, 100.0, noise=0.05, seed=4)
    strains, density, early, late, halves = arguments
    early2 = np.concatenate([early, early * 1.002], axis=1)
    density2, late2 = (np.concatenate([a, a], axis=1) for a in (density, late))
    halves2 = np.concatenate([halves, halves], axis=1)
    result = estimate.kappa_T_windows(strains, density2, early2, late2, halves2)
    assert len(result.window_t_per_age) == 2
    for a in range(2):
        expected = scipy.stats.ttest_rel(
            result.late.per_parent[:, a], result.glassy.per_parent[:, a]
        ).statistic
        assert result.window_t_per_age[a] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("early_shape", "pressure_early"),
        ("halves_shape", "pressure_late_halves"),
        ("early_nan", "finite"),
    ],
)
def test_kappa_t_windows_rejects_bad_input(change, message):
    density, late = _response([[22.0], [22.0]])
    early = late.copy()
    halves = np.stack([late, late], axis=-1)
    if change == "early_shape":
        early = early[:, :, :3]
    elif change == "halves_shape":
        halves = halves[..., :1]
    else:
        early[0, 0, 0] = np.nan
    with pytest.raises(ValidationError, match=message):
        estimate.kappa_T_windows(STRAINS, density, early, late, halves)


# ============================================================
# frames and ages
# ============================================================


def test_dump_steps_lists_every_frame(tmp_path):
    path = tmp_path / "traj.lammpstrj"
    path.write_text(dump_text([0, 500, 1000, 20000]))
    assert driver.dump_steps(path) == [0, 500, 1000, 20000]


def test_dump_steps_refuses_a_file_without_frames(tmp_path):
    path = tmp_path / "traj.lammpstrj"
    path.write_text("nothing\n")
    with pytest.raises(ValidationError, match="no frame"):
        driver.dump_steps(path)


def test_default_ages_are_first_log_middle_and_last():
    """Frames every 5 tau to 100 tau, then every 100 tau to 20000 tau."""
    steps = [*range(0, 10000, 500), *range(10000, 2000001, 10000)]
    chosen = driver.select_steps(steps, 0.01, driver.DEFAULT_AGES)
    # sqrt(5 * 20000) = 316 tau; the nearest frame is at 300 tau
    assert chosen == [0, 30000, 2000000]


def test_ages_in_tau_snap_to_the_nearest_frame_and_repeat_once():
    steps = [0, 500, 1000, 2000]
    chosen = driver.select_steps(steps, 0.01, ["9", "last", "11.0", "first"])
    assert chosen == [0, 1000, 2000]  # in order of age, each frame once


@given(st.lists(st.integers(0, 10**7), min_size=1, max_size=40, unique=True))
def test_selected_steps_are_frames_of_the_dump(steps):
    steps = sorted(steps)
    chosen = driver.select_steps(steps, 0.01, driver.DEFAULT_AGES)
    assert set(chosen) <= set(steps)
    assert chosen[0] == steps[0]
    assert chosen[-1] == steps[-1]
    assert len(set(chosen)) == len(chosen)


@pytest.mark.parametrize("age", ["25", "-1", "soon", "nan"])
def test_an_age_outside_the_trajectory_is_refused(age):
    with pytest.raises(ValidationError):
        driver.select_steps([0, 500, 1000, 2000], 0.01, [age])


def test_default_run_time_keeps_the_bead_time_budget():
    assert driver.default_run_time(5000) == 2000.0
    assert driver.default_run_time(50000) == 200.0
    assert driver.default_run_time(10**7) == driver.MIN_RUN_TIME
    with pytest.raises(ValidationError):
        driver.default_run_time(0)


def test_seeds_differ_between_runs_and_fit_lammps():
    seeds = {
        driver.langevin_seed(1, replica, step, strain)
        for replica in range(4)
        for step in (0, 30000)
        for strain in range(5)
    }
    assert len(seeds) == 40
    assert all(0 < seed <= MAX_SEED for seed in seeds)
    # a production of a thermal history has seeds of its own, stage by stage
    staged = {driver.langevin_seed(1, 0, 0, 0, stage) for stage in (None, 0, 1)}
    assert len(staged) == 3
    assert driver.langevin_seed(1, 2, 500, 3) == 347471017  # the scheme, pinned
    assert driver.SEED_SCHEME.endswith(_run.SEED_STAGE)
    with pytest.raises(ValidationError, match="seed"):
        driver.langevin_seed(1, -2, 500, 3)


@given(
    st.integers(0, 2**32 - 1),
    st.integers(0, 999),
    st.integers(0, 10**7),
    st.integers(0, 8),
    st.one_of(st.none(), st.integers(0, 20)),
)
def test_a_seed_is_the_numpy_stream_of_its_key(root, replica, step, strain, stage):
    """Oracle: SEED_SCHEME written out with NumPy, and LAMMPS's bounds."""
    key = (replica, step, strain) if stage is None else (replica, step, strain, stage)
    word = np.random.SeedSequence(root, spawn_key=key).generate_state(1)[0]
    seed = driver.langevin_seed(root, replica, step, strain, stage)
    assert seed == int(word) % MAX_SEED + 1
    assert 1 <= seed <= MAX_SEED


# ============================================================
# the LAMMPS file and the analysis of its logs
# ============================================================


@pytest.mark.parametrize("model", MELT_MODELS)
def test_every_lammps_variable_is_passed_by_the_driver(tmp_path, model):
    """response.in with the model's forcefield.in in place of its include."""
    text = with_model_forcefield((HERE / "response.in").read_text(), model)
    assert "bond_style" in text
    code = "\n".join(line.split("#")[0] for line in text.split("\n"))
    defined = set(re.findall(r"^\s*variable\s+(\w+)\s", code, re.MULTILINE))
    used = set(re.findall(r"\$\{(\w+)\}", code))
    production = runset.productions(make_run_set(tmp_path / "set", model=model))[0]
    forcefield = runset.forcefield_variables(production, 1.5, driver.LAMMPS_VARIABLES)
    assert not set(forcefield) & set(driver.LAMMPS_VARIABLES)
    assert used <= defined | {*driver.LAMMPS_VARIABLES, *forcefield}, used
    assert set(driver.LAMMPS_VARIABLES) <= used


# ----- npt.in, the constant-pressure cross-check -----


def _commands_of(path, prefixes):
    """Return the lines of a LAMMPS file that start with one of prefixes,
    single-spaced, comments dropped."""
    lines = [
        " ".join(line.split("#")[0].split()) for line in path.read_text().split("\n")
    ]
    return [line for line in lines if line.startswith(prefixes)]


def test_npt_in_restores_the_frame_and_logs_as_response_in():
    """The same restore, force field and thermo lines; no rescaling."""
    shared = ("units", "atom_style", "boundary", "read_data", "read_dump", "include",
              "reset_timestep", "timestep", "thermo")  # fmt: skip
    npt = _commands_of(HERE / "npt.in", shared)
    assert npt == _commands_of(HERE / "response.in", shared)
    text = (HERE / "npt.in").read_text()
    assert "change_box" not in text and "${eps}" not in text
    assert "fix         integrate" not in text  # nph integrates


def test_npt_in_holds_the_pressure_as_stage_in_does():
    """fix nph (Nose-Hoover/MTK) with a Langevin thermostat, never Berendsen:
    stage.in's two lines with its variable names replaced by npt.in's."""
    stage = _commands_of(STAGES / "stage.in", ("fix thermostat", "fix barostat"))
    stage = [
        line.replace("v_tnow", "${temp}").replace("${tstop}", "${temp}")
        for line in stage
    ]
    assert _commands_of(HERE / "npt.in", ("fix ",)) == stage
    commands = _commands_of(HERE / "npt.in", ("",))
    assert not [line for line in commands if "berendsen" in line.lower()]


# How LAMMPS heads the columns of the thermo keywords npt.in and response.in
# log (thermo.cpp of the stable release), lower-cased as read_log reads them.
LAMMPS_THERMO_HEADERS = {
    "step": "step", "time": "time", "temp": "temp", "press": "press",
    "pe": "poteng", "ebond": "e_bond", "eangle": "e_angle", "density": "density",
    "vol": "volume",
}  # fmt: skip


@pytest.mark.parametrize(
    ("name", "columns"),
    [("npt.in", driver.NPT_THERMO_COLUMNS), ("response.in", driver.THERMO_COLUMNS)],
)
def test_regression_D226_the_columns_read_are_the_ones_lammps_writes(name, columns):
    """D-226: the NPT analysis read a column "vol", which LAMMPS heads
    "Volume"; the stand-in for LAMMPS wrote "Vol", so only a real run failed.
    The nearby edge: response.in's columns, read the same way."""
    (style,) = _commands_of(HERE / name, ("thermo_style",))
    keywords = style.split()[2:]
    assert style.split()[1] == "custom"
    written = {LAMMPS_THERMO_HEADERS[keyword] for keyword in keywords}
    assert set(columns) <= written, set(columns) - written


NPT_KEYWORDS = _commands_of(HERE / "npt.in", ("thermo_style",))[0].split()[2:]


@given(st.sampled_from(NPT_KEYWORDS))
@example("vol")  # the repro
def test_the_driver_reads_an_npt_log_only_under_the_headers_lammps_writes(keyword):
    """D-226 through driver._thermo: a log headed as LAMMPS heads npt.in's
    keywords is read; one with a keyword's own name in place of its header
    is refused exactly when the driver reads that column under the header."""
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        heads = [LAMMPS_THERMO_HEADERS[k].capitalize() for k in NPT_KEYWORDS]
        row = " ".join("1.0" for _ in heads)
        log = "\n".join([" ".join(heads), row, row, CLOSED])
        (run / "log.lammps").write_text(log)
        thermo = driver._thermo(run, driver.NPT_THERMO_COLUMNS)
        assert set(driver.NPT_THERMO_COLUMNS) <= set(thermo)
        i = NPT_KEYWORDS.index(keyword)
        heads[i] = keyword.capitalize()
        (run / "log.lammps").write_text(
            log.replace(log.split("\n")[0], " ".join(heads))
        )
        header = LAMMPS_THERMO_HEADERS[keyword]
        if header != keyword and header in driver.NPT_THERMO_COLUMNS:
            with pytest.raises(FormatError, match=header):
                driver._thermo(run, driver.NPT_THERMO_COLUMNS)
        else:
            driver._thermo(run, driver.NPT_THERMO_COLUMNS)


@pytest.mark.parametrize("model", MELT_MODELS)
def test_every_npt_variable_is_passed_by_the_driver(tmp_path, model):
    text = with_model_forcefield((HERE / "npt.in").read_text(), model)
    code = "\n".join(line.split("#")[0] for line in text.split("\n"))
    defined = set(re.findall(r"^\s*variable\s+(\w+)\s", code, re.MULTILINE))
    used = set(re.findall(r"\$\{(\w+)\}", code))
    production = runset.productions(make_run_set(tmp_path / "set", model=model))[0]
    forcefield = runset.forcefield_variables(production, 1.5, driver.NPT_VARIABLES)
    assert not set(forcefield) & set(driver.NPT_VARIABLES)
    assert used <= defined | {*driver.NPT_VARIABLES, *forcefield}, used
    assert set(driver.NPT_VARIABLES) <= used
    assert "eps" not in driver.NPT_VARIABLES
    assert set(driver.NPT_VARIABLES) == {*driver.LAMMPS_VARIABLES, "press", "pdamp"} - {
        "eps"
    }


def test_the_force_field_is_the_one_of_production():
    """response.in must sample the ensemble the S(k) frames were drawn from.

    handover.in sets the force field by including forcefield.in of models/kg:
    the comparison is with the lines of that file in its place, and with
    the temperature and damping time a Kremer-Grest set is read with.
    """
    kg = PROTOCOLS / "handover.in"
    assert "forcefield.in" in kg.read_text()
    production = lammps_settings(with_kg_forcefield(kg.read_text()))
    assert len(production) == 13  # eleven of the force field and the two fixes
    response = with_model_forcefield((HERE / "response.in").read_text(), "kg")
    response = response.replace("${temp}", repr(runset.KG_TEMPERATURE))
    response = response.replace("${tdamp}", repr(runset.KG_DAMPING))
    assert lammps_settings(response) == production


@pytest.mark.parametrize("model", ["grest", "hsu_kremer"])
def test_the_force_field_is_the_one_of_a_switch_on_production(model):
    """For a model with a switch-on the production is stages/nvt.in: the same
    forcefield.in, fix nve and a Langevin thermostat at temp with tdamp."""
    production = lammps_settings(
        with_model_forcefield((STAGES / "nvt.in").read_text(), model)
    )
    assert "fix thermostat all langevin ${temp} ${temp} ${tdamp} ${lseed} zero yes" in (
        production
    )
    assert len(production) > 6
    response = with_model_forcefield((HERE / "response.in").read_text(), model)
    assert lammps_settings(response) == production


def test_the_frames_of_a_switch_on_production_hold_what_a_run_starts_from():
    """nvt.in dumps as production.in does: what response.in's read_dump reads,
    with steps counted from 0 at the start of the production."""
    wanted = "x y z ix iy iz vx vy vz"
    (read,) = re.findall(r"^read_dump .*$", (HERE / "response.in").read_text(), re.M)
    assert f"${{step}} {wanted} box yes" in read
    for name in ("nvt.in", "production.in"):
        text = (STAGES / name).read_text()
        (dump,) = re.findall(
            r"^dump\s+traj all custom 1 traj.lammpstrj (.*)$", text, re.M
        )
        assert dump == f"id mol type {wanted}", name
        assert "reset_timestep 0" in text and "run         ${nprod} upto" in text


def write_log(path, density, pressure, rows=40):
    """Write a thermo block whose pressure is constant after a first wrong row."""
    lines = ["Step Time Temp Press Density"]
    for i in range(rows):
        value = float(pressure) + (5.0 if i == 0 else 0.0)
        lines.append(f"{i * 10} {i * 0.1} 1.0 {value!r} {float(density)!r}")
    lines.append(CLOSED.rstrip())
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(lines) + "\n")


def test_analysis_recovers_the_equation_of_state_written_to_the_logs(tmp_path):
    """Logs with P = 5 + K x + 50 x^2, K differing by parent and by age."""
    strains = [-0.02, -0.01, 0.0, 0.01, 0.02]
    steps = [0, 1000]
    expected = np.empty((3, 2))
    for r in range(3):
        for a, step in enumerate(steps):
            modulus = 22.0 + 0.1 * r + 0.01 * a
            expected[r, a] = 1.0 / modulus
            for strain in strains:
                density = 0.85 * (1.0 + strain)
                x = np.log(density / 0.85)
                run = driver.run_directory(tmp_path, f"rep{r:03d}", step, strain)
                write_log(run / "log.lammps", density, 5.0 + modulus * x + 50 * x**2)
    replicas = [f"rep{r:03d}" for r in range(3)]
    result, checks = driver.analyse(tmp_path, replicas, steps, strains, discard=0.5)
    np.testing.assert_allclose(result.per_parent, expected, rtol=1e-9)
    assert len(checks) == 6
    assert checks[0]["replica"] == "rep000"
    np.testing.assert_allclose(
        [check["kappa_t"] for check in checks], expected.ravel(), rtol=1e-9
    )
    np.testing.assert_allclose(checks[0]["pressure"][2], 5.0, rtol=1e-12)
    # the two-point values carry the cubic error of the quadratic only
    np.testing.assert_allclose(
        checks[0]["two_point_kappa_t"], [expected[0, 0]] * 2, rtol=1e-3
    )


def test_analysis_refuses_an_unfinished_run(tmp_path):
    run = driver.run_directory(tmp_path, "rep000", 0, 0.0)
    run.mkdir(parents=True)
    (run / "log.lammps").write_text("Step Time Temp Press Density\n0 0 1 5 0.85\n")
    with pytest.raises(ValidationError, match="not finished"):
        driver.analyse(tmp_path, ["rep000"], [0], [0.0], discard=0.0)


def test_conventions_name_the_estimator():
    assert "ln(rho / rho0)" in conventions.KAPPA_T_RESPONSE
    assert "parents" in conventions.KAPPA_T_POOLING


def test_conventions_name_the_windows_and_the_cross_check():
    assert conventions.KAPPA_T_GLASSY_START < conventions.KAPPA_T_GLASSY_STOP
    assert conventions.KAPPA_T_GLASSY_STOP == driver.DISCARD  # the default discard
    # the glassy definition holds for any window: it names none (S4)
    assert "[T0, T1)" in conventions.KAPPA_T_GLASSY
    assert re.search(r"\b\d", conventions.KAPPA_T_GLASSY) is None
    assert "not evidence" in conventions.KAPPA_T_RELAXATION_TEST
    assert "cross-check only" in conventions.KAPPA_T_FLUCTUATION
    assert "never changes" in conventions.KAPPA_T_FLUCTUATION_CHECK
    for text in (conventions.KAPPA_T_GLASSY, conventions.KAPPA_T_FLUCTUATION):
        assert "[PILOT]" in text


COMMAND = [sys.executable, "-m", "polyequil.isothermal_compressibility.driver"]


@pytest.mark.parametrize("finished", [1, 0])
def test_the_command_refuses_a_set_with_one_replica(tmp_path, finished):
    """Exactly one finished replica, alone or beside an unfinished one."""
    set_dir = make_run_set(
        tmp_path / "set", replicas=[0, 1][: finished + 1], finished={(0, 1.0)}
    )
    done = subprocess.run(
        [*COMMAND, str(set_dir), "--lammps", "true"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode != 0
    assert "1 finished replica(s)" in done.stderr and "at least 2" in done.stderr
    assert "final.restart" in done.stderr


# ============================================================
# the command, with a stand-in for LAMMPS
# ============================================================

# Stands in for LAMMPS: writes the log of a melt with P = 5 + K ln(rho / rho0)
# at the thermostat's temperature times $FAKE_TEMPERATURE_FACTOR, and the
# variables it was given. K = $FAKE_MODULUS (default 20) plus
# $FAKE_AGE_SLOPE (default 0) times the step of the frame: the same in every
# parent; plus $FAKE_GLASSY_EXCESS (default 0) times exp(-t / $FAKE_GLASSY_TIME)
# (default 1 tau), a modulus that relaxes after the density step. Called
# with npt.in (no eps), it writes a log at the pressure press, with volumes
# drawn about 1000 with standard deviation $FAKE_NPT_SPREAD (default 5),
# seeded by lseed, and the thermostat's temperature but in the first row
# (+5). $FAKE_NPT_FAIL: it stops before the end; $FAKE_NPT_NO_VOLUME: no
# Volume column; $FAKE_NPT_NAN_TEMP: the last temperature is nan;
# $FAKE_NPT_DRIFT_IN: in a run whose datafile path holds it, the volume
# jumps by 40 halfway (a bias the correction flags).
# $FAKE_EXIT: a response run then exits with that status (default 0).
FAKE_LAMMPS = """#!{python}
import math, os, random, sys
start = sys.argv.index("-var")
v = dict(zip(sys.argv[start + 1::3], sys.argv[start + 2::3]))
dt, every = float(v["dt"]), int(v["thermoevery"])
temp = float(v["temp"]) * float(os.environ.get("FAKE_TEMPERATURE_FACTOR", "1"))
open("variables.txt", "w").write(repr(v))
if "eps" not in v:  # npt.in
    if os.environ.get("FAKE_NPT_FAIL"):
        sys.exit(1)
    draw = random.Random(int(v["lseed"]))
    spread = float(os.environ.get("FAKE_NPT_SPREAD", "5"))
    drifts = os.environ.get("FAKE_NPT_DRIFT_IN", "@") in v["datafile"]
    nsteps = int(v["nsteps"])
    head = "Step Time Temp Press Density"
    lines = [head if os.environ.get("FAKE_NPT_NO_VOLUME") else head + " Volume"]
    for k in range(0, nsteps + 1, every):
        press = float(v["press"]) + draw.gauss(0.0, 0.01)
        volume = 1000.0 + draw.gauss(0.0, spread)
        volume += (20.0 if 2 * k > nsteps else -20.0) if drifts else 0.0
        now = temp + 5.0 if k == 0 else temp  # the first row is discarded
        if os.environ.get("FAKE_NPT_NAN_TEMP") and k == nsteps:
            now = math.nan
        lines.append(f"{{k}} {{k * dt}} {{now}} {{press}} 0.85 {{volume}}")
    lines += ["Loop time of 1", "Total wall time: 0:00:00", ""]
    open("log.lammps", "w").write("\\n".join(lines))
    sys.exit(0)
eps = float(v["eps"])
modulus = float(os.environ.get("FAKE_MODULUS", "20"))
modulus += float(os.environ.get("FAKE_AGE_SLOPE", "0")) * int(v["step"])
excess = float(os.environ.get("FAKE_GLASSY_EXCESS", "0"))
relaxation = float(os.environ.get("FAKE_GLASSY_TIME", "1"))
rows = ["Step Time Temp Press Density"]
for k in range(0, int(v["nsteps"]) + 1, every):
    now = modulus + excess * math.exp(-k * dt / relaxation)
    press, density = 5 + now * math.log(1 + eps), 0.85 * (1 + eps)
    rows.append(f"{{k}} {{k * dt}} {{temp}} {{press}} {{density}}")
rows += ["Loop time of 1", "Total wall time: 0:00:00", ""]
open("log.lammps", "w").write("\\n".join(rows))
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
"""


@pytest.fixture
def fake(tmp_path):
    """Path of the stand-in for LAMMPS."""
    path = tmp_path / "fake_lammps"
    path.write_text(FAKE_LAMMPS.format(python=sys.executable))
    path.chmod(0o755)
    return path


def run_kappa(set_dir, fake, *arguments, env=None):
    command = [*COMMAND, str(set_dir), "--lammps", str(fake), "--discard", "1"]
    command += ["--run-time", "2", "--jobs", "2", *arguments]
    return subprocess.run(command, capture_output=True, text=True, env=env)


def test_a_kremer_grest_set_runs_as_its_production_did(tmp_path, fake):
    set_dir = make_run_set(tmp_path / "N20_k1.5_fjc")
    done = run_kappa(set_dir, fake)
    assert done.returncode == 0, done.stderr
    out = set_dir / "kappa_T"
    record = json.loads((out / "kappa_T.json").read_text())
    assert (record["model"], record["temperature"]) == ("kg", 1.0)
    assert "timestep" not in record  # one key for it: options.dt
    assert record["options"]["dt"] == 0.01 and record["options"]["ktheta"] == 1.5
    assert record["ages_tau"] == [0.0, 5.0, 10.0]  # steps 0, 500, 1000 of 0.01
    assert record["ages_since"] == "the end of the preparation"
    assert record["n_beads"] == SET_BEADS
    np.testing.assert_allclose(record["pooled"]["kappa_t"], 1 / 20, rtol=1e-3)
    assert record["temperature_check"] == {
        "mean": 1.0, "min": 1.0, "max": 1.0, "production": 1.0, "offset": 0.0,
        "tolerance": conventions.RESPONSE_TEMPERATURE_TOLERANCE,
        "within_tolerance": True,
    }  # fmt: skip
    assert record["checks"][0]["temperature_offset"] == [0.0] * 5
    passed = passed_variables(out)
    assert len(passed) == 4 * 3 * 5
    replica = (set_dir / "rep002").resolve()
    v = passed["rep002/age500/eps-0.01"]
    assert (v["temp"], v["tdamp"], v["dt"], v["ktheta"]) == (
        "1.0",
        "2.0",
        "0.01",
        "1.5",
    )
    assert v["datafile"] == str(replica / "initial.data")
    assert v["dumpfile"] == str(replica / "traj.lammpstrj")
    assert Path(v["model"]) == runset.MODELS / "kg"
    assert "tables" not in v
    assert "0 to run" in run_kappa(set_dir, fake).stdout
    assert "0 to run" in run_kappa(set_dir, fake, "--dt", "0.01").stdout
    assert "0 to run" in run_kappa(set_dir, fake, "--ktheta", "1.5").stdout


def old_result(out):
    """Rewrite kappa_T.json as it was before the model and temperature were
    recorded, in a folder of before options.json (D-039); return the path."""
    (out / "options.json").unlink()
    path = out / "kappa_T.json"
    record = json.loads(path.read_text())
    del record["model"], record["temperature"]
    path.write_text(json.dumps(record))
    return path


def test_a_result_made_before_the_model_was_recorded_is_still_the_sets(tmp_path, fake):
    """A set without any seeds.json is Kremer-Grest, given its stiffness; so
    is a result file without the keys added since."""
    set_dir = make_run_set(tmp_path / "old")
    for path in set_dir.glob("rep*/seeds.json"):
        path.unlink()
    refused = run_kappa(set_dir, fake)
    assert refused.returncode == 2 and "--ktheta" in refused.stderr
    assert run_kappa(set_dir, fake, "--ktheta", "1.5").returncode == 0
    record = json.loads((set_dir / "kappa_T" / "kappa_T.json").read_text())
    assert (record["model"], record["temperature"]) == ("kg", 1.0)
    assert record["options"]["dt"] == 0.01
    assert {v["tdamp"] for v in passed_variables(set_dir / "kappa_T").values()} == {
        "2.0"
    }
    old_result(set_dir / "kappa_T")
    assert "0 to run" in run_kappa(set_dir, fake, "--ktheta", "1.5").stdout


def test_regression_D052_an_old_result_file_is_a_kremer_grest_one(tmp_path, fake):
    """D-052: a kappa_T.json without model and temperature was accepted for a
    set of any model reached with --out.

    The nearby edge: a Grest set at T = 1 differs in the model alone.
    """
    kg = make_run_set(tmp_path / "kg")
    assert run_kappa(kg, fake).returncode == 0
    old_result(kg / "kappa_T")
    for temperature in (0.5, 1.0):
        other = make_run_set(
            tmp_path / f"grest{temperature}", model="grest",
            temperatures=[temperature], timestep=0.01,
        )  # fmt: skip
        refused = run_kappa(other, fake, "--out", str(kg / "kappa_T"))
        assert refused.returncode == 2, refused.stdout
        assert "other options" in refused.stderr and "'model': ('kg', 'grest')" in (
            refused.stderr
        )
    assert "0 to run" in run_kappa(kg, fake).stdout


def test_regression_D050_a_result_file_that_cannot_be_read_is_named(tmp_path, fake):
    """D-050: a truncated kappa_T.json gave a JSONDecodeError traceback.

    The nearby edge: a file that holds a JSON list.
    """
    set_dir = make_run_set(tmp_path / "set")
    assert run_kappa(set_dir, fake).returncode == 0
    (set_dir / "kappa_T" / "options.json").unlink()  # read only without it (D-039)
    for text in ("{oops", "[1, 2]"):
        (set_dir / "kappa_T" / "kappa_T.json").write_text(text)
        refused = run_kappa(set_dir, fake)
        assert refused.returncode == 2
        assert "Traceback" not in refused.stderr
        assert "kappa_T.json" in refused.stderr and "JSON object" in refused.stderr


def test_regression_D043_a_stiffness_that_is_not_finite_is_a_usage_error(
    tmp_path, fake
):
    """D-043: --ktheta nan was passed to LAMMPS and recorded; inf is the edge."""
    set_dir = make_run_set(tmp_path / "set")
    for value in ("nan", "inf"):
        refused = run_kappa(set_dir, fake, "--ktheta", value)
        assert refused.returncode == 2 and "--ktheta" in refused.stderr
    assert not (set_dir / "kappa_T").exists()


def test_regression_D047_a_stiffness_other_than_the_sets_is_refused(tmp_path, fake):
    """D-047: --ktheta 0 on a set made at kappa 1.5 ran, and was recorded.

    The nearby edges: the set's own value is accepted, and for Hsu-Kremer,
    whose forcefield.in takes no ktheta, the recorded option is the set's.
    """
    for model in ("grest", "hsu_kremer"):
        set_dir = make_run_set(tmp_path / model, model=model, kappa=1.5)
        refused = run_kappa(set_dir, fake, "--ktheta", "0")
        assert refused.returncode == 2
        assert "--ktheta 0 is not the bending stiffness" in refused.stderr
        assert not (set_dir / "kappa_T").exists()
        assert run_kappa(set_dir, fake, "--ktheta", "1.5").returncode == 0
        record = json.loads((set_dir / "kappa_T/T0.5/kappa_T.json").read_text())
        assert record["options"]["ktheta"] == 1.5


def test_regression_D048_a_model_variable_may_not_replace_the_commands(tmp_path, fake):
    """D-048: a recorded model variable named temp or dt reached LAMMPS in
    place of the command's; the nearby edge is a name that clashes with none."""
    set_dir = make_run_set(tmp_path / "grest", model="grest")
    for variables, clash in (({"temp": 9.9, "dt": 1.0}, True), ({"cut": 2.5}, False)):
        for path in set_dir.glob("rep*/seeds.json"):
            seeds = json.loads(path.read_text())
            seeds["model"]["variables"] = variables
            path.write_text(json.dumps(seeds))
        done = run_kappa(set_dir, fake)
        assert (done.returncode == 2) is clash, done.stderr
        assert ("['dt', 'temp']" in done.stderr) is clash
    passed = passed_variables(set_dir / "kappa_T" / "T0.5")
    assert {(v["temp"], v["dt"], v["cut"]) for v in passed.values()} == {
        ("0.5", "0.005", "2.5")
    }


def test_regression_D049_a_path_with_a_space_is_refused_before_lammps(tmp_path, fake):
    """D-049: a Kremer-Grest set under "with space/" failed inside LAMMPS, and
    a Grest set, which reads no table, was refused for its empty tables/.

    The nearby edge: a Hsu-Kremer set there is refused whether or not its
    tables are written, for its data file.
    """
    for model in ("kg", "grest", "hsu_kremer"):
        set_dir = make_run_set(tmp_path / "with space" / model, model=model)
        refused = run_kappa(set_dir, fake)
        assert refused.returncode == 2, model
        assert "white space" in refused.stderr and "initial.data" in refused.stderr
        assert not (set_dir / "kappa_T").exists()
    # --out may be anywhere: the runs are made in it, and name no path under it
    out = tmp_path / "with space" / "out"
    set_dir = make_run_set(tmp_path / "plain", model="grest")
    assert run_kappa(set_dir, fake, "--out", str(out)).returncode == 0


def test_regression_D051_unfinished_replicas_are_named(tmp_path, fake):
    """D-051: 2 of 4 replicas finished gave "2 parents" and nothing else.

    The nearby edge: a complete set prints no such line.
    """
    set_dir = make_run_set(tmp_path / "set", finished={(0, 1.0), (1, 1.0)})
    done = run_kappa(set_dir, fake)
    assert done.returncode == 0, done.stderr
    assert "not measured" in done.stdout and "rep002, rep003" in done.stdout
    record = json.loads((set_dir / "kappa_T" / "kappa_T.json").read_text())
    assert record["parents"] == ["rep000", "rep001"]
    whole = run_kappa(make_run_set(tmp_path / "whole"), fake)
    assert whole.returncode == 0 and "not measured" not in whole.stdout


def test_a_grest_set_runs_at_its_temperature_and_timestep(tmp_path, fake):
    set_dir = make_run_set(tmp_path / "grest", model="grest", temperatures=[0.5])
    done = run_kappa(set_dir, fake)
    assert done.returncode == 0, done.stderr
    out = set_dir / "kappa_T" / "T0.5"
    record = json.loads((out / "kappa_T.json").read_text())
    assert (record["model"], record["temperature"]) == ("grest", 0.5)
    assert record["options"]["dt"] == 0.005
    assert record["ages_tau"] == [0.0, 2.5, 5.0]  # steps 0, 500, 1000 of 0.005
    assert record["ages_since"] == "the start of the production at this temperature"
    assert record["temperature_check"]["within_tolerance"] is True
    passed = passed_variables(out)
    replica = (set_dir / "rep001").resolve()
    v = passed["rep001/age0/eps+0.02"]
    assert (v["temp"], v["tdamp"], v["dt"]) == ("0.5", "2.0", "0.005")
    assert v["datafile"] == str(replica / "initial.data")
    assert v["dumpfile"] == str(replica / "T0.5" / "traj.lammpstrj")
    assert Path(v["model"]) == runset.MODELS / "grest"
    assert v["tables"] == str(replica / "tables")
    # 600 steps of 0.005 cover the 1 + 2 tau asked for
    assert {
        len(read_log(run / "log.lammps")["step"]) for run in out.glob("rep*/*/*")
    } == {61}


def test_a_stepwise_set_is_measured_at_the_temperature_named(tmp_path, fake):
    set_dir = make_run_set(
        tmp_path / "hk", model="hsu_kremer", temperatures=[0.8, 0.6], timestep=0.004
    )
    refused = run_kappa(set_dir, fake)
    assert refused.returncode == 2
    assert "--temperature" in refused.stderr and "0.8, 0.6" in refused.stderr
    assert not (set_dir / "kappa_T").exists()
    unknown = run_kappa(set_dir, fake, "--temperature", "0.7")
    assert unknown.returncode == 2 and "0.8, 0.6" in unknown.stderr
    for temperature in ("0.6", "0.8"):
        done = run_kappa(set_dir, fake, "--temperature", temperature)
        assert done.returncode == 0, done.stderr
        out = set_dir / "kappa_T" / f"T{temperature}"
        record = json.loads((out / "kappa_T.json").read_text())
        assert record["temperature"] == float(temperature)
        assert record["model"] == "hsu_kremer"
        for v in passed_variables(out).values():
            assert (v["temp"], v["dt"]) == (temperature, "0.004")
            assert f"/T{temperature}/traj.lammpstrj" in v["dumpfile"]
            assert {name: v[name] for name in MODEL_VARIABLES["hsu_kremer"]} == {
                name: str(value)
                for name, value in MODEL_VARIABLES["hsu_kremer"].items()
            }
    # one output directory serves one temperature
    out = set_dir / "kappa_T" / "T0.6"
    mixed = run_kappa(set_dir, fake, "--temperature", "0.8", "--out", str(out))
    assert mixed.returncode == 2 and "other options" in mixed.stderr


def test_another_timestep_than_the_sets_is_refused(tmp_path, fake):
    set_dir = make_run_set(tmp_path / "grest", model="grest")
    refused = run_kappa(set_dir, fake, "--dt", "0.01")
    assert refused.returncode == 2 and "0.005" in refused.stderr
    assert run_kappa(set_dir, fake, "--dt", "0.005").returncode == 0


def test_a_temperature_off_the_sets_is_reported_and_changes_nothing(tmp_path, fake):
    """The thermostat's temperature is checked against the log, not trusted."""
    set_dir = make_run_set(tmp_path / "grest", model="grest", temperatures=[0.5])
    good = run_kappa(set_dir, fake, "--out", str(tmp_path / "good"))
    assert good.returncode == 0 and "WARNING" not in good.stdout
    env = os.environ | {"FAKE_TEMPERATURE_FACTOR": "1.05"}
    done = run_kappa(set_dir, fake, "--out", str(tmp_path / "hot"), env=env)
    assert done.returncode == 0, done.stderr
    assert "WARNING: the mean kinetic temperature" in done.stdout
    hot = json.loads((tmp_path / "hot" / "kappa_T.json").read_text())
    reference = json.loads((tmp_path / "good" / "kappa_T.json").read_text())
    check = hot["temperature_check"]
    assert check["within_tolerance"] is False and check["production"] == 0.5
    assert check["tolerance"] == conventions.RESPONSE_TEMPERATURE_TOLERANCE
    assert check["offset"] == pytest.approx(0.05, abs=1e-12)
    assert [check[key] for key in ("mean", "min", "max")] == pytest.approx([0.525] * 3)
    np.testing.assert_allclose(hot["checks"][0]["temperature_offset"], 0.05, atol=1e-12)
    assert hot["temperature"] == 0.5
    assert hot["kappa_t_by_parent_and_age"] == reference["kappa_t_by_parent_and_age"]


def test_regression_D084_kappa_t_json_is_strict_json(tmp_path, fake):
    """D-084: an age whose kappa_T differs from the last by the same amount in
    every parent (zero spread) wrote "t_against_last_age": [Infinity, ...].

    Each is now null with its status; the last age (t = 0) and the pooled
    keys the README reads are unchanged."""
    set_dir = make_run_set(tmp_path / "set")
    env = os.environ | {"FAKE_AGE_SLOPE": "0.01"}  # K = 20, 25, 30 at the ages
    done = run_kappa(set_dir, fake, env=env)
    assert done.returncode == 0, done.stderr
    record = strict_json((set_dir / "kappa_T" / "kappa_T.json").read_text())
    assert record["schema"] == driver.KAPPA_T_SCHEMA == 3
    per_age = record["per_age"]
    assert per_age["t_against_last_age"] == [None, None, 0.0]
    status = f"+inf: {driver.AGE_T_INFINITE}"
    assert per_age["t_against_last_age_status"] == [status, status, None]
    np.testing.assert_allclose(per_age["kappa_t"], [1 / 20, 1 / 25, 1 / 30], rtol=1e-3)
    assert set(record["pooled"]) == {"kappa_t", "standard_error"}
    assert record["ages_consistent"] is False and "t = +inf" in done.stdout


@given(compressibilities, st.floats(-0.005, 0.005))
@example([[0.05, 0.04, 0.03]] * 4, 0.0)  # the repro: zero spread at every age
@example([[0.045, 0.045, 0.045]] * 2, 0.0)  # nothing differs: t = 0
def test_the_per_age_record_is_strict_json(rows, shift):
    """Whatever pool_ages gives, the record of the ages is strict JSON and
    gives every t back."""
    kappa = np.array(rows)
    kappa[:, 0] += shift  # the same in every parent
    result = estimate.pool_ages(kappa)
    per_age = strict_json(json.dumps(driver._per_age(result), allow_nan=False))
    for t, value, status in zip(
        result.age_t,
        per_age["t_against_last_age"],
        per_age["t_against_last_age_status"],
        strict=True,
    ):
        assert _run.from_finite_or_null(value, status) == t


def without_options(out):
    """Make out an output directory of before D-039: no options.json, and a
    kappa_T.json without schema and with Infinity among its t values."""
    (out / "options.json").unlink()
    path = out / "kappa_T.json"
    record = json.loads(path.read_text())
    del record["schema"], record["per_age"]["t_against_last_age_status"]
    record["per_age"]["t_against_last_age"] = [np.inf, -np.inf, 0.0]
    path.write_text(json.dumps(record))
    assert "-Infinity" in path.read_text()
    return path


def test_regression_D039_options_are_recorded_before_the_first_run(tmp_path, fake):
    """D-039: after an invocation that left runs and no kappa_T.json, one
    with another --root-seed was accepted and recorded as the runs' seed.

    The nearby edges: the same options are accepted, and so is the run of
    before; options.json is written before LAMMPS starts."""
    set_dir = make_run_set(tmp_path / "set")
    out = set_dir / "kappa_T"
    dead = run_kappa(set_dir, Path(shutil.which("false")))  # every run fails
    assert dead.returncode == 1 and not (out / "kappa_T.json").exists()
    assert "FAILED" in dead.stderr and "FAILED" not in dead.stdout
    options = json.loads((out / "options.json").read_text())
    assert (options["model"], options["temperature"]) == ("kg", 1.0)
    assert set(driver.RECORDED_OPTIONS) < set(options)
    assert run_kappa(set_dir, fake).returncode == 0
    (out / "kappa_T.json").unlink()  # what an interrupted invocation leaves
    for other in (["--root-seed", "99"], ["--discard", "2"], ["--run-time", "3"]):
        refused = run_kappa(set_dir, fake, *other)
        assert refused.returncode == 2 and "other options" in refused.stderr
        assert "options.json" in refused.stderr
    again = run_kappa(set_dir, fake)
    assert again.returncode == 0 and "0 to run" in again.stdout


def test_an_old_kappa_t_folder_is_still_accepted(tmp_path, fake):
    """A folder of before D-039 and D-084 (no options.json; Infinity in
    kappa_T.json) is accepted with its own options and refused with others,
    and a re-run writes strict JSON and options.json."""
    set_dir = make_run_set(tmp_path / "set")
    out = set_dir / "kappa_T"
    assert run_kappa(set_dir, fake).returncode == 0
    without_options(out)
    refused = run_kappa(set_dir, fake, "--root-seed", "99")
    assert refused.returncode == 2 and "'root_seed': (20261209, 99)" in refused.stderr
    assert "kappa_T.json" in refused.stderr
    assert "Infinity" in (out / "kappa_T.json").read_text()  # left as it was
    assert not (out / "options.json").exists()  # a refusal records nothing
    again = run_kappa(set_dir, fake)
    assert again.returncode == 0 and "0 to run" in again.stdout, again.stderr
    assert strict_json((out / "kappa_T.json").read_text())["schema"] == 3
    recorded = strict_json((out / "options.json").read_text())
    assert recorded["root_seed"] == 20261209 and recorded["model"] == "kg"


OPTIONS = {
    "ages": ["first", "mid", "last"], "strains": [-0.02, -0.01, 0.0, 0.01, 0.02],
    "run_time": 2.0, "discard": 1.0, "dt": 0.01, "ktheta": 1.5,
    "root_seed": 20261209,
}  # fmt: skip


@given(
    st.dictionaries(
        st.sampled_from(["root_seed", "discard", "run_time"]),
        st.sampled_from([99, 2.0, 3.0]),
    ),
    st.sets(st.sampled_from(["ages", "root_seed", "model"])),
)
@example({"root_seed": 99}, set())  # the repro: another --root-seed
def test_an_old_folder_accepts_exactly_the_options_of_its_kappa_t_json(
    tmp_path_factory, now, missing
):
    """A folder of before D-039 keeps the options its kappa_T.json records;
    an option it lacks (a key added later) is not compared, as before, and a
    missing model and temperature are Kremer-Grest's at T = 1 (D-052)."""
    out = tmp_path_factory.mktemp("kappa_T")
    old = {"options": dict(OPTIONS), "model": "kg", "temperature": 1.0}
    for name in missing:
        (old["options"] if name in OPTIONS else old).pop(name)
    (out / "kappa_T.json").write_text(json.dumps(old))
    plan = {"out": out, "options": OPTIONS | now, "model": "kg", "temperature": 1.0}
    plan["npt"] = {"npt_time": 0.0}  # no NPT runs
    if all(name in missing or OPTIONS[name] == now[name] for name in now):
        driver._record_options(plan)
        assert json.loads((out / "options.json").read_text())["model"] == "kg"
        driver._record_options(plan)  # and again, now from options.json
    else:
        with pytest.raises(ValidationError, match=r"kappa_T\.json .* other options"):
            driver._record_options(plan)
        assert not (out / "options.json").exists()
        driver._record_options(plan | {"options": OPTIONS})  # the runs' own


@given(
    st.sampled_from([ValidationError, FormatError, OSError]),
    st.text(st.characters(categories=["L", "N"]), min_size=1, max_size=20),
)
@example(ValidationError, "parent 0, age 0: bulk modulus -20.0 is not positive")
def test_a_failed_analysis_is_reported_and_names_the_set(error, message):
    """Whatever package error the analysis raises, the set is reported as
    failed on stderr, naming it, and nothing is raised (D-145)."""
    plan = {"unfinished": "", "productions": [], "steps": [], "nsteps": 1}
    plan |= {"temperature": 1.0, "options": {"strains": []}, "npt": {"npt_time": 0}}
    plan["out"] = Path("SET", "kappa_T")  # not there: nothing to remove
    stderr, stdout = io.StringIO(), io.StringIO()
    with (
        mock.patch.object(driver, "_report", side_effect=error(message)),
        contextlib.redirect_stderr(stderr),
        contextlib.redirect_stdout(stdout),
    ):
        assert driver._run_set(Path("SET"), plan, [], jobs=1) is False
    assert stderr.getvalue().startswith("SET: ") and message in stderr.getvalue()


def test_regression_D040_a_kappa_t_folder_in_use_is_refused(tmp_path, fake):
    """D-040: two invocations on one folder both ran every run.

    The test holds the folder's lock as a first invocation would: the second
    is refused before it starts a run or records its options, with status 1
    as for any set that fails (D-147)."""
    set_dir = make_run_set(tmp_path / "set")
    out = set_dir / "kappa_T"
    with _run.output_lock(out):
        refused = run_kappa(set_dir, fake)
    assert refused.returncode == 1 and "in use" in refused.stderr
    assert sorted(path.name for path in out.iterdir()) == [".lock"]
    assert run_kappa(set_dir, fake).returncode == 0  # released at the end


def test_regression_D145_an_analysis_that_fails_is_reported_without_a_traceback(
    tmp_path, fake
):
    """D-145: a set whose runs give a modulus that is not positive ended the
    command with a ValidationError traceback, and the sets after it were not
    measured.

    The nearby edge: the next set is still measured, and the status is 1."""
    bad, good = make_run_set(tmp_path / "bad"), make_run_set(tmp_path / "good")
    text = fake.read_text().replace(
        "rows = [", "modulus *= -1 if '/bad/' in v['datafile'] else 1\nrows = ["
    )
    assert text != fake.read_text()
    fake.write_text(text)
    done = run_kappa(bad, fake)
    assert done.returncode == 1 and "Traceback" not in done.stderr
    assert "not positive" in done.stderr and str(bad) in done.stderr
    command = [*COMMAND, str(bad), str(good), "--lammps", str(fake)]
    command += ["--discard", "1", "--run-time", "2"]
    both = subprocess.run(command, capture_output=True, text=True)
    assert both.returncode == 1 and "Traceback" not in both.stderr
    assert (good / "kappa_T" / "kappa_T.json").exists()
    assert not (bad / "kappa_T" / "kappa_T.json").exists()


@given(
    st.sampled_from([*driver.RECORDED_OPTIONS, *driver.RECORDED_STATE]),
    st.sampled_from([99, 2.5, "grest", ["last"], [0.0, 0.03]]),
)
@example("root_seed", 99)  # the repro of D-039: 20261209 -> 99
def test_recorded_options_refuse_any_change(tmp_path_factory, name, value):
    """D-039, generalized: once options.json is written (no kappa_T.json),
    any change of a recorded option, the model or the temperature is refused
    naming options.json, and the unchanged plan is accepted."""
    out = tmp_path_factory.mktemp("kappa_T")
    plan = {"out": out, "options": dict(OPTIONS), "model": "kg", "temperature": 1.0}
    plan["npt"] = {"npt_time": 0.0}  # no NPT runs
    driver._record_options(plan)
    changed = {**plan, "options": dict(OPTIONS)}
    (changed["options"] if name in OPTIONS else changed)[name] = value
    with pytest.raises(ValidationError, match=r"options\.json"):
        driver._record_options(changed)
    driver._record_options(plan)  # the runs' own


def test_regression_D146_logs_the_fit_cannot_use_are_reported(tmp_path, fake):
    """D-146: a log without a Press column ended in a KeyError traceback, and
    runs whose two-point modulus is 0 in a ZeroDivisionError one: D-145
    caught only package errors.

    Both are now package errors reported naming the set, with status 1."""
    set_dir = make_run_set(tmp_path / "set")
    flat = run_kappa(set_dir, fake, env=os.environ | {"FAKE_MODULUS": "0"})
    assert flat.returncode == 1 and "Traceback" not in flat.stderr, flat.stderr
    # equal pressures fit to a modulus of 0 or, after rounding (Linux BLAS),
    # to about -3e-14: either refusal names the set
    refusals = ("two-point bulk modulus", "is not positive")
    assert any(refusal in flat.stderr for refusal in refusals), flat.stderr
    assert str(set_dir) in flat.stderr
    fake.write_text(fake.read_text().replace("Temp Press Density", "Temp Pzz Density"))
    other = run_kappa(set_dir, fake, "--out", str(tmp_path / "other"))
    assert other.returncode == 1 and "Traceback" not in other.stderr, other.stderr
    assert "no thermo column press" in other.stderr and "log.lammps" in other.stderr


THERMO = ("Step", "Time", "Temp", "Press", "Density")


def response_logs(out, modulus, columns=THERMO):
    """Write finished logs of one parent at one age with P = 5 + K ln(1 + eps)
    and the given thermo columns; return the runs and the strains."""
    strains = [-0.01, 0.0, 0.01]
    runs = [driver.run_directory(out, "rep000", 0, s) for s in strains]
    for run, strain in zip(runs, strains, strict=True):
        run.mkdir(parents=True, exist_ok=True)
        press, density = 5 + modulus * math.log1p(strain), 0.85 * (1 + strain)
        rows = [" ".join(columns)]
        for k in range(0, 300, 10):
            value = dict(zip(THERMO, (k, k * 0.01, 1.0, press, density), strict=True))
            rows.append(" ".join(repr(value[name]) for name in columns))
        (run / "log.lammps").write_text("\n".join([*rows, CLOSED]))
    return runs, strains


@given(st.sets(st.sampled_from(THERMO[1:]), min_size=1))
@example({"Press"})  # the repro: no pressure column
def test_a_log_missing_a_column_is_a_format_error(tmp_path_factory, missing):
    """D-146: whichever column the fit reads is missing, a FormatError names
    the log and the column."""
    out = tmp_path_factory.mktemp("kappa_T")
    columns = [name for name in THERMO if name not in missing]
    runs, strains = response_logs(out, 20.0, columns)
    with pytest.raises(FormatError, match=r"log\.lammps: no thermo column") as error:
        driver._fit_runs(runs, strains, discard=1.0)
    assert min(missing).lower() in str(error.value)


@given(st.integers(-50, 50))
@example(0)  # the repro: the pressure does not change with the density
def test_the_two_point_kappa_t_is_one_over_the_modulus_or_refused(
    tmp_path_factory, modulus
):
    """D-146: the two-point kappa_T is 1 / K, and never a ZeroDivisionError.

    Equal pressures (K = 0) fit to exactly 0, which is refused, or, after
    rounding that depends on the platform's BLAS, to a K near 0 whose
    inverse is passed on as a check value."""
    out = tmp_path_factory.mktemp("kappa_T")
    runs, strains = response_logs(out, float(modulus))
    if modulus == 0:
        refusal = None
        try:
            record = driver._fit_runs(runs, strains, discard=1.0)
        except ValidationError as exc:
            refusal = str(exc)
        if refusal is None:  # a K near 0, not 0: its inverse is passed on
            assert abs(record["two_point_kappa_t"][0]) > 1e12
        else:
            assert re.search(r"two-point bulk modulus .* is 0", refusal)
    else:
        record = driver._fit_runs(runs, strains, discard=1.0)
        assert record["two_point_kappa_t"] == pytest.approx([1 / modulus], rel=1e-6)


def test_regression_D146_an_exact_zero_two_point_modulus_is_refused(tmp_path):
    """D-146: a two-point modulus of exactly 0 was a ZeroDivisionError.

    The fit is made to return exactly 0, so that the test does not depend
    on how the platform rounds a fit of equal pressures."""
    runs, strains = response_logs(tmp_path, 0.0)
    with (
        mock.patch.object(driver, "bulk_modulus", return_value=0.0),
        pytest.raises(ValidationError, match=r"two-point bulk modulus .* is 0"),
    ):
        driver._fit_runs(runs, strains, discard=1.0)


def test_regression_D147_a_folder_in_use_does_not_stop_the_other_sets(tmp_path, fake):
    """D-147: a set whose folder was in use stopped the command (argparse
    error, status 2), and the sets after it were not measured.

    It is now reported naming the set, the next set is measured, status 1."""
    busy, free = make_run_set(tmp_path / "busy"), make_run_set(tmp_path / "free")
    command = [*COMMAND, str(busy), str(free), "--lammps", str(fake)]
    command += ["--discard", "1", "--run-time", "2"]
    with _run.output_lock(busy / "kappa_T"):
        done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 1 and "Traceback" not in done.stderr
    assert f"{busy}: " in done.stderr and "in use" in done.stderr
    assert (free / "kappa_T" / "kappa_T.json").exists()


@given(st.lists(st.booleans(), min_size=1, max_size=4))
@example([True, False])  # the repro: the first folder in use
def test_every_free_set_is_measured_whichever_are_in_use(tmp_path_factory, busy):
    """D-147: main measures every set whose folder is free, names each one in
    use on stderr, and exits 1 exactly when one was."""
    root = tmp_path_factory.mktemp("sets")
    sets = [root / f"set{i}" for i in range(len(busy))]
    measured = []

    def plan(a, set_dir):
        return {"out": set_dir / "kappa_T"}

    def run_set(set_dir, plan, todo, jobs):
        measured.append(set_dir)
        return True

    stderr = io.StringIO()
    with contextlib.ExitStack() as held:
        for set_dir, locked in zip(sets, busy, strict=True):
            if locked:
                held.enter_context(_run.output_lock(set_dir / "kappa_T"))
        held.enter_context(mock.patch.object(driver, "_plan", plan))
        held.enter_context(mock.patch.object(driver, "_record_options"))
        held.enter_context(mock.patch.object(driver, "_commands", return_value=[]))
        held.enter_context(mock.patch.object(driver, "_run_set", run_set))
        held.enter_context(contextlib.redirect_stderr(stderr))
        # a program that is found: the LAMMPS is checked first (D-107)
        argv = [*map(str, sets), "--lammps", sys.executable]
        if any(busy):
            with pytest.raises(SystemExit, match="1"):
                driver.main(argv)
        else:
            driver.main(argv)
    assert measured == [s for s, locked in zip(sets, busy, strict=True) if not locked]
    for set_dir, locked in zip(sets, busy, strict=True):
        assert (f"{set_dir}: " in stderr.getvalue()) is locked


def test_regression_D148_runs_of_unknown_options_are_refused(tmp_path, fake):
    """D-148: a folder an old invocation left with runs but neither
    options.json nor kappa_T.json was accepted under any options, which were
    then recorded as the runs'.

    It is now refused, whatever the options; the nearby edge: an empty folder
    is accepted."""
    set_dir = make_run_set(tmp_path / "set")
    out = set_dir / "kappa_T"
    assert run_kappa(set_dir, fake).returncode == 0
    (out / "options.json").unlink()
    (out / "kappa_T.json").unlink()
    for other in ([], ["--root-seed", "99"]):
        refused = run_kappa(set_dir, fake, *other)
        assert refused.returncode == 2 and "unknown options" in refused.stderr
        assert not (out / "options.json").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert run_kappa(set_dir, fake, "--out", str(empty)).returncode == 0


@given(
    st.lists(st.sampled_from(["rep000", "rep001", "rep017"]), unique=True),
    st.booleans(),
)
@example(["rep000"], False)  # the repro: runs, no records
def test_options_are_recorded_only_where_no_runs_are_unaccounted_for(
    tmp_path_factory, replicas, locked
):
    """D-148: without options.json or kappa_T.json, the options are recorded
    exactly when OUT holds no rep* directory; the lock file is not a run."""
    out = tmp_path_factory.mktemp("kappa_T")
    for name in replicas:
        (out / name / "age0").mkdir(parents=True)
    if locked:
        (out / _run.LOCK).touch()
    plan = {"out": out, "options": dict(OPTIONS), "model": "kg", "temperature": 1.0}
    plan["npt"] = {"npt_time": 0.0}  # no NPT runs
    if replicas:
        with pytest.raises(ValidationError, match="unknown options") as error:
            driver._record_options(plan)
        assert min(replicas) in str(error.value)
        assert not (out / "options.json").exists()
    else:
        driver._record_options(plan)
        assert (out / "options.json").exists()


def test_regression_D149_a_failed_re_run_leaves_no_kappa_t_json(tmp_path, fake):
    """D-149: a re-run whose runs failed left the kappa_T.json of before,
    which no longer described the runs in the folder.

    It is now removed when the set is taken up; the nearby edge: a re-run
    that succeeds writes it again."""
    set_dir = make_run_set(tmp_path / "set")
    out = set_dir / "kappa_T"
    assert run_kappa(set_dir, fake).returncode == 0
    log = driver.run_directory(out, "rep000", 0, 0.0) / "log.lammps"
    assert log.exists()
    log.unlink()
    dead = run_kappa(set_dir, Path(shutil.which("false")))
    assert dead.returncode == 1 and not (out / "kappa_T.json").exists()
    assert run_kappa(set_dir, fake).returncode == 0
    assert (out / "kappa_T.json").exists()


@given(st.booleans(), st.booleans())
@example(False, True)  # the repro: a run failed
def test_kappa_t_json_exists_exactly_after_a_set_that_succeeded(
    tmp_path_factory, runs_finish, analysis_succeeds
):
    """D-149: whatever fails, kappa_T.json after _run_set is this
    invocation's, or there is none."""
    out = tmp_path_factory.mktemp("kappa_T")
    (out / "kappa_T.json").write_text("{}")  # the record of before

    def report(plan):
        if not analysis_succeeds:
            raise ValidationError("refused")
        (out / "kappa_T.json").write_text('{"schema": 2}')

    plan = {"out": out, "unfinished": "", "productions": [], "steps": [], "nsteps": 1}
    plan |= {"temperature": 1.0, "options": {"strains": []}, "npt": {"npt_time": 0}}
    with (
        mock.patch.object(driver, "_run", return_value=runs_finish),
        mock.patch.object(driver, "_report", report),
        contextlib.redirect_stderr(io.StringIO()),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        ok = driver._run_set(out, plan, [(out, [])], jobs=1)
    assert ok is (runs_finish and analysis_succeeds)
    path = out / "kappa_T.json"
    assert path.exists() is ok
    assert not ok or json.loads(path.read_text()) == {"schema": 2}


def planned_seeds(set_dir, *arguments):
    """Seed of every run the command would make, by (replica, step, strain index)."""
    a = driver._parser().parse_args([str(set_dir), "--lammps", "lmp", *arguments])
    plan = driver._plan(a, set_dir)
    strains = plan["options"]["strains"]
    seeds = {}
    for run, command in driver._commands(a, plan):
        values = lammps_variables(command)
        key = (run.parts[-3], int(values["step"]), strains.index(float(values["eps"])))
        seeds[key] = int(values["lseed"])
    return seeds


def test_regression_D038_seeds_follow_the_replica_number(tmp_path):
    """D-038: a replica that finishes later does not change the others' seeds.

    The seeds came from a parent's place among the finished replicas, so the
    runs of rep002 and rep003 had other seeds once rep001 was there, and a
    rerun mixed runs of both numberings.
    """
    finished = {(0, 1.0), (2, 1.0), (3, 1.0)}
    set_dir = make_run_set(tmp_path / "set", finished=finished)
    before = planned_seeds(set_dir)
    assert len(before) == 3 * 3 * 5
    root = driver._parser().get_default("root_seed")
    for (name, step, strain), seed in before.items():
        number = int(name.removeprefix("rep"))
        assert seed == driver.langevin_seed(root, number, step, strain), name
    (set_dir / "rep001" / "final.restart").write_bytes(b"")
    after = planned_seeds(set_dir)
    assert len(after) == 4 * 3 * 5
    assert {key: after[key] for key in before} == before
    # the nearby edge: a complete set has the seeds it had before the fix
    assert after["rep003", 500, 4] == driver.langevin_seed(root, 3, 500, 4)
    assert len(set(after.values())) == len(after)


@example([0, 2, 3], "kg")
@given(
    st.lists(st.integers(0, 60), min_size=2, max_size=5, unique=True),
    st.sampled_from(MELT_MODELS),
)
def test_a_seed_depends_on_the_replica_s_number_and_stage_alone(numbers, model):
    """Generalizes D-038: whichever replicas are finished, each keeps its seeds;
    for a thermal history the stage's index is part of the key."""
    temperatures = [0.8, 0.6]
    with tempfile.TemporaryDirectory() as tmp:
        set_dir = make_run_set(
            Path(tmp) / "set", model=model, replicas=numbers, temperatures=temperatures
        )
        arguments = [] if model == "kg" else ["--temperature", "0.6"]
        seeds = planned_seeds(set_dir, "--root-seed", "7", *arguments)
    stage = None if model == "kg" else 1
    assert len(seeds) == len(numbers) * 3 * 5
    for (name, step, strain), seed in seeds.items():
        number = int(name.removeprefix("rep"))
        assert seed == driver.langevin_seed(7, number, step, strain, stage)


# ============================================================
# the glassy window and the NPT cross-check, with a stand-in for LAMMPS
# ============================================================

# The keys of a kappa_T.json of schema 2; schema 3 only adds keys.
SCHEMA_2_KEYS = {
    "schema", "quantity", "pooling", "model", "temperature", "options",
    "seed_scheme", "n_beads", "parents", "parent_count", "ages_tau", "ages_since",
    "steps", "kappa_t_by_parent_and_age", "per_age", "pooled", "ages_consistent",
    "age_significance", "temperature_check", "checks",
}  # fmt: skip
NPT = ["--npt-time", "2", "--npt-damping", "0.1"]
NPT_DIR = "npt_t2_p0.1"  # the folder of NPT's runs, named by their options


def with_env(**values):
    return os.environ | {name: str(value) for name, value in values.items()}


def kappa_record(set_dir, *parts):
    return strict_json(
        (set_dir.joinpath("kappa_T", *parts, "kappa_T.json")).read_text()
    )


def test_a_default_run_reports_no_npt_and_names_why_no_glassy_value(tmp_path, fake):
    """The runs (3 tau) end before the glassy window (10 to 50 tau): the
    record says so, and every key of schema 2 keeps its value."""
    set_dir = make_run_set(tmp_path / "set")
    done = run_kappa(set_dir, fake)
    assert done.returncode == 0, done.stderr
    out = set_dir / "kappa_T"
    record = kappa_record(set_dir)
    assert record["schema"] == driver.KAPPA_T_SCHEMA == 3
    assert set(record) >= SCHEMA_2_KEYS
    np.testing.assert_allclose(record["pooled"]["kappa_t"], 1 / 20, rtol=1e-3)
    assert record["npt"] == {"status": "not_requested"}
    assert not list(out.rglob("npt*"))
    glassy = record["glassy"]
    assert glassy["status"] == "not_measured"
    assert "fewer than two log rows in [10, 50) tau" in glassy["reason"]
    assert glassy["window_tau"] == [10.0, 50.0] and glassy["pilot"] is True
    assert glassy["definition"] == conventions.KAPPA_T_GLASSY
    assert record["relaxation_status"].startswith("not_tested: ")
    assert record["window_t"] is None and record["drift_t"] is None
    assert "glassy: no value" in done.stdout
    assert "npt_time" not in strict_json((out / "options.json").read_text())


def test_a_glassy_window_inside_the_runs_is_measured(tmp_path, fake):
    """One modulus in both windows: the glassy value is the late one, t = 0,
    and no relaxation is detected (never "relaxed"). The window is not a
    recorded option: another one re-analyses the same runs."""
    set_dir = make_run_set(tmp_path / "set")
    done = run_kappa(set_dir, fake, "--glassy-window", "0.2", "0.8")
    assert done.returncode == 0, done.stderr
    record = kappa_record(set_dir)
    glassy = record["glassy"]
    assert glassy["status"] == "measured" and glassy["window_tau"] == [0.2, 0.8]
    np.testing.assert_allclose(glassy["pooled"]["kappa_t"], 1 / 20, rtol=1e-9)
    assert np.shape(glassy["kappa_t_by_parent_and_age"]) == (4, 3)
    assert record["relaxation_status"] == "no_relaxation_detected"
    assert record["relaxation_test"] == conventions.KAPPA_T_RELAXATION_TEST
    assert record["window_t"] == 0.0 and record["drift_t"] == 0.0
    assert record["window_t_per_age"] == [0.0, 0.0, 0.0]
    assert record["detectable_relative_difference"] == 0.0
    assert record["glassy_minus_late"]["value"] == pytest.approx(0.0, abs=1e-12)
    assert len(record["checks"][0]["pressure_glassy"]) == 5
    assert np.shape(record["checks"][0]["pressure_halves"]) == (5, 2)
    assert "no relaxation detected" in done.stdout and "WARNING" not in done.stdout
    assert " relaxed" not in done.stdout
    again = run_kappa(set_dir, fake, "--glassy-window", "0.1", "0.5")
    assert again.returncode == 0 and "0 to run" in again.stdout, again.stderr


def test_the_window_means_are_those_of_the_log_rows(tmp_path, fake):
    """pressure_glassy is the mean over [T0, T1) and pressure_halves the means
    of the first and the second half of the rows t >= discard, oldest first:
    against a hand mean of one log whose pressure decays."""
    set_dir = make_run_set(tmp_path / "set")
    env = with_env(FAKE_GLASSY_EXCESS=20, FAKE_GLASSY_TIME=1)
    done = run_kappa(set_dir, fake, "--glassy-window", "0.3", "0.7", env=env)
    assert done.returncode == 0, done.stderr
    record = kappa_record(set_dir)
    log = read_log(
        driver.run_directory(set_dir / "kappa_T", "rep001", 500, 0.02) / "log.lammps"
    )
    time, press = log["time"], log["press"]
    check = next(
        c for c in record["checks"] if (c["replica"], c["step"]) == ("rep001", 500)
    )
    window = (time >= 0.3 - 1e-9) & (time < 0.7 - 1e-9)
    assert check["pressure_glassy"][4] == pytest.approx(press[window].mean(), rel=1e-12)
    kept = press[time >= 1.0 - 1e-9]
    half = kept.size // 2
    assert check["pressure_halves"][4] == pytest.approx(
        [kept[:half].mean(), kept[half:].mean()], rel=1e-12
    )
    assert check["pressure_drift"][4] < 0.0  # the modulus falls with time


def test_a_modulus_still_relaxing_is_detected(tmp_path, fake):
    """K = 20 + 20 exp(-t / 1 tau): the early window is stiffer, the late one
    drifts, the same in every parent (t infinite, written as null with its
    sign), and the command warns that the pooled value is a late-window one."""
    set_dir = make_run_set(tmp_path / "set")
    env = with_env(FAKE_GLASSY_EXCESS=20, FAKE_GLASSY_TIME=1)
    done = run_kappa(set_dir, fake, "--glassy-window", "0.1", "0.5", env=env)
    assert done.returncode == 0, done.stderr
    record = kappa_record(set_dir)
    assert record["glassy"]["pooled"]["kappa_t"] < record["pooled"]["kappa_t"]
    assert record["relaxation_status"].startswith("relaxation_detected: ")
    assert record["window_t"] is None
    assert record["window_t_status"].startswith("+inf: ")
    assert record["window_t_per_age_status"][0].startswith("+inf: ")
    assert record["glassy_minus_late"]["value"] < 0.0
    assert "WARNING: relaxation was detected between the windows" in done.stdout


def test_regression_D231_windows_that_overlap_give_no_verdict(tmp_path, fake):
    """D-231: --discard 0 --glassy-window 0.5 2.5 was accepted and reported
    the late window as relaxed, comparing a window with itself in part.

    An early window that ends after the discard gives not_tested (its value
    is still reported); one that starts inside the late window is refused."""
    set_dir = make_run_set(tmp_path / "set")
    done = run_kappa(set_dir, fake, "--glassy-window", "0.5", "2.5")
    assert done.returncode == 0, done.stderr
    record = kappa_record(set_dir)
    assert record["glassy"]["status"] == "measured"
    assert record["relaxation_status"].startswith("not_tested: the windows overlap")
    refused = run_kappa(set_dir, fake, "--glassy-window", "1", "2.5")
    assert refused.returncode == 2 and "inside the late window" in refused.stderr


@given(st.floats(0.0, 3.0), st.floats(0.05, 3.0))
@example(0.5, 2.0)  # the repro (with --discard 1): an overlap
def test_the_windows_are_disjoint_or_the_status_says_they_overlap(start, length):
    """D-231: for any window, either the glassy window ends by the discard,
    or the record says the windows overlap, or the window is refused."""
    a = driver._parser().parse_args(
        ["set", "--discard", "1", "--glassy-window", str(start), str(start + length)]
    )
    error = driver._window_error(a.glassy_window, a.discard)
    if start >= a.discard:
        assert error is not None and "inside the late window" in error
    else:
        assert error is None
        overlap = driver._windows_overlap(a.glassy_window, a.discard)
        assert overlap == (start + length > a.discard)


@pytest.mark.parametrize(
    "window", [["5", "1"], ["nan", "1"], ["-1", "2"], ["0", "inf"], ["0.5", "0.5"]]
)
def test_a_glassy_window_that_cannot_be_measured_is_a_usage_error(
    tmp_path, fake, window
):
    set_dir = make_run_set(tmp_path / "set")
    done = run_kappa(set_dir, fake, "--glassy-window", *window)
    assert done.returncode == 2 and "--glassy-window" in done.stderr


@pytest.mark.parametrize(
    "option",
    [["--npt-time", "-1"], ["--npt-time", "nan"], ["--npt-damping", "0", *NPT[:2]]],
)
def test_npt_options_that_cannot_be_run_are_usage_errors(tmp_path, fake, option):
    set_dir = make_run_set(tmp_path / "set")
    done = run_kappa(set_dir, fake, *option)
    assert done.returncode == 2 and option[0] in done.stderr


def test_an_npt_time_too_short_for_the_blocks_is_refused_before_any_run(tmp_path, fake):
    """D-229: --npt-time 0.2 made four runs whose analysis then failed (3
    volumes for 10 blocks). It is refused before anything runs: at dt 0.01
    and a row every 10 steps, 0.2 tau keeps 3 rows."""
    set_dir = make_run_set(tmp_path / "set")
    done = run_kappa(set_dir, fake, "--npt-time", "0.2", "--npt-damping", "0.1")
    assert done.returncode == 2 and "--npt-time" in done.stderr
    assert str(fluctuation.NPT_BLOCKS) in done.stderr
    assert not (set_dir / "kappa_T").exists()


def test_npt_damping_without_npt_time_is_named(tmp_path, fake):
    set_dir = make_run_set(tmp_path / "set")
    done = run_kappa(set_dir, fake, "--npt-damping", "3")
    assert done.returncode == 0, done.stderr
    assert "--npt-damping is ignored without --npt-time" in done.stderr


def test_npt_runs_start_at_each_parents_own_unstrained_pressure(tmp_path, fake):
    """One NPT run per parent at the last age, at the mean pressure of that
    parent's eps = 0 run, with its own seed and the production's thermostat;
    the check is reported beside kappa_T and changes none of it."""
    set_dir = make_run_set(tmp_path / "set")
    plain = run_kappa(set_dir, fake)
    assert plain.returncode == 0, plain.stderr
    out = set_dir / "kappa_T"
    before = kappa_record(set_dir)
    done = run_kappa(set_dir, fake, *NPT)
    assert done.returncode == 0, done.stderr
    record = kappa_record(set_dir)
    for key in ("pooled", "per_age", "kappa_t_by_parent_and_age"):
        assert record[key] == before[key]
    passed = passed_variables(out)
    npt = {name: v for name, v in passed.items() if name.endswith(NPT_DIR)}
    assert sorted(npt) == [f"rep{r:03d}/age1000/{NPT_DIR}" for r in range(4)]
    response_seeds = {v["lseed"] for name, v in passed.items() if name not in npt}
    for name, v in npt.items():
        replica = name.split("/")[0]
        check = next(
            c for c in record["checks"] if (c["replica"], c["step"]) == (replica, 1000)
        )
        assert float(v["press"]) == check["pressure"][2]  # eps = 0
        assert "eps" not in v and v["pdamp"] == "0.1" and v["step"] == "1000"
        assert (v["temp"], v["tdamp"]) == ("1.0", "2.0")  # the production's
        assert v["lseed"] not in response_seeds
        assert int(v["nsteps"]) == round((1.0 + 2.0) / 0.01)  # discard 1 tau
    assert len({v["lseed"] for v in npt.values()}) == 4
    result = record["npt"]
    assert result["status"] == "measured" and result["pilot"] is True
    assert (result["npt_time"], result["npt_damping"], result["step"]) == (
        2.0,
        0.1,
        1000,
    )
    assert result["discard"] == 1.0 and len(result["per_parent"]) == 4
    parent = result["per_parent"][0]
    assert parent["target_pressure"] == pytest.approx(5.0)
    assert abs(parent["pressure"] - 5.0) < 4.0 * parent["pressure_standard_error"]
    assert parent["temperature"] == 1.0  # the first row (+5) is discarded
    assert parent["kappa_t_standard_error"] > 0.0
    # volumes about 1000 with standard deviation 5 at T = 1: 25 / 1000
    assert result["pooled"]["kappa_t"] == pytest.approx(0.025, rel=0.2)
    against = result["against_late"]
    assert against["ratio"] == pytest.approx(0.5, rel=0.2)
    assert against["verdict"] == "inconsistent"
    assert against["ratio_standard_error"] > 0.0
    assert against["detectable_relative_difference"] > against["ratio_standard_error"]
    assert result["against_glassy"] == {"status": "not_measured"}
    assert "WARNING: the NPT cross-check differs from the late-window" in done.stdout
    again = run_kappa(set_dir, fake, *NPT)
    assert again.returncode == 0 and "0 to run" in again.stdout, again.stderr
    assert "4 NPT runs" in again.stdout and "0 to run" in again.stdout.split("NPT")[1]


def test_the_npt_discard_is_five_barostat_times_when_longer(tmp_path, fake):
    """--discard 1, --npt-damping 1: the NPT run drops 5 tau, not 1."""
    set_dir = make_run_set(tmp_path / "set")
    done = run_kappa(set_dir, fake, "--npt-time", "2", "--npt-damping", "1")
    assert done.returncode == 0, done.stderr
    npt = kappa_record(set_dir)["npt"]
    assert npt["discard"] == 5.0
    (v,) = {
        name: v
        for name, v in passed_variables(set_dir / "kappa_T").items()
        if name.startswith("rep000/") and "npt_" in name
    }.values()
    assert int(v["nsteps"]) == round((5.0 + 2.0) / 0.01)
    log = read_log(
        set_dir / "kappa_T" / "rep000" / "age1000" / "npt_t2_p1" / "log.lammps"
    )
    kept = log["volume"][log["time"] >= 5.0 - 1e-9]
    assert npt["per_parent"][0]["mean_volume"] == pytest.approx(
        kept[kept.size % fluctuation.NPT_BLOCKS :].mean(), rel=1e-12
    )


def test_npt_is_compared_with_the_last_age(tmp_path, fake):
    """K grows with the frame's step (FAKE_AGE_SLOPE), so only the last age's
    kappa_T, the age of the NPT runs, gives the recorded difference."""
    set_dir = make_run_set(tmp_path / "set")
    done = run_kappa(set_dir, fake, *NPT, env=with_env(FAKE_AGE_SLOPE=0.01))
    assert done.returncode == 0, done.stderr
    record = kappa_record(set_dir)
    late = np.array(record["kappa_t_by_parent_and_age"])[:, -1]
    npt = [parent["kappa_t"] for parent in record["npt"]["per_parent"]]
    assert record["npt"]["against_late"]["difference"] == pytest.approx(
        float(np.mean(np.array(npt) - late)), rel=1e-12
    )
    assert late == pytest.approx([1 / 30] * 4)


def test_npt_of_a_set_with_a_thermal_history(tmp_path, fake):
    """A Grest set at T = 0.5: kappa_T = <dV^2> / (T <V>) with T = 0.5, and the
    seed carries the production's stage."""
    set_dir = make_run_set(tmp_path / "set", model="grest", temperatures=(0.5,))
    done = run_kappa(set_dir, fake, *NPT)
    assert done.returncode == 0, done.stderr
    record = kappa_record(set_dir, "T0.5")
    parent = record["npt"]["per_parent"][1]
    expected = (parent["variance"] * (1.0 + parent["correction"])) / (
        0.5 * parent["mean_volume"]
    )
    assert parent["kappa_t"] == pytest.approx(expected, rel=1e-12)
    assert parent["temperature"] == 0.5
    passed = passed_variables(set_dir / "kappa_T" / "T0.5")
    v = passed[f"rep001/age1000/{NPT_DIR}"]
    production = runset.productions(set_dir, 0.5)[1]
    root = record["options"]["root_seed"]
    assert int(v["lseed"]) == driver.langevin_seed(
        root, 1, 1000, driver.NPT_SEED_INDEX, production.stage
    )


def test_npt_values_consistent_with_the_response_raise_no_warning(tmp_path, fake):
    """Volume spread sqrt(0.05 * 1000) = 7.07: kappa_T = 0.05, the response's."""
    set_dir = make_run_set(tmp_path / "set")
    env = with_env(FAKE_NPT_SPREAD=math.sqrt(50.0))
    long_npt = ["--npt-time", "30", "--npt-damping", "0.1"]  # 300 rows: a small bias
    done = run_kappa(set_dir, fake, *long_npt, "--glassy-window", "0.2", "0.8", env=env)
    assert done.returncode == 0, done.stderr
    record = kappa_record(set_dir)
    for against in ("against_late", "against_glassy"):
        check = record["npt"][against]
        assert check["ratio"] == pytest.approx(1.0, rel=0.15)
        assert check["verdict"] == "consistent"
    assert record["npt"]["all_bias_small"] is True
    assert "WARNING" not in done.stdout


def test_one_npt_run_with_a_large_bias_is_named(tmp_path, fake):
    """The volume of rep002 jumps halfway: its bias is not small, the others'
    is, and all_bias_small says not all are."""
    set_dir = make_run_set(tmp_path / "set")
    env = with_env(FAKE_NPT_DRIFT_IN="rep002")
    done = run_kappa(set_dir, fake, "--npt-time", "30", "--npt-damping", "0.1", env=env)
    assert done.returncode == 0, done.stderr
    npt = kappa_record(set_dir)["npt"]
    small = [parent["bias_small"] for parent in npt["per_parent"]]
    assert small == [True, True, False, True]
    assert npt["all_bias_small"] is False
    assert "WARNING: the finite-run bias of an NPT variance" in done.stdout


@pytest.mark.parametrize(
    ("variable", "reason"),
    [
        ("FAKE_NPT_NO_VOLUME", "no thermo column volume"),
        ("FAKE_NPT_NAN_TEMP", "finite"),
    ],
)
def test_an_npt_log_that_cannot_be_read_fails_the_check_not_kappa_t(
    tmp_path, fake, variable, reason
):
    """The check never changes a reported kappa_T: an NPT log without the
    volume, or with a temperature that is not finite (D-228), gives
    npt.status "failed" with the reason, and kappa_T.json is written."""
    set_dir = make_run_set(tmp_path / "set")
    assert run_kappa(set_dir, fake).returncode == 0
    before = kappa_record(set_dir)
    done = run_kappa(set_dir, fake, *NPT, env=with_env(**{variable: 1}))
    assert done.returncode == 0, done.stderr
    record = kappa_record(set_dir)
    assert record["npt"]["status"] == "failed" and reason in record["npt"]["reason"]
    assert record["pooled"] == before["pooled"]
    assert "WARNING: the NPT cross-check failed" in done.stdout


def npt_parent_with_nan_temperature(row):
    """Return _npt_parent's result for an NPT log of 31 rows (0.1 tau apart)
    whose temperature is nan at one row."""
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "rep000" / "age0" / "npt_t2_p0.1"
        run.mkdir(parents=True)
        rows = [f"{k} {k * 0.1} {'nan' if k == row else 1.0} 5.0 0.85 {1000 + k % 3}"
                for k in range(31)]  # fmt: skip
        text = "Step Time Temp Press Density Volume\n" + "\n".join(rows)
        (run / "log.lammps").write_text(text + "\n" + CLOSED)
        (run / driver.TARGET_PRESSURE).write_text("5.0\n")
        plan = {"out": Path(tmp), "steps": [0], "temperature": 1.0}
        plan["npt"] = {"npt_time": 2.0, "npt_damping": 0.1, "discard": 1.0}
        return driver._npt_parent(plan, "rep000")


def test_regression_D228_a_nan_temperature_in_an_npt_log_keeps_kappa_t():
    """D-228: a nan Temp in a finished NPT log ended the set with "a number
    is not finite" and no kappa_T.json: the temperature was averaged
    unchecked, and the strict writer refused the record."""
    with pytest.raises(ValidationError, match="finite"):
        npt_parent_with_nan_temperature(30)


@given(st.integers(0, 30))
@example(30)  # the repro: the last row
def test_a_nan_temperature_anywhere_in_an_npt_log_is_refused(row):
    """D-228: whichever row is nan, kept or discarded, the parent is refused
    with a ValidationError, which the record turns into status "failed"."""
    with pytest.raises(ValidationError, match="finite"):
        npt_parent_with_nan_temperature(row)


def test_regression_D229_npt_options_may_change_without_redoing_the_response(
    tmp_path, fake
):
    """D-229: other NPT options were refused for good ("use another --out"),
    so a run found too short could only be redone with every response run.
    NPT runs live in a folder named by their options: another --npt-time
    runs new NPT runs beside the old ones, and no response run."""
    set_dir = make_run_set(tmp_path / "set")
    out = set_dir / "kappa_T"
    assert run_kappa(set_dir, fake, *NPT).returncode == 0
    longer = run_kappa(set_dir, fake, "--npt-time", "3", "--npt-damping", "0.1")
    assert longer.returncode == 0, longer.stderr
    assert "0 to run, 2 at a time" in longer.stdout.split("\n")[0]  # responses
    assert "4 to run" in longer.stdout.split("NPT")[1]
    assert sorted(p.name for p in (out / "rep000" / "age1000").glob("npt_*")) == [
        "npt_t2_p0.1",
        "npt_t3_p0.1",
    ]
    assert kappa_record(set_dir)["npt"]["npt_time"] == 3.0
    assert "npt_time" not in strict_json((out / "options.json").read_text())


@given(st.floats(0.5, 1e4), st.floats(0.01, 100.0))
@example(2.0, 0.1)  # the repro's options
def test_npt_folders_of_other_options_are_other_folders(time, damping):
    """D-229: the folder is a function of the options alone, and two that
    differ in either give two folders."""
    a = driver.npt_directory(Path("out"), "rep000", 1000, time, damping)
    assert a == driver.npt_directory(Path("out"), "rep000", 1000, time, damping)
    assert a != driver.npt_directory(Path("out"), "rep000", 1000, time * 1.5, damping)
    assert a != driver.npt_directory(Path("out"), "rep000", 1000, time, damping * 1.5)
    assert a.parent == Path("out") / "rep000" / "age1000"


def test_a_re_run_without_npt_time_names_the_npt_runs_it_leaves_out(tmp_path, fake):
    set_dir = make_run_set(tmp_path / "set")
    assert run_kappa(set_dir, fake, *NPT).returncode == 0
    plain = run_kappa(set_dir, fake)
    assert plain.returncode == 0, plain.stderr
    assert kappa_record(set_dir)["npt"] == {"status": "not_requested"}
    assert "NOTE: NPT runs" in plain.stdout and NPT_DIR in plain.stdout


def test_the_target_pressure_is_the_one_the_npt_run_was_given(tmp_path, fake):
    """A response log redone after the NPT run finished: the record keeps the
    pressure the NPT run was started at, and names the present one."""
    set_dir = make_run_set(tmp_path / "set")
    out = set_dir / "kappa_T"
    assert run_kappa(set_dir, fake, *NPT).returncode == 0
    log = driver.run_directory(out, "rep000", 1000, 0.0) / "log.lammps"
    log.write_text(log.read_text().replace(" 5.0 0.85", " 5.5 0.85"))
    done = run_kappa(set_dir, fake, *NPT)
    assert done.returncode == 0 and "0 to run" in done.stdout, done.stderr
    parent = kappa_record(set_dir)["npt"]["per_parent"][0]
    assert parent["target_pressure"] == pytest.approx(5.0)
    assert parent["response_pressure"] == pytest.approx(5.5, rel=1e-3)


def test_an_infinite_npt_t_is_null_with_its_sign():
    check = fluctuation.compare_with_response([0.05, 0.06] * 2, [0.04, 0.05] * 2)
    record = driver._check_record(check)
    assert record["t"] is None and record["t_status"].startswith("+inf: ")
    assert record["verdict"] == "inconsistent"


def small_kg_set(tmp_path):
    """Make two replicas of 40 flexible chains of 20 beads at T = 1 (800 beads,
    200 tau of production); return the set's directory."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.models.kg",
        "--runs",
        str(tmp_path),
    ]
    command += ["--kappa", "0.0", "--replicas", "2", "--n-chains", "40"]
    command += ["--n-beads", "20", "--production-steps", "20000"]
    subprocess.run(command, check=True, capture_output=True)
    (set_dir,) = tmp_path.glob("N20_*")
    return set_dir


@pytest.mark.lammps
def test_protocol_runs_end_to_end_on_a_small_melt(tmp_path):
    """Two ages of two small flexible melts; kappa_T near the N = 50 pilot's
    0.045. At T = 1 the melt relaxes within the glassy window, so the glassy
    and the late-window values agree (with two parents the t has one degree
    of freedom, so their ratio is checked; 10 % is about 3 standard errors of
    the glassy value, 0.0015 of 0.046 in the validation run)."""
    set_dir = small_kg_set(tmp_path)
    command = [sys.executable, "-m", "polyequil.isothermal_compressibility.driver"]
    command += [str(set_dir), "--ages", "first", "last", "--run-time", "300"]
    done = subprocess.run(command, check=True, capture_output=True, text=True)
    record = json.loads((set_dir / "kappa_T" / "kappa_T.json").read_text())
    assert record["ages_tau"] == [0.0, 200.0]
    assert record["parent_count"] == 2
    assert np.shape(record["kappa_t_by_parent_and_age"]) == (2, 2)
    # 800 beads, 250 tau per density: each kappa_T is good to a few per cent
    assert 0.035 < record["pooled"]["kappa_t"] < 0.055
    assert "pooled" in done.stdout
    glassy = record["glassy"]
    assert glassy["status"] == "measured" and glassy["window_tau"] == [10.0, 50.0]
    ratio = glassy["pooled"]["kappa_t"] / record["pooled"]["kappa_t"]
    assert abs(ratio - 1.0) < 0.1, ratio
    assert record["npt"] == {"status": "not_requested"}
    again = subprocess.run(command, check=True, capture_output=True, text=True)
    assert "0 to run" in again.stdout


@pytest.mark.lammps
@pytest.mark.slow
def test_npt_cross_check_of_a_small_melt_agrees_with_the_response(tmp_path):
    """The NPT runs of two small flexible melts, 1000 tau each at the parents'
    own unstrained pressure: the volume-fluctuation kappa_T is within 25 % of
    the response value (about 3 standard errors of the ratio, 1.00 +- 0.06 in
    the validation run), each run held its target pressure (within 3 of its
    standard errors), and each run's finite-run bias is small.

    This checks that npt.in samples the NPT ensemble at the response's state
    point and that the driver reads it, on a melt above T_g. It does not show
    the response or the fluctuation value right to better than some 10 to
    20 % (two parents of 800 beads), nor anything below T_g, where the two
    need not agree.
    """
    set_dir = small_kg_set(tmp_path)
    command = [*COMMAND, str(set_dir), "--ages", "last", "--run-time", "300"]
    command += ["--npt-time", "1000"]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    record = strict_json((set_dir / "kappa_T" / "kappa_T.json").read_text())
    npt = record["npt"]
    assert npt["status"] == "measured" and npt["step"] == 20000
    for parent in npt["per_parent"]:
        assert parent["correction"] < fluctuation.NPT_MAX_CORRECTION, parent
        error = parent["pressure_standard_error"]
        assert 0.0 < error < 0.1 and math.isfinite(error)
        assert abs(parent["pressure"] - parent["target_pressure"]) < 3.0 * error
        assert parent["temperature"] == pytest.approx(1.0, rel=0.02)
    assert npt["all_bias_small"] is True
    pooled = npt["pooled"]
    assert pooled["standard_error"] > 0.0 and math.isfinite(pooled["standard_error"])
    assert npt["against_late"]["ratio"] == pytest.approx(1.0, rel=0.25)
    assert npt["against_late"]["verdict"].startswith("inconclusive")  # 2 parents
    run = driver.npt_directory(set_dir / "kappa_T", "rep000", 20000, 1000.0, 10.0)
    assert run.name == "npt_t1000_p10"
    log = (run / "log.lammps").read_text()
    assert "fix         barostat all nph iso" in log and "ERROR" not in log


# ============================================================
# the other models, in LAMMPS
# ============================================================

SMALL = ["--replicas", "4", "--production-steps", "10000"]
SHORT = ["--ages", "last", "--run-time", "60", "--discard", "20"]
# How many combined standard errors the response and the fluctuation values
# of kappa_T may differ by (docs/dev/testing.md section 3: a tolerance from
# standard errors). Both errors are from the scatter of four replicas, so
# they are themselves uncertain by some 40 %.
STANDARD_ERRORS = 5.0


def fluctuation_kappa_t(set_dir, stage, temperature):
    """<dV^2> / (<V> T) of the constant-pressure stage: mean and standard
    error over the replicas.

    The independent reference of design section 3, item 3: read from the
    volume.txt files stage.in wrote, not from anything the command computes.
    """
    values = []
    for path in sorted(set_dir.glob(f"rep*/{stage}/volume.txt")):
        variance = read_volume_halves(path)[2]
        values.append(variance / (read_volume(path)[0] * temperature))
    assert len(values) == 4
    return float(np.mean(values)), float(np.std(values, ddof=1) / np.sqrt(4))


def assert_consistent_with_fluctuations(record, set_dir, stage, temperature):
    """The pooled response kappa_T against the fluctuation value, within
    STANDARD_ERRORS standard errors of their difference.

    This is a consistency check of two estimates of one melt, each from four
    replicas. It is not sensitive to the errors a response run could make:
    in review, runs of the Grest set with the WCA force field gave 0.69 of
    the right kappa_T and runs at T = 1.0 instead of 0.7 gave 0.79, which
    the scatter of the fluctuation value (some 10 to 20 % of it, and biased
    low by the short averaging window) cannot tell apart. The force field
    and the temperature are guarded by the assertions on the log lines and
    on the logged temperature in the tests themselves.
    """
    kappa, error = record["pooled"]["kappa_t"], record["pooled"]["standard_error"]
    assert record["parent_count"] == 4
    assert np.isfinite(kappa) and kappa > 0.0 and error > 0.0
    reference, reference_error = fluctuation_kappa_t(set_dir, stage, temperature)
    tolerance = STANDARD_ERRORS * float(np.hypot(error, reference_error))
    assert abs(kappa - reference) < tolerance, (kappa, reference, tolerance)


@pytest.mark.lammps
@pytest.mark.slow
def test_kappa_t_of_a_small_grest_melt_matches_its_volume_fluctuations(tmp_path):
    """polyequil-grest makes four replicas at T = 0.7; the runs have the
    model's force field and the set's temperature (log lines, logged
    temperature), and kappa_T by response is consistent with the volume
    fluctuations of the constant-pressure stage
    (assert_consistent_with_fluctuations says what that does not show)."""
    history = ["--history", "isothermal", "--temperature", "0.7", "--hold-time", "200"]
    set_dir = make_set("grest", tmp_path, *SMALL, "--kappa", "0.0", *history)
    done = subprocess.run(
        [*COMMAND, str(set_dir), *SHORT], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    out = set_dir / "kappa_T" / "T0.7"
    record = json.loads((out / "kappa_T.json").read_text())
    assert (record["model"], record["temperature"]) == ("grest", 0.7)
    assert record["options"]["dt"] == 0.005
    assert record["ages_tau"] == [50.0]  # step 10000 of 0.005
    logged = np.array([check["temperature"] for check in record["checks"]])
    assert logged.shape == (4, 5)
    tolerance = conventions.RESPONSE_TEMPERATURE_TOLERANCE
    assert logged.mean() == pytest.approx(0.7, rel=tolerance)
    assert record["temperature_check"]["within_tolerance"] is True
    assert_consistent_with_fluctuations(record, set_dir, "T0.7", 0.7)
    log = (out / "rep000" / "age10000" / "eps+0" / "log.lammps").read_text()
    assert "pair_style  lj/cut 2.5" in log  # the model's force field, not WCA
    assert "langevin 0.7 0.7 2.0" in log and "ERROR" not in log


@pytest.mark.lammps
@pytest.mark.slow
def test_kappa_t_of_a_small_hsu_kremer_melt_at_one_step_of_a_stepwise_history(
    tmp_path,
):
    """polyequil-hsu-kremer cools four replicas to 0.8 and 0.6; kappa_T at
    0.6, with the model's tables and that temperature in the runs' logs."""
    history = ["--history", "stepwise", "--temperature", "0.6"]
    history += ["--temperature-step", "0.2", "--step-time", "100"]
    set_dir = make_set("hsu_kremer", tmp_path, *SMALL, "--kappa", "1.5", *history)
    command = [*COMMAND, str(set_dir), *SHORT]
    refused = subprocess.run(command, capture_output=True, text=True)
    assert refused.returncode == 2 and "--temperature: 0.8, 0.6" in refused.stderr
    done = subprocess.run(
        [*command, "--temperature", "0.6"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    out = set_dir / "kappa_T" / "T0.6"
    record = json.loads((out / "kappa_T.json").read_text())
    assert (record["model"], record["temperature"]) == ("hsu_kremer", 0.6)
    logged = np.array([check["temperature"] for check in record["checks"]])
    tolerance = conventions.RESPONSE_TEMPERATURE_TOLERANCE
    assert logged.mean() == pytest.approx(0.6, rel=tolerance)
    assert record["temperature_check"]["within_tolerance"] is True
    assert_consistent_with_fluctuations(record, set_dir, "T0.6", 0.6)
    log = (out / "rep001" / "age10000" / "eps-0.02" / "log.lammps").read_text()
    assert "pair_style  table linear 28001" in log and "ERROR" not in log
    assert "langevin 0.6 0.6 2.0" in log
    assert not (set_dir / "kappa_T" / "T0.8").exists()


# ----- C4: the Jensen bias of the pooled kappa_T (documented, not corrected) -----


@settings(max_examples=3, deadline=None)
@given(noise=st.floats(0.002, 0.05), seed=st.integers(0, 2**32 - 1))
def test_pooled_kappa_t_bias_is_the_relative_variance_of_one_parent(noise, seed):
    """E[mean_i 1/K_i] = (1/K)(1 + var(K_i)/K^2 + ...): it does not fall with M.

    K = 22.3 and P = 5 are the Kremer-Grest values at rho = 0.85; ``noise``
    is the standard deviation of one run-mean pressure. 30 000 parents
    resolve the bias; 5 standard errors plus the next order.
    """
    rng = np.random.default_rng(seed)
    modulus, parents = 22.3, 30_000
    strains = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    pressure = (
        5.0 + modulus * np.log1p(strains) + rng.normal(0.0, noise, (parents, 1, 5))
    )
    density = np.broadcast_to(0.85 * (1.0 + strains), (parents, 1, 5))
    result = estimate.kappa_T_from_response(strains, density, pressure)
    per_parent = np.asarray(result.per_parent)[:, 0]
    relative_variance = float(np.var(modulus * per_parent, ddof=1))
    bias = float(result.pooled.value) * modulus - 1.0
    error = float(result.pooled.error) * modulus
    assert abs(bias - relative_variance) < 5.0 * error + 3.0 * relative_variance**2
    assert bias < 0.01  # under 1 % of kappa_T even at 5 % noise in every pressure


# ============================================================
# the finished-run rule, the LAMMPS path (D-240, D-241, D-107)
# ============================================================


def test_regression_D240_a_response_run_that_exited_non_zero_is_not_analysed(
    tmp_path, fake
):
    """D-240: a run that wrote its whole log, then exited 3, was analysed with
    no message, as "Loop time of" was all the check read. It fails the set,
    is named, and is run again by the next invocation."""
    set_dir = make_run_set(tmp_path / "N20_k1.5_fjc", replicas=(0, 1))
    env = {**os.environ, "FAKE_EXIT": "3"}
    failed = run_kappa(set_dir, fake, "--ages", "first", env=env)
    assert failed.returncode == 1
    assert "LAMMPS exited with status 3" in failed.stderr
    assert not (set_dir / "kappa_T" / "kappa_T.json").exists()
    again = run_kappa(set_dir, fake, "--ages", "first")
    assert again.returncode == 0, again.stderr
    assert "10 to run" in again.stdout


def test_regression_D241_a_log_that_is_not_utf8_is_judged_not_raised(tmp_path):
    """D-241: one byte that is not UTF-8 raised UnicodeDecodeError out of the
    check; the nearby edge: the same log with the closing line is finished."""
    (tmp_path / "log.lammps").write_bytes(b"Loop time of 1\n\xff\n")
    assert not driver._finished(tmp_path)
    (tmp_path / "log.lammps").write_bytes(b"\xff\nTotal wall time: 0:00:01\n")
    assert driver._finished(tmp_path)


def test_regression_D107_a_relative_lammps_path_is_made_absolute(tmp_path, fake):
    """D-107: --lammps ./fake_lammps from its directory was not checked, and
    every run, started in its own directory, could not find it."""
    set_dir = make_run_set(tmp_path / "N20_k1.5_fjc", replicas=(0, 1))
    command = [*COMMAND, str(set_dir), "--lammps", "./fake_lammps", "--discard"]
    command += ["1", "--run-time", "2", "--ages", "first"]
    done = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr


def test_a_lammps_that_is_not_found_is_a_usage_error(tmp_path):
    set_dir = make_run_set(tmp_path / "N20_k1.5_fjc", replicas=(0, 1))
    command = [*COMMAND, str(set_dir), "--lammps", str(tmp_path / "no_lmp")]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 2 and "LAMMPS not found" in done.stderr
    assert not (set_dir / "kappa_T").exists()


def test_a_run_whose_end_was_not_seen_is_not_finished(tmp_path):
    """status.json says None from just before LAMMPS starts: a run whose
    driver was killed is never analysed, even with a complete log (D-240);
    the nearby edges: status 0, and no record (a run made before it)."""
    (tmp_path / "log.lammps").write_text(CLOSED)
    assert driver._finished(tmp_path)
    for status, finished in ((None, False), (0, True)):
        (tmp_path / "status.json").write_text(json.dumps({"exit_status": status}))
        assert driver._finished(tmp_path) is finished
