"""Tests of the virial equation of state of the dilute WCA fluid (test T9).

References: hard spheres (B2 = 2 pi d^3 / 3, B3 = 5 pi^2 d^6 / 18, B4 =
0.28695 B2^3), the square well (closed-form B2), ``scipy.integrate.quad``
for the WCA B2, the Fourier route for the WCA B3, a Monte Carlo of the
WCA B4, the ideal gas, and the response fit of
``polyequil.isothermal_compressibility.estimate`` on the virial pressures.

The test marked ``lammps`` and ``slow`` is T9 itself: 40 short runs of
wca_fluid.in (about three minutes), and needs ``lmp`` on PATH.
"""

import itertools
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy.integrate import quad

from polyequil import conventions
from polyequil._run import lammps_command
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.indices import Estimate, density_index
from polyequil.io.hdf5 import TrajectoryWriter
from polyequil.io.lammps import iter_dump, read_log
from polyequil.isothermal_compressibility import virial
from polyequil.isothermal_compressibility.estimate import (
    bulk_modulus,
    kappa_T_from_response,
    run_average,
)
from polyequil.melts.cell.make_protocol import WCA_CUTOFF
from polyequil.observables.extrapolation import small_k_limit
from polyequil.observables.structure import structure_factor
from polyequil.topology import linear_chains

HERE = Path(virial.__file__).resolve().parent
WCA_FLUID = HERE / "wca_fluid.in"
RC = 2.0 ** (1.0 / 6.0)
HARD_SPHERE_B3 = 5.0 * math.pi**2 / 18.0  # per d^6
HARD_SPHERE_B4 = 0.28694951 * (2.0 * math.pi / 3.0) ** 3  # per d^9 (Ree-Hoover)
MONTE_CARLO_SIGMAS = 4.0  # acceptance of the Monte Carlo references

# ----- the provisional defaults of T9 (docs/design.md section 7.1) -----
# rho0: relative to the ideal gas, B2 moves P by 11 % and kappa_T by 20 %,
# B3 moves P by 0.7 %; the B4 term (carried) is 0.03 % of P.
T9_DENSITY = 0.05
T9_TEMPERATURE = 1.0
T9_ATOMS = 1000  # L = 27.1 sigma, k_min = 0.23 / sigma
# A gas is smooth in ln(rho); the quadratic fit's bias is 0.24 % of kappa_T
# (see test_kappa_t_from_response_recovers_the_virial_compressibility).
T9_STRAINS = np.array([-0.10, -0.05, 0.0, 0.05, 0.10])
T9_REFERENCE = 2  # the column of strain 0: frames, rho0
# Independent seeds at each density; error bars from these. Four replicas
# leave 3 degrees of freedom, so 4 standard errors are crossed with
# probability 0.028 per comparison under the null (Student t); eight bring
# it to 0.005 for three minutes of runs.
T9_REPLICAS = 8
T9_DT = 0.005
T9_DAMPING = 1.0  # Langevin damping time, tau
T9_EQUILIBRATION_STEPS = 4_000  # 20 tau
T9_STEPS = 100_000  # 500 tau kept
T9_THERMO_EVERY = 20  # steps between logged pressures
T9_DUMP_EVERY = 2_000  # steps between frames of the strain-0 runs (51 frames)
T9_K_FIT = 1.0  # about 170 modes
T9_SIGMAS = 4.0  # acceptance, in standard errors
T9_RUN_TIMEOUT = 600.0  # seconds; one run takes about 5
T9_INDEX_RESOLUTION = 0.03  # largest standard error of X_rho T9 accepts

temperatures = st.floats(0.1, 100.0)
diameters = st.floats(0.1, 10.0)
densities = st.floats(1e-4, 0.1)


def hard_spheres(r):
    """Mayer function of hard spheres inside their diameter: -1."""
    return np.full_like(r, -1.0)


def constant(value):
    """Mayer function equal to ``value`` everywhere it is integrated."""
    return lambda r: np.full_like(r, value)


def wca_mayer(temperature):
    """Mayer function of the WCA fluid at a temperature."""
    return lambda r: virial.mayer_function(virial.wca_potential(r), temperature)


# ============================================================
# potential and Mayer function
# ============================================================


def test_wca_potential_examples():
    """The Kremer-Grest non-bonded interaction, written out here."""
    r = np.array([0.9, 1.0, 1.1, RC, 1.5, 3.0])
    expected = np.where(r < RC, 4.0 * (r**-12 - r**-6) + 1.0, 0.0)
    np.testing.assert_allclose(virial.wca_potential(r), expected, atol=1e-12)
    assert virial.wca_potential(1.0) == pytest.approx(1.0, rel=1e-12)
    assert WCA_CUTOFF == RC
    assert virial.wca_potential(1e-60) == math.inf  # D-210


@given(st.floats(0.5, RC), st.floats(0.0, 1.0))
def test_wca_potential_is_positive_and_decreasing_inside_the_cutoff(r, fraction):
    further = r + fraction * (RC - r)
    # the shift of 1 is rounded: just inside rc the energy is -1.1e-16
    assert virial.wca_potential(r) >= virial.wca_potential(further) - 1e-15
    assert virial.wca_potential(further) >= -1e-15
    assert virial.wca_potential(RC * (1.0 + fraction)) == 0.0


def test_mayer_function_examples():
    f = virial.mayer_function([math.inf, 0.0, 1.0, -1.0], 2.0)
    assert f[0] == -1.0 and f[1] == 0.0  # exact at a hard core and beyond rc
    np.testing.assert_allclose(f[2:], [math.exp(-0.5) - 1.0, math.exp(0.5) - 1.0])


@given(st.floats(-5.0, 50.0), st.floats(0.0, 50.0), temperatures)
def test_mayer_function_is_bounded_below_and_decreasing(u, extra, temperature):
    f = float(virial.mayer_function(u, temperature))
    assert f >= -1.0
    assert float(virial.mayer_function(u + extra, temperature)) <= f
    assert math.copysign(1.0, f) == math.copysign(1.0, -u) or f == 0.0


# ============================================================
# hard spheres and the square well: exact
# ============================================================


def test_hard_sphere_coefficients_are_exact():
    b2 = virial.second_virial(hard_spheres, cutoff=1.0)
    assert b2 == pytest.approx(2.0 * math.pi / 3.0, rel=1e-12)
    errors = []
    for nodes in (60, 120, 240):
        b3 = virial.third_virial(hard_spheres, cutoff=1.0, nodes=nodes)
        errors.append(abs(b3 / HARD_SPHERE_B3 - 1.0))
    assert errors[1] < 5e-5  # the default: measured 1.8e-5
    assert errors[0] > errors[1] > errors[2]


@given(diameters)
def test_hard_sphere_coefficients_scale_with_the_diameter(d):
    b2 = virial.second_virial(hard_spheres, cutoff=d, nodes=50)
    b3 = virial.third_virial(hard_spheres, cutoff=d, nodes=30)
    unit_b3 = virial.third_virial(hard_spheres, cutoff=1.0, nodes=30)
    assert b2 == pytest.approx(2.0 * math.pi * d**3 / 3.0, rel=1e-12)
    assert b3 == pytest.approx(unit_b3 * d**6, rel=1e-10)


@pytest.mark.parametrize(("width", "depth"), [(1.5, 1.0), (1.2, 0.5), (2.0, -0.3)])
def test_square_well_b2_is_exact_when_split_at_the_step(width, depth):
    """B2 is linear in f: hard core on [0, d], plus a constant e^{eps/T} - 1
    on [0, lambda d] minus the same constant on [0, d]; each piece smooth."""
    d, temperature = 1.3, 0.8
    well = math.exp(depth / temperature) - 1.0
    b2 = (
        virial.second_virial(hard_spheres, cutoff=d)
        + virial.second_virial(constant(well), cutoff=width * d)
        - virial.second_virial(constant(well), cutoff=d)
    )
    expected = 2.0 * math.pi * d**3 / 3.0 * (1.0 - (width**3 - 1.0) * well)
    assert b2 == pytest.approx(expected, rel=1e-12)


# ============================================================
# the WCA fluid
# ============================================================


@pytest.mark.parametrize("temperature", [0.5, 1.0, 3.0])
def test_wca_b2_matches_an_adaptive_quadrature(temperature):
    def integrand(r):
        return math.expm1(-(4.0 * (r**-12 - r**-6) + 1.0) / temperature) * r * r

    reference = -2.0 * math.pi * quad(integrand, 1e-3, RC, limit=200)[0]
    reference += -2.0 * math.pi * -(1e-3**3) / 3.0  # f = -1 below 1e-3 sigma
    b2, _ = virial.wca_virial_coefficients(temperature)
    assert b2 == pytest.approx(reference, rel=1e-10)


def fourier_b3(temperature, k_max=200.0, intervals=400):
    """B3 = -(1/3) int d^3k / (2 pi)^3 fhat(k)^3, an independent route.

    fhat(k) = 4 pi int f(r) r^2 sin(kr) / (kr) dr by Gauss-Legendre in r;
    the k integral by composite Gauss-Legendre. f has a continuous first
    derivative at rc, so fhat^3 falls fast and k_max = 200 is converged.
    """
    x, w = np.polynomial.legendre.leggauss(600)
    r, weight = 0.5 * RC * (x + 1.0), 0.5 * RC * w
    f = wca_mayer(temperature)(r)
    nodes, node_weights = np.polynomial.legendre.leggauss(40)
    edges = np.linspace(0.0, k_max, intervals + 1)
    total = 0.0
    for low, high in itertools.pairwise(edges):
        k = 0.5 * (high - low) * (nodes + 1.0) + low
        fhat = (
            4.0
            * math.pi
            * np.sum(weight * f * r * r * np.sinc(k[:, None] * r / math.pi), axis=1)
        )
        total += float(np.sum(0.5 * (high - low) * node_weights * k * k * fhat**3))
    return -total / (6.0 * math.pi**2)


def monte_carlo_b4(mayer, cutoff, samples, seed, chunk=250_000):
    """B4 = -(1/8) int [3 ring + 6 ring f13 + ring f13 f24] / V, with its error.

    The ring is f12 f23 f34 f41; each bond vector of the chain 1-2-3-4 is
    drawn uniformly in the ball of radius ``cutoff`` (where f12, f23, f34
    vanish outside), so the volume factor is the ball's cubed.
    """
    rng = np.random.default_rng(seed)

    def ball(n):
        u = rng.normal(size=(n, 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        return u * (cutoff * rng.random(n) ** (1.0 / 3.0))[:, None]

    def f(vectors):
        distance = np.linalg.norm(vectors, axis=1)
        values = np.zeros(distance.size)
        inside = distance < cutoff
        values[inside] = mayer(distance[inside])
        return values

    values = np.empty(0)
    for _ in range(samples // chunk):
        d12, d23, d34 = ball(chunk), ball(chunk), ball(chunk)
        r3, r4 = d12 + d23, d12 + d23 + d34
        ring = f(d12) * f(d23) * f(d34) * f(r4)
        f13, f24 = f(r3), f(r4 - d12)
        values = np.concatenate([values, ring * (3.0 + 6.0 * f13 + f13 * f24)])
    volume = (4.0 * math.pi / 3.0 * cutoff**3) ** 3
    return -volume * values.mean() / 8.0, volume * values.std(ddof=1) / 8.0 / (
        math.sqrt(values.size)
    )


def test_wca_coefficients_at_unit_temperature_are_pinned():
    """Regression numbers: B2 against scipy quad (6e-14), B3 against the
    Fourier route and 480 nodes (both agree to 1e-8)."""
    b2, b3 = virial.wca_virial_coefficients(1.0)
    assert b2 == pytest.approx(2.204723155, rel=1e-9)
    assert b3 == pytest.approx(3.0114648, rel=1e-6)


@pytest.mark.parametrize("temperature", [0.5, 1.0, 3.0])
def test_wca_b3_matches_the_fourier_route(temperature):
    """An exact, independent route, at the temperatures T9 might log and
    away from them (B3 at T = 1 alone would not catch a fixed T)."""
    _, b3 = virial.wca_virial_coefficients(temperature)
    assert b3 == pytest.approx(fourier_b3(temperature), rel=1e-6)


def test_wca_b4_is_the_monte_carlo_of_its_three_diagrams():
    """WCA_B4 (2.968 +- 0.004 from 2.4e7 samples) against 2e6 fresh samples,
    and the same code against the exact hard-sphere B4."""
    hard, hard_error = monte_carlo_b4(hard_spheres, 1.0, 2_000_000, seed=1)
    assert abs(hard - HARD_SPHERE_B4) < MONTE_CARLO_SIGMAS * hard_error
    estimate, error = monte_carlo_b4(wca_mayer(1.0), RC, 2_000_000, seed=2)
    assert abs(estimate - virial.WCA_B4) < MONTE_CARLO_SIGMAS * error
    assert error < 0.01 * virial.WCA_B4  # the comparison means something


@given(temperatures, temperatures)
def test_wca_b2_is_bounded_by_the_hard_core_and_falls_with_temperature(t1, t2):
    low, high = sorted((t1, t2))
    b2_low = virial.second_virial(wca_mayer(low), cutoff=RC, nodes=100)
    b2_high = virial.second_virial(wca_mayer(high), cutoff=RC, nodes=100)
    assert 0.0 < b2_high <= b2_low + 1e-12 < 2.0 * math.pi * RC**3 / 3.0


# ============================================================
# the state
# ============================================================


@given(
    densities,
    temperatures,
    st.floats(-3.0, 3.0),
    st.floats(-5.0, 5.0),
    st.floats(-5.0, 5.0),
)
def test_virial_state_round_trips(density, temperature, b2, b3, b4):
    state = virial.virial_state(density, temperature, b2, b3, b4)
    assert state.kappa_t * state.bulk_modulus == pytest.approx(1.0, rel=1e-12)
    assert state.s0 == pytest.approx(density * temperature * state.kappa_t, rel=1e-12)
    terms = [b2 * density, b3 * density**2, b4 * density**3]
    z = 1.0 + sum(terms)
    stiffness = 1.0 + sum((n + 2) * term for n, term in enumerate(terms))
    assert state.pressure == pytest.approx(density * temperature * z, rel=1e-12)
    assert state.s0 == pytest.approx(1.0 / stiffness, rel=1e-12)
    last = next((t for t in reversed(terms) if t != 0.0), 0.0)
    assert state.truncation == pytest.approx(abs(last) / z, rel=1e-12)


@given(densities, temperatures)
def test_virial_state_of_the_ideal_gas(density, temperature):
    state = virial.virial_state(density, temperature, 0.0)
    assert state.pressure == pytest.approx(density * temperature, rel=1e-15)
    assert state.s0 == 1.0 and state.truncation == 0.0


def test_virial_state_of_the_t9_point():
    """The numbers the defaults of T9 were chosen from."""
    b2, b3 = virial.wca_virial_coefficients(T9_TEMPERATURE)
    state = virial.virial_state(T9_DENSITY, T9_TEMPERATURE, b2, b3)
    assert state.pressure == pytest.approx(0.055888, rel=1e-4)
    assert state.s0 == pytest.approx(0.8045, rel=1e-3)
    assert 0.006 < state.truncation < 0.008  # B3 is 0.67 % of P
    with_b4 = virial.virial_state(T9_DENSITY, T9_TEMPERATURE, b2, b3, virial.WCA_B4)
    assert 3.0e-4 < with_b4.truncation < 3.6e-4  # B4 is 0.033 % of P
    assert with_b4.kappa_t / state.kappa_t - 1.0 == pytest.approx(-1.2e-3, rel=0.1)


def test_lammps_pressure_examples():
    """conventions.VIRIAL_CHECK_PRESSURE: 3N - 3 kinetic degrees of freedom."""
    ideal = virial.lammps_pressure(0.05, 1.0, 0.0, atoms=1000)
    assert ideal == pytest.approx(0.05 * 999 / 1000, rel=1e-15)  # (N - 1) T / V
    state = virial.virial_state(0.05, 1.2, 2.2, 3.0, 2.9)
    pressure = virial.lammps_pressure(0.05, 1.2, 2.2, 3.0, 2.9, atoms=1000)
    assert pressure == pytest.approx(state.pressure - 0.05 * 1.2 / 1000, rel=1e-14)


@given(densities, temperatures, st.floats(-3.0, 3.0), st.integers(2, 10**6))
def test_lammps_pressure_falls_short_by_one_atom_of_kinetic_pressure(
    density, temperature, b2, atoms
):
    full = virial.virial_state(density, temperature, b2).pressure
    pressure = virial.lammps_pressure(density, temperature, b2, atoms=atoms)
    volume = atoms / density
    scale = abs(full) + 1.0
    assert full - pressure == pytest.approx(temperature / volume, abs=1e-14 * scale)


@pytest.mark.parametrize(("degree", "bias"), [(2, 2.4e-3), (3, 7e-6)])
def test_kappa_t_from_response_recovers_the_virial_compressibility(degree, bias):
    """A new exact reference for the response fit: pressures of the virial
    equation of state at the strains of T9, two identical parents.

    The quadratic fit of KAPPA_T_RESPONSE leaves the cubic term of
    P(ln rho), c3 = rho0 (1 + 8 B2 rho0 + ...) / 6, which shifts the slope by
    about c3 sum x^4 / sum x^2: 0.24 % of kappa_T at strains of +-5 and
    +-10 %, measured -2.36e-3 (a cubic fit leaves -6.6e-6). The bias is a
    fixed fraction of the error of T9's kappa_T, not negligible.
    """
    b2, b3 = virial.wca_virial_coefficients(T9_TEMPERATURE)
    density = T9_DENSITY * (1.0 + T9_STRAINS)
    pressure = [virial.virial_state(rho, 1.0, b2, b3).pressure for rho in density]
    shape = (2, 1, T9_STRAINS.size)
    result = kappa_T_from_response(
        T9_STRAINS,
        np.broadcast_to(density, shape),
        np.broadcast_to(np.array(pressure), shape),
        degree=degree,
    )
    expected = virial.virial_state(T9_DENSITY, 1.0, b2, b3).kappa_t
    assert float(result.pooled.value) == pytest.approx(expected, rel=bias)
    assert float(result.pooled.value) != pytest.approx(expected, rel=bias / 10.0)


# ============================================================
# errors
# ============================================================


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: virial.wca_potential(0.0), "positive"),
        (lambda: virial.wca_potential(-1.0), "positive"),
        (lambda: virial.wca_potential(math.nan), "positive"),
        (lambda: virial.mayer_function(1.0, 0.0), "temperature"),
        (lambda: virial.mayer_function(1.0, math.inf), "temperature"),
        (lambda: virial.mayer_function(math.nan, 1.0), "potential"),
        (lambda: virial.mayer_function(-math.inf, 1.0), "potential"),
        (lambda: virial.mayer_function("1", 1.0), "potential"),
        (lambda: virial.second_virial(hard_spheres, cutoff=0.0), "cutoff"),
        (lambda: virial.second_virial(hard_spheres, cutoff=math.nan), "cutoff"),
        (lambda: virial.second_virial(hard_spheres, cutoff=1.0, nodes=1), "nodes"),
        (
            lambda: virial.second_virial(hard_spheres, cutoff=1.0, nodes=2.5),  # type: ignore[arg-type]
            "nodes",
        ),
        (lambda: virial.third_virial(hard_spheres, cutoff=1.0, nodes=True), "nodes"),
        (lambda: virial.third_virial(hard_spheres, cutoff=-1.0), "cutoff"),
        (lambda: virial.second_virial(lambda r: r[:-1], cutoff=1.0), "mayer"),
        (lambda: virial.third_virial(constant(math.nan), cutoff=1.0), "mayer"),
        (lambda: virial.wca_virial_coefficients(-1.0), "temperature"),
        (lambda: virial.virial_state(0.0, 1.0, 1.0), "density"),
        (lambda: virial.virial_state(0.1, math.nan, 1.0), "temperature"),
        (lambda: virial.virial_state(0.1, 1.0, math.inf), "b2"),
        (lambda: virial.virial_state(0.1, 1.0, 1.0, math.nan), "b3"),
        (lambda: virial.virial_state(0.1, 1.0, 1.0, 1.0, math.nan), "b4"),
        (lambda: virial.virial_state(0.1, 1.0, -6.0), "positive"),  # 1 + 2 B2 rho
        (lambda: virial.virial_state(0.1, 1.0, -11.0, 1.0), "positive"),  # both
        (lambda: virial.virial_state(0.1, 1.0, -5.0), "positive"),  # stiffness 0
        (lambda: virial.virial_state(1.0, 1.0, -3.0, 1.9), "positive"),  # Z < 0 only
        (lambda: virial.lammps_pressure(0.1, 1.0, 1.0, atoms=1), "atoms"),
        (lambda: virial.lammps_pressure(0.1, 1.0, 1.0, atoms=True), "atoms"),
    ],
)
def test_documented_errors_are_raised(call, message):
    with pytest.raises(ValidationError, match=message):
        call()


def test_arguments_of_the_wrong_type_are_refused():
    """Cases mypy would flag: a 1-D coefficient, complex or boolean Mayer
    values, a float atom count."""
    with pytest.raises(ValidationError, match="b2"):
        virial.virial_state(0.1, 1.0, [1.0, 2.0])
    with pytest.raises(ValidationError, match="mayer"):
        virial.second_virial(lambda r: r + 0j, cutoff=1.0)
    with pytest.raises(ValidationError, match="mayer"):
        virial.second_virial(lambda r: r > 0.5, cutoff=1.0)
    with pytest.raises(ValidationError, match="atoms"):
        virial.lammps_pressure(0.1, 1.0, 1.0, atoms=2.0)
    with pytest.raises(ValueError, match="read-only"):
        virial.second_virial(lambda r: r.__imul__(0.0) - 1.0, cutoff=1.0)


def test_regression_D214_inputs_the_functions_cannot_handle_are_refused():
    """Out-of-range T was silently wrong, extreme states leaked OverflowError,
    ZeroDivisionError or inf, strings were coerced to distances, and a
    Mayer overflow was a warning reported as a wrong shape."""
    for temperature in (1e-4, 1e7, 1e30):
        with pytest.raises(ValidationError, match="temperature"):
            virial.wca_virial_coefficients(temperature)
    for args in [(1e200, 1.0, 1.0), (1e-200, 1e-200, 0.0), (1e-320, 1.0, 0.0)]:
        with pytest.raises(ValidationError, match="finite"):
            virial.virial_state(*args)
    for bad in ("1.0", True, 1.0 + 1j):
        with pytest.raises(ValidationError, match="r must be real"):
            virial.wca_potential(bad)
    assert virial.mayer_function(-1000.0, 1.0) == math.inf
    with pytest.raises(ValidationError, match="finite values"):
        virial.second_virial(constant(math.inf), cutoff=1.0)


@given(
    st.floats(1e-320, 1e300),
    st.floats(1e-320, 1e300),
    st.floats(-1e300, 1e300),
    st.floats(-1e300, 1e300),
)
@example(1e200, 1.0, 1.0, 0.0)
@example(1e-200, 1e-200, 0.0, 0.0)
@example(1e-320, 1.0, 0.0, 0.0)
@example(0.1, 1.0, 1e308, 0.0)
def test_virial_state_is_finite_or_refused(density, temperature, b2, b3):
    """Over the whole float range: a finite, positive state, or a
    ValidationError, never another exception or an infinity."""
    try:
        state = virial.virial_state(density, temperature, b2, b3)
    except ValidationError:
        return
    values = [state.pressure, state.bulk_modulus, state.kappa_t, state.s0]
    assert all(math.isfinite(v) and v > 0.0 for v in values)
    assert math.isfinite(state.truncation) and state.truncation >= 0.0


@given(st.floats(1e-3, 1e6))
@example(1e-3)
@example(1e6)
def test_wca_b2_is_exact_over_the_validated_temperatures(temperature):
    """Against an adaptive quadrature in ln r, which resolves the core at
    any temperature: the fixed grid holds to 1e-12 over the range."""

    def integrand(log_r):
        r = math.exp(log_r)
        return float(wca_mayer(temperature)(np.array([r]))[0]) * r**3

    low, high = math.log(1e-3), math.log(RC)
    reference = -2.0 * math.pi * quad(integrand, low, high, epsabs=0.0, epsrel=1e-12)[0]
    reference += 2.0 * math.pi * 1e-9 / 3.0  # f = -1 below 1e-3 sigma
    b2 = virial.second_virial(wca_mayer(temperature), cutoff=RC)
    assert b2 == pytest.approx(reference, rel=1e-9)


# ============================================================
# the LAMMPS input
# ============================================================


def thermo_columns(text):
    (line,) = re.findall(r"^thermo_style\s+custom\s+(.*)$", text, re.M)
    return line.split()


def run_variables(*, rho, seed, dumpevery=T9_DUMP_EVERY):
    """What T9 passes to wca_fluid.in for one run.

    Seeds are 1000, 2000 and 3000 apart, and a run's seed is below 1000
    (100 per replica), so the three streams never meet.
    """
    assert 0 <= seed < 1000, seed
    return {
        "natoms": T9_ATOMS,
        "rho": rho,
        "temp": T9_TEMPERATURE,
        "tdamp": T9_DAMPING,
        "dt": T9_DT,
        "pseed": 1000 + seed,
        "vseed": 2000 + seed,
        "lseed": 3000 + seed,
        "thermoevery": T9_THERMO_EVERY,
        "nequil": T9_EQUILIBRATION_STEPS,
        "dumpevery": dumpevery,
        "nsteps": T9_STEPS,
    }


def test_wca_fluid_logs_and_thermostats_as_a_response_run():
    """The thermo columns of response.in without the bonded energies, and
    the same thermostat line, so one reader serves both."""
    text = WCA_FLUID.read_text()
    response = (HERE / "response.in").read_text()
    bonded = {"ebond", "eangle"}
    expected = [c for c in thermo_columns(response) if c not in bonded]
    assert thermo_columns(text) == expected
    thermostat = "fix         thermostat all langevin ${temp} ${temp} ${tdamp}"
    assert f"{thermostat} ${{lseed}} zero yes" in text
    assert f"{thermostat} ${{lseed}} zero yes" in response
    assert "thermo_modify norm yes flush yes" in text
    assert "fix         integrate all nve" in text


def test_wca_fluid_is_the_wca_potential():
    text = WCA_FLUID.read_text()
    (cutoff,) = re.findall(r"^pair_style\s+lj/cut\s+(\S+)\s*$", text, re.M)
    assert float(cutoff) == pytest.approx(WCA_CUTOFF, rel=1e-15)
    assert re.search(r"^pair_coeff\s+1 1 1\.0 1\.0\s*$", text, re.M)
    assert re.search(r"^pair_modify\s+shift yes\s*$", text, re.M)
    assert re.search(r"^atom_style\s+atomic\s*$", text, re.M)
    assert re.search(r"^units\s+lj\s*$", text, re.M)
    assert re.search(r"^mass\s+1 1\.0\s*$", text, re.M)


def test_wca_fluid_has_the_density_and_the_frames_t9_reads():
    """A cubic box of edge (N / rho)^(1/3); the kept run starts at step 0
    and dumps what iter_dump reads, sorted by id, to traj.lammpstrj; the
    centre of mass starts at rest (3N - 3 degrees of freedom)."""
    text = WCA_FLUID.read_text()
    edge = r"^variable\s+edge equal \(\$\{natoms\}/\$\{rho\}\)\^\(1\.0/3\.0\)\s*$"
    assert re.search(edge, text, re.M)
    assert re.search(
        r"^region\s+cell block 0 \$\{edge\} 0 \$\{edge\} 0 \$\{edge\}", text, re.M
    )
    assert re.search(
        r"^velocity\s+all create \$\{temp\} \$\{vseed\} mom yes", text, re.M
    )
    kept = text[text.index("run         ${nequil}") :]
    assert re.search(r"^reset_timestep 0\s*$", kept, re.M)
    dump = r"^dump\s+frames all custom \$\{dumpevery\} traj\.lammpstrj "
    assert re.search(dump + r"id type x y z ix iy iz\s*$", kept, re.M)
    assert re.search(r"^dump_modify frames sort id\s*$", kept, re.M)
    assert kept.rstrip().endswith("run         ${nsteps}")


def test_every_variable_of_wca_fluid_is_passed():
    code = "\n".join(line.split("#")[0] for line in WCA_FLUID.read_text().split("\n"))
    defined = set(re.findall(r"^\s*variable\s+(\w+)\s", code, re.M))
    used = set(re.findall(r"\$\{(\w+)\}", code))
    passed = set(run_variables(rho=T9_DENSITY, seed=0))
    assert used <= defined | passed, used - defined - passed
    assert passed <= used, passed - used


def test_the_t9_conventions_are_defined_once():
    assert "B3" in conventions.VIRIAL_EOS and "S(0)" in conventions.VIRIAL_EOS
    assert "2^(1/6)" in conventions.WCA_FLUID
    assert "3N - 3" in conventions.VIRIAL_CHECK_PRESSURE
    assert T9_STRAINS[T9_REFERENCE] == 0.0


# ============================================================
# T9: the comparison with the reference (no LAMMPS)
# ============================================================


def fixed_reference(*, kinetic=True, b2_scale=1.0):
    """A reference pressure with the coefficients at T = 1, cheap to call:
    with the 3N - 3 kinetic term (kinetic) or without it, B2 scaled."""
    b2, b3 = virial.wca_virial_coefficients(1.0)

    def reference(density, temperature):
        args = (density, temperature, b2 * b2_scale, b3, virial.WCA_B4)
        if kinetic:
            return virial.lammps_pressure(*args, atoms=T9_ATOMS)
        return virial.virial_state(*args).pressure

    return reference


def synthetic_means(seed, reference, *, spread=0.0011, noise=1.5e-5):
    """Run means as T9 measures them: each run's logged temperature scatters
    by ``spread`` (as in the runs, 0.0011) and its pressure follows it
    through ``reference``, plus configurational noise of ``noise``."""
    rng = np.random.default_rng(seed)
    shape = (T9_REPLICAS, T9_STRAINS.size)
    density = np.broadcast_to(T9_DENSITY * (1.0 + T9_STRAINS), shape).copy()
    temp = 1.0 + spread * rng.standard_normal(shape)
    press = np.vectorize(reference)(density, temp) + noise * rng.standard_normal(shape)
    return {"density": density, "temp": temp, "press": press}


def pressure_residuals(means, reference):
    """P_i - P_ref(rho_i, T_i) of every run, shape (replicas, strains), and
    the references: pairing each run with its own logged temperature takes
    the kinetic noise (80 % of a run's pressure noise) out of the residual."""
    expected = np.vectorize(reference)(means["density"], means["temp"])
    return means["press"] - expected, expected


def t9_pressure_z(means, reference):
    """z of the mean residual at each density, against its replica error,
    and z of the mean of all relative residuals pooled (independent runs)."""
    residuals, expected = pressure_residuals(means, reference)
    replicas = residuals.shape[0]
    error = residuals.std(axis=0, ddof=1) / math.sqrt(replicas)
    relative = residuals / expected
    pooled = relative.mean() / (relative.std(ddof=1) / math.sqrt(relative.size))
    return residuals.mean(axis=0) / error, float(pooled)


def t9_pressure_accepts(means, reference):
    """Whether every density and the pooled residual are within T9_SIGMAS."""
    per_density, pooled = t9_pressure_z(means, reference)
    return bool(np.all(np.abs(per_density) < T9_SIGMAS) and abs(pooled) < T9_SIGMAS)


def t9_modulus_z(means, reference):
    """z of K - K_ref, the slope of each replica's residuals in ln(rho / rho0)
    by the quadratic of KAPPA_T_RESPONSE: the fit is linear in P, so its
    bias and the temperatures cancel, and the residual slope is tested
    against zero with the replica error."""
    residuals, _ = pressure_residuals(means, reference)
    slopes = np.array(
        [
            bulk_modulus(
                means["density"][r],
                residuals[r],
                reference_density=means["density"][r, T9_REFERENCE],
            )
            for r in range(residuals.shape[0])
        ]
    )
    error = slopes.std(ddof=1) / math.sqrt(slopes.size)
    return float(slopes.mean() / error), float(slopes.mean()), float(error)


def unpaired_pressure_z(means, reference):
    """The statistic of D-213: the reference at each density's mean logged
    temperature against the replica error of the raw pressure."""
    temperature = means["temp"].mean(axis=0)
    expected = np.vectorize(reference)(means["density"][0], temperature)
    error = means["press"].std(axis=0, ddof=1) / math.sqrt(T9_REPLICAS)
    return (means["press"].mean(axis=0) - expected) / error


def test_regression_D213_t9_sees_a_missing_kinetic_term_and_a_wrong_b2():
    """Runs that follow the reference with the 3N - 3 term must pass, and the
    same runs must fail without it (0.09 % of P) or with B2 1 % high. The
    unpaired statistic accepted both wrong references on these runs (it
    does on about half of all seeds), as it did on the LAMMPS runs."""
    truth = fixed_reference()
    means = synthetic_means(2, truth)
    assert t9_pressure_accepts(means, truth)
    for wrong in (fixed_reference(kinetic=False), fixed_reference(b2_scale=1.01)):
        assert np.all(np.abs(unpaired_pressure_z(means, wrong)) < T9_SIGMAS)
        assert not t9_pressure_accepts(means, wrong)
    z, _, _ = t9_modulus_z(means, truth)
    assert abs(z) < T9_SIGMAS


@given(st.integers(0, 2**32 - 1), st.floats(0.0, 0.01))
@example(213, 0.0011)
def test_paired_residuals_cancel_the_temperature_of_each_run(seed, spread):
    """Whatever each run's temperature, a run that follows the reference
    exactly has residual zero: no kinetic noise is left to inflate the error."""
    reference = fixed_reference()
    means = synthetic_means(seed, reference, spread=spread, noise=0.0)
    residuals, expected = pressure_residuals(means, reference)
    assert np.all(np.abs(residuals) <= 1e-12 * expected)


# ============================================================
# T9 end to end (LAMMPS)
# ============================================================


def run_lammps(run, variables, lammps):
    """Run wca_fluid.in in ``run``; on failure, show the end of its log."""
    command = lammps_command(lammps, WCA_FLUID, variables)
    try:
        subprocess.run(
            command, cwd=run, check=True, capture_output=True, timeout=T9_RUN_TIMEOUT
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        log = run / "log.lammps"
        lines = log.read_text().splitlines()[-20:] if log.exists() else ["(no log)"]
        pytest.fail(f"LAMMPS failed in {run}: {error}\n" + "\n".join(lines))


def run_t9(directory, lammps="lmp"):
    """Run every density and replica of T9, serially, under ``directory``.

    Returns the run means of the density, pressure and temperature, shape
    (replicas, strains), and the HDF5 trajectory of each strain-0 replica.
    Only the strain-0 runs dump frames, and every dump is deleted once read.
    """
    shape = (T9_REPLICAS, T9_STRAINS.size)
    means = {name: np.empty(shape) for name in ("density", "press", "temp")}
    trajectories = []
    for replica in range(T9_REPLICAS):
        for column, strain in enumerate(T9_STRAINS):
            run = directory / f"rep{replica}" / f"strain{column}"
            run.mkdir(parents=True)
            frames = column == T9_REFERENCE
            variables = run_variables(
                rho=T9_DENSITY * (1.0 + strain),
                seed=100 * replica + column,
                dumpevery=T9_DUMP_EVERY if frames else T9_STEPS,
            )
            run_lammps(run, variables, lammps)
            log = read_log(run / "log.lammps")
            for name, values in means.items():
                values[replica, column] = run_average(
                    log["time"], log[name], discard=0.0
                )
            if frames:
                trajectories.append(to_hdf5(run))
            (run / "traj.lammpstrj").unlink()
    return means, trajectories


def to_hdf5(run):
    """Write the dump of one run as a polyequil HDF5 trajectory of single atoms."""
    topology = linear_chains([1] * T9_ATOMS)
    path = run / "traj.h5"
    with TrajectoryWriter(path, topology, {"dt": T9_DT}) as writer:
        for frame in iter_dump(run / "traj.lammpstrj", topology, dt=T9_DT):
            writer.append(frame)
    return path


def t9_reference_pressure(density, temperature):
    """What LAMMPS should log: the series to B4 at the run's logged
    temperature, less the kinetic term of 3 degrees of freedom. WCA_B4 is
    the value at T = 1; T9's runs log T within 2e-4 of it."""
    b2, b3 = virial.wca_virial_coefficients(temperature)
    return virial.lammps_pressure(
        density, temperature, b2, b3, virial.WCA_B4, atoms=T9_ATOMS
    )


def t9_small_k_limit(trajectories):
    """S(0) and its standard error across the strain-0 replicas, one window."""
    result = TrajectoryEnsemble(trajectories).evaluate_windows(
        small_k_limit,
        windows=[(0.0, T9_STEPS * T9_DT)],
        frame_observable=structure_factor,
        k_fit=T9_K_FIT,
    )
    return Estimate(result.mean[0, 0], result.standard_error[0, 0])


def t9_numbers(means, trajectories):
    """Every number T9 checks: z of the pressures and the bulk modulus
    against the reference and the ideal gas, kappa_T, S(0) and X_rho."""
    temperature = float(means["temp"].mean())
    per_density, pooled = t9_pressure_z(means, t9_reference_pressure)
    ideal, _ = t9_pressure_z(means, lambda rho, t: rho * t * (1.0 - 1.0 / T9_ATOMS))
    kappa = kappa_T_from_response(
        T9_STRAINS, means["density"][:, None, :], means["press"][:, None, :]
    ).pooled
    b2, b3 = virial.wca_virial_coefficients(temperature)
    state = virial.virial_state(T9_DENSITY, temperature, b2, b3, virial.WCA_B4)
    s0 = t9_small_k_limit(trajectories)
    index = density_index(
        s0, density=T9_DENSITY, temperature=temperature, kappa_t=kappa
    )
    return {
        "temperature": temperature,
        "pressure_z": (per_density, pooled, ideal),
        "modulus_z": t9_modulus_z(means, t9_reference_pressure),
        "kappa_t": (float(kappa.value), float(kappa.error), state.kappa_t),
        "s0": (float(s0.value), float(s0.error), state.s0),
        "index": (float(index.value), float(index.error)),
    }


@pytest.mark.lammps
@pytest.mark.slow
def test_T9_the_dilute_wca_fluid_follows_its_virial_equation_of_state(tmp_path):
    """P and K = 1 / kappa_T by response match the virial series to B4 run
    by run, S(0) by fluctuation matches it too, none matches the ideal gas,
    and X_rho = 0 to T9_INDEX_RESOLUTION (T9)."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    numbers = t9_numbers(*run_t9(tmp_path))
    assert numbers["temperature"] == pytest.approx(T9_TEMPERATURE, rel=0.01)
    per_density, pooled, ideal = numbers["pressure_z"]
    assert np.all(np.abs(per_density) < T9_SIGMAS) and abs(pooled) < T9_SIGMAS
    assert np.all(np.abs(ideal) > 10.0 * T9_SIGMAS)
    modulus_z, _, _ = numbers["modulus_z"]
    assert abs(modulus_z) < T9_SIGMAS
    kappa, kappa_error, _ = numbers["kappa_t"]
    assert abs(kappa - 1.0 / (T9_DENSITY * numbers["temperature"])) > 5.0 * kappa_error
    s0, s0_error, s0_expected = numbers["s0"]
    assert abs(s0 - s0_expected) < T9_SIGMAS * s0_error
    assert abs(s0 - 1.0) > 5.0 * s0_error  # S(0) tells the fluid from a gas
    index, index_error = numbers["index"]
    assert abs(index) < T9_SIGMAS * index_error
    assert index_error < T9_INDEX_RESOLUTION
