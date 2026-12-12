"""Tests of the virial equation of state of the dilute WCA fluid (test T9).

References: hard spheres (B2 = 2 pi d^3 / 3, B3 = 5 pi^2 d^6 / 18), the
square well (closed-form B2), ``scipy.integrate.quad`` for the WCA B2, a
Monte Carlo estimate of the WCA B3, the ideal gas, and the response fit of
``polyequil.isothermal_compressibility.estimate`` on the virial pressures.

The test marked ``lammps`` and ``slow`` is T9 itself: 20 short runs of
wca_fluid.in (about two minutes), and needs ``lmp`` on PATH.
"""

import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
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
    kappa_T_from_response,
    run_average,
)
from polyequil.observables.extrapolation import small_k_limit
from polyequil.observables.structure import structure_factor
from polyequil.topology import linear_chains

HERE = Path(virial.__file__).resolve().parent
WCA_FLUID = HERE / "wca_fluid.in"
RC = 2.0 ** (1.0 / 6.0)
HARD_SPHERE_B3 = 5.0 * math.pi**2 / 18.0  # per d^6

# ----- the provisional defaults of T9 (docs/design.md section 7.1) -----
# rho0: B2 moves P by 11 % and kappa_T by 20 %, B3 moves P by 0.7 %, and the
# neglected B4 term is about 0.03 % of P.
T9_DENSITY = 0.05
T9_TEMPERATURE = 1.0
T9_ATOMS = 1000  # L = 27.1 sigma, k_min = 0.23 / sigma
# A gas is smooth in ln(rho): the quadratic fit leaves a cubic term < 0.1 %.
T9_STRAINS = np.array([-0.10, -0.05, 0.0, 0.05, 0.10])
# Independent seeds at each density; error bars from these. The plan's 4
# leave 3 degrees of freedom, so 4 standard errors are crossed with
# probability 0.028 per comparison under the null (Student t), and the
# known biases below (about 1 standard error each) make it worse: 8 cost
# three minutes and bring it to about 0.005.
T9_REPLICAS = 8
T9_DT = 0.005
T9_EQUILIBRATION_STEPS = 4_000  # 20 tau
T9_STEPS = 100_000  # 500 tau kept
T9_K_FIT = 1.0  # about 170 modes
T9_SIGMAS = 4.0  # acceptance, in standard errors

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
    assert virial.WCA_CUTOFF == RC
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


def test_wca_coefficients_at_unit_temperature_are_pinned():
    """Regression numbers (Gauss-Legendre against scipy quad: 6e-14)."""
    b2, b3 = virial.wca_virial_coefficients(1.0)
    assert b2 == pytest.approx(2.204723155, rel=1e-9)
    assert b3 == pytest.approx(3.0115, rel=1e-3)


def test_wca_b3_matches_a_monte_carlo_estimate():
    """B3 = -(1/3) int int f12 f13 f23, beads 2 and 3 uniform in the cube
    [-rc, rc]^3 around bead 1 (outside it f12 f13 = 0)."""
    rng = np.random.default_rng(20261212)
    samples = 2_000_000
    r2 = rng.uniform(-RC, RC, (samples, 3))
    r3 = rng.uniform(-RC, RC, (samples, 3))
    f = wca_mayer(1.0)

    def mayer_of(x):
        distance = np.linalg.norm(x, axis=1)
        values = np.zeros(samples)
        inside = distance < RC
        values[inside] = f(distance[inside])
        return values

    product = mayer_of(r2) * mayer_of(r3) * mayer_of(r2 - r3)
    volume = (2.0 * RC) ** 6
    estimate = -volume * product.mean() / 3.0
    error = volume * product.std(ddof=1) / math.sqrt(samples) / 3.0
    _, b3 = virial.wca_virial_coefficients(1.0)
    assert abs(estimate - b3) < T9_SIGMAS * error
    assert error < 0.02 * b3  # the comparison means something


@given(temperatures, temperatures)
def test_wca_b2_is_bounded_by_the_hard_core_and_falls_with_temperature(t1, t2):
    low, high = sorted((t1, t2))
    b2_low = virial.second_virial(wca_mayer(low), cutoff=RC, nodes=100)
    b2_high = virial.second_virial(wca_mayer(high), cutoff=RC, nodes=100)
    assert 0.0 < b2_high <= b2_low + 1e-12 < 2.0 * math.pi * RC**3 / 3.0


# ============================================================
# the state
# ============================================================


@given(densities, temperatures, st.floats(-3.0, 3.0), st.floats(-5.0, 5.0))
def test_virial_state_round_trips(density, temperature, b2, b3):
    state = virial.virial_state(density, temperature, b2, b3)
    assert state.kappa_t * state.bulk_modulus == pytest.approx(1.0, rel=1e-12)
    assert state.s0 == pytest.approx(density * temperature * state.kappa_t, rel=1e-12)
    z = 1.0 + b2 * density + b3 * density**2
    assert state.pressure == pytest.approx(density * temperature * z, rel=1e-12)
    assert state.truncation == pytest.approx(abs(b3) * density**2 / z, rel=1e-12)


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
    assert 0.006 < state.truncation < 0.008  # B3 moves P by 0.7 %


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
        (lambda: virial.virial_state(0.1, 1.0, -6.0), "positive"),  # 1 + 2 B2 rho
        (lambda: virial.virial_state(0.1, 1.0, -11.0, 1.0), "positive"),  # Z <= 0
    ],
)
def test_documented_errors_are_raised(call, message):
    with pytest.raises(ValidationError, match=message):
        call()


# ============================================================
# the LAMMPS input
# ============================================================


def thermo_columns(text):
    (line,) = re.findall(r"^thermo_style\s+custom\s+(.*)$", text, re.M)
    return line.split()


def run_variables(*, rho, seed):
    """What T9 passes to wca_fluid.in for one run."""
    return {
        "natoms": T9_ATOMS,
        "rho": rho,
        "temp": T9_TEMPERATURE,
        "tdamp": 1.0,
        "dt": T9_DT,
        "pseed": 1000 + seed,
        "vseed": 2000 + seed,
        "lseed": 3000 + seed,
        "thermoevery": 20,
        "nequil": T9_EQUILIBRATION_STEPS,
        "dumpevery": 2000,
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
    assert float(cutoff) == pytest.approx(virial.WCA_CUTOFF, rel=1e-15)
    assert re.search(r"^pair_coeff\s+1 1 1\.0 1\.0\s*$", text, re.M)
    assert re.search(r"^pair_modify\s+shift yes\s*$", text, re.M)
    assert re.search(r"^atom_style\s+atomic\s*$", text, re.M)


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


# ============================================================
# T9 end to end (LAMMPS)
# ============================================================


def run_t9(directory, lammps="lmp"):
    """Run every density and replica of T9, serially, under ``directory``.

    Returns the run means of the density, pressure and temperature, shape
    (replicas, strains), and the HDF5 trajectory of each strain-0 replica.
    """
    shape = (T9_REPLICAS, T9_STRAINS.size)
    means = {name: np.empty(shape) for name in ("density", "press", "temp")}
    trajectories = []
    for replica in range(T9_REPLICAS):
        for column, strain in enumerate(T9_STRAINS):
            run = directory / f"rep{replica}" / f"eps{strain:+.2f}"
            run.mkdir(parents=True)
            rho = T9_DENSITY * (1.0 + strain)
            variables = run_variables(rho=rho, seed=100 * replica + column)
            command = lammps_command(lammps, WCA_FLUID, variables)
            subprocess.run(command, cwd=run, check=True, capture_output=True)
            log = read_log(run / "log.lammps")
            for name, values in means.items():
                values[replica, column] = run_average(
                    log["time"], log[name], discard=0.0
                )
            if strain == 0.0:
                trajectories.append(to_hdf5(run))
    return means, trajectories


def to_hdf5(run):
    """Write the dump of one run as a polyequil HDF5 trajectory of single atoms."""
    topology = linear_chains([1] * T9_ATOMS)
    path = run / "traj.h5"
    with TrajectoryWriter(path, topology, {"dt": T9_DT}) as writer:
        for frame in iter_dump(run / "traj.lammpstrj", topology, dt=T9_DT):
            writer.append(frame)
    return path


def t9_reference(density, temperature):
    """The virial state of the WCA fluid at a density and temperature."""
    b2, b3 = virial.wca_virial_coefficients(temperature)
    return virial.virial_state(density, temperature, b2, b3)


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
    """Every number T9 checks, measured and expected, with its error."""
    replicas = math.sqrt(T9_REPLICAS)
    temperature = float(means["temp"].mean())
    pressure = means["press"].mean(axis=0)
    pressure_error = means["press"].std(axis=0, ddof=1) / replicas
    density = T9_DENSITY * (1.0 + T9_STRAINS)
    # conventions.VIRIAL_CHECK_PRESSURE: LAMMPS counts 3N - 3 kinetic dof
    expected = [
        t9_reference(rho, t).pressure - rho * t / T9_ATOMS
        for rho, t in zip(density, means["temp"].mean(axis=0), strict=True)
    ]
    kappa = kappa_T_from_response(
        T9_STRAINS, means["density"][:, None, :], means["press"][:, None, :]
    ).pooled
    state = t9_reference(T9_DENSITY, temperature)
    # The fit is linear in the pressures, so its expectation is the fit of
    # the expected pressures: kappa_T without the bias of the quadratic
    # (-0.24 %, test_kappa_t_from_response_recovers_the_virial_compressibility).
    shape = (2, 1, T9_STRAINS.size)
    fitted = kappa_T_from_response(
        T9_STRAINS,
        np.broadcast_to(density, shape),
        np.broadcast_to(np.array(expected), shape),
    ).pooled
    s0 = t9_small_k_limit(trajectories)
    index = density_index(
        s0, density=T9_DENSITY, temperature=temperature, kappa_t=kappa
    )
    return {
        "temperature": temperature,
        "pressure": (pressure, pressure_error, np.array(expected), density),
        "kappa_t": (float(kappa.value), float(kappa.error), float(fitted.value)),
        "kappa_t_virial": state.kappa_t,
        "s0": (float(s0.value), float(s0.error), state.s0),
        "index": (float(index.value), float(index.error)),
    }


@pytest.mark.lammps
@pytest.mark.slow
def test_t9_the_dilute_wca_fluid_follows_its_virial_equation_of_state(tmp_path):
    """P, kappa_T by response and S(0) by fluctuation all match the virial
    series to B3 and none matches the ideal gas, so X_rho = 0 (T9)."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    numbers = t9_numbers(*run_t9(tmp_path))
    temperature = numbers["temperature"]
    assert temperature == pytest.approx(T9_TEMPERATURE, rel=0.01)
    pressure, error, expected, density = numbers["pressure"]
    assert np.all(np.abs(pressure - expected) < T9_SIGMAS * error)
    assert np.all(np.abs(pressure - density * temperature) > 10.0 * error)
    kappa, kappa_error, kappa_expected = numbers["kappa_t"]
    assert abs(kappa - kappa_expected) < T9_SIGMAS * kappa_error
    assert kappa_expected == pytest.approx(numbers["kappa_t_virial"], rel=4e-3)
    assert abs(kappa - 1.0 / (T9_DENSITY * temperature)) > 5.0 * kappa_error
    s0, s0_error, s0_expected = numbers["s0"]
    assert abs(s0 - s0_expected) < T9_SIGMAS * s0_error
    index, index_error = numbers["index"]
    assert abs(index) < T9_SIGMAS * index_error
