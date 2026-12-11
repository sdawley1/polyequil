"""Tests of the kappa_T response protocol (polyequil.isothermal_compressibility).

The test marked ``lammps`` runs the protocol end to end and needs ``lmp`` on
PATH.
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from polyequil import conventions
from polyequil.errors import ValidationError
from polyequil.indices import Estimate, density_index
from polyequil.isothermal_compressibility import driver, estimate
from tests.conftest import with_kg_forcefield

HERE = Path(driver.__file__).resolve().parent
STRAINS = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
moduli = st.floats(1.0, 100.0)
curvatures = st.floats(-500.0, 500.0)
pressures = st.floats(-10.0, 10.0)
compressibilities = st.lists(
    st.lists(st.floats(0.01, 0.1), min_size=3, max_size=3), min_size=2, max_size=6
)


def dump_text(steps):
    return "".join(f"ITEM: TIMESTEP\n{s}\nITEM: ATOMS id\n1\n" for s in steps)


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
    assert all(0 < seed <= driver.MAX_SEED for seed in seeds)


# ============================================================
# the LAMMPS file and the analysis of its logs
# ============================================================


def test_every_lammps_variable_is_passed_by_the_driver():
    text = (HERE / "response.in").read_text()
    code = "\n".join(line.split("#")[0] for line in text.split("\n"))
    defined = set(re.findall(r"^\s*variable\s+(\w+)\s", code, re.MULTILINE))
    used = set(re.findall(r"\$\{(\w+)\}", code))
    assert used <= defined | set(driver.LAMMPS_VARIABLES), used


def test_the_force_field_is_the_one_of_production():
    """response.in must sample the ensemble the S(k) frames were drawn from.

    handover.in sets the force field by including forcefield.in of models/kg:
    the comparison is with the lines of that file in its place.
    """
    kg = HERE.parent / "melts" / "protocols" / "handover.in"
    keep = ("bond_", "angle_", "special_", "pair_", "neighbor", "neigh_", "comm_")
    keep += ("fix ",)

    def settings(text):
        lines = [" ".join(line.split()) for line in text.split("\n")]
        return sorted({line for line in lines if line.startswith(keep)})

    assert "forcefield.in" in kg.read_text()
    production = settings(with_kg_forcefield(kg.read_text()))
    assert len(production) == 13  # eleven of the force field and the two fixes
    assert settings((HERE / "response.in").read_text()) == production


def write_log(path, density, pressure, rows=40):
    """Write a thermo block whose pressure is constant after a first wrong row."""
    lines = ["Step Time Temp Press Density"]
    for i in range(rows):
        value = float(pressure) + (5.0 if i == 0 else 0.0)
        lines.append(f"{i * 10} {i * 0.1} 1.0 {value!r} {float(density)!r}")
    lines.append("Loop time of 1.0 on 1 procs")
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
    kappa, checks = driver.analyse(tmp_path, replicas, steps, strains, discard=0.5)
    np.testing.assert_allclose(kappa, expected, rtol=1e-9)
    assert len(checks) == 6
    assert checks[0]["replica"] == "rep000"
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


def test_the_command_refuses_a_set_with_one_replica(tmp_path):
    replica = tmp_path / "rep000"
    replica.mkdir()
    (replica / "initial.data").write_text("")
    (replica / "traj.lammpstrj").write_text(dump_text([0, 500]))
    command = [sys.executable, "-m", "polyequil.isothermal_compressibility.driver"]
    done = subprocess.run(
        [*command, str(tmp_path), "--lammps", "true", "--ktheta", "0"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode != 0
    assert "at least 2" in done.stderr


@pytest.mark.lammps
def test_protocol_runs_end_to_end_on_a_small_melt(tmp_path):
    """Two ages of two small flexible melts; kappa_T near the N = 50 pilot's 0.045."""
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
    again = subprocess.run(command, check=True, capture_output=True, text=True)
    assert "0 to run" in again.stdout
