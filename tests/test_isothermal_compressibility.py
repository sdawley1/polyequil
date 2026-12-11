"""Tests of the kappa_T response protocol (polyequil.isothermal_compressibility).

The test marked ``lammps`` runs the protocol end to end and needs ``lmp`` on
PATH.
"""

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil import conventions
from polyequil.errors import ValidationError
from polyequil.indices import Estimate, density_index
from polyequil.io.lammps import read_log
from polyequil.isothermal_compressibility import driver, estimate
from polyequil.melts import runset
from polyequil.melts.volume import read_volume, read_volume_halves
from tests.conftest import (
    MODEL_VARIABLES,
    PROTOCOLS,
    SET_BEADS,
    STAGES,
    dump_text,
    make_run_set,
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
    # a production of a thermal history has seeds of its own, stage by stage
    staged = {driver.langevin_seed(1, 0, 0, 0, stage) for stage in (None, 0, 1)}
    assert len(staged) == 3
    assert driver.langevin_seed(1, 2, 500, 3) == 347471017  # the scheme, pinned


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
    assert seed == int(word) % 900_000_000 + 1
    assert 1 <= seed <= driver.MAX_SEED


# ============================================================
# the LAMMPS file and the analysis of its logs
# ============================================================


MODELS = ("kg", "grest", "hsu_kremer")


@pytest.mark.parametrize("model", MODELS)
def test_every_lammps_variable_is_passed_by_the_driver(tmp_path, model):
    """response.in with the model's forcefield.in in place of its include."""
    text = with_model_forcefield((HERE / "response.in").read_text(), model)
    assert "bond_style" in text
    code = "\n".join(line.split("#")[0] for line in text.split("\n"))
    defined = set(re.findall(r"^\s*variable\s+(\w+)\s", code, re.MULTILINE))
    used = set(re.findall(r"\$\{(\w+)\}", code))
    production = runset.productions(make_run_set(tmp_path / "set", model=model))[0]
    passed = {*driver.LAMMPS_VARIABLES, *runset.forcefield_variables(production)}
    assert used <= defined | passed, used
    assert set(driver.LAMMPS_VARIABLES) <= used


def settings(text):
    """The commands of a LAMMPS text that set interactions, lists and fixes."""
    keep = ("bond_", "angle_", "special_", "pair_", "neighbor", "neigh_", "comm_")
    keep += ("fix ",)
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return sorted({line for line in lines if line.startswith(keep)})


def test_the_force_field_is_the_one_of_production():
    """response.in must sample the ensemble the S(k) frames were drawn from.

    handover.in sets the force field by including forcefield.in of models/kg:
    the comparison is with the lines of that file in its place, and with
    the temperature and damping time a Kremer-Grest set is read with.
    """
    kg = PROTOCOLS / "handover.in"
    assert "forcefield.in" in kg.read_text()
    production = settings(with_kg_forcefield(kg.read_text()))
    assert len(production) == 13  # eleven of the force field and the two fixes
    response = with_model_forcefield((HERE / "response.in").read_text(), "kg")
    response = response.replace("${temp}", repr(runset.KG_TEMPERATURE))
    response = response.replace("${tdamp}", repr(runset.KG_DAMPING))
    assert settings(response) == production


@pytest.mark.parametrize("model", ["grest", "hsu_kremer"])
def test_the_force_field_is_the_one_of_a_switch_on_production(model):
    """For a model with a switch-on the production is stages/nvt.in: the same
    forcefield.in, fix nve and a Langevin thermostat at temp with tdamp."""
    production = settings(with_model_forcefield((STAGES / "nvt.in").read_text(), model))
    assert "fix thermostat all langevin ${temp} ${temp} ${tdamp} ${lseed} zero yes" in (
        production
    )
    assert len(production) > 6
    response = with_model_forcefield((HERE / "response.in").read_text(), model)
    assert settings(response) == production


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


COMMAND = [sys.executable, "-m", "polyequil.isothermal_compressibility.driver"]


def test_the_command_refuses_a_set_with_one_replica(tmp_path):
    replica = tmp_path / "rep000"
    replica.mkdir()
    (replica / "initial.data").write_text("")
    (replica / "traj.lammpstrj").write_text(dump_text([0, 500]))
    done = subprocess.run(
        [*COMMAND, str(tmp_path), "--lammps", "true", "--ktheta", "0"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode != 0
    assert "at least 2" in done.stderr


# ============================================================
# the command, with a stand-in for LAMMPS
# ============================================================

# Stands in for LAMMPS: writes the log of a melt with P = 5 + 20 ln(rho / rho0)
# at the thermostat's temperature times $FAKE_TEMPERATURE_FACTOR, and the
# variables it was given.
FAKE_LAMMPS = """#!{python}
import math, os, sys
start = sys.argv.index("-var")
v = dict(zip(sys.argv[start + 1::3], sys.argv[start + 2::3]))
eps, dt = float(v["eps"]), float(v["dt"])
temp = float(v["temp"]) * float(os.environ.get("FAKE_TEMPERATURE_FACTOR", "1"))
rows = ["Step Time Temp Press Density"]
for k in range(0, int(v["nsteps"]) + 1, int(v["thermoevery"])):
    press, density = 5 + 20 * math.log(1 + eps), 0.85 * (1 + eps)
    rows.append(f"{{k}} {{k * dt}} {{temp}} {{press}} {{density}}")
rows += ["Loop time of 1", ""]
open("log.lammps", "w").write("\\n".join(rows))
open("variables.txt", "w").write(repr(v))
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


def passed_variables(out):
    """The variables of every run under an output directory, by run directory."""
    return {
        path.parent.relative_to(out).as_posix(): ast.literal_eval(path.read_text())
        for path in out.rglob("variables.txt")
    }


def test_a_kremer_grest_set_runs_as_its_production_did(tmp_path, fake):
    set_dir = make_run_set(tmp_path / "N20_k1.5_fjc")
    done = run_kappa(set_dir, fake)
    assert done.returncode == 0, done.stderr
    out = set_dir / "kappa_T"
    record = json.loads((out / "kappa_T.json").read_text())
    assert (record["model"], record["temperature"], record["timestep"]) == (
        "kg", 1.0, 0.01,
    )  # fmt: skip
    assert record["options"]["dt"] == 0.01 and record["options"]["ktheta"] == 1.5
    assert record["ages_tau"] == [0.0, 5.0, 10.0]  # steps 0, 500, 1000 of 0.01
    assert record["n_beads"] == SET_BEADS
    np.testing.assert_allclose(record["pooled"]["kappa_t"], 1 / 20, rtol=1e-3)
    assert record["temperature_within_tolerance"] is True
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


def test_a_set_made_before_the_models_shared_a_driver_is_kremer_grest(tmp_path, fake):
    set_dir = make_run_set(tmp_path / "old", record=False)
    assert run_kappa(set_dir, fake).returncode == 0
    record = json.loads((set_dir / "kappa_T" / "kappa_T.json").read_text())
    assert (record["model"], record["temperature"], record["timestep"]) == (
        "kg", 1.0, 0.01,
    )  # fmt: skip
    assert {v["tdamp"] for v in passed_variables(set_dir / "kappa_T").values()} == {
        "2.0"
    }
    # a result file of then, without the keys added since, is still the set's
    path = set_dir / "kappa_T" / "kappa_T.json"
    old = {
        key: value
        for key, value in record.items()
        if key not in ("model", "temperature")
    }
    path.write_text(json.dumps(old))
    assert "0 to run" in run_kappa(set_dir, fake).stdout


def test_a_grest_set_runs_at_its_temperature_and_timestep(tmp_path, fake):
    set_dir = make_run_set(tmp_path / "grest", model="grest", temperatures=[0.5])
    done = run_kappa(set_dir, fake)
    assert done.returncode == 0, done.stderr
    out = set_dir / "kappa_T" / "T0.5"
    record = json.loads((out / "kappa_T.json").read_text())
    assert (record["model"], record["temperature"], record["timestep"]) == (
        "grest", 0.5, 0.005,
    )  # fmt: skip
    assert record["ages_tau"] == [0.0, 2.5, 5.0]  # steps 0, 500, 1000 of 0.005
    assert record["temperature_within_tolerance"] is True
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
    assert hot["temperature_within_tolerance"] is False
    assert hot["temperature_tolerance"] == conventions.RESPONSE_TEMPERATURE_TOLERANCE
    assert hot["mean_temperature_offset"] == pytest.approx(0.05, abs=1e-12)
    np.testing.assert_allclose(hot["checks"][0]["temperature_offset"], 0.05, atol=1e-12)
    assert hot["temperature"] == 0.5
    assert hot["kappa_t_by_parent_and_age"] == reference["kappa_t_by_parent_and_age"]


def planned_seeds(set_dir, *arguments):
    """Seed of every run the command would make, by (replica, step, strain index)."""
    a = driver._parser().parse_args([str(set_dir), "--lammps", "lmp", *arguments])
    plan = driver._plan(a, set_dir)
    strains = plan["options"]["strains"]
    seeds = {}
    for run, command in driver._commands(a, plan):
        values = dict(zip(command[9::3], command[10::3], strict=True))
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
    st.sampled_from(MODELS),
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


# ============================================================
# the other models, in LAMMPS
# ============================================================

SMALL = ["--replicas", "2", "--n-chains", "40", "--n-beads", "20"]
SMALL += ["--switch-time", "20", "--production-steps", "10000"]
SHORT = ["--ages", "last", "--run-time", "60", "--discard", "20"]
# The volume fluctuations of two short constant-pressure stages give kappa_T
# to some 15 %; the response and the fluctuation value must agree within this
# factor (measured: response / fluctuation = 0.88 for the Grest set of the
# test below and 1.03 for the Hsu-Kremer one).
FLUCTUATION_FACTOR = 1.5


def make_set(module, runs, *arguments):
    """Run a model's command on a small system; return its one run set."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    command = [sys.executable, "-m", f"polyequil.melts.models.{module}"]
    command += ["--runs", str(runs), *SMALL, *arguments]
    subprocess.run(command, check=True, capture_output=True)
    (set_dir,) = runs.iterdir()
    return set_dir


def fluctuation_kappa_t(set_dir, stage, temperature):
    """<dV^2> / (<V> T) of the constant-pressure stage, averaged over replicas.

    The independent reference of design section 3, item 3: read from the
    volume.txt files stage.in wrote, not from anything the command computes.
    """
    values = []
    for path in sorted(set_dir.glob(f"rep*/{stage}/volume.txt")):
        variance = read_volume_halves(path)[2]
        values.append(variance / (read_volume(path)[0] * temperature))
    assert len(values) == 2
    return float(np.mean(values))


@pytest.mark.lammps
@pytest.mark.slow
def test_kappa_t_of_a_small_grest_melt_matches_its_volume_fluctuations(tmp_path):
    """polyequil-grest makes two replicas at T = 0.7; kappa_T by response
    against the volume fluctuations of their constant-pressure stage."""
    history = ["--history", "isothermal", "--temperature", "0.7", "--hold-time", "200"]
    set_dir = make_set("grest", tmp_path, "--kappa", "0.0", *history)
    done = subprocess.run(
        [*COMMAND, str(set_dir), *SHORT], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    out = set_dir / "kappa_T" / "T0.7"
    record = json.loads((out / "kappa_T.json").read_text())
    assert (record["model"], record["temperature"], record["timestep"]) == (
        "grest", 0.7, 0.005,
    )  # fmt: skip
    assert record["ages_tau"] == [50.0]  # step 10000 of 0.005
    logged = np.array([check["temperature"] for check in record["checks"]])
    assert logged.shape == (2, 5)
    tolerance = conventions.RESPONSE_TEMPERATURE_TOLERANCE
    assert logged.mean() == pytest.approx(0.7, rel=tolerance)
    assert record["temperature_within_tolerance"] is True
    kappa = record["pooled"]["kappa_t"]
    assert np.isfinite(kappa) and kappa > 0.0
    reference = fluctuation_kappa_t(set_dir, "T0.7", 0.7)
    assert reference / FLUCTUATION_FACTOR < kappa < reference * FLUCTUATION_FACTOR
    log = (out / "rep000" / "age10000" / "eps+0" / "log.lammps").read_text()
    assert "pair_style  lj/cut 2.5" in log  # the model's force field, not WCA
    assert "langevin 0.7 0.7 2.0" in log and "ERROR" not in log


@pytest.mark.lammps
@pytest.mark.slow
def test_kappa_t_of_a_small_hsu_kremer_melt_at_one_step_of_a_stepwise_history(
    tmp_path,
):
    """polyequil-hsu-kremer cools two replicas to 0.8 and 0.6; kappa_T at 0.6."""
    history = ["--history", "stepwise", "--temperature", "0.6"]
    history += ["--temperature-step", "0.2", "--step-time", "100"]
    set_dir = make_set("hsu_kremer", tmp_path, "--kappa", "1.5", *history)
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
    assert record["temperature_within_tolerance"] is True
    kappa = record["pooled"]["kappa_t"]
    assert np.isfinite(kappa) and kappa > 0.0
    reference = fluctuation_kappa_t(set_dir, "T0.6", 0.6)
    assert reference / FLUCTUATION_FACTOR < kappa < reference * FLUCTUATION_FACTOR
    log = (out / "rep001" / "age10000" / "eps-0.02" / "log.lammps").read_text()
    assert "pair_style  table linear 28001" in log and "ERROR" not in log
    assert "langevin 0.6 0.6 2.0" in log
    assert not (set_dir / "kappa_T" / "T0.8").exists()
