"""Tests of the reader of finished run sets (polyequil.melts.runset).

The sets are trees of small files built in code (tests.conftest.make_run_set),
laid out as the melt driver leaves them; one test runs the driver itself,
with a stand-in for LAMMPS, and compares what it passed.
"""

import json
import re
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import given

from polyequil.errors import ValidationError
from polyequil.melts import driver, runset
from polyequil.melts.models import grest, hsu_kremer
from tests.conftest import MODEL_VARIABLES, PROTOCOLS, STAGES, make_run_set
from tests.strategies import run_sets
from tests.test_melts_driver import FAKE_LAMMPS

MODELS = Path(runset.__file__).resolve().parent / "models"

# ============================================================
# the listing
# ============================================================


def test_a_kremer_grest_set_has_its_productions_in_the_replicas(tmp_path):
    set_dir = make_run_set(tmp_path / "N20_k1.5_fjc", finished={(0, 1.0), (2, 1.0)})
    found = runset.productions(set_dir)
    assert [p.number for p in found] == [0, 2]
    assert [p.directory for p in found] == [set_dir / "rep000", set_dir / "rep002"]
    assert all(p.replica == p.directory and p.stage is None for p in found)
    assert {(p.model, p.temperature, p.timestep, p.damping) for p in found} == {
        ("kg", 1.0, 0.01, 2.0)
    }
    assert runset.temperatures(set_dir) == [1.0]
    assert runset.productions(set_dir, 1.0) == found


def test_a_set_without_any_model_record_is_kremer_grest(tmp_path):
    """Sets made before the models shared a driver name their model nowhere."""
    set_dir = make_run_set(tmp_path / "old", record=False)
    assert "provenance" not in json.loads((set_dir / "rep000/seeds.json").read_text())
    found = runset.productions(set_dir)
    assert len(found) == 4
    assert {(p.model, p.temperature, p.timestep, p.damping) for p in found} == {
        ("kg", 1.0, 0.01, 2.0)
    }
    (set_dir / "rep001/seeds.json").unlink()  # nor does a replica without a record
    assert [p.model for p in runset.productions(set_dir)] == ["kg"] * 4


def test_a_grest_isothermal_set_has_one_temperature(tmp_path):
    set_dir = make_run_set(tmp_path / "grest", model="grest", temperatures=[0.5])
    found = runset.productions(set_dir)
    assert [p.directory for p in found] == [
        set_dir / f"rep{r:03d}" / "T0.5" for r in range(4)
    ]
    assert [p.replica for p in found] == [set_dir / f"rep{r:03d}" for r in range(4)]
    assert {
        (p.model, p.temperature, p.timestep, p.damping, p.stage) for p in found
    } == {("grest", 0.5, 0.005, 2.0, 0)}
    assert runset.temperatures(set_dir) == [0.5]


def test_a_stepwise_set_needs_the_temperature_named(tmp_path):
    set_dir = make_run_set(
        tmp_path / "hk",
        model="hsu_kremer",
        temperatures=[0.8, 0.6],
        finished={(r, t) for r in range(4) for t in (0.8, 0.6)} - {(1, 0.6)},
        timestep=0.002,
    )
    assert runset.temperatures(set_dir) == [0.8, 0.6]  # in the order of the history
    with pytest.raises(ValidationError, match=r"--temperature.*0\.8, 0\.6"):
        runset.productions(set_dir)
    cold = runset.productions(set_dir, 0.6)
    assert [p.number for p in cold] == [0, 2, 3]
    assert {(p.directory.name, p.temperature, p.stage) for p in cold} == {
        ("T0.6", 0.6, 1)
    }
    assert {p.timestep for p in cold} == {0.002}
    assert len(runset.productions(set_dir, 0.8)) == 4
    with pytest.raises(ValidationError, match=r"no production at T = 0\.7.*0\.8, 0\.6"):
        runset.productions(set_dir, 0.7)


def test_a_temperature_other_than_one_is_unknown_to_a_kremer_grest_set(tmp_path):
    set_dir = make_run_set(tmp_path / "kg")
    with pytest.raises(ValidationError, match=r"no production at T = 0\.5"):
        runset.productions(set_dir, 0.5)


def test_replicas_older_than_D022_used_the_drivers_damping(tmp_path):
    set_dir = make_run_set(tmp_path / "grest", model="grest", damping=None)
    assert {p.damping for p in runset.productions(set_dir)} == {runset.TDAMP}


def test_an_empty_directory_has_no_production(tmp_path):
    assert runset.productions(tmp_path) == []
    assert runset.temperatures(tmp_path) == []
    (tmp_path / "replica7").mkdir()  # not a replica directory
    (tmp_path / "rep00x").mkdir()
    assert runset.productions(tmp_path) == []


@given(run_sets())
def test_the_listing_is_exactly_the_finished_productions(arguments):
    """Round trip: what make_run_set wrote is what the reader lists."""
    with tempfile.TemporaryDirectory() as tmp:
        set_dir = make_run_set(Path(tmp) / "set", **arguments)
        kg = arguments["model"] == "kg"
        assert runset.temperatures(set_dir) == arguments["temperatures"]
        for temperature in arguments["temperatures"]:
            found = runset.productions(set_dir, temperature)
            numbers = sorted(r for r, t in arguments["finished"] if t == temperature)
            assert [p.number for p in found] == numbers
            for p in found:
                assert p.replica == set_dir / f"rep{p.number:03d}"
                assert p.directory == (
                    p.replica if kg else p.replica / f"T{temperature:g}"
                )
                assert (p.directory / "final.restart").exists()
                assert p.model == arguments["model"]
                assert p.temperature == temperature
                assert p.timestep == (0.01 if kg else arguments["timestep"])
                damping = arguments["damping"] or 2.0
                assert p.damping == (2.0 if kg else damping)
                stage = arguments["temperatures"].index(temperature)
                assert p.stage == (None if kg else stage)
        if len(arguments["temperatures"]) == 1:
            assert runset.productions(set_dir) == runset.productions(
                set_dir, arguments["temperatures"][0]
            )
        else:
            with pytest.raises(ValidationError, match="--temperature"):
                runset.productions(set_dir)


# ============================================================
# refusals
# ============================================================


def test_replicas_of_two_models_are_refused(tmp_path):
    set_dir = make_run_set(tmp_path / "set", model="grest", replicas=[0, 1])
    make_run_set(set_dir, model="hsu_kremer", replicas=[2])
    with pytest.raises(ValidationError, match=r"grest.*hsu_kremer"):
        runset.productions(set_dir)
    with pytest.raises(ValidationError, match=r"grest.*hsu_kremer"):
        runset.temperatures(set_dir)


def test_replicas_with_other_histories_or_numbers_are_refused(tmp_path):
    set_dir = make_run_set(tmp_path / "a", model="grest", replicas=[0])
    make_run_set(set_dir, model="grest", replicas=[1], temperatures=[0.4])
    with pytest.raises(ValidationError, match="temperatures"):
        runset.temperatures(set_dir)
    set_dir = make_run_set(tmp_path / "b", model="grest", replicas=[0])
    make_run_set(set_dir, model="grest", replicas=[1], timestep=0.01)
    with pytest.raises(ValidationError, match="timestep"):
        runset.productions(set_dir)


@pytest.mark.parametrize(
    "broken",
    [
        {"model": "grest"},  # not a record
        {"model": {"name": 7}},
        {"model": {"name": "grest"}},  # no stages
        {"model": {"name": "grest"}, "stages": {"T0.5": {"index": 0}}},
        {"model": {"name": "grest"}, "stages": {"T0.5": {"t_stop": "x"}}},
        {
            "model": {"name": "grest"},
            "stages": {"T0.5": {"index": 0, "t_stop": 0.5, "timestep": -1.0}},
        },
    ],
)
def test_a_record_that_cannot_be_read_names_its_file(tmp_path, broken):
    set_dir = make_run_set(tmp_path / "set", model="grest", replicas=[0])
    (set_dir / "rep000/seeds.json").write_text(json.dumps(broken))
    with pytest.raises(ValidationError, match=r"rep000.seeds\.json"):
        runset.productions(set_dir, 0.5)


@pytest.mark.parametrize("field", ["temperature", "timestep", "damping"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_a_production_needs_positive_finite_numbers(tmp_path, field, value):
    values = {"temperature": 1.0, "timestep": 0.01, "damping": 2.0} | {field: value}
    with pytest.raises(ValidationError, match=field):
        runset.Production(tmp_path, 0, tmp_path, "kg", stage=None, **values)


# ============================================================
# the force field of a production
# ============================================================


def test_kremer_grest_needs_its_folder_and_the_stiffness_alone(tmp_path):
    set_dir = make_run_set(tmp_path / "with a space" / "kg", kappa=1.5)
    production = runset.productions(set_dir)[0]
    assert runset.forcefield_variables(production) == {
        "model": MODELS / "kg",
        "ktheta": 1.5,
    }
    assert runset.forcefield_variables(production, 3.0)["ktheta"] == 3.0
    (production.replica / "seeds.json").write_text("{}")
    with pytest.raises(ValidationError, match="--ktheta"):
        runset.forcefield_variables(production)


@pytest.mark.parametrize("model", ["grest", "hsu_kremer"])
def test_a_switch_on_model_needs_its_tables_and_its_own_variables(tmp_path, model):
    set_dir = make_run_set(tmp_path / "set", model=model, kappa=1.0)
    production = runset.productions(set_dir)[1]
    variables = runset.forcefield_variables(production)
    tables = variables.pop("tables")
    assert Path(str(tables)).is_absolute()
    assert Path(str(tables)).samefile(set_dir / "rep001" / "tables")
    assert variables == {
        "model": MODELS / model,
        "ktheta": 1.0,
        **MODEL_VARIABLES[model],
    }


def test_every_variable_of_a_force_field_is_returned(tmp_path):
    """Each ${...} of a model's forcefield.in is a key for a set of that model."""
    for model in ("kg", "grest", "hsu_kremer"):
        set_dir = make_run_set(tmp_path / model, model=model)
        variables = runset.forcefield_variables(runset.productions(set_dir)[0])
        text = (MODELS / model / "forcefield.in").read_text()
        code = "\n".join(line.split("#")[0] for line in text.split("\n"))
        assert set(re.findall(r"\$\{(\w+)\}", code)) <= set(variables), model


def test_a_tables_path_with_a_space_is_refused(tmp_path):
    """LAMMPS splits ${tables} at spaces (models/hsu_kremer/forcefield.in)."""
    set_dir = make_run_set(tmp_path / "runs with a space" / "hk", model="hsu_kremer")
    production = runset.productions(set_dir)[0]
    with pytest.raises(ValidationError, match="space"):
        runset.forcefield_variables(production)


def test_a_model_without_a_folder_is_refused(tmp_path):
    set_dir = make_run_set(tmp_path / "set", model="grest", replicas=[0])
    path = set_dir / "rep000/seeds.json"
    seeds = json.loads(path.read_text())
    seeds["model"]["name"] = "toy"
    path.write_text(json.dumps(seeds))
    production = runset.productions(set_dir, 0.5)
    with pytest.raises(ValidationError, match=r"toy.*forcefield\.in"):
        runset.forcefield_variables(production[0])


# ============================================================
# the constants, against the files they describe
# ============================================================


def test_the_kremer_grest_constants_are_those_of_its_lammps_files():
    """production.in and handover.in write T = 1, dt = 0.01 and damping 2."""
    fix = re.compile(r"fix\s+thermostat all langevin (\S+) (\S+) (\S+) \$\{lseed\}")
    production = (STAGES / "production.in").read_text()
    (step,) = re.findall(r"^timestep\s+(\S+)$", production, re.MULTILINE)
    assert float(step) == runset.KG_TIMESTEP
    for text in (production, (PROTOCOLS / "handover.in").read_text()):
        (found,) = fix.findall(text)
        assert tuple(map(float, found)) == (
            runset.KG_TEMPERATURE,
            runset.KG_TEMPERATURE,
            runset.KG_DAMPING,
        )
    assert driver.TDAMP is runset.TDAMP and driver.TABLES is runset.TABLES


# ============================================================
# against the driver that writes the sets
# ============================================================


@pytest.mark.parametrize("model", [grest.MODEL, hsu_kremer.MODEL], ids=lambda m: m.name)
def test_the_reader_returns_what_the_driver_passed(tmp_path, monkeypatch, model):
    """The melt driver, with a stand-in for LAMMPS, writes a stepwise set; the
    production of each replica and temperature got the force-field variables,
    temperature, timestep and damping that the reader gives for it."""
    fake = tmp_path / "fake_lmp"
    fake.write_text(FAKE_LAMMPS.format(python=sys.executable))
    fake.chmod(0o755)
    monkeypatch.setenv("FAKE_LMP_CALLS", str(tmp_path / "calls"))
    argv = ["--runs", str(tmp_path / "runs"), "--n-chains", "40", "--n-beads", "20"]
    argv += ["--lammps", str(fake), "--jobs", "1", "--production-steps", "1000"]
    argv += ["--kappa", "1.5", "--replicas", "2", "--switch-time", "5"]
    argv += ["--history", "stepwise", "--temperature", "0.6"]
    argv += ["--temperature-step", "0.2", "--step-time", "10", "--timestep", "0.004"]
    driver.main(model, argv)
    (set_dir,) = (tmp_path / "runs").iterdir()
    lines = (tmp_path / "calls").read_text().splitlines()
    made = [call for call in map(json.loads, lines) if call["script"] == "nvt.in"]
    assert len(made) == 4
    assert runset.temperatures(set_dir) == [0.8, 0.6]
    for temperature in (0.8, 0.6):
        found = runset.productions(set_dir, temperature)
        assert [p.number for p in found] == [0, 1]
        for production in found:
            (call,) = [c for c in made if Path(c["cwd"]) == production.directory]
            passed = call["var"]
            expected = runset.forcefield_variables(production)
            tables = Path(str(expected.pop("tables")))
            assert tables.samefile(production.directory / passed["tables"])
            assert {name: passed[name] for name in expected} == {
                name: str(value) for name, value in expected.items()
            }
            assert float(passed["temp"]) == production.temperature
            assert float(passed["dt"]) == production.timestep == 0.004
            assert float(passed["tdamp"]) == production.damping
