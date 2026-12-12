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

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.errors import ValidationError
from polyequil.melts import driver, runset
from polyequil.melts.cell._data import read_cell
from polyequil.melts.history import temperature_label
from polyequil.melts.models import grest, hsu_kremer, kg
from tests.conftest import (
    FAKE_MELT_LAMMPS,
    MELT_MODELS,
    MODEL_VARIABLES,
    PROTOCOLS,
    SET_BEADS,
    SET_CHAINS,
    STAGES,
    make_run_set,
)
from tests.strategies import not_positive_finite, run_sets


def variables_of(production, reserved=()):
    """The force-field variables of a production at its set's own stiffness."""
    stiffness = runset.kappa([production])
    return runset.forcefield_variables(production, stiffness, reserved)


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
    """polyequil-kg records no model, nor did the sets made before the models
    shared a driver; a replica without any seeds.json is read the same."""
    set_dir = make_run_set(tmp_path / "old")
    assert "model" not in json.loads((set_dir / "rep000/seeds.json").read_text())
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
    (tmp_path / "kappa_T").mkdir()  # not a replica directory
    (tmp_path / "rep000").write_text("")  # nor is a file
    assert runset.productions(tmp_path) == []
    assert runset.unfinished_note(tmp_path) == ""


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
                    p.replica if kg else p.replica / temperature_label(temperature)
                )
                assert (p.directory / runset.RESTART).exists()
                assert (p.directory / runset.FINAL_DATA).exists()
                assert p.model == arguments["model"]
                assert p.temperature == temperature
                assert p.timestep == (0.01 if kg else arguments["timestep"])
                damping = arguments["damping"] or 2.0
                assert p.damping == (2.0 if kg else damping)
                stage = arguments["temperatures"].index(temperature)
                assert p.stage == (None if kg else stage)
            # every other replica is named as not measured, and only those
            note = runset.unfinished_note(set_dir, temperature)
            for number in arguments["replicas"]:
                assert (f"rep{number:03d}" in note) == (number not in numbers)
            assert (note == "") == (len(numbers) == len(arguments["replicas"]))
        if len(arguments["temperatures"]) == 1:
            assert runset.productions(set_dir) == runset.productions(
                set_dir, arguments["temperatures"][0]
            )
        else:
            with pytest.raises(ValidationError, match="--temperature"):
                runset.productions(set_dir)


def test_a_made_set_has_a_last_frame_of_whole_chains_in_each_production(tmp_path):
    set_dir = make_run_set(tmp_path / "set", replicas=[0, 1])
    frames = [
        read_cell(p.directory / runset.FINAL_DATA) for p in runset.productions(set_dir)
    ]
    for x, box, data in frames:
        assert data.topology.n_chains == SET_CHAINS
        assert set(data.topology.chain_lengths.tolist()) == {SET_BEADS}
        assert np.allclose(
            np.linalg.norm(np.diff(x.reshape(SET_CHAINS, -1, 3), axis=1), axis=2), 0.97
        )
        assert box.tolist() == frames[0][1].tolist()  # one box for the set
    assert not np.array_equal(frames[0][0], frames[1][0])  # replicas differ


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
    assert variables_of(production) == {"model": runset.MODELS / "kg", "ktheta": 1.5}
    assert runset.forcefield_variables(production, 3.0)["ktheta"] == 3.0


@pytest.mark.parametrize("model", ["grest", "hsu_kremer"])
def test_a_switch_on_model_needs_its_tables_and_its_own_variables(tmp_path, model):
    set_dir = make_run_set(tmp_path / "set", model=model, kappa=1.0)
    production = runset.productions(set_dir)[1]
    variables = variables_of(production)
    tables = variables.pop("tables")
    assert Path(str(tables)).is_absolute()
    assert Path(str(tables)).samefile(set_dir / "rep001" / "tables")
    assert variables == {
        "model": runset.MODELS / model,
        "ktheta": 1.0,
        **MODEL_VARIABLES[model],
    }


def test_every_variable_of_a_force_field_is_returned(tmp_path):
    """Each ${...} of a model's forcefield.in is a key for a set of that model."""
    for model in MELT_MODELS:
        set_dir = make_run_set(tmp_path / model, model=model)
        variables = variables_of(runset.productions(set_dir)[0])
        text = (runset.MODELS / model / "forcefield.in").read_text()
        code = "\n".join(line.split("#")[0] for line in text.split("\n"))
        assert set(re.findall(r"\$\{(\w+)\}", code)) <= set(variables), model


def test_a_tables_path_with_a_space_is_refused_if_there_are_tables(tmp_path):
    """LAMMPS splits ${tables} at spaces (models/hsu_kremer/forcefield.in); a
    model that wrote no table (Grest) never reads the variable."""
    for model in ("grest", "hsu_kremer"):
        set_dir = make_run_set(tmp_path / "runs with a space" / model, model=model)
        production = runset.productions(set_dir)[0]
        tables = variables_of(production)["tables"]
        assert tables == production.replica.resolve() / "tables"
        (production.replica / "tables" / "pair.table").write_text("")
        with pytest.raises(ValidationError, match=r"space.*tables"):
            variables_of(production)


def test_a_model_without_a_folder_is_refused(tmp_path):
    set_dir = make_run_set(tmp_path / "set", model="grest", replicas=[0])
    path = set_dir / "rep000/seeds.json"
    seeds = json.loads(path.read_text())
    seeds["model"]["name"] = "toy"
    path.write_text(json.dumps(seeds))
    production = runset.productions(set_dir, 0.5)
    with pytest.raises(ValidationError, match=r"toy.*forcefield\.in"):
        variables_of(production[0])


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
    # the reader's folder of a model is the one its Model names
    assert driver.WCA == kg.MODEL.directory == runset.MODELS / runset.KG
    for model in (grest.MODEL, hsu_kremer.MODEL):
        assert model.directory == runset.MODELS / model.name


# ============================================================
# against the driver that writes the sets
# ============================================================


@pytest.mark.parametrize("model", [grest.MODEL, hsu_kremer.MODEL], ids=lambda m: m.name)
def test_the_reader_returns_what_the_driver_passed(tmp_path, monkeypatch, model):
    """The melt driver, with a stand-in for LAMMPS, writes a stepwise set; the
    production of each replica and temperature got the force-field variables,
    temperature, timestep and damping that the reader gives for it."""
    fake = tmp_path / "fake_lmp"
    fake.write_text(FAKE_MELT_LAMMPS.format(python=sys.executable))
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
            expected = variables_of(production)
            tables = Path(str(expected.pop("tables")))
            assert tables.samefile(production.directory / passed["tables"])
            assert {name: passed[name] for name in expected} == {
                name: str(value) for name, value in expected.items()
            }
            assert float(passed["temp"]) == production.temperature
            assert float(passed["dt"]) == production.timestep == 0.004
            assert float(passed["tdamp"]) == production.damping


def test_the_reader_returns_what_the_driver_passed_for_kremer_grest(
    tmp_path, monkeypatch
):
    """polyequil-kg, with a stand-in for LAMMPS: each replica's protocol, which
    goes on to production.in, got the folder and the stiffness the reader
    gives; T, dt and the damping time are written in production.in itself
    (test_the_kremer_grest_constants_are_those_of_its_lammps_files)."""
    fake = tmp_path / "fake_lmp"
    fake.write_text(FAKE_MELT_LAMMPS.format(python=sys.executable))
    fake.chmod(0o755)
    monkeypatch.setenv("FAKE_LMP_CALLS", str(tmp_path / "calls"))
    argv = ["--runs", str(tmp_path / "runs"), "--n-chains", "40", "--n-beads", "20"]
    argv += ["--lammps", str(fake), "--jobs", "1", "--production-steps", "1000"]
    driver.main(kg.MODEL, [*argv, "--kappa", "1.5", "--replicas", "2"])
    (set_dir,) = (tmp_path / "runs").iterdir()
    lines = (tmp_path / "calls").read_text().splitlines()
    made = [call for call in map(json.loads, lines) if "nextfile" in call["var"]]
    found = runset.productions(set_dir)
    assert [p.number for p in found] == [0, 1] and len(made) == 2
    for production in found:
        (call,) = [c for c in made if Path(c["cwd"]) == production.directory]
        assert Path(call["var"]["nextfile"]).name == "production.in"
        expected = variables_of(production)
        assert Path(call["var"]["wca"]) == expected["model"]
        assert float(call["var"]["ktheta"]) == expected["ktheta"] == 1.5
        assert production.stage is None and production.temperature == 1.0


# ============================================================
# the stiffness, the timestep and where the output goes
# ============================================================


def test_the_stiffness_is_the_recorded_one(tmp_path):
    set_dir = make_run_set(tmp_path / "set", kappa=1.5)
    found = runset.productions(set_dir)
    assert runset.kappa(found) == 1.5
    assert runset.kappa(found, 1.5) == 1.5
    path = set_dir / "rep002/seeds.json"
    path.write_text(json.dumps({"kappa": 2.0}))
    with pytest.raises(ValidationError, match=r"differ in kappa.*1\.5.*2\.0"):
        runset.kappa(found)
    with pytest.raises(ValidationError, match="at least one"):
        runset.kappa([])


def test_a_set_that_records_no_stiffness_needs_it_given(tmp_path):
    """Replicas made before kappa was recorded: the value must be passed."""
    set_dir = make_run_set(tmp_path / "set")
    for path in set_dir.glob("rep*/seeds.json"):
        path.unlink()
    found = runset.productions(set_dir)
    with pytest.raises(ValidationError, match=r"rep000.*no kappa.*--ktheta"):
        runset.kappa(found)
    assert runset.kappa(found, 0.5) == 0.5
    (set_dir / "rep003/seeds.json").write_text(json.dumps({"kappa": 1.5}))
    with pytest.raises(ValidationError, match=r"rep000.*no kappa"):
        runset.kappa(found)  # some replicas record it, others do not
    assert runset.kappa(found, 1.5) == 1.5
    with pytest.raises(ValidationError, match="not the bending stiffness"):
        runset.kappa(found, 0.5)


def test_regression_D047_a_stiffness_other_than_the_sets_is_refused(tmp_path):
    """D-047: --ktheta 0 on a set produced at kappa 1.5 ran another model.

    The nearby edge: the set's own value is accepted, also as an integer.
    """
    set_dir = make_run_set(tmp_path / "grest", model="grest", kappa=1.5)
    found = runset.productions(set_dir)
    with pytest.raises(ValidationError, match=r"0 is not the bending stiffness.*1\.5"):
        runset.kappa(found, 0.0)
    assert runset.kappa(found, 1.5) == 1.5
    make_run_set(tmp_path / "whole", kappa=2)
    assert runset.kappa(runset.productions(tmp_path / "whole"), 2.0) == 2.0


@example(1.5, 0.0)
@given(st.floats(0.0, 5.0), st.floats(0.0, 5.0))
def test_the_stiffness_of_a_set_is_its_recorded_kappa(recorded, given_value):
    """Generalizes D-047: a given stiffness passes only if it is the set's."""
    with tempfile.TemporaryDirectory() as tmp:
        set_dir = make_run_set(Path(tmp) / "set", replicas=[0, 1], kappa=recorded)
        found = runset.productions(set_dir)
        assert runset.kappa(found) == recorded
        if given_value == recorded:
            assert runset.kappa(found, given_value) == recorded
        else:
            with pytest.raises(ValidationError, match="not the bending stiffness"):
                runset.kappa(found, given_value)


def test_the_timestep_of_a_set_and_the_one_asked_for(tmp_path):
    found = runset.productions(make_run_set(tmp_path / "grest", model="grest"))
    assert runset.timestep(found) == 0.005
    assert runset.timestep(found, 0.005) == 0.005
    assert runset.timestep(found, float("0.0050")) == 0.005
    with pytest.raises(ValidationError, match=r"--dt 0\.01 is not.*0\.005"):
        runset.timestep(found, 0.01)
    with pytest.raises(ValidationError, match="at least one"):
        runset.timestep([])


@given(st.sampled_from([0.002, 0.005, 0.01]), st.floats(1e-4, 0.1))
def test_only_the_set_s_timestep_is_accepted(timestep, asked):
    """Any other value than the set's, beyond TIMESTEP_TOLERANCE, is refused."""
    with tempfile.TemporaryDirectory() as tmp:
        set_dir = make_run_set(Path(tmp) / "s", model="grest", timestep=timestep)
        found = runset.productions(set_dir)
        if abs(asked - timestep) <= runset.TIMESTEP_TOLERANCE * timestep:
            assert runset.timestep(found, asked) == timestep
        else:
            with pytest.raises(ValidationError, match="--dt"):
                runset.timestep(found, asked)


def test_the_output_of_a_production_follows_its_place_in_the_replica(tmp_path):
    """One folder per temperature for a thermal history, none for Kremer-Grest."""
    kg_set = make_run_set(tmp_path / "kg")
    out = kg_set / "kappa_T"
    assert runset.output_directory(out, runset.productions(kg_set)[0]) == out
    hk = make_run_set(tmp_path / "hk", model="hsu_kremer", temperatures=[0.8, 0.6])
    for temperature in (0.8, 0.6):
        production = runset.productions(hk, temperature)[2]
        assert runset.output_directory(hk / "chi", production) == (
            hk / "chi" / temperature_label(temperature)
        )


@given(run_sets())
def test_the_output_directories_of_a_set_s_temperatures_differ(arguments):
    """Round trip: the folder under the output is the production's in its replica."""
    arguments = arguments | {"finished": None}
    with tempfile.TemporaryDirectory() as tmp:
        set_dir = make_run_set(Path(tmp) / "set", **arguments)
        folders = set()
        for temperature in arguments["temperatures"]:
            for p in runset.productions(set_dir, temperature):
                folder = runset.output_directory(set_dir / "out", p)
                assert p.replica / folder.relative_to(set_dir / "out") == p.directory
                folders.add(folder)
        assert len(folders) == len(arguments["temperatures"])


# ============================================================
# records and directories that cannot be read (D-041 to D-046)
# ============================================================


def with_stage(set_dir, **changed):
    """Change numbers of the T0.5 stage in every seeds.json of a made set."""
    for path in set_dir.glob("rep*/seeds.json"):
        seeds = json.loads(path.read_text())
        seeds["stages"]["T0.5"] |= changed
        path.write_text(json.dumps(seeds))


def test_regression_D041_a_stage_needs_a_positive_finite_temperature_and_timestep(
    tmp_path,
):
    """D-041: "t_stop": NaN gave temperatures [nan] and a StopIteration.

    The nearby edges: infinite, negative and zero values, and the timestep.
    """
    set_dir = make_run_set(tmp_path / "grest", model="grest", replicas=[0, 1])
    with_stage(set_dir, t_stop=float("nan"))
    for read in (runset.temperatures, runset.productions, runset.unfinished_note):
        with pytest.raises(ValidationError, match=r"rep000.seeds\.json.*T0\.5.*nan"):
            read(set_dir)
    for name in ("t_stop", "timestep"):
        for value in (float("inf"), -0.5, 0, 0.0):
            other = make_run_set(tmp_path / f"{name}{value}", model="grest")
            with_stage(other, **{name: value})
            with pytest.raises(ValidationError, match=r"seeds\.json.*T0\.5"):
                runset.temperatures(other)
            with pytest.raises(ValidationError, match=r"seeds\.json.*T0\.5"):
                runset.productions(other, 0.5)


@example("t_stop", float("nan"))
@example("index", -1)
@example("index", True)
@given(st.sampled_from(["t_stop", "timestep", "index"]), not_positive_finite)
def test_a_stage_record_with_a_bad_number_is_refused(name, value):
    """Generalizes D-041: no bad number of a stage gets past the reader."""
    with tempfile.TemporaryDirectory() as tmp:
        set_dir = make_run_set(Path(tmp) / "set", model="grest", replicas=[0])
        with_stage(set_dir, **{name: value})
        with pytest.raises(ValidationError, match=r"rep000.seeds\.json"):
            runset.productions(set_dir)


def test_regression_D042_an_unreadable_record_is_not_a_kremer_grest_record(tmp_path):
    """D-042: damaged seeds.json files made a Grest set Kremer-Grest at T = 1.

    The nearby edges: one damaged record among good ones, a JSON list, and a
    Kremer-Grest set; a missing record is still an empty one.
    """
    every = make_run_set(tmp_path / "all", model="grest")
    for path in every.glob("rep*/seeds.json"):
        path.write_text("{oops")
    one = make_run_set(tmp_path / "one", model="grest")
    (one / "rep002/seeds.json").write_text("{oops")
    listed = make_run_set(tmp_path / "list")
    (listed / "rep001/seeds.json").write_text("[1, 2]")
    for set_dir, name in ((every, "rep000"), (one, "rep002"), (listed, "rep001")):
        for read in (runset.temperatures, runset.productions):
            with pytest.raises(
                ValidationError, match=rf"{name}.seeds\.json.*JSON object"
            ):
                read(set_dir)
    (listed / "rep001/seeds.json").unlink()
    assert len(runset.productions(listed)) == 4


@example("{oops")
@example("[1, 2]")
@example("")
@given(st.one_of(st.text(max_size=20), st.lists(st.integers()).map(json.dumps)))
def test_a_seeds_file_that_is_no_json_object_is_refused(text):
    """Generalizes D-042: any content but a JSON object names the file."""
    try:
        if isinstance(json.loads(text), dict):
            return
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        set_dir = make_run_set(Path(tmp) / "set", replicas=[0, 1])
        (set_dir / "rep001/seeds.json").write_text(text)
        with pytest.raises(ValidationError, match=r"rep001.seeds\.json"):
            runset.productions(set_dir)
        production = runset.Production(
            set_dir / "rep001", 1, set_dir / "rep001", "kg", 1.0, 0.01, 2.0, None
        )
        with pytest.raises(ValidationError, match=r"rep001.seeds\.json"):
            runset.kappa([production])


def test_regression_D043_the_variables_of_a_force_field_are_validated(tmp_path):
    """D-043: AttributeError, TypeError, ValueError and a NaN stiffness."""
    with pytest.raises(ValidationError, match="model"):
        runset.model_variables({"model": "x"})
    with pytest.raises(ValidationError, match="variables"):
        runset.model_variables({"model": {"name": "toy", "variables": [1, 2]}})
    with pytest.raises(ValidationError, match="rcut"):
        runset.model_variables({"model": {"variables": {"rcut": float("nan")}}})
    assert runset.model_variables({"model": {"name": "toy"}}) == {}  # nearby: none
    set_dir = make_run_set(tmp_path / "set", model="grest")
    production = runset.productions(set_dir)[0]
    for stiffness in (float("nan"), float("inf"), "x", None, True):
        with pytest.raises(ValidationError, match="ktheta"):
            runset.forcefield_variables(production, stiffness)
        if stiffness is not None:  # None: not given, the recorded value is used
            with pytest.raises(ValidationError, match="ktheta"):
                runset.kappa([production], stiffness)
    for recorded in ("x", float("nan"), None, [1.5]):
        path = production.replica / "seeds.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"kappa": recorded}))
        with pytest.raises(ValidationError, match=r"rep000.seeds\.json.*kappa"):
            runset.kappa([production])


@example("x")
@example([1, 2])
@given(st.one_of(st.text(max_size=5), st.lists(st.integers()), st.integers()))
def test_a_model_record_without_a_mapping_of_variables_is_refused(record):
    """Generalizes D-043: a model record, and its variables, must be mappings."""
    with pytest.raises(ValidationError):
        runset.model_variables({"model": record})
    with pytest.raises(ValidationError):
        runset.model_variables({"model": {"name": "toy", "variables": record}})


def test_regression_D044_a_directory_that_is_not_rep_digits_is_refused(tmp_path):
    """D-044: a copy rep000.bak inside a set was skipped without a message.

    The nearby edge: rep1 next to rep001, two directories with one number.
    """
    set_dir = make_run_set(tmp_path / "set")
    (set_dir / "rep000.bak").mkdir()
    for read in (runset.temperatures, runset.productions, runset.unfinished_note):
        with pytest.raises(ValidationError, match=r"rep000\.bak.*rep<digits>"):
            read(set_dir)
    (set_dir / "rep000.bak").rmdir()
    (set_dir / "rep1").mkdir()
    with pytest.raises(ValidationError, match=r"rep001.*rep1\b.*same number"):
        runset.productions(set_dir)


@example(".bak")
@example("00x")
@example("lica7")
@given(st.text("abcxyz._- ", min_size=1, max_size=6))
def test_any_rep_directory_without_a_number_is_refused(suffix):
    """Generalizes D-044: rep<anything but digits> is named, never skipped."""
    with tempfile.TemporaryDirectory() as tmp:
        set_dir = make_run_set(Path(tmp) / "set", replicas=[0, 1])
        (set_dir / f"rep{suffix}").mkdir()
        with pytest.raises(ValidationError, match="rep<digits>"):
            runset.productions(set_dir)


def test_regression_D045_a_set_that_does_not_exist_is_refused(tmp_path):
    """D-045: [] for a path that is no directory; an empty one still gives []."""
    (tmp_path / "file").write_text("")
    for path in (tmp_path / "nope", tmp_path / "file"):
        for read in (runset.temperatures, runset.productions, runset.unfinished_note):
            with pytest.raises(ValidationError, match="not a directory"):
                read(path)
    (tmp_path / "empty").mkdir()
    assert runset.productions(tmp_path / "empty") == []


def test_regression_D046_a_production_validates_every_field(tmp_path):
    """D-046: a negative number and stage and an empty model were accepted,
    and a temperature given as text raised TypeError."""
    good = {
        "replica": tmp_path, "number": 3, "directory": tmp_path, "model": "kg",
        "temperature": 1.0, "timestep": 0.01, "damping": 2.0, "stage": None,
    }  # fmt: skip
    assert runset.Production(**good).number == 3
    assert runset.Production(**good | {"stage": 0, "number": 0}).stage == 0
    bad = [("number", -3), ("number", 1.0), ("number", True), ("stage", -1)]
    bad += [("stage", 0.0), ("model", ""), ("model", 7), ("temperature", "1")]
    bad += [("timestep", None), ("damping", True)]
    for name, value in bad:
        with pytest.raises(ValidationError, match=name):
            runset.Production(**good | {name: value})


@example("temperature", "1")
@given(st.sampled_from(["temperature", "timestep", "damping"]), not_positive_finite)
def test_a_production_refuses_what_is_not_a_positive_number(name, value):
    """Generalizes D-046: no such value raises anything but ValidationError."""
    values = {"temperature": 1.0, "timestep": 0.01, "damping": 2.0} | {name: value}
    with pytest.raises(ValidationError, match=name):
        runset.Production(Path("r"), 0, Path("r"), "kg", stage=None, **values)


# ============================================================
# what a response run is passed (D-048, D-049) and is not (D-051)
# ============================================================


def with_model_variables(set_dir, variables):
    for path in set_dir.glob("rep*/seeds.json"):
        seeds = json.loads(path.read_text())
        seeds["model"]["variables"] = variables
        path.write_text(json.dumps(seeds))


def test_regression_D048_a_model_variable_may_not_replace_the_commands(tmp_path):
    """D-048: a recorded variable named temp or dt replaced the command's own.

    The nearby edge: the names the reader itself returns (model, ktheta,
    tables) are refused without any reserved name given.
    """
    set_dir = make_run_set(tmp_path / "grest", model="grest")
    with_model_variables(set_dir, {"temp": 9.9, "dt": 1.0, "cut": 2.5})
    production = runset.productions(set_dir)[0]
    assert variables_of(production)["cut"] == 2.5
    with pytest.raises(ValidationError, match=r"rep000.*\['dt', 'temp'\]"):
        variables_of(production, reserved=("temp", "tdamp", "dt", "lseed"))
    for name in ("model", "ktheta", "tables"):
        with_model_variables(set_dir, {name: "/elsewhere"})
        with pytest.raises(ValidationError, match=name):
            variables_of(production)


@example(["temp", "dt"])
@given(st.lists(st.sampled_from(["temp", "dt", "eps", "h", "step"]), min_size=1))
def test_any_reserved_name_among_the_model_variables_is_refused(names):
    """Generalizes D-048: whichever reserved names a model records."""
    with tempfile.TemporaryDirectory() as tmp:
        set_dir = make_run_set(Path(tmp) / "set", model="hsu_kremer", replicas=[0])
        with_model_variables(set_dir, dict.fromkeys(names, 1) | {"hkbend": 1})
        production = runset.productions(set_dir)[0]
        with pytest.raises(ValidationError, match="replace"):
            variables_of(production, reserved=("temp", "dt", "eps", "h", "step"))
        assert variables_of(production, reserved=("lseed",))["hkbend"] == 1


def test_regression_D049_a_path_with_a_space_is_refused_before_lammps(tmp_path):
    """D-049: "with space/.../initial.data" failed in LAMMPS as "Unknown
    read_data keyword"; the nearby edge is a path without one, made absolute."""
    path = tmp_path / "with space" / "kg" / "rep001" / "initial.data"
    with pytest.raises(ValidationError, match=r"space.*with space.kg.rep001"):
        runset.lammps_path(path)
    plain = tmp_path / "kg" / "rep001" / "initial.data"
    assert runset.lammps_path(plain) == plain.resolve()
    assert runset.lammps_path(Path("rep001/initial.data")).is_absolute()


@example("with space")
@given(st.text("ab \t\n", min_size=1, max_size=6))
def test_a_path_with_white_space_is_no_lammps_path(name):
    """Generalizes D-049: any white space in the absolute path is refused."""
    path = Path("/runs") / (name + "x") / "rep000" / "final.restart"
    if any(character.isspace() for character in name):
        with pytest.raises(ValidationError, match="space"):
            runset.lammps_path(path)
    else:
        assert runset.lammps_path(path) == path


def test_regression_D051_unfinished_replicas_are_named(tmp_path):
    """D-051: replicas without final.restart were left out without a word.

    The nearby edges: a set that is complete, and one temperature of several.
    """
    set_dir = make_run_set(tmp_path / "kg", finished={(0, 1.0), (1, 1.0)})
    note = runset.unfinished_note(set_dir)
    assert "rep002, rep003" in note and "final.restart" in note
    assert "rep000" not in note and str(set_dir) in note
    assert runset.unfinished_note(make_run_set(tmp_path / "whole")) == ""
    hk = make_run_set(
        tmp_path / "hk",
        model="hsu_kremer",
        replicas=[0, 1],
        temperatures=[0.8, 0.6],
        finished={(0, 0.8), (1, 0.8), (0, 0.6)},
    )
    assert runset.unfinished_note(hk, 0.8) == ""
    assert "rep001" in runset.unfinished_note(hk, 0.6)
    assert "T0.6" in runset.unfinished_note(hk, 0.6)
    with pytest.raises(ValidationError, match="--temperature"):
        runset.unfinished_note(hk)
