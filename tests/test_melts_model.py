"""Tests of the model description (polyequil.melts.model)."""

import dataclasses

import pytest

from polyequil.errors import ValidationError
from polyequil.melts.model import Model


def make(directory, **changes):
    options = {
        "name": "toy",
        "directory": directory,
        "files": ("toy.py",),
        "citation": "none",
        "check_kappa": lambda kappa: None,
        "write_files": lambda tables, kappa: ({}, {}),
    }
    return Model(**(options | changes))


def test_a_model_names_its_hashed_files(tmp_path):
    for name in ("forcefield.in", "toy.py"):
        (tmp_path / name).write_text("")
    model = make(tmp_path)
    assert model.hashed_files() == ("forcefield.in", "toy.py")
    assert make(tmp_path, files=()).hashed_files() == ("forcefield.in",)
    listed = make(tmp_path, files=("toy.py", "forcefield.in"))
    assert listed.hashed_files() == ("forcefield.in", "toy.py")  # listed once
    with pytest.raises(dataclasses.FrozenInstanceError):
        model.name = "other"


def test_a_model_validates(tmp_path):
    with pytest.raises(ValidationError, match=r"forcefield\.in is missing"):
        make(tmp_path, files=())
    (tmp_path / "forcefield.in").write_text("")
    with pytest.raises(ValidationError, match=r"toy\.py is missing"):
        make(tmp_path)
    for name in ("", "Toy", "hsu-kremer", "2step", "a b"):
        with pytest.raises(ValidationError, match="lower-case identifier"):
            make(tmp_path, files=(), name=name)


def test_a_model_may_carry_notes_for_its_help(tmp_path):
    (tmp_path / "forcefield.in").write_text("")
    assert make(tmp_path, files=()).notes == ""  # optional: nothing by default
    assert make(tmp_path, files=(), notes="Use kappa 1.5.").notes == "Use kappa 1.5."
    # the six fields that were there are still enough, in their order
    plain = Model("toy", tmp_path, (), "none", lambda k: None, lambda t, k: ({}, {}))
    assert plain.notes == ""
    with pytest.raises(ValidationError, match="notes"):
        make(tmp_path, files=(), notes=5)


def test_a_model_says_how_it_is_run_and_how_its_sets_are_named(tmp_path):
    (tmp_path / "forcefield.in").write_text("")
    plain = make(tmp_path, files=())
    assert plain.switch_on is True and plain.prefix() == "toy_"  # the defaults
    prepared_only = make(tmp_path, files=(), switch_on=False, set_prefix="")
    assert prepared_only.switch_on is False and prepared_only.prefix() == ""
    assert make(tmp_path, files=(), set_prefix="t2_").prefix() == "t2_"
    with pytest.raises(ValidationError, match="switch_on"):
        make(tmp_path, files=(), switch_on="no")
    for prefix in ("Toy_", "a/b", "a b", 5):
        with pytest.raises(ValidationError, match="set_prefix"):
            make(tmp_path, files=(), set_prefix=prefix)


def test_the_kremer_grest_model_is_the_one_melts_are_prepared_with():
    from polyequil.melts import driver
    from polyequil.melts.models import grest, hsu_kremer, kg

    assert (kg.MODEL.name, kg.MODEL.switch_on, kg.MODEL.prefix()) == ("kg", False, "")
    assert kg.MODEL.directory == driver.WCA
    assert kg.MODEL.hashed_files() == ("forcefield.in",)
    for model in (grest.MODEL, hsu_kremer.MODEL):
        assert model.switch_on and model.prefix() == f"{model.name}_"
