"""Tests of the model description (polyequil.attractive.model)."""

import dataclasses

import pytest

from polyequil.attractive.model import Model
from polyequil.errors import ValidationError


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
