"""Tests of the helpers the LAMMPS commands share (polyequil._run)."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from polyequil import _run
from polyequil.errors import ValidationError

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "src" / "polyequil"

records = st.dictionaries(
    st.text(max_size=8),
    st.one_of(st.integers(), st.floats(allow_nan=False), st.text(max_size=8)),
    max_size=5,
)


def script(path: Path, body: str) -> list[str]:
    """Write an executable stand-in for LAMMPS; return its command."""
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return [str(path)]


@given(records)
def test_write_json_then_read_json_is_the_identity(tmp_path_factory, data):
    path = tmp_path_factory.mktemp("json") / "record.json"
    _run.write_json(path, data)
    assert _run.read_json(path) == data
    assert [p.name for p in path.parent.iterdir()] == ["record.json"]


def test_write_json_replaces_a_file_in_one_step(tmp_path):
    path = tmp_path / "seeds.json"
    _run.write_json(path, {"a": 1})
    _run.write_json(path, {"a": 2})
    assert json.loads(path.read_text()) == {"a": 2}
    assert path.read_text().endswith("\n")


@pytest.mark.parametrize("content", [None, "", "{not json", "[1, 2]", "3"])
def test_read_json_gives_none_for_what_is_not_a_json_object(tmp_path, content):
    path = tmp_path / "record.json"
    if content is not None:
        path.write_text(content)
    assert _run.read_json(path) is None


def test_default_jobs_is_a_positive_number_of_cores():
    jobs = _run.default_jobs()
    assert isinstance(jobs, int) and 1 <= jobs <= (os.cpu_count() or 1)


def test_lammps_info_reads_the_version_and_the_words(tmp_path):
    text = "Large-scale Atomic/Molecular Massively Parallel Simulator - 22 Jul 2025\n"
    text += "Installed packages:\n\nMOLECULE CLASS2\n\n* Fix styles\n\nnve langevin\n"
    command = script(tmp_path / "lmp", f"print({text!r}, end='')\n")
    version, words = _run.lammps_info(command)
    assert version.endswith("22 Jul 2025")
    assert {"MOLECULE", "CLASS2", "langevin"} <= words


def test_lammps_info_is_empty_for_a_command_that_is_not_lammps(tmp_path):
    assert _run.lammps_info([str(tmp_path / "missing")]) == ("", set())
    other = script(tmp_path / "other", "print('usage: other [options]')\n")
    assert _run.lammps_info(other) == ("", set())


def test_max_seed_is_the_bound_lammps_accepts():
    # LAMMPS's Marsaglia generator (fix langevin, velocity) takes 1..900000000
    assert _run.MAX_SEED == 900_000_000


def test_no_package_folder_has_a_name_the_repository_ignores():
    """A folder named like an ignored one leaves the wheel, the linter and pytest.

    hatchling and ruff follow .gitignore, and pytest does not collect from
    folders named build or dist: a subpackage with such a name is tracked by
    git but missing from an installed package (this happened to a folder
    named build under polyequil/melts, before it was called cell).
    """
    ignored = {"build", "dist"}  # pytest's norecursedirs that could name a package
    for line in (REPO / ".gitignore").read_text().splitlines():
        name = line.strip().rstrip("/")
        if line.strip().endswith("/") and "/" not in name and "*" not in name:
            ignored.add(name)
    tracked = subprocess.run(
        ["git", "ls-files", "--", "src/polyequil"],
        cwd=REPO, capture_output=True, text=True, check=False,
    )  # fmt: skip
    if tracked.returncode != 0 or not tracked.stdout:
        pytest.skip("not a git checkout")
    folders = {part for f in tracked.stdout.split("\n") for part in Path(f).parts[:-1]}
    assert not folders & ignored


# ----- temperature_offset -----

temperatures = st.floats(0.05, 5.0)


def test_temperature_offset_is_the_relative_difference():
    assert _run.temperature_offset(0.51, 0.5) == pytest.approx(0.02, abs=1e-15)
    assert _run.temperature_offset(0.98, 1.0) == pytest.approx(-0.02, abs=1e-15)
    assert _run.temperature_offset(0.7, 0.7) == 0.0


@given(temperatures, temperatures, st.floats(0.1, 10.0))
def test_temperature_offset_does_not_depend_on_the_unit(logged, target, scale):
    """Invariance: both temperatures in another unit give the same offset; and
    the offset gives the logged temperature back."""
    offset = _run.temperature_offset(logged, target)
    assert _run.temperature_offset(scale * logged, scale * target) == pytest.approx(
        offset, abs=1e-12
    )
    assert target * (1.0 + offset) == pytest.approx(logged, rel=1e-12)
    assert (offset > 0.0) == (logged > target)


@pytest.mark.parametrize(
    ("logged", "target"),
    [
        (float("nan"), 1.0),
        (float("inf"), 1.0),
        (1.0, 0.0),
        (1.0, -0.5),
        (1.0, float("nan")),
    ],
)
def test_temperature_offset_refuses_what_is_not_a_temperature(logged, target):
    with pytest.raises(ValidationError, match="temperature"):
        _run.temperature_offset(logged, target)
