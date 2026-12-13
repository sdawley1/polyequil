"""Tests for what the source distribution contains (pyproject.toml).

The sdist is built from an explicit list of paths
(``[tool.hatch.build.targets.sdist] only-include``) so that the reference
trajectories in ``trajectories/ex`` (about 19 MB of HDF5) and the
development records stay out of it. These tests read that list; the
release workflow (``.github/workflows/cd.yml``) builds the sdist and wheel,
checks them with twine, and installs the wheel in a clean environment.
"""

import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((REPO / "pyproject.toml").read_text())

# What a user who unpacks the sdist needs: the package, its tests, the docs
# (whose changelog page includes CHANGELOG.md), the examples, and the files
# the metadata names.
REQUIRED = {"src/polyequil", "tests", "docs", "examples", "README.md", "CHANGELOG.md"}


def sdist_paths() -> list[str]:
    """Return the sdist's explicit include list from pyproject.toml."""
    target = PYPROJECT["tool"]["hatch"]["build"]["targets"]["sdist"]
    paths: list[str] = target["only-include"]
    return paths


def test_sdist_has_an_explicit_include_list():
    assert sdist_paths(), "the sdist would carry the whole checkout"


def test_sdist_excludes_the_reference_trajectories():
    """trajectories/ex is read from a checkout or downloaded (polyequil.reference)."""
    shipped = [p for p in sdist_paths() if p.split("/")[0] == "trajectories"]
    assert shipped == [], f"the sdist ships {shipped}"


def test_sdist_includes_the_package_tests_and_docs():
    missing = REQUIRED - set(sdist_paths())
    assert not missing, f"the sdist lacks {sorted(missing)}"


def test_every_included_path_exists():
    """A misspelt entry would drop its files from the sdist without an error."""
    absent = [p for p in sdist_paths() if not (REPO / p).exists()]
    assert absent == [], f"only-include names paths that do not exist: {absent}"


def test_the_wheel_package_is_in_the_sdist():
    """The wheel is built from the sdist, so its package must be in it."""
    (package,) = PYPROJECT["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert package in sdist_paths()
