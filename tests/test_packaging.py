"""Tests for the source distribution: its include list and its test data.

The sdist is built from an explicit list of paths
(``[tool.hatch.build.targets.sdist] only-include``), so that the reference
trajectories in ``trajectories/ex`` stay out of it. The release workflow
(``.github/workflows/cd.yml``) compares the built sdist and wheel with the
tracked files; these tests guard what only pytest can: the list's entries
exist, and the tests find the reference set from an unpacked sdist (D-310).
"""

import os
import re
import tempfile
import tomllib
from pathlib import Path
from unittest import mock

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil import reference
from tests.conftest import EX_FILES, REPO, find_ex_files, require_ex_files

PYPROJECT = tomllib.loads((REPO / "pyproject.toml").read_text())
HATCH = PYPROJECT["tool"]["hatch"]["build"]
SDIST_PATHS: list[str] = HATCH["targets"]["sdist"]["only-include"]
VERSION: str = PYPROJECT["project"]["version"]


def resolve(sdist: bool, env: Path | None) -> tuple[Path, ...]:
    """Run the test-data lookup in a fresh tree: an sdist or not, with or
    without $POLYEQUIL_REFERENCE, never a checkout copy or a cached one."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if sdist:
            (root / "PKG-INFO").write_text("Metadata-Version: 2.4\n")
        environ = {"XDG_CACHE_HOME": str(root / "cache")}
        if env is not None:
            environ[reference.REFERENCE_ENV] = str(env)
        with (
            mock.patch.dict(os.environ, environ),
            mock.patch.object(reference, "_CHECKOUT", root),
        ):
            if env is None:
                os.environ.pop(reference.REFERENCE_ENV, None)
            return require_ex_files(root, find_ex_files(root))


# ============================================================
# REGRESSION TESTS
# ============================================================


def test_regression_D310_an_sdist_finds_the_set_through_the_reference_search(
    ex_files,
):
    """D-310: in an unpacked sdist (no trajectories/ex) every test that read
    the set failed; it is found through $POLYEQUIL_REFERENCE, else skipped."""
    assert resolve(sdist=True, env=ex_files[0].parent) == ex_files
    with pytest.raises(pytest.skip.Exception, match="POLYEQUIL_REFERENCE"):
        resolve(sdist=True, env=None)


# ============================================================
# EXAMPLE TESTS
# ============================================================


def test_every_included_path_exists():
    """A misspelt entry would drop its files from the sdist without an error."""
    absent = [p for p in SDIST_PATHS if not (REPO / p).exists()]
    assert absent == [], f"only-include names paths that do not exist: {absent}"


def test_the_wheel_package_is_in_the_sdist():
    """The wheel is built from the sdist, so its package must be in it."""
    (package,) = HATCH["targets"]["wheel"]["packages"]
    assert package in SDIST_PATHS


def test_the_changelog_has_a_dated_section_for_the_package_version():
    """A release sets project.version and renames Unreleased to it
    (docs/dev/style.md); cd.yml checks the tag against the version, this
    checks the changelog, so a release cannot ship without its notes."""
    changelog = (REPO / "CHANGELOG.md").read_text()
    heading = rf"^## \[{re.escape(VERSION)}\] - \d{{4}}-\d{{2}}-\d{{2}}$"
    assert re.search(heading, changelog, flags=re.M), VERSION
    assert re.search(rf"^\[{re.escape(VERSION)}\]: https://", changelog, flags=re.M)


# ============================================================
# PROPERTY TESTS
# ============================================================


@given(sdist=st.booleans(), with_env=st.booleans())
@example(sdist=True, with_env=False)  # the D-310 repro
def test_only_an_sdist_may_skip_and_a_checkout_must_hold_the_set(sdist, with_env):
    """A tree without PKG-INFO and without trajectories/ex fails, whatever the
    environment; an sdist uses $POLYEQUIL_REFERENCE or skips with a reason."""
    env = EX_FILES[0].parent if with_env and EX_FILES else None
    if not sdist:
        with pytest.raises(AssertionError):
            resolve(sdist=False, env=env)
    elif env is not None:
        assert [p.name for p in resolve(sdist=True, env=env)] == [
            f.name for f in reference.REFERENCE_SETS["kg_N20_k0"].files
        ]
    else:
        with pytest.raises(pytest.skip.Exception):
            resolve(sdist=True, env=None)
