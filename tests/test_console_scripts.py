"""Tests for the console scripts: every command's main takes an argument list.

The contract of a command (`docs/dev/style.md` section 7): its entry point is
``main(argv: Sequence[str] | None = None)``, parses ``argv`` (``sys.argv``
only when ``argv`` is None) with argparse, and ``--help`` and a usage error
(such as an unknown option) end in SystemExit, with code 0 and code 2. Tests
and drivers call commands in-process as ``main(argv)``; a ``main`` that
reads ``sys.argv`` instead cannot be (D-126), and one that returns its status
instead of raising breaks the contract too.

The commands are read from ``[project.scripts]`` and checked against the
installed entry points, so a command added to ``pyproject.toml`` is covered
without editing this file (after ``uv sync``, which
``test_every_declared_command_is_installed`` demands).
"""

import functools
import sys
import tomllib
from collections.abc import Callable
from importlib.metadata import entry_points
from pathlib import Path
from unittest import mock

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.isothermal_compressibility.driver import main as kappa_t_main

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

# Every console script that pyproject.toml declares.
SCRIPTS: tuple[str, ...] = tuple(
    sorted(tomllib.loads(PYPROJECT.read_text())["project"]["scripts"])
)


@functools.cache
def script(name: str) -> Callable[[list[str]], object]:
    """Return the callable a console script runs."""
    (entry,) = entry_points(group="console_scripts", name=name)
    loaded: Callable[[list[str]], object] = entry.load()
    return loaded


def exit_code(name: str, argv: list[str], process_argv: list[str]) -> int | str | None:
    """Call the command's main with ``argv`` while ``sys.argv`` holds
    ``process_argv``, and return the SystemExit code."""
    with (
        mock.patch.object(sys, "argv", process_argv),
        pytest.raises(SystemExit) as stop,
    ):
        script(name)(argv)
    code: int | str | None = stop.value.code
    return code


# ============================================================
# REGRESSION TESTS
# ============================================================


def test_regression_D126_kappa_t_main_takes_an_argument_list(capsys):
    """D-126: main() read sys.argv only, so main(["--help"]) was a TypeError."""
    with mock.patch.object(sys, "argv", ["polyequil-kappa-t"]):
        with pytest.raises(SystemExit) as stop:
            kappa_t_main(["--help"])
        assert stop.value.code == 0
        assert "usage: polyequil-kappa-t" in capsys.readouterr().out
        with pytest.raises(SystemExit) as stop:
            kappa_t_main([])  # SET is required
        assert stop.value.code == 2


# ============================================================
# EXAMPLE TESTS
# ============================================================


def test_every_declared_command_is_installed():
    """A stale environment would silently test fewer commands."""
    installed = {
        entry.name
        for entry in entry_points(group="console_scripts")
        if entry.value.startswith("polyequil.")
    }
    assert set(SCRIPTS) == installed, "run uv sync: installed scripts differ"
    assert "polyequil-kappa-t" in SCRIPTS


# ============================================================
# PROPERTY TESTS
# ============================================================


@given(name=st.sampled_from(SCRIPTS))
@example(name="polyequil-kappa-t")
def test_every_command_parses_the_argument_list_it_is_given(name):
    """An unknown option in argv is refused (exit 2) even when sys.argv asks
    for --help (exit 0): main parses its argument, not the process's."""
    unknown = "--no-such-option"
    code = exit_code(name, [unknown], [name, "--help"])
    assert code == 2, f"{name}: main([{unknown!r}]) exited {code!r}, not 2"
    code = exit_code(name, ["--help"], [name, unknown])
    assert code == 0, f"{name}: main(['--help']) exited {code!r}, not 0"
