"""Tests for the console scripts: every command's main takes an argument list.

The commands of ``[project.scripts]`` are called in-process by tests and
drivers as ``main(argv)``; a ``main`` that reads ``sys.argv`` instead cannot
be (D-126). These tests read the installed entry points, so a command added
to ``pyproject.toml`` is covered without editing this file.
"""

import sys
from importlib.metadata import entry_points
from unittest import mock

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.isothermal_compressibility.driver import main as kappa_t_main

# Every console script that this package defines.
SCRIPTS: tuple[str, ...] = tuple(
    sorted(
        entry.name
        for entry in entry_points(group="console_scripts")
        if entry.value.startswith("polyequil.")
    )
)


def script(name: str):
    """Return the callable a console script runs."""
    (entry,) = entry_points(group="console_scripts", name=name)
    return entry.load()


def exit_code(name: str, argv: list[str], process_argv: list[str]) -> object:
    """Call the command's main with ``argv`` while ``sys.argv`` holds
    ``process_argv``, and return the SystemExit code."""
    with (
        mock.patch.object(sys, "argv", process_argv),
        pytest.raises(SystemExit) as stop,
    ):
        script(name)(argv)
    return stop.value.code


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
# PROPERTY TESTS
# ============================================================


def test_the_package_defines_its_commands():
    assert "polyequil-kappa-t" in SCRIPTS
    assert len(SCRIPTS) >= 7


@given(
    name=st.sampled_from(SCRIPTS),
    option=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=12),
)
@example(name="polyequil-kappa-t", option="x")
def test_every_command_parses_the_argument_list_it_is_given(name, option):
    """An unknown option in argv is refused (exit 2) even when sys.argv asks
    for --help (exit 0): main parses its argument, not the process's."""
    unknown = f"--no-such-option-{option}"
    assert exit_code(name, [unknown], [name, "--help"]) == 2
    assert exit_code(name, ["--help"], [name, unknown]) == 0
