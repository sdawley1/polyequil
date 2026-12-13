"""Tests of the package's logging contract (week 3: logging and debugging).

The library logs through module loggers under ``polyequil`` and never
configures logging: importing it adds only a ``NullHandler`` to the package
logger and nothing to the root logger. Only the console commands configure
logging, through ``polyequil._run.configure_logging`` and their
``-v``/``--verbose`` flag. The records each module emits are tested next to
that module (``test_ensemble.py``, ``test_reference.py``, ``test_lammps.py``).
"""

import ast
import logging
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil import _run
from polyequil.errors import ValidationError
from tests.test_console_scripts import SCRIPTS, script

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "src" / "polyequil"

# Arguments each command parses and then refuses at once (no LAMMPS, no file
# written), so that main returns right after it has configured logging.
FAILS_AFTER_PARSING: dict[str, list[str]] = {
    "polyequil-kg": ["--runs", "/nonexistent/runs", "--lammps", "/nonexistent/lmp"],
    "polyequil-grest": [
        "--history", "isothermal", "--temperature", "1", "--switch-time", "5",
        "--runs", "/nonexistent/runs", "--lammps", "/nonexistent/lmp",
    ],
    "polyequil-hsu-kremer": [
        "--history", "isothermal", "--temperature", "1", "--switch-time", "5",
        "--runs", "/nonexistent/runs", "--lammps", "/nonexistent/lmp",
    ],
    "polyequil-chi": ["/nonexistent/set", "--lammps", "/nonexistent/lmp"],
    "polyequil-chi-extrapolate": [
        "/nonexistent/set", "--target-n", "100", "--out", "/nonexistent/x.json",
    ],
    "polyequil-kappa-t": ["/nonexistent/set", "--lammps", "/nonexistent/lmp"],
    "polyequil-power-analysis": ["/nonexistent/set", "--lammps", "/nonexistent/lmp"],
    "polyequil-power-analyse": ["/nonexistent/set"],
    "polyequil-artifacts": ["/nonexistent/set", "--lammps", "/nonexistent/lmp"],
    "polyequil-artifacts-analyse": [
        "/nonexistent", "--window", "1", "2", "--k-fit", "1.5",
    ],
    "polyequil-study": ["plan", "/nonexistent/study.toml"],
}  # fmt: skip


@pytest.fixture
def package_logger():
    """The package logger, restored after the test (configure_logging is global)."""
    logger = logging.getLogger("polyequil")
    level, handlers = logger.level, list(logger.handlers)
    yield logger
    logger.setLevel(level)
    logger.handlers[:] = handlers


def cli_handlers(logger: logging.Logger) -> list[logging.Handler]:
    """The handlers configure_logging installed on ``logger``."""
    return [h for h in logger.handlers if h.get_name() == _run.LOG_HANDLER]


# ============================================================
# THE LIBRARY DOES NOT CONFIGURE LOGGING
# ============================================================


def test_import_adds_only_a_null_handler_and_leaves_the_root_alone():
    """A fresh interpreter: nothing on the root, a NullHandler on the package."""
    code = (
        "import logging, polyequil, polyequil.reference, polyequil.io.lammps\n"
        "root = logging.getLogger()\n"
        "package = logging.getLogger('polyequil')\n"
        "print(len(root.handlers), root.level)\n"
        "print([type(h).__name__ for h in package.handlers], package.level)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.split("\n")[:2] == [
        f"0 {logging.WARNING}",
        f"['NullHandler'] {logging.NOTSET}",
    ]


def _calls(tree: ast.AST) -> list[tuple[str, ast.Call]]:
    """Every call ``x.name(...)`` in ``tree``, with its attribute name."""
    return [
        (node.func.attr, node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]


def test_library_modules_only_ask_for_their_own_logger():
    """No basicConfig, no root logger, no handler outside the two sanctioned
    places (the package's NullHandler and the commands' configure_logging)."""
    sanctioned = {PACKAGE / "__init__.py", PACKAGE / "_run.py"}
    for path in sorted(PACKAGE.rglob("*.py")):
        for name, call in _calls(ast.parse(path.read_text(), str(path))):
            where = f"{path.relative_to(REPO)}:{call.lineno}"
            assert name not in {"basicConfig", "dictConfig", "fileConfig"}, where
            if name == "addHandler":
                assert path in sanctioned, where
            if name == "getLogger" and path not in sanctioned:
                (argument,) = call.args
                assert isinstance(argument, ast.Name), where
                assert argument.id == "__name__", where


# ============================================================
# configure_logging
# ============================================================


@example(verbosity=0)
@example(verbosity=1)
@example(verbosity=2)
@given(verbosity=st.integers(0, 20))
def test_verbosity_sets_the_package_level_with_one_handler(verbosity):
    logger, root = logging.getLogger("polyequil"), logging.getLogger()
    level, handlers = logger.level, list(logger.handlers)
    root_state = (root.level, list(root.handlers))
    try:
        for _ in range(2):  # a second call replaces, never stacks
            _run.configure_logging(verbosity)
        expected = (logging.WARNING, logging.INFO, logging.DEBUG)[min(verbosity, 2)]
        assert logger.level == expected
        assert len(cli_handlers(logger)) == 1
        assert (root.level, root.handlers) == root_state
    finally:
        logger.setLevel(level)
        logger.handlers[:] = handlers


@pytest.mark.parametrize("bad", [-1, -5])
def test_negative_verbosity_is_refused(bad, package_logger):
    """A refused call changes nothing (earlier commands may have configured)."""
    before = (package_logger.level, list(package_logger.handlers))
    with pytest.raises(ValidationError, match=f"verbosity {bad}"):
        _run.configure_logging(bad)
    assert (package_logger.level, package_logger.handlers) == before


def test_records_reach_the_stderr_of_the_moment(package_logger, capsys):
    """The handler writes to sys.stderr as it is when a record is emitted, so
    a command run in-process (tests, doctests) writes where stderr is now."""
    _run.configure_logging(1)
    logging.getLogger("polyequil.example").info("frames converted: %d", 3)
    logging.getLogger("polyequil.example").debug("hidden at -v")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "INFO polyequil.example: frames converted: 3\n"


def test_without_verbose_only_warnings_are_shown(package_logger, capsys):
    _run.configure_logging(0)
    log = logging.getLogger("polyequil.example")
    log.info("not shown")
    log.warning("shown")
    assert capsys.readouterr().err == "WARNING polyequil.example: shown\n"


# ============================================================
# THE COMMANDS
# ============================================================


def test_every_command_has_an_argument_list_that_fails_after_parsing():
    """A command added to pyproject.toml must be added to the table above."""
    assert set(FAILS_AFTER_PARSING) == set(SCRIPTS)


@pytest.mark.parametrize("name", SCRIPTS)
def test_every_command_documents_the_verbose_flag(name, capsys):
    with pytest.raises(SystemExit) as stop:
        script(name)(["--help"])
    assert stop.value.code == 0
    assert "-v, --verbose" in capsys.readouterr().out


@pytest.mark.parametrize("name", SCRIPTS)
@pytest.mark.parametrize(
    ("flags", "level"),
    [
        ([], logging.WARNING),
        (["-v"], logging.INFO),
        (["-vv"], logging.DEBUG),
        (["--verbose"] * 3, logging.DEBUG),
    ],
)
def test_the_verbose_flag_sets_the_level_of_every_command(
    name, flags, level, package_logger, capsys
):
    """-v once shows INFO, twice or more DEBUG; without it, WARNING."""
    package_logger.setLevel(logging.CRITICAL)  # so that WARNING is a change
    with pytest.raises(SystemExit) as stop:
        script(name)([*flags, *FAILS_AFTER_PARSING[name]])
    assert stop.value.code in (1, 2)
    assert package_logger.level == level
    assert len(cli_handlers(package_logger)) == 1
