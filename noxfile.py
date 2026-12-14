"""
Task runner: the checks CI runs, as nox sessions.

Run with `uvx nox` (nox is a tool, not a project dependency, so it is not in
`uv.lock`). With no `-s`, nox runs the default sessions, which mirror the
jobs of `.github/workflows/ci.yml` except its macOS leg and the Pages
deploy: `lint`, `mypy`, `tests` (each Python of the CI matrix), `docs` and
`prek`. The marker sessions `slow`, `gpu`, `lammps`
and `extended` are opt-in, for a machine that has what they need.

Each session gets its own environment under `.nox/`, filled by
`uv sync --locked` from `uv.lock`, so it has the versions CI has. The
commands are module constants. `tests/test_noxfile.py` compares them with the
workflow's steps, jobs and matrix, and each session body with its expected
source, so a change to either side fails the default suite until the other
follows. `docs/dev/tasks.md` has the usage.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- third party -----
import nox

# ============================================================
# CONSTANTS
# ============================================================

nox.needs_version = ">=2024.10.9"  # `default=` on sessions
nox.options.default_venv_backend = "uv"
nox.options.reuse_venv = "yes"  # `uv sync` brings a reused env up to date

# ----- the CI matrix (job `check`) and the single-Python jobs -----
PYTHONS = ("3.11", "3.12", "3.13")
NEWEST = "3.13"

# ----- the arguments of CI's commands (CI adds `uv` or `uv run`) -----
SYNC = ("sync", "--locked")
LINT = (("ruff", "format", "--check", "."), ("ruff", "check", "."))
TYPECHECK = ("mypy",)
TESTS = ("pytest", "--hypothesis-profile=ci", "--cov", "--cov-report=term")
# The env of CI's pytest step: the C++ kernel tests fail, never skip, when
# there is no C++ compiler (tests/conftest.py).
TESTS_ENV = {"POLYEQUIL_REQUIRE_CXX": "1"}
DOCS = ("sphinx-build", "-W", "--keep-going", "docs", "docs/_build/html")
PREK = ("prek", "run", "--all-files")

# ----- opt-in suites: the markers deselected by default (pyproject.toml) -----
MARKERS = ("slow", "gpu", "lammps")
EXTENDED = "slow or gpu or lammps"  # the AGENTS.md extended-suite command

# ============================================================
# CI SESSIONS (default)
# ============================================================


@nox.session(python=NEWEST)
def lint(session: nox.Session) -> None:
    """Check formatting and lint with ruff."""
    _sync(session)
    for command in LINT:
        session.run(*command)


@nox.session(python=PYTHONS)
def mypy(session: nox.Session) -> None:
    """Type-check with mypy --strict (files from pyproject.toml)."""
    _sync(session)
    session.run(*TYPECHECK, *session.posargs)


@nox.session(python=PYTHONS)
def tests(session: nox.Session) -> None:
    """Run the default suite with coverage; posargs go to pytest."""
    _sync(session)
    session.run(*TESTS, *session.posargs, env=TESTS_ENV)


@nox.session(python=NEWEST)
def docs(session: nox.Session) -> None:
    """Build the Sphinx site, warnings as errors, into docs/_build/html."""
    _sync(session, "docs")
    session.run(*DOCS)


@nox.session(venv_backend="none")
def prek(session: nox.Session) -> None:
    """Run the pre-commit hooks on every file, as the CI job does."""
    session.run("uvx", *PREK, external=True)


# ============================================================
# MARKER SESSIONS (opt-in)
# ============================================================


@nox.session(python=NEWEST, default=False)
def slow(session: nox.Session) -> None:
    """Run the tests marked slow."""
    _marked(session, "slow")


@nox.session(python=NEWEST, default=False)
def gpu(session: nox.Session) -> None:
    """Run the tests that need a CUDA GPU."""
    _marked(session, "gpu")


@nox.session(python=NEWEST, default=False)
def lammps(session: nox.Session) -> None:
    """Run the tests that need LAMMPS (`lmp` on PATH, see docs/dev/tasks.md)."""
    _marked(session, "lammps")


@nox.session(python=NEWEST, default=False)
def extended(session: nox.Session) -> None:
    """Run every marked test: the AGENTS.md extended suite."""
    _marked(session, EXTENDED)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _sync(session: nox.Session, *groups: str) -> None:
    """Install the locked environment into the session's virtualenv."""
    flags = [arg for group in groups for arg in ("--group", group)]
    session.run_install(
        "uv",
        *SYNC,
        *flags,
        # Without this, a .python-version or UV_PYTHON would make uv rebuild
        # the env on another Python without a word.
        f"--python={session.virtualenv.location}",
        env={"UV_PROJECT_ENVIRONMENT": str(session.virtualenv.location)},
        external=True,
    )


def _marked(session: nox.Session, expression: str) -> None:
    """Run pytest on the tests selected by a marker expression."""
    _sync(session)
    session.run("pytest", "-m", expression, *session.posargs)
