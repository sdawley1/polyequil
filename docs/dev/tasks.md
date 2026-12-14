# Task runner (nox)

`noxfile.py` at the repository root runs the checks of the
[CI workflow](https://github.com/sdawley1/polyequil/blob/main/.github/workflows/ci.yml)
on your machine, with the same commands. nox is a tool, not a dependency of
the project, so it is not in `uv.lock`; run it through `uvx`, which fetches
it on first use:

```bash
uvx nox -s lint mypy-3.13 tests-3.13   # the everyday check, one Python
uvx nox                                # every default session (slow, see below)
uvx nox -l                             # list the sessions
```

`uvx nox` with no `-s` runs the jobs of `ci.yml` on every Python of the CI
matrix: three full `tests` sessions take about 20 to 30 minutes each on a
laptop. It covers `ci.yml` except the macOS leg, which exercises the
`spawn` start method (nox runs on the machine you are on), and the Pages
deploy. It does not cover other workflows: a `build` session will mirror the
package build once the CD workflow of #63 (`cd.yml`) is merged.

Each session has its own environment under `.nox/` (git-ignored), built by
`uv sync --locked` from `uv.lock` on the session's Python, so it has the
versions CI has and leaves your `.venv` alone. Environments are reused
between runs; `uv sync` brings them up to date. uv downloads a missing
Python version itself.

## Sessions

| Session | Runs | CI job |
|---|---|---|
| `lint` | `ruff format --check .` and `ruff check .`, on Python 3.13 | `check` |
| `mypy` | `mypy` (strict; the files listed in `pyproject.toml`), once per Python 3.11, 3.12, 3.13 | `check` |
| `tests` | `pytest --hypothesis-profile=ci --cov --cov-report=term` with `POLYEQUIL_REQUIRE_CXX=1` (the C++ kernel tests fail rather than skip without a compiler), once per Python 3.11, 3.12, 3.13 | `check` |
| `docs` | `sphinx-build -W --keep-going docs docs/_build/html`, with the `docs` group, on Python 3.13 | `docs` |
| `prek` | `prek run --all-files` through `uvx`: the hooks of `.pre-commit-config.yaml` | `pre-commit` |
| `slow` | `pytest -m slow` | none (opt-in) |
| `gpu` | `pytest -m gpu` | none (opt-in) |
| `lammps` | `pytest -m lammps` | none (opt-in) |
| `extended` | `pytest -m "slow or gpu or lammps"`, the extended suite of `AGENTS.md` | none (opt-in) |

The first five are the default. `mypy` and `tests` expand to one session
per Python version: `uvx nox -s tests` runs all three, `uvx nox -s tests-3.13`
one. The marker sessions run only when named, on a machine that has a GPU or
LAMMPS (`lmp` on `PATH`; see `polyequil.melts` for the plugin variables,
which nox passes through from your shell).

The only CI argument nox leaves out is the coverage report appended to the
GitHub step summary, which exists only on CI.

## Passing arguments

Arguments after `--` go to pytest in `tests` and the marker sessions, and to
mypy in `mypy`; `lint`, `docs` and `prek` ignore them. Name the session with
`-s` when you pass arguments: with no `-s`, `uvx nox -- tests/test_box.py`
hands the file to every `mypy` and `tests` session at once.

The `tests` session measures coverage and fails below the `fail_under` of
`pyproject.toml`, so a partial run needs `--no-cov`:

```bash
uvx nox -s tests-3.13 -- tests/test_box.py --no-cov
uvx nox -s lammps -- -k virial
```

## Keeping nox and CI in step

The commands are constants at the top of `noxfile.py`. `tests/test_noxfile.py`
reads the noxfile with `ast` (nox is not imported) and `ci.yml` as text, and
checks:

- the `run:` steps of the `check` and `docs` jobs, named or not, against the
  constants, in order, each with exactly the `env:` of its step (the
  noxfile passes the same variables); a job-level `env:`, or one on a
  `uses:` step, fails;
- the job ids of `ci.yml`, so a new job fails until a session mirrors it;
- that the `pre-commit` job runs prek-action with no inputs;
- the Python matrix and the docs job's Python;
- the decorator and body of every session and helper, as source;
- the pytest markers of `pyproject.toml` and the extended-suite command of
  `AGENTS.md`;
- the session names and commands in this page and the README.

A change to any of these fails the default suite until `noxfile.py` (or the
test, for a deliberate change) follows. The test does not read other
workflows, the `with:` inputs of `setup-uv`, or the macOS row's Python.
