# Task runner (nox)

`noxfile.py` at the repository root runs the checks of
[CI](https://github.com/sdawley1/polyequil/blob/main/.github/workflows/ci.yml)
on your machine, with the same commands. nox is a tool, not a dependency of
the project, so it is not in `uv.lock`; run it through `uvx`, which fetches
it on first use:

```bash
uvx nox            # every default session: what CI runs on a pull request
uvx nox -l         # list the sessions
uvx nox -s lint    # one session
```

Each session has its own environment under `.nox/` (git-ignored), built by
`uv sync --locked` from `uv.lock`, so it has the versions CI has and leaves
your `.venv` alone. Environments are reused between runs; `uv sync` brings
them up to date. uv downloads a missing Python version itself.

## Sessions

| Session | Runs | CI job |
|---|---|---|
| `lint` | `ruff format --check .` and `ruff check .` | `check` |
| `mypy` | `mypy` (strict; the files listed in `pyproject.toml`), once per Python 3.11, 3.12, 3.13 | `check` |
| `tests` | `pytest --hypothesis-profile=ci --cov --cov-report=term`, once per Python 3.11, 3.12, 3.13 | `check` |
| `docs` | `sphinx-build -W --keep-going docs docs/_build/html`, with the `docs` group | `docs` |
| `prek` | `uvx prek run --all-files`: the hooks of `.pre-commit-config.yaml` | `pre-commit` |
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

## Passing arguments to pytest

Arguments after `--` go to pytest in `tests`, `mypy` and the marker
sessions. The `tests` session measures coverage and fails below the
`fail_under` of `pyproject.toml`, so a partial run needs `--no-cov`:

```bash
uvx nox -s tests-3.13 -- tests/test_box.py --no-cov
uvx nox -s lammps -- -k virial
```

## Keeping nox and CI in step

The commands are constants at the top of `noxfile.py`. `tests/test_noxfile.py`
reads them (with `ast`; nox is not imported) and checks them against
`.github/workflows/ci.yml`, the pytest markers of `pyproject.toml`, the
extended-suite command of `AGENTS.md`, and the session names in this page and
the README. A change to a CI command therefore fails the default suite until
`noxfile.py` changes with it.
