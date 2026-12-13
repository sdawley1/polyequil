"""Keep noxfile.py, the CI workflow, AGENTS.md and the docs in step.

`noxfile.py` promises to run the commands CI runs. nox is not a dependency
of the project (it runs through `uvx nox`), so the noxfile is read here with
`ast`, never imported, and the workflow is read as text. Each session body
is compared as source, so a session that stops using its command, its sync
or its Python fails here, as does a CI step, job or `env:` that the noxfile
does not mirror.
"""

import ast
import re
import shlex
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOXFILE = ROOT / "noxfile.py"
CI = ROOT / ".github" / "workflows" / "ci.yml"
TASKS = ROOT / "docs" / "dev" / "tasks.md"
CI_ONLY_SUMMARY = "--cov-report=markdown-append:"

# The jobs of ci.yml. A new job fails test_ci_jobs_are_the_known_ones until
# a session mirrors it (or it is added here with the reason it has none).
CI_JOBS = {
    "check": "lint, mypy, tests",
    "pre-commit": "prek",
    "docs": "docs",
    "deploy-docs": "none: publishes the docs job's site from main",
}

# Every session: its decorator and its body after the docstring, as source.
SESSIONS = {
    "lint": (
        "nox.session(python=NEWEST)",
        ["_sync(session)", "for command in LINT:\n    session.run(*command)"],
    ),
    "mypy": (
        "nox.session(python=PYTHONS)",
        ["_sync(session)", "session.run(*TYPECHECK, *session.posargs)"],
    ),
    "tests": (
        "nox.session(python=PYTHONS)",
        ["_sync(session)", "session.run(*TESTS, *session.posargs)"],
    ),
    "docs": (
        "nox.session(python=NEWEST)",
        ["_sync(session, 'docs')", "session.run(*DOCS)"],
    ),
    "prek": (
        "nox.session(venv_backend='none')",
        ["session.run('uvx', *PREK, external=True)"],
    ),
    "slow": (
        "nox.session(python=NEWEST, default=False)",
        ["_marked(session, 'slow')"],
    ),
    "gpu": (
        "nox.session(python=NEWEST, default=False)",
        ["_marked(session, 'gpu')"],
    ),
    "lammps": (
        "nox.session(python=NEWEST, default=False)",
        ["_marked(session, 'lammps')"],
    ),
    "extended": (
        "nox.session(python=NEWEST, default=False)",
        ["_marked(session, EXTENDED)"],
    ),
}

HELPERS = {
    "_sync": [
        "flags = [arg for group in groups for arg in ('--group', group)]",
        "session.run_install('uv', *SYNC, *flags, "
        "f'--python={session.virtualenv.location}', "
        "env={'UV_PROJECT_ENVIRONMENT': str(session.virtualenv.location)}, "
        "external=True)",
    ],
    "_marked": [
        "_sync(session)",
        "session.run('pytest', '-m', expression, *session.posargs)",
    ],
}


# ============================================================
# READERS
# ============================================================


def noxfile_tree() -> ast.Module:
    return ast.parse(NOXFILE.read_text(encoding="utf-8"))


def constants() -> dict[str, object]:
    """Module-level literal assignments of the noxfile, by name."""
    found: dict[str, object] = {}
    for node in noxfile_tree().body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    found[target.id] = ast.literal_eval(node.value)
                except ValueError:
                    continue
    return found


def functions() -> dict[str, ast.FunctionDef]:
    return {
        node.name: node
        for node in noxfile_tree().body
        if isinstance(node, ast.FunctionDef)
    }


def sessions() -> dict[str, ast.FunctionDef]:
    """Functions decorated with `@nox.session(...)`, by name."""
    found: dict[str, ast.FunctionDef] = {}
    for name, node in functions().items():
        for deco in node.decorator_list:
            call = deco.func if isinstance(deco, ast.Call) else deco
            if ast.unparse(call) == "nox.session":
                found[name] = node
    return found


def body_source(node: ast.FunctionDef) -> list[str]:
    """A function's statements as source, its docstring left out."""
    body = node.body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return [ast.unparse(statement) for statement in body]


def ci_jobs() -> dict[str, str]:
    """The text of each job of the workflow, by job id."""
    jobs: dict[str, str] = {}
    current = None
    in_jobs = False
    for line in CI.read_text(encoding="utf-8").splitlines():
        if line.startswith("jobs:"):
            in_jobs = True
            continue
        match = re.fullmatch(r"  ([\w-]+):\s*", line)
        if in_jobs and match:
            current = match.group(1)
            jobs[current] = ""
        elif current is not None:
            jobs[current] += line + "\n"
    return jobs


def run_steps(job: str) -> list[list[str]]:
    """The `run:` commands of a job, named or not, split as argv.

    A folded block (`>` or `>-`) is one command; every line of a literal
    block (`|`) is its own command, as the shell runs it.
    """
    lines = ci_jobs()[job].splitlines()
    steps: list[list[str]] = []
    for i, line in enumerate(lines):
        match = re.fullmatch(r"(\s*)(?:- )?run: (.*)", line)
        if match is None:
            continue
        indent, command = len(match.group(1)), match.group(2)
        if command[:1] not in (">", "|"):
            steps.append(shlex.split(command))
            continue
        block = []
        for nxt in lines[i + 1 :]:
            if len(nxt) - len(nxt.lstrip()) <= indent + 2:
                break
            block.append(nxt.strip())
        if command.startswith(">"):
            steps.append(shlex.split(" ".join(block)))
        else:
            steps.extend(shlex.split(part) for part in block if part)
    return steps


# ============================================================
# NOXFILE <-> CI
# ============================================================


def test_ci_jobs_are_the_known_ones():
    assert set(ci_jobs()) == set(CI_JOBS)


@pytest.mark.parametrize("job", ["check", "docs", "pre-commit"])
def test_mirrored_jobs_set_no_environment(job):
    # A job- or step-level env: changes what the commands do; nox would not.
    assert "env:" not in ci_jobs()[job]


def test_check_job_runs_the_noxfile_commands_in_order():
    c = constants()
    sync, lint, typecheck, tests = (c["SYNC"], c["LINT"], c["TYPECHECK"], c["TESTS"])
    steps = run_steps("check")
    assert len(steps) == 5
    assert steps[0] == ["uv", *sync]
    assert steps[1:3] == [["uv", "run", *cmd] for cmd in lint]
    assert steps[3] == ["uv", "run", *typecheck]
    # The step-summary report needs $GITHUB_STEP_SUMMARY, which exists only
    # on CI; it is the single argument the noxfile leaves out.
    *pytest_argv, summary = steps[4]
    assert pytest_argv == ["uv", "run", *tests]
    assert summary.startswith(CI_ONLY_SUMMARY)


def test_docs_job_runs_the_noxfile_commands():
    c = constants()
    assert run_steps("docs") == [
        ["uv", *c["SYNC"], "--group", "docs"],
        ["uv", "run", *c["DOCS"]],
    ]
    assert f'python-version: "{c["NEWEST"]}"' in ci_jobs()["docs"]


def test_python_versions_match_the_ci_matrix():
    # The set over all rows: the macOS row repeats a Linux Python, and nox
    # cannot run the macOS leg anyway (docs/dev/tasks.md).
    matrix = set(re.findall(r"python: [\"'](\d\.\d+)[\"']", ci_jobs()["check"]))
    assert set(constants()["PYTHONS"]) == matrix
    assert constants()["NEWEST"] == max(matrix, key=lambda v: int(v.split(".")[1]))


def test_pre_commit_job_is_the_prek_session():
    # prek-action runs `prek run --all-files` when given no inputs.
    job = ci_jobs()["pre-commit"]
    assert "j178/prek-action" in job
    assert "with:" not in job
    assert run_steps("pre-commit") == []
    assert constants()["PREK"] == ("prek", "run", "--all-files")


# ============================================================
# NOXFILE SESSIONS, EXACTLY
# ============================================================


def test_sessions_are_the_known_ones():
    assert set(sessions()) == set(SESSIONS)


@pytest.mark.parametrize("name", sorted(SESSIONS))
def test_session_decorator_and_body(name):
    decorator, body = SESSIONS[name]
    node = sessions()[name]
    assert [ast.unparse(d) for d in node.decorator_list] == [decorator]
    assert body_source(node) == body


@pytest.mark.parametrize("name", sorted(HELPERS))
def test_helper_body(name):
    assert body_source(functions()[name]) == HELPERS[name]


def test_default_sessions_are_not_overridden():
    # nox.options.sessions or .keywords would replace the default=... flags.
    for node in noxfile_tree().body:
        if isinstance(node, ast.Assign):
            target = ast.unparse(node.targets[0])
            assert target not in ("nox.options.sessions", "nox.options.keywords")


# ============================================================
# NOXFILE <-> AGENTS.md AND pyproject.toml
# ============================================================


def test_marker_sessions_are_the_registered_markers():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    registered = {
        m.split(":")[0] for m in pyproject["tool"]["pytest"]["ini_options"]["markers"]
    }
    assert set(constants()["MARKERS"]) == registered
    assert registered <= set(sessions())


def test_extended_session_is_the_agents_md_command():
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    expression = constants()["EXTENDED"]
    assert f'uv run pytest -m "{expression}"' in agents
    assert set(str(expression).split(" or ")) == set(constants()["MARKERS"])


# ============================================================
# NOXFILE <-> DOCS
# ============================================================


@pytest.mark.parametrize("doc", ["README.md", "docs/dev/tasks.md"])
def test_documented_sessions_exist(doc):
    text = (ROOT / doc).read_text(encoding="utf-8")
    named = {
        name
        for line in re.findall(r"uvx nox -s ([a-z][\w.-]*(?: [a-z][\w.-]*)*)", text)
        for name in line.split()
    }
    assert named, f"{doc} names no nox session"
    for name in named:
        assert re.sub(r"-\d\.\d+$", "", name) in SESSIONS, name


def test_every_session_and_command_is_documented_in_the_dev_guide():
    text = TASKS.read_text(encoding="utf-8")
    for name in SESSIONS:
        assert f"`{name}`" in text, name
    c = constants()
    for command in (*c["LINT"], c["TYPECHECK"], c["TESTS"], c["DOCS"], c["PREK"]):
        assert f"`{' '.join(command)}" in text, command
