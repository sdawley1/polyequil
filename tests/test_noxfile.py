"""Keep noxfile.py, the CI workflow, AGENTS.md and the docs in step.

`noxfile.py` promises to run exactly the commands CI runs. nox is not a
dependency of the project (it runs through `uvx nox`), so the noxfile is
read here with `ast`, never imported, and the workflow is read as text.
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
CI_ONLY_SUMMARY = "--cov-report=markdown-append:"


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


def sessions() -> dict[str, ast.FunctionDef]:
    """Functions decorated with `@nox.session(...)`, by name."""
    found: dict[str, ast.FunctionDef] = {}
    for node in noxfile_tree().body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for deco in node.decorator_list:
            call = deco.func if isinstance(deco, ast.Call) else deco
            if ast.unparse(call) == "nox.session":
                found[node.name] = node
    return found


def session_keyword(name: str, keyword: str) -> object:
    """A keyword of a session's decorator: its literal value, else its source
    text (a constant's name); None if absent."""
    for deco in sessions()[name].decorator_list:
        if isinstance(deco, ast.Call):
            for kw in deco.keywords:
                if kw.arg == keyword:
                    try:
                        return ast.literal_eval(kw.value)
                    except ValueError:
                        return ast.unparse(kw.value)
    return None


def names_used(name: str) -> set[str]:
    return {
        node.id for node in ast.walk(sessions()[name]) if isinstance(node, ast.Name)
    }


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
    """The `run:` commands of a job, folded `>-` blocks joined, split as argv."""
    lines = ci_jobs()[job].splitlines()
    steps: list[list[str]] = []
    for i, line in enumerate(lines):
        match = re.fullmatch(r"(\s*)- run: (.*)", line)
        if match is None:
            continue
        indent, command = len(match.group(1)), match.group(2)
        if command == ">-":
            parts = []
            for nxt in lines[i + 1 :]:
                if len(nxt) - len(nxt.lstrip()) <= indent + 2:
                    break
                parts.append(nxt.strip())
            command = " ".join(parts)
        steps.append(shlex.split(command))
    return steps


# ============================================================
# NOXFILE <-> CI
# ============================================================


def test_check_job_runs_the_noxfile_commands_in_order():
    c = constants()
    sync, lint, typecheck, tests = (c["SYNC"], c["LINT"], c["TYPECHECK"], c["TESTS"])
    steps = run_steps("check")
    assert steps[0] == ["uv", *sync]
    assert steps[1:3] == [["uv", "run", *cmd] for cmd in lint]
    assert steps[3] == ["uv", "run", *typecheck]
    # The step-summary report needs $GITHUB_STEP_SUMMARY, which exists only
    # on CI; it is the single argument the noxfile leaves out.
    *pytest_argv, summary = steps[4]
    assert pytest_argv == ["uv", "run", *tests]
    assert summary.startswith(CI_ONLY_SUMMARY)
    assert len(steps) == 5


def test_docs_job_runs_the_noxfile_commands():
    c = constants()
    assert run_steps("docs") == [
        ["uv", *c["SYNC"], "--group", "docs"],
        ["uv", "run", *c["DOCS"]],
    ]
    assert f'python-version: "{c["NEWEST"]}"' in ci_jobs()["docs"]


def test_python_versions_match_the_ci_matrix():
    matrix = set(re.findall(r'python: "(\d\.\d+)"', ci_jobs()["check"]))
    assert set(constants()["PYTHONS"]) == matrix
    for name in ("tests", "mypy"):
        assert session_keyword(name, "python") == "PYTHONS"


def test_pre_commit_job_is_the_prek_session():
    # prek-action runs `prek run --all-files` unless given extra_args.
    job = ci_jobs()["pre-commit"]
    assert "j178/prek-action" in job
    assert "extra_args" not in job
    assert constants()["PREK"] == ("prek", "run", "--all-files")


@pytest.mark.parametrize(
    ("session", "constant"),
    [
        ("lint", "LINT"),
        ("mypy", "TYPECHECK"),
        ("tests", "TESTS"),
        ("docs", "DOCS"),
        ("prek", "PREK"),
    ],
)
def test_each_ci_session_runs_its_constant(session, constant):
    assert constant in names_used(session)


# ============================================================
# NOXFILE <-> AGENTS.md AND pyproject.toml
# ============================================================


def test_marker_sessions_are_the_registered_markers_and_opt_in():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    registered = {
        m.split(":")[0] for m in pyproject["tool"]["pytest"]["ini_options"]["markers"]
    }
    assert set(constants()["MARKERS"]) == registered
    for name in (*registered, "extended"):
        assert name in sessions()
        assert session_keyword(name, "default") is False
    for name in ("lint", "mypy", "tests", "docs", "prek"):
        assert session_keyword(name, "default") is None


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
    named = set(re.findall(r"uvx nox -s ([\w.-]+)", text))
    assert named, f"{doc} names no nox session"
    known = set(sessions())
    for name in named:
        assert re.sub(r"-\d\.\d+$", "", name) in known, name


def test_every_session_is_documented_in_the_dev_guide():
    text = (ROOT / "docs" / "dev" / "tasks.md").read_text(encoding="utf-8")
    for name in sessions():
        assert f"`{name}`" in text, name
