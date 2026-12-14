"""docs/course.md: the course map cites only paths and names that exist.

The page maps each week of the course to the files that cover it. Every
inline code span outside a fenced block that looks like a repository path
(``src/polyequil/execution.py``), a path with a definition
(``tests/test_pair.py::test_name``) or a package name
(``polyequil.backends.array_namespace``) is checked here, so the page cannot
rot silently when a file is moved or renamed.

An entry whose pull request is still open carries a MyST inline attribute,
``{pending="#N"}``, and is skipped with that reason until the attribute is
removed after the merge. Until then a guard fails as soon as the
changelog shows that PR as merged, so no stale marker can survive a merge.
In an unpacked sdist, paths outside the sdist's include list are skipped.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import importlib
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

# ----- third party -----
import pytest

# ----- local -----
from tests.conftest import REPO, SDIST

# ============================================================
# PARSING
# ============================================================

PAGE = REPO / "docs" / "course.md"
WEEKS = range(13)  # weeks 0-12 of the course; WebAssembly is a bonus section

FENCE = re.compile(r"^(```|~~~).*?^\1\s*$", re.MULTILINE | re.DOTALL)
SPAN = re.compile(r"`([^`\n]+)`(\{[^}\n]*\})?")
PENDING = re.compile(r'^\{pending="(#\d+)"\}$')
EXTENSIONS: tuple[str, ...] = (
    *(".py", ".md", ".toml", ".yml", ".yaml", ".lock", ".cpp", ".h"),
    *(".txt", ".slurm", ".in", ".ipynb", ".cfg"),
)
PYTHON_NAME = re.compile(r"[A-Za-z_]\w*")


@dataclass(frozen=True)
class Citation:
    """One cited path or name, with the pull request it waits for, if any."""

    text: str
    pending: str | None


def citations(markdown: str) -> list[Citation]:
    """Every checkable inline code span outside fenced blocks, in order."""
    found = []
    for span in SPAN.finditer(FENCE.sub("", markdown)):
        text, attrs = span.group(1), span.group(2)
        if not (is_path(text) or is_name(text)):
            continue
        pending = None
        if attrs is not None:
            match = PENDING.match(attrs)
            assert match, f'attribute {attrs!r} on `{text}` is not {{pending="#N"}}'
            pending = match.group(1)
        found.append(Citation(text, pending))
    return found


def is_path(text: str) -> bool:
    """A repository path, optionally followed by ``::name``."""
    path = text.split("::")[0]
    if " " in path or path.startswith(("http", "-", "$")):
        return False
    return "/" in path or path.startswith(".") or path.endswith(EXTENSIONS)


def is_name(text: str) -> bool:
    """A dotted name inside the package, e.g. ``polyequil.cli.main``."""
    parts = text.split(".")
    return parts[0] == "polyequil" and all(PYTHON_NAME.fullmatch(p) for p in parts)


def missing_reason(text: str, root: Path) -> str | None:
    """Why a cited path or name does not exist, or None if it does."""
    if is_name(text):
        return _name_reason(text)
    path, _, name = text.partition("::")
    target = root / path.rstrip("/")
    if not target.exists():
        return f"{path} does not exist"
    if name and not _defines(target, name):
        return f"{path} defines no {name}"
    return None


def _defines(path: Path, name: str) -> bool:
    """Whether a source file defines ``name`` (def, class or assignment)."""
    pattern = rf"^\s*((async\s+)?def|class)\s+{name}\b|^{name}\s*[:=]"
    return (
        re.search(pattern, path.read_text(encoding="utf-8"), re.MULTILINE) is not None
    )


def _name_reason(text: str) -> str | None:
    """Import the longest module prefix of ``text``, then look up the rest."""
    parts = text.split(".")
    for cut in range(len(parts), 0, -1):
        module = ".".join(parts[:cut])
        try:
            obj = importlib.import_module(module)
        except ModuleNotFoundError as error:
            if error.name is None or not module.startswith(error.name):
                raise  # a missing dependency inside an existing module
            continue
        for attr in parts[cut:]:
            if not hasattr(obj, attr):
                return f"{text}: {'.'.join(parts[:cut])} has no {attr}"
            obj = getattr(obj, attr)
        return None
    return f"{text}: no such module"


def sdist_paths() -> tuple[str, ...]:
    """Top-level paths an unpacked sdist holds."""
    hatch = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["hatch"]
    return (*hatch["build"]["targets"]["sdist"]["only-include"], "pyproject.toml")


# ============================================================
# EXAMPLE TESTS
# ============================================================

TEXT = PAGE.read_text(encoding="utf-8")
CITED = citations(TEXT)


@pytest.mark.parametrize("citation", CITED, ids=[c.text for c in CITED])
def test_every_cited_path_and_name_exists(citation):
    """A pending entry waits for its PR; anything else must exist now."""
    if citation.pending is not None:
        pytest.skip(f"pending: {citation.pending} is not merged yet")
    if SDIST and is_path(citation.text) and not citation.text.startswith(sdist_paths()):
        pytest.skip(f"{citation.text} is not shipped in the sdist")
    assert missing_reason(citation.text, REPO) is None


def week_sections(markdown: str) -> dict[int, tuple[str, str]]:
    """Week number -> (heading title, section text) of each ``## Week N:``."""
    weeks = {}
    for section in re.split(r"^## ", markdown, flags=re.MULTILINE):
        match = re.match(r"Week (\d+): (.+)", section)
        if match:
            weeks[int(match.group(1))] = (match.group(2).strip(), section)
    return weeks


def test_every_week_has_a_section_with_citations_and_a_command():
    """Weeks 0-12 each get a heading, a citation that exists now (not only
    pending ones) and a command."""
    weeks = week_sections(TEXT)
    assert sorted(weeks) == list(WEEKS)
    for week, (_, section) in weeks.items():
        present = [c for c in citations(section) if c.pending is None]
        assert present, f"week {week} cites nothing that is merged"
        assert "```bash" in section, f"week {week} gives no command to try"


def test_the_status_table_has_one_row_per_week_section():
    """The table a reader sees first names the same weeks and topics as the
    section headings."""
    rows = {
        int(week): topic.strip()
        for week, topic in re.findall(r"^\| (\d+) \| ([^|]+) \|", TEXT, re.MULTILINE)
    }
    titles = {week: title for week, (title, _) in week_sections(TEXT).items()}
    assert rows == titles


def test_no_pending_marker_names_a_pull_request_in_the_changelog():
    """Temporary guard: every changelog entry ends with its PR number, so a
    marker whose PR is listed there has merged and must be removed."""
    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    stale = sorted(
        {c.pending for c in CITED if c.pending and f"{c.pending})" in changelog}
    )
    assert not stale, f"merged, remove the pending markers: {stale}"


def test_the_page_is_in_the_toctree_and_linked_from_the_readme():
    """A page left out of the toctree fails sphinx -W; the README points to it."""
    index = (REPO / "docs" / "index.md").read_text(encoding="utf-8")
    assert re.search(r"^course$", index, re.MULTILINE)
    assert "docs/course.md" in (REPO / "README.md").read_text(encoding="utf-8")


def test_the_checker_reports_what_is_missing(tmp_path):
    """The parser and checker are not vacuous: bad citations are caught."""
    (tmp_path / "a.py").write_text("def present():\n    pass\nVALUE = 1\n")
    page = (
        'Cited `a.py::present`, `a.py::VALUE`, `b/c.py`{pending="#7"},\n'
        "`a.py::absent`, `nope.py`, `polyequil.errors.ValidationError`,\n"
        "`polyequil.errors.NoSuchError`, and `not a path`.\n\n"
        "```bash\nuv run something src/ignored.py\n```\n"
    )
    found = citations(page)
    assert [c.text for c in found] == [
        "a.py::present",
        "a.py::VALUE",
        "b/c.py",
        "a.py::absent",
        "nope.py",
        "polyequil.errors.ValidationError",
        "polyequil.errors.NoSuchError",
    ]
    assert found[2].pending == "#7"
    reasons = [missing_reason(c.text, tmp_path) for c in found]
    assert reasons[0] is None and reasons[1] is None and reasons[5] is None
    assert reasons[3] == "a.py defines no absent"
    assert reasons[4] == "nope.py does not exist"
    assert reasons[6] is not None and "NoSuchError" in reasons[6]


def test_a_malformed_pending_attribute_is_refused():
    """Only {pending="#N"} is understood; a typo must not hide an entry."""
    with pytest.raises(AssertionError, match="pending"):
        citations("`src/x.py`{pending=67}")
