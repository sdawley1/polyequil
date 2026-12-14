"""Plain-text hygiene of the Markdown documentation (WP15, D-344)."""

import re
from pathlib import Path

import pytest

DOCS = sorted(Path(__file__).resolve().parents[1].glob("docs/**/*.md"))
# every C0 control character and DEL except the newline: a tab or carriage
# return in Markdown is almost always an escape that a script interpreted
CONTROL = re.compile(r"[\x00-\x09\x0b-\x1f\x7f]")


def test_the_docs_are_found():
    assert Path(__file__).resolve().parents[1] / "docs" / "design.md" in DOCS


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_regression_D344_docs_have_no_control_characters(path):
    """D-344: a written ``\\t`` and ``\\r`` became a tab and breaks in design 7.4."""
    text = path.read_bytes().decode("utf-8")  # read_text would turn \r into \n
    found = [
        (text.count("\n", 0, m.start()) + 1, repr(m.group()))
        for m in CONTROL.finditer(text)
    ]
    assert not found, f"{path.name}: control characters at (line, char) {found}"
