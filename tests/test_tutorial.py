"""examples/tutorial.ipynb: committed without outputs, plain Python, and it runs.

The notebook is JSON, so it is read with ``json`` (no nbformat), and its code
cells are run in order as one script in a fresh interpreter (no Jupyter kernel:
nbclient and ipykernel would be new dependencies, and the cells are plain
Python, so a kernel would check nothing more).
"""

import json
import os
import re
import subprocess
import sys

import matplotlib
import pytest

from tests.conftest import REPO, SDIST

NOTEBOOK = REPO / "examples" / "tutorial.ipynb"


@pytest.fixture(scope="module")
def notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def code_cells(notebook):
    return [c for c in notebook["cells"] if c["cell_type"] == "code"]


def test_notebook_has_no_outputs(notebook):
    """The guard for 'never commit notebook outputs or figures'."""
    assert notebook["nbformat"] == 4
    assert code_cells(notebook)
    for cell in code_cells(notebook):
        assert cell["outputs"] == []
        assert cell["execution_count"] is None
    for cell in notebook["cells"]:
        assert "attachments" not in cell
    assert "widgets" not in notebook["metadata"]
    assert "image/png" not in NOTEBOOK.read_text(encoding="utf-8")


def test_notebook_is_plain_python_without_local_paths(notebook):
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    for cell in code_cells(notebook):
        for line in "".join(cell["source"]).splitlines():
            assert not line.lstrip().startswith(("%", "!")), line
    text = NOTEBOOK.read_text(encoding="utf-8")
    for leak in ("/Users/", "/home/", "/scratch", ".venv"):
        assert leak not in text


def test_notebook_runs_and_prints_the_documented_numbers(notebook, tmp_path, ex_files):
    """Run every code cell, in order, in a fresh interpreter outside the repo."""
    script = tmp_path / "script" / "tutorial.py"
    script.parent.mkdir()
    script.write_text(
        "\n\n".join("".join(c["source"]) for c in code_cells(notebook)),
        encoding="utf-8",
    )
    work = tmp_path / "work"
    work.mkdir()
    env = {k: v for k, v in os.environ.items() if k != "POLYEQUIL_REFERENCE"}
    if SDIST:  # no checkout copy (D-310): name the folder the tests found
        env["POLYEQUIL_REFERENCE"] = str(ex_files[0].parent)
    env |= {
        "MPLBACKEND": "Agg",
        # On Linux matplotlib caches fonts under $XDG_CACHE_HOME/matplotlib
        # unless MPLCONFIGDIR is set. Point it at this process's (warm) cache:
        # out of the loader's cache, and no 10 s font-list rebuild per run.
        "MPLCONFIGDIR": matplotlib.get_cachedir(),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
    }
    done = subprocess.run(
        [sys.executable, str(script)],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    out = done.stdout
    assert "M = 3 replicas, 70 frames each" in out
    assert "critical t for z = 3 with 2 degrees of freedom: 19.2" in out
    assert "relative uncertainty of a standard error from M = 3: 50%" in out
    # examples/README.md: the late window of the three replicas
    assert "<R^2(19)>/19, t in (1000.0, 5000.0): 1.557 +/- 0.014 (M = 3)" in out
    assert "t = 1.68 against t_c = 19.2" in out  # early - late, paired
    assert "g(r) maximum in the bin [0.95, 1.00) sigma: the FENE bond" in out
    assert "refused: block averaging needs at least 64 samples, got 41" in out
    assert "consistent = True" in out
    assert len(re.findall(r"k_fit = \d\.\d: S0 = ", out)) == 4
    assert "spread of S0 over k_fit: 0.0358 to 0.0386" in out
    assert "against independent bonds (0.2): t = -7.5, t_c = 19.2" in out
    assert len(re.findall(r"<q_\d> = ", out)) == 5
    assert list(work.iterdir()) == []  # no figure or file written
    # a local copy was used: the loader wrote nothing to its cache
    assert not (tmp_path / "cache" / "polyequil").exists()
