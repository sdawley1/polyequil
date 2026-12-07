"""The scripts in examples/ run after install and give the documented numbers."""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load(name: str) -> ModuleType:
    """Import ``examples/<name>.py`` as a module without running its main()."""
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_equilibration_writes_the_figure_and_summary(tmp_path, capsys):
    example = load("check_equilibration")
    out = tmp_path / "equilibration.png"
    example.main(["--out", str(out)])
    assert out.stat().st_size > 10_000
    printed = capsys.readouterr().out
    assert "t in [1000, 5000] tau: 1.557 ± 0.014" in printed


def test_check_equilibration_relaxes_towards_the_late_plateau():
    example = load("check_equilibration")
    rg2, r2 = example.analyse()
    assert rg2.mean.shape == (70,)
    end_to_end = r2.mean[:, -1] / example.SEPARATIONS[-1]  # <R^2(19)>/19 per window
    assert np.all(np.diff(end_to_end) < 0)  # early > middle > late
    assert 1.50 < end_to_end[-1] < 1.60  # trajectories/ex/README.md: plateau ~1.52
