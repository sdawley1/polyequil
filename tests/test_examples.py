"""The scripts in examples/ run after install and give the documented numbers."""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from polyequil.errors import ValidationError

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def load(name: str) -> ModuleType:
    """Import ``examples/<name>.py`` as a module without running its main()."""
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_equilibration_writes_the_figure_and_summary(tmp_path, capsys, ex_files):
    example = load("check_equilibration")
    out = tmp_path / "equilibration.png"
    example.main(["--out", str(out), "--window", "1000", "5000"])
    assert out.stat().st_size > 10_000
    printed = capsys.readouterr().out
    assert "t in [1000, 5000] tau: 1.557 ± 0.014" in printed
    assert printed.count(" tau: ") == 1  # only the requested window


def test_check_equilibration_relaxes_towards_the_late_plateau(ex_files):
    example = load("check_equilibration")
    rg2, r2, _ = example.analyse()
    assert rg2.mean.shape == (70,)
    assert rg2.replica_count == r2.replica_count == 3
    n = r2.coordinates.axes[0][1]
    assert n.tolist() == list(range(1, 20))  # every n of the N = 20 chains
    end_to_end = r2.mean[:, -1] / n[-1]  # <R^2(19)>/19 per window
    assert np.all(np.diff(end_to_end) < 0)  # early > middle > late
    assert 1.50 < end_to_end[-1] < 1.60  # trajectories/ex/README.md: plateau ~1.52


def test_check_equilibration_packing_is_relaxed_from_the_first_frame(ex_files):
    example = load("check_equilibration")
    _, _, gr = example.analyse()
    assert [tuple(w) for w in gr.times] == [(0.0, 0.0), (5000.0, 5000.0)]
    r = gr.coordinates.axes[0][1]
    assert r.shape == (example.N_BINS,)
    assert np.all(gr.mean[:, r < 0.8] == 0.0)  # WCA core: no pair closer than ~0.8
    peak = r[np.argmax(gr.mean, axis=1)]
    assert np.all(np.abs(peak - 0.97) < 0.05)  # first shell at the bond length
    assert np.allclose(gr.mean[0], gr.mean[1], atol=0.15)  # first frame = last


def test_check_equilibration_needs_two_replicas(tmp_path, ex_files):
    (tmp_path / ex_files[0].name).symlink_to(ex_files[0])
    with pytest.raises(ValidationError, match=r"1 \.h5 replica.*at least 2"):
        load("check_equilibration").analyse(tmp_path)
