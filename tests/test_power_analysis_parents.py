"""Tests of chain-scale tau_int from the parent productions (D-165, WP9)."""

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil.conventions import POWER_ANALYSIS_PARENTS
from polyequil.errors import FormatError, ValidationError
from polyequil.melts import runset
from polyequil.observables.autocorrelation import RESOLVED
from polyequil.power_analysis.analysis import OPTIONS, POWER, analyse, check_options
from polyequil.power_analysis.parents import open_parents, parent_window_times
from polyequil.topology import linear_chains
from tests.conftest import (
    PARENT_FAST_STEPS,
    PARENT_SLOW_STEPS,
    PARENT_UNTIL_STEPS,
    parent_steps,
    write_parent_productions,
    write_power_set,
)

WINDOWS = ((1.0, 10.0), (10.0, 100.0))
GRID = (4, 16)
CHAIN = ("centred_s_q0", "axial_order", "msid_n5", "rg2")  # of 6-bead chains
DT = 0.01
T_EQ, T_END = 1000.0, 20000.0  # inside the slow part of a 201-frame production


def strict(path):
    """A JSON file read as strict JSON (no NaN or Infinity)."""
    return json.loads(path.read_text(), parse_constant=pytest.fail)


PHI = math.sqrt(0.5)  # rho_j = 0.5^j per 100 tau of a quadratic diagnostic


def parent_set(tmp_path, *, replicas=8, phi=PHI, **parents):
    """A set whose continuation cannot resolve the chain scale (phi = 0.999
    per 0.5 tau over 20 tau) and its parents' productions."""
    set_dir = tmp_path / "set"
    write_power_set(set_dir, replicas=replicas, n_frames=41, phi=0.999, seed=5)
    write_parent_productions(set_dir, phi=phi, **parents)
    return set_dir


def analyse_parents(set_dir, **kwargs):
    """analyse with the parents of set_dir over [T_EQ, T_END]."""
    options = {
        "windows": WINDOWS, "replicas": GRID, "parents_from": set_dir,
        "parent_window": (T_EQ, T_END),
    } | kwargs  # fmt: skip
    return analyse(set_dir, **options)


# ============================================================
# parent_window_times: the uniform part of a two-rate grid
# ============================================================


def test_the_window_of_the_kg_production_grid_is_its_slow_part():
    # stages/production.in at dt = 0.01: 5 tau to 100 tau, then 100 tau
    times = DT * parent_steps(201)
    found = parent_window_times(times, 4000.0, 20000.0, tolerance=1e-6)
    np.testing.assert_array_equal(found, 100.0 * np.arange(40, 201))
    assert found.dtype == np.float64


def test_a_window_inside_the_dense_part_is_uniform_too():
    times = DT * parent_steps(201)
    found = parent_window_times(times, 10.0, 50.0, tolerance=1e-6)
    np.testing.assert_allclose(found, 5.0 * np.arange(2, 11), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("t_eq", "end", "message"),
    [
        (50.0, 400.0, "not uniform"),  # 5 tau then 100 tau
        (4000.0, 20100.0, "ends after"),
        (4000.0, 4050.0, "at least 2 frames"),
        (-1.0, 400.0, "t_eq"),
        (400.0, 400.0, "t_eq"),
        (math.nan, 400.0, "t_eq"),
        (400.0, math.inf, "t_eq"),
    ],
)
def test_a_window_off_the_uniform_part_is_refused(t_eq, end, message):
    with pytest.raises(ValidationError, match=message):
        parent_window_times(DT * parent_steps(201), t_eq, end, tolerance=1e-6)


def test_the_refusal_names_where_the_uniform_part_starts():
    with pytest.raises(ValidationError, match=r"from t = 100 "):
        parent_window_times(DT * parent_steps(201), 50.0, 4000.0, tolerance=1e-6)


def test_a_missing_frame_in_the_window_is_refused():
    steps = parent_steps(201)
    times = DT * steps[steps != 50 * PARENT_SLOW_STEPS]
    with pytest.raises(ValidationError, match="not uniform"):
        parent_window_times(times, 1000.0, 20000.0, tolerance=1e-6)


@settings(max_examples=200, deadline=None)
@given(
    fast=st.integers(1, 20),
    ratio=st.integers(1, 10),
    dense=st.integers(0, 10),
    slow=st.integers(2, 60),
    edges=st.tuples(st.integers(0, 10**6), st.integers(0, 10**6)),
)
@example(fast=500, ratio=20, dense=1, slow=201, edges=(400000, 2000000))  # D-165
@example(fast=500, ratio=20, dense=1, slow=201, edges=(5000, 2000000))
def test_the_window_is_its_frames_exactly_when_they_are_uniform(
    fast, ratio, dense, slow, edges
):
    """Integer steps are the oracle: the window's frames are returned (at dt)
    exactly when there are 2 or more, equally spaced; else it is refused."""
    every = fast * ratio
    steps = np.unique(
        np.concatenate([np.arange(0, dense * every, fast), every * np.arange(slow)])
    )
    last = int(steps[-1])
    a, b = sorted(edges)
    a, b = a % (last + 1), b % (last + 1)
    a, b = min(a, b), max(a, b)
    inside = steps[(steps >= a) & (steps <= b)]
    uniform = inside.size >= 2 and np.unique(np.diff(inside)).size == 1
    call = (DT * steps, DT * a, DT * b)
    if b <= a or not uniform:
        with pytest.raises(ValidationError):
            parent_window_times(*call, tolerance=DT * 1e-3)
        return
    found = parent_window_times(*call, tolerance=DT * 1e-3)
    np.testing.assert_allclose(found, DT * inside, rtol=1e-12, atol=0.0)


# ============================================================
# D-165: chain-scale tau_int from the parent productions
# ============================================================


def test_regression_D165_chain_scale_tau_int_comes_from_the_parent_productions(
    tmp_path,
):
    """D-165: the continuation leaves R_g^2 and the MSID at N - 1 unresolved;
    the parents' slow grid resolves them, to the exact planted tau_int."""
    set_dir = parent_set(tmp_path)
    report = analyse_parents(set_dir)
    for name in ("rg2", "msid_n5"):
        entry = report["diagnostics"][name]
        assert entry["tau_source"] == "parents", name
        assert entry["dense"]["tau"]["status"] != RESOLVED, name
        tau = entry["tau"]
        assert tau["status"] == RESOLVED, name
        # phi^2 = 1/2 per 100 tau: tau_int = 100 (1 + 1/2) / (2 (1 - 1/2)) = 150
        assert abs(tau["value"] - 150.0) < 3.0 * tau["error"], name
        assert entry["series"] == {"spacing": 100.0, "length": 191, "replicas": 8}
        assert entry["model"]["status"] == "computed", name
        assert entry["model"]["sigma_d"] is not None
        assert entry["preferred"] == "model"
    # MSID at n = 5 of 6-bead chains, unit Gaussian bond components: sd
    # sqrt(50) (test_planted_ar1_bonds_give_the_exact_tau_of_rg2)
    sd = report["diagnostics"]["msid_n5"]["sd"]
    assert sd == pytest.approx(math.sqrt(50.0), rel=0.1)
    for name in CHAIN:
        assert report["diagnostics"][name]["tau_source"] == "parents", name
        assert "parent productions" in report["diagnostics"][name]["note"]
    for name in ("s_kmin", "msid_n2", "pressure"):
        assert report["diagnostics"][name]["tau_source"] == "dense", name
        assert "dense" not in report["diagnostics"][name]


@settings(max_examples=4, deadline=None)
@given(phi2=st.sampled_from([0.25, 0.5, 0.6]), seed=st.integers(0, 2**16))
@example(phi2=0.5, seed=7)  # the D-165 repro
def test_any_planted_parent_tau_is_measured_on_the_slow_grid(
    tmp_path_factory, phi2, seed
):
    """D-165: for any planted rho_j = phi2^j on the parents' 100 tau grid,
    the parents' tau_int of R_g^2 is within 3 s.e. of 100 (1 + phi2) / (2 (1 -
    phi2)) and only a resolved one feeds the model."""
    tmp = tmp_path_factory.mktemp("planted")
    set_dir = parent_set(tmp, phi=math.sqrt(phi2), seed=seed)
    entry = analyse_parents(set_dir)["diagnostics"]["rg2"]
    tau = entry["tau"]
    exact = 100.0 * (1.0 + phi2) / (2.0 * (1.0 - phi2))
    if tau["status"] == RESOLVED:
        assert abs(tau["value"] - exact) < 3.0 * tau["error"]
        assert entry["model"]["status"] == "computed"
    else:
        assert tau["value"] is None and entry["model"]["sigma_d"] is None


def test_power_json_records_the_parents_and_their_grid(tmp_path):
    set_dir = parent_set(tmp_path, replicas=4)
    report = analyse_parents(set_dir)
    out = set_dir / "power_analysis"
    assert strict(out / POWER) == json.loads(json.dumps(report))
    parents = report["parents"]
    restarts = [
        hashlib.sha256((set_dir / f"rep{i:03d}" / "final.restart").read_bytes())
        for i in range(4)
    ]
    assert parents == {
        "set": str(set_dir),
        "t_eq": T_EQ,
        "window": [T_EQ, T_END],
        "grid": {"first": T_EQ, "last": T_END, "every": 100.0, "count": 191},
        "timestep": DT,
        "replicas": ["rep000", "rep001", "rep002", "rep003"],
        "dumps": [f"rep{i:03d}/traj.lammpstrj" for i in range(4)],
        "restart_sha256": [h.hexdigest() for h in restarts],
        "diagnostics": sorted(CHAIN),
        "convention": POWER_ANALYSIS_PARENTS,
    }
    options = strict(out / OPTIONS)
    assert options["parents_from"] == str(set_dir)
    assert options["parent_window"] == [T_EQ, T_END]


def test_without_parents_nothing_changes_but_the_source(tmp_path):
    write_power_set(tmp_path / "set")
    report = analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    assert report["parents"] is None
    assert report["options"]["parents_from"] is None
    assert report["options"]["parent_window"] is None
    for name, entry in report["diagnostics"].items():
        assert entry["tau_source"] == "dense", name
        assert "dense" not in entry


def test_the_set_is_not_written_into(tmp_path):
    set_dir = parent_set(tmp_path, replicas=4)
    before = {p: p.stat().st_mtime_ns for p in set_dir.rglob("*") if p.is_file()}
    analyse_parents(set_dir)
    after = {p: p.stat().st_mtime_ns for p in set_dir.rglob("*") if p.is_file()}
    new = {p.relative_to(set_dir).as_posix() for p in set(after) - set(before)}
    assert new == {
        "power_analysis/power.json", "power_analysis/power_options.json",
        "power_analysis/.lock",  # output_lock's, as without parents
    }  # fmt: skip
    assert all(after[p] == before[p] for p in before)


def test_the_parents_may_live_in_a_copy_of_the_set(tmp_path):
    set_dir = parent_set(tmp_path, replicas=4)
    copy = tmp_path / "copy"
    shutil.copytree(set_dir, copy, ignore=shutil.ignore_patterns("power_analysis"))
    report = analyse_parents(set_dir, parents_from=copy)
    assert report["parents"]["set"] == str(copy)
    same = analyse_parents(set_dir)
    assert report["diagnostics"] == same["diagnostics"]


def test_open_parents_gives_the_window_of_every_parent(tmp_path):
    set_dir = parent_set(tmp_path, replicas=4)
    manifest = json.loads((set_dir / "power_analysis/power_analysis.json").read_text())
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    opened = open_parents(
        set_dir, manifest, window=(T_EQ, T_END), topology=linear_chains([6, 6, 6]),
        scratch=scratch,
    )  # fmt: skip
    assert len(opened.ensemble) == 4
    np.testing.assert_array_equal(opened.times, 100.0 * np.arange(10, 201))
    assert opened.spacing == 100.0
    seeds = [t.attrs["root_seed"] for t in opened.ensemble.trajectories]
    assert seeds == [1000, 1001, 1002, 1003]
    assert all(t.path.parent == scratch for t in opened.ensemble.trajectories)


def test_parallel_evaluation_of_the_parents_is_the_serial_one(tmp_path):
    from polyequil.execution import ExecutionPolicy

    set_dir = parent_set(tmp_path, replicas=4)
    serial = analyse_parents(set_dir)["diagnostics"]
    policy = ExecutionPolicy("outer", total_cpus=2, ensemble_workers=2)
    assert analyse_parents(set_dir, execution=policy)["diagnostics"] == serial


# ============================================================
# The error contract
# ============================================================


def edit_manifest(set_dir, change):
    """Apply change(manifest) to the set's power_analysis.json."""
    path = set_dir / "power_analysis" / "power_analysis.json"
    manifest = json.loads(path.read_text())
    change(manifest)
    path.write_text(json.dumps(manifest))


def other_set(tmp_path):
    """Another set's parents: the same layout, other seeds and restarts."""
    other = tmp_path / "other"
    write_power_set(other, replicas=4, n_frames=41, seed=9)
    edit_manifest(other, lambda m: [p.update(root_seed=p["root_seed"] + 50)
                                    for p in m["parents"]])  # fmt: skip
    write_parent_productions(other, phi=0.5)
    return other


def remove(path):
    path.unlink()


def corrupt(path):
    path.write_text(path.read_text()[:-40])


@pytest.mark.parametrize(
    ("change", "kwargs", "error", "message"),
    [
        (None, {"parent_window": None}, ValidationError, "t_eq is not recorded"),
        (None, {"parents_from": None}, ValidationError, "--parents-from"),
        (None, {"parent_window": (400.0, 100.0)}, ValidationError, "t_eq"),
        (None, {"parent_window": (50.0, 400.0)}, ValidationError, "not uniform"),
        (None, {"parent_window": (T_EQ, 30000.0)}, ValidationError, "ends after"),
        ("other", {}, ValidationError, "root_seed"),
        ("restart", {}, ValidationError, "restart_sha256"),
        ("unrecorded", {}, ValidationError, "records no restart_sha256"),
        ("dump", {}, ValidationError, "traj.lammpstrj does not exist"),
        ("unfinished", {}, ValidationError, "no finished production of rep001"),
        ("chains", {}, ValidationError, "N = 7"),
        ("timestep", {}, ValidationError, "timestep"),
        ("truncated", {}, FormatError, "traj.lammpstrj"),
        ("missing_frame", {}, ValidationError, "not uniform"),
        ("not_a_set", {}, ValidationError, "not a directory"),
    ],
)
def test_parents_that_do_not_match_the_set_are_refused_before_any_write(
    tmp_path, change, kwargs, error, message
):
    set_dir = parent_set(tmp_path, replicas=4)
    rep = set_dir / "rep001"
    parents_from = set_dir
    if change == "other":
        parents_from = other_set(tmp_path)
    elif change == "restart":
        (rep / "final.restart").write_bytes(b"another production")
    elif change == "unrecorded":
        edit_manifest(set_dir, lambda m: m["parents"][1].pop("restart_sha256"))
    elif change == "dump":
        remove(rep / "traj.lammpstrj")
    elif change == "unfinished":
        remove(rep / "final.restart")
    elif change == "chains":
        write_parent_productions(set_dir, phi=0.5, chain_lengths=(7, 7, 7))
    elif change == "timestep":
        edit_manifest(set_dir, lambda m: m.update(timestep=0.005))
    elif change == "truncated":
        corrupt(rep / "traj.lammpstrj")
    elif change == "missing_frame":
        text = (rep / "traj.lammpstrj").read_text()
        cut = text.index(f"ITEM: TIMESTEP\n{50 * PARENT_SLOW_STEPS}\n")
        end = text.index(f"ITEM: TIMESTEP\n{51 * PARENT_SLOW_STEPS}\n")
        (rep / "traj.lammpstrj").write_text(text[:cut] + text[end:])
    elif change == "not_a_set":
        parents_from = tmp_path / "nowhere"
    with pytest.raises(error, match=message):
        analyse_parents(set_dir, **({"parents_from": parents_from} | kwargs))
    assert not (set_dir / "power_analysis" / OPTIONS).exists()
    assert not (set_dir / "power_analysis" / POWER).exists()


@pytest.mark.parametrize(
    ("window", "message"),
    [
        ((1.0,), "parent_window"),
        ((1.0, 2.0, 3.0), "parent_window"),
        (("a", 2.0), "parent_window"),
        ((True, 2.0), "parent_window"),
        ((-1.0, 2.0), "t_eq"),
        ((3.0, 2.0), "t_eq"),
        ((0.0, math.nan), "t_eq"),
    ],
)
def test_check_options_refuses_a_bad_parent_window(window, message):
    with pytest.raises(ValidationError, match=message):
        check_options(parents_from="x", parent_window=window)


def test_check_options_records_the_parents():
    options = check_options(parents_from="sets/a", parent_window=(4000, 20000))
    assert options["parents_from"] == "sets/a"
    assert options["parent_window"] == [4000.0, 20000.0]


# ============================================================
# Command line
# ============================================================


def run_main(*arguments):
    """Run the command in a subprocess; return the finished process."""
    command = [sys.executable, "-m", "polyequil.power_analysis.analysis"]
    return subprocess.run(
        [*command, *map(str, arguments)], capture_output=True, text=True
    )


def test_main_takes_the_parents_and_names_the_source(tmp_path):
    set_dir = parent_set(tmp_path, replicas=4)
    done = run_main(
        set_dir, "--window", 1, 10, "--replicas", 4, "--parents-from", set_dir,
        "--parent-window", T_EQ, T_END,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    lines = {line.split(":")[0]: line for line in done.stdout.splitlines()}
    assert "(parents)" in lines["rg2"]
    assert "(parents)" not in lines["s_kmin"]
    report = strict(set_dir / "power_analysis" / POWER)
    assert report["parents"]["window"] == [T_EQ, T_END]


def test_main_refuses_parents_without_a_window_with_exit_1(tmp_path):
    set_dir = parent_set(tmp_path, replicas=4)
    done = run_main(set_dir, "--parents-from", set_dir)
    assert done.returncode == 1
    assert "t_eq is not recorded" in done.stderr


def test_the_two_rate_grid_constants_are_the_production_defaults():
    text = (runset.MODELS.parent / "stages" / "production.in").read_text()
    for name, steps in (
        ("dumpevery", PARENT_FAST_STEPS),
        ("fastuntil", PARENT_UNTIL_STEPS),
        ("slowevery", PARENT_SLOW_STEPS),
    ):
        found = re.search(rf"^variable\s+{name}\s+index\s+(\d+)$", text, re.M)
        assert found is not None and int(found.group(1)) == steps, name
