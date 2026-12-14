"""Tests of chain-scale tau_int from the parent productions (D-165, WP9)."""

import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil.conventions import POWER_ANALYSIS_DRIFT_Z, POWER_ANALYSIS_PARENTS
from polyequil.errors import FormatError, ValidationError
from polyequil.melts import runset
from polyequil.observables.autocorrelation import RESOLVED
from polyequil.power_analysis import analysis, parents
from polyequil.power_analysis.analysis import (
    OPTIONS,
    POWER,
    analyse,
    check_options,
    print_report,
)
from polyequil.power_analysis.estimate import frame_paired_sd, ou_time
from polyequil.power_analysis.parents import (
    check_parent_window,
    open_parents,
    parent_window_times,
)
from polyequil.topology import linear_chains
from tests.conftest import (
    PARENT_FAST_STEPS,
    PARENT_SLOW_STEPS,
    PARENT_UNTIL_STEPS,
    ar1_ensemble,
    discrete_rouse,
    parent_steps,
    read_strict,
    run_power_analyse,
    write_parent_productions,
    write_power_set,
)

# one window below the parents' 100 tau spacing, one on it (D-250)
WINDOWS = ((10.0, 100.0), (100.0, 1000.0))
GRID = (4, 16)
CHAIN = ("centred_s_q0", "axial_order", "msid_n5", "rg2")  # of 6-bead chains
DT = 0.01
T_EQ, T_END = 1000.0, 20000.0  # inside the slow part of a 201-frame production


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
    alone = analyse(set_dir, windows=WINDOWS, replicas=GRID)["diagnostics"]
    note = analysis.PARENT_NOTE.format(t_eq=T_EQ, end=T_END, every=100.0, run_time=20.0)
    for name in ("rg2", "msid_n5"):
        entry = report["diagnostics"][name]
        assert entry["tau_source"] == "parents", name
        assert entry["note"] == note, name
        # the continuation's own entry, exactly as without parents
        assert entry["dense"] == {k: alone[name][k] for k in ("series", "sd", "tau")}
        assert entry["dense"]["tau"]["status"] != RESOLVED, name
        tau = entry["tau"]
        assert tau["status"] == RESOLVED, name
        # phi^2 = 1/2 per 100 tau: tau_int = 100 (1 + 1/2) / (2 (1 - 1/2)) = 150
        assert abs(tau["value"] - 150.0) < 3.0 * tau["error"], name
        assert entry["series"] == {"spacing": 100.0, "length": 191, "replicas": 8}
        model = entry["model"]
        assert model["status"] == "computed", name
        # [10, 100] lies below the parents' spacing: not modelled (D-250)
        assert model["window_status"] == ["not_computed", "computed"], name
        assert model["sigma_d"][0] is None and model["sigma_d"][1] > 0.0
        assert entry["preferred"] == "model"
    # MSID at n = 5 of 6-bead chains, unit Gaussian bond components: sd
    # sqrt(50) (test_planted_ar1_bonds_give_the_exact_tau_of_rg2)
    sd = report["diagnostics"]["msid_n5"]["sd"]
    assert sd == pytest.approx(math.sqrt(50.0), rel=0.1)
    for name in CHAIN:  # the continuation's, where it resolves (D-250)
        entry = report["diagnostics"][name]
        resolved = alone[name]["tau"]["status"] == RESOLVED
        assert entry["tau_source"] == ("dense" if resolved else "parents"), name
    for name in ("s_kmin", "msid_n2", "pressure"):
        assert report["diagnostics"][name]["tau_source"] == "dense", name
        assert "dense" not in report["diagnostics"][name]
        assert "parents" not in report["diagnostics"][name]


@pytest.mark.slow
@pytest.mark.parametrize(("phi2", "seed"), [(0.5, 0), (0.5, 4), (0.6, 1), (0.6, 4)])
def test_a_planted_parent_tau_is_measured_on_the_slow_grid(tmp_path, phi2, seed):
    """D-165: a planted rho_j = phi2^j on the parents' 100 tau grid gives the
    parents' tau_int of R_g^2, 100 (1 + phi2) / (2 (1 - phi2)), within 4 s.e.

    Fixed seeds (docs/dev/testing.md section 3). 4 s.e., not 3: the error of
    autocorrelation_time undercovers on 8 replicas of 191 frames (D-254); the
    seeds include the two farthest of 16 (z = -2.8 and -2.5).
    """
    set_dir = parent_set(tmp_path, phi=math.sqrt(phi2), seed=seed)
    entry = analyse_parents(set_dir)["diagnostics"]["rg2"]
    tau = entry["tau"]
    exact = 100.0 * (1.0 + phi2) / (2.0 * (1.0 - phi2))
    assert tau["status"] == RESOLVED
    assert abs(tau["value"] - exact) < 4.0 * tau["error"]
    assert entry["model"]["status"] == "computed"


def test_power_json_records_the_parents_and_their_grid(tmp_path):
    set_dir = parent_set(tmp_path, replicas=4)
    report = analyse_parents(set_dir)
    out = set_dir / "power_analysis"
    assert read_strict(out / POWER) == json.loads(json.dumps(report))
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
    options = read_strict(out / OPTIONS)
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

    set_dir = parent_set(tmp_path, replicas=3, slow_frames=60)
    window = {"parent_window": (T_EQ, 5900.0)}
    serial = analyse_parents(set_dir, **window)["diagnostics"]
    policy = ExecutionPolicy("outer", total_cpus=2, ensemble_workers=2)
    found = analyse_parents(set_dir, execution=policy, **window)["diagnostics"]
    assert found == serial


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
        ("first_frame", {}, ValidationError, "not those of the first production"),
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
    elif change == "first_frame":  # rep001's own window [1100, 20000] is uniform
        text = (rep / "traj.lammpstrj").read_text()
        cut = text.index(f"ITEM: TIMESTEP\n{10 * PARENT_SLOW_STEPS}\n")
        end = text.index(f"ITEM: TIMESTEP\n{11 * PARENT_SLOW_STEPS}\n")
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


def test_main_takes_the_parents_and_names_the_source(tmp_path):
    set_dir = parent_set(tmp_path, replicas=4)
    done = run_power_analyse(
        set_dir, "--window", 1, 10, "--replicas", 4, "--parents-from", set_dir,
        "--parent-window", T_EQ, T_END,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    lines = {line.split(":")[0]: line for line in done.stdout.splitlines()}
    assert "(parents)" in lines["rg2"]
    assert "(parents)" not in lines["s_kmin"]
    report = read_strict(set_dir / "power_analysis" / POWER)
    assert report["parents"]["window"] == [T_EQ, T_END]


def test_main_refuses_parents_without_a_window_with_exit_1(tmp_path):
    set_dir = parent_set(tmp_path, replicas=4)
    done = run_power_analyse(set_dir, "--parents-from", set_dir)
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


# ============================================================
# D-250: the parents' model only where the parents sample; the
# continuation's tau_int where it resolves
# ============================================================

ALL_WINDOWS = ((1.0, 10.0), (10.0, 100.0), (100.0, 1000.0), (1000.0, 3000.0))


def ar1_with_tau(tau_int, spacing, n, seed, replicas=16):
    """(n, M) AR(1) series with tau_int (tau) at spacing (tau), exactly."""
    g = 2.0 * tau_int / spacing
    return ar1_ensemble((g - 1.0) / (g + 1.0), n, replicas, seed)


def chain_diagnostics(dense, parent=None, spacing=100.0, windows=ALL_WINDOWS):
    """_diagnostics of one chain-scale diagnostic, ``centred_s_q0`` (a scale
    "chain" name), from its continuation series at 0.5 tau and, optionally,
    its parents' series at ``spacing``."""
    options = check_options(windows=windows, replicas=GRID)
    plan = {"scales": {"centred_s_q0": "chain"}, "replicas": 16, "chain_length": 50}
    count = dense.shape[0]
    manifest = {
        "frames": {"every": 0.5, "count": count},
        "options": {"thermo_every": 1.0},
    }
    record = {"t_eq": 6000.0, "window": [6000.0, 20000.0], "grid": {"every": spacing}}
    chain = None
    if parent is not None:
        series = {"centred_s_q0": parent}
        chain = {"series": series, "spacing": spacing, "record": record}
    return analysis._diagnostics(
        {"centred_s_q0": dense}, plan, options, manifest, {}, chain
    )


SLOW = ar1_with_tau(800.0, 0.5, 1001, seed=1)  # unresolved at 0.5 tau over 500 tau
FAST = ar1_with_tau(10.0, 0.5, 1001, seed=3)  # resolved there


def test_regression_D250_a_parents_model_skips_windows_below_their_spacing():
    """D-250: a parents' tau_int, measured at lags of 100 tau, is not
    extrapolated to [1, 10] and [10, 100] tau."""
    parent = ar1_with_tau(300.0, 100.0, 400, seed=2)
    entry = chain_diagnostics(SLOW, parent)["diagnostics"]["centred_s_q0"]
    assert entry["tau_source"] == "parents"
    assert entry["tau"]["status"] == RESOLVED
    model = entry["model"]
    assert model["status"] == "computed"
    assert model["window_status"] == [
        "not_computed", "not_computed", "computed", "computed",
    ]  # fmt: skip
    assert "100" in model["window_reason"]
    for key in ("sigma_d", "window_sd"):
        assert model[key][:2] == [None, None] and None not in model[key][2:], key
    for m in GRID:
        table = model["detectable_effect"][str(m)]
        assert table[:2] == [None, None] and None not in table[2:]
    # the computed windows are the frame model of estimate, at the parents' tau
    tau_ou = ou_time(entry["tau"]["value"], 100.0)
    grid = analysis.production_grid()
    times = grid[(grid >= 1000.0 - 1e-9) & (grid <= 3000.0 + 1e-9)]
    assert model["sigma_d"][3] == pytest.approx(
        frame_paired_sd(entry["sd"], tau_ou, times), rel=1e-12
    )


@settings(max_examples=40, deadline=None)
@given(
    spacing=st.sampled_from([20.0, 50.0, 100.0, 200.0]),
    starts=st.lists(
        st.sampled_from([1.0, 10.0, 20.0, 50.0, 100.0, 200.0, 1000.0]),
        min_size=1,
        max_size=4,
        unique=True,
    ),
)
@example(spacing=100.0, starts=[1.0, 10.0, 100.0, 1000.0])  # the D-250 repro
def test_a_parents_window_is_modelled_exactly_when_it_starts_on_their_grid(
    spacing, starts
):
    """D-250: window w of a parents' entry is computed iff t0 >= the spacing."""
    windows = [(t0, 3000.0) for t0 in starts]
    parent = ar1_with_tau(3.0 * spacing, spacing, 400, seed=2)
    entry = chain_diagnostics(SLOW, parent, spacing, windows)["diagnostics"]
    model = entry["centred_s_q0"]["model"]
    expected = ["computed" if t0 >= spacing else "not_computed" for t0 in starts]
    assert model["window_status"] == expected
    assert [s is None for s in model["sigma_d"]] == [
        e == "not_computed" for e in expected
    ]
    if "computed" not in expected:
        assert model["status"] == "not_computed"


def test_the_continuations_resolved_tau_is_kept_over_the_parents():
    """D-250 (review S1): tau_int = 10 tau, resolved at 0.5 tau, below the
    parents' 100 tau spacing; the continuation's entry is kept."""
    parent = ar1_with_tau(10.0, 100.0, 141, seed=4)
    alone = chain_diagnostics(FAST)["diagnostics"]["centred_s_q0"]
    entry = chain_diagnostics(FAST, parent)["diagnostics"]["centred_s_q0"]
    assert entry["tau_source"] == "dense"
    assert entry["tau"] == alone["tau"] and entry["model"] == alone["model"]
    assert entry["tau"]["status"] == RESOLVED
    assert entry["parents"]["tau"]["status"] != RESOLVED
    assert entry["parents"]["series"]["spacing"] == 100.0
    assert "dense" not in entry


def test_tau_ints_that_both_resolve_and_differ_are_warned_of():
    parent = ar1_with_tau(300.0, 100.0, 400, seed=2)  # resolved, about 300 tau
    found = chain_diagnostics(FAST, parent)
    entry = found["diagnostics"]["centred_s_q0"]
    assert entry["tau_source"] == "dense"
    assert entry["parents"]["tau"]["status"] == RESOLVED
    assert any(
        w.startswith("centred_s_q0: tau_int of the continuation")
        for w in found["warnings"]
    )


def rouse_acfs(tau_1):
    """rho(t) of R_g^2 and of R_ee^2 (the MSID at N - 1) of the exact discrete
    Rouse chain, N = 50, its slowest mode relaxing in tau_1."""
    rouse = discrete_rouse(50)
    rates = rouse.rates * rouse.tau_rouse / tau_1
    weights = rouse.variances**2 / np.sum(rouse.variances**2)

    def rg2(t):
        return np.exp(-2.0 * np.multiply.outer(t, rates)) @ weights

    def ree2(t):
        return rouse.c_ee(np.asarray(t) * rouse.tau_rouse / tau_1) ** 2

    return {"rg2": rg2, "msid_n49": ree2}


def true_sigma_d(rho, times):
    """Exact paired s.d. / sd of a stationary reversible process on ``times``:
    2 (mean_ij rho(|ti - tj|) - mean_ij rho(ti + tj)) under the root."""
    lag = np.abs(times[:, None] - times[None, :]).ravel()
    total = (times[:, None] + times[None, :]).ravel()
    return math.sqrt(2.0 * (rho(lag).mean() - rho(total).mean()))


# true sigma_d over the OU model's at the tau_int a 100 tau grid measures,
# windows ALL_WINDOWS (the science review of E3, reviews_e3/rouse.out)
ROUSE_TABLE = {
    (1700.0, "rg2"): (1.14, 1.06, 0.98, 0.99),
    (1700.0, "msid_n49"): (1.97, 1.19, 0.88, 0.94),
    (3500.0, "rg2"): (1.16, 1.09, 0.99, 0.98),
    (3500.0, "msid_n49"): (2.22, 1.40, 0.90, 0.89),
}


@pytest.mark.parametrize(("tau_1", "name"), list(ROUSE_TABLE))
def test_the_rouse_chain_shows_why_only_windows_on_the_parents_grid_are_modelled(
    tau_1, name
):
    """D-250, exact reference: for the discrete Rouse chain (N = 50, tau_1 of
    the real k = 0 and k = 1.5 sets) the single-tau model fed with a 100 tau
    grid's tau_int is within 13 % in the windows that start on that grid and
    too small by up to 2.2x below it, which is why those are not computed."""
    rho = rouse_acfs(tau_1)[name]
    tau_int = 100.0 * (0.5 + rho(100.0 * np.arange(1, 4000)).sum())
    tau_ou = ou_time(tau_int, 100.0)
    grid = analysis.production_grid()
    ratios = []
    for t0, t1 in ALL_WINDOWS:
        times = grid[(grid >= t0) & (grid <= t1)]
        ratios.append(true_sigma_d(rho, times) / frame_paired_sd(1.0, tau_ou, times))
    np.testing.assert_allclose(ratios, ROUSE_TABLE[tau_1, name], atol=0.006)
    for (t0, _), ratio in zip(ALL_WINDOWS, ratios, strict=True):
        if t0 >= 100.0:
            assert abs(ratio - 1.0) <= 0.13
    if name == "msid_n49":
        assert min(ratios[:2]) >= 1.19


# ============================================================
# D-251: the drift warning
# ============================================================


def test_regression_D251_a_drift_of_the_real_k15_set_is_warned_of():
    """D-251: drift_z = 2.75 (R_g^2 of N50_k1.5_fjc over [4000, 20000] tau,
    M = 16) is below t_c = 3.59 and was not warned of."""
    assert analysis._drift_warning("rg2", 2.75, "parent window") is not None
    assert "parent window" in analysis._drift_warning("rg2", 2.75, "parent window")
    assert analysis._drift_warning("rg2", 1.99, "continuation") is None


@settings(max_examples=100, deadline=None)
@given(st.floats(-10.0, 10.0, allow_nan=False))
@example(2.75)
@example(-2.0)
@example(1.9999)
def test_a_drift_is_warned_of_exactly_at_the_threshold(drift):
    warned = analysis._drift_warning("rg2", drift, "continuation") is not None
    assert warned == (abs(drift) >= POWER_ANALYSIS_DRIFT_Z)


def test_a_drifting_parent_window_is_named_in_the_warning():
    ramp = np.linspace(0.0, 3.0, 400)[:, None]  # a common transient
    parent = ar1_with_tau(300.0, 100.0, 400, seed=2) + ramp
    found = chain_diagnostics(SLOW, parent)
    assert found["diagnostics"]["centred_s_q0"]["tau_source"] == "parents"
    assert any(
        w.startswith("centred_s_q0: ") and "parent window" in w
        for w in found["warnings"]
    )


# ============================================================
# D-252: SIGTERM leaves no scratch
# ============================================================

SIGTERM_SCRIPT = """
import os, signal, sys
from polyequil.power_analysis import analysis, parents
real = parents._convert
def convert(*a, **k):
    out = real(*a, **k)
    os.kill(os.getpid(), signal.SIGTERM)
    return out
parents._convert = convert
analysis.main(sys.argv[1:])
"""


def test_regression_D252_sigterm_during_the_conversion_leaves_no_scratch(tmp_path):
    """D-252: a SIGTERM (scancel, a time limit) after the first conversion
    left the converted HDF5 in $TMPDIR; it now exits 143 and removes it."""
    set_dir = parent_set(tmp_path, replicas=4)
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    done = subprocess.run(
        [sys.executable, "-c", SIGTERM_SCRIPT, str(set_dir), "--parents-from",
         str(set_dir), "--parent-window", str(T_EQ), str(T_END)],
        capture_output=True, text=True, env=os.environ | {"TMPDIR": str(scratch)},
    )  # fmt: skip
    assert done.returncode == 143, done.stderr
    assert list(scratch.iterdir()) == []
    assert not (set_dir / "power_analysis" / POWER).exists()


# ============================================================
# D-253: what check_parent_window and print_report accept
# ============================================================


def test_regression_D253_bytes_are_refused_and_an_array_is_a_window():
    """D-253: b"ab" was read as (97, 98); an array was refused as not two
    numbers."""
    with pytest.raises(ValidationError, match="parent_window"):
        check_parent_window(b"ab")
    assert check_parent_window(np.array([4000.0, 20000.0])) == (4000.0, 20000.0)


windows_like = st.one_of(
    st.binary(max_size=3),
    st.text(max_size=3),
    st.lists(st.one_of(st.floats(), st.integers(-5, 10**6), st.booleans(),
                       st.text(max_size=2), st.none()), max_size=3),
    st.lists(st.floats(-10.0, 1e5), min_size=2, max_size=2).map(np.array),
    st.none(),
    st.floats(),
)  # fmt: skip


@settings(max_examples=200, deadline=None)
@given(windows_like)
@example(b"ab")
@example(np.array([4000.0, 20000.0]))
@example(np.array([[1.0, 2.0]]))
def test_any_parent_window_is_read_or_refused(window):
    """D-253: two finite numbers 0 <= t_eq < t1 come back as floats; anything
    else is a ValidationError, never another exception."""
    try:
        t_eq, end = check_parent_window(window)
    except ValidationError:
        return
    assert isinstance(t_eq, float) and isinstance(end, float)
    assert 0.0 <= t_eq < end and math.isfinite(end)
    assert not isinstance(window, str | bytes)


def test_regression_D253_print_report_reads_a_report_written_before_e3(capsys):
    """D-253: a power.json without tau_source raised KeyError."""
    entry = {"tau": {"value": 1.5, "error": 0.1, "status": RESOLVED}, "sd": 2.0,
             "preferred": "model"}  # fmt: skip
    print_report({"diagnostics": {"rg2": entry}, "not_analysed": {}, "warnings": []})
    assert capsys.readouterr().out.startswith("rg2: tau_int = 1.5")


# ============================================================
# Thermal histories, the cross-production check, the schema
# ============================================================


def history_set(tmp_path, stages):
    """A Grest set continued at T = 0.6, its parents in rep<NNN>/T<t>/ for
    every stage temperature."""
    set_dir = tmp_path / "set"
    written = write_power_set(set_dir, replicas=4, n_frames=41, phi=0.999,
                              seed=5, temperature="T0.6")  # fmt: skip
    path = written["out"] / "power_analysis.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps(manifest | {"temperature": 0.6, "model": "grest"}))
    write_parent_productions(set_dir, phi=PHI, out=written["out"], stages=stages)
    return set_dir


@pytest.mark.parametrize("stages", [(0.6,), (0.8, 0.6)])
def test_a_thermal_history_takes_the_production_of_the_manifests_temperature(
    tmp_path, stages
):
    set_dir = history_set(tmp_path, stages)
    report = analyse_parents(set_dir, temperature=0.6)
    assert report["parents"]["dumps"] == [
        f"rep{i:03d}/T0.6/traj.lammpstrj" for i in range(4)
    ]
    assert report["diagnostics"]["rg2"]["tau_source"] == "parents"


def test_power_json_is_schema_2():
    assert analysis.POWER_SCHEMA == 2


def test_regression_D372_a_bool_timestep_is_not_the_manifest_timestep(tmp_path):
    """D-372: isinstance(True, int | float) held, so a manifest timestep True was
    compared as 1. analyse refuses it earlier, so the production check is called
    with a production run at timestep 1, where True used to match.
    """
    set_dir = parent_set(tmp_path, replicas=4)
    manifest = json.loads(
        (set_dir / "power_analysis" / "power_analysis.json").read_text()
    )
    production = runset.productions(set_dir)[0]
    production = dataclasses.replace(production, timestep=1.0)
    parent = next(
        p for p in manifest["parents"] if p["replica"] == production.replica.name
    )
    parents._check_production(production, parent, manifest | {"timestep": 1})
    with pytest.raises(ValidationError, match="but the manifest's is True"):
        parents._check_production(production, parent, manifest | {"timestep": True})
