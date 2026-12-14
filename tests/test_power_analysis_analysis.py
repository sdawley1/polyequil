"""The power-analysis report of dense continuations (power_analysis.analysis).

Sets are written in code as polyequil-power-analysis leaves them
(tests.conftest.write_power_set): HDF5 frames without velocities every
0.5 tau, a log of pressures every 1 tau and the manifest. Random-walk frames
are independent, so every diagnostic decorrelates within a spacing; frames
whose bonds are a Gaussian AR(1) (tests.conftest.ar1_bond_frames) give R_g^2
and the MSID an exact tau_int. One test runs the stage driver with its
stand-in for LAMMPS first, so that the manifest read is the one it writes.
"""

import contextlib
import hashlib
import json
import math
import os
import shutil
from importlib.metadata import entry_points

import h5py
import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil._run import output_lock
from polyequil.artifact_response.analysis import analyse as artifact_analyse
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import (
    AUTOCORRELATION_TIME,
    DETECTION_POWER,
    DETECTION_Z,
    POWER_ANALYSIS,
    POWER_ANALYSIS_MEASURED,
    POWER_ANALYSIS_SPREAD,
    POWER_ANALYSIS_STAGE,
    POWER_ANALYSIS_WINDOW,
    S_Q_CENTRED,
    S_Q_CENTRED_PAIRED,
    WINDOW_VARIANCE,
)
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import FormatError, ValidationError
from polyequil.execution import ExecutionPolicy
from polyequil.indices import centred_orientational_fluctuation
from polyequil.io.hdf5 import TrajectoryWriter
from polyequil.observables import (
    autocorrelation_time,
    msid,
    radius_of_gyration,
    structure_factor,
)
from polyequil.observables.autocorrelation import RESOLVED, STATUSES
from polyequil.observables.extrapolation import small_k_limit
from polyequil.observables.structure import order_tensor
from polyequil.power_analysis import analysis, estimate
from polyequil.power_analysis import driver as stage_driver
from polyequil.power_analysis.analysis import (
    OPTIONS,
    POWER,
    analyse,
    diagnostic_power,
    main,
)
from polyequil.trajectory import Trajectory
from tests.conftest import (
    ar1_ensemble,
    complex_ar1_ensemble,
    power_stage_set,
    read_strict,
    run_power_analyse,
    run_power_stage,
    write_artifact_set,
    write_power_log,
    write_power_set,
    write_trajectory,
)
from tests.strategies import non_integer_axes

WINDOWS = ((1.0, 10.0), (10.0, 100.0))
GRID = (4, 16)


# ============================================================
# diagnostic_power: one series
# ============================================================


def test_a_resolved_tau_gives_the_frame_model_of_estimate_exactly():
    x = ar1_ensemble(0.8, 2000, 16, seed=3)
    entry = diagnostic_power(x, spacing=0.5, windows=WINDOWS, replicas=GRID)
    measured = autocorrelation_time(x, spacing=0.5)
    assert entry["tau"]["status"] == RESOLVED
    assert entry["tau"]["value"] == float(measured.tau.value)
    assert entry["tau"]["error"] == float(measured.tau.error)
    tau = entry["tau"]["value"]
    assert abs(tau - 2.25) < 3 * entry["tau"]["error"]  # 0.5 (1 + phi) / (2 (1 - phi))
    sd = float(np.sqrt(x.var(axis=1, ddof=1).mean()))
    assert entry["sd"] == pytest.approx(sd, rel=1e-12)
    model = entry["model"]
    tau_ou = estimate.ou_time(tau, 0.5)
    grid = analysis.production_grid()
    for w, (t0, t1) in enumerate(WINDOWS):
        sigma_d = estimate.frame_paired_sd(sd, tau_ou, window_frames(grid, t0, t1))
        assert model["sigma_d"][w] == pytest.approx(sigma_d, rel=1e-12)
        for m in GRID:
            expected = estimate.detectable_effect(sigma_d, m)
            assert model["detectable_effect"][str(m)][w] == pytest.approx(
                expected, rel=1e-12
            )
    assert entry["model_accuracy"].startswith("approximate")


def test_the_single_frame_sd_is_the_mean_variance_across_replicas():
    x = np.array([[0.0, 2.0], [1.0, 1.0], [3.0, 1.0], [0.0, 0.0]])  # (T, M)
    # variances across replicas: 2, 0, 2, 0 -> mean 1
    entry = diagnostic_power(x, spacing=1.0, windows=WINDOWS, replicas=GRID)
    assert entry["sd"] == pytest.approx(1.0, rel=1e-15)


def test_an_unresolved_tau_never_reaches_the_ou_helpers(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("an unresolved tau reached an OU helper")

    for name in (
        "frame_window_variance", "frame_paired_sd", "required_window", "ou_time",
    ):  # fmt: skip
        monkeypatch.setattr(analysis, name, refuse)
    x = ar1_ensemble(0.999, 200, 4, seed=1)
    entry = diagnostic_power(x, spacing=0.5, windows=WINDOWS, replicas=GRID, effect=0.1)
    assert entry["tau"]["status"] != RESOLVED
    assert entry["model"]["status"] == "not_computed"


def test_white_noise_reports_below_spacing_and_no_value():
    x = np.random.default_rng(0).normal(size=(512, 8))
    entry = diagnostic_power(x, spacing=0.5, windows=WINDOWS, replicas=GRID, effect=0.1)
    tau = entry["tau"]
    assert tau["status"] == "below_spacing"
    assert tau["value"] is None and tau["error"] is None
    assert tau["upper_bound"] == 0.5
    model = entry["model"]
    assert model["sigma_d"] is None
    assert model["detectable_effect"] is None
    assert model["required_replicas"] is None
    assert model["required_window"] is None
    assert "below_spacing" in model["reason"]
    assert model["sigma_d_bracket"] is not None


def test_a_slow_series_is_reported_unresolved_with_nulls():
    x = ar1_ensemble(0.999, 200, 4, seed=1)
    entry = diagnostic_power(x, spacing=0.5, windows=WINDOWS, replicas=GRID)
    assert entry["tau"]["status"] in ("too_short", "no_plateau", "window_open")
    assert entry["tau"]["value"] is None
    assert entry["tau"]["upper_bound"] is None
    assert entry["model"]["sigma_d"] is None
    json.dumps(entry, allow_nan=False)


def test_an_effect_gives_replicas_and_windows_that_detect_it():
    x = ar1_ensemble(0.8, 2000, 16, seed=3)
    entry = diagnostic_power(x, spacing=0.5, windows=WINDOWS, replicas=GRID, effect=0.5)
    model = entry["model"]
    tau, sd = estimate.ou_time(entry["tau"]["value"], 0.5), entry["sd"]
    grid = analysis.production_grid()
    for w, (t0, t1) in enumerate(WINDOWS):
        sigma_d = estimate.frame_paired_sd(sd, tau, window_frames(grid, t0, t1))
        found = model["required_replicas"][w]
        assert found["value"] == estimate.required_replicas(0.5, sigma_d)
        assert found["status"] is None
    for m in GRID:
        window = model["required_window"][str(m)]
        assert window["value"] == pytest.approx(
            estimate.required_window(0.5, sd, tau, m, spacing=10.0), rel=1e-12
        )


def test_an_effect_too_small_for_any_replicas_is_null_with_a_status():
    x = ar1_ensemble(0.8, 2000, 16, seed=3)
    entry = diagnostic_power(
        x, spacing=0.5, windows=((1.0, 2.0),), replicas=GRID, effect=1e-6
    )
    found = entry["model"]["required_replicas"][0]
    assert found["value"] is None
    assert "max_replicas" in found["status"]
    json.dumps(entry, allow_nan=False)


@settings(max_examples=25, deadline=None)
@given(
    phi=st.sampled_from([0.0, 0.3, 0.8, 0.95, 0.999]),
    n=st.sampled_from([64, 256, 1024]),
    m=st.integers(2, 12),
    seed=st.integers(0, 2**16),
)
@example(phi=0.0, n=64, m=2, seed=0)
@example(phi=0.999, n=64, m=2, seed=0)
def test_derived_quantities_exist_exactly_when_tau_is_resolved(phi, n, m, seed):
    x = ar1_ensemble(phi, n, m, seed)
    entry = diagnostic_power(x, spacing=0.5, windows=WINDOWS, replicas=GRID, effect=1.0)
    json.dumps(entry, allow_nan=False)
    assert entry["tau"]["status"] in STATUSES
    resolved = entry["tau"]["status"] == RESOLVED
    model = entry["model"]
    for key in ("sigma_d", "detectable_effect", "required_replicas", "required_window"):
        assert (model[key] is not None) == resolved
    assert (entry["tau"]["value"] is not None) == resolved
    if resolved:
        for row in zip(
            *(model["detectable_effect"][str(m)] for m in GRID), strict=True
        ):
            assert all(v > 0.0 for v in row)
            assert row[0] > row[1]  # more replicas detect less


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"spacing": 0.0}, "spacing"),
        ({"spacing": math.nan}, "spacing"),
        ({"windows": ()}, "window"),
        ({"windows": ((5.0, 5.0),)}, "window"),
        ({"windows": ((-1.0, 5.0),)}, "window"),
        ({"windows": ((0.0, math.inf),)}, "window"),
        ({"windows": ((1.0, 2.0, 3.0),)}, "pairs"),
        ({"replicas": ()}, "replicas"),
        ({"replicas": (1,)}, "replicas"),
        ({"replicas": (4.0,)}, "replicas"),
        ({"effect": 0.0}, "effect"),
        ({"effect": math.inf}, "effect"),
        ({"z": -3.0}, "z"),
        ({"power": 1.0}, "power"),
    ],
)
def test_diagnostic_power_refuses_bad_options(kwargs, message):
    x = ar1_ensemble(0.5, 256, 4, seed=0)
    options = {"spacing": 0.5, "windows": WINDOWS, "replicas": GRID} | kwargs
    with pytest.raises(ValidationError, match=message):
        diagnostic_power(x, **options)


def test_diagnostic_power_needs_two_replicas():
    with pytest.raises(ValidationError, match="2 replicas"):
        diagnostic_power(np.arange(64.0), spacing=1.0)


# ============================================================
# analyse: a set
# ============================================================


def test_analyse_writes_strict_json_with_conventions_and_options(tmp_path):
    written = write_power_set(tmp_path / "set")
    report = analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    out = written["out"]
    assert read_strict(out / POWER) == json.loads(json.dumps(report))
    assert report["conventions"] == {
        "autocorrelation_time": AUTOCORRELATION_TIME,
        "power_analysis": POWER_ANALYSIS,
        "spread": POWER_ANALYSIS_SPREAD,
        "window_variance": WINDOW_VARIANCE,
        "required_window": POWER_ANALYSIS_WINDOW,
        "measured": POWER_ANALYSIS_MEASURED,
        "s_q_centred": S_Q_CENTRED,
        "s_q_centred_paired": S_Q_CENTRED_PAIRED,
        "stage": POWER_ANALYSIS_STAGE,
    }
    assert report["production_grid"] == {
        "production": 3000.0, "fast_every": 1.0, "fast_until": 100.0,
        "slow_every": 10.0, "thermo_every": 1.0,
    }  # fmt: skip
    options = read_strict(out / OPTIONS)
    assert report["options"] == options
    assert options["windows"] == [list(w) for w in WINDOWS]
    assert options["replicas"] == list(GRID)
    assert options["z"] == DETECTION_Z and options["power"] == DETECTION_POWER
    assert report["replicas"] == written["replicas"]
    assert report["critical_values"]["16"] == pytest.approx(
        estimate.critical_value(16), rel=1e-15
    )


def test_every_diagnostic_of_a_set_without_velocities(tmp_path):
    write_power_set(tmp_path / "set", velocities=False)
    with h5py.File(next((tmp_path / "set").rglob("*.h5")), "r") as f:
        assert "velocities" not in f["frames"]
    report = analyse(tmp_path / "set", k_fit=2.0, windows=WINDOWS, replicas=GRID)
    assert set(report["diagnostics"]) == {
        "s_kmin", "s0", "centred_s_q0", "axial_order", "msid_n2", "msid_n5",
        "rg2", "pressure",
    }  # fmt: skip
    for name, entry in report["diagnostics"].items():
        assert entry["tau"]["status"] in STATUSES, name
        assert entry["model_accuracy"].startswith("approximate"), name
        assert entry["series"]["replicas"] == 4
    assert report["diagnostics"]["msid_n2"]["series"]["spacing"] == 0.5
    assert report["diagnostics"]["pressure"]["series"]["spacing"] == 1.0
    assert report["diagnostics"]["pressure"]["series"]["length"] == 21


def test_a_set_with_velocities_is_read_the_same(tmp_path):

    written = write_power_set(tmp_path / "a", velocities=False)
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    rng = np.random.default_rng(1)
    for path in written["trajectories"]:  # the same frames, with velocities
        source = Trajectory(tmp_path / "a" / path)
        target = tmp_path / "b" / path
        target.unlink()
        with TrajectoryWriter(target, source.topology, dict(source.attrs)) as writer:
            for k in range(len(source)):
                f = source.frame(k)
                v = rng.normal(size=f.positions.shape)
                frame = (f.box, f.positions, f.images, f.topology, f.step, f.time, v)
                writer.append(ChainConfiguration(*frame))
    with h5py.File(tmp_path / "b" / written["trajectories"][0], "r") as f:
        assert "velocities" in f["frames"]
    left = analyse(tmp_path / "a", windows=WINDOWS, replicas=GRID)["diagnostics"]
    right = analyse(tmp_path / "b", windows=WINDOWS, replicas=GRID)["diagnostics"]
    assert left == right


def test_chain_scale_diagnostics_say_where_tau_must_come_from(tmp_path):
    write_power_set(tmp_path / "set")
    report = analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    for name in ("rg2", "msid_n5", "axial_order", "centred_s_q0"):
        entry = report["diagnostics"][name]
        assert entry["scale"] == "chain"
        assert "parent productions" in entry["note"]
    assert report["diagnostics"]["msid_n2"]["scale"] == "segment"
    assert report["diagnostics"]["s_kmin"]["scale"] == "collective"


def test_the_series_are_those_of_the_observables(tmp_path):

    written = write_power_set(tmp_path / "set", replicas=3)
    files = [tmp_path / "set" / p for p in written["trajectories"]]
    ensemble = TrajectoryEnsemble(files)
    plan = analysis._plan(analysis.check_options(), ensemble)
    series = analysis._series(ensemble, plan, None)
    rg2 = ensemble.evaluate(radius_of_gyration, retain_samples=True).samples
    np.testing.assert_array_equal(series["rg2"], rg2)
    chain = ensemble.evaluate(msid, separations=[2, 5], retain_samples=True).samples
    np.testing.assert_array_equal(series["msid_n5"], chain[..., 1])
    k_min = 2.0 * math.pi / 8.0  # the longest side of the 6 x 7 x 8 box
    s = ensemble.evaluate(structure_factor, k_max=k_min * 1.0001, retain_samples=True)
    np.testing.assert_array_equal(series["s_kmin"], s.samples[..., 0])
    assert series["axial_order"].shape == (41, 3)


def test_planted_ar1_bonds_give_the_exact_tau_of_rg2(tmp_path):
    phi = math.sqrt(0.5)  # rho_j of R_g^2 = 0.5^j: tau_int = 1.5 spacings
    write_power_set(tmp_path / "set", replicas=8, n_frames=201, phi=phi, seed=5)
    report = analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    for name in ("rg2", "msid_n5"):
        tau = report["diagnostics"][name]["tau"]
        assert tau["status"] == RESOLVED, name
        assert abs(tau["value"] - 0.75) < 3.0 * tau["error"], name
        assert report["diagnostics"][name]["model"]["sigma_d"] is not None
        assert report["diagnostics"][name]["preferred"] == "model"
    # MSID at n = 5 of 6-bead chains, unit Gaussian bond components: R^2 = 5
    # chi^2_3 per chain, variance 150, mean of 3 chains: sd sqrt(50); the
    # estimate from 8 replicas of 201 correlated frames is within ~5 %
    sd = report["diagnostics"]["msid_n5"]["sd"]
    assert sd == pytest.approx(math.sqrt(50.0), rel=0.1)


def test_the_temperature_picks_the_manifest_of_a_history(tmp_path):
    write_power_set(tmp_path / "set", temperature="T0.6")
    second = write_power_set(tmp_path / "other", temperature="T0.8")
    shutil.copytree(second["out"], tmp_path / "set" / "power_analysis" / "T0.8")
    manifest = tmp_path / "set" / "power_analysis" / "T0.8" / "power_analysis.json"
    record = json.loads(manifest.read_text())
    record["temperature"] = 0.8
    for i in range(4):
        source = tmp_path / "other" / f"rep{i:03d}" / "T0.8"
        shutil.copytree(source, tmp_path / "set" / f"rep{i:03d}" / "T0.8")
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValidationError, match="--temperature"):
        analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    report = analyse(tmp_path / "set", temperature=0.8, windows=WINDOWS, replicas=GRID)
    assert report["temperature"] == 0.8
    assert (tmp_path / "set" / "power_analysis" / "T0.8" / POWER).is_file()
    assert not (tmp_path / "set" / "power_analysis" / "T0.6" / POWER).exists()
    with pytest.raises(ValidationError, match=r"0\.7"):
        analyse(tmp_path / "set", temperature=0.7)


def test_options_are_written_first_and_a_failure_leaves_no_report(
    tmp_path, monkeypatch
):
    written = write_power_set(tmp_path / "set")
    analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    assert (written["out"] / POWER).is_file()

    def fail(*args, **kwargs):
        assert (written["out"] / OPTIONS).is_file()
        assert read_strict(written["out"] / OPTIONS)["windows"] == [[2.0, 3.0]]
        assert not (written["out"] / POWER).exists()
        raise ValidationError("stop")

    monkeypatch.setattr(analysis, "_series", fail)
    with pytest.raises(ValidationError, match="stop"):
        analyse(tmp_path / "set", windows=[(2.0, 3.0)], replicas=GRID)
    assert not (written["out"] / POWER).exists()


def test_a_set_in_use_is_refused(tmp_path):
    written = write_power_set(tmp_path / "set")
    with output_lock(written["out"]), pytest.raises(ValidationError, match="in use"):
        analyse(tmp_path / "set")
    assert not (written["out"] / OPTIONS).exists()


def test_every_diagnostic_constant_is_refused(tmp_path):
    written = write_power_set(tmp_path / "set", replicas=3)
    with h5py.File(tmp_path / "set" / written["trajectories"][0], "r") as f:
        first = {key: f[key][0] for key in ("frames/positions", "frames/images")}
    for path in written["trajectories"]:  # every frame a copy of one frame
        with h5py.File(tmp_path / "set" / path, "r+") as f:
            for key, value in first.items():
                f[key][...] = value
    for log in written["logs"]:
        text = (tmp_path / "set" / log).read_text().splitlines()
        rows = [" ".join([*row.split()[:3], "5.0"]) if row[0].isdigit() else row
                for row in text]  # fmt: skip
        (tmp_path / "set" / log).write_text("\n".join(rows) + "\n")
    with pytest.raises(ValidationError, match="constant"):
        analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    assert not (written["out"] / POWER).exists()


def test_a_constant_diagnostic_is_reported_not_analysed(tmp_path):
    written = write_power_set(tmp_path / "set")
    for log in written["logs"]:
        text = (tmp_path / "set" / log).read_text().splitlines()
        rows = [" ".join([*row.split()[:3], "5.0"]) if row[0].isdigit() else row
                for row in text]  # fmt: skip
        (tmp_path / "set" / log).write_text("\n".join(rows) + "\n")
    report = analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    assert "pressure" not in report["diagnostics"]
    assert "constant" in report["not_analysed"]["pressure"]


def test_the_manifest_written_by_the_stage_driver_is_read(tmp_path):

    set_dir, fake = power_stage_set(tmp_path)
    assert run_power_stage(set_dir, fake).returncode == 0
    out = set_dir / "power_analysis"
    manifest = json.loads((out / "power_analysis.json").read_text())
    # the stand-in repeats one frame; give each continuation moving frames
    # on the same grid and root_seed
    for i, path in enumerate(manifest["trajectories"]):
        with h5py.File(set_dir / path, "r") as f:
            seed, count = int(f.attrs["root_seed"]), f["frames/positions"].shape[0]
        (set_dir / path).unlink()
        write_trajectory(set_dir / path, n_frames=count, seed=i, root_seed=seed,
                         stride=50, velocities=False)  # fmt: skip
    report = analyse(set_dir, windows=WINDOWS, replicas=GRID)
    assert report["replicas"] == manifest["replicas"]
    assert "pressure" in report["not_analysed"]  # the stand-in's is constant
    assert report["diagnostics"]["rg2"]["series"]["length"] == 5


# ============================================================
# analyse: a measured sigma_d from detection.json
# ============================================================


def detection_file(tmp_path):
    """A detection.json of the WP8 analysis of a branched set of 4 parents."""
    out = tmp_path / "artifacts"
    out.mkdir()
    write_artifact_set(out)
    artifact_analyse(out, windows=[(0.1, 0.2), (0.3, 0.4)], k_fit=2.0)
    return out / "detection.json"


def test_a_detection_file_gives_the_measured_sigma_d(tmp_path):
    detection = detection_file(tmp_path)
    record = json.loads(detection.read_text())
    write_power_set(tmp_path / "set", chain_lengths=(6, 6, 6))
    report = analyse(
        tmp_path / "set",
        windows=WINDOWS,
        replicas=GRID,
        detection=detection,
        effects={"rg2": 0.5},
    )
    assert report["options"]["detection"] == str(detection)
    assert "detection" not in report
    m = len(record["parents"])
    control = record["operators"]["align"]["diagnostics"]["rg2"]["difference"]
    entry = report["diagnostics"]["rg2"]
    measured = entry["measured"]
    assert measured["windows"] == [[0.1, 0.2], [0.3, 0.4]]
    assert measured["replicas"] == m
    sigma_d = [e * math.sqrt(m) for e in control["error"][0]]
    assert measured["sigma_d"] == pytest.approx(sigma_d, rel=1e-15)
    assert measured["sigma_d_relative_uncertainty"] == pytest.approx(
        1.0 / math.sqrt(2.0 * (m - 1))
    )
    for w, sd in enumerate(sigma_d):
        assert measured["detectable_effect"]["16"][w] == pytest.approx(
            estimate.detectable_effect(sd, 16), rel=1e-12
        )
        needed = measured["required_replicas"][w]["value"]
        assert needed == estimate.required_replicas(0.5, sd, max_replicas=1024)
    centred = report["diagnostics"]["centred_s_q0"]["measured"]
    error = record["operators"]["align"]["diagnostics"]["centred_s_q0"]["difference"]
    unbiased = [
        e * math.sqrt(m) / math.sqrt((m - 1) / (m - 2)) for e in error["error"][0]
    ]
    assert centred["sigma_d"] == pytest.approx(unbiased, rel=1e-15)
    for w, sd in enumerate(unbiased):  # D-173: the factor of the table's M
        assert centred["detectable_effect"]["16"][w] == pytest.approx(
            estimate.detectable_effect(sd * math.sqrt(15 / 14), 16), rel=1e-12
        )
    assert entry["preferred"] == "measured"
    assert entry["effect"] == 0.5
    short = report["diagnostics"]["msid_n2"]["measured"]  # msid_short of WP8
    long = report["diagnostics"]["msid_n5"]["measured"]  # msid_long, N - 1
    assert short is not None and long is not None
    assert report["diagnostics"]["s_kmin"]["measured"] is None


def test_a_detection_file_of_another_chain_length_is_refused(tmp_path):
    detection = detection_file(tmp_path)
    write_power_set(tmp_path / "set", chain_lengths=(5, 5, 5))
    with pytest.raises(ValidationError, match="separation"):
        analyse(tmp_path / "set", detection=detection)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(schema=2), "schema"),
        (lambda d: d.update(parents=["rep000"]), "parents"),
        (lambda d: d.pop("operators"), "operators"),
        (lambda d: d.update(windows=[[1.0]]), "windows"),
        (lambda d: d["options"].pop("axis"), "axis"),
        (lambda d: d.update(operators=[]), "operators"),
        (
            lambda d: d["operators"]["align"]["diagnostics"]["rg2"]["difference"][
                "error"
            ][0].pop(),
            "control errors",
        ),
        (
            lambda d: d["operators"]["align"]["diagnostics"]["rg2"]["difference"][
                "error"
            ][0].__setitem__(0, 0.0),
            "error",
        ),
    ],
)
def test_a_broken_detection_file_is_refused(tmp_path, change, message):
    detection = detection_file(tmp_path)
    record = json.loads(detection.read_text())
    change(record)
    detection.write_text(json.dumps(record))
    write_power_set(tmp_path / "set")
    with pytest.raises(ValidationError, match=message):
        analyse(tmp_path / "set", detection=detection)


def test_a_missing_detection_file_is_refused_before_anything_is_written(tmp_path):
    written = write_power_set(tmp_path / "set")
    with pytest.raises(ValidationError, match="detection"):
        analyse(tmp_path / "set", detection=tmp_path / "none.json")
    assert not (written["out"] / OPTIONS).exists()


# ============================================================
# analyse: refusals
# ============================================================


def test_a_set_without_a_manifest_is_refused(tmp_path):
    (tmp_path / "set").mkdir()
    with pytest.raises(ValidationError, match="polyequil-power-analysis"):
        analyse(tmp_path / "set")
    assert not (tmp_path / "set" / "power_analysis").exists()


def edit_manifest(written, change):
    path = written["out"] / "power_analysis.json"
    record = json.loads(path.read_text())
    change(record)
    path.write_text(json.dumps(record))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m.update(schema=2), "schema"),
        (lambda m: m.pop("trajectories"), "trajectories"),
        (lambda m: m.pop("frames"), "frames"),
        (lambda m: m["frames"].update(every=0.0), "every"),
        (lambda m: m["frames"].update(every=0.25), "grid"),
        (lambda m: m["frames"].update(count=40), "grid"),
        (lambda m: m["options"].update(thermo_every=-1.0), "thermo_every"),
        (lambda m: m.update(timestep=0), "timestep"),
        (lambda m: m["trajectories"].pop(), "logs"),
        (
            lambda m: m.update(
                trajectories=m["trajectories"][:1],
                logs=m["logs"][:1],
                parents=m["parents"][:1],
            ),
            "2 replicas",
        ),
        (lambda m: m["trajectories"].__setitem__(0, "/abs/x.h5"), "relative"),
        (lambda m: m["trajectories"].__setitem__(0, "../x.h5"), "relative"),
        (
            lambda m: m["trajectories"].__setitem__(0, "rep000/power_analysis/none.h5"),
            "exist",
        ),
        (lambda m: m["parents"][1].update(root_seed=7), "root_seed"),
        (lambda m: m["frames"].update(every=math.nan), "finite"),
        (lambda m: m["frames"].update(count=1), "count"),
    ],
)
def test_a_broken_manifest_is_refused(tmp_path, change, message):
    written = write_power_set(tmp_path / "set")
    edit_manifest(written, change)
    with pytest.raises(ValidationError, match=message):
        analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    assert not (written["out"] / POWER).exists()


def test_an_unreadable_trajectory_is_a_format_error(tmp_path):
    written = write_power_set(tmp_path / "set")
    (tmp_path / "set" / written["trajectories"][0]).write_text("not hdf5")
    with pytest.raises(FormatError, match="HDF5"):
        analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)


def test_a_log_without_pressure_or_on_another_grid_is_refused(tmp_path):
    written = write_power_set(tmp_path / "set")
    log = tmp_path / "set" / written["logs"][1]
    text = log.read_text()
    log.write_text(text.replace("Press", "Prs"))
    with pytest.raises(FormatError, match="press"):
        analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    lines = text.splitlines()
    log.write_text("\n".join(lines[:5] + lines[6:]) + "\n")  # a row missing
    with pytest.raises(ValidationError, match="thermo"):
        analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    (tmp_path / "set" / written["logs"][1]).unlink()
    with pytest.raises(ValidationError, match="exist"):
        analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"separations": [0]}, "separation"),
        ({"separations": [6]}, "separation"),
        ({"separations": []}, "separation"),
        ({"k_fit": 0.5}, "k_fit"),
        ({"k_fit": -1.0}, "k_fit"),
        ({"axis": 3}, "axis"),
        ({"segment_bonds": 0}, "segment_bonds"),
        ({"segment_bonds": 6}, "segment_bonds"),
        ({"separations": [2, 2]}, "distinct"),
        ({"temperature": -1.0}, "temperature"),
        ({"axis": True}, "axis"),
        ({"effects": {"nonsense": 1.0}}, "nonsense"),
        ({"effects": {"rg2": -1.0}}, "effect"),
        ({"windows": [(3.0, 1.0)]}, "window"),
        ({"replicas": [1]}, "replicas"),
        ({"z": 0.0}, "z"),
        ({"power": 0.0}, "power"),
    ],
)
def test_bad_options_are_refused_before_anything_is_written(tmp_path, kwargs, message):
    written = write_power_set(tmp_path / "set")
    with pytest.raises(ValidationError, match=message):
        analyse(tmp_path / "set", **kwargs)
    assert not (written["out"] / OPTIONS).exists()


# ============================================================
# the command
# ============================================================


def test_the_command_is_registered():
    (point,) = entry_points(group="console_scripts", name="polyequil-power-analyse")
    assert point.value == "polyequil.power_analysis.analysis:main"


def test_main_writes_the_report_and_prints_a_line_per_diagnostic(tmp_path, capsys):
    written = write_power_set(tmp_path / "set")
    main([str(tmp_path / "set"), "--window", "1", "10", "--replicas", "4", "16",
          "--effect", "rg2=0.5", "--k-fit", "2.0", "--jobs", "2"])  # fmt: skip
    report = read_strict(written["out"] / POWER)
    assert report["options"]["effects"] == {"rg2": 0.5}
    assert report["options"]["k_fit"] == 2.0
    printed = capsys.readouterr().out
    for name in report["diagnostics"]:
        assert name in printed


def test_main_refusal_exits_1_with_the_reason(tmp_path):
    (tmp_path / "set").mkdir()
    done = run_power_analyse(tmp_path / "set")
    assert done.returncode == 1
    assert "polyequil-power-analysis" in done.stderr


@pytest.mark.parametrize(
    "arguments",
    [
        ["--jobs", "0"],
        ["--effect", "rg2"],
        ["--effect", "rg2=x"],
        ["--window", "1"],
        ["--effect", "rg2=1", "--effect", "rg2=2"],
    ],
)
def test_main_usage_errors_exit_2(tmp_path, arguments):
    done = run_power_analyse(tmp_path, *arguments)
    assert done.returncode == 2


def test_main_help_names_the_command():
    done = run_power_analyse("--help")
    assert done.returncode == 0
    assert "polyequil-power-analyse" in done.stdout
    assert os.sep not in done.stdout.splitlines()[0]


def test_a_manifest_that_is_not_an_object_is_refused(tmp_path):
    written = write_power_set(tmp_path / "set")
    (written["out"] / "power_analysis.json").write_text("[]")
    with pytest.raises(ValidationError, match="not a JSON object"):
        analyse(tmp_path / "set")


def test_parallel_evaluation_gives_the_serial_report(tmp_path):
    write_power_set(tmp_path / "set", replicas=3)
    serial = analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    policy = ExecutionPolicy("outer", total_cpus=2, ensemble_workers=2)
    parallel = analyse(
        tmp_path / "set", windows=WINDOWS, replicas=GRID, execution=policy
    )
    assert parallel == serial


# ============================================================
# the model on the frame grid of the production (D-170, D-171, D-173)
# ============================================================


def window_frames(grid, t0, t1):
    return grid[(grid >= t0) & (grid <= t1)]


def test_regression_D170_the_model_sums_over_the_frames_of_the_production():
    """D-170: sigma_d was the continuous-window OU value with tau = tau_int; on
    the WP8 grid (frames 10 tau apart after 100 tau) it was 1.5x too small for
    this tau, up to 3.2x for tau = 0.5."""
    x = ar1_ensemble(0.8, 2000, 16, seed=3)
    entry = diagnostic_power(x, spacing=0.5, windows=((100.0, 1000.0),), replicas=(16,))
    grid = analysis.production_grid()
    frames = window_frames(grid, 100.0, 1000.0)
    tau = estimate.ou_time(entry["tau"]["value"], 0.5)
    model = entry["model"]
    assert model["tau_ou"] == pytest.approx(tau, rel=1e-12)
    assert model["frames"] == [frames.size] == [91]
    sigma_d = estimate.frame_paired_sd(entry["sd"], tau, frames)
    assert model["sigma_d"][0] == pytest.approx(sigma_d, rel=1e-12)
    continuous = estimate.paired_window_sd(entry["sd"], tau, 100.0, 1000.0)
    assert model["sigma_d"][0] > 1.4 * continuous


@settings(max_examples=15, deadline=None)
@given(phi=st.sampled_from([0.5, 0.8, 0.9]), seed=st.integers(0, 2**16))
@example(phi=0.8, seed=3)
def test_the_model_sigma_d_is_the_frame_sum_of_every_window(phi, seed):
    x = ar1_ensemble(phi, 2000, 16, seed)
    entry = diagnostic_power(x, spacing=0.5)
    if entry["tau"]["status"] != RESOLVED:
        return
    grid = analysis.production_grid()
    tau = estimate.ou_time(entry["tau"]["value"], 0.5)
    for w, (t0, t1) in enumerate(analysis.WINDOWS):
        frames = window_frames(grid, t0, t1)
        assert entry["model"]["frames"][w] == frames.size
        assert entry["model"]["sigma_d"][w] == pytest.approx(
            estimate.frame_paired_sd(entry["sd"], tau, frames), rel=1e-12
        )


def test_the_pressure_model_uses_the_thermo_grid():
    x = ar1_ensemble(0.5, 2000, 8, seed=2)
    grid = analysis.production_grid(fast_every=1.0, fast_until=0.0, slow_every=1.0)
    entry = diagnostic_power(x, spacing=1.0, grid=grid, windows=((100.0, 1000.0),))
    assert entry["model"]["frames"] == [901]


def two_mode_paired_sd(weights, taus, times):
    """sigma_d of a sum of independent OU modes (unit total variance)."""
    return math.sqrt(
        sum(
            w * estimate.frame_paired_sd(1.0, t, times) ** 2
            for w, t in zip(weights, taus, strict=True)
        )
    )


def test_regression_D171_the_model_is_approximate_not_a_bound():
    """D-171: power.json called the model's power an upper bound; for two modes
    the single-tau sigma_d falls on either side of the true one."""
    entry = diagnostic_power(ar1_ensemble(0.8, 2000, 16, seed=3), spacing=0.5)
    assert "power_bound" not in entry
    assert entry["model_accuracy"].startswith("approximate")
    assert "lower bound" not in WINDOW_VARIANCE
    assert "approximate" in WINDOW_VARIANCE
    times = np.arange(1.0, 10.5, 0.01)
    for weights, taus, side in (
        ((0.5, 0.5), (1.0, 20.0), 1.2),
        ((0.5, 0.5), (10.0, 1000.0), 0.5),
    ):
        tau_int = sum(w * t for w, t in zip(weights, taus, strict=True))
        ratio = estimate.frame_paired_sd(1.0, tau_int, times) / two_mode_paired_sd(
            weights, taus, times
        )
        assert (ratio > side) if side > 1 else (ratio < side)


@settings(max_examples=30, deadline=None)
@given(st.floats(0.05, 0.95), st.floats(0.5, 20.0), st.floats(0.5, 20.0))
@example(0.5, 1.0, 20.0)
def test_the_model_is_close_long_after_the_branch_in_a_long_window(w, tau1, tau2):
    times = np.arange(2000.0, 4000.5, 0.5)
    tau_int = w * tau1 + (1 - w) * tau2
    model = estimate.frame_paired_sd(1.0, tau_int, times)
    assert model == pytest.approx(
        two_mode_paired_sd((w, 1 - w), (tau1, tau2), times), rel=0.03
    )


def test_regression_D173_the_centred_s_q0_carries_its_finite_m_factor():
    """D-173: WP8 multiplies the centred S_Q(0)'s paired error by
    sqrt((M - 1) / (M - 2)); the table used sigma_d at every M without it."""
    x = ar1_ensemble(0.8, 2000, 16, seed=3)
    plain = diagnostic_power(x, spacing=0.5, replicas=(3, 4, 16), effect=0.5)
    centred = diagnostic_power(
        x, spacing=0.5, replicas=(3, 4, 16), effect=0.5, centred=True
    )
    for w, sigma_d in enumerate(plain["model"]["sigma_d"]):
        for m in (3, 4, 16):
            factor = math.sqrt((m - 1) / (m - 2))
            assert centred["model"]["detectable_effect"][str(m)][w] == pytest.approx(
                estimate.detectable_effect(sigma_d * factor, m), rel=1e-12
            )


@settings(max_examples=20, deadline=None)
@given(st.integers(3, 40), st.floats(0.05, 5.0))
@example(4, 0.5)
def test_centred_replicas_needed_detect_with_the_factor(m_floor, effect):
    x = ar1_ensemble(0.8, 2000, 16, seed=3)
    entry = diagnostic_power(
        x, spacing=0.5, windows=((10.0, 100.0),), replicas=(m_floor,), effect=effect,
        centred=True,
    )  # fmt: skip
    sigma_d = entry["model"]["sigma_d"][0]
    found = entry["model"]["required_replicas"][0]["value"]
    if found is None:
        return

    def detects(m):
        return (
            estimate.detectable_effect(sigma_d * math.sqrt((m - 1) / (m - 2)), m)
            <= effect
        )

    assert found >= 3 and detects(found)
    assert found == 3 or not detects(found - 1)


def test_a_centred_table_below_three_replicas_is_null():
    x = ar1_ensemble(0.8, 2000, 16, seed=3)
    entry = diagnostic_power(x, spacing=0.5, replicas=(2, 4), centred=True)
    assert entry["model"]["detectable_effect"]["2"] == [None] * len(analysis.WINDOWS)


def test_below_spacing_gives_a_bracket_of_sigma_d():
    x = np.random.default_rng(0).normal(size=(512, 8))
    entry = diagnostic_power(x, spacing=0.5, replicas=(16,))
    model = entry["model"]
    assert model["status"] == "bracket"
    assert model["sigma_d"] is None
    grid = analysis.production_grid()
    for w, (t0, t1) in enumerate(analysis.WINDOWS):
        frames = window_frames(grid, t0, t1)
        low, high = model["sigma_d_bracket"][w]
        independent = entry["sd"] * math.sqrt(2.0 / frames.size)
        assert low <= independent * (1 + 1e-9) and independent <= high * (1 + 1e-9)
        for tau in np.geomspace(1e-3, 0.45, 7):  # tau_int < spacing: tau < 0.455
            value = estimate.frame_paired_sd(entry["sd"], tau, frames)
            assert low * (1 - 1e-6) <= value <= high * (1 + 1e-6)
        de = model["detectable_effect_bracket"]["16"][w]
        assert de == pytest.approx(
            [estimate.detectable_effect(low, 16), estimate.detectable_effect(high, 16)]
        )


def test_a_window_sensitive_tau_is_an_upper_bound():
    x = complex_ar1_ensemble(0.9, 0.2, 8192, 16, seed=0)
    tau = diagnostic_power(x, spacing=1.0)["tau"]
    assert tau["status"] == "window_sensitive"
    assert tau["value"] is None
    measured = autocorrelation_time(x, allow_unresolved=True)
    assert tau["upper_bound"] == float(measured.tau.value)


@pytest.mark.parametrize(
    ("windows", "message"),
    [
        (((0.0, 5.0),), "t = 0"),
        (((1.5, 1.7),), "no frame"),
        (((10.0, 4000.0),), "production"),
    ],
)
def test_a_window_the_production_cannot_score_is_refused(windows, message):
    with pytest.raises(ValidationError, match=message):
        diagnostic_power(
            ar1_ensemble(0.5, 256, 4, seed=0), spacing=0.5, windows=windows
        )


# ============================================================
# detection.json and the manifest (D-166, D-167, D-168, D-172, D-174)
# ============================================================


def test_regression_D166_a_non_finite_detection_number_names_the_detection_file(
    tmp_path,
):
    """D-166: a NaN in detection.json was reported as 'the manifest holds nan'."""
    detection = detection_file(tmp_path)
    text = detection.read_text().replace('"alpha": ', '"alpha": NaN, "x": ', 1)
    detection.write_text(text)
    write_power_set(tmp_path / "set")
    with pytest.raises(ValidationError) as caught:
        analyse(tmp_path / "set", detection=detection)
    assert str(detection) in str(caught.value)
    assert "manifest" not in str(caught.value)


def rg2_control(record):
    return record["operators"]["align"]["diagnostics"]["rg2"]


@pytest.mark.parametrize(
    "change",
    [
        lambda e: e["difference"]["error"][0].__setitem__(0, None),
        lambda e: e.pop("difference"),
        lambda e: e["difference"].update(error=[]),
        lambda e: e["difference"].update(error=3.0),
        lambda e: e["difference"]["error"][0].__setitem__(0, "x"),
        lambda e: e["difference"].update(error=[[]]),
    ],
)
def test_regression_D167_a_malformed_detection_file_is_refused_not_a_traceback(
    tmp_path, change
):
    """D-167: these raised TypeError, KeyError, IndexError or ValueError."""
    detection = detection_file(tmp_path)
    record = json.loads(detection.read_text())
    change(rg2_control(record))
    detection.write_text(json.dumps(record))
    write_power_set(tmp_path / "set")
    with pytest.raises(ValidationError, match=r"detection|rg2"):
        analyse(tmp_path / "set", detection=detection)


def test_regression_D167_an_operator_whose_diagnostics_are_not_an_object(tmp_path):
    detection = detection_file(tmp_path)
    record = json.loads(detection.read_text())
    record["operators"]["align"]["diagnostics"] = []
    detection.write_text(json.dumps(record))
    write_power_set(tmp_path / "set")
    with pytest.raises(ValidationError, match="diagnostics"):
        analyse(tmp_path / "set", detection=detection)


json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(),
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.dictionaries(st.text(max_size=5), inner, max_size=3)
    ),
    max_leaves=8,
)


@settings(max_examples=40, deadline=None)
@given(value=json_values)
@example(value=None)
@example(value=[[None, 1.0]])
def test_any_control_entry_is_read_or_refused(tmp_path_factory, value):
    tmp_path = tmp_path_factory.mktemp("d167")
    detection = detection_file(tmp_path)
    record = json.loads(detection.read_text())
    rg2_control(record)["difference"]["error"] = value
    detection.write_text(json.dumps(record))
    write_power_set(tmp_path / "set", replicas=3, n_frames=9)
    with contextlib.suppress(ValidationError):
        analyse(tmp_path / "set", detection=detection, replicas=(4,))


@pytest.mark.parametrize(
    ("kwargs", "change", "message"),
    [
        ({"k_fit": 3.0}, None, "k_fit"),
        ({"segment_bonds": 2}, None, "segment_bonds"),
        ({"axis": 0}, None, "axis"),
        ({}, lambda d: d.update(model="grest"), "model"),
        ({}, lambda d: d.update(temperature=0.8), "temperature"),
    ],
)
def test_regression_D172_a_detection_file_of_another_analysis_is_refused(
    tmp_path, kwargs, change, message
):
    """D-172: a detection.json of other options (or another set) was accepted
    and its sigma_d preferred."""
    detection = detection_file(tmp_path)
    if change is not None:
        record = json.loads(detection.read_text())
        change(record)
        detection.write_text(json.dumps(record))
    write_power_set(tmp_path / "set")
    with pytest.raises(ValidationError, match=message):
        analyse(tmp_path / "set", detection=detection, **kwargs)


@settings(max_examples=10, deadline=None)
@given(
    key=st.sampled_from(["k_fit", "segment_bonds", "axis"]),
    shift=st.sampled_from([1, 2]),
)
@example(key="k_fit", shift=1)
def test_a_detection_file_is_used_only_with_its_own_options(
    tmp_path_factory, key, shift
):
    tmp_path = tmp_path_factory.mktemp("d172")
    detection = detection_file(tmp_path)
    options = {"k_fit": 2.0, "segment_bonds": 1, "axis": 2}
    write_power_set(tmp_path / "set", n_frames=9)
    analyse(tmp_path / "set", detection=detection, replicas=(4,), **options)
    options[key] = (options[key] + shift) % 3 if key == "axis" else options[key] + shift
    with pytest.raises(ValidationError, match=key):
        analyse(tmp_path / "set", detection=detection, replicas=(4,), **options)


def test_regression_D168_a_rerun_of_the_stage_removes_the_report(tmp_path):
    """D-168: a rerun of polyequil-power-analysis left the earlier power.json
    beside a new manifest."""
    set_dir, fake = power_stage_set(tmp_path)
    assert run_power_stage(set_dir, fake).returncode == 0
    report = set_dir / "power_analysis" / POWER
    report.write_text("{}")
    assert run_power_stage(set_dir, fake).returncode == 0
    assert not report.exists()
    assert stage_driver.POWER == POWER


def test_regression_D168_the_report_records_its_manifest(tmp_path):
    written = write_power_set(tmp_path / "set")
    report = analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    digest = hashlib.sha256((written["out"] / "power_analysis.json").read_bytes())
    assert report["manifest_sha256"] == digest.hexdigest()


def test_a_refusal_keeps_the_earlier_report_and_options(tmp_path):
    written = write_power_set(tmp_path / "set")
    analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    before = (written["out"] / POWER).read_text()
    with pytest.raises(ValidationError):
        analyse(tmp_path / "set", replicas=[1])
    assert (written["out"] / POWER).read_text() == before


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m["frames"].update(count=10**13), "frames"),
        (lambda m: m["options"].update(thermo_every=1e-12), "thermo"),
        (lambda m: m["logs"].reverse(), "log"),
        (lambda m: m["logs"].__setitem__(1, m["logs"][0]), "log"),
    ],
)
def test_regression_D174_absurd_sizes_and_misplaced_logs_are_refused(
    tmp_path, change, message
):
    """D-174: count = 1e13 or thermo_every = 1e-12 ended in MemoryError (or
    the process killed); reversed or repeated logs were read."""
    written = write_power_set(tmp_path / "set")
    edit_manifest(written, change)
    with pytest.raises(ValidationError, match=message):
        analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)


@settings(max_examples=20, deadline=None)
@given(count=st.integers(2, 10**15).filter(lambda c: c != 41))
@example(count=10**13)
def test_any_frame_count_but_the_files_is_refused(tmp_path_factory, count):
    tmp_path = tmp_path_factory.mktemp("d174")
    written = write_power_set(tmp_path / "set")
    edit_manifest(written, lambda m: m["frames"].update(count=count))
    with pytest.raises(ValidationError, match="frames"):
        analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)


# ============================================================
# what each diagnostic is (the reviewers' surviving mutants)
# ============================================================


@pytest.mark.parametrize("axis", [0, 2])
def test_the_order_and_s0_series_are_those_of_the_observables(tmp_path, axis):
    written = write_power_set(tmp_path / "set", replicas=3)
    ensemble = TrajectoryEnsemble(
        [tmp_path / "set" / p for p in written["trajectories"]]
    )
    options = analysis.check_options(k_fit=2.0, axis=axis, segment_bonds=2)
    series = analysis._series(ensemble, analysis._plan(options, ensemble), None)
    order = ensemble.evaluate(order_tensor, segment_bonds=2, retain_samples=True)
    np.testing.assert_array_equal(series["axial_order"], order.samples[..., axis, axis])
    n_segments = ensemble.topology.pairs_at_separation(2)[0].size
    centred = centred_orientational_fluctuation(order, n_segments=n_segments)
    np.testing.assert_array_equal(series["centred_s_q0"], centred.samples)
    s0 = ensemble.evaluate(
        small_k_limit, frame_observable=structure_factor, k_fit=2.0, retain_samples=True
    )
    np.testing.assert_array_equal(series["s0"], s0.samples[..., 0])


def test_the_pressure_is_that_of_the_logs(tmp_path):
    written = write_power_set(tmp_path / "set")
    manifest = json.loads((written["out"] / "power_analysis.json").read_text())
    pressure = analysis._pressure(tmp_path / "set", manifest)
    np.testing.assert_array_equal(pressure, written["pressure"])


def test_a_log_one_row_late_is_refused(tmp_path):
    written = write_power_set(tmp_path / "set")
    log = tmp_path / "set" / written["logs"][2]
    steps = np.arange(100, 2101, 100)
    write_power_log(log, steps, written["pressure"][:, 2])
    with pytest.raises(ValidationError, match="thermo"):
        analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)


def test_a_drifting_diagnostic_is_warned_of(tmp_path):
    written = write_power_set(tmp_path / "set", replicas=6)
    rng = np.random.default_rng(4)
    steps = np.arange(0, 2001, 100)
    for log in written["logs"]:
        write_power_log(
            tmp_path / "set" / log,
            steps,
            5.0 + 0.2 * np.arange(21) + rng.normal(0, 0.05, 21),
        )
    report = analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)
    assert any(w.startswith("pressure: ") for w in report["warnings"])
    assert not any(w.startswith("rg2: ") for w in report["warnings"])


@pytest.mark.parametrize("path", ["../x.log", "/abs/log.lammps"])
def test_a_log_outside_the_set_is_refused(tmp_path, path):
    written = write_power_set(tmp_path / "set")
    edit_manifest(written, lambda m: m["logs"].__setitem__(0, path))
    with pytest.raises(ValidationError, match="relative"):
        analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)


def test_an_error_in_one_diagnostic_names_it(tmp_path):
    write_power_set(tmp_path / "set", n_frames=2)
    with pytest.raises(ValidationError, match=r"^pressure: "):
        analyse(tmp_path / "set", windows=WINDOWS, replicas=GRID)


@pytest.mark.parametrize("text", ["rg2=1_0", "rg2=nan"])
def test_main_refuses_an_effect_python_alone_would_read(tmp_path, text):
    assert run_power_analyse(tmp_path, "--effect", text).returncode == 2


def test_numpy_separations_are_read():
    options = analysis.check_options(separations=np.array([2, 5]))
    assert options["separations"] == [2, 5]
    with pytest.raises(ValidationError, match="separations"):
        analysis.check_options(separations=np.array([], dtype=int))


def test_regression_D368_check_options_axis_must_be_an_int():
    """D-368: check_options took axis=1.0, since 1.0 in (0, 1, 2)."""
    with pytest.raises(ValidationError, match=r"axis must be 0, 1 or 2, got 1\.0"):
        analysis.check_options(windows=[(1, 10)], replicas=[8, 16], axis=1.0)


@given(non_integer_axes)
@example(1.0)
@example(np.array(1))
def test_check_options_refuses_an_axis_that_is_not_an_int(axis):
    with pytest.raises(ValidationError, match="axis must be 0, 1 or 2"):
        analysis.check_options(windows=[(1, 10)], replicas=[8, 16], axis=axis)
