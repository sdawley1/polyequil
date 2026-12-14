import functools
import json
import math
import pickle
import re
import shutil
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy.stats import t as student_t
from scipy.stats import ttest_rel

from polyequil.artifact_response import analysis
from polyequil.artifact_response.analysis import (
    VectorDetection,
    _check_grid,
    _diagnostic_report,
    _g_r_pair_counts,
    _mean_order_squared,
    _mean_order_squared_error,
    _score_diagnostic,
    _write_report,
    analyse,
    main_analyse,
    paired_detection,
    paired_vector_detection,
)
from polyequil.box import Box
from polyequil.conventions import ARTIFACT_G_R_MIN_PAIRS, DETECTION_Z, VECTOR_RULES
from polyequil.errors import EnsembleError, FormatError, ValidationError
from polyequil.indices import paired_estimate
from polyequil.io.hdf5 import TrajectoryWriter
from polyequil.observables import (
    msid,
    order_tensor,
    pair_correlation,
    radius_of_gyration,
    small_k_limit,
    structure_factor,
)
from polyequil.topology import linear_chains
from polyequil.trajectory import Trajectory
from tests.conftest import (
    centred_contributions,
    correlated_noise,
    error_ratio_tolerance,
    frame_from_unwrapped,
    gaussian_order_tensors,
    planted_branches,
    random_walk_frame,
    shared_chi_indices,
    time_resolved,
    write_artifact_set,
    write_trajectory,
)
from tests.strategies import (
    analysis_option_cases,
    d060_branch_set,
    non_integer_axes,
    order_samples,
    paired_branch_sets,
)

NOMINAL = math.erfc(DETECTION_Z / math.sqrt(2.0))  # 0.27 %


def _rate_sigma(slices):
    """Binomial standard deviation of a false-positive rate at NOMINAL."""
    return math.sqrt(NOMINAL * (1.0 - NOMINAL) / slices)


# ============================================================
# paired_detection
# ============================================================


def test_paired_detection_matches_the_paired_t_test_of_scipy():
    rng = np.random.default_rng(42)
    levels, base, control = planted_branches(
        rng, np.linspace(0.0, 40.0, 5), [0.01, 0.05], parents=8
    )
    result = paired_detection(levels, base, control, [0.01, 0.05])
    branches = [control, *levels]
    expected = np.stack(
        [np.abs(ttest_rel(b, base, axis=1).statistic) for b in branches]
    )
    np.testing.assert_allclose(result.score, expected, rtol=1e-12)
    critical = student_t.isf(result.alpha / 2.0, 7)
    np.testing.assert_allclose(result.critical, critical, rtol=1e-12)
    np.testing.assert_array_equal(result.amplitudes, [0.0, 0.01, 0.05])


def test_paired_detection_of_a_hand_case():
    # differences 1, 2, 3, 6: mean 3, sample sd sqrt(14/3), se sqrt(14/3) / 2
    base = np.array([[0.0, 1.0, -1.0, 2.0]])
    level = base + np.array([1.0, 2.0, 3.0, 6.0])
    control = base + np.array([0.1, -0.1, 0.2, -0.2])
    result = paired_detection(level[None], base, control, [0.5])
    np.testing.assert_allclose(
        result.score[1], [3.0 / (math.sqrt(14.0 / 3.0) / 2.0)], rtol=1e-14
    )
    np.testing.assert_allclose(
        result.critical[1], [student_t.isf(result.alpha / 2.0, 3)], rtol=1e-12
    )


@given(paired_branch_sets(), st.floats(0.1, 10.0), st.integers(0, 2**32 - 1))
@example(d060_branch_set(), 1.02, 60)
def test_paired_detection_ignores_parent_offsets_and_a_common_response(case, chi, seed):
    """D-060: a per-parent offset of every branch and one response cancel.

    Dividing every branch by chi and subtracting 1 turns S_Q(0) into X_Q, so
    an index with a shared response must score as its fluctuation side does;
    the pinned example is the D-060 repro (S 5 %, chi 2 % off).
    """
    rng = np.random.default_rng(seed)
    offset = rng.normal(0.0, 10.0, case["base"].shape[1])
    plain = paired_detection(
        case["levels"], case["base"], case["control"], case["amplitudes"]
    )
    moved = paired_detection(
        case["levels"] / chi + offset,
        case["base"] / chi + offset,
        case["control"] / chi + offset,
        case["amplitudes"],
    )
    np.testing.assert_allclose(moved.score, plain.score, rtol=1e-8)
    np.testing.assert_array_equal(moved.critical, plain.critical)
    clear = np.abs(plain.score - plain.critical) > 1e-6 * plain.critical
    np.testing.assert_array_equal(moved.detected[clear], plain.detected[clear])
    if np.all(clear):
        np.testing.assert_array_equal(moved.lambda_star, plain.lambda_star)


def test_regression_D060_a_shared_response_does_not_enter_the_score():
    """D-060: indices sharing one measured chi fire at the nominal rate.

    200 000 slices of M = 16 parents, X_Q per parent with S_Q(0) known to 5 %
    and one chi per slice known to 2 %. Index estimates fed to an unpaired
    Welch test count chi's error twice: seen failing that way, they fired at
    0.0995 % against 0.27 %; the paired score of paired_detection does not
    see chi. The nearby edge, chi known to 5 % (0.004 % unpaired in the
    review), as well.
    """
    for chi_error, seed in ((0.02, 60), (0.05, 61)):
        rng = np.random.default_rng(seed)
        slices = 200_000
        level, base, control = shared_chi_indices(rng, slices, 16, chi_error=chi_error)
        result = paired_detection(level, base, control, [0.5])
        rate = result.false_positive.mean()
        assert abs(rate - NOMINAL) < 4.0 * _rate_sigma(slices), (chi_error, rate)
        np.testing.assert_array_equal(
            np.isnan(result.lambda_star), result.false_positive
        )


def test_planted_artifact_is_found_at_its_level_and_the_control_is_nominal():
    """Synthetic acceptance: parent + noise + lambda g exp(-t / tau), no LAMMPS.

    At t = 1 the level 0.1 departs by 4.5 (about 13 paired standard errors at
    M = 16) and 0.001 by 0.045, so lambda* is 0.1; by t = 60 every level has
    decayed below detection and lambda* is inf. lambda* is NaN exactly where
    the control fired, and the control fires at the nominal rate.
    """
    rng = np.random.default_rng(8)
    experiments = 20_000
    times = np.tile([1.0, 60.0], experiments)
    amplitudes = [0.001, 0.1, 1.0]
    levels, base, control = planted_branches(rng, times, amplitudes)
    result = paired_detection(levels, base, control, amplitudes)
    fired = result.false_positive
    assert abs(fired.mean() - NOMINAL) < 4.0 * _rate_sigma(times.size)
    np.testing.assert_array_equal(np.isnan(result.lambda_star), fired)
    early, late = result.lambda_star[::2], result.lambda_star[1::2]
    clean_early, clean_late = early[~fired[::2]], late[~fired[1::2]]
    # lambda* falls to 0.001 only where that level fires by chance as well
    assert np.mean(clean_early == 0.1) > 1.0 - 3.0 * NOMINAL
    assert np.all((clean_early == 0.1) | (clean_early == 0.001))
    assert np.mean(np.isinf(clean_late)) > 1.0 - 3.0 * NOMINAL


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"levels": np.zeros((2, 4))}, "levels must have shape"),
        ({"base": np.zeros((2, 4))}, "base .* and control .* must have"),
        ({"control": np.zeros((1, 4))}, "base .* and control .* must have"),
        ({"levels": np.zeros((1, 2, 4))}, "levels must have shape"),
        ({"amplitudes": [0.1, 0.2]}, "2 amplitudes for 1 levels"),
        ({"amplitudes": [0.0]}, "positive"),
        ({"amplitudes": [-0.1]}, "positive"),
        ({"amplitudes": [np.inf]}, "positive"),
        ({"base": np.full((2, 3), np.nan)}, "finite"),
        ({"z": 0.0}, "z must be positive"),
    ],
)
def test_paired_detection_refuses_bad_input(change, match):
    rng = np.random.default_rng(1)
    arguments = {
        "levels": rng.normal(size=(1, 2, 3)) + 5.0,
        "base": rng.normal(size=(2, 3)),
        "control": rng.normal(size=(2, 3)),
        "amplitudes": [0.1],
        "z": DETECTION_Z,
    }
    arguments |= change
    with pytest.raises(ValidationError, match=match):
        paired_detection(
            arguments["levels"],
            arguments["base"],
            arguments["control"],
            arguments["amplitudes"],
            z=arguments["z"],
        )


def test_paired_detection_refuses_a_level_identical_to_the_reference_branch():
    base = np.array([[0.0, 1.0, 2.0]])
    control = base + np.array([0.1, -0.1, 0.3])
    with pytest.raises(ValidationError, match="combined standard error"):
        paired_detection((base + 1.0)[None], base, control, [0.1])


# ----- one diagnostic of analyse: the centred S_Q(0) and zero spread -----


def test_regression_D085_the_centred_s_q0_control_fires_at_the_nominal_rate():
    """D-085: per-parent centred S_Q(0) contributions share <q>.

    100 000 windows of ten frames of three null branches at M = 4: scored
    with the plain paired error, the control fired at about 1.8 times the
    nominal 0.27 % (review, fpr.py; 0.48 % here before the fix). The nearby
    edge M = 3, where the error is low by sqrt(2), is checked as well.
    """
    for parents, seed in ((4, 85), (3, 86)):
        rng = np.random.default_rng(seed)
        windows = 100_000
        level, base, control = centred_contributions(rng, windows, 10, parents)
        entry = _score_diagnostic(
            "centred_s_q0", level[None], base, control, [0.5], DETECTION_Z
        )
        rate = entry["control"]["fired"] / windows
        assert abs(rate - NOMINAL) < 4.0 * _rate_sigma(windows), (parents, rate)


@given(st.integers(3, 8), st.integers(0, 2**32 - 1))
@example(4, 85)
def test_centred_s_q0_is_the_paired_t_with_its_error_corrected(parents, seed):
    """Oracle: scipy's paired t, divided by sqrt((M - 1) / (M - 2)) (D-085)."""
    rng = np.random.default_rng(seed)
    level, base, control = centred_contributions(rng, 2, 3, parents)
    factor = math.sqrt((parents - 1) / (parents - 2))
    for key, scale in (("centred_s_q0", factor), ("rg2", 1.0)):
        entry = _score_diagnostic(key, level[None], base, control, [0.5], 3.0)
        expected = [
            np.abs(ttest_rel(b, base, axis=1).statistic) / scale
            for b in (control, level)
        ]
        assert entry["status"] == "scored"
        np.testing.assert_allclose(entry["score"], expected, rtol=1e-10)
        critical = student_t.isf(entry["alpha"] / 2.0, parents - 1)
        np.testing.assert_allclose(entry["critical"], critical, rtol=1e-12)


@pytest.mark.parametrize("parents", [3, 4, 8])
def test_the_paired_centred_s_q0_error_is_corrected_exactly_once(parents):
    """D-341: the analysis path's error against the spread of its own value.

    Order tensors -> the contributions the analysis computes -> window means
    -> ``_score_diagnostic``, over 40 000 independent windows of two frames;
    the branches of a parent share a parent tensor, as branched runs do. The
    spread of the paired difference over windows is the true error, so the
    rms reported error must match it: without the correction the ratio is
    sqrt((M - 2) / (M - 1)), and with it applied twice (once in indices,
    once here) sqrt((M - 1) / (M - 2)). Tolerance: about 5 standard errors.
    """
    rng = np.random.default_rng(341 + parents)
    windows, frames, sd = 40_000, 2, 0.01
    parent = gaussian_order_tensors(rng, (windows * frames, parents), 3.0 * sd)
    rows = np.arange(0, windows * frames + 1, frames)
    times = np.arange(float(windows * frames))
    level, base, control = (
        analysis._per_window(
            analysis._centred_contributions(
                time_resolved(
                    parent + gaussian_order_tensors(rng, parent.shape[:2], sd), times
                ),
                100,
            ),
            rows,
        )
        for _ in range(3)
    )
    entry = _score_diagnostic(
        "centred_s_q0", level[None], base, control, [0.5], DETECTION_Z
    )
    tolerance = error_ratio_tolerance(windows)
    for value, error in zip(
        entry["difference"]["value"], entry["difference"]["error"], strict=True
    ):
        ratio = math.sqrt(np.mean(np.square(error))) / np.std(value, ddof=1)
        assert ratio == pytest.approx(1.0, abs=tolerance), (parents, ratio)


def test_regression_D086_two_parents_are_analysed_without_the_centred_s_q0(
    tmp_path, capsys
):
    """D-086: at M = 2 the centred contributions of both parents are equal.

    Their paired differences had no spread, and analyse aborted for every
    diagnostic. The smallest accepted set, two parents, is now analysed, with
    the centred S_Q(0) reported as not scored.
    """
    out = tmp_path / "artifacts"
    write_artifact_set(out, parents=2, levels=(("align", 0.05),))
    report = analyse(out, windows=WINDOWS, k_fit=K_FIT)
    diagnostics = report["operators"]["align"]["diagnostics"]
    assert diagnostics["centred_s_q0"]["status"] == "not_scored"
    assert "M = 2" in diagnostics["centred_s_q0"]["reason"]
    for key in set(DIAGNOSTICS) - {"centred_s_q0"}:
        assert diagnostics[key]["status"] == "scored", key
        assert np.shape(diagnostics[key]["score"]) == (2, 2)
    _strict((out / "detection.json").read_text())
    main_analyse([str(out), "--window", "0.1", "0.2", "--k-fit", str(K_FIT)])
    assert "centred_s_q0: not scored below M = 3" in capsys.readouterr().out


@given(
    st.integers(2, 6),
    st.integers(0, 2**32 - 1),
    st.sampled_from(["centred_s_q0", "rg2"]),
    st.booleans(),
)
@example(2, 0, "centred_s_q0", False)
@example(4, 0, "rg2", True)
def test_one_diagnostic_never_aborts_the_others(parents, seed, key, flat):
    """D-086: below M = 3 or with no spread, a diagnostic gets a status."""
    rng = np.random.default_rng(seed)
    if key == "centred_s_q0":
        level, base, control = centred_contributions(rng, 2, 3, parents)
    else:  # at M = 2 centred contributions are equal, so every spread is zero
        level, base, control = rng.normal(size=(3, 2, parents))
    if flat:  # the level is a copy of zero0: every difference is exactly 0
        level = base.copy()
    entry = _score_diagnostic(key, level[None], base, control, [0.5], 3.0)
    skipped = key == "centred_s_q0" and parents < 3
    assert entry["status"] == ("not_scored" if skipped or flat else "scored")
    if skipped:
        assert entry["reason"].startswith("not scored below M = 3")
    elif flat:
        assert "no spread" in entry["reason"]
        assert "lambda = 0.5" in entry["reason"]
    _strict(json.dumps(entry))


def test_analyse_refuses_a_set_where_nothing_can_be_scored(tmp_path):
    """One flat diagnostic gets a status; all of them flat is a broken set.

    zero1 copied from zero0 file for file: every paired difference of the
    control is exactly zero, as when the two lambda = 0 branches share
    their seeds, so no detection.json is written.
    """
    out = tmp_path / "artifacts"
    write_artifact_set(out, logs=False, levels=(("align", 0.05),))
    for parent in ("rep000", "rep001", "rep002", "rep003"):
        shutil.copy(out / "zero0" / parent / "traj.h5", out / "zero1" / parent)
    with pytest.raises(ValidationError, match="no diagnostic can be scored"):
        analyse(out, windows=WINDOWS, k_fit=K_FIT)
    assert not (out / "detection.json").exists()


# ----- error messages name the bad value -----


def test_regression_D091_errors_name_the_bad_value(tmp_path):
    """D-091: four refusals said what was wrong but not the value.

    A non-finite input of paired_detection, a manifest with too few parents,
    a frame grid not starting at t = 0 and a report holding a non-finite
    number; the nearby edge is an infinity rather than a NaN.
    """
    base = np.zeros((2, 3))
    for bad in (np.nan, -np.inf):
        base[1, 2] = bad
        with pytest.raises(ValidationError, match=rf"got {bad} at index \(1, 2\)"):
            paired_detection(np.ones((1, 2, 3)), base, np.ones((2, 3)), [0.1])
    late = SimpleNamespace(
        path="late.h5", steps=np.array([10, 20]), times=np.array([0.1, 0.2])
    )
    with pytest.raises(ValidationError, match=r"starts at t = 0\.1"):
        _check_grid(late, late, 1e-8)
    with pytest.raises(ValidationError, match=r"nan at /operators/align/1"):
        _write_report(tmp_path / "x.json", {"operators": {"align": [0.0, np.nan]}})
    assert not (tmp_path / "x.json").exists()


@given(
    st.tuples(st.integers(1, 3), st.integers(1, 4)),
    st.integers(0, 11),
    st.sampled_from([np.nan, np.inf, -np.inf]),
)
@example((2, 3), 5, np.nan)
def test_a_non_finite_input_is_named_with_its_index(shape, flat, bad):
    values = np.zeros(shape)
    index = np.unravel_index(flat % values.size, shape)
    values[index] = bad
    expected = f"got {bad} at index {tuple(int(i) for i in index)}"
    with pytest.raises(ValidationError, match=re.escape(expected)):
        paired_detection(values[None] + 1.0, values, values + 0.5, [0.1])


def test_too_few_parents_are_named(shared_set):
    original = (shared_set / "artifacts.json").read_text()
    try:
        _rewrite(shared_set, lambda m: m.update(parents=["rep000"]))
        with pytest.raises(ValidationError, match=r"got 1: \['rep000'\]"):
            analyse(shared_set, windows=WINDOWS, k_fit=K_FIT)
    finally:
        (shared_set / "artifacts.json").write_text(original)


# ============================================================
# analyse: branched runs on disk
# ============================================================

WINDOWS = [(0.1, 0.2), (0.3, 0.4)]
K_FIT = 1.5  # two or more shells of every (aligned) 6 x 7 x 8 box lie below it
DIAGNOSTICS = (
    "s0",
    "centred_s_q0",
    "axial_order",
    "msid_short",
    "msid_long",
    "rg2",
    "pressure",
)


def _strict(text):
    """Parse JSON as a strict parser would: NaN and Infinity are refused."""

    def refuse(token):
        raise ValueError(f"non-standard JSON token {token}")

    return json.loads(text, parse_constant=refuse)


def _window_mean(trajectory, observable, window, **parameters):
    """One replica's mean of a frame observable over a window, frame by frame."""
    t0, t1 = window
    inside = [i for i, t in enumerate(trajectory.times) if t0 - 1e-9 <= t <= t1 + 1e-9]
    return np.mean(
        [observable(trajectory.frame(i), **parameters).values for i in inside], axis=0
    )


@pytest.fixture
def artifact_set(tmp_path):
    out = tmp_path / "artifacts"
    return out, write_artifact_set(out)


def test_analyse_writes_every_diagnostic_as_strict_json(artifact_set):
    out, manifest = artifact_set
    report = analyse(out, windows=WINDOWS, k_fit=K_FIT)
    written = _strict((out / "detection.json").read_text())
    assert written == _strict(json.dumps(report))
    assert written["schema"] == analysis.DETECTION_SCHEMA
    assert written["parents"] == manifest["parents"]
    assert written["windows"] == [list(w) for w in WINDOWS]
    assert written["retained"] == manifest["retained"]
    align = written["operators"]["align"]
    assert align["branches"] == ["zero1", "align+0.0500", "align+0.1000"]
    assert set(align["diagnostics"]) == set(DIAGNOSTICS)
    for entry in align["diagnostics"].values():
        assert entry["status"] == "scored"
        assert entry["amplitudes"] == [0.0, 0.05, 0.1]
        assert np.shape(entry["difference"]["value"]) == (3, 2)
        assert np.shape(entry["score"]) == np.shape(entry["detected"]) == (3, 2)
        assert len(entry["zero_spread"]) == 2
        assert entry["control"]["windows"] == 2
        assert entry["control"]["fired"] == sum(entry["detected"][0])
        for star in entry["lambda_star"]:
            status = star["status"]
            assert status in ("detected", "undetected", "control_fired")
            assert (star["value"] is None) == (status != "detected")
    assert written["aliases"] == {"X_rho": "s0", "X_Q": "centred_s_q0"}
    assert written["not_scored"]["density"] == "not scored: constant by construction"
    assert written["not_scored"]["g(r)"] == analysis.NOT_SCORED["g(r)"]
    assert "--g-r" in written["not_scored"]["g(r)"]
    assert "g_r" not in align["diagnostics"]
    assert written["options"]["g_r"] is None
    assert written["options"]["vector_rule"] == "bonferroni"
    assert "max_b |t_b|" in written["conventions"]["vector_score"]
    assert set(written["reported"]["mean_order_squared"]) == {
        b["name"] for b in manifest["branches"]
    }


def test_analyse_matches_frame_by_frame_references(artifact_set):
    """R_g^2, MSID(N - 1), S0, centred S_Q(0) and pressure, from the files."""
    out, manifest = artifact_set
    report = analyse(out, windows=WINDOWS, k_fit=K_FIT)
    diagnostics = report["operators"]["align"]["diagnostics"]
    names = ["zero0", "zero1", "align+0.0500", "align+0.1000"]
    references = _frame_references(out, manifest, names)
    for key, samples in references.items():
        # the centred S_Q(0) contributions share <q> (D-085)
        factor = math.sqrt(3.0 / 2.0) if key == "centred_s_q0" else 1.0
        for row, name in enumerate(names[1:]):
            expected = paired_estimate(samples[name], samples["zero0"])
            got = diagnostics[key]["difference"]
            np.testing.assert_allclose(got["value"][row], expected.value, rtol=1e-9)
            np.testing.assert_allclose(
                got["error"][row], factor * expected.error, rtol=1e-9
            )
        spread = samples["zero0"].std(axis=1, ddof=1)
        np.testing.assert_allclose(diagnostics[key]["zero_spread"], spread, rtol=1e-9)


def _frame_references(out, manifest, names):
    """Every scored diagnostic of every branch, (W, M), by frame-by-frame loops."""
    files = {
        n: [Trajectory(out / p) for p in manifest["trajectories"][n]] for n in names
    }

    def per_window(value):
        return {
            n: np.array([[value(t, w) for t in files[n]] for w in WINDOWS])
            for n in names
        }

    times = manifest["log_times"]
    rows = [(times >= a - 1e-9) & (times <= b + 1e-9) for a, b in WINDOWS]
    return {
        "rg2": per_window(lambda t, w: _window_mean(t, radius_of_gyration, w)),
        "msid_long": per_window(
            lambda t, w: _window_mean(t, msid, w, separations=[5])[0]
        ),
        "s0": per_window(
            lambda t, w: small_k_limit(
                t.window(*w).load(), frame_observable=structure_factor, k_fit=K_FIT
            ).values[0]
        ),
        "axial_order": per_window(lambda t, w: _window_mean(t, order_tensor, w)[2, 2]),
        "centred_s_q0": {n: _centred_by_loop(files[n]) for n in names},
        "pressure": {
            n: np.array([manifest["pressure"][n][:, r].mean(axis=1) for r in rows])
            for n in names
        },
    }


def _centred_by_loop(trajectories):
    """Window means of each replica's centred S_Q(0) contribution, by loops."""
    m, n_seg = len(trajectories), 15  # three chains of five bonds
    out = np.empty((len(WINDOWS), m))
    for w, (t0, t1) in enumerate(WINDOWS):
        frames = [
            i
            for i, t in enumerate(trajectories[0].times)
            if t0 - 1e-9 <= t <= t1 + 1e-9
        ]
        total = np.zeros(m)
        for i in frames:
            q = [order_tensor(t.frame(i)).values for t in trajectories]
            mean = sum(q) / m
            for r in range(m):
                total[r] += 0.3 * n_seg * m / (m - 1) * np.sum((q[r] - mean) ** 2)
        out[w] = total / len(frames)
    return out


def test_analyse_without_logs_reports_pressure_as_not_available(tmp_path):
    out = tmp_path / "artifacts"
    write_artifact_set(out, logs=False, levels=(("align", 0.05),))
    report = analyse(out, windows=WINDOWS, k_fit=K_FIT)
    assert "pressure" not in report["operators"]["align"]["diagnostics"]
    assert report["not_scored"]["pressure"].startswith("not available")


def test_analyse_scores_each_operator_on_its_own(tmp_path):
    out = tmp_path / "artifacts"
    write_artifact_set(out, logs=False, levels=(("align", 0.05), ("stiffen", 0.1)))
    report = analyse(out, windows=WINDOWS[:1], k_fit=K_FIT)
    assert set(report["operators"]) == {"align", "stiffen"}
    stiffen = report["operators"]["stiffen"]["diagnostics"]
    assert stiffen["rg2"]["amplitudes"] == [0.0, 0.1]
    assert stiffen["axial_order"]["status"] == "not_scored"
    assert "no axis" in stiffen["axial_order"]["reason"]
    assert report["operators"]["align"]["diagnostics"]["axial_order"]["status"] == (
        "scored"
    )


def test_analyse_finds_the_order_along_the_align_axis(artifact_set):
    """align stretches along z: q_zz rises, by more at the larger level."""
    out, _ = artifact_set
    report = analyse(out, windows=WINDOWS, k_fit=K_FIT)
    entry = report["operators"]["align"]["diagnostics"]["axial_order"]
    control, small, large = np.array(entry["difference"]["value"])
    assert np.all(small > 0.0) and np.all(large > small)
    assert np.all(np.abs(control) < small)
    assert report["conventions"]["axial_order"].startswith("q_aa")
    reported = report["reported"]["mean_order_squared"]["align+0.1000"]
    assert len(reported["value"]) == len(reported["error"]) == len(WINDOWS)
    assert all(e > 0.0 for e in reported["error"])


@pytest.mark.parametrize(
    ("windows", "match"),
    [
        ([(0.0, 0.2)], "t = 0"),
        ([(-0.1, 0.0)], "t = 0"),
        ([(0.1, 0.2), (0.2, 0.3)], "share"),
        ([(0.1, 0.3), (0.2, 0.2)], "share"),
        ([(0.2, 0.1)], "t_start <= t_stop"),
        ([], "at least one window"),
        ([(0.11, 0.19)], "no frame"),
        ([(0.1, np.inf)], "finite"),
        ([(0.3, 0.5)], "after the production"),
        ([(1e-9, 0.1)], "t = 0"),
    ],
)
def test_analyse_refuses_windows_with_t0_or_shared_frames(artifact_set, windows, match):
    out, _ = artifact_set
    with pytest.raises(ValidationError, match=match):
        analyse(out, windows=windows, k_fit=K_FIT)
    assert not (out / "detection.json").exists()


def _accepted_by_loop(case):
    """Whether the options of ``case`` fit its set, checked frame by frame."""
    times, tolerance = case["times"], 1e-6 * case["dt"]
    taken = set()
    for t0, t1 in case["windows"]:
        inside = {
            i for i, t in enumerate(times) if t0 - tolerance <= t <= t1 + tolerance
        }
        if t1 > times[-1] + tolerance or not inside or 0 in inside or inside & taken:
            return False
        taken |= inside
    first = 2.0 * math.pi / case["box"]  # cubic: shells at 1, sqrt(2), ... x first
    return (
        case["short_separation"] < case["chain_length"] - 1
        and case["segment_bonds"] < case["chain_length"]
        and case["k_fit"] >= math.sqrt(2.0) * first * (1.0 - 1e-12)
    )


@example(
    {
        "times": (0.0, 0.01, 0.02), "dt": 0.01, "windows": [(1e-9, 0.01)],
        "chain_length": 6, "segment_bonds": 1, "short_separation": 2,
        "k_fit": 1.5, "box": 6.0,
    }  # the repro of D-093: t = 0 within the tolerance of the window
)  # fmt: skip
@given(analysis_option_cases())
def test_the_analysis_options_are_accepted_exactly_as_a_brute_force_check_says(case):
    analysed = analysis.AnalysedSet(
        case["times"], case["dt"], case["chain_length"], case["segment_bonds"],
        (case["box"],) * 3,
    )  # fmt: skip
    try:
        analysis.check_analysis_options(
            case["windows"], case["k_fit"], case["short_separation"], 3.0,
            analysed=analysed,
        )  # fmt: skip
        accepted = True
    except ValidationError:
        accepted = False
    assert accepted == _accepted_by_loop(case)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"times": (0.0, 0.0, 1.0)}, "increase from t = 0"),
        ({"times": (0.1, 1.0)}, "increase from t = 0"),
        ({"timestep": 0.0}, "positive timestep"),
        ({"box_lengths": (6.0, 6.0)}, "three box lengths"),
        ({"chain_length": 0}, "chain_length"),
        ({"segment_bonds": True}, "segment_bonds"),
    ],
)
def test_an_analysed_set_refuses_bad_fields(change, match):
    fields = {
        "times": (0.0, 1.0), "timestep": 0.01, "chain_length": 6,
        "segment_bonds": 1, "box_lengths": (6.0, 6.0, 6.0),
    }  # fmt: skip
    with pytest.raises(ValidationError, match=match):
        analysis.AnalysedSet(**{**fields, **change})


def _rewrite(out, change):
    """Apply ``change`` to the manifest on disk."""
    path = out / "artifacts.json"
    manifest = json.loads(path.read_text())
    change(manifest)
    path.write_text(json.dumps(manifest))


def _swap_parents(manifest):
    paths = manifest["trajectories"]["align+0.0500"]
    paths[0], paths[1] = paths[1], paths[0]


def _swap_directories(manifest):
    manifest["parents"][0], manifest["parents"][1] = "rep001", "rep000"


def _drop_control(manifest):
    manifest["branches"] = [b for b in manifest["branches"] if b["role"] != "control"]


def _bad_name(manifest):
    manifest["branches"][2]["name"] = "align+0.05"


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda m: m.update(schema=2), "schema"),
        (lambda m: m.pop("parents"), "parents"),
        (lambda m: m.update(parents=["rep000"]), "at least 2 parents"),
        (_swap_parents, "parent"),
        (_swap_directories, "parent"),
        (_drop_control, "one control"),
        (lambda m: m["branches"].append(dict(m["branches"][0])), "one reference"),
        (_bad_name, "align\\+0.0500"),
        (lambda m: m["trajectories"].pop("zero1"), "zero1"),
        (lambda m: m["trajectories"]["zero1"].pop(), "4 parents"),
        (lambda m: m["logs"].pop("zero1"), "logs"),
        (
            lambda m: m["retained"]["align+0.0500"]["chain"].update(t0=[np.nan, 0.1]),
            "finite",
        ),
        (lambda m: m["branches"][2].update(amplitude=-0.05), "amplitude"),
        (lambda m: m["branches"][2].update(role="other"), "role"),
        (lambda m: m.update(chain_length="6"), "chain_length must be an int"),
        (lambda m: m.update(segment_bonds=0), "segment_bonds must be an int"),
        (lambda m: m.update(timestep=-0.01), "timestep must be positive"),
        (lambda m: m.pop("axis"), "axis"),
        (lambda m: m.update(axis=3), "axis must be 0, 1 or 2"),
        (lambda m: m.update(axis=True), "axis must be 0, 1 or 2"),
    ],
)
def test_analyse_refuses_an_inconsistent_manifest(artifact_set, change, match):
    out, _ = artifact_set
    _rewrite(out, change)
    with pytest.raises(ValidationError, match=match):
        analyse(out, windows=WINDOWS, k_fit=K_FIT)


def test_analyse_refuses_branches_on_different_time_grids(artifact_set, tmp_path):
    out, manifest = artifact_set
    odd = write_trajectory(
        tmp_path / "odd.h5",
        chain_lengths=(6, 6, 6),
        n_frames=5,
        stride=20,
        root_seed=1000,
    )
    shutil.copy(odd, out / manifest["trajectories"]["zero1"][0])
    with pytest.raises(ValidationError, match="time grid"):
        analyse(out, windows=WINDOWS, k_fit=K_FIT)


@pytest.fixture(scope="module")
def shared_set(tmp_path_factory):
    out = tmp_path_factory.mktemp("shared") / "artifacts"
    write_artifact_set(out, levels=(("align", 0.05),))
    return out


def _misplace(manifest, kind, branch, parent, how, root):
    """Change one listed file of the manifest so it is not where it belongs."""
    paths = manifest[kind][branch]
    path = paths[parent]
    if how == "absolute":
        paths[parent] = str(root / path)
    elif how == "dotdot":
        head, tail = path.rsplit("/", 1)
        paths[parent] = f"{head}/../{head.split('/')[1]}/{tail}"
    elif how == "branch":
        other = "zero1" if branch == "zero0" else "zero0"
        paths[parent] = path.replace(f"{branch}/", f"{other}/", 1)
    else:  # swap two parents
        paths[parent], paths[parent - 1] = paths[parent - 1], paths[parent]


def test_regression_D087_manifest_paths_are_confined_and_paired(shared_set):
    """D-087: absolute, '..' and mispaired paths were followed.

    Only the last directory was compared with the parent's name, so an
    absolute path, one through '..', a file of another branch and logs in
    reversed parent order (the pressure mispaired) were all accepted.
    """
    original = (shared_set / "artifacts.json").read_text()
    cases = [
        ("trajectories", "zero1", 0, "absolute"),
        ("trajectories", "zero1", 1, "dotdot"),
        ("trajectories", "zero1", 2, "branch"),
        ("logs", "align+0.0500", 3, "swap"),
        ("logs", "zero0", 0, "absolute"),
    ]
    try:
        for kind, branch, parent, how in cases:
            change = functools.partial(
                _misplace, kind=kind, branch=branch, parent=parent, how=how
            )
            _rewrite(shared_set, functools.partial(change, root=shared_set))
            with pytest.raises(
                ValidationError, match=f"{kind} file .* '{re.escape(branch)}'"
            ):
                analyse(shared_set, windows=WINDOWS, k_fit=K_FIT)
            (shared_set / "artifacts.json").write_text(original)
    finally:
        (shared_set / "artifacts.json").write_text(original)


@given(
    st.sampled_from(["trajectories", "logs"]),
    st.sampled_from(["zero0", "zero1", "align+0.0500"]),
    st.integers(0, 3),
    st.sampled_from(["absolute", "dotdot", "branch", "swap"]),
)
@example("logs", "align+0.0500", 3, "swap")
def test_analyse_refuses_any_file_out_of_its_place(shared_set, kind, branch, i, how):
    original = (shared_set / "artifacts.json").read_text()
    try:
        _rewrite(shared_set, lambda m: _misplace(m, kind, branch, i, how, shared_set))
        with pytest.raises(ValidationError, match=f"{kind} file"):
            analyse(shared_set, windows=WINDOWS, k_fit=K_FIT)
    finally:
        (shared_set / "artifacts.json").write_text(original)


def test_regression_D073_a_chain_length_the_files_do_not_have_is_refused(shared_set):
    """D-073: chain_length 5 for chains of 6 gave MSID(n = 4) labelled N - 1."""
    original = (shared_set / "artifacts.json").read_text()
    try:
        _rewrite(shared_set, lambda m: m.update(chain_length=5))
        with pytest.raises(ValidationError, match=r"chain_length 5 .* \[6\]"):
            analyse(shared_set, windows=WINDOWS, k_fit=K_FIT, short_separation=1)
    finally:
        (shared_set / "artifacts.json").write_text(original)


@given(st.one_of(st.integers(3, 5), st.integers(7, 60)))
@example(5)
def test_analyse_refuses_any_chain_length_but_the_files(shared_set, length):
    original = (shared_set / "artifacts.json").read_text()
    try:
        _rewrite(shared_set, lambda m: m.update(chain_length=length))
        with pytest.raises(ValidationError, match=f"chain_length {length} "):
            analyse(shared_set, windows=WINDOWS, k_fit=K_FIT, short_separation=1)
    finally:
        (shared_set / "artifacts.json").write_text(original)


# ----- stale output, missing attributes, missing or corrupt files -----


def _break(out, how):
    """Make analyse fail after reading the manifest; return a function undoing it."""
    manifest = out / "artifacts.json"
    original = manifest.read_text()
    traj = out / "zero1" / "rep001" / "traj.h5"
    saved = traj.read_bytes()
    if how == "chain_length":
        _rewrite(out, lambda m: m.update(chain_length=5))
    elif how == "missing":
        traj.unlink()
    elif how == "corrupt":
        traj.write_bytes(b"not an HDF5 file")
    elif how == "log":
        (out / "zero1" / "rep001" / "log.lammps").rename(out / "moved.log")

    def undo():
        manifest.write_text(original)
        traj.write_bytes(saved)
        if (out / "moved.log").exists():
            (out / "moved.log").rename(out / "zero1" / "rep001" / "log.lammps")

    return undo


def test_regression_D088_a_failed_analysis_leaves_no_detection_json(shared_set):
    """D-088: detection.json of an earlier analysis survived a failed one.

    It then stood beside a manifest it no longer described. The nearby edge
    is a window with no frame, refused only once the files are open.
    """
    for kwargs, how in (({}, "chain_length"), ({"windows": [(0.11, 0.19)]}, None)):
        (shared_set / "detection.json").write_text("{}")
        undo = _break(shared_set, how)
        try:
            with pytest.raises(ValidationError):
                analyse(shared_set, **({"windows": WINDOWS, "k_fit": K_FIT} | kwargs))
        finally:
            undo()
        assert not (shared_set / "detection.json").exists()


@given(st.sampled_from(["chain_length", "missing", "corrupt", "log"]))
@example("chain_length")
def test_no_failure_after_the_manifest_leaves_detection_json(shared_set, how):
    (shared_set / "detection.json").write_text("{}")
    undo = _break(shared_set, how)
    try:
        with pytest.raises((ValidationError, FormatError)):
            analyse(shared_set, windows=WINDOWS, k_fit=K_FIT)
    finally:
        undo()
    assert not (shared_set / "detection.json").exists()


def test_regression_D090_a_missing_or_corrupt_file_is_refused_by_name(
    shared_set, capsys
):
    """D-090: a missing traj.h5 raised a bare FileNotFoundError, a corrupt one
    an OSError from h5py, and main_analyse ended in a traceback."""
    cases = [
        ("missing", ValidationError, "zero1/rep001/traj.h5 does not exist"),
        ("corrupt", FormatError, "zero1/rep001/traj.h5 is not a readable"),
        ("log", ValidationError, "zero1/rep001/log.lammps does not exist"),
    ]
    for how, error, message in cases:
        undo = _break(shared_set, how)
        try:
            with pytest.raises(error, match=message):
                analyse(shared_set, windows=WINDOWS, k_fit=K_FIT)
            with pytest.raises(SystemExit) as stop:
                main_analyse(
                    [str(shared_set), "--window", "0.1", "0.2", "--k-fit", "1.5"]
                )
            assert stop.value.code == 1
            assert message in capsys.readouterr().err
        finally:
            undo()


@given(
    st.sampled_from(["zero0", "zero1", "align+0.0500"]),
    st.integers(0, 3),
    st.sampled_from([b"", b"not an HDF5 file", None]),
)
@example("zero1", 1, None)
def test_analyse_names_any_unreadable_trajectory(shared_set, branch, i, content):
    traj = shared_set / branch / f"rep{i:03d}" / "traj.h5"
    saved = traj.read_bytes()
    try:
        if content is None:
            traj.unlink()
        else:
            traj.write_bytes(content)
        with pytest.raises(
            (ValidationError, FormatError), match=re.escape(f"{branch}/rep00{i}")
        ):
            analyse(shared_set, windows=WINDOWS, k_fit=K_FIT)
    finally:
        traj.write_bytes(saved)


def test_main_analyse_exits_one_when_the_ensemble_fails(
    shared_set, monkeypatch, capsys
):
    def fail(*args, **kwargs):
        raise EnsembleError("task 3 failed", task_indices=[3])

    monkeypatch.setattr(analysis, "_branch_samples", fail)
    with pytest.raises(SystemExit) as stop:
        main_analyse([str(shared_set), "--window", "0.1", "0.2", "--k-fit", "1.5"])
    assert stop.value.code == 1
    assert "task 3 failed" in capsys.readouterr().err


def _strip_root_seed(path):
    """Delete the root_seed attribute of an HDF5 trajectory in place."""
    with h5py.File(path, "r+") as handle:
        del handle.attrs["root_seed"]


def test_regression_D089_a_trajectory_without_root_seed_is_refused(shared_set):
    """D-089: files with no root_seed passed the parent check as None == None.

    Without the attribute nothing ties a run to its parent, and
    TrajectoryEnsemble cannot refuse two branches of one parent.
    """
    saved = {}
    try:
        for branch in ("zero0", "zero1", "align+0.0500"):
            traj = shared_set / branch / "rep000" / "traj.h5"
            saved[traj] = traj.read_bytes()
            _strip_root_seed(traj)
        with pytest.raises(ValidationError, match=r"zero0/rep000/traj\.h5 has no"):
            analyse(shared_set, windows=WINDOWS, k_fit=K_FIT)
    finally:
        for traj, content in saved.items():
            traj.write_bytes(content)


@given(
    st.sets(st.sampled_from(["zero0", "zero1", "align+0.0500"]), min_size=1),
    st.integers(0, 3),
)
@example({"zero0", "zero1", "align+0.0500"}, 0)
def test_analyse_refuses_any_file_without_root_seed(shared_set, branches, i):
    saved = {}
    try:
        for branch in sorted(branches):
            traj = shared_set / branch / f"rep{i:03d}" / "traj.h5"
            saved[traj] = traj.read_bytes()
            _strip_root_seed(traj)
        with pytest.raises(ValidationError, match="root_seed"):
            analyse(shared_set, windows=WINDOWS, k_fit=K_FIT)
    finally:
        for traj, content in saved.items():
            traj.write_bytes(content)


@pytest.mark.parametrize("n", [0, 5, 6, True])
def test_analyse_refuses_a_short_separation_out_of_range(artifact_set, n):
    out, _ = artifact_set
    with pytest.raises(ValidationError, match="short_separation"):
        analyse(out, windows=WINDOWS, k_fit=K_FIT, short_separation=n)


def test_analyse_refuses_a_missing_manifest(tmp_path):
    with pytest.raises(ValidationError, match=r"artifacts\.json"):
        analyse(tmp_path, windows=WINDOWS, k_fit=K_FIT)


def test_main_analyse_writes_detection_and_exits_one_on_error(artifact_set, capsys):
    out, _ = artifact_set
    main_analyse([str(out), "--window", "0.1", "0.2", "--k-fit", str(K_FIT)])
    assert (out / "detection.json").exists()
    assert "align" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        main_analyse([str(out), "--window", "0.0", "0.2", "--k-fit", str(K_FIT)])
    assert stop.value.code == 1
    assert "t = 0" in capsys.readouterr().err


def test_main_analyse_runs_jobs_in_parallel_with_the_serial_result(shared_set):
    """--jobs 2 evaluates in two worker processes; the result is bit-identical."""
    arguments = [str(shared_set), "--window", "0.1", "0.2", "--k-fit", "1.5"]
    main_analyse(arguments)
    serial = (shared_set / "detection.json").read_text()
    main_analyse([*arguments, "--jobs", "2"])
    assert (shared_set / "detection.json").read_text() == serial


@pytest.mark.parametrize("jobs", ["0", "-1"])
def test_main_analyse_refuses_fewer_than_one_job(shared_set, jobs, capsys):
    with pytest.raises(SystemExit) as stop:
        main_analyse(
            [
                str(shared_set),
                "--window",
                "0.1",
                "0.2",
                "--k-fit",
                "1.5",
                "--jobs",
                jobs,
            ]
        )
    assert stop.value.code == 2
    assert f"--jobs must be at least 1, got {jobs}" in capsys.readouterr().err


# ----- the reported mean order -----


@given(order_samples())
def test_mean_order_squared_matches_a_loop_and_is_exact_without_spread(q):
    got = _mean_order_squared(q)
    t, m = q.shape[:2]
    for w in range(t):
        mean = sum(q[w, i] for i in range(m)) / m
        covariance = sum(np.sum((q[w, i] - mean) ** 2) for i in range(m)) / (m - 1)
        expected = np.sum(mean**2) - covariance / m
        np.testing.assert_allclose(got[w], expected, rtol=1e-9, atol=1e-12)
    same = np.repeat(q[:, :1], m, axis=1)
    np.testing.assert_allclose(
        _mean_order_squared(same), np.sum(q[:, 0] ** 2, axis=(1, 2)), atol=1e-15
    )


def test_mean_order_squared_is_unbiased_for_isotropic_noise():
    """Zero-mean tensors: the plug-in |q_bar|^2 is tr Cov / M high; this is 0."""
    rng = np.random.default_rng(81)
    q = rng.normal(0.0, 0.1, (20_000, 4, 3, 3))
    values = np.array(_mean_order_squared(q))
    error = values.std(ddof=1) / math.sqrt(values.size)
    assert abs(values.mean()) < 4.0 * error
    assert np.mean(np.sum(q.mean(axis=1) ** 2, axis=(1, 2))) > 10.0 * error


def test_lambda_star_is_reported_as_a_number_or_null_with_its_status():
    # three windows: the control fires; the level is detected; nothing departs
    base = np.array([[0.0, 1.0, -1.0, 2.0]] * 3)
    jitter = np.array([0.1, -0.1, 0.2, -0.2])
    control = base + jitter
    control[0] += 10.0
    level = base - jitter
    level[1] += 10.0
    detection = paired_detection(level[None], base, control, [0.5])
    estimates = [paired_estimate(control, base), paired_estimate(level, base)]
    report = _diagnostic_report(detection, estimates, base)
    assert report["lambda_star"] == [
        {"value": None, "status": "control_fired"},
        {"value": 0.5, "status": "detected"},
        {"value": None, "status": "undetected"},
    ]
    assert report["control"] == {"fired": 1, "windows": 3}
    _strict(json.dumps(report))


def _jackknife_by_loop(q, w):
    """Jackknife standard error of window w's debiased |<q>|^2, parent by parent."""
    m = q.shape[1]
    left_out = [
        _mean_order_squared(np.delete(q[w : w + 1], i, axis=1))[0] for i in range(m)
    ]
    return math.sqrt((m - 1) / m * np.sum((left_out - np.mean(left_out)) ** 2))


@given(order_samples(min_parents=3))
@example(np.repeat(np.eye(3)[None, None] / 3.0, 3, axis=1))
def test_mean_order_squared_error_is_the_jackknife_over_parents(q):
    got = _mean_order_squared_error(q)
    for w in range(q.shape[0]):
        np.testing.assert_allclose(
            got[w], _jackknife_by_loop(q, w), rtol=1e-7, atol=1e-12
        )
    same = np.repeat(q[:, :1], q.shape[1], axis=1)
    np.testing.assert_allclose(_mean_order_squared_error(same), 0.0, atol=1e-12)


def test_mean_order_squared_error_is_not_available_below_three_parents():
    assert _mean_order_squared_error(np.zeros((2, 2, 3, 3))) == [None, None]


@pytest.mark.parametrize(("parents", "mean"), [(3, 0.0), (4, 0.05), (8, 0.3)])
def test_mean_order_squared_error_is_conservative(parents, mean):
    """Efron-Stein: the jackknife variance is at least the true one on average.

    20 000 sets of M parents whose five order components have sd 0.1 and a
    common mean; the mean jackknife variance must not fall below the spread
    of the estimate by more than four standard errors of their ratio.
    """
    rng = np.random.default_rng(parents)
    sets = 20_000
    q = np.zeros((sets, parents, 9))  # |q|^2 is basis-free: five entries suffice
    q[..., :5] = rng.normal(mean, 0.1, (sets, parents, 5))
    q = q.reshape(sets, parents, 3, 3)
    estimate = np.array(_mean_order_squared(q))
    variance = np.array(_mean_order_squared_error(q)) ** 2
    ratio = variance.mean() / estimate.var(ddof=1)
    deviation = (estimate - estimate.mean()) ** 2
    error = ratio * math.sqrt(
        variance.var() / variance.mean() ** 2 / sets
        + deviation.var() / deviation.mean() ** 2 / sets
    )
    assert ratio > 1.0 - 4.0 * error, (ratio, error)


# ----- g(r) by the vector rule (opt-in) -----

G_R = (2.5, 10)  # bins of 0.25 sigma; half the most aligned 6 x 7 x 8 cell is 2.85


def _stretch_bonds(path, source, factor, rng):
    """Rewrite the run at ``path``: the parent's frames, every bond scaled."""
    attrs = {"dt": 0.01, "root_seed": source.attrs["root_seed"]}
    with TrajectoryWriter(path, source.topology, attrs, overwrite=True) as writer:
        for index in range(len(source)):
            frame = source.frame(index)
            x = frame.unwrapped()
            starts = frame.topology.chain_starts[frame.topology.chain_id]
            first = np.arange(x.shape[0]) == starts
            steps = np.diff(x, axis=0, prepend=x[:1])
            steps[first] = 0.0
            chains = [np.flatnonzero(frame.topology.chain_id == c) for c in range(3)]
            moved = x.copy()
            for beads in chains:
                moved[beads] = x[beads[0]] + factor * np.cumsum(steps[beads], axis=0)
            moved += rng.normal(0.0, 0.03, moved.shape)
            writer.append(
                frame_from_unwrapped(moved, frame.topology, frame.box, step=frame.step)
            )


@pytest.fixture(scope="module")
def stretched_set(tmp_path_factory):
    """Ten parents; the one level has every bond 10 % longer than its parent's."""
    out = tmp_path_factory.mktemp("g_r") / "artifacts"
    manifest = write_artifact_set(
        out, parents=10, levels=(("align", 0.05),), logs=False
    )
    rng = np.random.default_rng(81)
    for i, path in enumerate(manifest["trajectories"]["align+0.0500"]):
        source = Trajectory(out / "parents" / f"rep{i:03d}.h5")
        _stretch_bonds(out / path, source, 1.1, rng)
    return out


def test_analyse_scores_a_planted_change_of_g_r_at_the_bond_length(
    stretched_set, monkeypatch
):
    monkeypatch.setattr(analysis, "ARTIFACT_G_R_MIN_PAIRS", 1.0)
    report = analyse(stretched_set, windows=WINDOWS, k_fit=K_FIT, g_r=G_R)
    written = _strict((stretched_set / "detection.json").read_text())
    assert written == _strict(json.dumps(report))
    assert "g(r)" not in written["not_scored"]
    assert written["options"]["g_r"] == {"r_max": 2.5, "n_bins": 10, "min_pairs": 1.0}
    entry = written["operators"]["align"]["diagnostics"]["g_r"]
    assert entry["status"] == "scored"
    vector = entry["vector"]
    assert vector["rule"] == "bonferroni" and vector["family"] == len(vector["r"])
    assert vector["excluded_bins"] >= 1 and 0.125 not in vector["r"]  # the core
    assert entry["detected"][1] == [True, True]
    assert entry["detected"][0] == [False, False]  # zero1: jitter alone
    assert [star["value"] for star in entry["lambda_star"]] == [0.05, 0.05]
    for peak in vector["peak_r"][1]:
        assert abs(peak - 0.97) < 0.25  # the bonded peak, one bin either side
    assert entry["critical"][0][0] == pytest.approx(
        student_t.isf(entry["alpha"] / (2 * vector["family"]), 9)
    )
    flip = vector["sign_flip"]  # M = 10 reaches z = 3, reported beside
    assert flip["detected"][1] == [True, True]
    assert np.shape(flip["critical"]) == (2, 2)
    assert [star["value"] for star in flip["lambda_star"]] == [0.05, 0.05]


def test_g_r_with_sign_flip_is_the_rule_of_the_report(stretched_set, monkeypatch):
    monkeypatch.setattr(analysis, "ARTIFACT_G_R_MIN_PAIRS", 1.0)
    report = analyse(
        stretched_set, windows=WINDOWS, k_fit=K_FIT, g_r=G_R, vector_rule="sign_flip"
    )
    entry = report["operators"]["align"]["diagnostics"]["g_r"]
    assert entry["vector"]["rule"] == "sign_flip" and "sign_flip" not in entry["vector"]
    assert report["options"]["vector_rule"] == "sign_flip"
    assert [star["value"] for star in entry["lambda_star"]] == [0.05, 0.05]
    assert entry["vector"]["level"] == 1 / 512  # floor(0.0027 x 512) / 512
    default = analyse(stretched_set, windows=WINDOWS, k_fit=K_FIT, g_r=G_R)
    beside = default["operators"]["align"]["diagnostics"]["g_r"]["vector"]
    assert entry["critical"] == beside["sign_flip"]["critical"]  # the rule used
    assert entry["critical"][0] != entry["critical"][1]  # each branch's own null
    assert beside["sign_flip"]["level"] == 1 / 512


def test_g_r_is_scored_at_the_z_given(stretched_set, monkeypatch):
    monkeypatch.setattr(analysis, "ARTIFACT_G_R_MIN_PAIRS", 1.0)
    report = analyse(stretched_set, windows=WINDOWS, k_fit=K_FIT, z=2.0, g_r=G_R)
    entry = report["operators"]["align"]["diagnostics"]["g_r"]
    alpha = math.erfc(2.0 / math.sqrt(2.0))
    family = entry["vector"]["family"]
    assert entry["alpha"] == alpha and entry["vector"]["level"] == alpha
    assert entry["critical"][0][0] == student_t.isf(alpha / (2 * family), 9)
    assert entry["vector"]["scalar_critical"] == student_t.isf(alpha / 2, 9)
    assert entry["vector"]["sign_flip"]["level"] == math.floor(alpha * 512) / 512
    detectable = np.array(entry["vector"]["smallest_detectable_difference"])
    expected = np.array(entry["critical"])[..., None] * entry["difference"]["error"]
    np.testing.assert_allclose(detectable, expected, rtol=1e-15)


def _pairs_by_loop(frame, r_max, n_bins):
    """Unordered pairs per bin at minimum-image distances, from scratch."""
    x, lengths = frame.positions, frame.box.lengths
    counts = np.zeros(n_bins)
    for i in range(x.shape[0]):
        d = x[i + 1 :] - x[i]
        d -= lengths * np.round(d / lengths)
        r = np.sqrt(np.sum(d * d, axis=1))
        counts += np.histogram(r[r < r_max], bins=n_bins, range=(0.0, r_max))[0]
    return counts


@given(st.integers(0, 2**32 - 1), st.integers(1, 12), st.floats(1.0, 2.9))
@example(0, 10, 2.5)
def test_g_r_pair_counts_invert_the_normalization_of_pair_correlation(
    seed, n_bins, r_max
):
    """The mask's pair count from g(r), against a histogram of the frame."""
    box = Box(lo=np.zeros(3), lengths=np.array([6.0, 7.0, 8.0]))
    frame = random_walk_frame(linear_chains([6] * 5), box, np.random.default_rng(seed))
    g = pair_correlation(frame, r_max=r_max, n_bins=n_bins).values
    counts = _g_r_pair_counts(np.stack([[g, g]]), (r_max, n_bins), (6.0, 7.0, 8.0), 30)
    np.testing.assert_allclose(
        counts, _pairs_by_loop(frame, r_max, n_bins), rtol=1e-9, atol=1e-9
    )


def test_g_r_is_scored_with_the_real_threshold_on_a_denser_set(tmp_path):
    """Thirty chains of six beads (16 110 pairs a frame) in the 6 x 7 x 8 box:
    the three bins below 0.75 sigma hold under ARTIFACT_G_R_MIN_PAIRS pairs."""
    out = tmp_path / "artifacts"
    write_artifact_set(out, chains=30, levels=(("align", 0.05),), logs=False)
    report = analyse(out, windows=WINDOWS, k_fit=K_FIT, g_r=G_R)
    entry = report["operators"]["align"]["diagnostics"]["g_r"]
    assert report["options"]["g_r"]["min_pairs"] == ARTIFACT_G_R_MIN_PAIRS == 100.0
    assert entry["status"] == "scored"
    assert entry["vector"]["excluded_bins"] == 3
    assert entry["vector"]["r"] == [0.875, 1.125, 1.375, 1.625, 1.875, 2.125, 2.375]


def test_g_r_is_not_scored_when_no_bin_has_enough_pairs(artifact_set):
    """Eighteen beads have 153 pairs a frame: no bin reaches 100."""
    out, _ = artifact_set
    report = analyse(out, windows=WINDOWS, k_fit=K_FIT, g_r=G_R)
    entry = report["operators"]["align"]["diagnostics"]["g_r"]
    assert entry["status"] == "not_scored"
    assert "100 pairs" in entry["reason"]
    assert report["operators"]["align"]["diagnostics"]["s0"]["status"] == "scored"


def test_g_r_with_sign_flip_below_its_parents_is_not_scored(
    artifact_set, capsys, monkeypatch
):
    monkeypatch.setattr(analysis, "ARTIFACT_G_R_MIN_PAIRS", 1.0)
    out, _ = artifact_set
    arguments = [str(out), "--window", "0.1", "0.2", "--k-fit", str(K_FIT)]
    main_analyse([*arguments, "--g-r", "2.5", "10", "--vector-rule", "sign_flip"])
    written = _strict((out / "detection.json").read_text())
    entry = written["operators"]["align"]["diagnostics"]["g_r"]
    assert entry["status"] == "not_scored" and "M = 10" in entry["reason"]
    assert written["options"]["g_r"]["n_bins"] == 10
    assert written["options"]["vector_rule"] == "sign_flip"
    assert "align g_r: not scored" in capsys.readouterr().out


@pytest.mark.parametrize("n_bins", ["10.7", "inf", "nan"])
def test_regression_D221_analyse_cli_refuses_a_fractional_n_bins(
    tmp_path, n_bins, capsys
):
    """D-221: int() truncated 10.7 to 10 bins, and inf or nan raised a raw
    OverflowError or ValueError, before the check could refuse them."""
    arguments = [str(tmp_path), "--window", "0.1", "0.2", "--k-fit", "1.5"]
    with pytest.raises(SystemExit) as stop:
        main_analyse([*arguments, "--g-r", "2.5", n_bins])
    assert stop.value.code == 1
    assert "n_bins" in capsys.readouterr().err
    assert not (tmp_path / "detection.json").exists()


@given(st.floats(0.0, 1e6).filter(lambda x: not x.is_integer()))
@example(10.7)
def test_analyse_cli_refuses_every_non_integral_n_bins(n_bins):
    arguments = ["/nonexistent", "--window", "0.1", "0.2", "--k-fit", "1.5"]
    with pytest.raises(SystemExit) as stop:
        main_analyse([*arguments, "--g-r", "2.5", repr(n_bins)])
    assert stop.value.code == 1


def test_regression_D223_a_z_too_large_for_g_r_is_refused_first():
    """D-223: at z = 38 the per-bin level is below the smallest normal float;
    the analysis ran and then failed with an OverflowError."""
    with pytest.raises(ValidationError, match="z = 38"):
        analysis.check_analysis_options([(0.1, 0.2)], K_FIT, 2, 38.0, g_r=(2.5, 10))
    analysis.check_analysis_options([(0.1, 0.2)], K_FIT, 2, 38.0)  # no g(r): as before


def test_regression_D224_numpy_numbers_and_non_numbers_are_validated():
    """D-224: NumPy scalars were refused as g_r, a non-numeric align_stretch
    raised TypeError, and a string g_r was named as a bad r_max."""
    axis = analysis.check_analysis_options(
        [(0.1, 0.2)], K_FIT, 2, 3.0, g_r=(np.float64(2.5), np.int64(10))
    )
    assert axis.shape == (1, 2)
    with pytest.raises(ValidationError, match="align_stretch"):
        analysis.AnalysedSet((0.0, 1.0), 0.01, 6, 1, (6.0,) * 3, align_stretch="x")
    with pytest.raises(ValidationError, match=r"g_r must be \(r_max, n_bins\)"):
        analysis.check_analysis_options([(0.1, 0.2)], K_FIT, 2, 3.0, g_r="ab")


@given(
    st.floats(1e-3, 1e3),
    st.integers(-2, 50),
    st.sampled_from([(float, int), (np.float64, np.int64), (np.float32, np.int32)]),
)
@example(2.5, 10, (np.float64, np.int64))
def test_g_r_options_are_judged_by_value_not_by_numeric_type(r_max, n_bins, types):
    def accepted(g_r):
        try:
            analysis.check_analysis_options([(0.1, 0.2)], K_FIT, 2, 3.0, g_r=g_r)
        except ValidationError:
            return False
        return True

    as_type = (types[0](r_max), types[1](n_bins))
    assert accepted(as_type) == accepted((float(as_type[0]), n_bins))


@pytest.mark.parametrize(
    ("g_r", "rule", "match"),
    [
        ((2.9, 10), "bonferroni", "r_max"),  # above 6 exp(-0.1 / 2) / 2 = 2.85
        ((2.5, 0), "bonferroni", "n_bins"),
        ((2.5, 10_001), "bonferroni", "n_bins"),  # above G_R_MAX_BINS
        ((2.5, True), "bonferroni", "n_bins"),
        ((2.5, 2.0), "bonferroni", "n_bins"),
        ((np.nan, 10), "bonferroni", "r_max"),
        ((0.0, 10), "bonferroni", "r_max"),
        ((2.5,), "bonferroni", "g_r"),
        ((2.5, 10), "hotelling", "vector_rule"),
    ],
)
def test_analyse_refuses_bad_g_r_options_before_any_file(
    artifact_set, g_r, rule, match
):
    out, _ = artifact_set
    with pytest.raises(ValidationError, match=match):
        analyse(out, windows=WINDOWS, k_fit=K_FIT, g_r=g_r, vector_rule=rule)
    assert not (out / "detection.json").exists()


@given(st.floats(0.0, 0.25), st.integers(0, 2), st.floats(0.5, 4.0))
@example(0.1, 2, 2.854)  # 6 exp(-0.05) / 2 = 2.8536...: just above it
def test_r_max_is_refused_exactly_above_half_the_most_aligned_edge(
    stretch, axis, r_max
):
    box = (6.0, 7.0, 8.0)
    analysed = analysis.AnalysedSet(
        (0.0, 0.1, 0.2), 0.01, 6, 1, box, align_stretch=stretch, axis=axis
    )
    edges = [
        L * math.exp(stretch if a == axis else -stretch / 2) for a, L in enumerate(box)
    ]
    options = ([(0.1, 0.2)], K_FIT, 2, 3.0)
    if r_max <= 0.5 * min(edges):
        analysis.check_analysis_options(*options, analysed=analysed, g_r=(r_max, 10))
    else:
        with pytest.raises(ValidationError, match="r_max"):
            analysis.check_analysis_options(
                *options, analysed=analysed, g_r=(r_max, 10)
            )


@pytest.mark.parametrize(
    ("change", "match"),
    [({"align_stretch": -0.1}, "align_stretch"), ({"axis": 3}, "axis")],
)
def test_an_analysed_set_refuses_a_bad_stretch_or_axis(change, match):
    with pytest.raises(ValidationError, match=match):
        analysis.AnalysedSet((0.0, 1.0), 0.01, 6, 1, (6.0, 6.0, 6.0), **change)


# ============================================================
# paired_vector_detection
# ============================================================


@given(paired_branch_sets())
@example(
    {
        "levels": np.array([[[1.0, 2.0, 3.0, 6.0]]]),
        "base": np.zeros((1, 4)),
        "control": np.array([[0.1, -0.1, 0.2, -0.2]]),
        "amplitudes": np.array([0.5]),
    }
)
def test_one_bin_reduces_to_the_scalar_paired_detection(case):
    args = (case["levels"], case["base"], case["control"], case["amplitudes"])
    scalar = paired_detection(*args)
    vector = paired_vector_detection(
        *(np.asarray(a)[..., None] for a in args[:3]), args[3]
    )
    assert isinstance(vector, VectorDetection)
    assert (vector.family, vector.rule) == (1, "bonferroni")
    np.testing.assert_array_equal(vector.detection.score, scalar.score)
    np.testing.assert_allclose(vector.detection.critical, scalar.critical, rtol=1e-12)
    np.testing.assert_array_equal(vector.detection.detected, scalar.detected)
    np.testing.assert_array_equal(vector.detection.amplitudes, scalar.amplitudes)
    np.testing.assert_array_equal(
        vector.detection.lambda_star, scalar.lambda_star
    )  # NaN compares equal in assert_array_equal
    assert vector.detection.alpha == scalar.alpha
    assert np.all(vector.peak_bin == 0)


def test_paired_vector_detection_finds_the_planted_bin():
    rng = np.random.default_rng(11)
    parents, bins = 12, 8
    base = correlated_noise(rng, (2, parents, bins), 0.5)
    control = base + 0.3 * rng.standard_normal(base.shape)
    levels = np.stack([base + 0.3 * rng.standard_normal(base.shape) for _ in range(2)])
    levels[0, :, :, 5] += 2.0  # the larger level (0.2, first) moves bin 5
    for rule in VECTOR_RULES:
        result = paired_vector_detection(levels, base, control, [0.2, 0.1], rule=rule)
        assert result.detection.amplitudes.tolist() == [0.0, 0.1, 0.2]
        assert result.detection.lambda_star.tolist() == [0.2, 0.2]
        assert result.peak_bin[2].tolist() == [5, 5]
        assert result.detection.critical.shape == (3, 2)
        assert not result.detection.false_positive.any()


@pytest.mark.parametrize(
    ("kwargs", "change", "match"),
    [
        ({"rule": "hotelling"}, None, "rule"),
        ({"z": 0.0}, None, "z"),
        ({"rule": "sign_flip"}, None, "M = 10"),
        ({}, "flat", r"lambda = 0\.1.*bin 2"),
        ({}, "repeat", "distinct"),
        ({}, "2d", "shape"),
    ],
)
def test_paired_vector_detection_refuses_bad_input(kwargs, change, match):
    rng = np.random.default_rng(3)
    base = rng.normal(size=(1, 4, 3))
    control = base + rng.normal(size=base.shape)
    levels = base[None] + rng.normal(size=(2, 1, 4, 3))
    amplitudes = [0.1, 0.2]
    if change == "flat":
        levels[0, :, :, 2] = base[:, :, 2] + 1.0
    elif change == "repeat":
        amplitudes = [0.1, 0.1]
    elif change == "2d":
        levels, base, control = levels[..., 0], base[..., 0], control[..., 0]
    with pytest.raises(ValidationError, match=match):
        paired_vector_detection(levels, base, control, amplitudes, **kwargs)


def test_vector_detection_is_validated_frozen_and_pickles():
    rng = np.random.default_rng(12)
    base = rng.normal(size=(2, 6, 4))
    levels = base[None] + rng.normal(size=(1, 2, 6, 4))
    result = paired_vector_detection(
        levels, base, base + rng.normal(size=base.shape), [0.1]
    )
    assert not result.peak_bin.flags.writeable
    assert pickle.loads(pickle.dumps(result)) == result
    assert result != VectorDetection(result.detection, result.peak_bin, 4, "sign_flip")
    for change, match in (
        ({"peak_bin": np.zeros((3, 2), dtype=int)}, "peak_bin"),
        ({"peak_bin": np.full((2, 2), 4)}, "peak_bin"),
        ({"family": 0}, "family"),
        ({"family": True}, "family"),
        ({"rule": "nonsense"}, "rule"),
        ({"detection": "x"}, "detection"),
    ):
        fields = {"detection": result.detection, "peak_bin": result.peak_bin,
                  "family": 4, "rule": "bonferroni"} | change  # fmt: skip
        with pytest.raises(ValidationError, match=match):
            VectorDetection(**fields)


def test_regression_D367_ragged_branches_raise_validation_error():
    """D-367: a ragged base raised NumPy's bare ValueError."""
    with pytest.raises(ValidationError, match="base must be real numbers"):
        paired_detection([[[1.0]]], [[1.0], [1.0, 2.0]], [[1.0]], [0.5])


@given(st.integers(1, 4))
@example(1)
def test_ragged_amplitudes_raise_validation_error(extra):
    base = np.zeros((2, 3))
    with pytest.raises(ValidationError, match="amplitudes must be real numbers"):
        paired_detection(base[None], base, base, [[0.5], [0.5] * (extra + 1)])


def test_regression_D368_an_analysed_set_and_a_manifest_need_an_int_axis(
    artifact_set,
):
    """D-368: AnalysedSet and the manifest check took axis=1.0."""
    with pytest.raises(ValidationError, match=r"axis must be 0, 1 or 2, got 1\.0"):
        analysis.AnalysedSet((0.0, 1.0), 0.01, 6, 1, (6.0, 6.0, 6.0), axis=1.0)
    out, _ = artifact_set
    _rewrite(out, lambda manifest: manifest.__setitem__("axis", 1.0))
    with pytest.raises(
        ValidationError, match=r"the manifest's axis must be 0, 1 or 2, got 1\.0"
    ):
        analyse(out, windows=WINDOWS, k_fit=K_FIT)


@given(non_integer_axes)
@example(1.0)
@example(np.False_)
def test_an_analysed_set_refuses_an_axis_that_is_not_an_int(axis):
    with pytest.raises(ValidationError, match="axis must be 0, 1 or 2"):
        analysis.AnalysedSet((0.0, 1.0), 0.01, 6, 1, (6.0, 6.0, 6.0), axis=axis)
