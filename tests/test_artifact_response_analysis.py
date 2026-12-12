import math

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy.stats import t as student_t
from scipy.stats import ttest_rel

from polyequil.artifact_response.analysis import paired_detection
from polyequil.conventions import DETECTION_Z
from polyequil.errors import ValidationError
from tests.conftest import planted_branches, shared_chi_indices
from tests.strategies import d060_branch_set, paired_branch_sets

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
    Welch test count chi's error twice (0.096 % against 0.27 %); the paired
    score of paired_detection does not see it.
    """
    rng = np.random.default_rng(60)
    slices = 200_000
    level, base, control = shared_chi_indices(rng, slices, 16)
    result = paired_detection(level, base, control, [0.5])
    rate = result.false_positive.mean()
    assert abs(rate - NOMINAL) < 4.0 * _rate_sigma(slices), rate
    np.testing.assert_array_equal(np.isnan(result.lambda_star), result.false_positive)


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
