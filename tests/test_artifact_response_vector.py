import itertools
import math

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy.stats import t as student_t

from polyequil.artifact_response.analysis import (
    VectorDetection,
    paired_detection,
    paired_vector_detection,
)
from polyequil.artifact_response.vector import (
    SIGN_FLIP_MAX_PARENTS,
    VECTOR_RULES,
    bonferroni_critical,
    max_abs_t,
    sign_flip_critical,
    sign_flip_min_parents,
)
from polyequil.conventions import DETECTION_Z
from polyequil.errors import ValidationError
from polyequil.indices import paired_estimate
from tests.strategies import paired_branch_sets

ALPHA3 = math.erfc(DETECTION_Z / math.sqrt(2.0))  # 0.27 %, z = 3
ALPHA2 = 0.05


def _rate_within(observed, expected, trials, sigmas=3.0):
    """Whether a rate lies within ``sigmas`` binomial standard errors."""
    error = math.sqrt(expected * (1.0 - expected) / trials)
    return abs(observed - expected) <= sigmas * error


def _correlated(rng, shape, rho):
    """Gaussian (..., M, B) noise of unit variance, bins correlated at rho."""
    bins = shape[-1]
    cholesky = np.linalg.cholesky(
        rho * np.ones((bins, bins)) + (1 - rho) * np.eye(bins)
    )
    return rng.standard_normal(shape) @ cholesky.T


@st.composite
def differences(draw, min_parents=2, max_parents=8):
    """Seeded (T, M, B) per-parent differences, every bin with some spread."""
    shape = (
        draw(st.integers(1, 3)),
        draw(st.integers(min_parents, max_parents)),
        draw(st.integers(1, 6)),
    )
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    shift = draw(st.floats(-3.0, 3.0))
    return rng.normal(shift, draw(st.floats(0.01, 100.0)), shape)


# ============================================================
# max_abs_t
# ============================================================


def test_max_abs_t_matches_a_loop_over_paired_estimates():
    rng = np.random.default_rng(1)
    d = rng.normal(0.3, 1.0, (2, 7, 5))
    score, where, per_bin = max_abs_t(d)
    for b in range(5):
        e = paired_estimate(d[:, :, b], np.zeros((2, 7)))
        np.testing.assert_array_equal(per_bin[:, b], np.abs(e.value) / e.error)
    np.testing.assert_array_equal(score, per_bin.max(axis=1))
    np.testing.assert_array_equal(where, per_bin.argmax(axis=1))


@given(differences(), st.integers(0, 2**32 - 1))
def test_max_abs_t_is_invariant_under_parents_bins_and_bin_scales(d, seed):
    rng = np.random.default_rng(seed)
    score, where, per_bin = max_abs_t(d)
    parents = rng.permutation(d.shape[1])
    np.testing.assert_allclose(max_abs_t(d[:, parents])[0], score, rtol=1e-9)
    bins = rng.permutation(d.shape[2])
    moved = max_abs_t(d[:, :, bins])
    np.testing.assert_allclose(moved[2], per_bin[:, bins], rtol=1e-12)
    np.testing.assert_allclose(moved[0], score, rtol=1e-12)
    np.testing.assert_array_equal(
        np.take_along_axis(moved[2], moved[1][:, None], 1)[:, 0], moved[0]
    )
    scale = rng.uniform(0.1, 10.0, d.shape[2])
    np.testing.assert_allclose(max_abs_t(d * scale)[0], score, rtol=1e-9)
    assert np.all(per_bin[np.arange(d.shape[0]), where] == score)


# ============================================================
# critical values
# ============================================================


@pytest.mark.parametrize("parents", [2, 4, 16])
def test_bonferroni_critical_is_the_student_t_quantile_at_alpha_over_2b(parents):
    values = [bonferroni_critical(ALPHA3, parents, b) for b in (1, 10, 30, 100)]
    for b, value in zip((1, 10, 30, 100), values, strict=True):
        assert value == float(student_t.isf(ALPHA3 / (2 * b), parents - 1))
    assert values == sorted(values)
    assert values[0] == float(student_t.isf(ALPHA3 / 2, parents - 1))


def test_sign_flip_min_parents_reaches_alpha():
    assert sign_flip_min_parents(ALPHA3) == 10  # 2^9 = 512 >= 1 / 0.0027
    assert sign_flip_min_parents(ALPHA2) == 6  # 2^5 = 32 >= 20
    assert sign_flip_min_parents(0.5) == 2


def _brute_force_critical(d, alpha):
    """The (k + 1)-th largest max |t| over all 2^M sign vectors, from scratch."""
    m = d.shape[0]
    values = []
    for signs in itertools.product((1.0, -1.0), repeat=m):
        flipped = np.asarray(signs)[:, None] * d
        t = np.abs(flipped.mean(0) / (flipped.std(0, ddof=1) / math.sqrt(m)))
        values.append(t.max())
    k = math.floor(alpha * 2 ** (m - 1))
    return sorted(values, reverse=True)[2 * k]  # every value appears twice


@pytest.mark.parametrize("parents", [5, 6])
def test_sign_flip_critical_matches_enumeration_of_every_sign_vector(parents):
    rng = np.random.default_rng(parents)
    d = _correlated(rng, (3, parents, 4), 0.5) + 0.3
    critical = sign_flip_critical(d, 0.25)
    expected = [_brute_force_critical(d[t], 0.25) for t in range(3)]
    np.testing.assert_allclose(critical, expected, rtol=1e-10)


@given(differences(min_parents=6, max_parents=8), st.integers(0, 2**32 - 1))
def test_sign_flip_critical_is_invariant_under_flips_and_bin_scales(d, seed):
    rng = np.random.default_rng(seed)
    critical = sign_flip_critical(d, ALPHA2)
    flips = rng.choice([-1.0, 1.0], d.shape[1])[None, :, None]
    np.testing.assert_allclose(
        sign_flip_critical(d * flips, ALPHA2), critical, rtol=1e-9
    )
    scale = rng.uniform(0.1, 10.0, d.shape[2])
    np.testing.assert_allclose(
        sign_flip_critical(d * scale, ALPHA2), critical, rtol=1e-9
    )
    np.testing.assert_allclose(sign_flip_critical(-d, ALPHA2), critical, rtol=1e-9)


# ============================================================
# false-positive rates and power on synthetic data
# ============================================================


def test_bonferroni_rate_with_independent_bins_is_exact():
    """Independent bins: the rate is 1 - (1 - alpha / B)^B = 0.0488."""
    trials, bins, parents = 4000, 20, 10
    d = np.random.default_rng(4).standard_normal((trials, parents, bins))
    fired = max_abs_t(d)[0] > bonferroni_critical(ALPHA2, parents, bins)
    assert _rate_within(fired.mean(), 1 - (1 - ALPHA2 / bins) ** bins, trials)


def test_rates_with_fully_dependent_bins():
    """Copied bins: Bonferroni is one test at alpha / B, sign-flip stays at k / n."""
    trials, bins, parents = 20000, 20, 10
    first = np.random.default_rng(5).standard_normal((trials, parents, 1))
    d = np.repeat(first, bins, axis=2)
    fired = max_abs_t(d)[0] > bonferroni_critical(ALPHA2, parents, bins)
    assert _rate_within(fired.mean(), ALPHA2 / bins, trials)
    some = d[:4000]
    flipped = max_abs_t(some)[0] > sign_flip_critical(some, ALPHA2)
    assert _rate_within(flipped.mean(), math.floor(ALPHA2 * 512) / 512, 4000)


def test_sign_flip_rate_with_correlated_bins_is_k_over_n():
    trials = 4000
    d = _correlated(np.random.default_rng(6), (trials, 10, 20), 0.9)
    fired = max_abs_t(d)[0] > sign_flip_critical(d, ALPHA2)
    assert _rate_within(fired.mean(), math.floor(ALPHA2 * 512) / 512, trials)


def test_sign_flip_is_at_least_as_powerful_with_correlated_bins():
    """M = 16, B = 30, rho = 0.9, a shift of one sd in every bin, z = 3."""
    trials, parents, bins = 300, 16, 30
    d = _correlated(np.random.default_rng(7), (trials, parents, bins), 0.9) + 1.0
    score = max_abs_t(d)[0]
    bonferroni = np.mean(score > bonferroni_critical(ALPHA3, parents, bins))
    flip = np.mean(score > sign_flip_critical(d, ALPHA3))
    assert flip >= bonferroni + 0.1, (flip, bonferroni)


# ============================================================
# refusals
# ============================================================


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: max_abs_t(np.zeros((2, 3))), "shape"),
        (lambda: max_abs_t(np.ones((1, 1, 2))), "at least 2 parents"),
        (lambda: max_abs_t(np.full((1, 3, 2), np.nan)), "finite"),
        (lambda: max_abs_t(np.array([[[1.0, 1.0], [2.0, 1.0]]])), "bin 1"),
        (lambda: max_abs_t(np.ones((1, 3, 0))), "at least one bin"),
        (lambda: max_abs_t([["a"]]), "real numbers"),
        (lambda: bonferroni_critical(0.0, 4, 3), "alpha"),
        (lambda: bonferroni_critical(1.0, 4, 3), "alpha"),
        (lambda: bonferroni_critical(0.05, 1, 3), "parents"),
        (lambda: bonferroni_critical(0.05, 4, 0), "family"),
        (lambda: bonferroni_critical(0.05, 4, True), "family"),
        (lambda: sign_flip_min_parents(1.5), "alpha"),
        (
            lambda: sign_flip_critical(
                np.random.default_rng(0).normal(size=(1, 9, 2)), ALPHA3
            ),
            "M = 10",
        ),
        (
            lambda: sign_flip_critical(
                np.random.default_rng(0).normal(size=(1, SIGN_FLIP_MAX_PARENTS + 1, 2)),
                0.05,
            ),
            "at most 20",
        ),
    ],
)
def test_vector_functions_refuse_bad_input(call, match):
    with pytest.raises(ValidationError, match=match):
        call()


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
    assert np.all(vector.bin == 0)


def test_paired_vector_detection_finds_the_planted_bin():
    rng = np.random.default_rng(11)
    parents, bins = 12, 8
    base = _correlated(rng, (2, parents, bins), 0.5)
    control = base + 0.3 * rng.standard_normal(base.shape)
    levels = np.stack([base + 0.3 * rng.standard_normal(base.shape) for _ in range(2)])
    levels[0, :, :, 5] += 2.0  # the larger level (0.2, first) moves bin 5
    for rule in VECTOR_RULES:
        result = paired_vector_detection(levels, base, control, [0.2, 0.1], rule=rule)
        assert result.detection.amplitudes.tolist() == [0.0, 0.1, 0.2]
        assert result.detection.lambda_star.tolist() == [0.2, 0.2]
        assert result.bin[2].tolist() == [5, 5]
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
