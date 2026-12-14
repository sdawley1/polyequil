import itertools
import math
import tracemalloc
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy.stats import t as student_t

from polyequil.artifact_response import vector
from polyequil.artifact_response.vector import (
    bonferroni_critical,
    max_abs_t,
    sign_flip_critical,
    sign_flip_level,
    sign_flip_min_parents,
)
from polyequil.conventions import DETECTION_Z, SIGN_FLIP_MAX_PARENTS
from polyequil.errors import ValidationError
from polyequil.indices import paired_estimate
from tests.conftest import correlated_noise
from tests.strategies import paired_difference_arrays

ALPHA3 = math.erfc(DETECTION_Z / math.sqrt(2.0))  # 0.27 %, z = 3
ALPHA2 = 0.05


def _rate_within(observed, expected, trials, sigmas=3.0):
    """Whether a rate lies within ``sigmas`` binomial standard errors."""
    error = math.sqrt(expected * (1.0 - expected) / trials)
    return abs(observed - expected) <= sigmas * error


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


@given(paired_difference_arrays(), st.integers(0, 2**32 - 1))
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
    assert sign_flip_min_parents(2.0**-9) == 10  # exactly one pattern of 512
    assert sign_flip_min_parents(math.nextafter(2.0**-9, 0.0)) == 11


def test_sign_flip_level_is_k_over_n():
    assert sign_flip_level(ALPHA3, 10) == 1 / 512
    assert sign_flip_level(ALPHA3, 12) == 5 / 2048
    assert sign_flip_level(ALPHA2, 10) == 25 / 512
    assert sign_flip_level(ALPHA3, 4) == 0.0  # below sign_flip_min_parents


def test_regression_D223_a_tiny_alpha_has_a_minimum_parent_count():
    """D-223: 1 / alpha overflowed below about 5.6e-309 (z = 38)."""
    m = sign_flip_min_parents(1e-315)
    assert Fraction(1e-315) * 2 ** (m - 1) >= 1 > Fraction(1e-315) * 2 ** (m - 2)


@given(st.floats(5e-324, 0.999, allow_subnormal=True))
@example(1e-315)
@example(5e-324)
@example(2.0**-9)
@example(math.nextafter(2.0**-9, 0.0))
def test_sign_flip_min_parents_is_the_least_m_reaching_alpha(alpha):
    m = sign_flip_min_parents(alpha)
    exact = Fraction(alpha)
    assert exact * 2 ** (m - 1) >= 1
    assert m == 2 or exact * 2 ** (m - 2) < 1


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


@pytest.mark.parametrize("chunk", [None, 23])
@pytest.mark.parametrize("parents", [5, 6])
def test_sign_flip_critical_matches_enumeration_of_every_sign_vector(
    parents, chunk, monkeypatch
):
    """With 23 elements, chunks of 5 rows of 4 bins: the last one is partial."""
    if chunk is not None:
        monkeypatch.setattr(vector, "SIGN_FLIP_CHUNK_ELEMENTS", chunk)
    rng = np.random.default_rng(parents)
    d = correlated_noise(rng, (3, parents, 4), 0.5) + 0.3
    critical = sign_flip_critical(d, 0.25)
    expected = [_brute_force_critical(d[t], 0.25) for t in range(3)]
    np.testing.assert_allclose(critical, expected, rtol=1e-10)


@given(
    paired_difference_arrays(min_parents=6, max_parents=8), st.integers(0, 2**32 - 1)
)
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


def _patterns_by_rank(d):
    """Signs of every pattern with parent 0 fixed, by descending max |t|."""
    m = d.shape[0]
    signs = np.array([(1.0, *s) for s in itertools.product((1.0, -1.0), repeat=m - 1)])
    flipped = signs[:, :, None] * d
    t = np.abs(flipped.mean(1) / (flipped.std(1, ddof=1) / math.sqrt(m))).max(1)
    return signs[np.argsort(-t, kind="stable")]


@pytest.mark.parametrize(("rank", "detected"), [(8, True), (9, False)])
@pytest.mark.parametrize("seed", range(20))
def test_an_observed_score_at_rank_k_plus_1_is_not_detected(seed, rank, detected):
    """alpha = 0.25, M = 6: n = 32, k = 8. Flipping the parents of the pattern
    at a given rank makes it the identity: rank k is detected, k + 1 is not,
    which needs the observed score to tie exactly with its own null entry."""
    d = correlated_noise(np.random.default_rng(seed), (6, 3), 0.5)
    observed = _patterns_by_rank(d)[rank - 1][:, None] * d
    score = max_abs_t(observed[None])[0]
    assert bool(score[0] > sign_flip_critical(observed[None], 0.25)[0]) == detected


def test_regression_D220_a_parent_that_did_not_move_never_fires_at_k_1():
    """D-220: one all-zero parent makes the flip of that parent a twin of the
    identity; at M = 10 and z = 3 (k = 1) two patterns reach T, so the exact
    rule never detects. Rounding decided the twin, firing about half the time."""
    d = correlated_noise(np.random.default_rng(220), (300, 10, 4), 0.5) + 3.0
    d[:, 3, :] = 0.0
    assert not np.any(max_abs_t(d)[0] > sign_flip_critical(d, ALPHA3))


def _rule_by_enumeration(d, alpha):
    """Whether at most k of the 2^(M - 1) patterns reach T, ties counted."""
    m = d.shape[0]
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=m)))
    flipped = signs[:, :, None] * d
    t = np.abs(flipped.mean(1) / (flipped.std(1, ddof=1) / math.sqrt(m))).max(1)
    observed = max_abs_t(d[None])[0][0]
    reached = np.sum(t >= observed * (1.0 - 1e-12)) // 2  # each pattern twice
    return reached <= math.floor(alpha * 2 ** (m - 1))


@given(paired_difference_arrays(min_parents=6, max_parents=8), st.integers(0, 7))
@example(np.concatenate([np.full((1, 5, 3), 2.0) + np.arange(15).reshape(1, 5, 3) / 50,
                         np.zeros((1, 1, 3))], axis=1), 5)  # fmt: skip
def test_sign_flip_counts_every_tie_with_the_observed_score(d, zero):
    d = d.copy()
    d[:, zero % d.shape[1]] = 0.0  # a parent that did not move: ties
    if np.any(d.std(axis=1) == 0.0):
        return
    detected = max_abs_t(d)[0] > sign_flip_critical(d, ALPHA2)
    expected = [_rule_by_enumeration(d[t], ALPHA2) for t in range(d.shape[0])]
    assert detected.tolist() == expected


def test_regression_D222_sign_flip_memory_is_bounded_by_elements_not_rows():
    """D-222: chunks of 2^14 rows held (2^14, B) temporaries: at M = 14 and
    B = 2000, 8192 x 2000 floats (131 MB) each, about six at once."""
    d = np.random.default_rng(222).standard_normal((1, 14, 2000))
    tracemalloc.start()
    sign_flip_critical(d, ALPHA2)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 4 * 8 * vector.SIGN_FLIP_CHUNK_ELEMENTS, peak


@given(paired_difference_arrays(min_parents=6, max_parents=8), st.integers(1, 64))
@example(np.random.default_rng(0).standard_normal((2, 7, 5)), 7)
def test_sign_flip_critical_does_not_depend_on_the_chunk_size(d, elements):
    expected = sign_flip_critical(d, ALPHA2)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vector, "SIGN_FLIP_CHUNK_ELEMENTS", elements)
        np.testing.assert_allclose(sign_flip_critical(d, ALPHA2), expected, rtol=1e-12)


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
    d = correlated_noise(np.random.default_rng(6), (trials, 10, 20), 0.9)
    fired = max_abs_t(d)[0] > sign_flip_critical(d, ALPHA2)
    assert _rate_within(fired.mean(), math.floor(ALPHA2 * 512) / 512, trials)


def _power_difference(d):
    """Sign-flip minus Bonferroni detection rate at z = 3, and its paired s.e."""
    trials, parents, bins = d.shape
    score = max_abs_t(d)[0]
    bonferroni = score > bonferroni_critical(ALPHA3, parents, bins)
    flip = score > sign_flip_critical(d, ALPHA3)
    gain = flip.astype(float) - bonferroni
    return gain.mean(), gain.std(ddof=1) / math.sqrt(trials)


def test_sign_flip_gains_power_when_every_bin_moves_together():
    """M = 16, B = 30, bins correlated at 0.9, one sd in every bin."""
    d = correlated_noise(np.random.default_rng(7), (300, 16, 30), 0.9) + 1.0
    gain, error = _power_difference(d)
    assert gain > 3.0 * error, (gain, error)


def test_the_two_rules_agree_when_one_bin_moves():
    """M = 16, B = 30, bins correlated at 0.2 (the pilot's g(r) differences
    had mean |r| = 0.24), 1.5 sd in bin 7 only: the localized change g(r) is
    likelier to show; Bonferroni detects 72 % of these, as sign-flip does."""
    d = correlated_noise(np.random.default_rng(8), (300, 16, 30), 0.2)
    d[:, :, 7] += 1.5
    gain, error = _power_difference(d)
    assert abs(gain) <= 3.0 * max(error, 1.0 / 300), (gain, error)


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
        (lambda: sign_flip_level(0.05, 1), "parents"),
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


def test_regression_D367_ragged_differences_raise_validation_error():
    """D-367: ragged differences raised NumPy's bare ValueError."""
    with pytest.raises(ValidationError, match="differences must be real numbers"):
        max_abs_t([[[1.0], [2.0]], [[1.0]]])


@given(st.integers(1, 4))
@example(1)
def test_ragged_differences_are_refused_by_both_entry_points(extra):
    ragged = [[[0.5, 0.1]] * 2, [[0.5, 0.1]] * (2 + extra)]
    for call in (lambda: max_abs_t(ragged), lambda: sign_flip_critical(ragged, 0.05)):
        with pytest.raises(ValidationError, match="differences must be real numbers"):
            call()
