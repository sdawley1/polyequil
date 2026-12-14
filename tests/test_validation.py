import dataclasses
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil._validation import (
    check_bin_count,
    check_int,
    check_threads,
    is_int,
    is_real,
    positive_real,
    real_array,
)
from polyequil.artifact_response import analysis as artifact_analysis
from polyequil.artifact_response._manifest import amplitude_key, branch_name
from polyequil.artifact_response.analysis import (
    AnalysedSet,
    check_analysis_options,
    paired_vector_detection,
)
from polyequil.artifact_response.driver import (
    cap_per_step,
    largest_admissible,
    long_bonds,
)
from polyequil.artifact_response.estimate import retained_amplitude
from polyequil.artifacts import align
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.errors import ValidationError
from polyequil.isothermal_compressibility.fluctuation import kappa_T_from_volume
from polyequil.melts import runset
from polyequil.observables import autocorrelation_time, dynamics, pair_correlation
from polyequil.observables.extrapolation import fit_small_k
from polyequil.observables.relaxation import _reference_exponent
from polyequil.orientational_susceptibility.driver import round_strength
from polyequil.power_analysis import analysis, estimate, parents
from polyequil.reciprocal import reciprocal_shells
from polyequil.study.matrix import _numbers
from polyequil.topology import linear_chains
from tests.conftest import write_power_set
from tests.strategies import (
    booleans_of_any_kind,
    finite,
    ints_beyond_floats,
    not_real_numbers,
    numpy_complex,
    numpy_integers,
    numpy_times,
)

# ============================================================
# is_int and is_real
# ============================================================


@given(st.integers(-100, 100), numpy_integers)
def test_is_int_accepts_python_and_numpy_ints_unless_numpy_is_off(n, kind):
    value = kind(abs(n))
    assert is_int(n) and is_int(n, numpy=False)
    assert is_int(value)
    assert not is_int(value, numpy=False)


@given(booleans_of_any_kind | not_real_numbers | finite | numpy_complex)
def test_is_int_refuses_bools_and_every_non_integer(value):
    assert not is_int(value)
    assert not is_int(value, numpy=False)


@given(st.integers(-100, 100) | finite)
def test_is_real_accepts_python_ints_and_floats(value):
    assert is_real(value) and is_real(value, numpy=False)
    assert is_real(np.float32(value)) and not is_real(np.float32(value), numpy=False)


@given(booleans_of_any_kind | not_real_numbers | numpy_complex)
@example(np.complex128(2 + 5j))
def test_is_real_refuses_bools_complex_and_non_numbers(value):
    assert not is_real(value)
    assert not is_real(value, numpy=False)


def test_is_int_and_is_real_on_examples():
    assert [is_int(v) for v in (3, np.int64(3), True, 3.0, "3")] == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert [is_real(v) for v in (3, 2.5, np.float64(2.5), np.True_, 1j)] == [
        True,
        True,
        True,
        False,
        False,
    ]
    # np.float64 subclasses float, so it passes even with numpy=False.
    assert is_real(np.float64(2.5), numpy=False)


# ============================================================
# check_int
# ============================================================


@given(st.integers(-50, 50), st.integers(-5, 5), st.booleans())
def test_check_int_respects_the_bound_and_returns_a_python_int(n, least, numpy):
    value = np.int64(n) if numpy else n
    if n >= least:
        out = check_int(value, "count", least=least)
        assert out == n and type(out) is int
    else:
        with pytest.raises(ValidationError, match=re.escape(f"got {value!r}")):
            check_int(value, "count", least=least)


@given(booleans_of_any_kind | not_real_numbers | finite)
def test_check_int_refuses_non_integers_naming_the_value(value):
    with pytest.raises(ValidationError) as info:
        check_int(value, "nodes", least=0)
    assert str(info.value) == f"nodes must be an integer of at least 0, got {value!r}"


def test_check_int_message_example():
    with pytest.raises(ValidationError) as info:
        check_int(1, "nodes", least=2)
    assert str(info.value) == "nodes must be an integer of at least 2, got 1"


# ============================================================
# positive_real
# ============================================================


@given(finite, st.booleans())
def test_positive_real_accepts_exactly_the_positive_finite_numbers(x, numpy):
    value = np.float32(x) if numpy else x
    if float(value) > 0.0:
        assert positive_real(value, "k_fit") == float(value)
    else:
        with pytest.raises(ValidationError, match="k_fit must be positive"):
            positive_real(value, "k_fit")


@given(booleans_of_any_kind | not_real_numbers | numpy_complex)
@example(math.inf)
@example(math.nan)
@example(10**400)
def test_positive_real_refuses_bad_values_naming_them(value):
    for numpy in (True, False):
        with pytest.raises(ValidationError) as info:
            positive_real(value, "z", numpy=numpy)
        assert str(info.value) == f"z must be positive and finite, got {value!r}"


def test_positive_real_numpy_off_refuses_a_numpy_float32():
    assert positive_real(np.float32(0.5), "z") == 0.5
    with pytest.raises(ValidationError, match="z must be positive and finite"):
        positive_real(np.float32(0.5), "z", numpy=False)


# ============================================================
# real_array
# ============================================================


@given(st.lists(finite, max_size=6))
def test_real_array_round_trips_real_numbers(values):
    array = real_array(values, "x")
    assert array.dtype == np.float64
    np.testing.assert_array_equal(array, np.asarray(values, dtype=np.float64))


@given(
    st.text(max_size=5)
    | st.none()
    | booleans_of_any_kind
    | st.complex_numbers(allow_nan=False, allow_infinity=False)
)
@example([[1.0], [1.0, 2.0]])
@example([True, False])
def test_real_array_refuses_what_is_not_real_numbers(values):
    with pytest.raises(ValidationError) as info:
        real_array(values, "x")
    assert str(info.value) == f"x must be real numbers, got {values!r}"


def test_real_array_finite_refuses_nan_and_inf_only_when_asked():
    assert real_array([1, np.nan], "x").tolist()[0] == 1.0
    for bad in ([1.0, np.nan], [np.inf]):
        with pytest.raises(ValidationError) as info:
            real_array(bad, "x", finite=True)
        assert str(info.value) == "every value of x must be finite"
    assert real_array([2], "x", finite=True).tolist() == [2.0]


# ============================================================
# check_threads and check_bin_count
# ============================================================


@given(st.integers(-5, 5) | booleans_of_any_kind | finite)
def test_check_threads_accepts_only_positive_python_ints(threads):
    if is_int(threads, numpy=False) and threads >= 1:
        check_threads(threads)
    else:
        with pytest.raises(ValidationError) as info:
            check_threads(threads)
        assert str(info.value) == f"threads must be a positive int, got {threads!r}"


@given(st.integers(-5, 5), st.booleans())
def test_check_bin_count_accepts_positive_ints_of_either_kind(n, numpy):
    value = np.int32(n) if numpy else n
    if n >= 1:
        check_bin_count(value)
    else:
        with pytest.raises(ValidationError, match=f"n_bins must be >= 1, got {n}"):
            check_bin_count(value)


@given(booleans_of_any_kind | finite)
def test_check_bin_count_refuses_bools_and_floats_naming_the_value(value):
    with pytest.raises(ValidationError) as info:
        check_bin_count(value, "bins")
    assert str(info.value) == f"bins must be an int, got {value!r}"


# ============================================================
# Defects fixed by the shared checks
# ============================================================

SAMPLES = np.arange(64.0).reshape(32, 2) % 5.0
NOISE = np.random.default_rng(5).normal(size=(256, 4))
ROD = ChainConfiguration(
    Box(lo=np.zeros(3), lengths=np.full(3, 4.0)),
    np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 2.0]]),
    np.zeros((2, 3), dtype=np.int32),
    linear_chains([2]),
    step=0,
    time=0.0,
)
BRANCHES = np.random.default_rng(3).normal(size=(1, 4, 3))
SHELLS = ([0.5, 1.0, 1.5], [1.0, 1.1, 1.2], [6, 12, 8])


def _scalar_entry_points(value):
    """Call each public function whose scalar check was a copy, with ``value``.

    The D-365 and D-366 sites: power analysis, parents, autocorrelation
    (spacing, window, and an AutocorrelationTime's spacing), the S0 fit's
    k_fit, the artifact options (k_fit, z, g(r) r_max), the vector z and
    the artifact driver's amplitude.
    """
    tau = autocorrelation_time(NOISE, allow_unresolved=True)
    windows = [(0.1, 0.2)]
    return [
        lambda: parents.check_parent_window((value, 20000.0)),
        lambda: estimate.window_variance(1.0, value, 2.0),
        lambda: analysis.production_grid(production=value),
        lambda: autocorrelation_time(SAMPLES, spacing=value),
        lambda: autocorrelation_time(SAMPLES, window=value),
        lambda: dataclasses.replace(tau, spacing=value),
        lambda: fit_small_k(*SHELLS, k_fit=value),
        lambda: check_analysis_options(windows, value, 2, 3.0),
        lambda: check_analysis_options(windows, 1.5, 2, value),
        lambda: check_analysis_options(windows, 1.5, 2, 3.0, g_r=(value, 10)),
        lambda: paired_vector_detection(
            BRANCHES[None] + 1.0, BRANCHES, BRANCHES + 0.5, [0.1], z=value
        ),
        lambda: largest_admissible(ROD, "align", value),
    ]


def test_regression_D365_complex_numpy_scalars_are_not_real_numbers():
    """D-365: np.complex128(2+5j) passed the np.number checks.

    The imaginary part was dropped silently (parents, estimate, analysis) or
    a bare TypeError came from a comparison (autocorrelation).
    """
    for call in _scalar_entry_points(np.complex128(2 + 5j)):
        with pytest.raises(ValidationError, match=re.escape("(2+5j)")):
            call()


@given(numpy_complex)
@example(np.complex128(2 + 5j))
@example(np.complex128(4000 + 0j))
def test_no_complex_numpy_scalar_passes_a_real_number_check(value):
    for call in _scalar_entry_points(value):
        with pytest.raises(ValidationError):
            call()


def test_regression_D366_an_int_beyond_the_float_range_is_not_finite():
    """D-366: 10**400 raised a bare OverflowError or TypeError, not ValidationError."""
    for call in _scalar_entry_points(10**400):
        with pytest.raises(ValidationError, match="finite"):
            call()


@given(st.integers(2**1024, 2**1100))
@example(10**400)
def test_every_int_beyond_the_float_range_is_refused_as_not_finite(value):
    for call in _scalar_entry_points(value):
        with pytest.raises(ValidationError, match="finite"):
            call()


# ============================================================
# Defects fixed by the follow-up of the shared checks
# ============================================================

ANALYSED = {
    "times": (0.0, 1.0, 2.0),
    "timestep": 0.01,
    "chain_length": 6,
    "segment_bonds": 1,
    "box_lengths": (6.0, 6.0, 6.0),
}
PRODUCTION = {
    "replica": Path("rep000"),
    "number": 0,
    "directory": Path("rep000"),
    "model": "kg",
    "temperature": 1.0,
    "timestep": 0.01,
    "damping": 1.0,
    "stage": None,
}
VOLUME = 1000.0 + np.tile([-5.0, 5.0], 50)
# Two beads half a sigma apart: no bond is near any max_bond tested here.
PAIR = ChainConfiguration(
    Box(lo=np.zeros(3), lengths=np.full(3, 4.0)),
    np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.5]]),
    np.zeros((2, 3), dtype=np.int32),
    linear_chains([2]),
    step=0,
    time=0.0,
)


def _overflow_entry_points(value):
    """Call each D-370 site that #76 left open with ``value``.

    Level names and seed keys, the analysed set's align_stretch and a
    branch's amplitude, the kappa_T temperature, a production's temperature
    and a force field's ktheta, MSD lags, g(r)'s r_max, k_max, a chi field
    strength, a study cell's numbers and the expected scaling exponent.
    """
    production = runset.Production(**PRODUCTION)
    return [
        lambda: branch_name("align", value),
        lambda: amplitude_key(value),
        lambda: AnalysedSet(**ANALYSED, align_stretch=value),
        lambda: artifact_analysis._amplitude({"name": "b", "amplitude": value}),
        lambda: kappa_T_from_volume(VOLUME, value),
        lambda: runset.Production(**{**PRODUCTION, "temperature": value}),
        lambda: runset.forcefield_variables(production, value),
        lambda: dynamics._checked_lags([1.0, value]),
        lambda: pair_correlation(ROD, r_max=value, n_bins=4),
        lambda: reciprocal_shells(ROD.box, value, include_zero=False),
        lambda: round_strength(value),
        lambda: _numbers({"kappa": [1.0, value]}, "kappa", "cell 1"),
        lambda: _reference_exponent(value, np.array([4, 8]), np.ones(2)),
    ]


def test_regression_D370_every_site_refuses_an_int_beyond_the_float_range():
    """D-370: 10**400 raised a bare OverflowError or TypeError at 11 more sites."""
    for value in (10**400, -(10**400)):
        for call in _overflow_entry_points(value):
            with pytest.raises(ValidationError) as info:
                call()
            assert str(value) in str(info.value)


@given(ints_beyond_floats)
@example(10**400)
@example(-(10**400))
def test_no_int_beyond_the_float_range_gets_past_a_finite_check(value):
    for call in _overflow_entry_points(value):
        with pytest.raises(ValidationError):
            call()


def _duration_entry_points(value):
    """Call the checks that take NumPy integers with ``value``.

    The shared checks, and the three public sites that went from refusing a
    timedelta to accepting it in #76: g(r)'s r_max in the artifact options,
    the autocorrelation window and the vector detection's z.
    """
    return [
        lambda: check_int(value, "count", least=0),
        lambda: positive_real(value, "z"),
        lambda: check_bin_count(value),
        lambda: check_analysis_options([(0.1, 0.2)], 1.5, 2, 3.0, g_r=(value, 10)),
        lambda: autocorrelation_time(SAMPLES, window=value),
        lambda: paired_vector_detection(
            BRANCHES[None] + 1.0, BRANCHES, BRANCHES + 0.5, [0.1], z=value
        ),
    ]


def test_regression_D371_a_timedelta_is_not_a_number():
    """D-371: np.timedelta64 subclasses np.signedinteger, so it passed as an int."""
    value = np.timedelta64(5, "s")
    assert not is_int(value) and not is_real(value)
    for call in _duration_entry_points(value):
        with pytest.raises(ValidationError, match=re.escape(repr(value))):
            call()


@given(numpy_times)
@example(np.timedelta64(5, "s"))
@example(np.datetime64("2020-01-01"))
def test_no_numpy_duration_or_date_is_a_number(value):
    for numpy in (True, False):
        assert not is_int(value, numpy=numpy)
        assert not is_real(value, numpy=numpy)
    for call in _duration_entry_points(value):
        with pytest.raises(ValidationError):
            call()


def _bool_entry_points(value):
    """Call each D-372 site that a bool reaches, with its own message.

    align's max_bond, retained_amplitude's amplitude, cap_per_step's speed
    and dt, long_bonds' bound, and the power of the power analysis, which
    no bool reached (True is 1, outside the open interval); the manifest's
    first time is in the regression test, and the parents' timestep in
    tests/test_power_analysis_parents.py.
    """
    windows, replicas = [(1.0, 10.0)], [8]
    return [
        (lambda: align(PAIR, 0.01, max_bond=value), "max_bond must be a positive"),
        (
            lambda: retained_amplitude(
                [0.2, 0.2], [0.0, 0.0], "stiffen", "angle", value
            ),
            "amplitude must be a positive number",
        ),
        (lambda: cap_per_step(value, 0.005), "speed must be positive and finite"),
        (lambda: cap_per_step(2.0, value), "dt must be positive and finite"),
        (lambda: long_bonds({}, value), "bound must be positive and finite"),
        (
            lambda: analysis.check_options(
                windows=windows, replicas=replicas, power=value
            ),
            "power must be in",
        ),
    ]


def test_regression_D372_a_bool_is_not_a_real_number(tmp_path):
    """D-372: isinstance(True, int | float) held, so True passed as 1."""
    for call, message in _bool_entry_points(True):
        with pytest.raises(ValidationError, match=re.escape(message) + ".*True"):
            call()
    written = write_power_set(tmp_path / "set")
    path = written["out"] / "power_analysis.json"
    manifest = json.loads(path.read_text())
    manifest["frames"]["first"] = True
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValidationError, match="frames needs a count >= 2 and a first"):
        analysis.analyse(tmp_path / "set", windows=[(1.0, 10.0)], replicas=[4])


@given(booleans_of_any_kind)
@example(True)
def test_no_bool_passes_a_real_number_check(value):
    for call, message in _bool_entry_points(value):
        with pytest.raises(ValidationError, match=re.escape(message)):
            call()


def test_regression_D374_max_bond_and_the_speed_cap_beyond_the_float_range():
    """D-374: 10**400 raised OverflowError in align's max_bond and cap_per_step.

    A max_bond beyond the float range is infinite, which align accepts as
    no limit; cap_per_step refuses a speed or dt that is not finite.
    """
    np.testing.assert_array_equal(
        align(PAIR, 0.01, max_bond=10**400).positions,
        align(PAIR, 0.01, max_bond=math.inf).positions,
    )
    for speed, dt, name in ((10**400, 0.005, "speed"), (2.0, 10**400, "dt")):
        with pytest.raises(ValidationError, match=f"{name} must be positive and fin"):
            cap_per_step(speed, dt)


@given(ints_beyond_floats)
@example(10**400)
@example(-(10**400))
def test_max_bond_and_speed_cap_take_an_int_beyond_floats_as_infinite(value):
    if value > 0:
        np.testing.assert_array_equal(
            align(PAIR, 0.01, max_bond=value).positions,
            align(PAIR, 0.01, max_bond=math.inf).positions,
        )
    else:
        with pytest.raises(ValidationError, match="max_bond must be a positive"):
            align(PAIR, 0.01, max_bond=value)
    for args in ((value, 0.005), (2.0, value)):
        with pytest.raises(ValidationError, match="must be positive and finite"):
            cap_per_step(*args)


def test_regression_D376_an_int_beyond_int64_is_still_a_finite_number():
    """D-376: np.isfinite(2**70) raised TypeError; 2**70 is a finite float."""
    assert dynamics._checked_lags([1.0, 2**70]) == [1.0, float(2**70)]
    with pytest.raises(ValidationError, match="exceeds half the shortest box edge"):
        pair_correlation(ROD, r_max=2**70, n_bins=4)
    with pytest.raises(ValidationError, match="k_max"):
        reciprocal_shells(ROD.box, 2**70, include_zero=False)


@given(st.integers(2**63, 2**1023))
@example(2**70)
def test_ints_beyond_int64_within_floats_pass_the_finite_checks(value):
    assert dynamics._checked_lags([value]) == [float(value)]
    with pytest.raises(ValidationError, match="exceeds half"):
        pair_correlation(ROD, r_max=value, n_bins=4)
    with pytest.raises(ValidationError, match="k_max"):
        reciprocal_shells(ROD.box, value, include_zero=False)
