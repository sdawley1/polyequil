"""The manifest contract of the WP8 runs (polyequil.artifact_response._manifest).

The driver writes artifacts.json and the analysis reads it; both take its
name, schema, branch names, roles and seed-key rounding from this module.
"""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from polyequil.artifact_response import _manifest, driver, estimate
from polyequil.conventions import ARTIFACT_DEFAULT_AMPLITUDES
from polyequil.errors import ValidationError
from tests.strategies import amplitude_steps


def test_the_contract_constants():
    assert _manifest.MANIFEST == "artifacts.json"
    assert _manifest.MANIFEST_SCHEMA == 1
    assert _manifest.DECIMALS == 4
    assert _manifest.ROLES == ("reference", "control", "level")
    assert (_manifest.REFERENCE, _manifest.CONTROL, _manifest.LEVEL) == _manifest.ROLES
    assert _manifest.ZERO_BRANCHES == ("zero0", "zero1")


def test_operator_names_are_listed_once_and_used_everywhere():
    assert _manifest.OPERATORS == ("align", "stiffen")
    assert tuple(estimate.SCALES) == _manifest.OPERATORS
    assert tuple(ARTIFACT_DEFAULT_AMPLITUDES) == _manifest.OPERATORS
    assert tuple(driver.OPERATOR_CODES) == (_manifest.NONE, *_manifest.OPERATORS)


def test_branch_names_of_the_contract():
    assert _manifest.branch_name("align", 0.025) == "align+0.0250"
    assert _manifest.branch_name("stiffen", 0.4) == "stiffen+0.4000"


@given(st.sampled_from(("align", "stiffen")), amplitude_steps)
def test_branch_name_and_seed_key_round_trip_an_exact_amplitude(operator, step):
    amplitude = step / 10**_manifest.DECIMALS
    name = _manifest.branch_name(operator, amplitude)
    assert name.startswith(operator + "+")
    assert float(name[len(operator) :]) == amplitude
    assert _manifest.amplitude_key(amplitude) == step


@pytest.mark.parametrize(
    ("operator", "amplitude"),
    [("shear", 0.1), ("none", 0.1), ("align", 0.0), ("align", -0.1),
     ("align", float("nan")), ("align", 0.12345)],
)  # fmt: skip
def test_branch_name_refuses_what_is_not_a_level(operator, amplitude):
    with pytest.raises(ValidationError, match=repr(amplitude)[:4] + "|" + operator):
        _manifest.branch_name(operator, amplitude)


@pytest.mark.parametrize("amplitude", [-0.1, float("nan"), float("inf")])
def test_amplitude_key_refuses_what_is_not_an_amplitude(amplitude):
    with pytest.raises(ValidationError, match="amplitude"):
        _manifest.amplitude_key(amplitude)


def test_the_analysis_takes_the_contract_from_here():
    """One definition (standards review S5): the analysis does not restate
    the manifest's name, schema or roles."""
    from polyequil.artifact_response import analysis

    for name in ("MANIFEST", "MANIFEST_SCHEMA", "ROLES"):
        assert getattr(analysis, name) is getattr(_manifest, name), name
    assert analysis.DETECTION_SCHEMA == 1
