import dataclasses
import pickle

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.errors import ValidationError
from polyequil.results import (
    ObservableResult,
    PointSet,
    SeparableAxes,
    results_compatible,
)
from tests.observable_fixtures import axes
from tests.strategies import changed, changed_coordinates, observable_results


def test_values_and_coordinates_are_frozen_copies():
    values = np.arange(3)
    result = ObservableResult(values, axes(n=[1.0, 2.0, 3.0]))
    values[0] = 7
    assert result.values.dtype == np.float64
    assert result.values[0] == 0.0
    assert not result.values.flags.writeable
    assert not result.coordinates.axes[0][1].flags.writeable


def test_result_survives_a_process_boundary_frozen():
    result = ObservableResult(np.ones(2), axes(n=[0.0, 1.0]), convention={"u": "sigma"})
    copy = pickle.loads(pickle.dumps(result, protocol=pickle.DEFAULT_PROTOCOL))
    assert not copy.values.flags.writeable
    assert results_compatible(result, copy) is None


@pytest.mark.parametrize(
    ("other", "fragment"),
    [
        (ObservableResult(np.ones(3), axes(n=[0.0, 1.0, 2.0])), "shape"),
        (ObservableResult(np.ones(2) + 0j, axes(n=[0.0, 1.0])), "dtype"),
        (
            ObservableResult(np.ones(2), axes(n=[0.0, 2.0])),
            "values differ",
        ),
        (ObservableResult(np.ones(2), axes(m=[0.0, 1.0])), "name"),
        (
            ObservableResult(np.ones(2), axes(n=[0.0, 1.0]), convention={"u": 1}),
            "convention",
        ),
        (ObservableResult(np.ones(2), PointSet(np.zeros((2, 1)), ("x",))), "kind"),
    ],
)
def test_incompatibility_reasons(other, fragment):
    reference = ObservableResult(np.ones(2), axes(n=[0.0, 1.0]))
    reason = results_compatible(reference, other)
    assert reason is not None and fragment in reason


def test_auxiliary_and_provenance_never_affect_compatibility():
    a = ObservableResult(np.ones(1), axes(n=[0.0]), auxiliary={"k": 1})
    b = ObservableResult(np.ones(1), axes(n=[0.0]), provenance={"p": 2})
    assert results_compatible(a, b) is None


def test_invalid_coordinates_are_rejected():
    with pytest.raises(ValidationError):
        ObservableResult(np.ones(2), axes(n=[0.0, 1.0, 2.0]))
    with pytest.raises(ValidationError, match="strictly increase"):
        SeparableAxes(axes(n=[0.5, 1.5]).axes, (("n", np.array([0.0, 2.0, 1.0])),))
    with pytest.raises(ValidationError, match="numeric"):
        ObservableResult(np.array(["a"]))


# ----- equality (D-069) -----


def perturbed(result, field):
    """Return ``result`` with exactly one field changed."""
    if field == "values":
        change = changed(result.values)
    elif field == "coordinates":
        change = changed_coordinates(result.coordinates)
    elif field == "auxiliary":
        change = {"counts": changed(result.auxiliary["counts"])}
    else:
        change = {**getattr(result, field), "extra key": 1}
    return dataclasses.replace(result, **{field: change})


def test_regression_D069_equal_coordinates_and_results_compare_equal():
    """D-069: == on two equal SeparableAxes raised "truth value ... ambiguous"."""
    a = SeparableAxes((("k", np.arange(2.0)),))
    b = SeparableAxes((("k", np.arange(2.0)),))
    assert a == b
    assert (a != b) is False
    assert a != SeparableAxes((("k", np.arange(1.0, 3.0)),))
    assert a != SeparableAxes((("k", np.arange(2.0)),), (("k", np.arange(3.0)),))
    assert a != PointSet(np.zeros((2, 1)), ("k",))
    assert ObservableResult(np.ones(2), a) == ObservableResult(np.ones(2), b)
    points = PointSet(np.zeros((2, 1)), ("x",))
    assert points == PointSet(np.zeros((2, 1)), ("x",))
    assert points != PointSet(np.zeros((2, 1)), ("x",), name="k")
    assert points != PointSet(np.zeros((2, 1)), ("y",))


def test_result_equality_matches_nan_to_nan_and_refuses_hashing():
    n = axes(n=[0.0, 1.0])
    a = ObservableResult(np.array([np.nan, 1.0]), n, convention={"u": np.nan})
    assert a == ObservableResult(np.array([np.nan, 1.0]), n, convention={"u": np.nan})
    assert a != ObservableResult(np.array([1.0, np.nan]), n, convention={"u": np.nan})
    assert ObservableResult(1.0) != ObservableResult(1.0 + 0j)
    # complex NaN matches component-wise (review P1), as in metadata
    nan_1, nan_2 = complex(np.nan, 1.0), complex(np.nan, 2.0)
    assert ObservableResult([nan_1, 2], n) == ObservableResult([nan_1, 2], n)
    assert ObservableResult([nan_1, 2], n) != ObservableResult([nan_2, 2], n)
    assert ObservableResult([nan_1, 2], n) != ObservableResult(
        [complex(1, np.nan), 2], n
    )
    assert a.__eq__(1) is NotImplemented and a != 1
    for unhashable in (a, a.coordinates, PointSet(np.zeros((1, 1)), ("x",))):
        with pytest.raises(TypeError, match="unhashable"):
            hash(unhashable)


@given(
    observable_results(),
    st.sampled_from(["values", "coordinates", "convention", "auxiliary", "provenance"]),
)
@example(
    ObservableResult(np.arange(2.0), SeparableAxes((("k", np.arange(2.0)),))),
    "coordinates",
)  # D-069 repro
def test_result_equality_is_an_equivalence_that_sees_every_field(result, field):
    copy = pickle.loads(pickle.dumps(result))
    assert copy is not result and copy.coordinates is not result.coordinates
    assert result == result and result == copy and copy == result
    assert result.coordinates == copy.coordinates
    other = perturbed(result, field)
    assert result != other and other != result
