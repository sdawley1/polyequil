"""The C++ kernel of the aligning field, called from Python through ctypes.

The kernel (``fix_orient_field/orient_kernel.cpp``) is the arithmetic of
``fix orient/field`` without LAMMPS. A module fixture compiles it once with
the system C++ compiler; the tests skip, saying so, only when there is none.
"""

import ctypes
import shutil
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil.errors import PolyequilError, ValidationError
from polyequil.orientational_susceptibility import native
from polyequil.orientational_susceptibility.field import (
    TENSOR_COLUMNS,
    TENSOR_ROWS,
    field_forces,
)
from polyequil.orientational_susceptibility.native import (
    KERNEL_SOURCE,
    OrientKernel,
    build_kernel,
    default_compiler,
    load_kernel,
)
from tests.strategies import directions, segment_spans

strengths = st.floats(-5.0, 5.0, allow_nan=False, allow_subnormal=False)


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    """The kernel built from the package's source, or a skip without a compiler."""
    if default_compiler() is None:
        pytest.skip("no C++ compiler: set CXX or put c++, clang++ or g++ on PATH")
    return load_kernel(build_kernel(tmp_path_factory.mktemp("kernel")))


def field_from_kernel(kernel, spans, direction, strength):
    """Forces, energy and order tensor of separate segments, as field_forces gives."""
    force, energy, products = kernel.segment_forces(spans, direction, strength)
    count = spans.shape[0]
    forces = np.empty((2 * count, 3))
    forces[0::2], forces[1::2] = -force, force
    tensor = np.empty((3, 3))
    tensor[TENSOR_ROWS, TENSOR_COLUMNS] = products.mean(axis=0)
    tensor[TENSOR_COLUMNS, TENSOR_ROWS] = products.mean(axis=0)
    return forces, float(energy.sum()), tensor - np.eye(3) / 3.0


# ============================================================
# AGAINST THE PYTHON FIELD
# ============================================================


@settings(deadline=None)
@given(segment_spans(), directions(), strengths)
@example(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 2.0]]), np.array([0.0, 0.0, 1.0]), 0.2)
def test_kernel_matches_the_python_field(kernel, spans, direction, strength):
    """WP7 acceptance: the C++ arithmetic equals field.field_forces to round-off."""
    count = spans.shape[0]
    positions = np.zeros((2 * count, 3))
    positions[0::2] = np.arange(count)[:, None] * 25.0
    positions[1::2] = positions[0::2] + spans
    box = [25.0 * count + 50.0] * 3  # no segment crosses half the box
    first, last = np.arange(0, 2 * count, 2), np.arange(1, 2 * count, 2)
    expected = field_forces(
        positions, first, last, box, strength=strength, direction=direction
    )
    got = field_from_kernel(kernel, spans, direction, strength)
    scale = 3.0 * abs(strength) / np.linalg.norm(spans, axis=1).min()
    np.testing.assert_allclose(got[0], expected[0], rtol=1e-12, atol=1e-12 * scale)
    assert got[1] == pytest.approx(expected[1], rel=1e-12, abs=1e-12 * abs(strength))
    np.testing.assert_allclose(got[2], expected[2], rtol=1e-12, atol=1e-13)


# ============================================================
# EXACT REFERENCES
# ============================================================


def test_segment_along_the_field_has_no_force_and_energy_minus_h(kernel):
    force, energy, products = kernel.segment_forces(
        np.array([[0.0, 0.0, 2.0]]), [0.0, 0.0, 3.0], 0.7
    )
    assert force.tolist() == [[0.0, 0.0, 0.0]]
    assert energy.tolist() == [-0.7]
    assert products.tolist() == [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]


def test_segment_perpendicular_to_the_field_has_no_force_and_energy_plus_half_h(
    kernel,
):
    force, energy, _ = kernel.segment_forces(
        np.array([[0.0, 1.5, 0.0]]), [1.0, 0.0, 0.0], 0.7
    )
    assert force.tolist() == [[0.0, 0.0, 0.0]]
    assert energy.tolist() == [0.35]


def test_segment_at_45_degrees_feels_the_largest_torque(kernel):
    """At c = 1/sqrt(2) the force is 3 h c sin(theta) / r = 3 h / (2 r), toward n."""
    force, energy, _ = kernel.segment_forces(
        np.array([[2.0, 0.0, 2.0]]), [0.0, 0.0, 1.0], 0.4
    )
    r = np.sqrt(8.0)
    direction = np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0)
    np.testing.assert_allclose(force[0], 1.5 * 0.4 / r * direction, rtol=1e-14)
    assert energy[0] == pytest.approx(-0.4 * 0.25, rel=1e-14)


# ============================================================
# PROPERTIES
# ============================================================


@settings(deadline=None)
@given(segment_spans(max_segments=1), directions(), strengths)
def test_force_is_minus_the_gradient_of_the_energy(kernel, spans, direction, strength):
    """Central differences of U in the last bead's position give minus the force."""
    force, _, _ = kernel.segment_forces(spans, direction, strength)
    step = 1e-6 * np.linalg.norm(spans)
    gradient = np.empty(3)
    for k in range(3):
        shift = np.zeros((1, 3))
        shift[0, k] = step
        up = kernel.segment_forces(spans + shift, direction, strength)[1][0]
        down = kernel.segment_forces(spans - shift, direction, strength)[1][0]
        gradient[k] = (up - down) / (2.0 * step)
    scale = 3.0 * abs(strength) / np.linalg.norm(spans)
    np.testing.assert_allclose(-gradient, force[0], rtol=1e-5, atol=1e-6 * scale)


@settings(deadline=None)
@given(segment_spans(), directions(), strengths)
def test_force_is_perpendicular_and_energy_and_order_are_bounded(
    kernel, spans, direction, strength
):
    force, energy, products = kernel.segment_forces(spans, direction, strength)
    r = np.linalg.norm(spans, axis=1)
    along = np.einsum("sk,sk->s", force, spans) / r
    scale = 3.0 * abs(strength) / r
    np.testing.assert_array_less(np.abs(along), 1e-12 * scale + 1e-300)
    p2 = -energy / strength if strength else np.full(energy.shape, 0.25)
    assert np.all((p2 >= -0.5 - 1e-12) & (p2 <= 1.0 + 1e-12))
    np.testing.assert_allclose(products[:, :3].sum(axis=1), 1.0, rtol=1e-14)


@settings(deadline=None)
@given(segment_spans(), directions(), strengths, st.floats(0.1, 10.0))
def test_kernel_is_invariant_under_scaling_of_the_direction(
    kernel, spans, direction, strength, factor
):
    """Only the axis of the field matters, not the length of ``direction``."""
    a = kernel.segment_forces(spans, direction, strength)
    b = kernel.segment_forces(spans, factor * direction, strength)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-13, atol=1e-13 * (1 + abs(strength)))


# ============================================================
# ERROR CONTRACT
# ============================================================


@pytest.mark.parametrize(
    "spans",
    [np.zeros(3), np.zeros((2, 2)), np.zeros((0, 3)), np.array([[1.0, np.nan, 0.0]])],
)
def test_bad_spans_are_refused_before_reaching_c(kernel, spans):
    with pytest.raises(ValidationError, match="spans"):
        kernel.segment_forces(spans, [0.0, 0.0, 1.0], 1.0)


def test_zero_length_segment_is_refused_by_the_kernel(kernel):
    spans = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    with pytest.raises(ValidationError, match="segment 1 has zero length"):
        kernel.segment_forces(spans, [0.0, 0.0, 1.0], 1.0)


@pytest.mark.parametrize("direction", [[0.0, 0.0, 0.0], [1.0, 0.0], [np.inf, 0, 0]])
def test_bad_direction_is_refused(kernel, direction):
    with pytest.raises(ValidationError, match="direction"):
        kernel.segment_forces(np.ones((1, 3)), direction, 1.0)


@pytest.mark.parametrize("strength", [np.nan, np.inf, "0.5", None])
def test_bad_strength_is_refused(kernel, strength):
    with pytest.raises(ValidationError, match="strength"):
        kernel.segment_forces(np.ones((1, 3)), [0.0, 0.0, 1.0], strength)


def test_loading_a_missing_library_raises(tmp_path):
    with pytest.raises(ValidationError, match="no such file"):
        load_kernel(tmp_path / "nothing.so")


def test_loading_a_file_that_is_not_a_library_raises(tmp_path):
    path = tmp_path / "text.so"
    path.write_text("not a shared object")
    with pytest.raises(PolyequilError, match="cannot load"):
        load_kernel(path)


def test_loading_a_library_without_the_kernel_raises(monkeypatch, tmp_path):
    path = tmp_path / "other.so"
    path.write_bytes(b"")
    monkeypatch.setattr(native.ctypes, "CDLL", lambda _: object())
    with pytest.raises(PolyequilError, match="orient_segments"):
        load_kernel(path)


def test_kernel_wraps_only_a_loaded_library():
    with pytest.raises(ValidationError, match="CDLL"):
        OrientKernel(None, Path("x.so"))


# ============================================================
# BUILDING
# ============================================================


def test_default_compiler_prefers_cxx_and_is_none_without_one(monkeypatch):
    monkeypatch.setenv("CXX", "my-c++")
    assert default_compiler() == "my-c++"
    monkeypatch.delenv("CXX")
    monkeypatch.setenv("PATH", "")
    assert default_compiler() is None


def test_build_without_a_compiler_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(PolyequilError, match="no C\\+\\+ compiler"):
        build_kernel(tmp_path)


def test_build_with_a_missing_compiler_names_it(tmp_path):
    with pytest.raises(PolyequilError, match="no-such-compiler-x"):
        build_kernel(tmp_path, compiler="no-such-compiler-x")


@pytest.mark.skipif(shutil.which("false") is None, reason="no `false` command")
def test_build_with_a_failing_compiler_names_the_command(tmp_path):
    with pytest.raises(
        PolyequilError, match=r"orient_kernel\.cpp failed with exit status 1"
    ):
        build_kernel(tmp_path, compiler="false")


def test_build_into_a_file_raises(tmp_path):
    path = tmp_path / "file"
    path.write_text("")
    with pytest.raises(ValidationError, match="not a directory"):
        build_kernel(path)


def test_built_library_exports_the_c_abi(kernel, tmp_path):
    """Both C functions are there, and the source ships next to the C++ fix."""
    library = ctypes.CDLL(str(kernel.path))
    assert hasattr(library, "orient_segment")
    assert hasattr(library, "orient_segments")
    assert KERNEL_SOURCE.name == "orient_kernel.cpp"
    assert KERNEL_SOURCE.parent.name == "fix_orient_field"
    assert isinstance(kernel.path, Path)
