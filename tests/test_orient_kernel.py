"""The C++ kernel of the aligning field, called from Python through ctypes.

The kernel (``fix_orient_field/orient_kernel.cpp``) is the arithmetic of
``fix orient/field`` without LAMMPS. A module fixture compiles it once with
the system C++ compiler; the tests skip, saying so, only when there is none,
and fail instead under ``POLYEQUIL_REQUIRE_CXX=1`` (set in CI).
"""

import ctypes
import shutil
import subprocess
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
from tests.conftest import NO_CXX, REQUIRE_CXX, need_cxx
from tests.strategies import directions, segment_spans

strengths = st.floats(-5.0, 5.0, allow_nan=False, allow_subnormal=False)


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    """The kernel built from the package's source, or a skip without a compiler."""
    need_cxx()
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


@pytest.mark.parametrize(
    "strength", [np.nan, np.inf, "0.5", None, True, np.bool_(True), np.ones(1)]
)
def test_bad_strength_is_refused(kernel, strength):
    with pytest.raises(ValidationError, match="strength"):
        kernel.segment_forces(np.ones((1, 3)), [0.0, 0.0, 1.0], strength)


@pytest.mark.parametrize("strength", [np.int64(2), np.float32(2.0), 2, np.float64(2.0)])
def test_numpy_and_python_real_strengths_are_accepted(kernel, strength):
    _, energy, _ = kernel.segment_forces([[0.0, 0.0, 1.0]], [0.0, 0.0, 1.0], strength)
    assert energy.tolist() == [-2.0]


def test_regression_D272_an_overflowing_span_is_refused(kernel):
    """D-272: |span| = inf gave zero force, energy h/2 and u u = 0, silently."""
    for span in ([1e200, 0.0, 1e200], [1e155, 1e155, 1e155]):
        with pytest.raises(ValidationError, match=r"spans: segment 0 .* overflows"):
            kernel.segment_forces([span], [0.0, 0.0, 1.0], 1.0)


@settings(deadline=None)
@given(segment_spans(), st.floats(1e154, 1e300), st.integers(0, 19))
@example(np.array([[1.0, 0.0, 1.0]]), 1e200, 0)
def test_spans_too_long_to_square_are_refused_and_named(kernel, spans, size, which):
    """Every span whose length overflows is refused, never computed."""
    which = which % spans.shape[0]
    spans = spans.copy()
    spans[which] = [size, size, size]
    with pytest.raises(ValidationError, match=f"segment {which} "):
        kernel.segment_forces(spans, [1.0, 0.0, 0.0], 0.5)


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


def test_built_library_exports_the_prefixed_c_abi_only(kernel):
    """polyequil_ names: a plugin loaded RTLD_GLOBAL must not interpose others."""
    library = ctypes.CDLL(str(kernel.path))
    assert hasattr(library, "polyequil_orient_segment")
    assert hasattr(library, "polyequil_orient_segments")
    assert not hasattr(library, "orient_segments")


def copy_kernel_source(directory):
    """The kernel source and header copied into ``directory``; the source path."""
    directory.mkdir()
    for name in ("orient_kernel.cpp", "orient_kernel.h"):
        shutil.copy(KERNEL_SOURCE.with_name(name), directory / name)
    return directory / "orient_kernel.cpp"


FORCE_LINE = "const double pre = 3.0 * strength * c / r;"


def test_regression_D271_a_changed_source_loads_new_code_in_the_same_process(
    monkeypatch, tmp_path
):
    """D-271: a rebuild at the same path gave back the library dlopen had loaded."""
    need_cxx()
    source = copy_kernel_source(tmp_path / "src")
    monkeypatch.setattr(native, "KERNEL_SOURCE", source)
    segment = ([[2.0, 0.0, 2.0]], [0.0, 0.0, 1.0], 0.4)
    before = load_kernel(build_kernel(tmp_path / "build")).segment_forces(*segment)[0]
    text = source.read_text()
    assert FORCE_LINE in text
    source.write_text(text.replace(FORCE_LINE, FORCE_LINE.replace("3.0", "-3.0")))
    after = load_kernel(build_kernel(tmp_path / "build")).segment_forces(*segment)[0]
    np.testing.assert_array_equal(after, -before)


@settings(max_examples=3, deadline=None)
@given(st.sampled_from([-3.0, 1.5, 6.0, 0.75]))
@example(-3.0)
def test_the_loaded_kernel_always_runs_the_current_source(tmp_path_factory, factor):
    """Build, change the force prefactor, build into the same directory, load."""
    need_cxx()
    root = tmp_path_factory.mktemp("rebuild")
    source = copy_kernel_source(root / "src")
    segment = ([[2.0, 0.0, 2.0]], [0.0, 0.0, 1.0], 0.4)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(native, "KERNEL_SOURCE", source)
        first = load_kernel(build_kernel(root / "build")).segment_forces(*segment)[0]
        changed = FORCE_LINE.replace("3.0", repr(factor))
        source.write_text(source.read_text().replace(FORCE_LINE, changed))
        then = load_kernel(build_kernel(root / "build")).segment_forces(*segment)[0]
    np.testing.assert_allclose(then, first * factor / 3.0, rtol=1e-15)


def test_a_built_kernel_is_reused_without_compiling(monkeypatch, tmp_path):
    need_cxx()
    path = build_kernel(tmp_path)

    def no_compiler(*args, **kwargs):
        raise AssertionError("compiled again")

    monkeypatch.setattr(native.subprocess, "run", no_compiler)
    assert build_kernel(tmp_path) == path
    assert [p.name for p in tmp_path.iterdir()] == [path.name]  # no temporary left


def test_compiler_command_with_arguments_is_split(tmp_path):
    """$CXX may hold a launcher and flags, e.g. "ccache g++" or "c++ -O1"."""
    need_cxx()
    compiler = default_compiler()
    path = build_kernel(tmp_path, compiler=f"{compiler} -O1")
    assert load_kernel(path).segment_forces([[0.0, 1.0, 0.0]], [1, 0, 0], 1.0)[1] == 0.5


def test_a_compiler_that_hangs_is_stopped(monkeypatch, tmp_path):
    def hang(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(native.subprocess, "run", hang)
    with pytest.raises(PolyequilError, match="did not finish within"):
        build_kernel(tmp_path, compiler="c++")
    assert list(tmp_path.iterdir()) == []


def test_an_empty_compiler_command_is_refused(tmp_path):
    with pytest.raises(PolyequilError, match="compiler command is empty"):
        build_kernel(tmp_path, compiler="  ")


# ============================================================
# THE COMPILER POLICY OF THE TEST SUITE
# ============================================================


def test_regression_D273_no_compiler_skips_and_ci_fails(monkeypatch):
    """D-273: without a compiler the doctests failed and the tests skipped."""
    monkeypatch.setattr(native, "default_compiler", lambda: None)
    monkeypatch.delenv(REQUIRE_CXX, raising=False)
    with pytest.raises(pytest.skip.Exception, match="no C\\+\\+ compiler"):
        need_cxx()
    monkeypatch.setenv(REQUIRE_CXX, "1")
    with pytest.raises(pytest.fail.Exception, match=REQUIRE_CXX):
        need_cxx()


def test_the_kernel_doctests_follow_the_same_policy(request):
    """The native doctests carry the skip exactly when the tests would skip."""
    doctests = [
        item
        for item in request.session.items
        if item.path.name == "native.py" and type(item).__name__ == "DoctestItem"
    ]
    for item in doctests:
        skips = [
            m for m in item.iter_markers("skip") if m.kwargs.get("reason") == NO_CXX
        ]
        assert bool(skips) == (default_compiler() is None)
