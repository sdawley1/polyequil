import functools
import importlib
import itertools
import math
import os
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import polyequil.observables.structure as structure_module
import polyequil.reciprocal as reciprocal_module
from polyequil.backends import BACKENDS, array_namespace, to_numpy
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import GPU_ATOL_PER_TERM, GPU_TOLERANCE
from polyequil.ensemble import TrajectoryEnsemble, _validated_call
from polyequil.errors import (
    BackendUnavailableError,
    EnsembleError,
    PolyequilError,
    ValidationError,
)
from polyequil.execution import ExecutionPolicy
from polyequil.observables.chain import radius_of_gyration
from polyequil.observables.structure import (
    order_tensor,
    orientational_structure_factor,
    q_components,
    segments,
    structure_factor,
)
from polyequil.observables.window import window_mean
from polyequil.reciprocal import collective_amplitudes, reciprocal_shells, shell_mean
from polyequil.topology import linear_chains
from tests.conftest import (
    chain_frame,
    naive_amplitudes,
    point_configuration,
    write_trajectory,
)
from tests.fake_cupy import DeviceArray, OutOfMemoryError, make_fake_cupy
from tests.strategies import frames

BOX = Box(lo=np.zeros(3), lengths=np.array([6.0, 7.0, 8.0]))
LATTICE_BOX = Box(lo=np.zeros(3), lengths=np.full(3, 4.0))
GOLDEN = (1 + np.sqrt(5)) / 2
ICOSAHEDRON = np.array(
    [(0, s1, s2 * GOLDEN) for s1 in (1, -1) for s2 in (1, -1)]
    + [(s1, s2 * GOLDEN, 0) for s1 in (1, -1) for s2 in (1, -1)]
    + [(s2 * GOLDEN, 0, s1) for s1 in (1, -1) for s2 in (1, -1)],
    dtype=float,
)
ICOSAHEDRON /= np.linalg.norm(ICOSAHEDRON, axis=1, keepdims=True)  # spherical 5-design

# Every namespace function and one host copy: what a mode sum on the device does.
MODE_SUM_CALLS = {"asarray", "exp", "outer", "arange", "zeros", "empty", "get"}
DEVICE_CALLS = {
    "structure_factor": MODE_SUM_CALLS,
    "orientational_structure_factor": MODE_SUM_CALLS,
    "order_tensor": {"asarray", "get"},
    "collective_amplitudes": MODE_SUM_CALLS,
}
FUNCTIONS = sorted(DEVICE_CALLS)
D264_FRAME = chain_frame(1, chain_lengths=(5,) * 4)
NAMESPACE_FUNCTIONS = ["asarray", "exp", "outer", "arange", "zeros", "empty"]


def _calls(frame, k_max, columns=1):
    """Every public function with a backend, as name -> call(backend)."""
    shells = reciprocal_shells(frame.box, k_max, include_zero=True)
    weights = np.arange(frame.n_beads * columns, dtype=float).reshape(-1, columns)
    return {
        "structure_factor": lambda b: structure_factor(frame, k_max=k_max, backend=b),
        "orientational_structure_factor": lambda b: orientational_structure_factor(
            frame, k_max=k_max, backend=b
        ),
        "order_tensor": lambda b: order_tensor(frame, backend=b),
        "collective_amplitudes": lambda b: collective_amplitudes(
            frame.positions, weights, frame.box, shells.modes, backend=b
        ),
    }


def _on_fake_device(call, **fake_options):
    """Run ``call("cupy")`` on a fresh stand-in; return the result and its calls."""
    fake = make_fake_cupy(**fake_options)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "cupy", fake)
        return call("cupy"), fake.calls


def _values(result):
    return getattr(result, "values", result)


def _icosahedral_rods():
    """Twelve one-bond chains along the icosahedron vertices (T5, exactly)."""
    feet = 1.0 + 2.5 * np.array(list(itertools.product(range(3), range(2), range(2))))
    positions = np.repeat(feet, 2, axis=0)
    positions[1::2] += ICOSAHEDRON
    box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    images = np.zeros((24, 3), dtype=np.int32)
    return ChainConfiguration(box, positions, images, linear_chains([2] * 12), 0, 0.0)


def _rg_with_a_storage_backend(frame, *, threads=1, backend="h5py"):
    """An observable whose ``backend`` parameter is not an array backend."""
    return radius_of_gyration(frame, threads=threads)


# ----- the switch -----


def test_numpy_is_the_default_and_cupy_the_device_backend():
    assert BACKENDS == ("numpy", "cupy")
    assert array_namespace("numpy") is np


@given(st.one_of(st.text(max_size=8).filter(lambda s: s not in BACKENDS), st.none()))
def test_an_unknown_backend_is_refused_by_name(name):
    with pytest.raises(ValidationError, match="backend"):
        array_namespace(name)
    with pytest.raises(ValidationError, match="backend"):
        structure_factor(chain_frame(0, chain_lengths=(4, 4)), k_max=1.0, backend=name)


def test_backend_unavailable_error_is_a_package_error():
    assert issubclass(BackendUnavailableError, PolyequilError)
    assert not issubclass(BackendUnavailableError, ValidationError)


def test_the_tolerance_text_is_built_from_the_constant():
    assert GPU_ATOL_PER_TERM == 1e-13
    assert f"{GPU_ATOL_PER_TERM:g}" in GPU_TOLERANCE


# ----- an unavailable device raises, never falls back -----


def test_cupy_that_cannot_be_imported_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(BackendUnavailableError, match=r"'cupy'.*import"):
        array_namespace("cupy")


def test_cupy_without_a_device_raises(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", make_fake_cupy(device_count=0))
    with pytest.raises(BackendUnavailableError, match=r"'cupy'.*no CUDA device"):
        array_namespace("cupy")


def test_a_failing_device_query_raises_with_its_cause(monkeypatch):
    error = RuntimeError("cudaErrorInsufficientDriver")
    monkeypatch.setitem(sys.modules, "cupy", make_fake_cupy(device_error=error))
    with pytest.raises(BackendUnavailableError, match="InsufficientDriver") as info:
        array_namespace("cupy")
    assert info.value.__cause__ is error


@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.parametrize("fake", [None, make_fake_cupy(device_count=0)])
def test_public_functions_raise_when_the_device_is_unavailable(monkeypatch, name, fake):
    monkeypatch.setitem(sys.modules, "cupy", fake)
    call = _calls(D264_FRAME, 1.5)[name]
    with pytest.raises(BackendUnavailableError, match="'cupy'"):
        call("cupy")


def test_a_serial_ensemble_reports_the_unavailable_device(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "cupy", None)
    paths = [write_trajectory(tmp_path / f"r{i}.h5", seed=i) for i in range(2)]
    with pytest.raises(EnsembleError) as info:
        TrajectoryEnsemble(paths).evaluate(structure_factor, k_max=2.0, backend="cupy")
    assert isinstance(info.value.__cause__, BackendUnavailableError)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_regression_D268_a_device_failure_is_a_package_error(name):
    """D-268: a device error after the availability check escaped as CuPy's own."""
    call = _calls(D264_FRAME, 1.5)[name]
    with pytest.raises(BackendUnavailableError, match=r"'cupy' failed") as info:
        _on_fake_device(call, failing_call="asarray")
    assert isinstance(info.value.__cause__, OutOfMemoryError)


@given(st.sampled_from(FUNCTIONS), st.sampled_from(NAMESPACE_FUNCTIONS))
@example("order_tensor", "asarray")  # the D-268 repro
def test_any_failing_device_call_is_wrapped_with_its_cause(name, failing):
    call = _calls(D264_FRAME, 1.5)[name]
    if failing not in DEVICE_CALLS[name]:
        _on_fake_device(call, failing_call=failing)  # never called, never raised
        return
    with pytest.raises(BackendUnavailableError, match=failing) as info:
        _on_fake_device(call, failing_call=failing)
    assert isinstance(info.value.__cause__, OutOfMemoryError)


def test_a_host_error_is_not_relabelled_as_a_device_error():
    with pytest.raises(ValidationError, match="weights"):
        collective_amplitudes(np.zeros((2, 3)), np.ones(3), BOX, [[1, 0, 0]])


# ----- the generic device path, driven by the NumPy stand-in -----


def test_the_stand_in_refuses_host_numpy_like_cupy():
    fake = make_fake_cupy()
    device = fake.asarray(np.arange(3.0))
    for misuse in (
        lambda: np.asarray(device),
        lambda: np.exp(device),
        lambda: np.sum(device),
        lambda: device + np.ones(3),
        lambda: np.ones(3) * device,
        lambda: device[np.array([0, 1])],
    ):
        with pytest.raises(TypeError):
            misuse()
    np.testing.assert_array_equal(to_numpy(device), [0.0, 1.0, 2.0])
    assert fake.calls == ["asarray", "get"]


@pytest.mark.parametrize("name", FUNCTIONS)
def test_regression_D264_each_public_function_computes_on_the_device(name):
    """D-264: a function that dropped backend= passed, its host result called cupy."""
    _, calls = _on_fake_device(_calls(D264_FRAME, 1.5)[name])
    assert set(calls) == DEVICE_CALLS[name]
    assert calls.count("get") == 1  # one host copy, after the work


@settings(deadline=None)
@given(frames(BOX), st.floats(1.0, 3.0), st.integers(1, 3), st.sampled_from(FUNCTIONS))
@example(D264_FRAME, 1.5, 1, "order_tensor")  # the D-264 repro
@example(D264_FRAME, 1.5, 1, "structure_factor")  # D-266: one convention
def test_each_function_on_its_own_device_equals_numpy_bit_for_bit(
    frame, k_max, columns, name
):
    """Oracle: the stand-in runs the same arithmetic, so results are identical."""
    call = _calls(frame, k_max, columns)[name]
    host = call("numpy")
    device, calls = _on_fake_device(call)
    assert set(calls) == DEVICE_CALLS[name]
    assert calls.count("get") == 1
    assert type(_values(device)) is np.ndarray
    np.testing.assert_array_equal(_values(device), _values(host))
    if name != "collective_amplitudes":
        assert device.convention == host.convention
        assert "backend" not in host.convention
        assert device.provenance["backend"] == "cupy"
        assert host.provenance["backend"] == "numpy"


def test_regression_D266_cpu_and_device_results_share_one_convention():
    """D-266: convention["backend"] made a CPU and a GPU result unaverageable."""
    for name in ("structure_factor", "orientational_structure_factor", "order_tensor"):
        call = _calls(D264_FRAME, 1.5)[name]
        device, _ = _on_fake_device(call)
        assert device.convention == call("numpy").convention, name
        assert device.provenance == {"backend": "cupy"}, name


def test_regression_D267_many_blocks_and_chunks_copy_to_the_host_once(monkeypatch):
    """D-267: the multi-block loops were never run, nor host round trips seen."""
    monkeypatch.setattr(reciprocal_module, "PARTICLE_BLOCK", 3)
    monkeypatch.setattr(reciprocal_module, "PHASE_ENTRIES_PER_CHUNK", 7)
    rng = np.random.default_rng(5)
    x, w = rng.uniform(0, 6, (11, 3)), rng.normal(size=(11, 2))
    modes = reciprocal_shells(BOX, 2.5, include_zero=True).modes
    host = collective_amplitudes(x, w, BOX, modes)
    device, calls = _on_fake_device(
        lambda b: collective_amplitudes(x, w, BOX, modes, backend=b)
    )
    want = naive_amplitudes(x, w, BOX, modes)
    np.testing.assert_allclose(host, want, atol=1e-12 * np.abs(w).sum())
    np.testing.assert_array_equal(device, host)
    assert calls.count("exp") == 3 * math.ceil(11 / 3)  # three tables per block
    assert calls.count("get") == 1


@settings(deadline=None)
@given(
    st.integers(1, 25),
    st.integers(1, 6),
    st.integers(1, 60),
    st.integers(1, 3),
    st.integers(0, 2**32 - 1),
)
@example(11, 3, 7, 2, 5)  # the D-267 repro
def test_any_block_and_chunk_size_gives_the_naive_sum_on_both_backends(
    n, block, entries, columns, seed
):
    rng = np.random.default_rng(seed)
    x, w = rng.uniform(-3, 9, (n, 3)), rng.normal(size=(n, columns))
    modes = reciprocal_shells(BOX, 2.0, include_zero=True).modes
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reciprocal_module, "PARTICLE_BLOCK", block)
        patch.setattr(reciprocal_module, "PHASE_ENTRIES_PER_CHUNK", entries)
        host = collective_amplitudes(x, w, BOX, modes)
        device, calls = _on_fake_device(
            lambda b: collective_amplitudes(x, w, BOX, modes, backend=b)
        )
    want = naive_amplitudes(x, w, BOX, modes)
    np.testing.assert_allclose(host, want, atol=1e-12 * (1 + np.abs(w).sum()))
    np.testing.assert_array_equal(device, host)
    assert calls.count("get") == 1


def test_no_modes_build_no_tables_on_either_backend():
    modes = np.zeros((0, 3), dtype=np.int64)
    device, calls = _on_fake_device(
        lambda b: collective_amplitudes(np.ones((4, 3)), None, BOX, modes, backend=b)
    )
    assert device.shape == (0, 1)
    assert "exp" not in calls


def test_bragg_peak_on_the_device_path(monkeypatch):
    """T2: a simple cubic lattice scatters only at its Bragg peak, S = N."""
    monkeypatch.setitem(sys.modules, "cupy", make_fake_cupy())
    lattice = np.array(list(itertools.product([0.0, 2.0], repeat=3)))
    config = point_configuration(lattice, LATTICE_BOX)
    result = structure_factor(config, k_max=np.pi, backend="cupy")
    np.testing.assert_allclose(result.values, [0.0, 0.0, 0.0, 8.0], atol=1e-12)


def test_isotropic_unit_vectors_on_the_device_path(monkeypatch):
    """T5: a spherical 5-design has <Q> = 0 exactly, so S_Q(0) = 0 too."""
    monkeypatch.setitem(sys.modules, "cupy", make_fake_cupy())
    config = _icosahedral_rods()
    np.testing.assert_allclose(
        order_tensor(config, backend="cupy").values, np.zeros((3, 3)), atol=1e-15
    )
    s_q = orientational_structure_factor(config, k_max=0.0, backend="cupy").values
    np.testing.assert_allclose(s_q, [0.0], atol=1e-14)


def test_to_numpy_is_the_identity_on_host_arrays_and_refuses_others():
    host = np.arange(4.0)
    assert to_numpy(host) is host
    with pytest.raises(ValidationError, match="list"):
        to_numpy([1.0, 2.0])


def test_device_array_type_is_not_a_numpy_array():
    assert not isinstance(make_fake_cupy().zeros((2,)), np.ndarray)
    assert isinstance(make_fake_cupy().zeros((2,)), DeviceArray)


# ----- ensembles: a device observable runs serially -----


def test_outer_execution_with_a_device_backend_is_refused(tmp_path):
    paths = [write_trajectory(tmp_path / f"r{i}.h5", seed=i) for i in range(2)]
    ensemble = TrajectoryEnsemble(paths)
    outer = ExecutionPolicy("outer", total_cpus=2)
    with pytest.raises(ValidationError, match=r"'cupy'.*serial"):
        ensemble.evaluate(structure_factor, k_max=2.0, backend="cupy", execution=outer)
    with pytest.raises(ValidationError, match=r"'cupy'.*serial"):
        ensemble.evaluate_windows(
            window_mean,
            windows=[(0.0, 0.3)],
            frame_observable=structure_factor,
            k_max=2.0,
            backend="cupy",
            execution=outer,
        )


def test_regression_D265_a_partial_device_observable_is_refused_under_outer(tmp_path):
    """D-265: backend= bound by functools.partial bypassed the serial-only check."""
    paths = [write_trajectory(tmp_path / f"r{i}.h5", seed=i) for i in range(2)]
    ensemble = TrajectoryEnsemble(paths)
    outer = ExecutionPolicy("outer", total_cpus=2)
    on_gpu = functools.partial(structure_factor, backend="cupy")
    with pytest.raises(ValidationError, match=r"'cupy'.*serial"):
        ensemble.evaluate(on_gpu, k_max=2.0, execution=outer)
    with pytest.raises(ValidationError, match=r"'cupy'.*serial"):
        ensemble.evaluate_windows(
            window_mean,
            windows=[(0.0, 0.3)],
            frame_observable=on_gpu,
            k_max=2.0,
            execution=outer,
        )


def test_regression_D265_an_unrelated_backend_parameter_runs_under_outer(tmp_path):
    """D-265: a parameter named backend that is no array backend was refused."""
    paths = [write_trajectory(tmp_path / f"r{i}.h5", seed=i) for i in range(2)]
    outer = ExecutionPolicy("outer", total_cpus=2)
    result = TrajectoryEnsemble(paths).evaluate(
        _rg_with_a_storage_backend, times=[0.0], backend="h5py", execution=outer
    )
    assert result.mean.shape == (1,)


@given(
    st.sampled_from([*BACKENDS, "h5py", "jax"]),
    st.sampled_from(["keyword", "partial", "frame_observable"]),
    st.sampled_from(["serial", "outer"]),
)
@example("cupy", "partial", "outer")  # the D-265 repro
@example("h5py", "keyword", "outer")  # the D-265 opposite error
def test_device_backends_are_refused_outside_serial_however_they_are_passed(
    backend, route, mode
):
    observable, parameters = structure_factor, {"k_max": 2.0}
    if route == "keyword":
        parameters["backend"] = backend
    elif route == "partial":
        observable = functools.partial(structure_factor, backend=backend)
    else:
        observable = window_mean
        parameters["frame_observable"] = functools.partial(
            structure_factor, backend=backend
        )
    policy = ExecutionPolicy(mode, total_cpus=2 if mode == "outer" else None)
    if backend == "cupy" and mode == "outer":
        with pytest.raises(ValidationError, match="serial"):
            _validated_call(observable, policy, False, parameters)
    else:
        assert _validated_call(observable, policy, False, parameters) is policy


def test_serial_ensemble_on_the_device_path_matches_numpy(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "cupy", make_fake_cupy())
    paths = [write_trajectory(tmp_path / f"r{i}.h5", seed=i) for i in range(3)]
    ensemble = TrajectoryEnsemble(paths)
    host = ensemble.evaluate(orientational_structure_factor, k_max=2.0)
    device = ensemble.evaluate(
        orientational_structure_factor, k_max=2.0, backend="cupy"
    )
    np.testing.assert_array_equal(device.mean, host.mean)
    np.testing.assert_array_equal(device.standard_error, host.standard_error)


# ----- a real device (run by hand: uv run --with cupy-cuda12x pytest -m gpu) -----


def _device_spy(patch):
    """Make every host copy assert that it copies a CuPy array; return the record."""
    cupy = importlib.import_module("cupy")  # the real one, on a GPU machine
    seen = []

    def spy(array):
        seen.append(isinstance(array, cupy.ndarray))
        return to_numpy(array)

    patch.setattr(reciprocal_module, "to_numpy", spy)
    patch.setattr(structure_module, "to_numpy", spy)
    return seen


def _intensity_bound(amplitudes, weights):
    """Per-mode bound on sum_c |A_c|^2 from |dA_c| <= eps sum_j |w_jc|."""
    delta = GPU_ATOL_PER_TERM * np.abs(weights).sum(axis=0)
    return np.sum(2 * delta * np.abs(amplitudes) + delta**2, axis=1)


def _gpu_tolerances(frame, k_max):
    """The documented bound of every value, derived from the amplitude bound."""
    n = frame.n_beads
    ones = np.ones((n, 1))
    shells = reciprocal_shells(frame.box, k_max, include_zero=False)
    a = collective_amplitudes(frame.positions, None, frame.box, shells.modes)
    u, mid = segments(frame, 1)
    q = q_components(u)
    zero_shells = reciprocal_shells(frame.box, k_max, include_zero=True)
    a_q = collective_amplitudes(mid, q, frame.box, zero_shells.modes)
    return {
        "structure_factor": shell_mean(_intensity_bound(a, ones) / n, shells),
        "orientational_structure_factor": shell_mean(
            0.3 * _intensity_bound(a_q, q) / u.shape[0], zero_shells
        ),
        "order_tensor": GPU_ATOL_PER_TERM,
        "collective_amplitudes": GPU_ATOL_PER_TERM * np.arange(n).sum(),
    }


@pytest.mark.gpu
@settings(deadline=None, max_examples=50)
@given(frames(BOX), st.floats(1.0, 4.0))
def test_gpu_matches_cpu_to_the_documented_tolerance(frame, k_max):
    bounds = _gpu_tolerances(frame, k_max)
    for name, call in _calls(frame, k_max).items():
        host = call("numpy")
        with pytest.MonkeyPatch.context() as patch:
            seen = _device_spy(patch)
            device = call("cupy")
        assert seen and all(seen), f"{name} copied no device array: {seen}"
        error = np.abs(_values(device) - _values(host))
        assert np.all(error <= bounds[name]), (name, error.max())


@pytest.mark.gpu
def test_gpu_bragg_peak_and_ideal_gas():
    """T2 and T1 on the device."""
    lattice = np.array(list(itertools.product([0.0, 2.0], repeat=3)))
    config = point_configuration(lattice, LATTICE_BOX)
    got = structure_factor(config, k_max=np.pi, backend="cupy").values
    np.testing.assert_allclose(got, [0.0, 0.0, 0.0, 8.0], atol=1e-10)
    box = Box(lo=np.zeros(3), lengths=np.full(3, 8.0))
    rng = np.random.default_rng(11)
    values = [
        structure_factor(
            point_configuration(rng.uniform(0, 8, (200, 3)), box),
            k_max=3.0,
            backend="cupy",
        )
        for _ in range(200)
    ]
    mean = np.mean([v.values for v in values], axis=0)
    sigma = 1.0 / np.sqrt(200 * np.asarray(values[0].auxiliary["shell_counts"]))
    assert np.all(np.abs(mean - 1.0) < 5 * sigma)


@pytest.mark.gpu
def test_gpu_hidden_by_cuda_visible_devices_raises():
    code = (
        "from polyequil.backends import array_namespace\n"
        "from polyequil.errors import BackendUnavailableError\n"
        "try:\n    array_namespace('cupy')\n"
        "except BackendUnavailableError as exc:\n    print('raised', exc)\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert done.stdout.startswith("raised"), done.stdout + done.stderr
