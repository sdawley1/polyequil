import itertools
import os
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from polyequil.backends import BACKENDS, array_namespace, to_numpy
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import GPU_ATOL_PER_TERM, GPU_RTOL
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import (
    BackendUnavailableError,
    EnsembleError,
    PolyequilError,
    ValidationError,
)
from polyequil.execution import ExecutionPolicy
from polyequil.observables.structure import (
    order_tensor,
    orientational_structure_factor,
    structure_factor,
)
from polyequil.observables.window import window_mean
from polyequil.reciprocal import collective_amplitudes, reciprocal_shells
from polyequil.topology import linear_chains
from tests.conftest import chain_frame, point_configuration, write_trajectory
from tests.fake_cupy import DeviceArray, make_fake_cupy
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


def _observables(config, k_max):
    """Every observable with a backend, as (name, call(backend)) pairs."""
    return {
        "structure_factor": lambda b: structure_factor(config, k_max=k_max, backend=b),
        "orientational_structure_factor": lambda b: orientational_structure_factor(
            config, k_max=k_max, backend=b
        ),
        "order_tensor": lambda b: order_tensor(config, backend=b),
    }


def _icosahedral_rods():
    """Twelve one-bond chains along the icosahedron vertices (T5, exactly)."""
    feet = 1.0 + 2.5 * np.array(list(itertools.product(range(3), range(2), range(2))))
    positions = np.repeat(feet, 2, axis=0)
    positions[1::2] += ICOSAHEDRON
    box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    images = np.zeros((24, 3), dtype=np.int32)
    return ChainConfiguration(box, positions, images, linear_chains([2] * 12), 0, 0.0)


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


@pytest.mark.parametrize(
    "name", ["structure_factor", "orientational_structure_factor", "order_tensor"]
)
@pytest.mark.parametrize("fake", [None, make_fake_cupy(device_count=0)])
def test_public_observables_raise_when_the_device_is_unavailable(
    monkeypatch, name, fake
):
    monkeypatch.setitem(sys.modules, "cupy", fake)
    call = _observables(chain_frame(1, chain_lengths=(5,) * 4), 1.5)[name]
    with pytest.raises(BackendUnavailableError, match="'cupy'"):
        call("cupy")


def test_collective_amplitudes_raise_when_the_device_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(BackendUnavailableError):
        collective_amplitudes(np.zeros((2, 3)), None, BOX, [[1, 0, 0]], backend="cupy")


def test_a_serial_ensemble_reports_the_unavailable_device(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "cupy", None)
    paths = [write_trajectory(tmp_path / f"r{i}.h5", seed=i) for i in range(2)]
    with pytest.raises(EnsembleError) as info:
        TrajectoryEnsemble(paths).evaluate(structure_factor, k_max=2.0, backend="cupy")
    assert isinstance(info.value.__cause__, BackendUnavailableError)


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


@settings(deadline=None)
@given(frames(BOX), st.floats(1.0, 3.0), st.sampled_from([1, 2]))
def test_device_path_equals_numpy_path_bit_for_bit(frame, k_max, n_s):
    """Oracle: the stand-in runs the same arithmetic, so results are identical."""
    host = {
        "S": structure_factor(frame, k_max=k_max),
        "S_Q": orientational_structure_factor(frame, k_max=k_max, segment_bonds=1),
        "Q": order_tensor(frame, segment_bonds=1),
    }
    fake = make_fake_cupy()
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "cupy", fake)
        device = {
            "S": structure_factor(frame, k_max=k_max, backend="cupy"),
            "S_Q": orientational_structure_factor(
                frame, k_max=k_max, segment_bonds=1, backend="cupy"
            ),
            "Q": order_tensor(frame, segment_bonds=1, backend="cupy"),
        }
        shells = reciprocal_shells(frame.box, k_max, include_zero=True)
        weights = np.arange(frame.n_beads * n_s, dtype=float).reshape(-1, n_s)
        a_dev = collective_amplitudes(
            frame.positions, weights, frame.box, shells.modes, backend="cupy"
        )
    a_host = collective_amplitudes(frame.positions, weights, frame.box, shells.modes)
    assert {"exp", "outer", "arange", "zeros", "empty", "asarray"} <= set(fake.calls)
    assert type(a_dev) is np.ndarray
    np.testing.assert_array_equal(a_dev, a_host)
    for key, result in device.items():
        assert type(result.values) is np.ndarray
        np.testing.assert_array_equal(result.values, host[key].values)
        assert result.convention["backend"] == "cupy"
        assert host[key].convention["backend"] == "numpy"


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


def _assert_gpu_close(device, host, terms):
    np.testing.assert_allclose(
        device, host, rtol=GPU_RTOL, atol=GPU_ATOL_PER_TERM * terms
    )


@pytest.mark.gpu
@settings(deadline=None, max_examples=50)
@given(frames(BOX), st.floats(1.0, 4.0))
def test_gpu_matches_cpu_to_the_documented_tolerance(frame, k_max):
    calls = _observables(frame, k_max)
    for name, call in calls.items():
        device, host = call("cupy"), call("numpy")
        _assert_gpu_close(device.values, host.values, frame.n_beads)
        assert device.convention["backend"] == "cupy", name
    shells = reciprocal_shells(frame.box, k_max, include_zero=True)
    _assert_gpu_close(
        collective_amplitudes(
            frame.positions, None, frame.box, shells.modes, backend="cupy"
        ),
        collective_amplitudes(frame.positions, None, frame.box, shells.modes),
        frame.n_beads,
    )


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


def test_device_array_type_is_not_a_numpy_array():
    assert not isinstance(make_fake_cupy().zeros((2,)), np.ndarray)
    assert isinstance(make_fake_cupy().zeros((2,)), DeviceArray)
