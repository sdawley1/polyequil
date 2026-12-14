import dataclasses
import logging
import pickle

import h5py
import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.ensemble import TimeResolvedResult, TrajectoryEnsemble
from polyequil.errors import EnsembleError, ValidationError
from polyequil.execution import ExecutionPolicy
from polyequil.observables.chain import msid, radius_of_gyration
from tests import observable_fixtures as fx
from tests.conftest import needs_two_threads, write_trajectory
from tests.observable_fixtures import axes
from tests.strategies import changed, changed_coordinates, time_resolved_results

OUTER = ExecutionPolicy("outer", total_cpus=2)


@pytest.fixture
def replicas(tmp_path):
    return [
        write_trajectory(tmp_path / f"r{k}.h5", seed=k, root_seed=k) for k in range(3)
    ]


def _direct_rg2(path, frame):
    with h5py.File(path) as h5:
        length = h5["frames/box_hi"][frame] - h5["frames/box_lo"][frame]
        x = h5["frames/positions"][frame] + h5["frames/images"][frame] * length
    chains = x.reshape(100, 20, 3)
    return np.mean(np.sum((chains - chains.mean(1, keepdims=True)) ** 2, axis=-1))


def test_rg_on_reference_data_matches_numpy_and_is_mode_independent(ex_files):
    ensemble = TrajectoryEnsemble(ex_files)
    serial = ensemble.evaluate(radius_of_gyration, times=[0.0, 5000.0])
    outer = ensemble.evaluate(radius_of_gyration, times=[0.0, 5000.0], execution=OUTER)
    np.testing.assert_array_equal(serial.mean, outer.mean)
    np.testing.assert_array_equal(serial.standard_error, outer.standard_error)
    direct = np.array([[_direct_rg2(p, f) for p in ex_files] for f in (0, -1)])
    np.testing.assert_allclose(serial.mean, direct.mean(1), rtol=1e-12)
    np.testing.assert_allclose(
        serial.standard_deviation, direct.std(1, ddof=1), rtol=1e-9
    )
    assert serial.replica_count == 3 and serial.kind == "frame"


def _direct_msid(path, frame, separations):
    with h5py.File(path) as h5:
        length = h5["frames/box_hi"][frame] - h5["frames/box_lo"][frame]
        x = h5["frames/positions"][frame] + h5["frames/images"][frame] * length
    chains = x.reshape(100, 20, 3)
    return [
        np.mean(np.sum((chains[:, n:] - chains[:, :-n]) ** 2, axis=-1))
        for n in separations
    ]


def test_msid_on_reference_data_matches_numpy_and_is_mode_independent(ex_files):
    ensemble = TrajectoryEnsemble(ex_files)
    ns = list(range(1, 20))
    serial = ensemble.evaluate(msid, times=[0.0, 5000.0], separations=ns)
    outer = ensemble.evaluate(
        msid, times=[0.0, 5000.0], separations=ns, execution=OUTER
    )
    np.testing.assert_array_equal(serial.mean, outer.mean)
    np.testing.assert_array_equal(serial.standard_error, outer.standard_error)
    direct = np.array([[_direct_msid(p, f, ns) for p in ex_files] for f in (0, -1)])
    np.testing.assert_allclose(serial.mean, direct.mean(1), rtol=1e-12)
    np.testing.assert_allclose(
        serial.standard_deviation, direct.std(1, ddof=1), rtol=1e-9
    )
    assert serial.coordinates.axes[0][1].tolist() == [float(n) for n in ns]


def test_full_grid_and_coordinates(replicas):
    result = TrajectoryEnsemble(replicas).evaluate(fx.mean_unwrapped)
    assert result.mean.shape == (4, 3)
    np.testing.assert_array_equal(result.times, [0.0, 0.1, 0.2, 0.3])
    assert result.coordinates.names() == ("component",)


def test_single_replica_reports_no_uncertainty(replicas):
    result = TrajectoryEnsemble(replicas[:1]).evaluate(fx.bead_count)
    assert not result.has_uncertainty and result.standard_error is None


def test_retained_samples_do_not_change_statistics(replicas):
    ensemble = TrajectoryEnsemble(replicas)
    plain = ensemble.evaluate(fx.mean_unwrapped)
    kept = ensemble.evaluate(fx.mean_unwrapped, retain_samples=True)
    np.testing.assert_array_equal(plain.mean, kept.mean)
    assert kept.samples.shape == (4, 3, 3)
    np.testing.assert_allclose(kept.samples.mean(axis=1), kept.mean, rtol=1e-12)


def test_result_survives_pickling(replicas):
    result = TrajectoryEnsemble(replicas).evaluate(fx.mean_unwrapped)
    copy = pickle.loads(pickle.dumps(result))
    assert isinstance(copy, TimeResolvedResult) and not copy.mean.flags.writeable
    np.testing.assert_array_equal(copy.mean, result.mean)
    assert copy == result


def d069_result(**change):
    """The D-069 repro: a two-replica, two-slice result built from fixed arguments."""
    deviation = np.array([[0.5, 1.0], [np.nan, 2.0]])
    fields = {
        "kind": "frame",
        "times": np.array([0.0, 1.0]),
        "mean": np.array([[1.0, 2.0], [3.0, np.nan]]),
        "standard_deviation": deviation,
        "standard_error": deviation / np.sqrt(2.0),
        "replica_count": 2,
        "coordinates": axes(n=[1.0, 2.0]),
        "metadata": {"observable": "msid", "files": ("a.h5", "b.h5")},
    }
    return TimeResolvedResult(**(fields | change))


def test_regression_D069_results_built_alike_compare_equal():
    """D-069: two TimeResolvedResults from the same arguments compared False."""
    assert d069_result() == d069_result()
    assert (d069_result() != d069_result()) is False
    assert d069_result() != d069_result(times=np.array([0.0, 2.0]))
    assert d069_result() != d069_result(metadata={"observable": "rg"})
    assert d069_result() != d069_result(samples=np.zeros((2, 2, 2)))
    assert d069_result().__eq__(d069_result().mean) is NotImplemented
    with pytest.raises(TypeError, match="unhashable"):
        hash(d069_result())
    # a NumPy count compares as a plain bool (review P1)
    assert (
        d069_result(
            replica_count=np.int64(3),
            standard_error=d069_result().standard_deviation / np.sqrt(3.0),
        )
        == d069_result()
    ) is False


def with_zero_uncertainty(result, replicas):
    """``result`` as a ``replicas``-replica result with zero deviations, no samples."""
    zeros = np.zeros(result.mean.shape)
    return dataclasses.replace(
        result,
        replica_count=replicas,
        standard_deviation=zeros,
        standard_error=zeros,
        samples=None,
    )


def perturbed_time_resolved(result, field):
    """Return a base result and a copy with exactly one field changed (the
    uncertainty as a pair); the base is ``result`` unless the field needs
    several replicas."""
    if field == "replica_count":
        base = with_zero_uncertainty(result, max(result.replica_count, 2))
        return base, dataclasses.replace(base, replica_count=base.replica_count + 1)
    if field == "uncertainty":
        base = result
        if result.standard_deviation is None:
            base = with_zero_uncertainty(result, 2)
        deviation = base.standard_deviation + 1.0
        error = deviation / np.sqrt(float(base.replica_count))
        change = {"standard_deviation": deviation, "standard_error": error}
        return base, dataclasses.replace(base, **change)
    if field in ("times", "mean"):
        change = {field: changed(getattr(result, field))}
    elif field == "coordinates":
        change = {field: changed_coordinates(result.coordinates)}
    elif field == "metadata":
        change = {field: {**result.metadata, "extra key": 1}}
    else:
        samples = result.samples
        shape = (*result.mean.shape[:1], result.replica_count, *result.mean.shape[1:])
        change = {field: np.zeros(shape) if samples is None else changed(samples)}
    return result, dataclasses.replace(result, **change)


FIELDS = ["times", "mean", "uncertainty", "replica_count", "coordinates"]


@given(time_resolved_results(), st.sampled_from([*FIELDS, "metadata", "samples"]))
@example(d069_result(), "mean")  # D-069 repro
@example(d069_result(), "replica_count")
def test_time_resolved_equality_is_an_equivalence_that_sees_every_field(result, field):
    copy = pickle.loads(pickle.dumps(result))
    assert copy is not result
    assert result == result and result == copy and copy == result
    base, other = perturbed_time_resolved(result, field)
    assert base == pickle.loads(pickle.dumps(base))
    assert base != other and other != base
    assert type(base == other) is bool


def test_independence_checks(tmp_path, replicas):
    with pytest.raises(ValidationError, match="more than once"):
        TrajectoryEnsemble([replicas[0], replicas[0]])
    clone = write_trajectory(tmp_path / "clone.h5", seed=9, root_seed=0)
    with pytest.raises(ValidationError, match="root_seed"):
        TrajectoryEnsemble([replicas[0], clone])
    other = write_trajectory(tmp_path / "other.h5", chain_lengths=(7, 7), root_seed=5)
    with pytest.raises(ValidationError, match="topology"):
        TrajectoryEnsemble([replicas[0], other])


def test_mismatched_step_grids_need_explicit_times(tmp_path, replicas):
    sparse = write_trajectory(
        tmp_path / "s.h5", seed=4, root_seed=4, stride=20, n_frames=2
    )
    ensemble = TrajectoryEnsemble([replicas[0], sparse])
    with pytest.raises(ValidationError, match="step grid"):
        ensemble.evaluate(fx.bead_count)
    result = ensemble.evaluate(fx.bead_count, times=[0.0, 0.2])
    np.testing.assert_array_equal(result.mean, [14.0, 14.0])
    with pytest.raises(ValidationError, match="no frame"):
        ensemble.evaluate(fx.bead_count, times=[0.1])


@pytest.mark.parametrize("policy", [None, OUTER])
def test_failures_name_the_lowest_offending_task(replicas, policy):
    with pytest.raises(EnsembleError, match=r"replica 0 \(r0.h5\) at t = 0.1") as info:
        TrajectoryEnsemble(replicas).evaluate(
            fx.fails_at_step, step=10, execution=policy
        )
    assert info.value.task_indices == (3,)


def test_incompatible_results_are_attributed(replicas):
    with pytest.raises(EnsembleError, match="incompatible"):
        TrajectoryEnsemble(replicas).evaluate(fx.shape_changes)


def test_worker_death_is_reported(replicas):
    with pytest.raises(EnsembleError, match="terminated"):
        TrajectoryEnsemble(replicas).evaluate(
            fx.exits_at_step, step=10, execution=OUTER
        )


@pytest.mark.parametrize(
    ("observable", "kwargs", "fragment"),
    [
        (fx.bead_count, {"threads": 2}, "injected"),
        (fx.bead_count, {"rng": 1}, "injected"),
        (fx.bead_count, {"extra": np.random.default_rng()}, "random state"),
        (fx.missing_threads, {}, "threads"),
        (fx.positional_threads, {}, "threads"),
        (fx.bead_count, {"random_seed": 3}, "takes no rng"),
        (lambda c, *, threads=1: fx.bead_count(c), {"execution": OUTER}, "picklable"),
    ],
)
def test_caller_errors_are_raised_before_any_task(
    replicas, observable, kwargs, fragment
):
    with pytest.raises(ValidationError, match=fragment):
        TrajectoryEnsemble(replicas).evaluate(observable, **kwargs)


def test_seeded_streams_are_reproducible_distinct_and_mode_independent(replicas):
    ensemble = TrajectoryEnsemble(replicas)
    first = ensemble.evaluate(fx.gaussian, random_seed=7, retain_samples=True)
    again = ensemble.evaluate(
        fx.gaussian, random_seed=7, retain_samples=True, execution=OUTER
    )
    other = ensemble.evaluate(fx.gaussian, random_seed=8, retain_samples=True)
    np.testing.assert_array_equal(first.samples, again.samples)
    assert not np.array_equal(first.samples, other.samples)
    assert np.unique(first.samples).size == first.samples.size
    assert first.metadata["randomness"]["entropy_source"] == "user"


def test_window_evaluation(ex_files):
    result = TrajectoryEnsemble(ex_files).evaluate_windows(
        fx.window_span, windows=[(0.0, 95.0), (1000.0, 2000.0)], execution=OUTER
    )
    assert result.kind == "window" and result.times.shape == (2, 2)
    np.testing.assert_array_equal(result.mean, [[20.0, 95.0], [11.0, 1000.0]])
    np.testing.assert_array_equal(result.standard_deviation, 0.0)


def test_replicas_in_different_units_are_refused(tmp_path):
    lj = write_trajectory(tmp_path / "lj.h5", seed=1, root_seed=1)
    real = write_trajectory(tmp_path / "real.h5", seed=2, root_seed=2, units="real")
    with pytest.raises(ValidationError, match="units"):
        TrajectoryEnsemble([lj, real])


@pytest.mark.parametrize(
    ("kwargs", "threads"),
    [
        ({"total_cpus": 4}, 1),
        pytest.param({"mode": "inner", "total_cpus": 2}, 2, marks=needs_two_threads),
        pytest.param(
            {"mode": "outer", "total_cpus": 4, "threads_per_worker": 2},
            2,
            marks=needs_two_threads,
        ),
    ],
)
def test_the_policy_threads_reach_every_observable_call(replicas, kwargs, threads):
    policy = ExecutionPolicy(**kwargs)
    ensemble = TrajectoryEnsemble(replicas)
    frames = ensemble.evaluate(fx.thread_count, execution=policy)
    windows = ensemble.evaluate_windows(
        fx.window_threads, windows=[(0.0, 0.1)], execution=policy
    )
    assert set(frames.mean.tolist()) == set(windows.mean.tolist()) == {threads}


# ============================================================
# LOGGING
# ============================================================


def test_evaluation_logs_its_tasks_and_each_slice_at_debug(replicas, caplog):
    """One record for the plan of tasks, one per reduced time slice; nothing
    at WARNING or above on the happy path."""
    caplog.set_level(logging.DEBUG, logger="polyequil")
    result = TrajectoryEnsemble(replicas).evaluate(radius_of_gyration)
    records = [r for r in caplog.records if r.name == "polyequil.ensemble"]
    assert all(r.levelno == logging.DEBUG for r in records)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    plan, *slices = records
    n_slices = result.times.size
    assert plan.getMessage() == (
        "polyequil.observables.chain.radius_of_gyration: "
        f"{3 * n_slices} tasks (3 replicas x {n_slices} "
        "frame slices), mode serial"
    )
    assert [r.getMessage() for r in slices] == [
        f"slice {t} reduced over 3 replicas" for t in range(n_slices)
    ]


def test_evaluation_is_silent_above_debug(replicas, caplog):
    caplog.set_level(logging.INFO, logger="polyequil")
    TrajectoryEnsemble(replicas).evaluate(radius_of_gyration)
    assert caplog.records == []


@example(seed=0, count=1)
@given(seed=st.integers(0, 2**16), count=st.integers(1, 3))
def test_results_do_not_depend_on_the_log_level(tmp_path_factory, seed, count):
    """Logging observes; it never changes a number (DEBUG versus silent)."""
    folder = tmp_path_factory.mktemp("logging")
    paths = [
        write_trajectory(folder / f"r{k}.h5", seed=seed + k, root_seed=k)
        for k in range(count)
    ]
    logger = logging.getLogger("polyequil")  # restored by tests/conftest.py
    results = []
    for threshold in (logging.DEBUG, logging.CRITICAL):
        logger.setLevel(threshold)
        results.append(TrajectoryEnsemble(paths).evaluate(msid, separations=[1]))
    assert results[0] == results[1]


def test_regression_D369_replica_count_must_be_an_int():
    """D-369: a float replica count was accepted; a string raised a bare TypeError."""
    for bad in (2.5, "2", None):
        with pytest.raises(
            ValidationError, match="replica_count must be a positive int"
        ):
            d069_result(replica_count=bad)


@given(st.floats(1.0, 64.0) | st.text(max_size=3) | st.none())
@example(2.5)
@example(2.0)
def test_replica_count_refuses_every_non_integer(bad):
    with pytest.raises(ValidationError, match="replica_count must be a positive int"):
        d069_result(replica_count=bad)
