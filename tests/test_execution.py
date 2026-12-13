import contextlib
import subprocess
import sys

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil.errors import EnsembleError, ValidationError
from polyequil.execution import ExecutionPolicy, execute
from tests import observable_fixtures as fx
from tests.conftest import NUMBA_THREADS, needs_two_threads


def _run(policy, worker, payloads):
    with contextlib.closing(execute(policy, worker, payloads)) as stream:
        return list(stream)


def test_policies_resolve_every_field():
    serial = ExecutionPolicy(total_cpus=4)
    assert (serial.ensemble_workers, serial.threads_per_worker) == (1, 1)
    outer = ExecutionPolicy("outer", total_cpus=4)
    assert outer.ensemble_workers == 4
    assert outer.start_method in ("forkserver", "spawn")
    assert outer.worker_count(2) == 2


def test_scheduler_allocation_outranks_the_machine(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "3")
    assert ExecutionPolicy("outer").total_cpus == 3


def test_inner_mode_gives_the_budget_to_one_task_at_a_time():
    inner = ExecutionPolicy("inner", total_cpus=4)
    assert (inner.ensemble_workers, inner.threads_per_worker) == (1, 4)
    three = ExecutionPolicy("inner", total_cpus=4, threads_per_worker=3)
    assert three.describe()["threads_per_worker"] == 3
    assert inner.worker_count(task_count=10) == 1


@settings(deadline=None)
@given(st.integers(1, 64), st.integers(1, 64), st.integers(1, 64))
@example(8, 3, 2)
def test_hybrid_mode_splits_the_budget_into_workers_times_threads(total, workers, k):
    """Two levels: w worker processes of k threads each, w * k <= total."""
    if workers * k <= total:
        policy = ExecutionPolicy(
            "outer", total_cpus=total, ensemble_workers=workers, threads_per_worker=k
        )
        assert (policy.ensemble_workers, policy.threads_per_worker) == (workers, k)
    else:
        with pytest.raises(ValidationError, match="exceeds the CPU budget"):
            ExecutionPolicy(
                "outer",
                total_cpus=total,
                ensemble_workers=workers,
                threads_per_worker=k,
            )
    if k <= total:
        default = ExecutionPolicy("outer", total_cpus=total, threads_per_worker=k)
        assert default.ensemble_workers == total // k
        assert default.threads_per_worker == k


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mode": "hybrid"}, "mode must be one of"),
        ({"mode": "outer", "total_cpus": 2, "ensemble_workers": 3}, "exceeds"),
        ({"mode": "serial", "ensemble_workers": 2}, "serial mode uses one worker"),
        ({"threads_per_worker": 2}, "serial mode runs one thread"),
        ({"mode": "inner", "ensemble_workers": 2}, "inner mode uses one worker"),
        ({"mode": "inner", "total_cpus": 2, "threads_per_worker": 3}, "exceeds"),
        ({"mode": "outer", "total_cpus": 2, "threads_per_worker": 3}, "exceeds"),
        ({"mode": "inner", "threads_per_worker": 0}, "threads_per_worker must be"),
        ({"mode": "inner", "threads_per_worker": True}, "threads_per_worker must be"),
        ({"mode": "outer", "threads_per_worker": 1.5}, "threads_per_worker must be"),
        ({"start_method": "fork"}, "start_method"),
        ({"total_cpus": 0}, "total_cpus"),
    ],
)
def test_invalid_policies_are_rejected(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        ExecutionPolicy(**kwargs)


@needs_two_threads
def test_every_mode_agrees_and_keeps_index_order():
    payloads = [float(i) for i in range(50)]
    serial = _run(ExecutionPolicy(), fx.square, payloads)
    inner = _run(ExecutionPolicy("inner", total_cpus=2), fx.square, payloads)
    outer = _run(ExecutionPolicy("outer", total_cpus=2), fx.square, payloads)
    hybrid = _run(
        ExecutionPolicy("outer", total_cpus=4, threads_per_worker=2),
        fx.square,
        payloads,
    )
    assert serial == inner == outer == hybrid == [(i, float(i) ** 2) for i in range(50)]


def test_failures_are_reported_identically_in_both_modes():
    messages = []
    for policy in (ExecutionPolicy(), ExecutionPolicy("outer", total_cpus=2)):
        with pytest.raises(EnsembleError) as info:
            _run(policy, fx.raise_on_three, list(range(6)))
        assert info.value.task_indices == (3,)
        messages.append(str(info.value))
    assert messages[0] == messages[1] == "task 3 failed: three is not allowed"


def test_worker_death_names_candidate_tasks():
    with pytest.raises(EnsembleError, match="terminated") as info:
        _run(ExecutionPolicy("outer", total_cpus=2), fx.exit_on_four, list(range(8)))
    assert 4 in info.value.task_indices


def test_regression_D001_serial_mode_limits_native_threads():
    """D-001: serial mode ran observables with the parent's full BLAS pool."""
    for policy in (
        ExecutionPolicy(total_cpus=4),
        ExecutionPolicy("outer", total_cpus=2),
    ):
        assert {r for _, r in _run(policy, fx.blas_thread_count, [0, 1])} == {1}


@needs_two_threads
def test_threads_go_to_the_observable_and_native_pools_stay_single():
    """Inner and hybrid threads are the observable's to use (``threads=``);
    BLAS and OpenMP pools stay at one thread, so a BLAS reduction inside an
    observable does not change with the split of the budget."""
    for policy in (
        ExecutionPolicy("inner", total_cpus=2),
        ExecutionPolicy("outer", total_cpus=4, threads_per_worker=2),
    ):
        assert {r for _, r in _run(policy, fx.blas_thread_count, [0, 1])} == {1}


@pytest.mark.parametrize("mode", ["inner", "outer"])
def test_more_threads_than_numba_can_start_are_refused_before_any_task(mode):
    """A policy may be built for a budget beyond this machine; execute
    refuses it before the first task, naming numba's pool."""
    threads = NUMBA_THREADS + 1
    policy = ExecutionPolicy(mode, total_cpus=threads, threads_per_worker=threads)
    with pytest.raises(ValidationError, match=f"threads {threads} exceeds the"):
        _run(policy, fx.raise_on_three, [3])


@settings(max_examples=5, deadline=None)
@given(st.integers(1, 6))
@example(2)
def test_every_mode_runs_tasks_single_threaded(task_count):
    results = _run(
        ExecutionPolicy(total_cpus=4), fx.blas_thread_count, range(task_count)
    )
    assert all(r == 1 for _, r in results)


@needs_two_threads
def test_regression_D281_native_pools_stay_single_after_a_threaded_g_r():
    """D-281: numba's OpenMP runtime loaded at the first threaded g(r), after
    the limit of one thread was applied, and came up with every core. Inner
    mode runs in a fresh interpreter, as the limit must hold on the first
    call of a process; hybrid workers are fresh processes anyway."""
    code = (
        "from polyequil.execution import ExecutionPolicy, execute\n"
        "from tests import observable_fixtures as fx\n"
        "policy = ExecutionPolicy('inner', total_cpus=2)\n"
        "print([r for _, r in execute(policy, fx.pools_after_threaded_g_r, [2, 2])])\n"
    )
    inner = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert inner.stdout.strip() == "[1, 1]"
    hybrid = ExecutionPolicy(
        "outer", total_cpus=4, ensemble_workers=2, threads_per_worker=2
    )
    assert {r for _, r in _run(hybrid, fx.pools_after_threaded_g_r, [2, 2, 2])} == {1}
