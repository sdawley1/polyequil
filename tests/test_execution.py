import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil.errors import EnsembleError, ValidationError
from polyequil.execution import ExecutionPolicy, execute
from tests import observable_fixtures as fx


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


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "inner"},
        {"mode": "outer", "total_cpus": 2, "ensemble_workers": 3},
        {"mode": "serial", "ensemble_workers": 2},
        {"threads_per_worker": 2},
        {"start_method": "fork"},
        {"total_cpus": 0},
    ],
)
def test_invalid_policies_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        ExecutionPolicy(**kwargs)


def test_serial_and_outer_agree_and_keep_index_order():
    payloads = [float(i) for i in range(50)]
    serial = _run(ExecutionPolicy(), fx.square, payloads)
    outer = _run(ExecutionPolicy("outer", total_cpus=2), fx.square, payloads)
    assert serial == outer == [(i, float(i) ** 2) for i in range(50)]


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


@settings(max_examples=5, deadline=None)
@given(st.integers(1, 6))
@example(2)
def test_every_mode_runs_tasks_single_threaded(task_count):
    results = _run(
        ExecutionPolicy(total_cpus=4), fx.blas_thread_count, range(task_count)
    )
    assert all(r == 1 for _, r in results)


# ----- D-169: workers left behind when the parent is signalled -----

POOL_SCRIPT = """
import os, sys, time
from pathlib import Path
from polyequil.execution import ExecutionPolicy, execute


def work(payload):
    folder, seconds = payload
    (Path(folder) / f"{os.getpid()}.pid").touch()
    time.sleep(seconds)
    return seconds


if __name__ == "__main__":
    policy = ExecutionPolicy("outer", total_cpus=2, start_method=sys.argv[2])
    print("started", flush=True)
    for _ in execute(policy, work, [(sys.argv[1], 120.0)] * 4):
        pass
"""


def _alive(pid):
    """Whether a process exists and is not a zombie."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


def _signal_a_pooled_run(tmp_path, signum, start_method):
    """Run a two-worker pool in a child, signal the child, return the workers'
    pids, whether they all exited within 15 s, and whether the child's
    captured output reached end of file (D-169: the workers held it open)."""
    script = tmp_path / "pool.py"
    script.write_text(POOL_SCRIPT)
    folder = tmp_path / "pids"
    folder.mkdir()
    child = subprocess.Popen(
        [sys.executable, str(script), str(folder), start_method],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=Path(__file__).parents[1],
    )
    try:
        deadline = time.monotonic() + 60
        while len(list(folder.iterdir())) < 2 and time.monotonic() < deadline:
            time.sleep(0.1)
        workers = [int(p.stem) for p in folder.iterdir()]
        assert len(workers) == 2, child.stderr.read1() if child.poll() else workers
        child.send_signal(signum)
        try:
            child.communicate(timeout=15)
            closed = True
        except subprocess.TimeoutExpired:
            closed = False
        deadline = time.monotonic() + 15
        while any(_alive(w) for w in workers) and time.monotonic() < deadline:
            time.sleep(0.1)
        return workers, not any(_alive(w) for w in workers), closed
    finally:
        # Workers first: while one lives, the child's output never closes.
        for pid in [int(p.stem) for p in folder.iterdir()]:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        child.kill()
        child.communicate(timeout=30)


def test_regression_D169_sigterm_of_a_pooled_run_ends_its_workers(tmp_path):
    """D-169: after kill -TERM the workers stayed alive and kept the output open."""
    workers, gone, closed = _signal_a_pooled_run(tmp_path, signal.SIGTERM, "spawn")
    assert gone, f"workers {workers} outlived the parent"
    assert closed, "the parent's captured output never reached end of file"


@pytest.mark.slow
@settings(max_examples=6, deadline=None)
@given(
    st.sampled_from([signal.SIGTERM, signal.SIGINT, signal.SIGKILL]),
    st.sampled_from(["spawn", "forkserver"]),
)
@example(signum=signal.SIGTERM, start_method="spawn")  # D-169 repro
@example(signum=signal.SIGKILL, start_method="spawn")  # D-169: orphans
def test_no_worker_outlives_a_signalled_parent(tmp_path_factory, signum, start_method):
    """SIGTERM and SIGINT end the workers at once; after SIGKILL, which no
    handler sees, they notice their parent is gone and exit within seconds."""
    tmp = tmp_path_factory.mktemp("pool")
    workers, gone, closed = _signal_a_pooled_run(tmp, signum, start_method)
    assert gone, f"workers {workers} outlived the parent ({signum!r})"
    assert closed
