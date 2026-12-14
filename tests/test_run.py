"""Tests of the helpers the LAMMPS commands share (polyequil._run)."""

import argparse
import contextlib
import errno
import fcntl
import importlib
import json
import os
import re
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil import _run, conventions
from polyequil.errors import FormatError, ValidationError
from tests.conftest import (
    make_run_set,
    no_exec_wrapper,
    strict_json,
    write_power_parent_logs,
)
from tests.strategies import json_records as records
from tests.strategies import temperatures

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "src" / "polyequil"


def script(path: Path, body: str) -> list[str]:
    """Write an executable stand-in for LAMMPS; return its command."""
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return [str(path)]


def test_regression_D070_strict_json_refuses_non_finite_numbers(tmp_path):
    """D-070: write_json wrote NaN and Infinity, which strict readers refuse.

    With strict=True it refuses them, naming the file, and writes nothing;
    the nearby edge: a nested infinity, and a finite record that parses."""
    path = tmp_path / "record.json"
    for bad in ({"z": float("nan")}, {"a": {"b": [1.0, -float("inf")]}}):
        with pytest.raises(ValidationError, match=r"record\.json.*not finite"):
            _run.write_json(path, bad, strict=True)
        assert not path.exists() and not list(tmp_path.iterdir())
    _run.write_json(path, {"a": {"b": [1.0, -2.5]}}, strict=True)
    assert strict_json(path.read_text()) == {"a": {"b": [1.0, -2.5]}}


@example({"z": [0.5, float("nan")]})
@given(
    st.dictionaries(
        st.text(max_size=4),
        st.lists(st.floats(allow_nan=True, allow_infinity=True), max_size=3),
        max_size=4,
    )
)
def test_strict_json_is_written_exactly_when_every_number_is_finite(
    tmp_path_factory, data
):
    path = tmp_path_factory.mktemp("strict") / "record.json"
    finite = all(np.isfinite(v).all() for v in data.values())
    if finite:
        _run.write_json(path, data, strict=True)
        assert strict_json(path.read_text()) == data
    else:
        with pytest.raises(ValidationError, match="not finite"):
            _run.write_json(path, data, strict=True)
        assert not path.exists()


@given(records)
def test_write_json_then_read_json_is_the_identity(tmp_path_factory, data):
    path = tmp_path_factory.mktemp("json") / "record.json"
    _run.write_json(path, data)
    assert _run.read_json(path) == data
    assert [p.name for p in path.parent.iterdir()] == ["record.json"]


def test_write_json_replaces_a_file_in_one_step(tmp_path):
    path = tmp_path / "seeds.json"
    _run.write_json(path, {"a": 1})
    _run.write_json(path, {"a": 2})
    assert json.loads(path.read_text()) == {"a": 2}
    assert path.read_text().endswith("\n")


@pytest.mark.parametrize("content", [None, "", "{not json", "[1, 2]", "3"])
def test_read_json_gives_none_for_what_is_not_a_json_object(tmp_path, content):
    path = tmp_path / "record.json"
    if content is not None:
        path.write_text(content)
    assert _run.read_json(path) is None


def test_default_jobs_is_a_positive_number_of_cores():
    jobs = _run.default_jobs()
    assert isinstance(jobs, int) and 1 <= jobs <= (os.cpu_count() or 1)


def test_lammps_info_reads_the_version_and_the_words(tmp_path):
    text = "Large-scale Atomic/Molecular Massively Parallel Simulator - 22 Jul 2025\n"
    text += "Installed packages:\n\nMOLECULE CLASS2\n\n* Fix styles\n\nnve langevin\n"
    command = script(tmp_path / "lmp", f"print({text!r}, end='')\n")
    version, words = _run.lammps_info(command)
    assert version.endswith("22 Jul 2025")
    assert {"MOLECULE", "CLASS2", "langevin"} <= words


def test_lammps_info_is_empty_for_a_command_that_is_not_lammps(tmp_path):
    assert _run.lammps_info([str(tmp_path / "missing")]) == ("", set())
    other = script(tmp_path / "other", "print('usage: other [options]')\n")
    assert _run.lammps_info(other) == ("", set())


def test_max_seed_is_the_bound_lammps_accepts():
    # LAMMPS's Marsaglia generator (fix langevin, velocity) takes 1..900000000
    assert _run.MAX_SEED == 900_000_000


def test_no_package_folder_has_a_name_the_repository_ignores():
    """A folder named like an ignored one leaves the wheel, the linter and pytest.

    hatchling and ruff follow .gitignore, and pytest does not collect from
    folders named build or dist: a subpackage with such a name is tracked by
    git but missing from an installed package (this happened to a folder
    named build under polyequil/melts, before it was called cell).
    """
    ignored = {"build", "dist"}  # pytest's norecursedirs that could name a package
    for line in (REPO / ".gitignore").read_text().splitlines():
        name = line.strip().rstrip("/")
        if line.strip().endswith("/") and "/" not in name and "*" not in name:
            ignored.add(name)
    tracked = subprocess.run(
        ["git", "ls-files", "--", "src/polyequil"],
        cwd=REPO, capture_output=True, text=True, check=False,
    )  # fmt: skip
    if tracked.returncode != 0 or not tracked.stdout:
        pytest.skip("not a git checkout")
    folders = {part for f in tracked.stdout.split("\n") for part in Path(f).parts[:-1]}
    assert not folders & ignored


# ----- temperature_offset -----


def test_temperature_offset_is_the_relative_difference():
    assert _run.temperature_offset(0.51, 0.5) == pytest.approx(0.02, abs=1e-15)
    assert _run.temperature_offset(0.98, 1.0) == pytest.approx(-0.02, abs=1e-15)
    assert _run.temperature_offset(0.7, 0.7) == 0.0


@given(temperatures, temperatures, st.floats(0.1, 10.0))
def test_temperature_offset_does_not_depend_on_the_unit(logged, target, scale):
    """Invariance: both temperatures in another unit give the same offset; and
    the offset gives the logged temperature back."""
    offset = _run.temperature_offset(logged, target)
    assert _run.temperature_offset(scale * logged, scale * target) == pytest.approx(
        offset, abs=1e-12
    )
    assert target * (1.0 + offset) == pytest.approx(logged, rel=1e-12)
    assert (offset > 0.0) == (logged > target)


@pytest.mark.parametrize(
    ("logged", "target"),
    [
        (float("nan"), 1.0),
        (float("inf"), 1.0),
        (1.0, 0.0),
        (1.0, -0.5),
        (1.0, float("nan")),
    ],
)
def test_temperature_offset_refuses_what_is_not_a_temperature(logged, target):
    with pytest.raises(ValidationError, match="temperature"):
        _run.temperature_offset(logged, target)


# ----- temperature_check and its warning -----


def test_the_temperature_check_compares_the_mean_with_the_production():
    check = _run.temperature_check([0.69, 0.70, 0.74], 0.7)
    assert check == {
        "mean": pytest.approx(0.71),
        "min": 0.69,
        "max": 0.74,
        "production": 0.7,
        "offset": pytest.approx(0.01 / 0.7),
        "tolerance": conventions.RESPONSE_TEMPERATURE_TOLERANCE,
        "within_tolerance": True,
    }
    assert _run.temperature_warning(check) == ""
    hot = _run.temperature_check([1.05, 1.05], 1.0)
    assert hot["within_tolerance"] is False
    warning = _run.temperature_warning(hot)
    assert "WARNING" in warning and "+5.0%" in warning and "T = 1" in warning
    assert "2%" in warning


@given(st.lists(temperatures, min_size=1, max_size=20), temperatures)
def test_the_temperature_check_is_numpy_s_mean_against_the_tolerance(logged, target):
    """Oracle: NumPy's mean, min and max, and the offset of that mean."""
    check = _run.temperature_check(logged, target)
    assert check["mean"] == float(np.mean(logged))
    assert (check["min"], check["max"]) == (min(logged), max(logged))
    assert check["offset"] == _run.temperature_offset(check["mean"], target)
    inside = abs(check["offset"]) <= conventions.RESPONSE_TEMPERATURE_TOLERANCE
    assert check["within_tolerance"] is inside
    assert (_run.temperature_warning(check) == "") is inside


@pytest.mark.parametrize(
    ("logged", "target"),
    [([], 1.0), ([float("nan")], 1.0), ([1.0], 0.0), ([1.0, float("inf")], 1.0)],
)
def test_the_temperature_check_refuses_what_it_cannot_compare(logged, target):
    with pytest.raises(ValidationError, match="temperature"):
        _run.temperature_check(logged, target)


# ----- response_seed -----


def test_a_response_seed_is_the_pinned_numpy_stream():
    """The scheme, pinned: SeedSequence(1, spawn_key=(2, 500, 3)), mod, plus 1."""
    assert _run.response_seed(1, (2, 500, 3)) == 347471017
    assert _run.response_seed(1, (2, 500, 3), None) == 347471017
    assert _run.response_seed(1, (2, 500, 3), 0) != 347471017
    assert "stage" in _run.SEED_STAGE and "MAX_SEED" in _run.SEED_STAGE


@given(
    st.integers(0, 2**32 - 1),
    st.lists(st.integers(0, 10**7), min_size=1, max_size=3),
    st.one_of(st.none(), st.integers(0, 20)),
)
def test_a_response_seed_is_the_numpy_stream_of_its_key(root, key, stage):
    """Oracle: the stage's index is appended to the spawn key; LAMMPS's bounds."""
    whole = tuple(key) if stage is None else (*key, stage)
    word = np.random.SeedSequence(root, spawn_key=whole).generate_state(1)[0]
    seed = _run.response_seed(root, key, stage)
    assert seed == int(word) % _run.MAX_SEED + 1
    assert 1 <= seed <= _run.MAX_SEED


@pytest.mark.parametrize(
    ("root", "key", "stage"),
    [
        (-1, (0,), None),
        (0, (-1, 0), None),
        (0, (0,), -2),
        (0, (1.5,), None),
        (0, (), None),
        (True, (0,), None),
        ("7", (0,), None),
    ],
)
def test_a_response_seed_refuses_what_is_not_a_count(root, key, stage):
    with pytest.raises(ValidationError, match="seed"):
        _run.response_seed(root, key, stage)


# ----- lammps_command, record_options, output_lock -----


def test_lammps_command_runs_the_script_quietly_with_every_variable():
    command = _run.lammps_command(
        "mpirun -np 2 lmp", Path("/x/relax.in"), {"dt": 0.01, "model": Path("/m")}
    )
    assert command == [
        "mpirun", "-np", "2", "lmp", "-in", "/x/relax.in", "-nocite", "-screen",
        "none", "-log", "log.lammps", "-var", "dt", "0.01", "-var", "model", "/m",
    ]  # fmt: skip


@given(
    st.dictionaries(
        st.from_regex(r"[a-z]{1,6}", fullmatch=True),
        st.one_of(st.integers(), st.text(max_size=8)),
    )
)
def test_lammps_command_passes_each_variable_once_in_order(variables):
    command = _run.lammps_command("lmp", Path("in.lmp"), variables)
    pairs = command[command.index("log.lammps") + 1 :]
    assert pairs[0::3] == ["-var"] * len(variables)
    assert pairs[1::3] == list(variables)
    assert pairs[2::3] == [str(value) for value in variables.values()]


def test_lammps_command_refuses_an_empty_command():
    with pytest.raises(ValidationError, match="LAMMPS command"):
        _run.lammps_command("  ", Path("in.lmp"), {})


def test_record_options_writes_the_first_and_refuses_others(tmp_path):
    path = tmp_path / "out" / "options.json"
    _run.record_options(path, {"a": 1, "b": [0.1]})
    assert json.loads(path.read_text()) == {"a": 1, "b": [0.1]}
    _run.record_options(path, {"a": 1, "b": [0.1]})  # the same options again
    with pytest.raises(ValidationError, match=r"other options .*'a': \(1, 2\)"):
        _run.record_options(path, {"a": 2, "b": [0.1]})
    path.write_text("{")
    with pytest.raises(ValidationError, match="not a readable JSON object"):
        _run.record_options(path, {"a": 1})


def test_record_options_fills_in_what_older_records_lack(tmp_path):
    path = tmp_path / "options.json"
    path.write_text(json.dumps({"a": 1}))
    _run.record_options(path, {"a": 1, "new": 3}, defaults={"new": 3})
    with pytest.raises(ValidationError, match="other options"):
        _run.record_options(path, {"a": 1, "new": 4}, defaults={"new": 3})


@given(records, records)
def test_record_options_accepts_exactly_the_recorded_options(tmp_path_factory, a, b):
    path = tmp_path_factory.mktemp("options") / "options.json"
    _run.record_options(path, a)
    # only the present options are compared: a record may hold more
    if all(name in a and a[name] == value for name, value in b.items()):
        _run.record_options(path, b)
    else:
        with pytest.raises(ValidationError, match="other options"):
            _run.record_options(path, b)


def test_output_lock_refuses_a_second_holder(tmp_path):
    out = tmp_path / "out"
    with _run.output_lock(out):
        assert out.is_dir()
        # a second process, as a second invocation would be
        code = (
            "import sys; from pathlib import Path; from polyequil import _run\n"
            "from polyequil.errors import FormatError, ValidationError\n"
            "try:\n"
            f"    with _run.output_lock(Path({str(out)!r})): sys.exit(0)\n"
            "except ValidationError as exc:\n"
            "    print(exc); sys.exit(3)\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        assert done.returncode == 3 and "another" in done.stdout
    with _run.output_lock(out):  # released on leaving
        pass


def _failing_flock(error):
    """A stand-in for fcntl.flock that raises ``error`` when asked to lock."""

    def flock(handle, operation):
        if operation != fcntl.LOCK_UN:
            raise error

    return flock


def test_regression_D075_a_lock_the_filesystem_refuses_is_a_validation_error(
    tmp_path, monkeypatch
):
    """D-075: flock failing with ENOLCK (NFS) or ENOSYS (Lustre) escaped
    output_lock as a bare OSError; it is a ValidationError naming the
    directory. The nearby edge: a held lock still says so."""
    out = tmp_path / "out"
    for code in (errno.ENOLCK, errno.ENOSYS):
        monkeypatch.setattr(fcntl, "flock", _failing_flock(OSError(code, "no")))
        with (
            pytest.raises(ValidationError, match=r"cannot lock .*out"),
            _run.output_lock(out),
        ):
            pass
    monkeypatch.setattr(fcntl, "flock", _failing_flock(BlockingIOError()))
    with (
        pytest.raises(ValidationError, match="another invocation"),
        _run.output_lock(out),
    ):
        pass


@example(errno.ENOLCK)
@given(st.sampled_from(sorted(errno.errorcode)))
def test_output_lock_raises_only_validation_errors(tmp_path_factory, code):
    out = tmp_path_factory.mktemp("lock") / "out"
    original = fcntl.flock
    fcntl.flock = _failing_flock(OSError(code, os.strerror(code)))
    try:
        with (
            pytest.raises(ValidationError, match=re.escape(str(out))),
            _run.output_lock(out),
        ):
            pass
    finally:
        fcntl.flock = original


# ============================================================
# finite_or_null: a non-finite statistic in a strict record (D-084)
# ============================================================


def test_finite_or_null_keeps_a_number_and_names_an_infinity():
    assert _run.finite_or_null(-2.5, "why") == (-2.5, None)
    assert _run.finite_or_null(float("inf"), "zero error") == (None, "+inf: zero error")
    assert _run.finite_or_null(-np.inf, "zero error") == (None, "-inf: zero error")
    with pytest.raises(ValidationError, match="nan"):
        _run.finite_or_null(float("nan"), "zero error")


@given(st.floats(allow_nan=False), st.text(min_size=1, max_size=20))
@example(float("inf"), "zero error")
@example(-0.0, "zero error")
def test_finite_or_null_writes_strict_json_and_keeps_the_sign(value, reason):
    """The pair is strict JSON, and the value or the status's sign gives the
    number back."""
    number, status = _run.finite_or_null(value, reason)
    pair = strict_json(json.dumps([number, status], allow_nan=False))
    if np.isfinite(value):
        assert pair == [value, None]
    else:
        assert pair[0] is None and pair[1] == f"{value:+}: {reason}"
    assert _run.from_finite_or_null(*pair) == value  # the inverse


def test_from_finite_or_null_refuses_a_pair_no_record_holds():
    """A null without a signed status, or a number with one, is a FormatError
    that names the pair."""
    assert _run.from_finite_or_null(None, "-inf: zero error") == -np.inf
    for pair in [(None, None), (None, "inf: why"), (None, "zero"), (1.0, "+inf: x")]:
        with pytest.raises(FormatError, match=re.escape(repr(pair[1]))):
            _run.from_finite_or_null(*pair)


# ----- usage_errors (shared by melts.driver.set_directories and the study) -----


def test_usage_errors_turns_a_usage_error_into_a_validation_error(capsys):
    ap = argparse.ArgumentParser(prog="cmd")
    ap.add_argument("--n", type=int)
    match = r"^here: cmd: error: argument --n"
    with pytest.raises(ValidationError, match=match), _run.usage_errors("here"):
        ap.parse_args(["--n", "x"])
    assert capsys.readouterr().err == ""  # the usage text is not printed
    with _run.usage_errors("here"):
        assert ap.parse_args(["--n", "3"]).n == 3


@given(argv=st.lists(st.sampled_from(["--n", "3", "x", "-h", "--m"]), max_size=4))
@example(argv=["--n"])
def test_usage_errors_parses_or_refuses_as_argparse_does(argv):
    ap = argparse.ArgumentParser(prog="cmd", add_help=False)
    ap.add_argument("--n", type=int)
    try:
        expected = ap.parse_args(argv)
    except SystemExit:
        expected = None
    if expected is None:
        match = r"^where: cmd: error: "
        with pytest.raises(ValidationError, match=match), _run.usage_errors("where"):
            ap.parse_args(argv)
    else:
        with _run.usage_errors("where"):
            assert ap.parse_args(argv) == expected


# ============================================================
# running LAMMPS: one finished-run rule, the exit status, SIGTERM
# ============================================================

STATUS = "status.json"
CLOSED = "Loop time of 1 on 1 procs\nTotal wall time: 0:00:01\n"


@example(prefix=b"", closed=True, output=True, status=3, required=False)  # D-240
@example(  # D-242: the closing line drawn as the prefix
    prefix=b"Total wall time",
    closed=False,
    output=True,
    status="absent",
    required=False,
)
@example(prefix=b"\xff" * 2000, closed=True, output=True, status=0, required=True)
@given(
    prefix=st.binary(max_size=3000),
    closed=st.booleans(),
    output=st.booleans(),
    status=st.sampled_from(["absent", None, 0, 1, 3, -15]),
    required=st.booleans(),
)
def test_a_run_is_finished_exactly_by_the_one_rule(
    tmp_path_factory, prefix, closed, output, status, required
):
    """Generalizes D-240 and D-241: LAMMPS's closing line at the end of the
    log, every output non-empty, and exit status 0 recorded (or, where the
    command allows runs made before the status was kept, none recorded); a
    log that is not UTF-8 is judged, not raised on."""
    run = tmp_path_factory.mktemp("run")
    data = prefix + (CLOSED.encode() if closed else b"")
    (run / "log.lammps").write_bytes(data)
    closed = _run.CLOSING_LINE in data[-_run.LOG_TAIL :]  # D-242: the bytes decide
    (run / "final.restart").write_text("restart" if output else "")
    if status != "absent":
        _run.write_json(run / STATUS, {"exit_status": status, "seed": 4})
    expected = (
        closed and output and (status == 0 or (status == "absent" and not required))
    )
    finished = _run.finished_run(
        run, STATUS, outputs=("final.restart",), status_required=required
    )
    assert finished is expected


def test_a_run_without_a_log_or_with_a_closing_line_far_from_its_end_is_unfinished(
    tmp_path,
):
    assert not _run.finished_run(tmp_path, STATUS)
    (tmp_path / "log.lammps").write_text(CLOSED + "x" * _run.LOG_TAIL)
    assert not _run.finished_run(tmp_path, STATUS)
    (tmp_path / "log.lammps").write_text("x" * _run.LOG_TAIL + CLOSED)
    assert _run.finished_run(tmp_path, STATUS)


def test_run_lammps_records_the_exit_status_and_keeps_the_record(tmp_path, caplog):
    """The record says None while LAMMPS runs, then its exit status."""
    _run.write_json(tmp_path / "seeds.json", {"seed": 4})
    seen = (
        "open('seen.json', 'w').write(open('seeds.json').read()); raise SystemExit(3)"
    )
    status = _run.run_lammps(tmp_path, [sys.executable, "-c", seen], "seeds.json")
    assert status == 3
    assert json.loads((tmp_path / "seen.json").read_text()) == {
        "seed": 4, "exit_status": None,
    }  # fmt: skip
    assert _run.read_json(tmp_path / "seeds.json") == {"seed": 4, "exit_status": 3}
    assert f"{tmp_path}: LAMMPS exited with status 3" in caplog.text


def test_run_lammps_that_cannot_start_records_no_success(tmp_path, caplog):
    run = tmp_path / "run"
    assert _run.run_lammps(run, [str(tmp_path / "no_such_lmp")], STATUS) is None
    assert "cannot start LAMMPS" in caplog.text
    assert _run.read_json(run / STATUS) == {"exit_status": None}


@example(name="./lmp")
@given(st.sampled_from(["./lmp", "bin/lmp", "lmp", "../x/lmp"]))
def test_a_lammps_command_with_a_directory_becomes_absolute(name):
    """Generalizes D-107 (moved here from tests/test_power_analysis_driver.py
    with the function): a command with a directory part is resolved; a bare
    name is left to PATH, as the shell would."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder) / "a" / "b"
        executable = (root / name).resolve()
        executable.parent.mkdir(parents=True, exist_ok=True)
        root.mkdir(parents=True, exist_ok=True)
        executable.write_text("#!/bin/sh\n")
        executable.chmod(0o755)
        before = Path.cwd()
        os.environ["PATH"] = f"{executable.parent}{os.pathsep}{os.environ['PATH']}"
        os.chdir(root)
        try:
            command = _run.absolute_command(f"{name} -sf opt")
        finally:
            os.chdir(before)
            os.environ["PATH"] = os.environ["PATH"].split(os.pathsep, 1)[1]
    words = command.split()
    assert words[1:] == ["-sf", "opt"]
    assert words[0] == (str(executable) if "/" in name else name)


@pytest.mark.parametrize("lammps", ["", "  ", "./no_such_lmp", "no_such_lmp_x"])
def test_absolute_command_refuses_a_lammps_that_is_not_found(lammps):
    with pytest.raises(ValidationError, match="LAMMPS not found"):
        _run.absolute_command(lammps)


@pytest.fixture
def harmless_sigterm():
    """Keep a SIGTERM sent by the test from ending pytest, whatever happens."""
    before = signal.signal(signal.SIGTERM, lambda *_: None)
    yield before
    signal.signal(signal.SIGTERM, before)


SLEEPER = "import os, time; open('pid', 'w').write(str(os.getpid())); time.sleep(60)"


def _signal_while_running(
    first: Path, second: Path, done: list[Future[int | None]]
) -> None:
    """Queue two sleeping runs on one worker; SIGTERM once the first started."""
    sleeper = [sys.executable, "-c", SLEEPER]
    with ThreadPoolExecutor(max_workers=1) as pool:
        done += [pool.submit(_run.run_lammps, r, sleeper, STATUS)
                 for r in (first, second)]  # fmt: skip
        for _ in range(400):  # until the first LAMMPS has started (20 s)
            if (first / "pid").exists() and (first / "pid").read_text():
                break
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)  # not reached: the handler raises


def test_regression_D125_sigterm_stops_the_running_lammps_and_exits_143(
    tmp_path, harmless_sigterm
):
    """D-125: SIGTERM ended the command at once and left its LAMMPS runs
    running. Under stop_on_sigterm the running ones are terminated, the
    queued ones never start, and the command exits with 128 + 15."""
    first, second = tmp_path / "a", tmp_path / "b"
    done: list[Future[int | None]] = []
    with pytest.raises(SystemExit) as stopped, _run.stop_on_sigterm():
        _signal_while_running(first, second, done)
    assert stopped.value.code == 128 + signal.SIGTERM
    assert [d.result() for d in done] == [-signal.SIGTERM, None]
    assert _run.read_json(first / STATUS) == {"exit_status": -signal.SIGTERM}
    assert not (second / "pid").exists()
    assert signal.getsignal(signal.SIGTERM) is not _run._on_stop


# ----- D-245: the stop reaches the run's whole process group -----

STOP_SIGNALS = _run.STOP_SIGNALS


@contextlib.contextmanager
def _harmless_stop_signals() -> Iterator[None]:
    """Keep a stop signal the test sends from ending pytest, whatever happens."""
    before = {s: signal.signal(s, lambda *_: None) for s in STOP_SIGNALS}
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def _signal_once_started(
    pool: ThreadPoolExecutor,
    run: Path,
    wrapper: list[str],
    signum: int,
    delay: float,
    done: list[Future[int | None]],
) -> None:
    """Submit the wrapper's run; signal this process once the grandchild runs."""
    done.append(pool.submit(_run.run_lammps, run, wrapper, STATUS))
    for _ in range(400):  # until the grandchild has started (20 s)
        if (run / "pids").exists():
            break
        time.sleep(0.05)
    time.sleep(delay)
    os.kill(os.getpid(), signum)
    for _ in range(100):  # not ended: the handler raises, whichever thread
        time.sleep(0.05)  # took the signal (D-348)


def _stop_a_wrapped_run(
    folder: Path, signum: int, delay: float, mode: str, grace: float = _run.STOP_GRACE
) -> tuple[object, int | None, int]:
    """Start the wrapper through run_lammps in a worker, send ``signum`` to
    this process ``delay`` s after the grandchild started; return the exit
    code, the run's exit status and the grandchild's pid."""
    run = folder / "run"
    wrapper = [str(no_exec_wrapper(folder / "wrap")), mode]
    done: list[Future[int | None]] = []
    with _harmless_stop_signals(), ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(SystemExit) as stopped, _run.stop_on_sigterm(grace):
            _signal_once_started(pool, run, wrapper, signum, delay, done)
        status = done[0].result(timeout=30)
    return stopped.value.code, status, int((run / "pids").read_text().split()[1])


def _kill_if_alive(pid: int) -> None:
    if _alive(pid):
        os.kill(pid, signal.SIGKILL)


def test_regression_D245_a_wrappers_lammps_is_stopped_with_it(tmp_path):
    """D-245: SIGTERM reached only the process run_lammps started, so the
    LAMMPS of a wrapper that does not exec kept running. The whole process
    group is stopped now, and it is gone when the command exits."""
    grandchild = 0
    try:
        code, status, grandchild = _stop_a_wrapped_run(
            tmp_path, signal.SIGTERM, 0.0, "plain"
        )
        assert not _alive(grandchild), "the wrapper's LAMMPS outlived the stop"
        assert code == 128 + signal.SIGTERM
        assert status == -signal.SIGTERM
    finally:
        if grandchild:
            _kill_if_alive(grandchild)


@settings(max_examples=6, deadline=None)
@given(
    st.sampled_from(STOP_SIGNALS),
    st.floats(0.0, 0.2),
    st.sampled_from(["plain", "ignore"]),
)
@example(signum=signal.SIGTERM, delay=0.0, mode="plain")  # the D-245 repro
@example(signum=signal.SIGINT, delay=0.0, mode="ignore")  # escalation to SIGKILL
def test_every_stop_signal_ends_the_whole_group_in_bounded_time(signum, delay, mode):
    """Generalizes D-245 over the stop signals and the moment they come: the
    signal reaches every process of the run, a run that ignores it is killed
    after the grace period, and nothing of the group is left at the exit."""
    grandchild = 0
    with tempfile.TemporaryDirectory() as folder:
        try:
            start = time.monotonic()
            code, status, grandchild = _stop_a_wrapped_run(
                Path(folder), signum, delay, mode, grace=0.5
            )
            assert not _alive(grandchild)
            assert code == 128 + signum
            assert status == (-signal.SIGKILL if mode == "ignore" else -signum)
            assert time.monotonic() - start < 20
        finally:
            if grandchild:
                _kill_if_alive(grandchild)


def test_an_ignored_stop_signal_stays_ignored():
    """Under nohup SIGHUP is ignored; the stop keeps it so (and SIGINT)."""
    before = {s: signal.signal(s, signal.SIG_IGN) for s in STOP_SIGNALS[1:]}
    try:
        with _run.stop_on_sigterm():
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
            assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
            assert signal.getsignal(signal.SIGTERM) is _run._on_stop
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


# D-349: the handler started the reaper thread. On 3.11 and 3.12 a new
# thread's bootstrap takes threading._shutdown_locks_lock, which the main
# thread holds inside Thread._stop() (every join of an ended thread): a
# signal handled there hung the command for good. The script holds that
# lock and signals itself; it must exit 128 + signal, not hang.
SHUTDOWN_LOCK_SIGNAL = """import os, signal, sys, threading, time
from polyequil import _run
signum = int(sys.argv[1])
lock = getattr(threading, "_shutdown_locks_lock", None) or threading.Lock()
with _run.stop_on_sigterm():
    with lock:
        os.kill(os.getpid(), signum)
        for _ in range(100):
            time.sleep(0.05)
print("not stopped")
"""


def _signal_holding_the_shutdown_lock(folder: Path, signum: int) -> int | None:
    """Run SHUTDOWN_LOCK_SIGNAL; return its exit status, None if it hung."""
    path = folder / "shutdown_lock.py"
    path.write_text(SHUTDOWN_LOCK_SIGNAL)
    child = subprocess.Popen([sys.executable, str(path), str(int(signum))], cwd=REPO)
    try:
        return child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        return None
    finally:
        child.kill()
        child.wait()


def test_regression_D349_a_stop_inside_a_threads_join_does_not_hang(tmp_path):
    """D-349: on 3.11 and 3.12 the handler's Thread.start() waited for the
    shutdown lock its own thread held, so the command never exited."""
    status = _signal_holding_the_shutdown_lock(tmp_path, signal.SIGTERM)
    assert status is not None, "the stop hung on threading._shutdown_locks_lock"
    assert status == 128 + signal.SIGTERM


@settings(max_examples=4, deadline=None)
@given(st.sampled_from(STOP_SIGNALS))
@example(signum=signal.SIGTERM)  # the D-349 repro
def test_every_stop_signal_exits_while_a_join_holds_the_shutdown_lock(signum):
    """Generalizes D-349 to every stop signal: the handler starts no thread."""
    with tempfile.TemporaryDirectory() as folder:
        status = _signal_holding_the_shutdown_lock(Path(folder), signum)
    assert status == 128 + signum


# D-362: a stop signal handled while the main thread writes to stderr. The
# handler's own message re-entered the stream's BufferedWriter, whose
# RuntimeError replaced the stop. The raw stream below raises the signal
# from inside such a write; the script must exit 128 + signal, for the
# commands' handler and for the melt driver's.
STDERR_SIGNAL = """import io, signal, sys
from polyequil import _run
from polyequil.melts import driver
signum, which = int(sys.argv[1]), sys.argv[2]
_run.configure_logging(0)  # as every command does: warnings to stderr
session = driver._Session(None)
handler = session.on_signal if which == "melt" else _run._on_stop
class Raw(io.RawIOBase):
    armed = True
    def writable(self):
        return True
    def write(self, data):
        if Raw.armed:
            Raw.armed = False
            signal.raise_signal(signum)  # handled here, inside the write
        return len(data)
with _run.stop_on_sigterm(handler=handler):
    sys.stderr = io.TextIOWrapper(io.BufferedWriter(Raw()), write_through=True)
    sys.stderr.write("the main thread writes to stderr\\n")
    sys.stderr.flush()
    sys.stderr = sys.__stderr__
sys.exit(128 + signum if session.signals else 3)
"""


def _signal_inside_a_write(folder: Path, signum: int, which: str) -> int | None:
    """Run STDERR_SIGNAL; return its exit status, None if it hung."""
    path = folder / "stderr_signal.py"
    path.write_text(STDERR_SIGNAL)
    child = subprocess.Popen(
        [sys.executable, str(path), str(int(signum)), which], cwd=REPO,
        stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        return child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        return None
    finally:
        child.kill()
        child.wait()


@pytest.mark.parametrize("which", ["commands", "melt"])
def test_regression_D362_a_stop_inside_a_write_to_stderr_still_exits(tmp_path, which):
    """D-362: the handler's message to stderr raised RuntimeError (reentrant
    call) when the signal came inside the main thread's own write, and the
    command exited 1 with a traceback instead of 143."""
    status = _signal_inside_a_write(tmp_path, signal.SIGTERM, which)
    assert status == 128 + signal.SIGTERM


@settings(max_examples=4, deadline=None)
@given(st.sampled_from(STOP_SIGNALS), st.sampled_from(["commands", "melt"]))
@example(signum=signal.SIGTERM, which="melt")  # the D-362 repro
def test_every_stop_signal_inside_a_write_to_stderr_exits(signum, which):
    """Generalizes D-362 to every stop signal and both handlers."""
    with tempfile.TemporaryDirectory() as folder:
        status = _signal_inside_a_write(Path(folder), signum, which)
    assert status == 128 + signum


# D-363: the melt handler's message when stderr is dead: a terminal that
# hung up (EIO), a pipe without a reader (EPIPE), a closed file
# (ValueError). Nothing but the stop may reach the main thread. The script
# reports what came out of the block on stdout and leaves with os._exit,
# as Python may exit 120 when it cannot flush a dead stderr.
DEAD_STDERR_SIGNAL = """import errno, io, os, signal, sys
from polyequil import _run
from polyequil.melts import driver
signum, kind = int(sys.argv[1]), sys.argv[2]
ERRORS = {
    "eio": lambda: OSError(errno.EIO, "Input/output error"),
    "epipe": lambda: BrokenPipeError(errno.EPIPE, "Broken pipe"),
    "closed": lambda: ValueError("I/O operation on closed file."),
}
session = driver._Session(None)
class Dead(io.RawIOBase):
    def writable(self):
        return True
    def write(self, data):
        raise ERRORS[kind]()
sys.stderr = io.TextIOWrapper(io.BufferedWriter(Dead()), write_through=True)
try:
    with _run.stop_on_sigterm(handler=session.on_signal):
        signal.raise_signal(signum)
    outcome = "stopped" if session.signals == [signum] else f"{session.signals}"
except BaseException as exc:
    outcome = f"raised {exc!r}"
os.write(1, outcome.encode())
os._exit(0)
"""


def _signal_with_a_dead_stderr(folder: Path, signum: int, kind: str) -> str | None:
    """Run DEAD_STDERR_SIGNAL; return what it reported, None if it hung."""
    path = folder / "dead_stderr.py"
    path.write_text(DEAD_STDERR_SIGNAL)
    child = subprocess.Popen(
        [sys.executable, str(path), str(int(signum)), kind], cwd=REPO,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        out, _ = child.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        return None
    finally:
        child.kill()
        child.wait()
    return out.decode()


def test_regression_D363_a_hangup_with_a_dead_terminal_is_only_a_stop(tmp_path):
    """D-363: SIGHUP with stderr a terminal that hung up: the melt handler's
    message raised OSError(EIO) into the main thread, in place of the stop."""
    outcome = _signal_with_a_dead_stderr(tmp_path, signal.SIGHUP, "eio")
    assert outcome == "stopped", outcome


@settings(max_examples=4, deadline=None)
@given(st.sampled_from(STOP_SIGNALS), st.sampled_from(["eio", "epipe", "closed"]))
@example(signum=signal.SIGHUP, kind="eio")  # the D-363 repro
def test_every_stop_signal_with_a_dead_stderr_is_only_a_stop(signum, kind):
    """Generalizes D-363 over the stop signals and the ways stderr is dead."""
    with tempfile.TemporaryDirectory() as folder:
        outcome = _signal_with_a_dead_stderr(Path(folder), signum, kind)
    assert outcome == "stopped", outcome


# D-364: with a handler that returns (the melt driver's), a stop that came
# after a worker raised was handled while the pool waited for its threads,
# and a run that ignored it was never killed. The script reports the
# seconds from the signal to the end of the block.
AFTER_A_RAISE = """import os, signal, sys, threading, time
from pathlib import Path
from polyequil import _run
from polyequil.melts import driver
folder, signum, which = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
session = driver._Session(None)
handler = session.on_signal if which == "melt" else _run._on_stop
IGNORES = ("import os, signal, time\\n"
           f"for s in {tuple(int(s) for s in _run.STOP_SIGNALS)!r}:\\n"
           "    signal.signal(s, signal.SIG_IGN)\\n"
           "open('pid.tmp', 'w').write(str(os.getpid()))\\n"
           "os.replace('pid.tmp', 'pid')\\ntime.sleep(25)")
raised = threading.Event()
def work(item):
    if item == 0:
        time.sleep(0.5)
        raised.set()
        raise ValueError("a replica failed")
    return session.call([sys.executable, "-c", IGNORES], cwd=folder)
sent = []
def send():
    for _ in range(400):  # until the child ignores the signal (20 s)
        if (folder / "pid").exists():
            break
        time.sleep(0.05)
    raised.wait(20)
    time.sleep(0.5)  # the main thread has left the wait for the results
    sent.append(time.monotonic())
    os.kill(os.getpid(), signum)
threading.Thread(target=send, daemon=True).start()
try:
    with _run.stop_on_sigterm(0.5, handler=handler):
        _run.map_runs(work, [0, 1], 2)
except (ValueError, SystemExit):
    pass
print(f"{time.monotonic() - sent[0]:.2f}", flush=True)
"""


def _signal_after_a_raise(folder: Path, signum: int, which: str) -> float:
    """Run AFTER_A_RAISE; return the seconds from the signal to the block's end."""
    path = folder / "after_a_raise.py"
    path.write_text(AFTER_A_RAISE)
    child = subprocess.Popen(
        [sys.executable, str(path), str(folder), str(int(signum)), which],
        cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        out, _ = child.communicate(timeout=40)
    finally:
        child.kill()
        child.wait()
        if (folder / "pid").exists():
            _kill_if_alive(int((folder / "pid").read_text()))
    return float(out)


def test_regression_D364_a_stop_after_a_workers_exception_still_kills(tmp_path):
    """D-364: the block was left 23 s after the signal, when the child that
    ignored SIGTERM ended by itself, not after the 0.5 s grace period."""
    took = _signal_after_a_raise(tmp_path, signal.SIGTERM, "melt")
    assert took < 10, f"left the block {took} s after the signal"


@settings(max_examples=2, deadline=None)
@given(st.sampled_from(STOP_SIGNALS), st.sampled_from(["melt", "commands"]))
@example(signum=signal.SIGTERM, which="melt")  # the D-364 repro
def test_every_stop_after_a_workers_exception_is_bounded(signum, which):
    """Generalizes D-364 over the stop signals and both handlers: a run that
    ignores the signal is killed after the grace period."""
    with tempfile.TemporaryDirectory() as folder:
        took = _signal_after_a_raise(Path(folder), signum, which)
    assert took < 10, f"left the block {took} s after the signal"


# The review's S1: a later signal reaches the groups of the first one's runs,
# even a group whose leader has ended (run_lammps no longer lists it).
LEADER_DIES = """import signal, subprocess, sys, time
grandchild = subprocess.Popen([sys.executable, "-c",
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "open('ready', 'w').close(); time.sleep(60)"])
open("grandchild", "w").write(str(grandchild.pid))
time.sleep(60)
"""


def test_a_later_signal_reaches_a_group_whose_leader_has_ended(tmp_path):
    """The leader dies of SIGTERM, its child ignores SIGTERM; a SIGINT after
    that ends the child at once, not at the SIGKILL after the grace."""
    run, grandchild = tmp_path / "run", 0
    leader = [*script(tmp_path / "leader", LEADER_DIES)]
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        _harmless_stop_signals(),
        _run.stop_on_sigterm(grace=15.0),
    ):
        try:
            done = pool.submit(_run.run_lammps, run, leader, STATUS)
            for _ in range(400):  # until the child has started (20 s)
                if (run / "ready").exists():
                    break
                time.sleep(0.05)
            grandchild = int((run / "grandchild").read_text())
            with pytest.raises(SystemExit):
                signal.raise_signal(signal.SIGTERM)
            assert done.result(timeout=10) == -signal.SIGTERM
            start = time.monotonic()
            signal.raise_signal(signal.SIGINT)  # a later signal: passed on
            for _ in range(100):
                if not _alive(grandchild):
                    break
                time.sleep(0.05)
            assert not _alive(grandchild)
            assert time.monotonic() - start < 5
        finally:
            if grandchild:
                _kill_if_alive(grandchild)


def test_the_grace_period_must_be_positive_and_finite():
    for grace in (0.0, -1.0, float("nan"), float("inf")):
        with (
            pytest.raises(ValidationError, match="grace"),
            _run.stop_on_sigterm(grace=grace),
        ):
            pass


# ----- D-348: the stop is handled whichever thread the kernel picks -----


class _Stop(BaseException):
    """Raised by the test's SIGTERM handler, as SystemExit would be."""


def _stop_map_runs(receiver: str, jobs: int, queued: int) -> tuple[float, int]:
    """Run blocked items through map_runs; send SIGTERM to a worker thread
    (``receiver="worker"``, as the macOS kernel may pick) or to the main
    thread once ``jobs`` of them run. The handler, like the stop, ends the
    running items and keeps the rest from starting. Return the seconds from
    the signal to the handler, and how many items started."""
    started: list[int] = []
    stopping = threading.Event()
    guard = threading.Lock()
    times: list[float] = []

    def handler(signum: int, frame: object) -> None:
        times.append(time.monotonic())
        stopping.set()
        raise _Stop(signum)

    def work(item: int) -> int:
        with guard:
            if stopping.is_set():  # as run_lammps starts nothing once stopping
                return item
            started.append(item)
            last = len(started) == jobs
        if last:
            main = threading.main_thread().ident
            target = threading.get_ident() if receiver == "worker" else main
            assert target is not None
            time.sleep(0.2)  # the main thread is waiting for the first result
            times.append(time.monotonic())
            signal.pthread_kill(target, signal.SIGTERM)
        stopping.wait(20)  # stands for a LAMMPS run that the stop ends
        return item

    before = signal.signal(signal.SIGTERM, handler)
    try:
        with pytest.raises(_Stop):
            _run.map_runs(work, list(range(jobs + queued)), jobs)
    finally:
        stopping.set()
        signal.signal(signal.SIGTERM, before)
    return times[1] - times[0], len(started)


def test_regression_D348_a_sigterm_a_worker_thread_took_stops_the_command(tmp_path):
    """D-348: with SIGTERM delivered to a thread that runs LAMMPS (macOS may
    pick it), the main thread, blocked in Executor.map, handled it only
    when a run ended: hours. It is handled within a second now."""
    took, started = _stop_map_runs("worker", 1, 1)
    assert took < 5, f"the signal waited {took:.1f} s for the main thread"
    assert started == 1


@settings(max_examples=10, deadline=None)
@given(st.sampled_from(["worker", "main"]), st.integers(1, 3), st.integers(0, 3))
@example(receiver="worker", jobs=1, queued=1)  # the D-348 repro
def test_a_stop_reaches_the_main_thread_and_cancels_what_is_queued(
    receiver, jobs, queued
):
    """Generalizes D-348 over the receiving thread and the queue."""
    took, started = _stop_map_runs(receiver, jobs, queued)
    assert took < 5
    assert started == jobs


# The four commands that run LAMMPS for a set, with what a small set needs.
COMMANDS = {
    "polyequil.orientational_susceptibility.driver": [],
    "polyequil.isothermal_compressibility.driver": [
        "--discard",
        "1",
        "--run-time",
        "2",
    ],
    "polyequil.power_analysis.driver": [],
    "polyequil.artifact_response.driver": [],
}
SLEEPING_LAMMPS = """import os, sys, time
if "-h" in sys.argv:
    sys.exit(0)
open(os.path.join(os.environ["FAKE_PIDS"], str(os.getpid())), "w").close()
time.sleep(60)
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("module", COMMANDS)
def test_every_command_stops_its_lammps_runs_on_sigterm(tmp_path, module):
    """Generalizes D-125 to the four commands, as SLURM's signal reaches them."""
    set_dir = make_run_set(tmp_path / "set")
    write_power_parent_logs(set_dir)
    pids = tmp_path / "pids"
    pids.mkdir()
    fake = script(tmp_path / "fake_lammps", SLEEPING_LAMMPS)
    command = [sys.executable, "-m", module, str(set_dir), "--lammps", fake[0]]
    command += ["--jobs", "2", *COMMANDS[module]]
    err = tmp_path / "stderr.txt"
    with err.open("w") as stderr:  # not a pipe: a LAMMPS left behind holds it
        driver = subprocess.Popen(
            command, env={**os.environ, "FAKE_PIDS": str(pids)},
            stdout=subprocess.DEVNULL, stderr=stderr,
        )  # fmt: skip
    started: list[int] = []
    try:
        for _ in range(600):  # until two runs have started (30 s)
            started = [int(p.name) for p in pids.iterdir()]
            if len(started) == 2 or driver.poll() is not None:
                break
            time.sleep(0.05)
        assert len(started) == 2, err.read_text()
        driver.send_signal(signal.SIGTERM)
        assert driver.wait(timeout=30) == 128 + signal.SIGTERM, err.read_text()
        for _ in range(100):
            if not any(map(_alive, started)):
                break
            time.sleep(0.05)
        assert not any(map(_alive, started))
    finally:
        driver.kill()
        for pid in started:
            if _alive(pid):
                os.kill(pid, signal.SIGKILL)


# What each command needs of a run besides the shared rule, where its runs
# record the exit status, and whether a run with no record (made before the
# status was kept) is finished: not for power-analysis, whose runs always
# recorded it (D-112).
DRIVER_RUNS = {
    "orientational_susceptibility": (STATUS, True, {}),
    "isothermal_compressibility": (STATUS, True, {}),
    "power_analysis": ("seeds.json", False, {"final.restart": "restart"}),
    "artifact_response": ("seeds.json", True, {
        "final.restart": "restart", "final.data": "data",
        "log.lammps": "".join(f"polyequil-artifacts: {s}\n"
                              for s in ("capped stage", "free stage", "production")),
    }),
}  # fmt: skip


@example(command="isothermal_compressibility", status=3)  # D-106: "Loop time of"
@example(command="orientational_susceptibility", status="absent")
@given(st.sampled_from(sorted(DRIVER_RUNS)), st.sampled_from([0, 3, None, "absent"]))
def test_regression_D106_every_command_judges_a_run_by_the_one_rule(command, status):
    """D-106: the finished-run check was written four times with four rules
    (log tail; files and stage marks; exit status; "Loop time of"). Each
    command's run, otherwise complete, is finished exactly with status 0, or
    with no record where the command keeps runs made before it."""
    driver = importlib.import_module(f"polyequil.{command}.driver")
    record, legacy_kept, files = DRIVER_RUNS[command]
    with tempfile.TemporaryDirectory() as folder:
        run = Path(folder)
        for name, text in files.items():
            (run / name).write_text(text)
        with (run / "log.lammps").open("a") as log:
            log.write("Loop time of 1 on 1 procs\nTotal wall time: 0:00:01\n")
        if status != "absent":
            _run.write_json(run / record, {"exit_status": status})
        expected = status == 0 or (status == "absent" and legacy_kept)
        assert driver._finished(run) is expected


# ----- the record and the command line (D-243, D-244, D-246) -----

UNREADABLE = ['{"exit_sta', "", "[0]", '"0"', '{"exit_status": false}',
              '{"exit_status": 0.0}', '{"exit_status": "0"}']  # fmt: skip


@pytest.mark.parametrize("text", UNREADABLE)
def test_regression_D243_a_record_that_cannot_be_read_is_not_finished(
    tmp_path, caplog, text
):
    """D-243: a status.json that exists but holds no integer status was read
    as a missing one, and the run, with a complete log, taken as finished.
    Only a missing record is a run made before the status was kept; the
    file is named in the log."""
    (tmp_path / "log.lammps").write_text(CLOSED)
    (tmp_path / STATUS).write_text(text)
    assert not _run.finished_run(tmp_path, STATUS)
    assert str(tmp_path / STATUS) in caplog.text
    (tmp_path / STATUS).unlink()
    assert _run.finished_run(tmp_path, STATUS)  # the nearby edge: missing


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
def test_regression_D243_a_record_that_cannot_be_opened_is_not_finished(tmp_path):
    (tmp_path / "log.lammps").write_text(CLOSED)
    _run.write_json(tmp_path / STATUS, {"exit_status": 3})
    (tmp_path / STATUS).chmod(0)
    try:
        assert not _run.finished_run(tmp_path, STATUS)
    finally:
        (tmp_path / STATUS).chmod(0o644)


@example(value=False)
@example(value=0.0)
@given(
    st.one_of(
        st.integers(-300, 300), st.booleans(), st.floats(allow_nan=False),
        st.text(max_size=3), st.none(), st.lists(st.integers(), max_size=2),
    )
)  # fmt: skip
def test_a_recorded_status_is_finished_exactly_when_it_is_the_integer_0(value):
    """Generalizes D-243: a JSON false or 0.0 is not exit status 0."""
    with tempfile.TemporaryDirectory() as folder:
        run = Path(folder)
        (run / "log.lammps").write_text(CLOSED)
        _run.write_json(run / STATUS, {"exit_status": value})
        expected = type(value) is int and value == 0
        assert _run.finished_run(run, STATUS) is expected


def test_regression_D244_a_symlinked_program_keeps_its_own_path(tmp_path):
    """D-244: ./lmp, a link to ./real, became <dir>/real, another program
    for one that reads its own path (a venv's python). The path is made
    absolute without following the link."""
    (tmp_path / "real").write_text("#!/bin/sh\n")
    (tmp_path / "real").chmod(0o755)
    (tmp_path / "lmp").symlink_to(tmp_path / "real")
    before = Path.cwd()
    os.chdir(tmp_path)
    try:
        command = _run.absolute_command("./lmp -sf opt")
    finally:
        os.chdir(before)
    assert command.split() == [os.path.abspath(tmp_path / "lmp"), "-sf", "opt"]


@example(launcher=["mpirun", "-np", "4"])
@given(st.sampled_from([[], ["mpirun", "-np", "4"], ["env"], ["srun", "-n", "2"]]))
def test_regression_D246_a_launched_program_is_made_absolute(launcher):
    """D-246: in "mpirun -np 4 ./lmp" only mpirun was checked, and ./lmp
    stayed relative to the caller's directory. Every word that names an
    executable by a path is made absolute; the launcher and its options
    are kept as they are."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for name in ("lmp", "mpirun", "srun"):
            (root / name).write_text("#!/bin/sh\n")
            (root / name).chmod(0o755)
        before, path = Path.cwd(), os.environ["PATH"]
        os.environ["PATH"] = f"{root}{os.pathsep}{path}"
        os.chdir(root)
        try:
            words = [*launcher, "./lmp", "-k", "on"]
            command = _run.absolute_command(shlex.join(words))
            program = os.path.join(os.getcwd(), "lmp")  # the caller's directory
        finally:
            os.chdir(before)
            os.environ["PATH"] = path
    assert shlex.split(command) == [*launcher, program, "-k", "on"]


def test_regression_D246_a_bad_quote_is_a_validation_error():
    with pytest.raises(ValidationError, match="--lammps"):
        _run.absolute_command("lmp 'x")
