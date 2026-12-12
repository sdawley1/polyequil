"""Tests of the helpers the LAMMPS commands share (polyequil._run)."""

import argparse
import errno
import fcntl
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil import _run, conventions
from polyequil.errors import FormatError, ValidationError
from tests.conftest import strict_json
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
