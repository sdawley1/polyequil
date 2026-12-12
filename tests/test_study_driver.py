"""Tests of the command polyequil-study (polyequil.study.driver).

No SLURM anywhere: sbatch and squeue are stand-ins on PATH (conftest
fake_sbatch) that log their arguments and print job ids.
"""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from unittest import mock

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.study import driver, matrix, slurm
from tests.conftest import FAKE_MELT_LAMMPS, fake_sbatch, make_run_set

TOML_STUDY = """\
[site]
account = "{account}"
modules = []
setup = []

[lammps]
binary = "{binary}"

[study]
runs = "{runs}"
replicas = {replicas}
stages = {stages}

[resources.melt]
time = "1:00:00"
cpus_per_task = 2

[resources.kappa-t]
time = "1:00:00"
cpus_per_task = 2

[resources.chi]
time = "1:00:00"
cpus_per_task = 2

[preparation.crude]
options = []

[[cell]]
model = "kg"
kappa = [0.0, 1.5]
n_beads = {n_beads}
n_chains = {n_chains}
preparation = ["crude"]
options.melt = ["--production-steps", "1000"]
"""


def write_study(tmp_path, *, account="acct", stages=("melt", "kappa-t", "chi"),
                replicas=4, n_beads=50, n_chains=100, binary="/opt/lmp"):  # fmt: skip
    path = tmp_path / "study.toml"
    path.write_text(TOML_STUDY.format(
        account=account, binary=binary, runs=tmp_path / "runs", replicas=replicas,
        stages=json.dumps(list(stages)), n_beads=n_beads, n_chains=n_chains,
    ))  # fmt: skip
    return path


def run(*argv):
    """Run the command; return its exit status (0 if it returned)."""
    try:
        driver.main([str(a) for a in argv])
    except SystemExit as stop:
        return stop.code
    return 0


@pytest.fixture
def slurm_bin(tmp_path, monkeypatch):
    """sbatch and squeue stand-ins first on PATH; returns the sbatch log."""
    directory = fake_sbatch(tmp_path / "bin")
    monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ['PATH']}")
    log = tmp_path / "sbatch.log"
    monkeypatch.setenv("FAKE_SBATCH_LOG", str(log))
    monkeypatch.setenv("FAKE_SQUEUE_JOBS", "")
    for name in ("FAKE_SBATCH_EXIT", "FAKE_SQUEUE_FAIL"):
        monkeypatch.delenv(name, raising=False)
    return log


def calls(log):
    return (
        [json.loads(line) for line in log.read_text().splitlines()]
        if log.exists()
        else []
    )


def finish_melts(study_path, replicas=4):
    """Make every melt set of a study look finished."""
    for job in matrix.jobs(matrix.read_study(study_path)):
        if job.stage == "melt":
            make_run_set(job.set_dir, replicas=range(replicas))


# ============================================================
# example, plan, write
# ============================================================


def test_the_example_is_a_valid_study_with_visible_placeholders(capsys):
    assert run("example") == 0
    text = capsys.readouterr().out
    assert text == driver.EXAMPLE.read_text()
    jobs = matrix.jobs(matrix.study_from_table(tomllib.loads(text)))
    assert len(jobs) == 2 * 2 * 5  # two stiffnesses x two preparations x stages
    assert "CHANGE_ME" in text and "module avail" in text


def test_plan_prints_every_job_and_writes_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("PATH", "")  # neither SLURM nor LAMMPS is needed
    study = write_study(tmp_path)
    assert run("plan", study) == 0
    out = capsys.readouterr().out
    for job in matrix.jobs(matrix.read_study(study)):
        assert job.name in out
    assert "core-hours" in out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["study.toml"]


def test_plan_warns_of_a_time_limit_below_the_estimate(tmp_path, capsys):
    study = write_study(tmp_path, n_chains=10_000)  # 5e5 beads: hours per replica
    assert run("plan", study) == 0
    assert "estimate exceeds" in capsys.readouterr().err


def test_write_writes_the_scripts_the_graph_and_submit_sh(tmp_path, capsys):
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("write", study, "--out", out) == 0
    jobs = matrix.jobs(matrix.read_study(study))
    for job in jobs:
        script = out / job.script
        assert os.access(script, os.X_OK)
        assert script.read_text() == slurm.render(job, matrix.read_study(study), out)
    record = json.loads((out / "study.json").read_text())
    assert [entry["name"] for entry in record["jobs"]] == [j.name for j in jobs]
    assert record["jobs"][1]["depends"] == [jobs[0].name]
    assert (out / "logs").is_dir() and (out / "submit.sh").is_file()
    assert str(out / jobs[0].script) in capsys.readouterr().out


def test_write_warns_of_placeholders(tmp_path, capsys):
    assert run("write", write_study(tmp_path, account="CHANGE_ME"),
               "--out", tmp_path / "jobs") == 0  # fmt: skip
    assert "CHANGE_ME" in capsys.readouterr().err


def test_write_print_shows_one_script_and_writes_nothing(tmp_path, capsys):
    study = write_study(tmp_path)
    name = matrix.jobs(matrix.read_study(study))[1].name
    assert run("write", study, "--out", tmp_path / "jobs", "--print", name) == 0
    out = capsys.readouterr().out
    assert out.startswith("#!/bin/bash\n") and f"--job-name={name}\n" in out
    assert not (tmp_path / "jobs").exists()


def test_a_users_template_is_used(tmp_path):
    template = tmp_path / "mine.slurm"
    template.write_text("#!/bin/bash\n#SBATCH -J @{name}\n@{command}\n")
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("write", study, "--out", out, "--template", template) == 0
    job = matrix.jobs(matrix.read_study(study))[0]
    assert (
        (out / job.script)
        .read_text()
        .startswith(f"#!/bin/bash\n#SBATCH -J {job.name}\n")
    )


@pytest.mark.parametrize("command", ["plan", "write", "submit", "status"])
def test_a_bad_study_is_a_usage_error(tmp_path, capsys, command):
    study = write_study(tmp_path, n_beads=2)
    out = [] if command == "plan" else ["--out", tmp_path / "jobs"]
    assert run(command, study, *out) == 2
    assert "n_beads must be at least 3, got 2" in capsys.readouterr().err


# ============================================================
# submit: dependencies by job id, idempotent
# ============================================================


def test_submit_wires_dependencies_with_the_ids_sbatch_returns(tmp_path, slurm_bin):
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("submit", study, "--out", out) == 0
    jobs = matrix.jobs(matrix.read_study(study))
    made = calls(slurm_bin)
    assert [c[-1] for c in made] == [str(out / job.script) for job in jobs]
    assert made[0] == ["--parsable", str(out / jobs[0].script)]
    assert made[1][:2] == ["--parsable", "--dependency=afterok:1000"]
    assert made[3] == ["--parsable", str(out / jobs[3].script)]  # the second melt
    assert made[4][1] == "--dependency=afterok:1003"
    record = json.loads((out / "jobs.json").read_text())["jobs"]
    assert [record[job.name]["id"] for job in jobs] == [str(1000 + i) for i in range(6)]


def test_a_second_submit_submits_nothing_queued(tmp_path, slurm_bin, monkeypatch):
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("submit", study, "--out", out) == 0
    states = [f"{1000 + i} {'RUNNING' if i == 0 else 'PENDING'}" for i in range(6)]
    monkeypatch.setenv("FAKE_SQUEUE_JOBS", ";".join(states))
    slurm_bin.unlink()
    assert run("submit", study, "--out", out) == 0
    assert calls(slurm_bin) == []


def test_submit_resubmits_exactly_what_is_neither_done_nor_queued(
    tmp_path, slurm_bin, capsys
):
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("submit", study, "--out", out) == 0  # all six; then they "ran"
    finish_melts(study)
    for job in matrix.jobs(matrix.read_study(study)):
        record = matrix.output_file(job)
        if record is not None and job.name != "N50_k1.5_fjc-chi":
            record.parent.mkdir(parents=True)
            record.write_text("{}")
    slurm_bin.unlink()
    assert run("submit", study, "--out", out) == 0
    (call,) = calls(slurm_bin)
    assert call == ["--parsable", str(out / "N50_k1.5_fjc" / "chi.slurm")]
    assert "N50_k1.5_fjc-chi: submitted" in capsys.readouterr().out


def test_a_queued_parent_is_depended_on_by_its_new_children(
    tmp_path, slurm_bin, monkeypatch
):
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("submit", study, "--out", out) == 0
    monkeypatch.setenv("FAKE_SQUEUE_JOBS", "1000 RUNNING")  # the first melt only
    slurm_bin.unlink()
    assert run("submit", study, "--out", out) == 0
    made = calls(slurm_bin)
    assert [c[1] for c in made[:2]] == ["--dependency=afterok:1000"] * 2
    assert made[2] == ["--parsable", str(out / "N50_k1.5_fjc" / "melt.slurm")]


def test_submit_refuses_placeholders(tmp_path, slurm_bin, capsys):
    study = write_study(tmp_path, account="CHANGE_ME")
    assert run("submit", study, "--out", tmp_path / "jobs") == 2
    assert "CHANGE_ME" in capsys.readouterr().err
    assert calls(slurm_bin) == []


def test_submit_without_squeue_refuses_to_guess_unless_forced(
    tmp_path, slurm_bin, monkeypatch, capsys
):
    monkeypatch.setenv("FAKE_SQUEUE_FAIL", "1")
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("submit", study, "--out", out) == 1
    assert "--force" in capsys.readouterr().err and calls(slurm_bin) == []
    assert run("submit", study, "--out", out, "--force") == 0
    assert len(calls(slurm_bin)) == 6


def test_a_refused_submission_stops_and_names_the_script(
    tmp_path, slurm_bin, monkeypatch, capsys
):
    monkeypatch.setenv("FAKE_SBATCH_EXIT", "1")
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("submit", study, "--out", out) == 1
    assert "sbatch refused" in capsys.readouterr().err
    assert len(calls(slurm_bin)) == 1  # nothing after the first refusal
    assert json.loads((out / "jobs.json").read_text())["jobs"] == {}


def test_dry_run_calls_neither_sbatch_nor_squeue(
    tmp_path, slurm_bin, monkeypatch, capsys
):
    monkeypatch.setenv("FAKE_SQUEUE_FAIL", "1")  # would refuse, were it asked
    study, out = write_study(tmp_path, account="CHANGE_ME"), tmp_path / "jobs"
    assert run("submit", study, "--out", out, "--dry-run") == 0
    assert calls(slurm_bin) == [] and not (out / "jobs.json").exists()
    assert "sbatch --parsable --dependency=afterok:<N50_k0.0_fjc-melt>" in (
        capsys.readouterr().out
    )


def test_test_only_checks_every_script_and_records_nothing(tmp_path, slurm_bin):
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("submit", study, "--out", out, "--test-only") == 0
    made = calls(slurm_bin)
    assert len(made) == 6 and all(c[0] == "--test-only" for c in made)
    assert not (out / "jobs.json").exists()


# ============================================================
# status
# ============================================================


def test_status_names_what_is_done_queued_ended_and_unsubmitted(
    tmp_path, slurm_bin, monkeypatch, capsys
):
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("submit", study, "--out", out) == 0
    finish_melts(study)
    monkeypatch.setenv("FAKE_SQUEUE_JOBS", "1001 RUNNING")
    record = json.loads((out / "jobs.json").read_text())
    del record["jobs"]["N50_k1.5_fjc-chi"]
    (out / "jobs.json").write_text(json.dumps(record))
    capsys.readouterr()
    assert run("status", study, "--out", out) == 0
    lines = dict(line.split(": ", 1) for line in capsys.readouterr().out.splitlines())
    assert lines["N50_k0.0_fjc-melt"] == "done"
    assert lines["N50_k0.0_fjc-kappa-t"] == "RUNNING (job 1001)"
    assert lines["N50_k0.0_fjc-chi"].startswith("ended without its output (job 1002)")
    assert lines["N50_k1.5_fjc-chi"] == "not submitted"


# ============================================================
# end to end: the written melt script, run by bash, makes the set
# ============================================================


def test_the_written_melt_script_makes_a_finished_set(tmp_path, monkeypatch):
    lmp = tmp_path / "fake_lmp"
    lmp.write_text(FAKE_MELT_LAMMPS.format(python=sys.executable))
    lmp.chmod(0o755)
    monkeypatch.setenv("FAKE_LMP_CALLS", str(tmp_path / "calls"))
    study = write_study(tmp_path, stages=("melt",), replicas=2, n_beads=20,
                        n_chains=40, binary=lmp)  # fmt: skip
    out = tmp_path / "jobs"
    assert run("write", study, "--out", out) == 0
    melt = matrix.jobs(matrix.read_study(study))[0]
    bin_dir = Path(sys.executable).parent
    assert shutil.which("polyequil-kg", path=str(bin_dir))
    env = os.environ | {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    subprocess.run(["bash", str(out / melt.script)], env=env, check=True,
                   capture_output=True)  # fmt: skip
    assert matrix.is_done(melt, 2)


def test_every_shipped_file_is_inside_the_package():
    """hatch's wheel rule takes src/polyequil whole: the template and the
    example ship only while that rule stands and they live there."""
    repo = Path(__file__).resolve().parents[1]
    config = tomllib.loads((repo / "pyproject.toml").read_text())
    assert config["tool"]["hatch"]["build"]["targets"]["wheel"] == {
        "packages": ["src/polyequil"]
    }
    package = repo / "src" / "polyequil"
    for path in (slurm.TEMPLATE, driver.EXAMPLE):
        assert path.is_file() and package in path.resolve().parents


def test_a_lock_left_by_a_killed_melt_is_named(tmp_path, slurm_bin, capsys):
    """The melt driver's locks are files: a job killed past its signal leaves
    them, and the next melt would skip those replicas."""
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("submit", study, "--out", out) == 0
    melt = matrix.jobs(matrix.read_study(study))[0]
    make_run_set(melt.set_dir, replicas=range(4), finished=[])
    (melt.set_dir / "rep002" / ".lock").write_text("")
    capsys.readouterr()
    assert run("status", study, "--out", out) == 0
    out_text = capsys.readouterr().out
    assert "stale .lock: rep002" in out_text
    assert run("submit", study, "--out", out) == 0
    assert f"{melt.name}: a .lock is left in rep002" in capsys.readouterr().err


# ============================================================
# review fixes (swe): D-131 .. D-133 and the stand-ins' reach
# ============================================================


class FakeSlurm:
    """In-process stand-ins for slurm.queued, sbatch and scancel.

    ``states`` is what squeue lists; ``on_queue`` runs when squeue is asked
    (a job that finishes at that moment).
    """

    def __init__(self, states=None, on_queue=None):
        self.states = dict(states or {})
        self.on_queue = on_queue
        self.submitted = []  # (script name, dependency ids)
        self.cancelled = []
        self.next_id = 2000

    def queued(self, user=None):
        if self.on_queue is not None:
            self.on_queue()
        return dict(self.states)

    def sbatch(self, script, depends=(), *, test_only=False):
        self.submitted.append((f"{script.parent.name}/{script.name}", list(depends)))
        self.next_id += 1
        return str(self.next_id)

    def scancel(self, job_id):
        self.cancelled.append(job_id)


def submit_with(fake, study, out, *argv):
    with (
        mock.patch.object(slurm, "queued", fake.queued),
        mock.patch.object(slurm, "sbatch", fake.sbatch),
        mock.patch.object(slurm, "scancel", fake.scancel),
    ):
        return run("submit", study, "--out", out, *argv)


def record_all(out, jobs, first=1000):
    """jobs.json as if every job had been submitted, ids from first."""
    out.mkdir(parents=True, exist_ok=True)
    entries = {job.name: {"id": str(first + i), "script_sha256": ""}
               for i, job in enumerate(jobs)}  # fmt: skip
    (out / "jobs.json").write_text(json.dumps({"schema": 1, "jobs": entries}))


def finish(job, replicas=4):
    """Make a job's work be on disk."""
    record = matrix.output_file(job)
    if record is None:
        make_run_set(job.set_dir, replicas=range(replicas))
    else:
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text("{}")


def test_regression_D131_a_job_that_ends_while_squeue_is_asked_is_not_resubmitted(
    tmp_path,
):
    """The melts finish between the disk check and squeue: squeue no longer
    lists them, and they were submitted again."""
    study, out = write_study(tmp_path), tmp_path / "jobs"
    jobs = matrix.jobs(matrix.read_study(study))
    record_all(out, jobs)
    melts = [job for job in jobs if job.stage == "melt"]
    states = {str(1000 + i): "PENDING" for i, j in enumerate(jobs) if j.stage != "melt"}
    fake = FakeSlurm(states, on_queue=lambda: [finish(m) for m in melts])
    assert submit_with(fake, study, out) == 0
    assert fake.submitted == []


@given(finished=st.sets(st.integers(0, 5)))
@example(finished={0, 3})
def test_nothing_done_or_queued_at_the_snapshot_is_submitted(finished):
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        study, out = write_study(tmp_path), tmp_path / "jobs"
        jobs = matrix.jobs(matrix.read_study(study))
        record_all(out, jobs)
        states = {str(1000 + i): "RUNNING" for i in range(6) if i not in finished}
        fake = FakeSlurm(states, on_queue=lambda: [finish(jobs[i]) for i in finished])
        assert submit_with(fake, study, out) == 0
        assert fake.submitted == [] and fake.cancelled == []


def test_regression_D132_a_queued_child_of_a_resubmitted_parent_is_resubmitted(
    tmp_path, capsys
):
    """The melt ended without its output while its children were pending on
    its id: they would wait on the dead id and be removed by
    --kill-on-invalid-dep, never on the new melt."""
    study, out = write_study(tmp_path), tmp_path / "jobs"
    jobs = matrix.jobs(matrix.read_study(study))
    record_all(out, jobs)
    fake = FakeSlurm({"1001": "PENDING", "1002": "PENDING"})
    assert submit_with(fake, study, out) == 0
    assert fake.cancelled == ["1001", "1002"]
    melt_id = "2001"
    assert fake.submitted[:3] == [
        ("N50_k0.0_fjc/melt.slurm", []),
        ("N50_k0.0_fjc/kappa-t.slurm", [melt_id]),
        ("N50_k0.0_fjc/chi.slurm", [melt_id]),
    ]
    assert "cancelled job 1001" in capsys.readouterr().out


@given(queued=st.sets(st.integers(0, 5)))
@example(queued={1, 2})
def test_every_queued_job_waits_on_ids_that_are_queued(queued):
    """After submit, every job that is queued (kept or new) depends only on
    ids that are queued too, never on an ended one."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        study, out = write_study(tmp_path), tmp_path / "jobs"
        jobs = matrix.jobs(matrix.read_study(study))
        record_all(out, jobs)
        fake = FakeSlurm({str(1000 + i): "PENDING" for i in queued})
        assert submit_with(fake, study, out) == 0
        record = json.loads((out / "jobs.json").read_text())["jobs"]
        alive = set(fake.states) - set(fake.cancelled)
        alive |= {str(2001 + i) for i in range(len(fake.submitted))}
        assert {record[job.name]["id"] for job in jobs} <= alive
        for _, depends in fake.submitted:
            assert set(depends) <= alive


@pytest.mark.parametrize(
    "text",
    ['{"schema": 1, "jobs": {"N50_k0.0_fjc-melt": {"id": "10',
     '{"schema": 1, "jobs": {"N50_k0.0_fjc-melt": "1000"}}'],
)  # fmt: skip
def test_regression_D133_a_bad_jobs_json_is_a_usage_error(tmp_path, capsys, text):
    study, out = write_study(tmp_path), tmp_path / "jobs"
    out.mkdir()
    (out / "jobs.json").write_text(text)
    for command in ("submit", "status"):
        extra = ["--dry-run"] if command == "submit" else []
        assert run(command, study, "--out", out, *extra) == 2
        assert "jobs.json" in capsys.readouterr().err


JSON_VALUES = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=5),
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.dictionaries(st.text(max_size=5), inner, max_size=3)
    ),
    max_leaves=8,
)


@given(record=st.dictionaries(st.sampled_from(["schema", "jobs"]), JSON_VALUES))
@example(record={"jobs": {"N50_k0.0_fjc-melt": "1000"}})
@example(record={"jobs": {"N50_k0.0_fjc-melt": {"id": 1000}}})
def test_any_jobs_json_is_used_or_refused_with_status_2(record):
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        study, out = write_study(tmp_path), tmp_path / "jobs"
        out.mkdir()
        (out / "jobs.json").write_text(json.dumps(record))
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            assert run("submit", study, "--out", out, "--dry-run") in (0, 2)


def test_ids_are_recorded_up_to_a_refusal_part_way(
    tmp_path, slurm_bin, monkeypatch, capsys
):
    monkeypatch.setenv("FAKE_SBATCH_FAIL_AT", "3")
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("submit", study, "--out", out) == 1
    record = json.loads((out / "jobs.json").read_text())["jobs"]
    assert {name: entry["id"] for name, entry in record.items()} == {
        "N50_k0.0_fjc-melt": "1000", "N50_k0.0_fjc-kappa-t": "1001"}  # fmt: skip
    assert "chi.slurm" in capsys.readouterr().err


def test_squeue_is_asked_for_the_users_jobs_and_their_states(
    tmp_path, slurm_bin, monkeypatch
):
    monkeypatch.setenv("FAKE_SQUEUE_LOG", str(tmp_path / "squeue.log"))
    monkeypatch.setenv("USER", "someone")
    monkeypatch.setenv("LOGNAME", "someone")
    assert run("submit", write_study(tmp_path), "--out", tmp_path / "jobs") == 0
    assert (tmp_path / "squeue.log").read_text() == "-h -u someone -o %i %T\n"


def test_a_multi_cluster_id_is_read_without_its_cluster(
    tmp_path, slurm_bin, monkeypatch
):
    monkeypatch.setenv("FAKE_SBATCH_CLUSTER", "della")
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("submit", study, "--out", out) == 0
    assert calls(slurm_bin)[1][1] == "--dependency=afterok:1000"


def test_ended_states_are_not_queued(tmp_path, slurm_bin, monkeypatch):
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("submit", study, "--out", out) == 0
    monkeypatch.setenv("FAKE_SQUEUE_JOBS", "1000 TIMEOUT;1003 CANCELLED")
    slurm_bin.unlink()
    assert run("submit", study, "--out", out) == 0
    assert len(calls(slurm_bin)) == 6
    assert calls(slurm_bin)[1][1] == "--dependency=afterok:1006"


def test_dry_run_says_the_queue_was_not_asked(tmp_path, slurm_bin, capsys):
    out = tmp_path / "jobs"
    assert run("submit", write_study(tmp_path), "--out", out, "--dry-run") == 0
    assert "squeue was not asked" in capsys.readouterr().out


def test_a_queued_job_whose_script_changed_is_named(
    tmp_path, slurm_bin, monkeypatch, capsys
):
    study, out = write_study(tmp_path), tmp_path / "jobs"
    assert run("submit", study, "--out", out) == 0
    monkeypatch.setenv(
        "FAKE_SQUEUE_JOBS", ";".join(f"{1000 + i} PENDING" for i in range(6))
    )
    study.write_text(study.read_text().replace('time = "1:00:00"', 'time = "2:00:00"'))
    capsys.readouterr()
    assert run("submit", study, "--out", out) == 0
    assert "N50_k0.0_fjc-melt: queued with an older script" in capsys.readouterr().err


def test_plan_prints_the_studys_notes(tmp_path, capsys):
    assert run("plan", write_study(tmp_path)) == 0  # 4 replicas with chi
    assert "note: study.replicas is 4" in capsys.readouterr().err
