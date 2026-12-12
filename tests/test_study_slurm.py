"""Tests of the job scripts (polyequil.study.slurm): template, parsing, signals.

No SLURM: the scripts are compared with golden text built here, checked by
`bash -n`, and run by bash with a stand-in command.
"""

import dataclasses
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.errors import ValidationError
from polyequil.study import matrix, slurm
from tests.conftest import study_table

OUT = Path("/scratch/gpfs/someone/jobs")
LMP = "'/opt/lammps/bin/lmp -sf omp -pk omp 1'"  # as shlex quotes it


def default_jobs(tmp_path, **sections):
    table = study_table(tmp_path / "runs", **sections)
    study = matrix.study_from_table(table)
    return study, matrix.jobs(study)


# ============================================================
# the rendered script
# ============================================================


def test_a_rendered_job_is_the_golden_script(tmp_path):
    site = {"account": "acct", "partition": "cpu", "modules": ["anaconda3/2024.6"],
            "setup": ["conda activate pe"], "sbatch": ["--mail-type=FAIL"]}  # fmt: skip
    table = study_table(tmp_path / "runs", site=site)
    table["resources"]["kappa-t"]["mem_per_cpu"] = "2G"
    study = matrix.study_from_table(table)
    job = matrix.jobs(study)[6]
    runs = tmp_path / "runs"
    text = slurm.render(job, study, OUT)
    assert (
        text
        == f"""\
#!/bin/bash
#SBATCH --job-name=N50_k1.5_fjc-kappa-t
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output={OUT}/logs/%x-%j.out
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --signal=B:TERM@120
#SBATCH --account=acct
#SBATCH --partition=cpu
#SBATCH --mem-per-cpu=2G
#SBATCH --mail-type=FAIL
#
# polyequil-study: the kappa-t stage of the run set N50_k1.5_fjc.
# Written by `polyequil-study write` from the study file; change the study
# file and write again rather than editing this script. Everything LAMMPS
# reads (the .in files) ships with polyequil; this script supplies only the
# environment and the command.

# ----- environment: [site] modules and setup of the study file -----
# Not under `set -u`: module and conda scripts read unset variables.
set -eo pipefail
module purge
module load anaconda3/2024.6
conda activate pe
set -u
# One LAMMPS process per core unless [lammps] threads says otherwise; the
# Python side stays serial (the commands run their replicas in parallel).
export OMP_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# ----- the command -----
# Run in the background so that the TERM sbatch --signal sends two minutes
# before the time limit reaches the command: the melt commands stop their
# LAMMPS runs and remove their locks; the other commands exit (their flock
# locks go with them, DEFECTS.md D-125). The next `polyequil-study submit`
# resumes: finished runs are kept, melts continue from their checkpoints.
mkdir -p {runs}
cd {runs}
child=
trap '[ -n "$child" ] && kill -TERM "$child" 2>/dev/null; true' TERM
polyequil-kappa-t {runs}/N50_k1.5_fjc --lammps {LMP} --jobs 16 &
child=$!
status=0
wait "$child" || status=$?
# A TERM interrupts wait, not the command: wait until the command has ended.
while kill -0 "$child" 2>/dev/null; do
    status=0
    wait "$child" || status=$?
done
exit "$status"
"""
    )


def test_empty_site_entries_leave_their_lines_out(tmp_path):
    study, jobs = default_jobs(tmp_path, site={"account": ""})
    text = slurm.render(jobs[0], study, OUT)
    lines = slurm.sbatch_lines(text)
    assert set(lines) == {"job-name", "time", "nodes", "ntasks", "cpus-per-task",
                          "output", "kill-on-invalid-dep", "signal"}  # fmt: skip
    assert "module purge" not in text and "\n\n\n" not in text


def test_every_script_is_bash_and_keeps_its_shell_variables(tmp_path):
    study, jobs = default_jobs(tmp_path)
    for job in jobs:
        text = slurm.render(job, study, OUT)
        assert "@{" not in text
        assert '"$child"' in text and "--signal=B:TERM@120" in text
        lines = slurm.sbatch_lines(text)
        assert lines["job-name"] == job.name
        assert matrix.time_seconds(lines["time"]) == 86_400
        assert int(lines["cpus-per-task"]) >= 1
        subprocess.run(["bash", "-n"], input=text, text=True, check=True)


def test_rendering_is_deterministic(tmp_path):
    study, jobs = default_jobs(tmp_path)
    assert [slurm.render(j, study, OUT) for j in jobs] == [
        slurm.render(j, study, OUT) for j in matrix.jobs(study)
    ]


def test_a_users_template_with_an_unknown_placeholder_is_refused(tmp_path):
    study, jobs = default_jobs(tmp_path)
    with pytest.raises(ValidationError, match=r"@\{acount\}"):
        slurm.render(jobs[0], study, OUT, template="#SBATCH -A @{acount}\n")


def test_the_template_leaves_every_other_at_sign_alone():
    text = slurm.JobTemplate("a@b @@ @1 @{x} mail@host").substitute(x="X")
    assert text == "a@b @ @1 X mail@host"


def test_the_template_ships_inside_the_package():
    """It is package data: hatch's wheel takes every file under src/polyequil."""
    assert slurm.TEMPLATE.is_file()
    assert slurm.TEMPLATE.parent.parent.name == "study"
    assert not (slurm.TEMPLATE.parent / "__init__.py").exists()


def test_white_space_in_the_output_directory_is_refused(tmp_path):
    study, jobs = default_jobs(tmp_path)
    with pytest.raises(ValidationError, match="white space"):
        slurm.render(jobs[0], study, Path("/scratch/my jobs"))


# ============================================================
# SLURM times
# ============================================================


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("30", 1800), ("30:15", 1815), ("2:00:00", 7200), ("1-0", 86_400),
     ("1-02:03", 93_780), ("1-02:03:04", 93_784)],
)  # fmt: skip
def test_slurm_times_are_read_as_sbatch_reads_them(text, seconds):
    assert matrix.time_seconds(text) == seconds


@given(st.integers(0, 30), st.integers(0, 23), st.integers(0, 59), st.integers(0, 59))
@example(0, 0, 0, 0)
def test_a_formatted_time_reads_back(days, hours, minutes, seconds):
    total = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
    assert (
        matrix.time_seconds(f"{days}-{hours:02d}:{minutes:02d}:{seconds:02d}") == total
    )
    assert matrix.time_seconds(f"{days * 24 + hours}:{minutes}:{seconds}") == total


@pytest.mark.parametrize("text", ["", "1:2:3:4", "a", "1-", "-1"])
def test_a_bad_time_is_refused(text):
    with pytest.raises(ValidationError, match="time"):
        matrix.time_seconds(text)


# ============================================================
# the script under bash: the TERM of --signal reaches the command
# ============================================================

PROBE = """\
import pathlib, signal, sys, time
here = pathlib.Path(sys.argv[1])
def stop(number, frame):
    (here / "terminated").write_text("TERM")
    sys.exit(128 + number)
signal.signal(signal.SIGTERM, stop)
(here / "ready").write_text("")
time.sleep(60)
"""


def test_the_term_sbatch_sends_reaches_the_command(tmp_path):
    study, jobs = default_jobs(tmp_path)
    probe = (sys.executable, "-c", PROBE, str(tmp_path))
    job = dataclasses.replace(jobs[0], command=probe)
    script = tmp_path / "job.slurm"
    script.write_text(slurm.render(job, study, tmp_path / "out"))
    shell = subprocess.Popen(["bash", str(script)])
    for _ in range(200):  # at most 20 s for the interpreter to start
        if (tmp_path / "ready").exists():
            break
        time.sleep(0.1)
    os.kill(shell.pid, signal.SIGTERM)
    assert shell.wait(timeout=30) == 128 + signal.SIGTERM
    assert (tmp_path / "terminated").read_text() == "TERM"


def test_the_exit_status_of_the_command_is_the_jobs(tmp_path):
    study, jobs = default_jobs(tmp_path)
    job = dataclasses.replace(jobs[0], command=("sh", "-c", "exit 3"))
    script = tmp_path / "job.slurm"
    script.write_text(slurm.render(job, study, tmp_path / "out"))
    assert subprocess.run(["bash", str(script)]).returncode == 3


# ============================================================
# submit.sh: the plain chain of sbatch calls
# ============================================================


def test_the_submission_script_chains_job_ids(tmp_path):
    _, jobs = default_jobs(tmp_path)
    text = slurm.submission_script(jobs, OUT)
    subprocess.run(["bash", "-n"], input=text, text=True, check=True)
    melt, kappa_t = jobs[0], jobs[1]
    assert f"id_0=$(sbatch --parsable {OUT}/{melt.script})" in text
    assert (
        f"id_1=$(sbatch --parsable --dependency=afterok:$id_0 {OUT}/{kappa_t.script})"
        in text
    )


# ============================================================
# review fixes (swe): D-134, the TERM probe, submit.sh on a multi-cluster site
# ============================================================


def test_regression_D134_misspelt_placeholders_and_line_joins_are_refused(tmp_path):
    """A wrong placeholder name was left in the script; an empty value at
    the end of a line joined it to the next; a newline in a site string
    wrote a command into the #SBATCH block."""
    study, jobs = default_jobs(tmp_path)
    for name in ("Account", "cpus-per-task", "name1"):
        with pytest.raises(ValidationError, match=re.escape("@{" + name + "}")):
            slurm.render(jobs[0], study, OUT, template=f"#SBATCH -A @{{{name}}}\n")
    text = slurm.render(jobs[0], study, OUT, template="X=@{setup}\nnext\n")
    assert text == "X=\nnext\n"
    text = slurm.render(jobs[0], study, OUT, template="lit @@{modules}\nnext\n")
    assert text == "lit @{modules}\nnext\n"
    with pytest.raises(ValidationError, match=r"site\.account.*newline"):
        default_jobs(tmp_path, site={"account": "acct\ntouch /tmp/x"})


PLACEHOLDER_NAMES = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABC_-019 .", min_size=0, max_size=12
)


@given(name=PLACEHOLDER_NAMES)
@example(name="Account")
@example(name="setup")
def test_a_template_renders_with_no_placeholder_left_or_is_refused(name):
    study, jobs = default_jobs(Path("/scratch/someone"))
    template = f"#SBATCH -A @{{{name}}}\nX=@{{{name}}}\n@{{{name}}}\nend\n"
    try:
        text = slurm.render(jobs[0], study, OUT, template=template)
    except ValidationError:
        return
    assert "@{" not in text and text.endswith("end\n")
    assert text.count("\n") >= 3  # no line was joined to another


@given(
    key=st.sampled_from(["account", "partition", "sbatch", "modules"]),
    head=st.text(alphabet="abc", max_size=3),
    tail=st.text(alphabet="abc", max_size=3),
    newline=st.sampled_from(["\n", "\r"]),
)
@example(key="account", head="acct", tail="touch", newline="\n")
def test_a_site_string_with_a_line_break_is_refused(key, head, tail, newline):
    value = head + newline + tail
    site = {"account": "acct"}
    site[key] = [value] if key in ("sbatch", "modules") else value
    with pytest.raises(ValidationError, match=rf"site\.{key}"):
        matrix.study_from_table(study_table(Path("/r"), site=site))


def test_module_names_are_quoted(tmp_path):
    study, jobs = default_jobs(
        tmp_path, site={"account": "", "modules": ["a; echo hi"]}
    )
    assert "module load 'a; echo hi'\n" in slurm.render(jobs[0], study, OUT)


SLOW_PROBE = """\
import pathlib, signal, sys, time
here = pathlib.Path(sys.argv[1])
def stop(number, frame):
    time.sleep(1.0)
    (here / "cleaned").write_text("")
    sys.exit(7)
signal.signal(signal.SIGTERM, stop)
(here / "ready").write_text("")
time.sleep(60)
"""


@pytest.mark.parametrize("terms", [1, 2])
def test_the_job_waits_for_the_commands_own_exit_after_term(tmp_path, terms):
    """The command takes a second to clean up and exits 7: the job exits 7
    after it, also when a second TERM comes while it cleans up (an
    interrupted wait alone would give 143)."""
    study, jobs = default_jobs(tmp_path)
    probe = (sys.executable, "-c", SLOW_PROBE, str(tmp_path))
    job = dataclasses.replace(jobs[0], command=probe)
    script = tmp_path / "job.slurm"
    script.write_text(slurm.render(job, study, tmp_path / "out"))
    shell = subprocess.Popen(["bash", str(script)])
    for _ in range(200):
        if (tmp_path / "ready").exists():
            break
        time.sleep(0.1)
    for _ in range(terms):
        os.kill(shell.pid, signal.SIGTERM)
        time.sleep(0.3)
    assert shell.wait(timeout=30) == 7
    assert (tmp_path / "cleaned").exists()


def test_submit_sh_drops_the_cluster_of_a_multi_cluster_id(tmp_path):
    _, jobs = default_jobs(tmp_path)
    text = slurm.submission_script(jobs, OUT)
    assert "id_0=${id_0%%;*}\n" in text
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "sbatch").write_text('#!/bin/sh\necho "$*" >> "$LOG"\necho "42;della"\n')
    (fake / "sbatch").chmod(0o755)
    env = os.environ | {"PATH": f"{fake}{os.pathsep}{os.environ['PATH']}",
                        "LOG": str(tmp_path / "log")}  # fmt: skip
    subprocess.run(["bash"], input=text, text=True, env=env, check=True)
    assert "--dependency=afterok:42 " in (tmp_path / "log").read_text()
