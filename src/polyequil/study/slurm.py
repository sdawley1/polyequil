"""
SLURM job scripts of the study matrix: render, read back, submit.

Every job is written from one template, ``templates/job.slurm`` (package
data, beside the LAMMPS input files the commands ship). Its placeholders
are ``@{name}``; JobTemplate leaves every other ``@`` and every shell
``$VAR`` alone, so the template is plain bash and needs no escaping. A
user's own template (``polyequil-study write --template FILE``) may use the
same placeholders; one it does not know is refused, never left in a script.

The script asks for the resources of its stage, the account and partition
of ``[site]`` (each line left out when empty), runs ``module purge`` and the
``module load`` lines of ``[site] modules`` and the set-up lines of
``[site] setup``, then the command. ``--signal=B:TERM@120`` and a trap pass
SIGTERM to the command two minutes before the time limit, so that it stops
its LAMMPS runs and releases its locks; the next submission resumes.
``--kill-on-invalid-dep=yes`` removes a job whose dependency failed instead
of leaving it pending.

Submission goes through ``sbatch --parsable``, and dependencies use the job
ids it returns (``--dependency=afterok:<id>``), never job names. Nothing
here is tested against a real SLURM: the tests use stand-ins for sbatch and
squeue, and ``polyequil-study submit --test-only`` is the first real check.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import getpass
import re
import shlex
import string
import subprocess
from collections.abc import Sequence
from pathlib import Path

# ----- local -----
from polyequil.errors import ValidationError
from polyequil.study.matrix import Job, Study

# ============================================================
# CONSTANTS
# ============================================================

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "templates" / "job.slurm"
LOGS = "logs"  # in the output directory: the jobs' output (%x-%j.out)
PLACEHOLDER = "CHANGE_ME"  # marks what a study file's user must fill in
# squeue states of a job that is still to run or running; any other state
# (TIMEOUT, CANCELLED, FAILED, COMPLETED, ...) has ended.
ACTIVE = frozenset({"PENDING", "CONFIGURING", "RUNNING", "SUSPENDED", "COMPLETING",
                    "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "RESIZING",
                    "SIGNALING", "STAGE_OUT"})  # fmt: skip

# ============================================================
# TYPES
# ============================================================


class JobTemplate(string.Template):
    """A string.Template whose only placeholders are ``@{name}``.

    ``@@`` is one ``@``; any other ``@`` (``TERM@120``, an e-mail address)
    and every ``$`` are text. Whatever stands between ``@{`` and ``}`` is a
    placeholder's name, so a misspelt one is never left in a script.

    Examples
    --------
    >>> JobTemplate("#SBATCH --signal=B:TERM@120 -J @{name} $HOME").substitute(
    ...     name="melt")
    '#SBATCH --signal=B:TERM@120 -J melt $HOME'
    """

    delimiter = "@"
    # string.Template compiles it; "named" and "invalid" never match.
    pattern = (
        r"@(?:(?P<escaped>@)|\{(?P<braced>[^}]*)\}|(?P<named>(?!))|(?P<invalid>(?!)))"  # type: ignore[assignment]
    )
    flags = re.RegexFlag(0)


# ============================================================
# PUBLIC API
# ============================================================


def render(job: Job, study: Study, out: Path, template: str | None = None) -> str:
    """Return the batch script of one job.

    Parameters
    ----------
    job : Job
        The job (polyequil.study.matrix.jobs).
    study : Study
        Its study: site, LAMMPS threads and the runs directory.
    out : Path
        The output directory; the job's log goes to ``out/logs``.
    template : str, optional
        The text of a template (default: TEMPLATE).

    Returns
    -------
    str
        The script. Lines that hold only a placeholder whose value is empty
        are left out.

    Raises
    ------
    ValidationError
        If ``out`` has white space (``#SBATCH --output`` cannot quote it), or
        the template has a placeholder this function does not fill.

    Examples
    --------
    >>> from polyequil.study.matrix import Lammps, Resources, Site
    >>> hour = Resources("1:00:00", 4, 1, 1, "")
    >>> job = Job("s-melt", "melt", Path("/r/s"), (), ("polyequil-kg", "--runs", "/r"),
    ...           (), hour, Path("s/melt.slurm"), 0.0)
    >>> site = Site("CHANGE_ME", "", (), (), ())
    >>> study = Study(site, Lammps("/l/lmp", "", "", 1, 1, ""), Path("/r"), 16,
    ...               None, ("melt",), {}, {}, ())
    >>> text = render(job, study, Path("/jobs"))
    >>> [line for line in text.splitlines() if "-A" in line or "account" in line]
    ['#SBATCH --account=CHANGE_ME']
    >>> "polyequil-kg --runs /r &" in text
    True
    """
    if re.search(r"\s", str(out)):
        raise ValidationError(f"the output directory {out} has white space")
    values = _values(job, study, out)
    text = TEMPLATE.read_text() if template is None else template
    for key, value in values.items():
        if not value:  # a line that is only this placeholder goes
            text = re.sub(rf"(?m)^@\{{{key}\}}\n", "", text)
    try:
        return JobTemplate(text).substitute(values)
    except KeyError as error:
        raise ValidationError(
            f"the template has the unknown placeholder @{{{error.args[0]}}}; "
            f"the placeholders are {', '.join('@{' + k + '}' for k in values)}"
        ) from None


def sbatch_lines(text: str) -> dict[str, str]:
    r"""Return the ``#SBATCH --key=value`` options of a script, by key.

    Examples
    --------
    >>> sbatch_lines("#!/bin/bash\n#SBATCH --time=1:00\n#SBATCH --nodes=1\n")
    {'time': '1:00', 'nodes': '1'}
    """
    found = {}
    for line in text.splitlines():
        if line.startswith("#SBATCH --"):
            key, _, value = line.removeprefix("#SBATCH --").partition("=")
            found[key] = value
    return found


def submission_script(jobs: Sequence[Job], out: Path) -> str:
    """Return a bash script that submits every job, wiring their dependencies.

    The plain way: it submits everything, done or not. ``polyequil-study
    submit`` is the way that skips what is done or queued.

    Raises
    ------
    ValidationError
        If a job depends on one that is not in jobs, or comes before it.

    Examples
    --------
    >>> from polyequil.study.matrix import Resources
    >>> hour = Resources("1:00", 1, 1, 1, "")
    >>> a = Job("a", "melt", Path("/r/s"), (), (), (), hour, Path("s/melt.slurm"), 0.0)
    >>> chi = Path("s/chi.slurm")
    >>> b = Job("b", "chi", Path("/r/s"), (), (), ("a",), hour, chi, 0.0)
    >>> print(submission_script([a, b], Path("/jobs")).splitlines()[-2])
    id_1=$(sbatch --parsable --dependency=afterok:$id_0 /jobs/s/chi.slurm)
    """
    index = {job.name: number for number, job in enumerate(jobs)}
    lines = ["#!/bin/bash", "# Written by polyequil-study write: every job, in order.",
             "set -euo pipefail"]  # fmt: skip
    for number, job in enumerate(jobs):
        flags = "--parsable"
        missing = [name for name in job.depends if index.get(name, number) >= number]
        if missing:
            raise ValidationError(
                f"job {job.name} depends on {', '.join(missing)}, which is not "
                "among the jobs before it"
            )
        if job.depends:
            ids = ":".join(f"$id_{index[name]}" for name in job.depends)
            flags += f" --dependency=afterok:{ids}"
        script = shlex.quote(str(out / job.script))
        lines.append(f"id_{number}=$(sbatch {flags} {script})")
        lines.append(f"id_{number}=${{id_{number}%%;*}}")  # drop a ";cluster"
    return "\n".join(lines) + "\n"


def sbatch(
    script: Path, depends: Sequence[str] = (), *, test_only: bool = False
) -> str:
    """Submit one script with ``sbatch``; return its job id.

    Parameters
    ----------
    script : Path
        The batch script.
    depends : Sequence[str], optional
        Job ids it waits for (``--dependency=afterok:...``).
    test_only : bool, optional
        ``sbatch --test-only``: check the script, submit nothing; returns
        what sbatch prints.

    Returns
    -------
    str
        The job id (or the text of the test).

    Raises
    ------
    ValidationError
        If sbatch cannot be run, fails, or prints no job id; the message
        names the script and holds sbatch's error.

    Examples
    --------
    Off a cluster there is no sbatch to run:

    >>> import os
    >>> from unittest import mock
    >>> with mock.patch.dict(os.environ, {"PATH": ""}):  # no SLURM here
    ...     try:
    ...         sbatch(Path("melt.slurm"))
    ...     except ValidationError as error:
    ...         print(str(error).split(":")[0])
    cannot run sbatch for melt.slurm
    """
    command = ["sbatch", "--test-only" if test_only else "--parsable"]
    if depends:
        command.append("--dependency=afterok:" + ":".join(depends))
    command.append(str(script))
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        raise ValidationError(f"cannot run sbatch for {script}: {error}") from None
    if done.returncode != 0:
        raise ValidationError(
            f"sbatch refused {script} (status {done.returncode}): {done.stderr.strip()}"
        )
    if test_only:
        return (done.stderr + done.stdout).strip()
    job_id = done.stdout.strip().split(";")[0]
    if not job_id.isdigit():
        raise ValidationError(f"sbatch printed no job id for {script}: {done.stdout!r}")
    return job_id


def queued(user: str | None = None) -> dict[str, str]:
    """Return the state of every job of a user that is queued or running, by id.

    Only the states of ACTIVE: a job squeue still lists as ended is not
    queued.

    Raises
    ------
    ValidationError
        If squeue cannot be run or fails: then nothing is known.

    Examples
    --------
    >>> import os
    >>> from unittest import mock
    >>> with mock.patch.dict(os.environ, {"PATH": ""}):  # no SLURM here
    ...     try:
    ...         queued("someone")
    ...     except ValidationError as error:
    ...         print(str(error).split(":")[0])
    cannot run squeue
    """
    command = ["squeue", "-h", "-u", user or getpass.getuser(), "-o", "%i %T"]
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        raise ValidationError(f"cannot run squeue: {error}") from None
    if done.returncode != 0:
        raise ValidationError(f"squeue failed: {done.stderr.strip()}")
    states = {}
    for line in done.stdout.splitlines():
        job_id, _, state = line.strip().partition(" ")
        if job_id and state.strip() in ACTIVE:
            states[job_id] = state.strip()
    return states


def scancel(job_id: str) -> None:
    """Cancel one job with ``scancel``.

    Raises
    ------
    ValidationError
        If scancel cannot be run or fails; the message names the job.

    Examples
    --------
    >>> import os
    >>> from unittest import mock
    >>> with mock.patch.dict(os.environ, {"PATH": ""}):  # no SLURM here
    ...     try:
    ...         scancel("1000")
    ...     except ValidationError as error:
    ...         print(str(error).split(":")[0])
    cannot run scancel for job 1000
    """
    try:
        done = subprocess.run(
            ["scancel", job_id], capture_output=True, text=True, check=False
        )
    except OSError as error:
        raise ValidationError(f"cannot run scancel for job {job_id}: {error}") from None
    if done.returncode != 0:
        raise ValidationError(f"scancel failed for job {job_id}: {done.stderr.strip()}")


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _values(job: Job, study: Study, out: Path) -> dict[str, str]:
    """Return the value of every placeholder of the template for one job."""
    site, resources = study.site, job.resources
    optional = [("account", site.account), ("partition", site.partition),
                ("mem-per-cpu", resources.mem_per_cpu)]  # fmt: skip
    sbatch_options = [f"#SBATCH --{key}={value}" for key, value in optional if value]
    sbatch_options += [f"#SBATCH {line}" for line in site.sbatch]
    modules = ["module purge", *(f"module load {shlex.quote(m)}" for m in site.modules)]
    return {
        "name": job.name,
        "time": resources.time,
        "nodes": str(resources.nodes),
        "ntasks": str(resources.ntasks),
        "cpus_per_task": str(resources.cpus_per_task),
        "log": str(out / LOGS / "%x-%j.out"),
        "optional_sbatch": "\n".join(sbatch_options),
        "stage": job.stage,
        "set": job.set_dir.name,
        "modules": "\n".join(modules) if site.modules else "",
        "setup": "\n".join(site.setup),
        "threads": str(study.lammps.threads),
        "workdir": shlex.quote(str(study.runs)),
        "command": shlex.join(job.command),
    }
