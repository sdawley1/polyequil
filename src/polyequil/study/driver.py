"""
The command polyequil-study: the study matrix as SLURM jobs.

Usage::

    polyequil-study example > study.toml     # a commented study to edit
    polyequil-study plan study.toml          # the jobs, their order and cost
    polyequil-study write study.toml --out study_jobs
    polyequil-study submit study.toml --out study_jobs [--dry-run]
    polyequil-study status study.toml --out study_jobs

On the login node it reads the study file (polyequil.study.matrix), writes
one batch script per job (polyequil.study.slurm) and calls sbatch and
squeue; it runs no LAMMPS and no analysis. ``plan`` and ``write`` need
neither SLURM nor LAMMPS.

- ``write`` writes ``<out>/<set>/<stage>[-T<temperature>].slurm`` (mode
  0755), ``<out>/study.json`` (the jobs, their commands and dependencies and
  each script's SHA-256; strict JSON), ``<out>/submit.sh`` (the plain chain
  of sbatch calls) and the log directory ``<out>/logs``. It warns of
  scripts that still hold CHANGE_ME; ``--print NAME`` shows one script and
  writes nothing; ``--template FILE`` uses another template.
- ``submit`` writes, then submits in order, each job with
  ``--dependency=afterok:`` the ids sbatch returned for its parents. It
  refuses scripts that still hold CHANGE_ME. It asks squeue first (states
  of slurm.ACTIVE only), then the disk: a job whose work is on disk (a melt
  whose replicas are all finished; a stage whose record exists, whatever
  options made it: delete a record after changing a stage's options) is
  not submitted, nor one whose recorded id squeue lists; the jobs that
  depend on such a queued job wait for it. A queued job whose parent ended
  without its output and is submitted again is cancelled (scancel) and
  submitted again after it, since it would wait on the old id; a queued
  job whose script changed since is named. ``<out>/jobs.json`` records
  every id as soon as sbatch returns it, so ``submit`` can be run again at
  any time, after a time limit or a failure, and submits only what is
  left: the commands themselves resume. If squeue fails, ``submit``
  refuses to guess unless ``--force``. ``--dry-run`` prints the sbatch
  calls for every job not done on disk, without asking squeue, and calls
  nothing; ``--test-only`` runs ``sbatch --test-only`` on each script left
  to run and records nothing. A crash between sbatch returning and the
  record being written loses that one id, and two ``submit`` at once are
  not prevented: run one at a time.
- ``status`` prints, per job, done, its SLURM state, "ended without its
  output" (see its log) or not submitted. The melt driver's locks are
  files, removed when it stops cleanly; a melt job killed before that
  (past its time limit's signal, or by a node failure) leaves ``.lock``
  files, and the next melt skips those replicas: ``status`` and ``submit``
  name them, to be deleted once no job runs there.

Every command prints the study's notes (polyequil.study.matrix.notes) on
stderr. Exit status: 2 for a usage error (a bad study file, a jobs.json
that is not polyequil-study's, CHANGE_ME left at submit), 1 if sbatch or
scancel refused a job or squeue failed without --force.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import hashlib
import sys
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

# ----- local -----
from polyequil._run import (
    add_verbose_argument,
    configure_logging,
    read_json,
    write_json,
)
from polyequil.errors import FormatError, ValidationError
from polyequil.study import matrix, slurm
from polyequil.study.matrix import Job, Study

# ============================================================
# CONSTANTS
# ============================================================

EXAMPLE = Path(__file__).resolve().parent / "examples" / "princeton.toml"
OUT = Path("study_jobs")  # the default output directory
GRAPH = "study.json"  # in the output directory: the jobs as written
RECORD = "jobs.json"  # in the output directory: the job ids submitted
SUBMIT = "submit.sh"
SCHEMA = 1  # of GRAPH and RECORD

# ============================================================
# PUBLIC API
# ============================================================


def main(argv: Sequence[str] | None = None) -> None:
    """Run polyequil-study (the module docstring describes it).

    Raises
    ------
    SystemExit
        Status 2 for a usage error, 1 if a submission failed.

    Examples
    --------
    >>> import contextlib, io
    >>> with contextlib.redirect_stderr(io.StringIO()) as stderr:
    ...     try:
    ...         main(["plan", "/nonexistent/study.toml"])
    ...     except SystemExit as stop:
    ...         print(stop.code)
    2
    >>> "cannot read the study file" in stderr.getvalue()
    True
    """
    ap = _parser()
    a = ap.parse_args(argv)
    configure_logging(a.verbose)
    if a.command == "example":
        print(EXAMPLE.read_text(), end="", flush=True)
        return
    try:
        study = matrix.read_study(a.study)
        jobs = matrix.jobs(study)
        template = None if a.template is None else a.template.read_text()
    except (ValidationError, FormatError, OSError) as error:
        ap.error(str(error))
    for note in matrix.notes(study):
        print(f"note: {note}", file=sys.stderr, flush=True)
    if a.command == "plan":
        _plan(study, jobs)
        return
    out = a.out.resolve()
    try:
        scripts = {j.name: slurm.render(j, study, out, template) for j in jobs}
    except ValidationError as error:
        ap.error(str(error))
    try:
        _act(ap, a, study, jobs, out, scripts)
    except (ValidationError, FormatError, OSError) as error:
        ap.error(str(error))


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _act(
    ap: argparse.ArgumentParser,
    a: argparse.Namespace,
    study: Study,
    jobs: Sequence[Job],
    out: Path,
    scripts: dict[str, str],
) -> None:
    """Run the command write, submit or status on the rendered scripts."""
    if a.command == "status":
        _status(study, jobs, out)
    elif a.command == "write" and a.print is not None:
        if a.print not in scripts:
            ap.error(f"no job {a.print!r}; `polyequil-study plan` lists them")
        print(scripts[a.print], end="", flush=True)
    else:
        if a.command == "submit":
            _record(out)  # a bad record stops before the scripts are rewritten
        _write(a.study, jobs, out, scripts)
        if a.command == "submit":
            _submit(ap, a, study, jobs, out, scripts)


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser, one subcommand per action."""
    ap = argparse.ArgumentParser(
        prog="polyequil-study",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = ap.add_subparsers(dest="command", required=True)
    commands.add_parser("example", help="print a commented example study file")
    plan = commands.add_parser("plan", help="print the jobs; write nothing")
    plan.add_argument("study", type=Path, help="the study file (TOML)")
    plan.set_defaults(template=None)
    for name, text in (
        ("write", "write the job scripts"),
        ("submit", "write, then submit what is not done or queued"),
        ("status", "print the state of every job"),
    ):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("study", type=Path, help="the study file (TOML)")
        sub.add_argument(
            "--out", type=Path, default=OUT,
            help=f"output directory, without white space (default: {OUT})",
        )  # fmt: skip
        sub.add_argument(
            "--template", type=Path, help="a template of your own (@{placeholders})"
        )
        if name == "write":
            sub.add_argument("--print", metavar="NAME", help="print one job's script")
    submit = commands.choices["submit"]
    submit.add_argument("--dry-run", action="store_true", help="call nothing")
    submit.add_argument(
        "--test-only", action="store_true",
        help="sbatch --test-only on each script left to run; record nothing",
    )  # fmt: skip
    submit.add_argument(
        "--force", action="store_true",
        help="submit even if squeue fails (jobs still queued are submitted again)",
    )  # fmt: skip
    add_verbose_argument(ap)
    for sub in commands.choices.values():  # -v after the subcommand too
        add_verbose_argument(sub, default=argparse.SUPPRESS)
    return ap


def _hours(seconds: float) -> str:
    """Return a duration as H:MM."""
    minutes = round(seconds / 60)
    return f"{minutes // 60}:{minutes % 60:02d}"


def _plan(study: Study, jobs: Sequence[Job]) -> None:
    """Print every job, its resources, estimate and parents, and the total."""
    width = max(len(job.name) for job in jobs)
    core_seconds = 0.0
    for job in jobs:
        r = job.resources
        after = ", ".join(job.depends) or "-"
        print(
            f"{job.name:<{width}}  {r.cores:>4} cores  time {r.time:<11}  "
            f"estimate {_hours(job.estimate):>6}  after {after}",
            flush=True,
        )
        core_seconds += job.estimate * r.cores
        if job.estimate > matrix.time_seconds(r.time):
            print(
                f"warning: {job.name}: the estimate exceeds its time limit {r.time}; "
                "it would need resubmitting (it resumes)",
                file=sys.stderr,
                flush=True,
            )
    print(
        f"{len(jobs)} jobs, {study.replicas} replicas per set; about "
        f"{core_seconds / 3600:.0f} core-hours estimated at "
        f"{matrix.SECONDS_PER_BEAD_STEP:g} s per bead and step (a laptop core; "
        "a guide, not a limit)",
        flush=True,
    )


def _sha256(text: str) -> str:
    """Return the SHA-256 of a text, hex."""
    return hashlib.sha256(text.encode()).hexdigest()


def _write(
    study_path: Path, jobs: Sequence[Job], out: Path, scripts: dict[str, str]
) -> None:
    """Write the scripts, study.json, submit.sh and the log directory."""
    (out / slurm.LOGS).mkdir(parents=True, exist_ok=True)
    for job in jobs:
        path = out / job.script
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(scripts[job.name])
        path.chmod(0o755)
        print(path, flush=True)
    graph = [
        {
            "name": job.name, "stage": job.stage, "set": str(job.set_dir),
            "temperatures": list(job.temperatures), "command": list(job.command),
            "depends": list(job.depends), "script": job.script.as_posix(),
            "script_sha256": _sha256(scripts[job.name]),
            "estimate_seconds": job.estimate,
        }
        for job in jobs
    ]  # fmt: skip
    study_file = study_path.resolve()
    write_json(out / GRAPH, {"schema": SCHEMA, "study_file": str(study_file),
                             "study_sha256": _sha256(study_file.read_text()),
                             "jobs": graph}, strict=True)  # fmt: skip
    (out / SUBMIT).write_text(slurm.submission_script(jobs, out))
    (out / SUBMIT).chmod(0o755)
    left = _placeholders(scripts)
    if left:
        warning = (
            f"warning: {slurm.PLACEHOLDER} is still in {len(left)} script "
            f"line(s), e.g. {left[0]}: fill in the study file"
        )
        print(warning, file=sys.stderr, flush=True)


def _placeholders(scripts: dict[str, str]) -> list[str]:
    """Return 'job: line' for every script line that still holds the placeholder."""
    return [
        f"{name}: {line.strip()}"
        for name, text in scripts.items()
        for line in text.splitlines()
        if slurm.PLACEHOLDER in line
    ]


def _record(out: Path) -> dict[str, dict[str, str]]:
    """Return the job ids submitted before, by job name.

    Raises ValidationError, naming the file, if jobs.json cannot be read or
    is not {"jobs": {name: {"id": "<digits>", ...}}}.
    """
    path = out / RECORD
    record = read_json(path)
    if record is None and path.exists():
        raise ValidationError(f"{path} cannot be read; move it away")
    jobs = (record or {}).get("jobs", {})
    good = isinstance(jobs, dict) and all(
        isinstance(entry, dict)
        and isinstance(entry.get("id"), str)
        and entry["id"].isdigit()
        and isinstance(entry.get("script_sha256", ""), str)
        for entry in jobs.values()
    )
    if not good:
        raise ValidationError(
            f"{path} is not a record of polyequil-study (jobs by name, each with "
            "a numeric id); move it away"
        )
    checked: dict[str, dict[str, str]] = jobs
    return checked


def _save(out: Path, record: dict[str, dict[str, str]]) -> None:
    """Write the job ids submitted."""
    write_json(out / RECORD, {"schema": SCHEMA, "jobs": record}, strict=True)


def _queued(force: bool) -> dict[str, str] | None:
    """Return squeue's job states; None if squeue failed and force is set.

    Exits with status 1 if squeue failed without force.
    """
    try:
        return slurm.queued()
    except ValidationError as error:
        if not force:
            print(f"polyequil-study: {error}. Without squeue, jobs still queued "
                  "would be submitted twice; use --force to submit anyway",
                  file=sys.stderr, flush=True)  # fmt: skip
            raise SystemExit(1) from None
        return None


def _submit(
    ap: argparse.ArgumentParser,
    a: argparse.Namespace,
    study: Study,
    jobs: Sequence[Job],
    out: Path,
    scripts: dict[str, str],
) -> None:
    """Submit every job that is neither done nor queued, in order.

    squeue is asked before the disk is checked: a job missing from that
    snapshot has left the queue, so whether its work is on disk is final.
    A queued job one of whose parents is submitted again here is cancelled
    and submitted again after it, or it would wait on its parent's old id.
    """
    left = _placeholders(scripts)
    if left and not a.dry_run:
        ap.error(f"{slurm.PLACEHOLDER} is still in {len(left)} script line(s), "
                 f"e.g. {left[0]}; fill in the study file")  # fmt: skip
    states = {} if a.dry_run or a.test_only else (_queued(a.force) or {})
    done = {job.name for job in jobs if matrix.is_done(job, study.replicas)}
    if a.test_only:
        for job in (job for job in jobs if job.name not in done):
            test = _call(partial(slurm.sbatch, out / job.script, test_only=True), job)
            print(f"{job.name}: {test}", flush=True)
        return
    record = _record(out)
    if a.dry_run:
        print("dry run: squeue was not asked and nothing is submitted; every job "
              "not done on disk is shown", flush=True)  # fmt: skip
    else:
        _save(out, record)
    ids: dict[str, str] = {}
    fresh: set[str] = set()  # submitted in this pass
    for job in jobs:
        recorded = record.get(job.name, {}).get("id")
        if job.name in done:
            print(f"{job.name}: done", flush=True)
        elif recorded in states and not fresh & set(job.depends):
            ids[job.name] = str(recorded)
            _kept(job, str(recorded), states, record, scripts)
        else:
            if recorded in states:
                _cancel(job, str(recorded))
            ids[job.name] = _submit_new(job, out, ids, a.dry_run, record, scripts)
            fresh.add(job.name)


def _kept(
    job: Job,
    job_id: str,
    states: dict[str, str],
    record: dict[str, dict[str, str]],
    scripts: dict[str, str],
) -> None:
    """Report a job left in the queue; warn if its script has changed since."""
    print(f"{job.name}: {states[job_id]} (job {job_id})", flush=True)
    digest = record.get(job.name, {}).get("script_sha256", "")
    if digest and digest != _sha256(scripts[job.name]):
        print(f"warning: {job.name}: queued with an older script (job {job_id}); "
              "scancel it and submit again to run the new one",
              file=sys.stderr, flush=True)  # fmt: skip


def _cancel(job: Job, job_id: str) -> None:
    """Cancel a queued job whose parent is submitted again; exit 1 on failure."""
    try:
        slurm.scancel(job_id)
    except ValidationError as error:
        print(f"polyequil-study: {job.name}: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None
    print(f"{job.name}: cancelled job {job_id}, which waited on a parent that "
          "ended and is submitted again", flush=True)  # fmt: skip


def _submit_new(
    job: Job,
    out: Path,
    ids: dict[str, str],
    dry_run: bool,
    record: dict[str, dict[str, str]],
    scripts: dict[str, str],
) -> str:
    """Submit one job after the queued parents in ids; record and return its id."""
    if _locks(job):
        print(f"warning: {job.name}: a .lock is left in "
              f"{', '.join(_locks(job))}; that melt skips those replicas "
              "until the file is deleted (if no job runs there)",
              file=sys.stderr, flush=True)  # fmt: skip
    parents = [ids[name] for name in job.depends if name in ids]
    job_id = _submit_one(job, out, parents, dry_run)
    if not dry_run:
        record[job.name] = {"id": job_id, "script_sha256": _sha256(scripts[job.name])}
        _save(out, record)
    return job_id


def _submit_one(job: Job, out: Path, parents: list[str], dry_run: bool) -> str:
    """Submit one job after its parents; return its id (a name if dry_run)."""
    script = out / job.script
    if dry_run:
        flags = "--parsable"
        if parents:
            flags += " --dependency=afterok:" + ":".join(parents)
        print(f"sbatch {flags} {script}", flush=True)
        return f"<{job.name}>"
    job_id = _call(lambda: slurm.sbatch(script, parents), job)
    print(f"{job.name}: submitted (job {job_id})", flush=True)
    return job_id


def _call(submit: Callable[[], str], job: Job) -> str:
    """Return what an sbatch call returns, or exit 1 with its error."""
    try:
        return submit()
    except ValidationError as error:
        print(f"polyequil-study: {job.name}: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None


def _locks(job: Job) -> list[str]:
    """Return the replica folders of a melt job's set that hold a .lock file.

    The melt driver's locks are files, removed when it stops cleanly; a job
    killed before that leaves them, and a later melt skips those replicas.
    """
    if job.stage != matrix.MELT:
        return []
    found = [*job.set_dir.glob("rep*/.lock"), *job.set_dir.glob("rep*/T*/.lock")]
    return sorted(path.parent.relative_to(job.set_dir).as_posix() for path in found)


def _status(study: Study, jobs: Sequence[Job], out: Path) -> None:
    """Print each job's state: done, queued, ended without output, not submitted."""
    record = _record(out)
    try:
        states: dict[str, str] | None = slurm.queued()
    except ValidationError as error:
        print(f"warning: {error}; SLURM states unknown", file=sys.stderr, flush=True)
        states = None
    for job in jobs:
        job_id = record.get(job.name, {}).get("id")
        if matrix.is_done(job, study.replicas):
            state = "done"
        elif job_id is None:
            state = "not submitted"
        elif states is None:
            state = f"submitted (job {job_id}), state unknown"
        elif job_id in states:
            state = f"{states[job_id]} (job {job_id})"
        else:
            log = out / slurm.LOGS / f"{job.name}-{job_id}.out"
            state = f"ended without its output (job {job_id}); see {log}"
            if _locks(job):
                state += f"; stale .lock: {', '.join(_locks(job))}"
        print(f"{job.name}: {state}", flush=True)
