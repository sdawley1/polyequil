"""
The study matrix: read a study file and expand it into jobs.

A study file (TOML; ``polyequil-study example`` prints a commented one) has
the tables ``[site]`` (account, partition, modules, Python set-up, extra
``#SBATCH`` options), ``[lammps]`` (the user's executable, its performance
flags, a launcher), ``[study]`` (the runs directory, the replicas per set
and the stages), ``[resources.<stage>]`` (wall time and cores per stage),
``[preparation.<name>]`` (options of the melt command that say how a set
is prepared) and one ``[[cell]]`` per cell of the matrix of
``docs/design.md`` section 4. A cell's lists are crossed: every stiffness
with every preparation makes one run set, and each set gets one job per
stage, and per temperature for the stages that read a production
(``temperatures``, for a model with a switch-on). The levels are data, not
code: the study file gives them; the one settled number is
STUDY_REPLICAS (design section 4).

A job is one of the package's commands on one run set at one temperature;
the command fans out over the set's replicas itself (``--jobs``), so the
job runs exactly the code path the commands' tests cover. Every stage
after the melt depends on the melt of its set only, and the artifacts'
analysis on the artifacts. Each command line is parsed by the command's
own parser while the study is expanded, so an option the command does not
know is refused on the login node, and the melt's run-set directory is the
one the melt command will make (``polyequil.melts.driver.set_directories``).

No physical default is invented where the pilots give none: the defaults
of ``polyequil-chi --discard`` and of ``polyequil-artifacts --production``
hold for Kremer-Grest chains of N = 50 at T = 1 and k_theta <= 1.5 only
(PILOT_CELL, PILOT_KAPPA), and any other cell must give them; the
temperatures a cell's later stages read must be productions of its
history. A job's wall time is estimated from one measured cost per bead
and step (SECONDS_PER_BEAD_STEP) and the steps a parent costs with the
options the command is given and the set's timestep (chi's Python field
counted PYTHON_FIELD_COST times): a guide for ``[resources]``, not a limit.
`notes` says what is allowed but unwise (fewer than STUDY_REPLICAS replicas
with chi or the artifacts; a model whose cost is not measured).

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import importlib
import math
import re
import shlex
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ----- local -----
from polyequil._run import usage_errors
from polyequil._validation import is_real
from polyequil.artifact_response import analysis as artifacts_analysis
from polyequil.artifact_response import driver as artifacts_driver
from polyequil.artifact_response._manifest import MANIFEST as ARTIFACTS_MANIFEST
from polyequil.artifact_response._manifest import ZERO_BRANCHES
from polyequil.conventions import CHI_DEFAULT_FIELD_OVER_T
from polyequil.errors import FormatError, ValidationError
from polyequil.isothermal_compressibility import driver as kappa_t_driver
from polyequil.melts import driver as melt_driver
from polyequil.melts import runset
from polyequil.melts.history import TOLERANCE, schedule, temperature_label, time_steps
from polyequil.melts.model import Model
from polyequil.orientational_susceptibility import driver as chi_driver
from polyequil.power_analysis import driver as power_driver

# ============================================================
# CONSTANTS
# ============================================================

STUDY_REPLICAS = 16  # replicas per cell, design section 4 (the settled level)
MELT = "melt"
# Every stage, in the order its jobs are written; each later one reads a set.
STAGES = (MELT, "kappa-t", "chi", "power-analysis", "artifacts", "artifacts-analyse")
PARENT = {stage: MELT for stage in STAGES[1:5]} | {"artifacts-analyse": "artifacts"}
COMMANDS = {
    "kappa-t": "polyequil-kappa-t",
    "chi": "polyequil-chi",
    "power-analysis": "polyequil-power-analysis",
    "artifacts": "polyequil-artifacts",
    "artifacts-analyse": "polyequil-artifacts-analyse",
}
# The parser of each command: the contract the job scripts are written to.
PARSERS: dict[str, Callable[[], argparse.ArgumentParser]] = {
    "kappa-t": kappa_t_driver._parser,
    "chi": chi_driver._parser,
    "power-analysis": power_driver._parser,
    "artifacts": artifacts_driver._parser,
    "artifacts-analyse": artifacts_analysis._analyse_parser,
}
# Where each stage leaves its last record: (folder in the set, file). The
# folder gets /T<temperature> for a production of a thermal history.
RECORDS = {
    "kappa-t": kappa_t_driver.RECORD,
    "chi": chi_driver.RECORD,
    "power-analysis": (power_driver.STAGE, power_driver.MANIFEST),
    "artifacts": (artifacts_driver.FOLDER, ARTIFACTS_MANIFEST),
    "artifacts-analyse": (artifacts_driver.FOLDER, artifacts_analysis.DETECTION),
}
# Options the study sets itself, by stage; a cell may not give them.
RESERVED = {
    MELT: ("--runs", "--kappa", "--replicas", "--n-beads", "--n-chains",
           "--root-seed", "--lammps", "--jobs"),
    **{stage: ("--temperature", "--lammps", "--jobs", "--out", "--plugin")
       for stage in STAGES[1:5]},
    "artifacts-analyse": ("--jobs",),
}  # fmt: skip
# The cells the pilots cover: (model, n_beads) at T = 1, up to PILOT_KAPPA:
# chi's --discard is three Rouse times at N = 50, k_theta = 1.5, and the
# artifacts' relaxation was piloted at k_theta = 0 and 1.5. Elsewhere these
# options of a stage have no default (docs/design.md, [PILOT]).
PILOT_CELL = (runset.KG, 50)
PILOT_KAPPA = 1.5
PILOT_OPTIONS = {"chi": "--discard", "artifacts": "--production"}
# chi gives half the parents a field along a box axis and half along a
# diagonal, and needs chi_driver.MIN_PARENTS in each half.
CHI_REPLICAS = 2 * chi_driver.MIN_PARENTS
# LAMMPS flags that switch on Kokkos or GPU styles, which the Python field of
# polyequil-chi (fix python/invoke) cannot follow: chi needs the plugin then,
# as it does with a launcher (the field runs on one MPI process only).
ACCELERATORS = re.compile(
    r"(^|\s)(-(sf|suffix)\s+(hybrid\s+)?\S*(kk|gpu)\S*|-(k|kokkos)\s+on"
    r"|-(pk|package)\s+(gpu|kokkos))(\s|$)"
)
# polyequil-chi's Python field (fix python/invoke) is about three times
# slower than no field (orientational_susceptibility.driver's docstring).
PYTHON_FIELD_COST = 3.0
# Wall-time estimate: seconds per bead per MD step of one serial LAMMPS
# process, measured for Kremer-Grest on the development Mac (12/2026: 1700 s
# of loop time for 5000 beads and 2e6 steps). Cluster cores differ.
SECONDS_PER_BEAD_STEP = 1.7e-7
# The MD steps of a parent in each stage come from the options the command
# is given and the set's timestep (_steps); a melt's preparation is not
# counted, and the cost of a model other than Kremer-Grest is not measured.
# A SLURM time limit: M, M:S, H:M:S, D-H, D-H:M or D-H:M:S.
SLURM_TIME = re.compile(
    r"^(?:(\d+)-(\d+)(?::(\d+)(?::(\d+))?)?|(\d+)(?::(\d+)(?::(\d+))?)?)$"
)
REQUIRED = object()  # marks a key that has no default
# What a melt that is not run asks for: nothing (its job is never written).
NO_RESOURCES = ("0", 1, 1, 1, "")

# ============================================================
# TYPES
# ============================================================


@dataclass(frozen=True, slots=True)
class Site:
    """The cluster: account, partition, modules, Python set-up, extra options.

    study_from_table is its checked constructor: built directly, its values
    are not checked.
    """

    account: str
    partition: str
    modules: tuple[str, ...]
    setup: tuple[str, ...]
    sbatch: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Lammps:
    """The user's LAMMPS: executable, flags, launcher and cores per run.

    Raises
    ------
    ValidationError
        If the binary is empty, cores_per_run or threads is below 1, or the
        flags or the launcher do not split as a shell splits them.

    Examples
    --------
    >>> Lammps("/opt/lmp", "-sf omp", "srun -n 2", 2, 1, "").command()
    'srun -n 2 /opt/lmp -sf omp'
    """

    binary: str
    flags: str
    launcher: str
    cores_per_run: int
    threads: int
    plugin: str

    def __post_init__(self) -> None:
        if not self.binary.strip():
            raise ValidationError(
                "lammps.binary is required: the path to your LAMMPS executable"
            )
        for name in ("cores_per_run", "threads"):
            if getattr(self, name) < 1:
                raise ValidationError(
                    f"lammps.{name} must be at least 1, got {getattr(self, name)}"
                )
        for name in ("flags", "launcher"):
            try:
                shlex.split(getattr(self, name))
            except ValueError as error:
                raise ValidationError(
                    f"lammps.{name} {getattr(self, name)!r} does not split as a "
                    f"shell splits it: {error}"
                ) from None

    def command(self) -> str:
        """Return the one ``--lammps`` argument: launcher, binary, flags."""
        words = [*shlex.split(self.launcher), self.binary, *shlex.split(self.flags)]
        return shlex.join(words)


@dataclass(frozen=True, slots=True)
class Resources:
    """What a stage's job asks SLURM for.

    Raises
    ------
    ValidationError
        If time is not a SLURM time (time_seconds), a count is below 1, or
        mem_per_cpu holds a line break.

    Examples
    --------
    >>> Resources("1-00:00:00", 4, 1, 2, "2G").cores
    8
    """

    time: str
    cpus_per_task: int
    nodes: int
    ntasks: int
    mem_per_cpu: str

    def __post_init__(self) -> None:
        try:
            time_seconds(self.time)
        except ValidationError:
            raise ValidationError(
                f"time must be a SLURM time (minutes, MM:SS, HH:MM:SS, D-HH, "
                f"D-HH:MM or D-HH:MM:SS), got {self.time!r}"
            ) from None
        for name in ("cpus_per_task", "nodes", "ntasks"):
            if getattr(self, name) < 1:
                raise ValidationError(
                    f"{name} must be at least 1, got {getattr(self, name)}"
                )
        _one_line(self.mem_per_cpu, "mem_per_cpu")

    @property
    def cores(self) -> int:
        """Return the cores of the job."""
        return self.nodes * self.ntasks * self.cpus_per_task


@dataclass(frozen=True, slots=True)
class Cell:
    """One cell of the matrix: its levels are crossed into run sets.

    study_from_table is its checked constructor.
    """

    number: int  # from 1, in the order of the file: named in messages
    model: str
    kappa: tuple[float, ...]
    n_beads: int
    n_chains: int
    preparations: tuple[str, ...]
    temperatures: tuple[float, ...]
    stages: tuple[str, ...]
    options: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class Study:
    """A study file, read and checked.

    study_from_table is its checked constructor: built directly, it is
    checked only when jobs expands it.
    """

    site: Site
    lammps: Lammps
    runs: Path
    replicas: int
    root_seed: int | None
    stages: tuple[str, ...]
    resources: Mapping[str, Resources]
    preparations: Mapping[str, tuple[str, ...]]
    cells: tuple[Cell, ...]


@dataclass(frozen=True, slots=True)
class Job:
    """One command on one run set at one temperature (none for Kremer-Grest).

    ``temperatures`` holds every temperature of the set a melt job makes,
    and the one a branch reads; it is empty for Kremer-Grest. ``script`` is
    relative to the output directory; ``estimate`` is in seconds. jobs is
    its checked constructor.
    """

    name: str
    stage: str
    set_dir: Path
    temperatures: tuple[float, ...]
    command: tuple[str, ...]
    depends: tuple[str, ...]
    resources: Resources
    script: Path
    estimate: float


# ============================================================
# PUBLIC API
# ============================================================


def read_study(path: Path) -> Study:
    r"""Return the study of a TOML file.

    Parameters
    ----------
    path : Path
        The study file.

    Returns
    -------
    Study
        As :func:`study_from_table` returns it.

    Raises
    ------
    FormatError
        If the file cannot be read or is not TOML.
    ValidationError
        As :func:`study_from_table`.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = Path(tmp) / "study.toml"
    ...     _ = path.write_text("[site]\n")
    ...     try:
    ...         read_study(path)
    ...     except ValidationError as error:
    ...         print(str(error).split(":")[0])
    site.account is required
    """
    try:
        table = tomllib.loads(path.read_text())
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise FormatError(f"{path}: cannot read the study file: {error}") from None
    return study_from_table(table)


def study_from_table(table: Mapping[str, Any]) -> Study:
    """Return the study of a parsed study file, checked.

    Parameters
    ----------
    table : Mapping[str, Any]
        The parsed TOML (the module docstring lists its tables).

    Returns
    -------
    Study
        The study; :func:`jobs` expands it.

    Raises
    ------
    ValidationError
        As :func:`jobs` (the study is expanded once to check it), and
        naming the key: an unknown key or table, a missing or empty required
        one, a value of the wrong type or out of range, a relative runs
        directory or one with white space, a stage without its resources,
        an unknown model, stage or preparation, a stage whose parent stage
        is not run, too few replicas for chi or the artifacts, or chi with
        accelerator flags or a launcher and no plugin.

    Examples
    --------
    >>> study = study_from_table({
    ...     "site": {"account": "CHANGE_ME"},
    ...     "lammps": {"binary": "/home/me/lmp", "flags": "-sf omp -pk omp 1"},
    ...     "study": {"runs": "/scratch/me/study", "stages": ["melt"]},
    ...     "resources": {"melt": {"time": "24:00:00", "cpus_per_task": 16}},
    ...     "preparation": {"crude": {"options": []}},
    ...     "cell": [{"model": "kg", "kappa": [0.0, 1.5], "n_beads": 50,
    ...               "n_chains": 100, "preparation": ["crude"]}],
    ... })
    >>> study.replicas, study.lammps.command(), study.cells[0].kappa
    (16, '/home/me/lmp -sf omp -pk omp 1', (0.0, 1.5))
    """
    _keys(table, {"site", "lammps", "study", "resources", "preparation", "cell"}, "")
    site, lammps = _site(_table(table, "site")), _lammps(_table(table, "lammps"))
    head = _table(table, "study")
    _keys(head, {"runs", "replicas", "root_seed", "stages"}, "study")
    runs = Path(_get(head, "runs", str, "study"))
    if not runs.is_absolute() or re.search(r"\s", str(runs)):
        raise ValidationError(
            f"study.runs must be an absolute path without white space, got {runs}"
        )
    replicas = _get(head, "replicas", int, "study", STUDY_REPLICAS, minimum=1)
    root_seed = _get(head, "root_seed", int, "study", None, minimum=0)
    stages = _stages(_get(head, "stages", list, "study"), "study.stages")
    preparations = {
        name: _preparation(entry, f"preparation.{name}")
        for name, entry in _table(table, "preparation").items()
    }  # fmt: skip
    cells = table.get("cell")
    if not isinstance(cells, list) or not cells:
        raise ValidationError("the study file needs at least one [[cell]]")
    cell_list = tuple(_cell(entry, n + 1, stages) for n, entry in enumerate(cells))
    used = {stage for cell in cell_list for stage in cell.stages}
    resources = _resources(_table(table, "resources"), used, lammps)
    study = Study(site, lammps, runs, replicas, root_seed, stages, resources,
                  preparations, cell_list)  # fmt: skip
    _check_study(study, used)
    for cell in cell_list:
        _check_cell(study, cell)
    jobs(study)  # what only expansion checks: the commands' parsers, histories
    return study


def jobs(study: Study) -> tuple[Job, ...]:
    """Return every job of a study, each after the jobs it depends on.

    Parameters
    ----------
    study : Study
        The study.

    Returns
    -------
    tuple[Job, ...]
        Per cell, per stiffness and per preparation: the melt job, then the
        jobs of the later stages in STAGES order, one per temperature.

    Raises
    ------
    ValidationError
        Naming the cell: a command its own parser refuses, an option the
        study sets itself, a stage without its PILOT_OPTIONS outside
        PILOT_CELL and PILOT_KAPPA, a model with a switch-on without
        temperatures or with one its history has no production at (or
        Kremer-Grest with them), an unknown preparation, or two cells that
        make one run set.

    Examples
    --------
    >>> study = study_from_table({
    ...     "site": {"account": ""},
    ...     "lammps": {"binary": "/home/me/lmp"},
    ...     "study": {"runs": "/scratch/me/study", "stages": ["melt", "kappa-t"]},
    ...     "resources": {s: {"time": "1:00:00", "cpus_per_task": 4}
    ...                   for s in ("melt", "kappa-t")},
    ...     "preparation": {"crude": {"options": []}},
    ...     "cell": [{"model": "kg", "kappa": [1.5], "n_beads": 50,
    ...               "n_chains": 100, "preparation": ["crude"]}],
    ... })
    >>> [(job.name, job.depends) for job in jobs(study)]
    [('N50_k1.5_fjc-melt', ()), ('N50_k1.5_fjc-kappa-t', ('N50_k1.5_fjc-melt',))]
    """
    made: list[Job] = []
    owner: dict[Path, int] = {}
    for cell in study.cells:
        for preparation in cell.preparations:
            for kappa in cell.kappa:
                melt, dt = _melt_job(study, cell, preparation, kappa)
                if melt.set_dir in owner:
                    raise ValidationError(
                        f"the run set {melt.set_dir.name} is made by cells "
                        f"{owner[melt.set_dir]} and {cell.number}; give it once"
                    )
                owner[melt.set_dir] = cell.number
                made += _set_jobs(study, cell, melt, dt)
    return tuple(made)


def notes(study: Study) -> list[str]:
    """Return what a user should know about a study that is not an error.

    Fewer replicas than STUDY_REPLICAS while chi or the artifacts run (a
    pilot may want that; the study's power does not), and cells of a model
    whose cost per bead and step is not measured.

    Examples
    --------
    >>> study = study_from_table({
    ...     "site": {"account": ""},
    ...     "lammps": {"binary": "/home/me/lmp"},
    ...     "study": {"runs": "/r", "replicas": 4, "stages": ["melt", "chi"]},
    ...     "resources": {s: {"time": "1:00:00", "cpus_per_task": 4}
    ...                   for s in ("melt", "chi")},
    ...     "preparation": {"crude": {"options": []}},
    ...     "cell": [{"model": "kg", "kappa": [1.5], "n_beads": 50,
    ...               "n_chains": 100, "preparation": ["crude"]}],
    ... })
    >>> print(notes(study)[0][:58])
    study.replicas is 4, below the 16 of design section 4: chi
    """
    found = []
    used = {stage for cell in study.cells for stage in cell.stages}
    if study.replicas < STUDY_REPLICAS and used & {"chi", "artifacts"}:
        found.append(
            f"study.replicas is {study.replicas}, below the {STUDY_REPLICAS} of "
            "design section 4: chi and the artifacts' lambda* are set by the "
            "number of independent parents; fine for a pilot, not for the study"
        )
    for cell in study.cells:
        if cell.model != runset.KG:
            found.append(
                f"cell {cell.number} ({cell.model}): the wall-time estimate uses "
                "the cost measured for Kremer-Grest (WCA); an attractive model "
                "(longer cutoff) costs more, so check its time limits"
            )
    return found


def output_file(job: Job) -> Path | None:
    """Return the record a branch job writes last; None for a melt job.

    Raises
    ------
    ValidationError
        If the job's stage is not one of STAGES.

    Examples
    --------
    >>> hour = Resources("1:00:00", 1, 1, 1, "")
    >>> job = Job("s-chi", "chi", Path("/r/s"), (0.6,), (), (), hour, Path(), 0.0)
    >>> output_file(job).as_posix()
    '/r/s/chi/T0.6/chi.json'
    """
    if job.stage == MELT:
        return None
    if job.stage not in RECORDS:
        raise ValidationError(
            f"job {job.name}: unknown stage {job.stage!r}; the stages are "
            f"{', '.join(STAGES)}"
        )
    return _record(job.stage, job.set_dir, job.temperatures)


def is_done(job: Job, replicas: int) -> bool:
    """Return whether a job's work is on disk, so it need not run again.

    A melt job is done when its set has ``replicas`` finished productions
    at each of its temperatures (polyequil.melts.runset); a branch job when
    its record (:func:`output_file`) exists. A set that cannot be read as a
    set is not done. The record is not compared with the study: one left by
    other options or fewer replicas counts as done, so delete it when the
    options change.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     hour = Resources("1:00:00", 1, 1, 1, "")
    ...     job = Job("s-melt", "melt", Path(tmp) / "s", (), (), (), hour, Path(), 0.0)
    ...     is_done(job, 1)
    False
    """
    record = output_file(job)
    if record is not None:
        return record.is_file()
    try:
        return all(
            len(runset.productions(job.set_dir, temperature)) >= replicas
            for temperature in (job.temperatures or (None,))
        )
    except ValidationError:
        return False


def estimate_seconds(beads: int, steps: float, cores_per_run: int = 1) -> float:
    """Return the estimated wall time of one LAMMPS run, seconds.

    ``SECONDS_PER_BEAD_STEP * beads * steps / cores_per_run``: the measured
    serial cost, divided evenly among the cores of one run (optimistic for
    many cores).

    Parameters
    ----------
    beads : int
        Beads in the system, at least 1.
    steps : float
        MD steps, at least 0.
    cores_per_run : int, optional
        Cores one LAMMPS run uses, at least 1.

    Returns
    -------
    float
        Seconds.

    Raises
    ------
    ValidationError
        If a count is out of range.

    Examples
    --------
    >>> round(estimate_seconds(5000, 2_000_000) / 60)  # one N = 50 KG replica
    28
    """
    if beads < 1 or steps < 0 or cores_per_run < 1:
        raise ValidationError(
            f"need beads >= 1, steps >= 0 and cores >= 1, got {beads}, {steps}, "
            f"{cores_per_run}"
        )
    return SECONDS_PER_BEAD_STEP * beads * steps / cores_per_run


def time_seconds(text: str) -> int:
    """Return a SLURM time limit in seconds, read as sbatch reads it.

    ``M``, ``M:S``, ``H:M:S``, ``D-H``, ``D-H:M`` and ``D-H:M:S``.

    Raises
    ------
    ValidationError
        If the text is not one of these forms.

    Examples
    --------
    >>> time_seconds("1-12:00:00"), time_seconds("90"), time_seconds("2:30:00")
    (129600, 5400, 9000)
    """
    match = SLURM_TIME.match(text)
    if match is None:
        raise ValidationError(f"not a SLURM time: {text!r}")
    days, hours, minutes, seconds, first, second, third = (
        int(group) if group is not None else None for group in match.groups()
    )
    if days is not None:
        assert hours is not None
        return ((days * 24 + hours) * 60 + (minutes or 0)) * 60 + (seconds or 0)
    assert first is not None
    if third is not None:  # H:M:S
        assert second is not None
        return (first * 60 + second) * 60 + third
    return first * 60 + (second or 0)  # M or M:S


# ============================================================
# PRIVATE HELPERS
# ============================================================

# ----- reading tables -----


def _keys(table: Mapping[str, Any], allowed: set[str], where: str) -> None:
    """Refuse a key of a table that is not allowed, naming it."""
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ValidationError(
            f"unknown key(s) {', '.join(unknown)} in [{where or 'the study file'}]; "
            f"allowed: {', '.join(sorted(allowed))}"
        )


def _table(table: Mapping[str, Any], key: str) -> dict[str, Any]:
    """Return a required top-level table."""
    value = table.get(key)
    if not isinstance(value, dict):
        raise ValidationError(f"the study file lacks the table [{key}]")
    return value


def _entry(value: object, where: str) -> dict[str, Any]:
    """Return a value that must be a table."""
    if not isinstance(value, dict):
        raise ValidationError(f"[{where}] must be a table, got {value!r}")
    return value


def _get(
    table: Mapping[str, Any],
    key: str,
    kind: type,
    where: str,
    default: Any = REQUIRED,
    *,
    minimum: int | None = None,
) -> Any:
    """Return table[key], of type kind (no bool for int), or the default."""
    name = f"{where}.{key}"
    if key not in table:
        if default is REQUIRED:
            raise ValidationError(f"{name} is required")
        return default
    value = table[key]
    wrong = not isinstance(value, kind) or (kind is int and isinstance(value, bool))
    if wrong:
        raise ValidationError(f"{name} must be a {kind.__name__}, got {value!r}")
    if kind is list and not all(isinstance(v, str) for v in value):
        raise ValidationError(f"{name} must be a list of strings, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValidationError(f"{name} must be at least {minimum}, got {value}")
    return value


def _stages(names: Sequence[str], where: str) -> tuple[str, ...]:
    """Return stage names in STAGES order, refusing an unknown one."""
    unknown = [name for name in names if name not in STAGES]
    if unknown:
        raise ValidationError(
            f"{where}: unknown stage(s) {', '.join(unknown)}; the stages are "
            f"{', '.join(STAGES)}"
        )
    return tuple(stage for stage in STAGES if stage in names)


def _one_line(value: Any, name: str) -> Any:
    """Return a string, or each string of a list, refusing a line break.

    Such a value is written into one line of a job script (an #SBATCH
    option, a module name): a line break would start a command there.
    """
    for text in value if isinstance(value, list) else [value]:
        if "\n" in text or "\r" in text:
            raise ValidationError(f"{name} may not hold a newline, got {text!r}")
    return value


def _site(table: dict[str, Any]) -> Site:
    """Return the [site] table; setup lines are shell, the others one line each."""
    _keys(table, {"account", "partition", "modules", "setup", "sbatch"}, "site")

    def line(key: str, kind: type, default: Any) -> Any:
        return _one_line(_get(table, key, kind, "site", default), f"site.{key}")

    return Site(
        account=line("account", str, REQUIRED),
        partition=line("partition", str, ""),
        modules=tuple(line("modules", list, [])),
        setup=tuple(_get(table, "setup", list, "site", [])),
        sbatch=tuple(line("sbatch", list, [])),
    )


def _lammps(table: dict[str, Any]) -> Lammps:
    """Return the [lammps] table; Lammps checks its values."""
    keys = {"binary", "flags", "launcher", "cores_per_run", "threads", "plugin"}
    _keys(table, keys, "lammps")
    return Lammps(
        binary=_get(table, "binary", str, "lammps").strip(),
        flags=_get(table, "flags", str, "lammps", ""),
        launcher=_get(table, "launcher", str, "lammps", ""),
        cores_per_run=_get(table, "cores_per_run", int, "lammps", 1, minimum=1),
        threads=_get(table, "threads", int, "lammps", 1, minimum=1),
        plugin=_get(table, "plugin", str, "lammps", ""),
    )


def _resources(
    table: dict[str, Any], stages: set[str], lammps: Lammps
) -> dict[str, Resources]:
    """Return the [resources.<stage>] tables of the stages that are run."""
    found = {}
    for stage in sorted(stages):
        where = f"resources.{stage}"
        if stage not in table:
            raise ValidationError(f"the study runs {stage} but has no [{where}]")
        entry = _entry(table[stage], where)
        keys = {"time", "cpus_per_task", "nodes", "ntasks", "mem_per_cpu"}
        _keys(entry, keys, where)
        try:
            resources = Resources(
                time=_get(entry, "time", str, where),
                cpus_per_task=_get(entry, "cpus_per_task", int, where),
                nodes=_get(entry, "nodes", int, where, 1),
                ntasks=_get(entry, "ntasks", int, where, 1),
                mem_per_cpu=_get(entry, "mem_per_cpu", str, where, ""),
            )
        except ValidationError as error:
            message = str(error)
            if not message.startswith(where):
                message = f"{where}.{message}"
            raise ValidationError(message) from None
        if resources.cores < lammps.cores_per_run:
            raise ValidationError(
                f"lammps.cores_per_run {lammps.cores_per_run} is more than the "
                f"{resources.cores} cores of [{where}]"
            )
        found[stage] = resources
    return found


def _preparation(entry: object, where: str) -> tuple[str, ...]:
    """Return the melt options of one [preparation.<name>] table."""
    table = _entry(entry, where)
    _keys(table, {"options"}, where)
    return tuple(_get(table, "options", list, where))


def _numbers(table: Mapping[str, Any], key: str, where: str) -> tuple[float, ...]:
    """Return a list of finite numbers (not bools) of a cell."""
    value = table.get(key, [])
    try:
        good = isinstance(value, list) and all(
            is_real(v, numpy=False) and math.isfinite(v) for v in value
        )
    except OverflowError:  # an int beyond the float range (D-370)
        good = False
    if not good:
        raise ValidationError(
            f"{where}: {key} must be a list of numbers, got {value!r}"
        )
    return tuple(float(v) for v in value)


def _cell(entry: object, number: int, stages: tuple[str, ...]) -> Cell:
    """Return one [[cell]] of the study file."""
    where = f"cell {number}"
    table = _entry(entry, where)
    keys = {"model", "kappa", "n_beads", "n_chains", "preparation"}
    _keys(table, keys | {"temperatures", "stages", "options"}, where)
    options = _entry(table.get("options", {}), f"{where} options")
    _keys(options, set(STAGES), f"{where} options")
    kappa = _numbers(table, "kappa", where)
    if not kappa:
        raise ValidationError(f"{where}: kappa needs at least one stiffness")
    return Cell(
        number=number,
        model=_get(table, "model", str, where),
        kappa=tuple(dict.fromkeys(kappa)),
        n_beads=_get(table, "n_beads", int, where, minimum=3),
        n_chains=_get(table, "n_chains", int, where, minimum=1),
        preparations=tuple(_get(table, "preparation", list, where)),
        temperatures=_numbers(table, "temperatures", where),
        stages=_stages(_get(table, "stages", list, where, list(stages)), where),
        options={
            stage: tuple(_get(options, stage, list, f"{where} options"))
            for stage in options
        },
    )


def _check_study(study: Study, used: set[str]) -> None:
    """Refuse a study whose stages cannot run as asked."""
    if "chi" in used and study.replicas < CHI_REPLICAS:
        raise ValidationError(
            f"chi needs at least {CHI_REPLICAS} replicas (half along a box axis, "
            f"half along a diagonal), study.replicas is {study.replicas}"
        )
    if "artifacts" in used and study.replicas < artifacts_driver.MIN_PARENTS:
        raise ValidationError(
            f"artifacts need at least {artifacts_driver.MIN_PARENTS} replicas, "
            f"study.replicas is {study.replicas}"
        )
    lammps = study.lammps
    if "chi" in used and not lammps.plugin:
        if ACCELERATORS.search(lammps.flags):
            raise ValidationError(
                f"chi with the accelerator flags {lammps.flags!r} needs the "
                "plugin (lammps.plugin = orient_field_plugin.so): the Python "
                "field of polyequil-chi cannot run with Kokkos or GPU styles"
            )
        if lammps.launcher.strip():
            raise ValidationError(
                f"chi with the launcher {lammps.launcher!r} needs the plugin "
                "(lammps.plugin = orient_field_plugin.so): the Python field of "
                "polyequil-chi runs on one MPI process only"
            )


# ----- expanding cells -----


def _model(cell: Cell) -> Model:
    """Return the Model of a cell's model folder (polyequil.melts.models)."""
    names = sorted(
        p.name for p in runset.MODELS.iterdir() if (p / "__init__.py").is_file()
    )
    if cell.model not in names:
        raise ValidationError(
            f"cell {cell.number}: unknown model {cell.model!r}; the models are "
            f"{', '.join(names)}"
        )
    model: Model = importlib.import_module(f"polyequil.melts.models.{cell.model}").MODEL
    return model


def _check_cell(study: Study, cell: Cell) -> None:
    """Refuse a cell whose levels or options cannot be run as asked."""
    where = f"cell {cell.number}"
    model = _model(cell)
    if model.switch_on and not cell.temperatures:
        raise ValidationError(
            f"{where}: model {cell.model} needs temperatures, the temperatures "
            "of its productions that the later stages read"
        )
    if not model.switch_on and cell.temperatures:
        raise ValidationError(
            f"{where}: temperatures are for a model with a thermal history; "
            f"{cell.model} runs at T = 1"
        )
    for stage in cell.stages:
        parent = PARENT.get(stage, MELT)
        if parent != MELT and parent not in cell.stages:
            raise ValidationError(
                f"{where}: the stage {stage} needs the stage {parent}"
            )
    for name in cell.preparations:
        if name not in study.preparations:
            raise ValidationError(
                f"{where}: unknown preparation {name!r}; the study file has "
                f"{', '.join(sorted(study.preparations)) or 'none'}"
            )
    for stage, options in cell.options.items():
        given = {word.partition("=")[0] for word in options}
        taken = sorted(given & set(RESERVED[stage]))
        if taken:
            raise ValidationError(
                f"{where}: {stage} options may not give {', '.join(taken)}; "
                "the study sets them"
            )
    piloted = (cell.model, cell.n_beads) == PILOT_CELL
    if not (piloted and max(cell.kappa) <= PILOT_KAPPA):
        for stage, flag in PILOT_OPTIONS.items():
            given = {w.partition("=")[0] for w in cell.options.get(stage, ())}
            if stage in cell.stages and flag not in given:
                raise ValidationError(
                    f"{where}: {stage} needs {flag} in its options: its default "
                    "was piloted for Kremer-Grest chains of N = 50 at T = 1 and "
                    f"k_theta <= {PILOT_KAPPA:g} only"
                )


def _parsed(
    parser: argparse.ArgumentParser, argv: Sequence[str], where: str
) -> argparse.Namespace:
    """Return argv parsed by a command's parser, or refuse it with its message."""
    with usage_errors(where):
        return parser.parse_args(list(argv))


def _job_count(study: Study, stage: str) -> int:
    """Return the LAMMPS runs a stage's job runs at once (its --jobs)."""
    return study.resources[stage].cores // study.lammps.cores_per_run


def _record(stage: str, set_dir: Path, temperatures: tuple[float, ...]) -> Path:
    """Return the record a stage writes last in a set, at its temperature."""
    folder, name = RECORDS[stage]
    out = set_dir / folder
    if temperatures:
        out /= temperature_label(temperatures[0])
    return out / name


def _melt_job(
    study: Study, cell: Cell, preparation: str, kappa: float
) -> tuple[Job, float]:
    """Return the melt job of one run set (also when the melt is not run).

    Also returns the timestep of the set's productions, tau.
    """
    model = _model(cell)
    argv = ["--runs", str(study.runs), "--kappa", repr(kappa)]
    argv += ["--replicas", str(study.replicas), "--n-beads", str(cell.n_beads)]
    argv += ["--n-chains", str(cell.n_chains), *study.preparations[preparation]]
    argv += cell.options.get(MELT, ())
    if study.root_seed is not None:
        argv += ["--root-seed", str(study.root_seed)]
    argv += ["--lammps", study.lammps.command()]
    where = f"cell {cell.number}, melt"
    if MELT in cell.stages:
        argv += ["--jobs", str(_job_count(study, MELT))]
    a = _parsed(melt_driver._parser(model), argv, where)
    try:
        (set_dir,) = melt_driver.set_directories(model, argv)
    except ValidationError as error:
        raise ValidationError(f"{where}: {error}") from None
    steps, timestep = a.production_steps, runset.KG_TIMESTEP
    if model.switch_on:
        steps, timestep = _history_steps(a, cell), a.timestep
    seconds = 0.0
    if MELT in cell.stages:
        seconds = _wall(study, cell, MELT, steps)
    command = (melt_driver._parser(model).prog, *argv)
    script = Path(set_dir.name, f"{MELT}.slurm")
    resources = study.resources.get(MELT) or Resources(*NO_RESOURCES)
    job = Job(f"{set_dir.name}-{MELT}", MELT, set_dir, cell.temperatures, command,
              (), resources, script, seconds)  # fmt: skip
    return job, timestep


def _history_steps(a: argparse.Namespace, cell: Cell) -> float:
    """Return the steps of a replica's switch-on, history and productions.

    Refuses a cell temperature at which the history has no production.
    """
    stages = schedule(
        a.history, temperature=a.temperature, timestep=a.timestep,
        hold_time=a.hold_time, cooling_rate=a.cooling_rate,
        temperature_step=a.temperature_step, step_time=a.step_time,
    )  # fmt: skip
    produced = [stage.t_stop for stage in stages]
    for temperature in cell.temperatures:
        if not any(abs(temperature - t) <= TOLERANCE for t in produced):
            raise ValidationError(
                f"cell {cell.number}: temperature {temperature:g} is not one at "
                f"which the history has a production "
                f"({', '.join(f'{t:g}' for t in produced)})"
            )
    switch = time_steps(a.switch_time, a.timestep, "switch_time")
    history = sum(stage.ramp_steps + stage.hold_steps for stage in stages)
    return float(switch + history + a.production_steps * len(stages))


def _wall(study: Study, cell: Cell, stage: str, steps: float) -> float:
    """Return a job's estimated wall time from one parent's MD steps."""
    waves = math.ceil(study.replicas / _job_count(study, stage))
    beads = cell.n_beads * cell.n_chains
    return waves * estimate_seconds(beads, steps, study.lammps.cores_per_run)


def _steps(
    stage: str, b: argparse.Namespace, study: Study, beads: int, dt: float
) -> float:
    """Return the MD steps one parent costs in a branched stage.

    From the options the command was given (b, its parsed arguments, with
    the command's defaults) and the set's timestep dt.
    """
    if stage == "kappa-t":
        run = b.run_time or kappa_t_driver.default_run_time(beads)
        response = len(b.ages) * (2 * len(b.strains) + 1) * (b.discard + run) / dt
        return float(response + _npt_steps(b, dt))
    if stage == "chi":
        fields = 1 + 2 * len(b.strengths or CHI_DEFAULT_FIELD_OVER_T)
        field = 1.0 if study.lammps.plugin else PYTHON_FIELD_COST
        return float(field * fields * (b.discard + b.run_time) / dt)
    if stage == "power-analysis":
        return float(b.run_time / dt)
    if stage == "artifacts":
        levels = sum(len(getattr(b, f"{op}_amplitudes")) for op in b.operators)
        branches = len(ZERO_BRANCHES) + levels
        return float(branches * (b.capped_time + b.free_time + b.production) / dt)
    return 0.0  # artifacts-analyse runs no LAMMPS


def _npt_steps(b: argparse.Namespace, dt: float) -> float:
    """Return the steps of a parent's NPT run of kappa-t, 0 without one (D-232).

    As the driver's plan: (max(discard, NPT_DISCARD_DAMPINGS x damping) +
    npt_time) / dt.
    """
    if not b.npt_time:
        return 0.0
    damping = kappa_t_driver.NPT_DAMPING if b.npt_damping is None else b.npt_damping
    discard = max(b.discard, kappa_t_driver.NPT_DISCARD_DAMPINGS * damping)
    return float((discard + b.npt_time) / dt)


def _branch_job(
    study: Study,
    cell: Cell,
    melt: Job,
    stage: str,
    temperature: float | None,
    dt: float,
) -> Job:
    """Return the job of one later stage on a set at one temperature."""
    label = "" if temperature is None else f"-{temperature_label(temperature)}"
    temperatures = () if temperature is None else (temperature,)
    jobs_option = ["--jobs", str(_job_count(study, stage))]
    if stage == "artifacts-analyse":
        out = _record("artifacts", melt.set_dir, temperatures).parent
        argv = [str(out), *cell.options.get(stage, ()), *jobs_option]
    else:
        argv = [str(melt.set_dir)]
        argv += [] if temperature is None else ["--temperature", repr(temperature)]
        argv += [*cell.options.get(stage, ()), "--lammps", study.lammps.command()]
        argv += jobs_option
        if stage == "chi" and study.lammps.plugin:
            argv += ["--plugin", study.lammps.plugin]
    b = _parsed(PARSERS[stage](), argv, f"cell {cell.number}, {stage}")
    parent = PARENT[stage]
    depends: tuple[str, ...] = ()
    if parent in cell.stages:
        suffix = label if parent != MELT else ""
        depends = (f"{melt.set_dir.name}-{parent}{suffix}",)
    steps = _steps(stage, b, study, cell.n_beads * cell.n_chains, dt)
    name = f"{melt.set_dir.name}-{stage}{label}"
    script = Path(melt.set_dir.name, f"{stage}{label}.slurm")
    command = (COMMANDS[stage], *argv)
    seconds = _wall(study, cell, stage, steps)
    return Job(name, stage, melt.set_dir, temperatures, command, depends,
               study.resources[stage], script, seconds)  # fmt: skip


def _set_jobs(study: Study, cell: Cell, melt: Job, dt: float) -> list[Job]:
    """Return the jobs of one run set: its melt (if run), then the branches."""
    made = [melt] if MELT in cell.stages else []
    for stage in cell.stages:
        if stage == MELT:
            continue
        for temperature in cell.temperatures or (None,):
            made.append(_branch_job(study, cell, melt, stage, temperature, dt))
    return made
