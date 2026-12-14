"""
Read back a run set made by the melt driver: its finished productions.

The driver (polyequil.melts.driver) writes a set as replica directories
rep<NNN>/, each with a seeds.json. The commands that measure a response on a
finished set (polyequil.isothermal_compressibility,
polyequil.orientational_susceptibility) must run the model, temperature,
timestep and thermostat of the production they continue. This module is the
one place that knows where a set keeps them:

- The model is ``seeds.json["model"]["name"]``. A replica without that record
  is a Kremer-Grest replica: polyequil-kg writes none, and neither did the
  sets made before the models shared a driver.
- A Kremer-Grest production is in the replica directory, at T = 1 with
  timestep 0.01 and thermostat damping time 2 (KG_TEMPERATURE, KG_TIMESTEP,
  KG_DAMPING: the numbers written in stages/production.in and
  protocols/handover.in; a test compares them with those files).
- A model with a switch-on has one production per stage of its thermal
  history, in rep<NNN>/<stage>/ (T<temperature>). Its temperature and
  timestep are the stage's ``t_stop`` and ``timestep`` under
  ``seeds.json["stages"]``, and the damping time
  ``seeds.json["damping_times"]["thermostat"]`` (TDAMP for replicas made
  before that was recorded, DEFECTS.md D-022).
- A production is finished when its directory holds final.restart (RESTART),
  the file the production writes last, just after its last frame as a data
  file, final.data (FINAL_DATA).

The reader refuses what it cannot read rather than guess: a set that is not
a directory, a directory named rep<anything but digits>, a seeds.json that
exists and is not a JSON object (only a missing one is an empty record), a
stage whose numbers are not positive and finite.

The rules the two response commands share are here too, each once: the
bending stiffness of a set and when one given on the command line is
accepted (kappa), the timestep (timestep), the folder of a production's
output (output_directory), the paths LAMMPS can take unquoted (lammps_path),
the variables of the production's force field (forcefield_variables) and the
replicas that are left out (unfinished_note). The names the driver and this
reader share (MODELS, KG, TABLES, TDAMP, model_variables) are defined here
and imported by the driver. Temperatures are in epsilon / k_B, times in tau.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ----- local -----
from polyequil._run import read_json
from polyequil._validation import is_int, is_real
from polyequil.errors import ValidationError
from polyequil.melts.history import TOLERANCE
from polyequil.melts.model import FORCEFIELD

# ============================================================
# CONSTANTS
# ============================================================

MODELS = Path(__file__).resolve().parent / "models"  # one folder per model
KG = "kg"  # the model of a replica whose seeds.json names none
KG_TEMPERATURE = 1.0  # stages/production.in: fix langevin 1.0 1.0 ...
KG_TIMESTEP = 0.01  # stages/production.in: timestep, tau
KG_DAMPING = 2.0  # stages/production.in: damping time of fix langevin, tau
TABLES = "tables"  # in a replica: the model's tabulated potentials
# Damping time of the Langevin thermostat, tau: switch-on, stages and
# production of a model with a switch-on. The driver passes it to every run
# and records it ("damping_times"), so no file's default decides (D-022).
TDAMP = 2.0
# In a production directory: the restart file the production writes last, so
# a production that has it is finished; polyequil-chi starts from it.
RESTART = "final.restart"
# In a production directory: the last frame as a data file, written just
# before RESTART; polyequil-artifacts branches from it.
FINAL_DATA = "final.data"
# In a production directory: the production's text dump (stages/production.in:
# id mol type x y z ix iy iz vx vy vz), on its two-rate frame grid.
DUMP = "traj.lammpstrj"
# In a production directory: the production's log (stages/production.in,
# stages/nvt.in), one thermo block per segment.
PRODUCTION_LOG = "log.production.lammps"
# A timestep given on a command line is the set's if it differs by no more
# than this, relatively (a decimal text read back as a float).
TIMESTEP_TOLERANCE = 1e-12

# ============================================================
# TYPES
# ============================================================


@dataclass(frozen=True, slots=True)
class Production:
    """One NVT production of a run set, and how it was run.

    Parameters
    ----------
    replica : Path
        The replica directory rep<NNN>/ (seeds.json, initial.data, tables/).
    number : int
        The replica's number, the NNN of its directory name; at least 0.
    directory : Path
        Where the production is (traj.lammpstrj, final.restart): the replica
        directory for Kremer-Grest, rep<NNN>/T<temperature>/ otherwise.
    model : str
        Name of the model: the folder of polyequil/melts/models that holds
        its forcefield.in ("kg", "grest", "hsu_kremer").
    temperature : float
        Temperature of the thermostat, epsilon / k_B.
    timestep : float
        Timestep, tau.
    damping : float
        Damping time of the Langevin thermostat, tau.
    stage : int or None
        Index of the production's stage in the thermal history, at least 0;
        None for Kremer-Grest, which has no history. ``stage is None`` is
        how this module tells a production without a switch-on.

    Raises
    ------
    ValidationError
        If number or stage is not an integer of at least 0, model is not a
        non-empty string, or temperature, timestep or damping is not a real
        number that is positive and finite.

    Examples
    --------
    >>> replica = Path("runs/N50_k1.5_fjc/rep003")
    >>> production = Production(replica, 3, replica, "kg", 1.0, 0.01, 2.0, None)
    >>> production.number, production.directory.name, production.temperature
    (3, 'rep003', 1.0)
    """

    replica: Path
    number: int
    directory: Path
    model: str
    temperature: float
    timestep: float
    damping: float
    stage: int | None

    def __post_init__(self) -> None:
        where = f"{self.directory}: "
        if not _is_count(self.number):
            raise ValidationError(
                f"{where}number must be an integer of at least 0, got {self.number!r}"
            )
        if self.stage is not None and not _is_count(self.stage):
            raise ValidationError(
                f"{where}stage must be None or an integer of at least 0, "
                f"got {self.stage!r}"
            )
        if not isinstance(self.model, str) or not self.model:
            raise ValidationError(f"{where}model must be a name, got {self.model!r}")
        for name in ("temperature", "timestep", "damping"):
            value = getattr(self, name)
            if not _is_positive(value):
                raise ValidationError(
                    f"{where}{name} must be a positive, finite number, got {value!r}"
                )


# ============================================================
# PUBLIC API
# ============================================================


def temperatures(set_dir: Path) -> list[float]:
    """Return the temperatures of a set's productions, in the order of its history.

    Parameters
    ----------
    set_dir : Path
        Run-set directory (it holds rep<NNN>/).

    Returns
    -------
    list[float]
        ``[1.0]`` for a Kremer-Grest set; otherwise the temperature every
        stage of the thermal history ends at, first stage first, whether or
        not its productions are finished. Empty if the directory holds no
        replica.

    Raises
    ------
    ValidationError
        If ``set_dir`` is not a directory or cannot be read as a set (see
        :func:`productions`), or the replicas differ in model or in the
        temperatures of their stages.

    Examples
    --------
    >>> import tempfile
    >>> from polyequil.melts.runset import temperatures
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     (Path(tmp) / "rep000").mkdir()
    ...     temperatures(Path(tmp))
    [1.0]
    """
    replicas = _replicas(set_dir)
    if not replicas:
        return []
    if not _switch_on(_model(set_dir, replicas)):
        return [KG_TEMPERATURE]
    found = {
        tuple(record["t_stop"] for _, record in _stages(replica, seeds))
        for _, replica, seeds in replicas
    }
    if len(found) != 1:
        raise ValidationError(
            f"{set_dir}: the replicas differ in the temperatures of their "
            f"stages: {sorted(found)}"
        )
    return list(found.pop())


def productions(set_dir: Path, temperature: float | None = None) -> list[Production]:
    """Return the finished productions of a set at one temperature.

    Parameters
    ----------
    set_dir : Path
        Run-set directory (it holds rep<NNN>/).
    temperature : float, optional
        Which of the set's temperatures (:func:`temperatures`). It may be
        left out if the set has one.

    Returns
    -------
    list[Production]
        One entry per replica whose production at that temperature is
        finished (its directory holds final.restart), by replica number.
        Empty if none is, or the directory holds no replica;
        :func:`unfinished_note` names the replicas left out.

    Raises
    ------
    ValidationError
        If ``set_dir`` is not a directory; it holds a directory named
        ``rep...`` that is not ``rep<digits>``, or two with the same number;
        a seeds.json exists and is not a JSON object; the set has several
        temperatures and none is named (the message lists them) or it has
        no production at ``temperature``; the replicas differ in model,
        stages, timestep or damping time; or a seeds.json of a model with a
        switch-on lacks a record of its stages with an index of at least 0
        and a positive, finite ``t_stop`` and ``timestep``.

    Examples
    --------
    Two Kremer-Grest replicas, of which the first is finished:

    >>> import tempfile
    >>> from polyequil.melts.runset import productions
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     for name in ("rep000", "rep001"):
    ...         (Path(tmp) / name).mkdir()
    ...     _ = (Path(tmp) / "rep000" / "final.restart").write_bytes(b"")
    ...     found = productions(Path(tmp))
    >>> [(p.number, p.model, p.temperature, p.timestep) for p in found]
    [(0, 'kg', 1.0, 0.01)]
    """
    return [p for p in _all(set_dir, temperature) if (p.directory / RESTART).exists()]


def unfinished_note(set_dir: Path, temperature: float | None = None) -> str:
    """Return a sentence naming the replicas :func:`productions` leaves out.

    Parameters
    ----------
    set_dir : Path
        Run-set directory.
    temperature : float, optional
        As for :func:`productions`.

    Returns
    -------
    str
        The set, the reason (no final.restart where the production is) and
        the replicas whose production is not finished; empty if all are.

    Raises
    ------
    ValidationError
        As :func:`productions`.

    Examples
    --------
    >>> import tempfile
    >>> from polyequil.melts.runset import unfinished_note
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     for name in ("rep000", "rep001"):
    ...         (Path(tmp) / name).mkdir()
    ...     _ = (Path(tmp) / "rep000" / "final.restart").write_bytes(b"")
    ...     note = unfinished_note(Path(tmp))
    >>> note.split(": ", 1)[1]
    'not measured, their production is not finished (no final.restart): rep001'
    """
    left = [
        p for p in _all(set_dir, temperature) if not (p.directory / RESTART).exists()
    ]
    if not left:
        return ""
    restart = left[0].directory.relative_to(left[0].replica) / RESTART
    names = ", ".join(production.replica.name for production in left)
    return (
        f"{set_dir}: not measured, their production is not finished "
        f"(no {restart}): {names}"
    )


def kappa(productions: Sequence[Production], ktheta: float | None = None) -> float:
    """Return the bending stiffness a set's productions ran with, epsilon.

    This is the one rule for the stiffness of a response run: it is the
    ``kappa`` the replicas' seeds.json records, and a value given by the
    user can confirm it or stand in where none is recorded, never replace
    it (DEFECTS.md D-047).

    Parameters
    ----------
    productions : Sequence[Production]
        Productions of one set (:func:`productions`), at least one.
    ktheta : float, optional
        The stiffness the user gave (--ktheta), finite.

    Returns
    -------
    float
        ``kappa`` of the replicas' seeds.json; ``ktheta`` if none of them
        records one.

    Raises
    ------
    ValidationError
        If there is no production; ``ktheta`` is not a finite number; a
        seeds.json is not a JSON object or its ``kappa`` not a finite
        number; the replicas differ in ``kappa``; one records none and
        ``ktheta`` is not given; or ``ktheta`` is not the recorded value.

    Examples
    --------
    >>> import json, tempfile
    >>> from polyequil.melts.runset import kappa, productions
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     replica = Path(tmp) / "rep000"
    ...     replica.mkdir()
    ...     _ = (replica / "final.restart").write_bytes(b"")
    ...     _ = (replica / "seeds.json").write_text(json.dumps({"kappa": 1.5}))
    ...     kappa(productions(Path(tmp))), kappa(productions(Path(tmp)), 1.5)
    (1.5, 1.5)
    """
    if not productions:
        raise ValidationError("need at least one production to read kappa from")
    if ktheta is not None and not _is_finite(ktheta):
        raise ValidationError(f"ktheta must be a finite number, got {ktheta!r}")
    recorded = set()
    missing = []
    for production in productions:
        path = production.replica / "seeds.json"
        seeds = _seeds(production.replica)
        if "kappa" not in seeds:
            missing.append(path)
        elif not _is_finite(seeds["kappa"]):
            raise ValidationError(
                f"{path}: kappa must be a finite number, got {seeds['kappa']!r}"
            )
        else:
            recorded.add(float(seeds["kappa"]))
    if len(recorded) > 1:
        raise ValidationError(f"the replicas differ in kappa: {sorted(recorded)}")
    if ktheta is None:
        if missing:
            raise ValidationError(f"{missing[0]} gives no kappa; pass --ktheta")
        return recorded.pop()
    if recorded and ktheta not in recorded:
        raise ValidationError(
            f"--ktheta {ktheta:g} is not the bending stiffness of the set, kappa "
            f"= {recorded.pop():g} in {productions[0].replica.parent}/rep*/"
            "seeds.json; leave --ktheta out"
        )
    return float(ktheta)


def timestep(productions: Sequence[Production], dt: float | None = None) -> float:
    """Return the timestep of a set's productions, tau; refuse another one.

    Parameters
    ----------
    productions : Sequence[Production]
        Productions of one set (:func:`productions`), at least one.
    dt : float, optional
        The timestep the user gave (--dt).

    Returns
    -------
    float
        The productions' timestep.

    Raises
    ------
    ValidationError
        If there is no production, or ``dt`` differs from their timestep
        by more than TIMESTEP_TOLERANCE, relatively.

    Examples
    --------
    >>> replica = Path("runs/N50_k1.5_fjc/rep003")
    >>> production = Production(replica, 3, replica, "kg", 1.0, 0.01, 2.0, None)
    >>> timestep([production]), timestep([production], 0.01)
    (0.01, 0.01)
    """
    if not productions:
        raise ValidationError("need at least one production to read the timestep from")
    value = productions[0].timestep
    if dt is not None and not math.isclose(dt, value, rel_tol=TIMESTEP_TOLERANCE):
        raise ValidationError(
            f"{productions[0].replica.parent}: --dt {dt:g} is not the timestep of "
            f"the production, {value:g}; leave --dt out"
        )
    return value


def output_directory(out: Path, production: Production) -> Path:
    """Return where under ``out`` the results for a production's temperature go.

    ``out`` itself for Kremer-Grest and ``out/T<temperature>`` for a
    production of a thermal history: the production's place in its replica.

    Examples
    --------
    >>> replica = Path("runs/grest_N50/rep003")
    >>> cold = Production(replica, 3, replica / "T0.6", "grest", 0.6, 0.005, 2.0, 1)
    >>> output_directory(Path("runs/grest_N50/chi"), cold).as_posix()
    'runs/grest_N50/chi/T0.6'
    """
    return out / production.directory.relative_to(production.replica)


def lammps_path(path: Path) -> Path:
    """Return a path as a LAMMPS file can take it from a variable, unquoted.

    Parameters
    ----------
    path : Path
        A file or folder a response run reads (``read_data ${datafile}``).

    Returns
    -------
    Path
        The absolute path: a run is made in another directory.

    Raises
    ------
    ValidationError
        If the absolute path contains white space: LAMMPS splits a
        substituted variable there (DEFECTS.md D-049).

    Examples
    --------
    >>> from polyequil.melts.runset import lammps_path
    >>> lammps_path(Path("/runs/N50_k1.5_fjc/rep003/initial.data")).name
    'initial.data'
    """
    absolute = path.resolve()
    if any(character.isspace() for character in str(absolute)):
        raise ValidationError(
            f"LAMMPS cannot take a path with white space: {str(absolute)!r}; "
            "move or link the set to a path without one"
        )
    return absolute


def model_variables(seeds: dict[str, Any]) -> dict[str, object]:
    """Return the LAMMPS variables a replica's model recorded for its forcefield.in.

    Parameters
    ----------
    seeds : dict[str, Any]
        Content of the replica's seeds.json.

    Returns
    -------
    dict[str, object]
        What the model's write_files returned when the replica was prepared
        (``seeds["model"]["variables"]``); empty for a replica without a
        model record.

    Raises
    ------
    ValidationError
        If the model record or its variables is not a mapping, or a variable
        is not a string or a finite number under a name that is a string.

    Examples
    --------
    >>> from polyequil.melts.runset import model_variables
    >>> model_variables({"model": {"name": "toy", "variables": {"rcut": 2.5}}})
    {'rcut': 2.5}
    >>> model_variables({"kappa": 1.5})
    {}
    """
    record = seeds.get("model", {})
    variables = record.get("variables", {}) if isinstance(record, dict) else None
    if not isinstance(variables, dict):
        raise ValidationError(
            "the model record of seeds.json must be a mapping that holds its "
            f"LAMMPS variables as a mapping, got {record!r}"
        )
    for name, value in variables.items():
        if not isinstance(name, str) or not (
            isinstance(value, str) or _is_finite(value)
        ):
            raise ValidationError(
                f"the model record of seeds.json holds the LAMMPS variable {name!r} "
                f"= {value!r}; need a string or a finite number"
            )
    return dict(variables)


def forcefield_variables(
    production: Production, ktheta: float, reserved: Collection[str] = ()
) -> dict[str, object]:
    """Return the LAMMPS variables the force field of a production needs.

    Parameters
    ----------
    production : Production
        One production of a set (:func:`productions`).
    ktheta : float
        Bending stiffness, epsilon: :func:`kappa` of the set.
    reserved : Collection[str], optional
        Names of the caller's own LAMMPS variables, which the model's may
        not replace.

    Returns
    -------
    dict[str, object]
        ``model``: the folder whose forcefield.in the production ran, to be
        included as ``${model}/forcefield.in``; ``ktheta``; and, for a model
        with a switch-on, ``tables`` (the absolute path of the replica's
        tables/) and the model's own variables (:func:`model_variables`).

    Raises
    ------
    ValidationError
        If polyequil has no folder with a forcefield.in for the model;
        ``ktheta`` is not a finite number; the replica's seeds.json or its
        model record cannot be read (:func:`model_variables`); a variable
        of the model is named ``model``, ``ktheta``, ``tables`` or one of
        ``reserved`` (DEFECTS.md D-048); or tables/ holds a file and its
        path contains white space (:func:`lammps_path`).

    Examples
    --------
    >>> import tempfile
    >>> from polyequil.melts.runset import forcefield_variables, productions
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     replica = Path(tmp) / "rep000"
    ...     replica.mkdir()
    ...     _ = (replica / "final.restart").write_bytes(b"")
    ...     variables = forcefield_variables(productions(Path(tmp))[0], 1.5)
    >>> variables["ktheta"], Path(str(variables["model"])).name
    (1.5, 'kg')
    """
    folder = MODELS / production.model
    if not (folder / FORCEFIELD).is_file():
        raise ValidationError(
            f"{production.replica}: no force field for the model "
            f"{production.model!r} ({folder / FORCEFIELD} is missing)"
        )
    if not _is_finite(ktheta):
        raise ValidationError(f"ktheta must be a finite number, got {ktheta!r}")
    variables: dict[str, object] = {"model": folder, "ktheta": float(ktheta)}
    if production.stage is None:
        return variables
    tables = production.replica.resolve() / TABLES
    if tables.is_dir() and any(tables.iterdir()):  # else no file reads ${tables}
        tables = lammps_path(tables)
    variables["tables"] = tables
    own = model_variables(_seeds(production.replica))
    clash = sorted(set(own) & (set(variables) | set(reserved)))
    if clash:
        raise ValidationError(
            f"{production.replica / 'seeds.json'}: the model's LAMMPS variable(s) "
            f"{clash} would replace the command's own"
        )
    return variables | own


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _is_count(value: object) -> bool:
    """Return whether value is an integer of at least 0 (and not a bool)."""
    return is_int(value, numpy=False) and value >= 0


def _is_finite(value: object) -> bool:
    """Return whether value is a real number (not a bool) that is finite."""
    try:
        return is_real(value, numpy=False) and math.isfinite(value)
    except OverflowError:  # an int beyond the float range is not finite (D-370)
        return False


def _is_positive(value: object) -> bool:
    """Return whether value is a real number that is finite and above 0."""
    return _is_finite(value) and value > 0.0  # type: ignore[operator]


def _switch_on(model: str) -> bool:
    """Return whether a model's productions follow a switch-on and a history.

    Every model but Kremer-Grest; a production built for one has a stage.
    """
    return model != KG


def _seeds(replica: Path) -> dict[str, Any]:
    """Return a replica's seeds.json; a missing file is an empty record.

    Raises ValidationError for a file that exists and is not a JSON object.
    """
    path = replica / "seeds.json"
    if not path.exists():
        return {}
    seeds = read_json(path)
    if seeds is None:
        raise ValidationError(f"{path}: not a readable JSON object")
    return seeds


def _replicas(set_dir: Path) -> list[tuple[int, Path, dict[str, Any]]]:
    """Return (number, directory, seeds.json) of every replica, by number.

    Raises ValidationError unless set_dir is a directory whose rep*
    directories are all named rep<digits>, each number once.
    """
    if not set_dir.is_dir():
        raise ValidationError(f"{set_dir} is not a directory")
    found: dict[int, Path] = {}
    for path in sorted(set_dir.glob("rep*")):
        if not path.is_dir():
            continue
        match = re.fullmatch(r"rep(\d+)", path.name)
        if match is None:
            raise ValidationError(
                f"{path}: not a replica directory name (rep<digits>); move it "
                "out of the set"
            )
        number = int(match.group(1))
        if number in found:
            raise ValidationError(
                f"{set_dir}: {found[number].name} and {path.name} have the same number"
            )
        found[number] = path
    return [(number, found[number], _seeds(found[number])) for number in sorted(found)]


def _model(set_dir: Path, replicas: list[tuple[int, Path, dict[str, Any]]]) -> str:
    """Return the one model of a set's replicas; raise if they name several."""
    names = set()
    for _, replica, seeds in replicas:
        record = seeds.get("model", {"name": KG})
        name = record.get("name") if isinstance(record, dict) else None
        if not isinstance(name, str):
            raise ValidationError(
                f"{replica / 'seeds.json'}: the model record names no model"
            )
        names.add(name)
    if len(names) != 1:
        raise ValidationError(
            f"{set_dir}: the replicas differ in model: {', '.join(sorted(names))}"
        )
    return names.pop()


def _stages(replica: Path, seeds: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Return (directory name, record) of a replica's stages, first stage first.

    Each record is checked to hold an ``index`` of at least 0 and a
    positive, finite ``t_stop`` and ``timestep`` (DEFECTS.md D-041).
    """
    path = replica / "seeds.json"
    stages = seeds.get("stages")
    if not isinstance(stages, dict) or not stages:
        raise ValidationError(f"{path}: no record of the stages of the history")
    for name, record in stages.items():
        good = (
            isinstance(record, dict)
            and _is_count(record.get("index"))
            and _is_positive(record.get("t_stop"))
            and _is_positive(record.get("timestep"))
        )
        if not good:
            raise ValidationError(
                f"{path}: stage {name!r} needs an index of at least 0 and a "
                f"positive, finite t_stop and timestep, got {record!r}"
            )
    return sorted(stages.items(), key=lambda item: int(item[1]["index"]))


def _choose(set_dir: Path, available: list[float], temperature: float | None) -> float:
    """Return the set's temperature that was asked for, or its only one."""
    listed = ", ".join(f"{value:g}" for value in available)
    if temperature is None:
        if len(available) != 1:
            raise ValidationError(
                f"{set_dir} has productions at several temperatures; name one "
                f"with --temperature: {listed}"
            )
        return available[0]
    for value in available:
        if abs(value - temperature) <= TOLERANCE:
            return value
    raise ValidationError(
        f"{set_dir} has no production at T = {temperature:g}; its "
        f"temperatures: {listed}"
    )


def _all(set_dir: Path, temperature: float | None) -> list[Production]:
    """Return every replica's production at one temperature, finished or not.

    Raises ValidationError as :func:`productions` does.
    """
    replicas = _replicas(set_dir)
    if not replicas:
        return []
    model = _model(set_dir, replicas)
    chosen = _choose(set_dir, temperatures(set_dir), temperature)
    found = [
        _production(number, replica, seeds, model, chosen)
        for number, replica, seeds in replicas
    ]
    for name in ("timestep", "damping"):
        values = {getattr(production, name) for production in found}
        if len(values) > 1:
            raise ValidationError(
                f"{set_dir}: the replicas differ in {name}: {sorted(values)}"
            )
    return found


def _production(
    number: int, replica: Path, seeds: dict[str, Any], model: str, temperature: float
) -> Production:
    """Return a replica's production at one of the set's temperatures."""
    if not _switch_on(model):
        return Production(
            replica, number, replica, KG, KG_TEMPERATURE, KG_TIMESTEP, KG_DAMPING, None
        )
    path = replica / "seeds.json"
    at = [
        (name, record)
        for name, record in _stages(replica, seeds)
        if record["t_stop"] == temperature
    ]
    if len(at) != 1:
        raise ValidationError(
            f"{path}: {len(at)} stages end at T = {temperature:g}; need one"
        )
    name, record = at[0]
    times = seeds.get("damping_times", {})
    damping = times.get("thermostat", TDAMP) if isinstance(times, dict) else times
    try:
        return Production(
            replica, number, replica / name, model, float(record["t_stop"]),
            float(record["timestep"]), damping, record["index"],
        )  # fmt: skip
    except ValidationError as exc:
        raise ValidationError(f"{path}: {exc}") from exc
