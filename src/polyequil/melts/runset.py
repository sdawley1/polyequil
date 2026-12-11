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
- A production is finished when its directory holds final.restart.

The names the driver and this reader share (TABLES, TDAMP, model_variables)
are defined here and imported by the driver. Temperatures are in epsilon /
k_B, times in tau.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ----- local -----
from polyequil._run import read_json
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
FINISHED = "final.restart"  # in a production directory: the production is done

# ============================================================
# TYPES
# ============================================================


@dataclass(frozen=True, slots=True)
class Production:
    """One finished NVT production of a run set, and how it was run.

    Parameters
    ----------
    replica : Path
        The replica directory rep<NNN>/ (seeds.json, initial.data, tables/).
    number : int
        The replica's number, the NNN of its directory name.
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
        Index of the production's stage in the thermal history; None for
        Kremer-Grest, which has no history.

    Raises
    ------
    ValidationError
        If temperature, timestep or damping is not positive and finite.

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
        for name in ("temperature", "timestep", "damping"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValidationError(
                    f"{self.directory}: {name} must be positive and finite, got {value}"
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
        If the replicas differ in model or in the temperatures of their
        stages, or a seeds.json of a model with a switch-on lacks a readable
        record of its stages.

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
    if _model(set_dir, replicas) == KG:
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
        Empty if none is, or the directory holds no replica.

    Raises
    ------
    ValidationError
        If the set has several temperatures and none is named (the message
        lists them), it has no production at ``temperature``, the replicas
        differ in model, stages, timestep or damping time, or a seeds.json
        of a model with a switch-on lacks a readable record of its stages.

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
    replicas = _replicas(set_dir)
    if not replicas:
        return []
    model = _model(set_dir, replicas)
    chosen = _choose(set_dir, temperatures(set_dir), temperature)
    found = []
    for number, replica, seeds in replicas:
        production = _production(number, replica, seeds, model, chosen)
        if (production.directory / FINISHED).exists():
            found.append(production)
    for name in ("timestep", "damping"):
        values = {getattr(production, name) for production in found}
        if len(values) > 1:
            raise ValidationError(
                f"{set_dir}: the replicas differ in {name}: {sorted(values)}"
            )
    return found


def model_variables(seeds: dict[str, Any]) -> dict[str, object]:
    """Return the LAMMPS variables a replica's model recorded for its forcefield.in.

    ``seeds`` is the content of the replica's seeds.json; the variables are
    what the model's write_files returned when the replica was prepared
    (none for a replica without a model record).

    Examples
    --------
    >>> from polyequil.melts.runset import model_variables
    >>> model_variables({"model": {"name": "toy", "variables": {"rcut": 2.5}}})
    {'rcut': 2.5}
    >>> model_variables({"kappa": 1.5})
    {}
    """
    variables: dict[str, object] = seeds.get("model", {}).get("variables", {})
    return variables


def forcefield_variables(
    production: Production, ktheta: float | None = None
) -> dict[str, object]:
    """Return the LAMMPS variables the force field of a production needs.

    Parameters
    ----------
    production : Production
        One production of a set (:func:`productions`).
    ktheta : float, optional
        Bending stiffness, epsilon. Default: ``kappa`` of the replica's
        seeds.json.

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
        If polyequil has no folder with a forcefield.in for the model,
        ``ktheta`` is not given and seeds.json holds no ``kappa``, or the
        path of tables/ contains white space: LAMMPS splits ``${tables}``
        there (models/hsu_kremer/forcefield.in), and a run made in another
        directory cannot name the tables by a relative path.

    Examples
    --------
    >>> import json, tempfile
    >>> from polyequil.melts.runset import forcefield_variables, productions
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     replica = Path(tmp) / "rep000"
    ...     replica.mkdir()
    ...     _ = (replica / "final.restart").write_bytes(b"")
    ...     _ = (replica / "seeds.json").write_text(json.dumps({"kappa": 1.5}))
    ...     variables = forcefield_variables(productions(Path(tmp))[0])
    >>> variables["ktheta"], Path(str(variables["model"])).name
    (1.5, 'kg')
    """
    folder = MODELS / production.model
    if not (folder / FORCEFIELD).is_file():
        raise ValidationError(
            f"{production.replica}: no force field for the model "
            f"{production.model!r} ({folder / FORCEFIELD} is missing)"
        )
    seeds = read_json(production.replica / "seeds.json") or {}
    if ktheta is None:
        try:
            ktheta = float(seeds["kappa"])
        except (KeyError, TypeError, ValueError):
            raise ValidationError(
                f"{production.replica}/seeds.json gives no kappa; pass --ktheta"
            ) from None
    variables: dict[str, object] = {"model": folder, "ktheta": float(ktheta)}
    if production.model == KG:
        return variables
    tables = production.replica.resolve() / TABLES
    if any(character.isspace() for character in str(tables)):
        raise ValidationError(
            f"the path of the model's tables contains a space, which LAMMPS "
            f"cannot take: {str(tables)!r}; move or link the set to a path "
            "without one"
        )
    return variables | {"tables": tables} | model_variables(seeds)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _replicas(set_dir: Path) -> list[tuple[int, Path, dict[str, Any]]]:
    """Return (number, directory, seeds.json) of every replica, by number.

    A seeds.json that is missing or unreadable counts as an empty record.
    """
    found = []
    for path in set_dir.glob("rep[0-9]*"):
        match = re.fullmatch(r"rep(\d+)", path.name)
        if match is not None and path.is_dir():
            seeds = read_json(path / "seeds.json") or {}
            found.append((int(match.group(1)), path, seeds))
    return sorted(found, key=lambda entry: entry[0])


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

    Each record is checked to hold an integer ``index`` and real numbers
    ``t_stop`` and ``timestep``.
    """
    path = replica / "seeds.json"
    stages = seeds.get("stages")
    if not isinstance(stages, dict) or not stages:
        raise ValidationError(f"{path}: no record of the stages of the history")
    for name, record in stages.items():
        keys = ("index", "t_stop", "timestep")
        numbers = [record.get(key) for key in keys] if isinstance(record, dict) else []
        real = len(numbers) == len(keys) and all(
            isinstance(value, int | float) and not isinstance(value, bool)
            for value in numbers
        )
        if not real or not isinstance(numbers[0], int):
            raise ValidationError(
                f"{path}: stage {name!r} lacks index, t_stop or timestep"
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


def _production(
    number: int, replica: Path, seeds: dict[str, Any], model: str, temperature: float
) -> Production:
    """Return a replica's production at one of the set's temperatures."""
    if model == KG:
        return Production(
            replica, number, replica, KG, KG_TEMPERATURE, KG_TIMESTEP, KG_DAMPING, None
        )
    name, record = next(
        (name, record)
        for name, record in _stages(replica, seeds)
        if record["t_stop"] == temperature
    )
    try:
        damping = float(seeds.get("damping_times", {}).get("thermostat", TDAMP))
        return Production(
            replica,
            number,
            replica / name,
            model,
            float(record["t_stop"]),
            float(record["timestep"]),
            damping,
            int(record["index"]),
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValidationError(f"{replica / 'seeds.json'}: {exc}") from exc
