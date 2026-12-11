"""
Helpers shared by the commands that run LAMMPS.

The melt driver (polyequil.melts) and the response protocols
(polyequil.isothermal_compressibility, polyequil.orientational_susceptibility)
draw LAMMPS seeds, ask how many cores they may use, question a LAMMPS
executable, and read and write the JSON records of a run set. The response
protocols also share the seed of a response run (response_seed), and the
comparison of the kinetic temperature their runs logged with the
production's (temperature_offset, temperature_check, temperature_warning).
Each piece is defined here once; a command imports the ones it needs.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import json
import math
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np

# ----- local -----
from polyequil.conventions import RESPONSE_TEMPERATURE_TOLERANCE
from polyequil.errors import ValidationError

# ============================================================
# CONSTANTS
# ============================================================

MAX_SEED = 900_000_000  # LAMMPS seeds are positive and at most this
# How response_seed ends a spawn key and makes a seed of it: the end of the
# seed scheme each response command records.
SEED_STAGE = (
    ", with the index of the stage in the thermal history appended for a model "
    "with a switch-on; first uint32 mod MAX_SEED, plus 1"
)

# ============================================================
# PUBLIC API
# ============================================================


def default_jobs() -> int:
    """Return the cores this process may use (macOS: the performance cores)."""
    if hasattr(os, "sched_getaffinity"):  # Linux: respects the scheduler's allocation
        return len(os.sched_getaffinity(0))
    for name in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
        try:
            out = subprocess.run(
                ["sysctl", "-n", name], capture_output=True, text=True, check=True
            )
            return int(out.stdout)
        except (OSError, subprocess.CalledProcessError, ValueError):
            continue
    return os.cpu_count() or 1


def lammps_info(command: list[str]) -> tuple[str, set[str]]:
    """Return the version line and the words LAMMPS prints with -h.

    The words include the installed packages and the style names. Both are
    empty if the command does not answer like LAMMPS.
    """
    try:
        done = subprocess.run(
            [*command, "-h"], capture_output=True, text=True, check=False, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired):
        return "", set()
    lines = done.stdout.split("\n")
    version = next((ln.strip() for ln in lines if "Simulator" in ln), "")
    if "Installed packages:" not in lines:
        return version, set()
    return version, set(done.stdout.split())


def response_seed(root_seed: int, key: Sequence[int], stage: int | None = None) -> int:
    """Return the Langevin seed of one response run.

    Parameters
    ----------
    root_seed : int
        Root of the seeds (--root-seed), at least 0.
    key : Sequence[int]
        What tells the run from the others of its command (replica number,
        frame, strain or field index), each at least 0; not empty.
    stage : int, optional
        Index of the production's stage in the thermal history, appended to
        the key for a model with a switch-on; None (default) for
        Kremer-Grest, whose keys are therefore unchanged.

    Returns
    -------
    int
        First uint32 of ``numpy.random.SeedSequence(root_seed,
        spawn_key=key)``, mod MAX_SEED, plus 1: in [1, MAX_SEED], as LAMMPS
        takes it.

    Raises
    ------
    ValidationError
        If the key is empty or a number is not an integer of at least 0.

    Examples
    --------
    >>> response_seed(1, (2, 500, 3))
    347471017
    >>> response_seed(1, (2, 500, 3), stage=0) != response_seed(1, (2, 500, 3))
    True
    """
    whole = (*key,) if stage is None else (*key, stage)
    for number in (root_seed, *whole):
        if not isinstance(number, int) or isinstance(number, bool) or number < 0:
            raise ValidationError(
                f"a seed needs integers of at least 0, got {number!r} (root "
                f"{root_seed!r}, key {whole!r})"
            )
    if not whole:
        raise ValidationError("a seed needs a key that is not empty")
    state = np.random.SeedSequence(root_seed, spawn_key=whole).generate_state(1)
    return int(state[0]) % MAX_SEED + 1


def temperature_offset(logged: float, target: float) -> float:
    """Return how far a logged temperature is from the thermostat's, relatively.

    Parameters
    ----------
    logged : float
        Mean kinetic temperature of a run, epsilon / k_B.
    target : float
        Temperature the thermostat was set to, positive.

    Returns
    -------
    float
        ``(logged - target) / target``: what the response commands compare
        with ``conventions.RESPONSE_TEMPERATURE_TOLERANCE``.

    Raises
    ------
    ValidationError
        If ``logged`` is not finite or ``target`` is not positive and finite.

    Examples
    --------
    >>> round(temperature_offset(0.505, 0.5), 12)
    0.01
    """
    if not math.isfinite(logged):
        raise ValidationError(f"the logged temperature must be finite, got {logged}")
    if not (math.isfinite(target) and target > 0.0):
        raise ValidationError(
            f"the thermostat's temperature must be positive and finite, got {target}"
        )
    return (logged - target) / target


def temperature_check(logged: Sequence[float], production: float) -> dict[str, Any]:
    """Return the runs' mean kinetic temperatures against the production's.

    Parameters
    ----------
    logged : Sequence[float]
        Mean kinetic temperature of every response run of a set, at least
        one, epsilon / k_B.
    production : float
        Temperature of the production's thermostat, positive.

    Returns
    -------
    dict[str, Any]
        ``mean``, ``min`` and ``max`` of ``logged``; ``production``;
        ``offset``, the :func:`temperature_offset` of the mean;
        ``tolerance`` (``conventions.RESPONSE_TEMPERATURE_TOLERANCE``) and
        ``within_tolerance``, whether ``abs(offset)`` is at most that. This
        is the record both response commands write; an offset beyond the
        tolerance is reported (:func:`temperature_warning`) and no value is
        changed for it.

    Raises
    ------
    ValidationError
        If no temperature is given, one is not finite, or ``production`` is
        not positive and finite.

    Examples
    --------
    >>> check = temperature_check([0.495, 0.505, 0.515], 0.5)
    >>> round(check["offset"], 12), check["within_tolerance"]
    (0.01, True)
    """
    if len(logged) == 0:
        raise ValidationError("need the logged temperature of at least one run")
    mean = float(np.mean(logged))
    offset = temperature_offset(mean, production)
    return {
        "mean": mean,
        "min": float(np.min(logged)),
        "max": float(np.max(logged)),
        "production": production,
        "offset": offset,
        "tolerance": RESPONSE_TEMPERATURE_TOLERANCE,
        "within_tolerance": abs(offset) <= RESPONSE_TEMPERATURE_TOLERANCE,
    }


def temperature_warning(check: dict[str, Any]) -> str:
    """Return the warning for a :func:`temperature_check` beyond the tolerance.

    Empty if the mean is within the tolerance.

    Examples
    --------
    >>> warning = temperature_warning(temperature_check([0.525], 0.5))
    >>> warning.split(" is ")[1]
    "+5.0% off the production's, T = 0.5 (tolerance 2%)"
    """
    if check["within_tolerance"]:
        return ""
    return (
        "WARNING: the mean kinetic temperature of the runs is "
        f"{check['offset']:+.1%} off the production's, T = {check['production']:g} "
        f"(tolerance {check['tolerance']:.0%})"
    )


def read_json(path: Path) -> dict[str, Any] | None:
    """Return the JSON object in path, or None if it is missing or unreadable."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write data to path as JSON, replacing the file in one step.

    Parameters
    ----------
    path : Path
        File to write.
    data : dict[str, Any]
        JSON-serialisable content.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     write_json(Path(tmp) / "seeds.json", {"n_chains": 4})
    ...     sorted(path.name for path in Path(tmp).iterdir())
    ['seeds.json']
    """
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temporary, path)
