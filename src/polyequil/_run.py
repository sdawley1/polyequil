"""
Helpers shared by the commands that run LAMMPS.

The melt driver (polyequil.melts) and the response protocols
(polyequil.isothermal_compressibility, polyequil.orientational_susceptibility)
draw LAMMPS seeds, ask how many cores they may use, question a LAMMPS
executable, and read and write the JSON records of a run set. Each piece is
defined here once; a command imports the ones it needs.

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
from pathlib import Path
from typing import Any

# ----- local -----
from polyequil.errors import ValidationError

# ============================================================
# CONSTANTS
# ============================================================

MAX_SEED = 900_000_000  # LAMMPS seeds are positive and at most this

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
