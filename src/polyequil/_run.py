"""
Helpers shared by the commands that run LAMMPS.

The melt driver (polyequil.melts) and the response protocols
(polyequil.isothermal_compressibility, polyequil.orientational_susceptibility)
draw LAMMPS seeds, ask how many cores they may use, question a LAMMPS
executable, and read and write the JSON records of a run set. The response
protocols also share the seed of a response run (response_seed), and the
comparison of the kinetic temperature their runs logged with the
production's (temperature_offset, temperature_check, temperature_warning),
the LAMMPS command line of a run (lammps_command), the record of the options
a set's output directory was first made with (record_options), a lock
that keeps two invocations out of one output directory (output_lock), the
encoding of an infinite statistic in a strict record (finite_or_null), and
the refusal of a non-finite number in a JSON record read (check_finite). A
command's options are checked by another module through usage_errors. Every
console command takes -v/--verbose (add_verbose_argument) and configures the
package's logging from it (configure_logging): the library itself never
configures logging.
Each piece is defined here once; a command imports the ones it needs.

The four commands that run LAMMPS for a run set (polyequil-chi,
polyequil-kappa-t, polyequil-power-analysis, polyequil-artifacts) also share
how a run is started and judged: the LAMMPS program made absolute
(absolute_command), the run started in its directory with its exit status
recorded (run_lammps), the threads that run them (map_runs), one rule for
a finished run (finished_run), the comparison of a finished run's record
with the plan (reuse_mismatch), the replacement of a converted file through
a temporary one (replace_atomically), and the stop of every running LAMMPS
on SIGTERM, SIGINT, SIGHUP or SIGQUIT (stop_on_sigterm). The melt driver
shares that stop with its own handler: its child processes start in
sessions of their own (start_run, wait_run), its handler passes the signal
on (stop_runs), and its threads run through map_runs (D-346).

POSIX only: the lock needs fcntl, and the stop process groups (each run is
started in its own session and stopped with os.killpg). On another platform
the import of this module fails; there is no fallback.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import contextlib
import fcntl
import hashlib
import io
import json
import logging
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any, TextIO, TypeVar

# ----- third party -----
import numpy as np

# ----- local -----
from polyequil._validation import is_int
from polyequil.conventions import RESPONSE_TEMPERATURE_TOLERANCE
from polyequil.errors import FormatError, ValidationError
from polyequil.execution import _wait_done as wait_done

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
LOCK = ".lock"  # in an output directory: the file output_lock holds
LOG = "log.lammps"  # a run's log, in its directory
LOG_TAIL = 500  # bytes at the end of a log that hold LAMMPS's closing line
CLOSING_LINE = b"Total wall time"  # LAMMPS's last line, written at a normal exit
EXIT_STATUS = "exit_status"  # in a run's record: None while LAMMPS runs
STATUS = "status.json"  # the record of a run whose command keeps no other
# The package logger level at each -v count: none, -v, -vv (and more).
VERBOSITY_LEVELS = (logging.WARNING, logging.INFO, logging.DEBUG)
LOGGING_HANDLER = "polyequil-command"  # the handler configure_logging installs
LOGGING_FORMAT = "%(levelname)s %(name)s: %(message)s"
_LOG = logging.getLogger(__name__)
_Item = TypeVar("_Item")
_Done = TypeVar("_Done")
# The signals stop_on_sigterm stops the runs on: SLURM's warning, and Ctrl-C,
# a closed terminal and Ctrl-\, which no longer reach a run in its own
# session (D-245).
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT)
STOP_GRACE = 10.0  # s from the stop signal to SIGKILL of a run's group
KILL_WAIT = 5.0  # s for a killed group to be gone before it is reported
GROUP_POLL = 0.02  # s between two looks at whether a stopped group is gone

# ============================================================
# PROCESS STATE
# ============================================================


class _Children:
    """The LAMMPS processes run_lammps started, and whether a stop signal came."""

    def __init__(self) -> None:
        self.guard = threading.RLock()  # the handler may run while it is held
        self.running: set[subprocess.Popen[bytes]] = set()
        self.stopping = False
        self.grace = STOP_GRACE
        # The runs running at the first stop signal; None until it comes.
        self.stopped: list[subprocess.Popen[bytes]] | None = None
        self.reaped = False  # whether the stopped runs' groups were seen gone


_CHILDREN = _Children()


def _on_stop(signum: int, _frame: object) -> None:
    """Pass the signal to every run's process group, start none, exit 128 + signum.

    The first signal records the runs then running, and a later one goes to
    the same groups (:func:`stop_runs`). The handler starts no thread
    (D-349): the main thread waits for the groups to be gone, and kills the
    rest, in :func:`map_runs` and :func:`stop_on_sigterm` (_reap_stopped).
    The warning is logged from the handler: a write to stderr it interrupts
    may be interleaved, and the exit still happens (:func:`stop_message`).
    """
    if not stop_runs(signum):
        return
    stop_message(
        lambda: _LOG.warning(
            "stopping on signal %d: it was passed to the running LAMMPS runs",
            signum,
        )
    )
    raise SystemExit(128 + signum)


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
        if not is_int(number, numpy=False) or number < 0:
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


def file_sha256(path: Path) -> str:
    """Return the SHA-256 of a file's bytes, as lower-case hex.

    The one place a run's input file (a parent's final.restart) is hashed,
    so the stage that records it and the analysis that checks it agree.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from polyequil._run import file_sha256
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = Path(tmp) / "a"
    ...     _ = path.write_bytes(b"abc")
    ...     file_sha256(path)[:16]
    'ba7816bf8f01cfea'
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: dict[str, Any], *, strict: bool = False) -> None:
    """Write data to path as JSON, replacing the file in one step.

    Parameters
    ----------
    path : Path
        File to write.
    data : dict[str, Any]
        JSON-serialisable content.
    strict : bool, optional
        Refuse a non-finite number, so that the file is strict JSON (D-070).
        Off by default, where a NaN or infinity is written as the token
        ``NaN``, ``Infinity`` or ``-Infinity``, which Python reads back but
        strict readers (jq, JavaScript) refuse. A record meant for other
        readers (the manifest of polyequil-artifacts, chi.json, kappa_T.json)
        encodes a non-finite value as null with a status
        (:func:`finite_or_null`) and is written strict.

    Raises
    ------
    ValidationError
        If ``strict`` and a number is not finite; nothing is written.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     write_json(Path(tmp) / "seeds.json", {"n_chains": 4})
    ...     sorted(path.name for path in Path(tmp).iterdir())
    ['seeds.json']
    """
    try:
        text = json.dumps(data, indent=2, allow_nan=not strict)
    except ValueError as exc:
        raise ValidationError(f"{path}: a number is not finite ({exc})") from None
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text + "\n")
    os.replace(temporary, path)


def finite_or_null(value: float, reason: str) -> tuple[float | None, str | None]:
    """Return a statistic as a JSON value and its status, for a strict record.

    A record written with ``write_json(..., strict=True)`` cannot hold an
    infinity, so a statistic that is infinite by construction (a difference
    over a standard error that is exactly zero) is written as null, with a
    status beside it that keeps its sign and says why (D-084).

    Parameters
    ----------
    value : float
        The statistic; finite or infinite, never NaN.
    reason : str
        Why the statistic can be infinite, e.g. ``"zero standard error"``.

    Returns
    -------
    tuple[float | None, str | None]
        ``(value, None)`` for a finite value; ``(None, "+inf: <reason>")`` or
        ``(None, "-inf: <reason>")`` for an infinite one.

    Raises
    ------
    ValidationError
        If ``value`` is NaN, which no record encodes.

    Examples
    --------
    >>> finite_or_null(2.5, "zero standard error")
    (2.5, None)
    >>> finite_or_null(-math.inf, "zero standard error")
    (None, '-inf: zero standard error')
    """
    if math.isnan(value):
        raise ValidationError(f"a statistic is nan, which no record encodes ({reason})")
    if math.isinf(value):
        return None, f"{value:+}: {reason}"
    return float(value), None


def check_finite(document: Any, where: str) -> None:
    """Raise if a number of parsed JSON is not finite, naming the document.

    Python's JSON reader accepts NaN and Infinity, which no strict record
    holds (D-070); the message names ``where`` (e.g. the file) and the path
    of the first such number in it (D-166).

    Parameters
    ----------
    document : Any
        Parsed JSON.
    where : str
        What the document is, for the message, e.g. ``"the manifest"``.

    Raises
    ------
    ValidationError
        If a float in ``document`` is NaN or infinite.

    Examples
    --------
    >>> check_finite({"a": [1.0, 2.0]}, "x.json")
    >>> check_finite({"a": [1.0, math.nan]}, "x.json")
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: x.json holds nan at /a/1; every number ...
    """
    found = non_finite(document)
    if found is not None:
        raise ValidationError(
            f"{where} holds {found}; every number must be finite (a non-finite "
            "value is null with a status)"
        )


def non_finite(document: Any) -> str | None:
    """Return the first non-finite float of parsed JSON and its path, or None."""
    stack: list[tuple[str, Any]] = [("", document)]
    while stack:  # bounded: each node of the parsed JSON is visited once
        where, node = stack.pop()
        if isinstance(node, Mapping):
            stack.extend((f"{where}/{key}", value) for key, value in node.items())
        elif isinstance(node, list | tuple):
            stack.extend((f"{where}/{k}", value) for k, value in enumerate(node))
        elif isinstance(node, float) and not math.isfinite(node):
            return f"{node} at {where}"
    return None


def from_finite_or_null(value: float | None, status: str | None) -> float:
    """Return the statistic a pair written by :func:`finite_or_null` stands for.

    Parameters
    ----------
    value : float | None
        The recorded value: a number, or null for an infinity.
    status : str | None
        The recorded status: null for a number, ``"+inf: ..."`` or
        ``"-inf: ..."`` for an infinity.

    Returns
    -------
    float
        ``value``, or the signed infinity the status names.

    Raises
    ------
    FormatError
        If the pair is not one :func:`finite_or_null` writes (a null without
        a signed status, or a number with a status).

    Examples
    --------
    >>> from_finite_or_null(2.5, None)
    2.5
    >>> from_finite_or_null(None, "-inf: zero standard error")
    -inf
    """
    if value is not None and status is None:
        return float(value)
    sign = status.split(":", 1)[0] if value is None and status else ""
    if sign not in ("+inf", "-inf"):
        raise FormatError(
            f"not a recorded statistic: value {value!r} with status {status!r}"
        )
    return float(sign)


def lammps_command(
    lammps: str, script: Path, variables: Mapping[str, object]
) -> list[str]:
    """Return the command line that runs a LAMMPS input with its variables.

    Parameters
    ----------
    lammps : str
        The LAMMPS command (--lammps), split as a shell would; it may include
        a launcher, e.g. ``mpirun -np 4 lmp``.
    script : Path
        The input file.
    variables : Mapping[str, object]
        Passed as ``-var NAME VALUE``, in order, each value as ``str``.

    Returns
    -------
    list[str]
        The command; the run writes log.lammps in its working directory and
        nothing to the screen.

    Raises
    ------
    ValidationError
        If ``lammps`` names no command.

    Examples
    --------
    >>> lammps_command("lmp", Path("relax.in"), {"dt": 0.01})[-3:]
    ['-var', 'dt', '0.01']
    """
    words = shlex.split(lammps)
    if not words:
        raise ValidationError(f"the LAMMPS command is empty: {lammps!r}")
    command = [*words, "-in", str(script), "-nocite", "-screen", "none"]
    command += ["-log", LOG]
    for name, value in variables.items():
        command += ["-var", name, str(value)]
    return command


def absolute_command(lammps: str) -> str:
    """Return a LAMMPS command whose programs given by a path are absolute.

    Every run starts in its own directory, so a relative program such as
    ``./lmp`` would not be found there (D-107), nor would one a launcher
    starts, as in ``mpirun -np 4 ./lmp`` (D-246). Each word with a
    directory part that names an executable is made absolute, without
    following symlinks, so that a link such as a venv's python keeps its
    own path (D-244). A bare name is left to PATH, as a shell would.

    Parameters
    ----------
    lammps : str
        The LAMMPS command (--lammps), split as a shell would.

    Returns
    -------
    str
        The same command, with those words absolute.

    Raises
    ------
    ValidationError
        If the command cannot be split (an unbalanced quote), is empty, or
        its first program is not found.

    Examples
    --------
    >>> absolute_command("sh -c true")
    'sh -c true'
    """
    try:
        words = shlex.split(lammps)
    except ValueError as exc:
        raise ValidationError(f"--lammps {lammps!r} cannot be split: {exc}") from None
    if not words or shutil.which(words[0]) is None:
        raise ValidationError(f"LAMMPS not found: {lammps!r} (set --lammps)")
    for k, word in enumerate(words):
        found = shutil.which(word) if os.sep in word else None
        if found is not None:
            words[k] = os.path.abspath(found)
    return shlex.join(words)


def checked_lammps(ap: argparse.ArgumentParser, lammps: str) -> str:
    """Return absolute_command(lammps), or exit with the parser's usage error.

    What every command that runs LAMMPS does with its --lammps.
    """
    try:
        return absolute_command(lammps)
    except ValidationError as exc:
        ap.error(str(exc))


def finished_run(
    run: Path,
    record: str = STATUS,
    *,
    outputs: Sequence[str] = (),
    status_required: bool = False,
) -> bool:
    """Return whether LAMMPS finished a run: the one rule of the four commands.

    A run is finished when its log ends with LAMMPS's closing line (read
    from the last LOG_TAIL bytes, so a log that is not UTF-8 is judged, not
    raised on; D-241), every file of ``outputs`` is there and not empty, and
    its record holds exit status 0 (D-112, D-240). A record that says None
    (LAMMPS started and its end was not seen) or another status is not
    finished. A missing record, or a readable one without the key, belongs to
    a run made before the status was kept; it counts as finished unless
    ``status_required``. A record that exists but cannot be read as a JSON
    object, or whose status is not an integer (``false``, ``0.0``), is not
    finished, and is logged as a warning naming the file (D-243).

    Parameters
    ----------
    run : Path
        The run's directory.
    record : str, optional
        The JSON file in it that run_lammps writes the status to.
    outputs : Sequence[str], optional
        Files the run writes last, e.g. final.restart.
    status_required : bool, optional
        Refuse a run whose record holds no status.

    Returns
    -------
    bool
        Whether the run can be analysed.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     _ = (Path(tmp) / LOG).write_text("Total wall time: 0:00:01")
    ...     write_json(Path(tmp) / STATUS, {EXIT_STATUS: 3})
    ...     finished_run(Path(tmp))
    False
    """
    log = run / LOG
    if not log.is_file():
        return False
    for name in outputs:
        path = run / name
        if not path.is_file() or path.stat().st_size == 0:
            return False
    if not _status_zero(run / record, status_required):
        return False
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - LOG_TAIL))
        return CLOSING_LINE in stream.read()


def _status_zero(path: Path, required: bool) -> bool:
    """Return whether a run's record says exit status 0 (see finished_run)."""
    if not path.exists():
        return not required
    recorded = read_json(path)
    if recorded is None:
        _LOG.warning("%s cannot be read as a JSON object: the run is redone", path)
        return False
    if EXIT_STATUS not in recorded:
        return not required
    status = recorded[EXIT_STATUS]
    if status is not None and type(status) is not int:
        _LOG.warning("%s: exit status %r is not an integer: the run is redone",
                     path, status)  # fmt: skip
        return False
    return status == 0


def run_lammps(run: Path, command: list[str], record: str = STATUS) -> int | None:
    """Run one LAMMPS command in a run's directory; record its exit status.

    The record (made if missing; its other keys are kept) says None from
    just before LAMMPS starts, and the exit status once it ended, so that a
    run whose end was not seen, its driver killed, is never finished. A
    failure to start, or an exit status other than 0, is logged as an error
    naming the run (shown on stderr by every command). LAMMPS is started in
    a session and process group of its own, so that :func:`stop_on_sigterm`
    can stop everything it starts, and once a stop signal has come nothing
    more is started (D-245).

    Parameters
    ----------
    run : Path
        The run's directory; made if missing.
    command : list[str]
        The LAMMPS command (lammps_command).
    record : str, optional
        The JSON file in ``run`` to record the status in.

    Returns
    -------
    int | None
        The exit status, or None if LAMMPS was not started.

    Examples
    --------
    >>> import sys, tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     status = run_lammps(Path(tmp), [sys.executable, "-c", "pass"])
    ...     status, read_json(Path(tmp) / STATUS)
    (0, {'exit_status': 0})
    """
    run.mkdir(parents=True, exist_ok=True)
    child: subprocess.Popen[bytes] | OSError | None
    # The guard, held across the record and the start, is an RLock: called
    # from the main thread, the handler could run inside it, and start_run
    # then starts nothing. The commands call this only from map_runs'
    # worker threads, where the handler waits for the guard.
    with _CHILDREN.guard:
        if _CHILDREN.stopping:
            return None
        write_json(run / record, (read_json(run / record) or {}) | {EXIT_STATUS: None})
        try:
            child = start_run(command, run)
        except OSError as exc:
            child = exc
    if isinstance(child, OSError):  # logged outside the guard the handler takes
        _LOG.error("%s: cannot start LAMMPS: %s", run, child)
        return None
    if child is None:  # a stop signal came inside the guard (main thread)
        return None
    status = wait_run(child)
    write_json(run / record, (read_json(run / record) or {}) | {EXIT_STATUS: status})
    if status != 0:
        _LOG.error("%s: LAMMPS exited with status %d", run, status)
    return status


def start_run(
    command: list[str], cwd: Path | None = None
) -> subprocess.Popen[bytes] | None:
    """Start a command in a session of its own, for the stop; None once stopping.

    The process (a LAMMPS run, or another child of a command) is listed for
    :func:`stop_runs` until :func:`wait_run` has seen it end. Its own
    session and process group let the stop reach every process it starts,
    and the check and the start are made under the guard a stop takes, so
    no process starts unseen after a stop signal (D-245, D-346). OSError
    from starting it propagates.
    """
    with _CHILDREN.guard:
        if _CHILDREN.stopping:
            return None
        child = subprocess.Popen(command, cwd=cwd, start_new_session=True)
        _CHILDREN.running.add(child)
    return child


def wait_run(child: subprocess.Popen[bytes]) -> int:
    """Wait for a process :func:`start_run` started to end; return its status."""
    try:
        return child.wait()
    finally:  # SystemExit from the handler, if this is the main thread
        with _CHILDREN.guard:
            _CHILDREN.running.discard(child)


def stop_runs(signum: int) -> bool:
    """Pass a stop signal to every run's process group; return whether it is the first.

    The first signal records the runs then running and keeps any other from
    starting; a later one goes to the same groups, a group whose leader has
    ended included. It takes only the guard, an RLock, so a signal handler
    may call it whatever the main thread holds (D-346).
    """
    with _CHILDREN.guard:
        _CHILDREN.stopping = True
        first = _CHILDREN.stopped is None
        if _CHILDREN.stopped is None:
            _CHILDREN.stopped = list(_CHILDREN.running)
        for child in _CHILDREN.stopped:
            _signal_group(child, signum)
    return first


def stop_message(say: Callable[[], object]) -> None:
    """Write a stop handler's message (``say``); drop it if the write fails.

    A handler runs in the main thread, also inside that thread's own write
    to stderr, whose buffer then refuses the handler's write with
    RuntimeError (a reentrant call; logging's error report raises it again,
    D-362). And stderr may be dead: a terminal that hung up (OSError, EIO:
    the usual case of SIGHUP), a pipe without a reader (BrokenPipeError) or a
    closed file (ValueError, D-363). An exception of these types from
    ``say`` is dropped with the message, so that only the stop reaches the
    main thread; ``say`` should do nothing but the write.
    """
    with contextlib.suppress(RuntimeError, OSError, ValueError):
        say()


def map_runs(
    work: Callable[[_Item], _Done], items: Sequence[_Item], jobs: int
) -> list[_Done]:
    """Apply ``work`` to every item, ``jobs`` at a time; return the results in order.

    The threads of a command's runs (each calls :func:`run_lammps`). Under
    :func:`stop_on_sigterm` the main thread handles a stop signal within
    a fraction of a second, whichever thread the kernel delivered it to
    (D-348); the items not started then are cancelled, the stopped runs'
    groups are waited for (and killed after the grace period) before the
    pool waits for its threads, and an exception from ``work`` propagates
    unchanged, as from ``Executor.map``. A stop signal whose handler
    returns (the melt driver's, D-346) cancels nothing: the main thread
    waits for the stopped runs' groups, and kills those alive after the
    grace period, while it waits for the results.

    Parameters
    ----------
    work : Callable
        Called once per item, in a worker thread.
    items : Sequence
        The items, in the order of the results.
    jobs : int
        The number of threads.

    Returns
    -------
    list
        ``work(item)`` for every item, in order.

    Examples
    --------
    >>> map_runs(abs, [-1, 2, -3], jobs=2)
    [1, 2, 3]
    """
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(work, item) for item in items]
        results: list[_Done] = []
        try:
            for future in futures:
                wait_done(future, _reap_stopped)  # a stop whose handler returned
                results.append(future.result())
            return results
        finally:  # nothing more starts once the main thread raised
            for future in futures:
                future.cancel()
            # The running items, as the pool's exit would wait for them, but
            # with the reap: a stop may come now, after an item raised, and a
            # handler that raises leaves the wait, never the reap (D-364).
            try:
                for future in futures:
                    wait_done(future, _reap_stopped)
            finally:
                _reap_stopped()  # before the pool waits for the runs' threads


@contextmanager
def stop_on_sigterm(
    grace: float = STOP_GRACE,
    *,
    handler: Callable[[int, FrameType | None], object] = _on_stop,
) -> Iterator[None]:
    """Stop the command on a stop signal, with the LAMMPS runs it started.

    SIGTERM is what SLURM sends before a time limit (``--signal``) and what
    the study's job scripts pass on (D-125). Inside the block a stop signal
    (:data:`STOP_SIGNALS`) is passed to the process group of every LAMMPS
    run :func:`run_lammps` started, keeps any other from starting, and
    raises SystemExit(128 + signal) in the main thread; the threads that ran
    LAMMPS record each run's exit status, so the next invocation runs them
    again. A group still alive ``grace`` seconds after the signal is killed
    (SIGKILL), and the block is left only once every group is gone, so that
    no process of a run outlives the command: a wrapper that does not
    ``exec`` LAMMPS, for one (D-245). ``mpirun`` passes the signal on to
    its ranks, which Open MPI puts in groups of their own; a process that
    moves itself to another process group is otherwise out of reach. The
    wait runs in the main thread, here and in :func:`map_runs`; the
    handler starts no thread (D-349). As the runs are in their own
    session, Ctrl-Z does not suspend them, and SIGKILL of the command,
    which no handler sees, leaves them running. A signal that
    was ignored before the block (SIGHUP under ``nohup``) stays ignored, and
    the handlers before the block are restored after it. Outside the main
    thread, where Python cannot handle signals, the block runs with none.
    POSIX only, as the module is.

    A command with a stop of its own (the melt driver, D-346) installs its
    ``handler`` instead. It must pass the signal on with :func:`stop_runs`
    and take no lock the main thread may hold; it may return rather than
    raise, and the threads then wind down: :func:`map_runs` and the end of
    the block wait for the stopped groups and kill them after ``grace``.

    Parameters
    ----------
    grace : float, optional
        Seconds from the stop signal to the SIGKILL of a group still alive.
    handler : Callable, optional
        The handler of the stop signals; by default one that raises
        SystemExit(128 + signal) after passing the signal on.

    Raises
    ------
    ValidationError
        If ``grace`` is not positive and finite.

    Examples
    --------
    >>> with stop_on_sigterm():
    ...     signal.getsignal(signal.SIGTERM) is _on_stop
    True
    """
    if not (math.isfinite(grace) and grace > 0):
        raise ValidationError(
            f"the grace period must be positive and finite, got {grace!r}"
        )
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    _reset_stop(grace)
    before = {s: signal.getsignal(s) for s in STOP_SIGNALS}
    handled = {s: h for s, h in before.items() if h not in (signal.SIG_IGN, None)}
    for number in handled:
        signal.signal(number, handler)
    try:
        yield
    finally:
        try:
            _reap_stopped()  # a later signal is passed on, and the wait goes on
        finally:
            for number, previous in handled.items():
                signal.signal(number, previous)
            _reap_stopped()  # a first signal that came during the one above
            _reset_stop(grace)


def reuse_mismatch(
    run: Path, expected: Mapping[str, object], record: str = "seeds.json"
) -> dict[str, Any]:
    """Return the fields of a finished run's record that differ from the plan.

    Parameters
    ----------
    run : Path
        The run's directory.
    expected : Mapping[str, object]
        What the record must hold for the run to be reused.
    record : str, optional
        The JSON file in ``run``; a missing or unreadable one differs in
        every field.

    Returns
    -------
    dict[str, Any]
        (recorded, expected) by field; empty if the run can be reused.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     write_json(Path(tmp) / "seeds.json", {"seed": 4, "dt": 0.01})
    ...     reuse_mismatch(Path(tmp), {"seed": 5, "dt": 0.01})
    {'seed': (4, 5)}
    """
    recorded = read_json(run / record) or {}
    return {
        key: (recorded.get(key), value)
        for key, value in expected.items()
        if recorded.get(key) != value
    }


def replace_atomically(target: Path, write: Callable[[Path], object]) -> None:
    """Make ``target`` by writing a temporary file beside it, then renaming it.

    ``write`` writes (and may check) the temporary file; whatever happens,
    no temporary file is left, and ``target`` appears only complete.

    Parameters
    ----------
    target : Path
        The file to make.
    write : Callable[[Path], object]
        Writes the file it is given; may raise.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     replace_atomically(Path(tmp) / "a.h5", lambda p: p.write_text("x"))
    ...     sorted(p.name for p in Path(tmp).iterdir())
    ['a.h5']
    """
    temporary = target.with_name(target.name + ".tmp")
    try:
        write(temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def record_options(
    path: Path,
    options: dict[str, Any],
    *,
    defaults: Mapping[str, Any] | None = None,
    normalise: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> None:
    """Write the options of an output directory's first invocation, or refuse others.

    Written before any run starts, so that the runs of an invocation that
    failed or was stopped are never reused under other options (D-016).

    Parameters
    ----------
    path : Path
        The record, options.json in the output directory (made if missing).
    options : dict[str, Any]
        The present invocation's options, JSON values.
    defaults : Mapping[str, Any], optional
        What a record made before an option existed stands for.
    normalise : Callable, optional
        Applied to the recorded options before they are compared, e.g. to
        round them as the present ones are; it may raise ValidationError.

    Raises
    ------
    ValidationError
        If the record exists and is not a readable JSON object, or it records
        other options (the message lists them, recorded and present).

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     record_options(Path(tmp) / "options.json", {"dt": 0.01})
    ...     record_options(Path(tmp) / "options.json", {"dt": 0.01})
    ...     try:
    ...         record_options(Path(tmp) / "options.json", {"dt": 0.02})
    ...     except ValidationError as exc:
    ...         print(str(exc).split("(recorded, now): ")[1])
    {'dt': (0.01, 0.02)}; use another --out
    """
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, options)
        return
    recorded = read_json(path)
    if recorded is None:
        raise ValidationError(
            f"{path} is not a readable JSON object; use another --out"
        )
    recorded = {**(defaults or {}), **recorded}
    if normalise is not None:
        recorded = normalise(recorded)
    changed = {
        k: (recorded.get(k), v) for k, v in options.items() if recorded.get(k) != v
    }
    if changed:
        raise ValidationError(
            f"{path} was made with other options (recorded, now): {changed}; "
            "use another --out"
        )


def add_verbose_argument(
    ap: argparse.ArgumentParser, *, default: int | str = 0
) -> None:
    """Give a command's parser -v/--verbose, counted into ``verbose``.

    A subcommand's parser takes ``default=argparse.SUPPRESS``, so that a -v
    given before the subcommand is kept when none follows it (the counts on
    the two sides are not added).
    """
    ap.add_argument(
        "-v", "--verbose", action="count", default=default,
        help="log progress to stderr: -v for INFO, -vv for DEBUG",
    )  # fmt: skip


def configure_logging(verbosity: int) -> None:
    """Show the package's log records on stderr at a command's verbosity.

    Only console commands call this; library code never configures logging.
    It sets the level of the ``polyequil`` logger and gives it one stderr
    handler, replacing the one an earlier call installed; the root logger is
    left alone. Records still propagate to the root (pytest's ``caplog``
    needs that), so an application that embeds a command and has configured
    the root logger itself sees each record twice.

    Parameters
    ----------
    verbosity : int
        The -v count: 0 shows WARNING and above, 1 INFO, 2 or more DEBUG.

    Raises
    ------
    ValidationError
        If ``verbosity`` is negative.

    Examples
    --------
    >>> import logging
    >>> configure_logging(1)
    >>> logging.getLogger("polyequil").level == logging.INFO
    True
    >>> configure_logging(0)
    """
    if verbosity < 0:
        raise ValidationError(f"verbosity {verbosity} is negative")
    logger = logging.getLogger("polyequil")
    for old in [h for h in logger.handlers if h.get_name() == LOGGING_HANDLER]:
        logger.removeHandler(old)
    handler = _StderrHandler()
    handler.set_name(LOGGING_HANDLER)
    handler.setFormatter(logging.Formatter(LOGGING_FORMAT))
    logger.addHandler(handler)
    logger.setLevel(VERBOSITY_LEVELS[min(verbosity, len(VERBOSITY_LEVELS) - 1)])


@contextmanager
def usage_errors(where: str) -> Iterator[None]:
    """Turn a command's usage error inside the block into a ValidationError.

    For code that checks another command's options with its parser: the
    parser's message is kept and its usage text, printed to stderr, is not.

    Parameters
    ----------
    where : str
        What the message is prefixed with: the command or the study cell.

    Raises
    ------
    ValidationError
        If the block exits with SystemExit (the parser's usage error); the
        message is ``where: `` and the last line the parser printed.

    Examples
    --------
    >>> import argparse
    >>> ap = argparse.ArgumentParser(prog="cmd")
    >>> _ = ap.add_argument("--n", type=int)
    >>> try:
    ...     with usage_errors("cell 1"):
    ...         ap.parse_args(["--n", "x"])
    ... except ValidationError as error:
    ...     print(error)
    cell 1: cmd: error: argument --n: invalid int value: 'x'
    """
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            yield
    except SystemExit:
        lines = stderr.getvalue().strip().splitlines() or ["usage error"]
        raise ValidationError(f"{where}: {lines[-1]}") from None


@contextmanager
def output_lock(out: Path) -> Iterator[None]:
    """Hold an output directory for one invocation; refuse a second one.

    The lock is an advisory lock (``fcntl.flock``) on ``out/.lock``, which
    the operating system releases when the process ends, however it ends:
    a killed invocation leaves no stale lock. It is only as good as the
    filesystem's flock: on a network filesystem that does not share flock
    between hosts, two invocations on different hosts are not kept apart,
    and one that does not support it (ENOLCK, ENOSYS) is refused.

    Parameters
    ----------
    out : Path
        The output directory; made if missing.

    Raises
    ------
    ValidationError
        If another process holds the directory, or the filesystem refuses the
        lock or the lock file (D-075).

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     with output_lock(Path(tmp) / "out"):
    ...         (Path(tmp) / "out").is_dir()
    True
    """
    try:
        out.mkdir(parents=True, exist_ok=True)
        handle = (out / LOCK).open("a")
    except OSError as exc:
        raise ValidationError(f"cannot lock {out}: {exc}") from None
    with handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValidationError(
                f"{out} is in use by another invocation; wait for it to end"
            ) from None
        except OSError as exc:  # e.g. ENOLCK on NFS, ENOSYS on Lustre
            raise ValidationError(f"cannot lock {out}: {exc}") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


# ============================================================
# PRIVATE HELPERS
# ============================================================


# ----- the stop of a run's process group (D-245) -----


def _signal_group(child: subprocess.Popen[bytes], signum: int) -> None:
    """Send a signal to the process group of a run; a group gone is skipped.

    PermissionError (EPERM): on macOS a group of zombies only, which is as
    good as gone; in principle also a group with a member of another user
    (setuid), which would be taken as gone while it lives.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(child.pid, signum)


def _group_alive(child: subprocess.Popen[bytes]) -> bool:
    """Whether any process of a run's group exists (the leader reaped first).

    The thread that waits for the leader reaps it; poll() reaps it here if
    no one does. A group id is not reused while one process of the group
    lives, so the check and a SIGKILL right after it reach this run only.
    """
    child.poll()
    try:
        os.killpg(child.pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # macOS: zombies only; see _signal_group
        return False
    return True


def _wait_gone(
    children: list[subprocess.Popen[bytes]], seconds: float
) -> list[subprocess.Popen[bytes]]:
    """Wait up to ``seconds`` for the runs' groups to be gone; return the rest."""
    left = [c for c in children if _group_alive(c)]
    for _ in range(math.ceil(seconds / GROUP_POLL)):
        if not left:
            break
        time.sleep(GROUP_POLL)
        left = [c for c in left if _group_alive(c)]
    return left


def _reset_stop(grace: float) -> None:
    """Forget a stop: no signal has come, and the grace period is ``grace``."""
    with _CHILDREN.guard:
        _CHILDREN.stopping, _CHILDREN.stopped = False, None
        _CHILDREN.reaped, _CHILDREN.grace = False, grace


def _reap_stopped() -> None:
    """Wait for the groups of the runs a stop signal stopped (once per stop)."""
    with _CHILDREN.guard:
        children, grace = _CHILDREN.stopped, _CHILDREN.grace
        if children is None or _CHILDREN.reaped:
            return
    _reap(children, grace)
    with _CHILDREN.guard:
        _CHILDREN.reaped = True


def _reap(children: list[subprocess.Popen[bytes]], grace: float) -> None:
    """Kill the groups still alive after the grace period, and see them gone.

    Runs in the main thread, where a later stop signal is passed on (a
    sleep it interrupts goes on), so the wait is bounded by grace +
    KILL_WAIT.
    """
    left = _wait_gone(children, grace)
    if left:
        _LOG.warning(
            "killing %d LAMMPS run(s) still running %g s after the stop signal",
            len(left),
            grace,
        )
    for child in left:
        _signal_group(child, signal.SIGKILL)
    for child in _wait_gone(left, KILL_WAIT):
        _LOG.error(
            "process group %d of a LAMMPS run is still alive after SIGKILL", child.pid
        )


class _StderrHandler(logging.StreamHandler[TextIO]):
    """A stream handler that writes to ``sys.stderr`` as it is at each record.

    A command run in-process (tests, doctests) may have stderr replaced after
    logging was configured; the records follow it.
    """

    def emit(self, record: logging.LogRecord) -> None:
        """Write the record to the present sys.stderr."""
        self.stream = sys.stderr
        super().emit(record)
