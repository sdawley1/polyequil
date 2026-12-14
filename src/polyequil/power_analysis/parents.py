"""
Chain-scale decorrelation from the parent productions of a power-analysis set.

R_g^2, the MSID at N - 1, the order q_aa and the centred S_Q(0) decorrelate
over times that grow with N, far beyond what the 500 tau dense continuation
of polyequil-power-analysis can resolve. The productions it continued can,
if they are long enough: the length rule of
:func:`~polyequil.observables.autocorrelation_time` needs an equilibrated
window of about 20 (tau_int + 2 s.e.), and in practice about 33 tau_int. At
N = 50 the Rouse time is about 1700 tau (k_theta = 0) and 3500 tau
(k_theta = 1.5), tau_int of R_g^2 about 800 and 1650 tau, so the 20000 tau
productions of the current sets leave R_g^2 and the MSID ``too_short``
(D-165, partially fixed): they need about 33000 and 65000 tau. A tau_int
that passes the rule just barely tends to be low (the runs that pass are
those that underestimate), so the window is not to be moved to obtain
``resolved``. This module opens the productions for ``polyequil-power-analyse
--parents-from DIR --parent-window T_EQ T1``
(``conventions.POWER_ANALYSIS_PARENTS``).

Matching. DIR is the run set (or a copy of it) whose productions the
manifest's continuations branched from. Every parent the manifest lists must
have a finished production in DIR at the manifest's temperature
(``polyequil.melts.runset``) whose seeds.json records the parent's root_seed,
whose final.restart has the SHA-256 the manifest recorded (the state the
continuation started from), whose timestep is the manifest's and whose
final.data holds the continuations' chains (the same N and chain count).
Anything else is another set, or a production redone, and is refused.

Frames. A production dumps on a two-rate grid (stages/production.in: every
5 tau to 100 tau, then every 100 tau), and :func:`~polyequil.observables.
autocorrelation_time` needs a uniform one. The window [t_eq, t1] is a
per-set choice (t_eq, the equilibration time, is never assumed) and its
frames must be uniformly spaced (:func:`parent_window_times`): a window that
holds frames of both rates is refused, naming where the uniform part
starts, never subsampled.

Conversion. The text dumps (traj.lammpstrj) are converted with
:func:`~polyequil.io.lammps.convert_lammps` into a scratch directory the
caller owns, never into the set. polyequil-power-analyse makes it with
:mod:`tempfile`, so it is under ``$TMPDIR`` (``/tmp`` if unset) and needs
about 0.4 times the dumps' size while it runs (0.76 GB for 16 productions
of 5000 beads and 220 frames); a SIGTERM removes it (D-252).

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil._run import file_sha256, read_json
from polyequil._validation import is_real
from polyequil.conventions import POWER_ANALYSIS_PARENTS
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.io.lammps import convert_lammps, read_data
from polyequil.melts import runset
from polyequil.topology import ChainTopology
from polyequil.trajectory import TIME_TOLERANCE_IN_STEPS, Trajectory

# ============================================================
# CONSTANTS
# ============================================================

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Parents:
    """The parent productions of a set, opened over their equilibrated window.

    Parameters
    ----------
    ensemble : TrajectoryEnsemble
        One converted production per parent, in the manifest's order.
    times : FloatArray
        The window's frame times, tau, uniformly spaced and shared by all.
    spacing : float
        Time between those frames, tau.
    record : dict[str, Any]
        What power.json records of them (strict JSON values).

    Examples
    --------
    :func:`open_parents` makes one from a set; by hand, from two replicas of
    a dimer with frames every 100 tau:

    >>> import tempfile
    >>> from pathlib import Path
    >>> import numpy as np
    >>> from polyequil import Box, ChainConfiguration, TrajectoryEnsemble
    >>> from polyequil.io.hdf5 import TrajectoryWriter
    >>> from polyequil.power_analysis.parents import Parents
    >>> from polyequil.topology import linear_chains
    >>> chain, box = linear_chains([2]), Box(np.zeros(3), np.full(3, 10.0))
    >>> images = np.zeros((2, 3), dtype=np.int32)
    >>> folder = tempfile.TemporaryDirectory()
    >>> paths = [Path(folder.name) / f"rep{r}.h5" for r in (0, 1)]
    >>> for r, path in enumerate(paths):
    ...     with TrajectoryWriter(path, chain, {"dt": 1.0, "root_seed": r}) as w:
    ...         for k in range(3):
    ...             x = np.array([[1.0, 1.0, 1.0], [2.0 + 0.1 * (r + k), 1.0, 1.0]])
    ...             step, time = 100 * k, 100.0 * k
    ...             w.append(ChainConfiguration(box, x, images, chain, step, time))
    >>> times = np.array([100.0, 200.0])
    >>> opened = Parents(TrajectoryEnsemble(paths), times, 100.0, {"t_eq": 100.0})
    >>> len(opened.ensemble), opened.spacing, opened.times.tolist()
    (2, 100.0, [100.0, 200.0])
    >>> folder.cleanup()
    """

    ensemble: TrajectoryEnsemble
    times: FloatArray
    spacing: float
    record: dict[str, Any]


# ============================================================
# PUBLIC API
# ============================================================


def check_parent_window(window: object) -> tuple[float, float]:
    """Return the parent window (t_eq, t1) once valid: finite, 0 <= t_eq < t1.

    Parameters
    ----------
    window : object
        (t_eq, t1), tau: the time from which the set is known to be
        equilibrated, and the window's end; a sequence or a 1-d array of two
        real numbers (not bools, strings or bytes, D-253).

    Returns
    -------
    tuple[float, float]
        (t_eq, t1) as floats.

    Raises
    ------
    ValidationError
        If ``window`` is not two real numbers (not bools) with 0 <= t_eq <
        t1, both finite.

    Examples
    --------
    >>> from polyequil.power_analysis.parents import check_parent_window
    >>> check_parent_window((4000, 20000))
    (4000.0, 20000.0)
    """
    if isinstance(window, np.ndarray):
        window = window.tolist()  # one dimension: numbers; more: refused below
    text = isinstance(window, str | bytes | bytearray)
    values = tuple(window) if isinstance(window, Sequence) and not text else ()
    if len(values) != 2 or not all(is_real(v) for v in values):
        raise ValidationError(
            f"parent_window must be (t_eq, t1), two numbers, got {window!r}"
        )
    try:
        t_eq, end = float(values[0]), float(values[1])
    except OverflowError:  # D-366: an int beyond the float range is not finite
        t_eq = end = math.inf
    if not (math.isfinite(t_eq) and math.isfinite(end) and 0.0 <= t_eq < end):
        raise ValidationError(
            f"the parent window needs finite 0 <= t_eq < t1, got t_eq = {t_eq!r}, "
            f"t1 = {end!r}"
        )
    return t_eq, end


def parent_window_times(
    times: ArrayLike, t_eq: float, end: float, *, tolerance: float
) -> FloatArray:
    """Return a production's frame times in [t_eq, end], refused unless uniform.

    Parameters
    ----------
    times : ArrayLike
        The production's frame times, tau, increasing and finite.
    t_eq, end : float
        The window, tau: 0 <= t_eq < end, both finite. t_eq is the time from
        which the set is known to be equilibrated.
    tolerance : float
        A frame within this of an end is inside, and spacings that differ by
        no more than twice this are equal (tau; > 0).

    Returns
    -------
    FloatArray
        The times of the window's frames, at least 2, equally spaced.

    Raises
    ------
    ValidationError
        If the times are not increasing and finite, the window is out of
        range, ends after the last frame, holds fewer than 2 frames, or
        holds frames that are not equally spaced (two rates, or a missing
        frame): the message names the time from which the grid is uniform
        up to ``end``.

    Examples
    --------
    The Kremer-Grest production's grid (every 5 tau to 100 tau, then every
    100 tau):

    >>> import numpy as np
    >>> from polyequil.power_analysis.parents import parent_window_times
    >>> grid = np.concatenate([5.0 * np.arange(20), 100.0 * np.arange(1, 201)])
    >>> found = parent_window_times(grid, 4000.0, 20000.0, tolerance=1e-6)
    >>> found.size, float(found[0]), float(found[1] - found[0])
    (161, 4000.0, 100.0)
    >>> parent_window_times(grid, 50.0, 4000.0, tolerance=1e-6)
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: the frames in [50, 4000] are not ...
    """
    check_parent_window((t_eq, end))
    step = float(tolerance)
    if not (math.isfinite(step) and step > 0.0):
        raise ValidationError(f"tolerance must be positive and finite, got {tolerance}")
    t = np.asarray(times, dtype=np.float64)
    if (
        t.ndim != 1
        or t.size < 2
        or not np.all(np.isfinite(t))
        or np.any(np.diff(t) <= 0)
    ):
        raise ValidationError("a production's frame times must increase and be finite")
    if end > t[-1] + step:
        raise ValidationError(
            f"the window [{t_eq:g}, {end:g}] ends after the production's last "
            f"frame (t = {t[-1]:g})"
        )
    inside = t[(t >= t_eq - step) & (t <= end + step)]
    if inside.size < 2:
        raise ValidationError(
            f"the window [{t_eq:g}, {end:g}] holds {inside.size} frame(s); "
            "tau_int needs at least 2 frames"
        )
    gaps = np.diff(inside)
    if np.ptp(gaps) > 2.0 * step:
        low, high = float(np.min(gaps)), float(np.max(gaps))
        raise ValidationError(
            f"the frames in [{t_eq:g}, {end:g}] are not uniformly spaced "
            f"(spacings {low:g} to {high:g}): the grid is uniform up "
            f"to t = {end:g} only from t = {_uniform_start(t, end, step):g} on; "
            "start the window there or later"
        )
    return np.asarray(inside, dtype=np.float64)


def open_parents(
    parents_from: str | Path,
    manifest: Mapping[str, Any],
    *,
    window: Sequence[float],
    topology: ChainTopology,
    scratch: str | Path,
) -> Parents:
    """Open the manifest's parent productions over their window [t_eq, t1].

    Parameters
    ----------
    parents_from : str | Path
        The run set that holds the productions (usually the set itself).
    manifest : Mapping[str, Any]
        power_analysis.json, read and checked by the analysis: its
        ``parents`` (replica, root_seed, restart_sha256), ``temperature``
        and ``timestep``.
    window : Sequence[float]
        (t_eq, t1), tau, as :func:`parent_window_times`.
    topology : ChainTopology
        The continuations' topology, which each production must share.
    scratch : str | Path
        An existing directory the HDF5 conversions are written to; the
        caller removes it.

    Returns
    -------
    Parents
        The ensemble, the window's times and spacing, and the record.

    Raises
    ------
    ValidationError
        If DIR is not a run set, a parent has no finished production there,
        its root_seed, final.restart (SHA-256), timestep or chains are not
        the manifest's, a file is missing, or the window is refused (by
        :func:`parent_window_times`, or because the productions' windows
        differ).
    FormatError
        If a dump or data file cannot be read.

    Examples
    --------
    ``tests/test_power_analysis_parents.py`` writes productions. Without:

    >>> from polyequil.power_analysis.parents import open_parents
    >>> from polyequil.topology import linear_chains
    >>> open_parents("/nonexistent", {"parents": [], "temperature": 1.0},
    ...              window=(0.0, 1.0), topology=linear_chains([3]), scratch=".")
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: /nonexistent is not a directory
    """
    t_eq, end = check_parent_window(window)
    root = Path(parents_from)
    found = _productions(root, manifest)
    if not found:
        raise ValidationError(
            f"{manifest.get('parents')!r}: the manifest lists no parents"
        )
    for production, _ in found:
        _check_chains(production.directory / runset.FINAL_DATA, topology)
    trajectories = [
        _convert(production, parent["root_seed"], Path(scratch))
        for production, parent in found
    ]
    times = _common_times(trajectories, t_eq, end, found[0][0].timestep)
    spacing = float((times[-1] - times[0]) / (times.size - 1))
    record = {
        "set": str(root),
        "t_eq": t_eq,
        "window": [t_eq, end],
        "grid": {"first": float(times[0]), "last": float(times[-1]),
                 "every": spacing, "count": int(times.size)},
        "timestep": found[0][0].timestep,
        "replicas": [p.replica.name for p, _ in found],
        "dumps": [(p.directory / runset.DUMP).relative_to(root).as_posix()
                  for p, _ in found],
        "restart_sha256": [parent["restart_sha256"] for _, parent in found],
        "convention": POWER_ANALYSIS_PARENTS,
    }  # fmt: skip
    return Parents(TrajectoryEnsemble(trajectories), times, spacing, record)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _uniform_start(times: FloatArray, end: float, step: float) -> float:
    """Return the earliest time from which the frames up to ``end`` are uniform."""
    upto = times[times <= end + step]
    if upto.size < 2:
        return float(upto[-1]) if upto.size else float(times[0])
    gaps = np.diff(upto)
    off = np.flatnonzero(np.abs(gaps - gaps[-1]) > 2.0 * step)
    return float(upto[off[-1] + 1]) if off.size else float(upto[0])


def _productions(
    root: Path, manifest: Mapping[str, Any]
) -> list[tuple[runset.Production, dict[str, Any]]]:
    """Return each manifest parent's production in ``root``, once it matches."""
    temperature = manifest.get("temperature")
    finished = {
        p.replica.name: p
        for p in runset.productions(
            root, None if temperature is None else float(temperature)
        )
    }
    found = []
    for parent in manifest.get("parents") or []:
        name = parent.get("replica") if isinstance(parent, dict) else None
        production = finished.get(name) if isinstance(name, str) else None
        if production is None:
            raise ValidationError(
                f"{root} has no finished production of {name} at the manifest's "
                f"temperature {temperature!r}: not the set the continuations "
                "branched from?"
            )
        _check_production(production, parent, manifest)
        found.append((production, parent))
    return found


def _check_production(
    production: runset.Production,
    parent: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> None:
    """Raise unless the production is the one the manifest's parent continued."""
    seeds = production.replica / "seeds.json"
    seed = read_json(seeds) if seeds.is_file() else None
    found = None if seed is None else seed.get("root_seed")
    if found is None or found != parent.get("root_seed"):
        raise ValidationError(
            f"{seeds} records root_seed {found!r}, but the manifest's parent "
            f"{production.replica.name} has {parent.get('root_seed')!r}: another set"
        )
    expected = parent.get("restart_sha256")
    if not isinstance(expected, str):
        raise ValidationError(
            f"the manifest records no restart_sha256 for {production.replica.name}, "
            "so its production cannot be identified; rerun polyequil-power-analysis"
        )
    restart = production.directory / runset.RESTART
    if file_sha256(restart) != expected:
        raise ValidationError(
            f"{restart} is not the state the continuation started from (its "
            "SHA-256 differs from the manifest's restart_sha256): the production "
            "was redone or extended after polyequil-power-analysis"
        )
    timestep = manifest.get("timestep")
    if not is_real(timestep, numpy=False) or not math.isclose(  # D-372: not True
        production.timestep, timestep, rel_tol=runset.TIMESTEP_TOLERANCE
    ):
        raise ValidationError(
            f"{production.directory}: timestep {production.timestep:g}, but the "
            f"manifest's is {timestep!r}"
        )
    for name in (runset.DUMP, runset.FINAL_DATA):
        if not (production.directory / name).is_file():
            raise ValidationError(f"{production.directory / name} does not exist")


def _check_chains(data: Path, topology: ChainTopology) -> None:
    """Raise unless the production's data file holds the continuations' chains."""
    lengths = read_data(data).topology.chain_lengths
    expected = topology.chain_lengths
    if not np.array_equal(lengths, expected):
        raise ValidationError(
            f"{data}: {lengths.size} chains of N = {_lengths(lengths)}, but the "
            f"continuations have {expected.size} of N = {_lengths(expected)}: "
            "not this set's parents"
        )


def _lengths(lengths: NDArray[np.int64]) -> str:
    """Return the chain lengths as one N or a range."""
    low, high = int(np.min(lengths)), int(np.max(lengths))
    return str(low) if low == high else f"{low}..{high}"


def _convert(
    production: runset.Production, root_seed: int, scratch: Path
) -> Trajectory:
    """Convert a production's dump into ``scratch``; return the trajectory."""
    attrs = {
        "root_seed": root_seed,
        "replica_index": production.number,
        "model": production.model,
        "temperature": production.temperature,
    }
    target = scratch / f"{production.replica.name}_{production.number}.h5"
    convert_lammps(
        production.directory / runset.FINAL_DATA,
        production.directory / runset.DUMP,
        target,
        dt=production.timestep,
        attrs=attrs,
        overwrite=True,
    )
    return Trajectory(target)


def _common_times(
    trajectories: Sequence[Trajectory], t_eq: float, end: float, timestep: float
) -> FloatArray:
    """Return the window's times, the same for every production."""
    tolerance = TIME_TOLERANCE_IN_STEPS * timestep
    first: FloatArray | None = None
    for trajectory in trajectories:
        source = trajectory.attrs.get("source_dump")
        try:
            times = parent_window_times(
                trajectory.times, t_eq, end, tolerance=tolerance
            )
        except ValidationError as exc:
            raise ValidationError(f"{source}: {exc}") from exc
        if first is None:
            first = times
        elif times.size != first.size or not np.allclose(
            times, first, rtol=0.0, atol=tolerance
        ):
            raise ValidationError(
                f"{source}: its {times.size} frames in [{t_eq:g}, {end:g}] are not "
                f"those of the first production ({first.size})"
            )
    assert first is not None, "at least one production"
    return first
