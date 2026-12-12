r"""
Decorrelation times and detectable effects of a dense continuation (WP9).

polyequil-power-analysis continues every finished production of a run set
densely (frames every 0.5 tau, thermo every 1 tau) and lists the runs in
power_analysis.json. This command reads them and answers the planning
question of ``docs/design.md`` section 6, WP9: how long a window and how
many parents a diagnostic needs for the paired artifact test of WP8 to
detect a given effect at z standard errors.

For each diagnostic -- S(k) at the smallest k of the box (``s_kmin``), S0
(``s0``, with --k-fit), the centred S_Q(0) (``centred_s_q0``, three
replicas or more), the order q_aa along --axis (``axial_order``), the MSID
at each --separations n (``msid_n<n>``; default ARTIFACT_SHORT_SEPARATION
and N - 1), R_g^2 (``rg2``) and the pressure of the logs (``pressure``) --
it measures, from the M replicas' series (:func:`diagnostic_power`):

- tau_int with its jackknife error and status
  (:func:`polyequil.observables.autocorrelation_time`,
  ``conventions.AUTOCORRELATION_TIME``). Only a ``resolved`` tau_int is
  written as a value; any other status is written with null and a note,
  never extrapolated (``below_spacing`` with the bound tau_int < spacing);
- the single-frame standard deviation sigma across replicas;
- from a resolved tau_int only, the Ornstein-Uhlenbeck model of
  :mod:`polyequil.power_analysis.estimate` (``conventions.WINDOW_VARIANCE``):
  for each --window [t0, t1] after the branch, the paired s.d. sigma_d of
  two branches of one parent and the detectable effect at each --replicas
  M (``conventions.POWER_ANALYSIS``), and for an --effect the parents and
  the window that detect it. For an observable with several modes
  (R_g^2, MSID, the order tensor) the single-tau sigma_d is a lower bound
  in a window shorter than tau_int, so the power is an upper bound; every
  diagnostic says so (``power_bound``);
- with --detection, the measured sigma_d of the zero1 - zero0 control of a
  WP8 detection.json, in its windows, and what it implies; it is preferred
  to the model, which it does not share the bias of.

Chain-scale diagnostics (R_g^2, the MSID at N - 1, the order tensor)
decorrelate over the Rouse time, about 1e3 tau at N = 50, longer than a
500 tau continuation can resolve: their status says so and their model is
null. They need the parents' productions (DEFECTS.md D-165, open).

Output, beside power_analysis.json (in <set>/power_analysis, or
<set>/power_analysis/T<temperature> for a set with a thermal history):
power_options.json, this invocation's options, written before any work;
power.json, the report (strict JSON, schema 1), written last. An earlier
power.json is removed first, so a failure leaves none. The directory is
held for the invocation (the stage driver holds it while it runs).

Usage::

    polyequil-power-analyse kg_runs/N50_k1.5_fjc --k-fit 1.5
    polyequil-power-analyse kg_runs/N50_k1.5_fjc --effect s0=0.05 \\
        --detection kg_runs/N50_k1.5_fjc/artifacts/detection.json
    polyequil-power-analyse kg_runs/grest_N50 --temperature 0.6 \\
        --window 1 10 --window 10 100 --replicas 8 16 32 --jobs 4

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil._run import finite_or_null, output_lock, read_json, write_json
from polyequil.artifact_response.analysis import (
    DETECTION_SCHEMA,
    _check_finite,
)
from polyequil.box import Box
from polyequil.conventions import (
    ARTIFACT_SHORT_SEPARATION,
    AUTOCORRELATION_TIME,
    DETECTION_POWER,
    DETECTION_Z,
    POWER_ANALYSIS,
    POWER_ANALYSIS_STAGE,
    S_Q_CENTRED_MIN_PARENTS,
    WINDOW_VARIANCE,
)
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import FormatError, PolyequilError, ValidationError
from polyequil.execution import ExecutionPolicy
from polyequil.indices import centred_orientational_fluctuation
from polyequil.io.lammps import read_log
from polyequil.observables import (
    msid,
    order_tensor,
    radius_of_gyration,
    small_k_limit,
    structure_factor,
)
from polyequil.observables.autocorrelation import (
    BELOW_SPACING,
    RESOLVED,
    AutocorrelationTime,
    autocorrelation_time,
)
from polyequil.power_analysis.driver import MANIFEST, MANIFEST_SCHEMA, STAGE
from polyequil.power_analysis.estimate import (
    critical_value,
    detectable_effect,
    paired_window_sd,
    required_replicas,
    required_window,
    window_variance,
)
from polyequil.reciprocal import reciprocal_shells
from polyequil.trajectory import TIME_TOLERANCE_IN_STEPS, Trajectory

# ============================================================
# CONSTANTS
# ============================================================

POWER = "power.json"  # the report, beside the manifest
POWER_SCHEMA = 1  # of POWER
OPTIONS = "power_options.json"  # this command's options, beside the manifest
REPLICAS: tuple[int, ...] = (4, 8, 16, 32)  # parents M of the tables
# Windows [t0, t1] after the branch, tau: spanning the WP8 artifact production
# (polyequil-artifacts: 3000 tau, frames every 1 tau to 100 tau, then 10 tau).
WINDOWS: tuple[tuple[float, float], ...] = (
    (1.0, 10.0),
    (10.0, 100.0),
    (100.0, 1000.0),
    (1000.0, 3000.0),
)
MAX_REPLICAS = 1024  # the largest M required_replicas considers
AXIS = 2  # of axial_order, as WP8's align operator (z)
K_MIN_MARGIN = 1e-6  # k_max = k_min (1 + margin): the lowest shell only
CONTROL = "zero1 - zero0 control of detection.json"
REQUIRED_WINDOW = (
    "estimate.required_window: a window long after the branch, sigma_d^2 = 2 "
    "sigma_W^2 (no shared noise); for a window close to the branch use sigma_d"
)
POWER_BOUND = (
    "upper: the model's sigma_d (single tau, conventions.WINDOW_VARIANCE) is a "
    "lower bound for an observable with several modes in a window shorter than "
    "tau_int, so its power is an upper bound and its detectable effect a lower "
    "bound; a measured sigma_d (--detection) has no such bias"
)
CHAIN_NOTE = (
    "chain-scale: tau_int is of the order of the Rouse time (about 1e3 tau at N "
    "= 50), longer than a 500 tau continuation resolves; unless resolved here, "
    "take it from the parent productions (DEFECTS.md D-165, open)"
)
STATUS_NOTES: dict[str, str | None] = {
    RESOLVED: None,
    BELOW_SPACING: "tau_int is below one spacing, the only statement supported; "
    "sample more often (polyequil-power-analysis --dump-every, or "
    "--thermo-every for the pressure) to measure it",
    "window_sensitive": "the autocorrelation oscillates: tau(W) swings beyond "
    "Sokal's window, and tau and the block value both overestimate tau_int",
    "too_short": "the series is too short for its tau_int: run longer",
    "no_plateau": "no replica's block scan has a plateau (fewer than 8 "
    "replicas): the run may be shorter than tau_int",
    "window_open": "Sokal's window does not close within half the run: "
    "tau_int is longer than the run can measure",
}
# diagnostics detection.json scores under the same name (its MSID keys,
# msid_short and msid_long, name a separation; _measured maps them)
DETECTED: tuple[str, ...] = ("s0", "centred_s_q0", "rg2", "pressure")

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]

# ============================================================
# PUBLIC API
# ============================================================


def diagnostic_power(
    samples: ArrayLike,
    *,
    spacing: float,
    windows: Sequence[tuple[float, float]] = WINDOWS,
    replicas: Sequence[int] = REPLICAS,
    effect: float | None = None,
    z: float = DETECTION_Z,
    power: float = DETECTION_POWER,
) -> dict[str, Any]:
    """Return tau_int, sigma and the OU power model of one diagnostic, as JSON values.

    tau_int is measured by :func:`~polyequil.observables.autocorrelation_time`
    (``allow_unresolved=True``). Only a :data:`RESOLVED` tau_int is written
    as a value and passed to the Ornstein-Uhlenbeck helpers of
    :mod:`polyequil.power_analysis.estimate`; for any other status the value
    and every quantity derived from it are null, with the status and a note
    (under ``below_spacing``, ``upper_bound`` is the spacing). sigma is the
    single-frame standard deviation across replicas, the root of the mean
    over frames of the across-replica variance (ddof = 1): frames of one
    replica are never treated as independent.

    Parameters
    ----------
    samples : ArrayLike
        (n, M) series, M >= 2 replicas, as ``TimeResolvedResult.samples``.
    spacing : float
        Time between samples, tau; > 0.
    windows : Sequence[tuple[float, float]], optional
        Windows [t0, t1] after the branch, 0 <= t0 < t1, finite; the model's
        sigma_d is :func:`~polyequil.power_analysis.estimate.paired_window_sd`
        over each. Default ``WINDOWS``.
    replicas : Sequence[int], optional
        Parents M of the detectable-effect table, integers >= 2. Default
        ``REPLICAS``.
    effect : float or None, optional
        A true mean difference delta > 0 to plan for: the parents that detect
        it in each window, and the window (long after the branch) that M
        parents need. Default None.
    z, power : float, optional
        As in :func:`~polyequil.power_analysis.estimate.detectable_effect`.

    Returns
    -------
    dict[str, Any]
        ``series`` (spacing, length, replicas), ``sd``, ``tau`` (value,
        error, status, upper_bound, window in lags, drift_z, the block value
        when resolved, note), ``model`` (status, reason, and per window
        ``window_sd``, ``sigma_d``, ``detectable_effect`` per M,
        ``required_replicas``; ``required_window`` per M; null unless
        resolved) and ``power_bound``. Strict JSON: a value that could be
        infinite is null with a status.

    Raises
    ------
    ValidationError
        If the samples are not (n, M) finite reals with M >= 2 and a
        component that varies, or an option is out of range as above.

    Examples
    --------
    Independent frames decorrelate within a spacing, which is all that can
    be said of them:

    >>> import numpy as np
    >>> from polyequil.power_analysis.analysis import diagnostic_power
    >>> x = np.random.default_rng(0).normal(size=(256, 8))
    >>> entry = diagnostic_power(x, spacing=0.5)
    >>> entry["tau"]["status"], entry["tau"]["value"], entry["tau"]["upper_bound"]
    ('below_spacing', None, 0.5)
    >>> entry["model"]["sigma_d"] is None
    True
    """
    step = _positive(spacing, "spacing")
    table = _check_table(windows, replicas, z, power)
    delta = None if effect is None else _positive(effect, "effect")
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValidationError(
            f"samples must be (n, M) with at least 2 replicas, got shape {x.shape}"
        )
    result = autocorrelation_time(x, spacing=step, allow_unresolved=True)
    sd = float(np.sqrt(np.mean(np.var(x, axis=1, ddof=1))))
    tau = _tau_entry(result)
    return {
        "series": {"spacing": step, "length": int(x.shape[0]), "replicas": x.shape[1]},
        "sd": sd,
        "tau": tau,
        "model": _model(sd, tau, table, delta, z, power),
        "power_bound": POWER_BOUND,
    }


def check_options(
    *,
    temperature: float | None = None,
    separations: Sequence[int] | None = None,
    k_fit: float | None = None,
    axis: int = AXIS,
    segment_bonds: int = 1,
    windows: Sequence[tuple[float, float]] = WINDOWS,
    replicas: Sequence[int] = REPLICAS,
    effects: Mapping[str, float] | None = None,
    z: float = DETECTION_Z,
    power: float = DETECTION_POWER,
    detection: str | Path | None = None,
) -> dict[str, Any]:
    """Return the options of :func:`analyse` as JSON values once each is valid.

    What needs the set (separations below N, segment_bonds below N, k_fit
    reaching two shells, effects naming a diagnostic) is checked by
    :func:`analyse` once it has read the manifest, before it writes.

    Parameters
    ----------
    temperature, separations, k_fit, axis, segment_bonds : optional
        As in :func:`analyse`.
    windows, replicas, effects, z, power, detection : optional
        As in :func:`analyse`.

    Returns
    -------
    dict[str, Any]
        The options, as power_options.json records them.

    Raises
    ------
    ValidationError
        If an option is out of range; the message names it.

    Examples
    --------
    >>> from polyequil.power_analysis.analysis import check_options
    >>> check_options(windows=[(1, 10)], replicas=[8, 16])["windows"]
    [[1.0, 10.0]]
    """
    table = _check_table(windows, replicas, z, power)
    if temperature is not None:
        _positive(temperature, "temperature")
    if separations is not None and (
        not separations or not all(_is_count(n, 1) for n in separations)
    ):
        raise ValidationError(
            f"separations must be ints of at least 1, got {separations!r}"
        )
    if k_fit is not None:
        _positive(k_fit, "k_fit")
    if isinstance(axis, bool) or axis not in (0, 1, 2):
        raise ValidationError(f"axis must be 0, 1 or 2, got {axis!r}")
    if not _is_count(segment_bonds, 1):
        raise ValidationError(
            f"segment_bonds must be an int >= 1, got {segment_bonds!r}"
        )
    named = dict(effects or {})
    for name, value in named.items():
        _positive(value, f"effect {name!r}")
    return {
        "temperature": None if temperature is None else float(temperature),
        "separations": None if separations is None else [int(n) for n in separations],
        "k_fit": None if k_fit is None else float(k_fit),
        "axis": int(axis),
        "segment_bonds": int(segment_bonds),
        "windows": table[0].tolist(),
        "replicas": list(table[1]),
        "effects": {str(k): float(v) for k, v in named.items()},
        "z": float(z),
        "power": float(power),
        "detection": None if detection is None else str(detection),
    }


def analyse(
    set_dir: str | Path,
    *,
    temperature: float | None = None,
    separations: Sequence[int] | None = None,
    k_fit: float | None = None,
    axis: int = AXIS,
    segment_bonds: int = 1,
    windows: Sequence[tuple[float, float]] = WINDOWS,
    replicas: Sequence[int] = REPLICAS,
    effects: Mapping[str, float] | None = None,
    z: float = DETECTION_Z,
    power: float = DETECTION_POWER,
    detection: str | Path | None = None,
    execution: ExecutionPolicy | None = None,
) -> dict[str, Any]:
    """Measure every diagnostic of a set's dense continuations; write power.json.

    Reads the manifest of polyequil-power-analysis and its files, and checks
    them and every option before anything is written: schema 1, paths
    relative to the set, at least two replicas, each trajectory on the
    manifest's frame grid with its parent's root_seed, each log's thermo
    rows on the manifest's thermo grid. Then, holding the manifest's
    directory (``output_lock``), it writes power_options.json, removes an
    earlier power.json, evaluates every diagnostic frame by frame within each
    replica, and writes power.json (strict JSON) with
    :func:`diagnostic_power` of each. A diagnostic that is constant over
    every replica and frame (a copied frame) is listed as not analysed.

    Parameters
    ----------
    set_dir : str | Path
        The run set; its power_analysis/ (or power_analysis/T<temperature>/)
        holds power_analysis.json, whose paths are relative to the set.
    temperature : float or None, optional
        Which manifest, for a set with a thermal history; needed when there
        are several.
    separations : Sequence[int] or None, optional
        Bonds n of the MSID diagnostics, each in [1, N - 1]. Default
        ``conventions.ARTIFACT_SHORT_SEPARATION`` and N - 1, the separations
        detection.json scores.
    k_fit : float or None, optional
        Largest k of the per-frame S0 fit (``small_k_limit``); it must reach
        two shells of the box. None (default) leaves S0 out.
    axis : int, optional
        Axis a of ``axial_order``, q_aa. Default 2, WP8's align axis.
    segment_bonds : int, optional
        Bonds per segment of the order tensor, below N. Default 1.
    windows, replicas, z, power : optional
        As in :func:`diagnostic_power`.
    effects : Mapping[str, float] or None, optional
        Effects delta > 0 to plan for, by diagnostic name.
    detection : str | Path or None, optional
        A detection.json of polyequil-artifacts-analyse for chains of this N
        (its long separation N - 1): the measured sigma_d of its control.
    execution : ExecutionPolicy or None, optional
        Passed to the ensemble evaluations.

    Returns
    -------
    dict[str, Any]
        The content of power.json: the set, model, temperature, replicas,
        frame grid, options, separations, conventions (AUTOCORRELATION_TIME,
        POWER_ANALYSIS, WINDOW_VARIANCE, POWER_ANALYSIS_STAGE), the critical
        value t_c of each M, ``diagnostics`` (each :func:`diagnostic_power`
        plus ``scale``, ``note``, ``effect``, ``measured`` and ``preferred``:
        "measured", "model" or null), ``not_analysed`` with reasons, and
        ``warnings`` (a drift beyond the critical value).

    Raises
    ------
    ValidationError
        If an option is out of range, the set has no manifest (or several and
        no ``temperature``), the manifest or detection.json is inconsistent
        as above, the directory is in use, or every diagnostic is constant.
    FormatError
        If a trajectory is not a readable HDF5 file, or a log has no thermo
        block or no ``time`` or ``press`` column.
    EnsembleError
        If an observable fails on a frame.
    OSError
        If a record cannot be written.

    Examples
    --------
    ``tests/test_power_analysis_analysis.py`` writes sets. Without one:

    >>> import tempfile
    >>> from polyequil.power_analysis.analysis import analyse
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     analyse(tmp)
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: no power_analysis.json in .../power_analysis ...
    """
    options = check_options(
        temperature=temperature, separations=separations, k_fit=k_fit, axis=axis,
        segment_bonds=segment_bonds, windows=windows, replicas=replicas,
        effects=effects, z=z, power=power, detection=detection,
    )  # fmt: skip
    found = None if detection is None else _read_detection(Path(detection))
    root = Path(set_dir)
    out = _manifest_directory(root, temperature)
    manifest = _read_manifest(out)
    ensemble = _ensemble(root, manifest)
    plan = _plan(options, ensemble)
    measured = {} if found is None else _measured(found, plan, options)
    with output_lock(out):
        write_json(out / OPTIONS, options, strict=True)
        (out / POWER).unlink(missing_ok=True)  # a failure leaves no report
        series = _series(ensemble, plan, execution)
        series["pressure"] = _pressure(root, manifest)
        report = _report(root, out, manifest, options, plan)
        report |= _diagnostics(series, plan, options, manifest, measured)
        write_json(out / POWER, report, strict=True)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """Analyse one set's dense continuations from the command line.

    Parameters
    ----------
    argv : Sequence[str] or None, optional
        ``SET [--temperature T] [--window T0 T1 ...] [--replicas M ...]
        [--separations n ...] [--k-fit K] [--axis A] [--segment-bonds n]
        [--effect NAME=DELTA ...] [--detection PATH] [--z Z] [--power P]
        [--jobs J]``; None reads ``sys.argv``. ``--jobs`` above 1 evaluates
        in that many worker processes, with a result bit-identical to the
        serial one.

    Raises
    ------
    SystemExit
        With code 2 for a usage error, and with code 1 if :func:`analyse`
        refuses the set or fails (any package error, or an OSError); the
        reason is printed to stderr.

    Examples
    --------
    >>> from polyequil.power_analysis.analysis import main
    >>> main(["/nonexistent"])
    Traceback (most recent call last):
    ...
    SystemExit: 1
    """
    ap = _parser()
    a = ap.parse_args(argv)
    if a.jobs < 1:
        ap.error(f"--jobs must be at least 1, got {a.jobs}")
    names = [name for name, _ in a.effects]
    if len(set(names)) != len(names):
        ap.error(f"--effect names a diagnostic twice: {names}")
    execution = (
        None
        if a.jobs == 1
        else ExecutionPolicy("outer", total_cpus=a.jobs, ensemble_workers=a.jobs)
    )
    try:
        report = analyse(
            a.set, temperature=a.temperature, separations=a.separations,
            k_fit=a.k_fit, axis=a.axis, segment_bonds=a.segment_bonds,
            windows=[tuple(w) for w in a.windows or WINDOWS],
            replicas=a.replicas, effects=dict(a.effects), z=a.z, power=a.power,
            detection=a.detection, execution=execution,
        )  # fmt: skip
    except (PolyequilError, OSError) as exc:
        print(f"{a.set}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
    print_report(report)


def print_report(report: Mapping[str, Any]) -> None:
    """Print one line per diagnostic of a power.json report, then its notes."""
    for name, entry in report["diagnostics"].items():
        tau = entry["tau"]
        if tau["value"] is not None:
            text = f"tau_int = {tau['value']:.4g} +- {tau['error']:.2g} tau"
        else:
            text = f"tau_int {tau['status']}"
        source = entry["preferred"] or "none (tau_int unresolved, no detection.json)"
        print(
            f"{name}: {text}; sd {entry['sd']:.4g}; sigma_d from {source}", flush=True
        )
    for name, reason in report["not_analysed"].items():
        print(f"{name}: not analysed: {reason}", flush=True)
    for warning in report["warnings"]:
        print(f"warning: {warning}", flush=True)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser of :func:`main`."""
    ap = argparse.ArgumentParser(
        prog="polyequil-power-analyse",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("set", type=Path, metavar="SET", help="the run set")
    ap.add_argument("--temperature", type=float, help="which temperature's manifest")
    ap.add_argument(
        "--window", dest="windows", nargs=2, type=float, action="append",
        metavar=("T0", "T1"),
        help="a window [T0, T1] after the branch, tau; repeat for more "
        f"(default: {' '.join(f'{a:g}-{b:g}' for a, b in WINDOWS)})",
    )  # fmt: skip
    ap.add_argument(
        "--replicas", type=int, nargs="+", default=list(REPLICAS), metavar="M",
        help="parents of the tables (default: %(default)s)",
    )  # fmt: skip
    ap.add_argument(
        "--separations", type=int, nargs="+", metavar="N",
        help=f"MSID separations (default: {ARTIFACT_SHORT_SEPARATION} and N - 1)",
    )  # fmt: skip
    ap.add_argument(
        "--k-fit", type=float, help="largest k of the S0 fit (no S0 if absent)"
    )
    ap.add_argument("--axis", type=int, default=AXIS, help="axis of q_aa (default: 2)")
    ap.add_argument("--segment-bonds", type=int, default=1, help="of the order tensor")
    ap.add_argument(
        "--effect", dest="effects", type=_effect, action="append", default=[],
        metavar="NAME=DELTA", help="an effect to plan for; repeat for more",
    )  # fmt: skip
    ap.add_argument("--detection", type=Path, help="a detection.json of WP8")
    ap.add_argument("--z", type=float, default=DETECTION_Z)
    ap.add_argument("--power", type=float, default=DETECTION_POWER)
    ap.add_argument(
        "--jobs", type=int, default=1,
        help="worker processes of the evaluations (default: 1, serial)",
    )  # fmt: skip
    return ap


def _effect(text: str) -> tuple[str, float]:
    """Parse ``NAME=DELTA`` of --effect."""
    name, sign, value = text.partition("=")
    try:
        delta = float(value)
    except ValueError:
        delta = math.nan
    if not sign or not name or not math.isfinite(delta):
        raise argparse.ArgumentTypeError(f"expected NAME=DELTA, got {text!r}")
    return name, delta


def _positive(value: object, name: str) -> float:
    """Return ``value`` as a float; raise unless a positive, finite number."""
    number = isinstance(value, int | float | np.number) and not isinstance(value, bool)
    if not number or not (math.isfinite(float(value)) and float(value) > 0.0):  # type: ignore[arg-type]
        raise ValidationError(f"{name} must be positive and finite, got {value!r}")
    return float(value)  # type: ignore[arg-type]


def _is_count(value: object, least: int) -> bool:
    """Return whether ``value`` is an int (not a bool) of at least ``least``."""
    integer = isinstance(value, int | np.integer) and not isinstance(value, bool)
    return integer and int(value) >= least  # type: ignore[call-overload]


def _check_table(
    windows: Sequence[tuple[float, float]],
    replicas: Sequence[int],
    z: float,
    power: float,
) -> tuple[FloatArray, tuple[int, ...]]:
    """Return the windows (W, 2) and the replicas once valid with z and power.

    Computes the detectable effect of every M once, so that a z and power
    scipy cannot handle are refused before any work.
    """
    try:
        axis = np.array(windows, dtype=np.float64).reshape(-1, 2)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"windows must be (t0, t1) pairs: {exc}") from exc
    if axis.shape[0] == 0:
        raise ValidationError("give at least one window")
    good = np.all(np.isfinite(axis)) and np.all(axis[:, 0] >= 0.0)
    if not good or np.any(axis[:, 1] <= axis[:, 0]):
        raise ValidationError(
            f"every window needs finite 0 <= t0 < t1, got {axis.tolist()}"
        )
    counts = tuple(replicas)
    if not counts or not all(_is_count(m, 2) for m in counts):
        raise ValidationError(f"replicas must be ints of at least 2, got {replicas!r}")
    _positive(z, "z")
    alpha = math.erfc(float(z) / math.sqrt(2.0))
    if not (isinstance(power, int | float) and alpha < power < 1.0):
        raise ValidationError(
            f"power must be in (alpha = {alpha:.4g}, 1), got {power!r}"
        )
    for m in counts:
        detectable_effect(1.0, int(m), z=z, power=power)
    return axis, tuple(int(m) for m in counts)


def _number(value: float, reason: str) -> tuple[float | None, str | None]:
    """Return a statistic and its status for strict JSON; NaN is null too."""
    if math.isnan(value):
        return None, f"nan: {reason}"
    return finite_or_null(value, reason)


def _tau_entry(result: AutocorrelationTime) -> dict[str, Any]:
    """Return tau_int as JSON values: a value only when resolved."""
    status = str(result.status)
    resolved = status == RESOLVED
    drift, drift_status = _number(float(result.drift_z), "no spread of the halves")
    entry: dict[str, Any] = {
        "status": status,
        "value": float(result.tau.value) if resolved else None,
        "error": float(result.tau.error) if resolved else None,
        "upper_bound": result.spacing if status == BELOW_SPACING else None,
        "window": int(result.window),
        "drift_z": drift,
        "drift_z_status": drift_status,
        "block": None,
        "note": STATUS_NOTES[status],
    }
    if resolved and result.block is not None:
        entry["block"] = {
            "value": float(result.block.value),
            "error": float(result.block.error),
            "converged": None
            if result.block_converged is None
            else bool(result.block_converged),
            "consistent": None
            if result.consistent is None
            else bool(result.consistent),
        }
    return entry


def _model(
    sd: float,
    tau: Mapping[str, Any],
    table: tuple[FloatArray, tuple[int, ...]],
    effect: float | None,
    z: float,
    power: float,
) -> dict[str, Any]:
    """Return the OU model of a resolved tau_int; nulls for any other status."""
    keys = ("window_sd", "sigma_d", "detectable_effect", "required_replicas")
    if tau["value"] is None:
        return {
            "status": "not_computed",
            "reason": f"tau_int is {tau['status']}, not resolved: the model needs "
            "a measured decorrelation time and is never extrapolated",
            **dict.fromkeys((*keys, "required_window", "required_window_form")),
        }
    axis, counts = table
    value = float(tau["value"])
    sigma_d = [paired_window_sd(sd, value, float(a), float(b)) for a, b in axis]
    model: dict[str, Any] = {
        "status": "computed",
        "reason": None,
        "window_sd": [math.sqrt(window_variance(sd, value, b - a)) for a, b in axis],
        **_effects(sigma_d, counts, effect, z, power),
        "required_window": None,
        "required_window_form": REQUIRED_WINDOW,
    }
    if effect is not None:
        model["required_window"] = {
            str(m): _guarded(
                partial(required_window, effect, sd, value, m, z=z, power=power)
            )
            for m in counts
        }
    return model


def _effects(
    sigma_d: Sequence[float],
    counts: Sequence[int],
    effect: float | None,
    z: float,
    power: float,
) -> dict[str, Any]:
    """Return sigma_d, the detectable effect per M, and the parents for an effect."""
    table = {
        str(m): [detectable_effect(s, m, z=z, power=power) for s in sigma_d]
        for m in counts
    }
    needed = None
    if effect is not None:
        needed = [
            _guarded(
                partial(
                    required_replicas,
                    effect,
                    s,
                    z=z,
                    power=power,
                    max_replicas=MAX_REPLICAS,
                )
            )
            for s in sigma_d
        ]
    return {
        "sigma_d": list(sigma_d),
        "detectable_effect": table,
        "required_replicas": needed,
    }


def _guarded(compute: Callable[[], float]) -> dict[str, Any]:
    """Return ``{"value", "status"}``: null with the reason where it is refused."""
    try:
        value = compute()
    except ValidationError as exc:
        return {"value": None, "status": str(exc)}
    number, status = _number(float(value), "out of range")
    return {"value": int(value) if isinstance(value, int) else number, "status": status}


def _manifest_directory(root: Path, temperature: float | None) -> Path:
    """Return the directory of the set's manifest at ``temperature``."""
    base = root / STAGE
    if (base / MANIFEST).is_file():
        found = [base]
    else:
        found = sorted(path.parent for path in base.glob(f"*/{MANIFEST}"))
    if not found:
        raise ValidationError(
            f"no {MANIFEST} in {base} or its T<temperature>/ folders: run "
            "polyequil-power-analysis on the set first"
        )
    labels = {
        path: (read_json(path / MANIFEST) or {}).get("temperature") for path in found
    }
    if temperature is None:
        if len(found) == 1:
            return found[0]
        raise ValidationError(
            f"{base} holds manifests at temperatures "
            f"{sorted(map(str, labels.values()))}: give --temperature"
        )
    match = [
        path for path, t in labels.items()
        if isinstance(t, int | float) and not isinstance(t, bool)
        and abs(t - temperature) <= 1e-9 * max(1.0, abs(temperature))
    ]  # fmt: skip
    if len(match) != 1:
        raise ValidationError(
            f"no single {MANIFEST} at temperature {temperature:g} under {base}; "
            f"found {sorted(map(str, labels.values()))}"
        )
    return match[0]


def _read_manifest(out: Path) -> dict[str, Any]:
    """Return the manifest; raise unless schema 1 with the fields this reads."""
    path = out / MANIFEST
    manifest = read_json(path)
    if manifest is None:
        raise ValidationError(f"{path} is missing or not a JSON object")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValidationError(
            f"{path}: schema {manifest.get('schema')!r}, this reads {MANIFEST_SCHEMA}"
        )
    for key in ("trajectories", "logs", "parents", "frames", "timestep", "options"):
        if key not in manifest:
            raise ValidationError(f"{path} has no {key!r}")
    _check_finite(manifest)
    frames, options = manifest["frames"], manifest["options"]
    for where, record, key in (
        ("frames", frames, "every"), ("options", options, "thermo_every"),
        ("manifest", manifest, "timestep"),
    ):  # fmt: skip
        value = record.get(key) if isinstance(record, dict) else None
        _positive(value, f"{path}: {where} {key}")
    if not _is_count(frames.get("count"), 2) or not isinstance(
        frames.get("first"), int | float
    ):
        raise ValidationError(f"{path}: frames needs a count >= 2 and a first time")
    lists = [manifest[key] for key in ("trajectories", "logs", "parents")]
    sizes = [len(x) if isinstance(x, list) else -1 for x in lists]
    if len(set(sizes)) != 1:
        raise ValidationError(
            f"{path}: {sizes[0]} trajectories but {sizes[1]} logs and "
            f"{sizes[2]} parents"
        )
    if sizes[0] < 2:
        raise ValidationError(
            f"{path}: the analysis needs at least 2 replicas, got {sizes[0]}"
        )
    for kind in ("trajectories", "logs"):
        for listed in manifest[kind]:
            _check_place(listed, kind)
    return manifest


def _check_place(path: object, kind: str) -> None:
    """Raise unless ``path`` is a relative path without '..'."""
    parts = PurePosixPath(path).parts if isinstance(path, str) else ()
    if not parts or PurePosixPath(str(path)).is_absolute() or ".." in parts:
        raise ValidationError(
            f"{kind} file {path!r} must be relative to the set, without '..'"
        )


def _ensemble(root: Path, manifest: Mapping[str, Any]) -> TrajectoryEnsemble:
    """Return the continuations; raise unless on the manifest's grid, by parent."""
    frames = manifest["frames"]
    grid = float(frames["first"]) + float(frames["every"]) * np.arange(frames["count"])
    tolerance = TIME_TOLERANCE_IN_STEPS * float(manifest["timestep"])
    opened = []
    for listed, parent in zip(
        manifest["trajectories"], manifest["parents"], strict=True
    ):
        path = root / listed
        if not path.is_file():
            raise ValidationError(f"{path} does not exist")
        try:
            trajectory = Trajectory(path)
        except OSError as exc:
            raise FormatError(
                f"{path} is not a readable HDF5 trajectory: {exc}"
            ) from exc
        seed = trajectory.attrs.get("root_seed")
        expected = parent.get("root_seed") if isinstance(parent, dict) else None
        if seed is None or seed != expected:
            raise ValidationError(
                f"{path} has root_seed {seed!r}, but its parent in the manifest "
                f"has {expected!r}"
            )
        times = trajectory.times
        if times.shape != grid.shape or not np.allclose(
            times, grid, rtol=0.0, atol=tolerance
        ):
            raise ValidationError(
                f"{path}: its {times.size} frames are not on the manifest's grid "
                f"({frames['count']} frames every {frames['every']:g} from "
                f"{frames['first']:g})"
            )
        opened.append(trajectory)
    return TrajectoryEnsemble(opened)


def _plan(options: Mapping[str, Any], ensemble: TrajectoryEnsemble) -> dict[str, Any]:
    """Return what to evaluate, once the options fit the set; name each diagnostic."""
    lengths = ensemble.topology.chain_lengths
    n = int(np.min(lengths))
    count = len(ensemble)
    separations = options["separations"] or sorted({ARTIFACT_SHORT_SEPARATION, n - 1})
    bad = [s for s in separations if not 1 <= s <= n - 1]
    if bad or len(set(separations)) != len(separations):
        raise ValidationError(
            f"separations must be distinct and in [1, N - 1 = {n - 1}], got "
            f"{separations}"
        )
    if options["segment_bonds"] >= n:
        raise ValidationError(
            f"segment_bonds must be below N = {n}, got {options['segment_bonds']}"
        )
    box = ensemble.trajectories[0].frame(0).box
    if options["k_fit"] is not None:
        _check_k_fit(options["k_fit"], box)
    scales = {"s_kmin": "collective", "s0": "collective"}
    if options["k_fit"] is None:
        del scales["s0"]
    if count >= S_Q_CENTRED_MIN_PARENTS:
        scales["centred_s_q0"] = "chain"
    scales["axial_order"] = "chain"
    for s in separations:
        scales[f"msid_n{s}"] = "chain" if s == n - 1 else "segment"
    scales |= {"rg2": "chain", "pressure": "thermo"}
    unknown = sorted(set(options["effects"]) - set(scales))
    if unknown:
        raise ValidationError(
            f"--effect names {unknown}, which are not diagnostics of this set: "
            f"{list(scales)}"
        )
    k_min = 2.0 * math.pi / float(np.max(box.lengths))
    return {
        "chain_length": n, "replicas": count, "separations": list(separations),
        "scales": scales, "k_max": k_min * (1.0 + K_MIN_MARGIN),
        "k_fit": options["k_fit"], "axis": options["axis"],
        "segment_bonds": options["segment_bonds"],
    }  # fmt: skip


def _check_k_fit(k_fit: float, box: Box) -> None:
    """Raise unless ``k_fit`` reaches the two shells the S0 fit needs."""
    shells = reciprocal_shells(box, k_fit, include_zero=True).shell_k[1:]
    if shells.size < 2:
        smallest = 2.0 * math.pi / float(np.max(box.lengths))
        raise ValidationError(
            f"k_fit {k_fit:g} reaches {shells.size} shell(s) of the box, whose "
            f"smallest wavevector is 2 pi / L = {smallest:g}; the S0 fit needs two"
        )


def _series(
    ensemble: TrajectoryEnsemble,
    plan: Mapping[str, Any],
    execution: ExecutionPolicy | None,
) -> dict[str, FloatArray]:
    """Return each frame diagnostic's series, (T, M), one replica per column."""
    run: dict[str, Any] = {"execution": execution, "retain_samples": True}

    def samples(observable: Callable[..., Any], **parameters: Any) -> FloatArray:
        result = ensemble.evaluate(observable, **run, **parameters)
        assert result.samples is not None, "evaluated with retain_samples=True"
        return np.asarray(result.samples, dtype=np.float64)

    out = {"s_kmin": samples(structure_factor, k_max=plan["k_max"])[..., 0]}
    if plan["k_fit"] is not None:
        out["s0"] = samples(
            small_k_limit, frame_observable=structure_factor, k_fit=plan["k_fit"]
        )[..., 0]
    order = ensemble.evaluate(order_tensor, segment_bonds=plan["segment_bonds"], **run)
    if "centred_s_q0" in plan["scales"]:
        n_segments = ensemble.topology.pairs_at_separation(plan["segment_bonds"])[0]
        centred = centred_orientational_fluctuation(order, n_segments=n_segments.size)
        out["centred_s_q0"] = np.asarray(centred.samples, dtype=np.float64)
    a = plan["axis"]
    out["axial_order"] = np.asarray(order.samples, dtype=np.float64)[..., a, a]
    chain = samples(msid, separations=plan["separations"])
    for j, s in enumerate(plan["separations"]):
        out[f"msid_n{s}"] = chain[..., j]
    out["rg2"] = samples(radius_of_gyration)
    return out


def _pressure(root: Path, manifest: Mapping[str, Any]) -> FloatArray:
    """Return the pressure of every log on the manifest's thermo grid, (rows, M)."""
    every = float(manifest["options"]["thermo_every"])
    frames = manifest["frames"]
    last = float(frames["first"]) + float(frames["every"]) * (frames["count"] - 1)
    rows = math.floor(last / every + 1e-9) + 1  # thermo lines up to the last frame
    grid = float(frames["first"]) + every * np.arange(rows)
    tolerance = TIME_TOLERANCE_IN_STEPS * float(manifest["timestep"])
    out = np.empty((grid.size, len(manifest["logs"])))
    for i, listed in enumerate(manifest["logs"]):
        path = root / listed
        if not path.is_file():
            raise ValidationError(f"{path} does not exist")
        thermo = read_log(path)
        missing = [c for c in ("time", "press") if c not in thermo]
        if missing:
            raise FormatError(f"{path}: no thermo column {', '.join(missing)}")
        time = thermo["time"]
        if time.shape != grid.shape or not np.allclose(
            time, grid, rtol=0.0, atol=tolerance
        ):
            raise ValidationError(
                f"{path}: its {time.size} thermo rows are not on the manifest's "
                f"grid ({grid.size} rows every {every:g})"
            )
        out[:, i] = thermo["press"]
    return out


def _read_detection(path: Path) -> dict[str, Any]:
    """Return a detection.json of WP8; raise unless it has what this reads."""
    record = read_json(path)
    if record is None:
        raise ValidationError(
            f"the detection file {path} is missing or not a JSON object"
        )
    if record.get("schema") != DETECTION_SCHEMA:
        raise ValidationError(
            f"{path}: schema {record.get('schema')!r}, this reads {DETECTION_SCHEMA}"
        )
    for key in ("parents", "windows", "operators", "options"):
        if key not in record:
            raise ValidationError(f"{path} has no {key!r}")
    _check_finite(record)
    parents = record["parents"]
    if not isinstance(parents, list) or len(parents) < 2:
        raise ValidationError(f"{path}: needs at least 2 parents, got {parents!r}")
    try:
        windows = np.array(record["windows"], dtype=np.float64)
    except (TypeError, ValueError):
        windows = np.zeros(0)
    if windows.ndim != 2 or windows.shape[1:] != (2,) or windows.shape[0] == 0:
        raise ValidationError(f"{path}: windows must be [t0, t1] pairs")
    options = record["options"]
    for key in ("short_separation", "long_separation", "axis"):
        if not _is_count(options.get(key) if isinstance(options, dict) else None, 0):
            raise ValidationError(f"{path}: options has no int {key!r}")
    if not isinstance(record["operators"], dict):
        raise ValidationError(f"{path}: operators must be an object")
    return record | {"path": str(path)}


def _measured(
    record: Mapping[str, Any], plan: Mapping[str, Any], options: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Return each diagnostic's measured sigma_d from detection.json's control.

    sigma_d = (paired s.e. of zero1 - zero0) sqrt(M), per window, from the
    first operator that scored the diagnostic.
    """
    found = record["options"]
    n = plan["chain_length"]
    if found["long_separation"] != n - 1:
        raise ValidationError(
            f"{record['path']} scores chains of N = {found['long_separation'] + 1} "
            f"(long separation {found['long_separation']}), but this set's "
            f"separation N - 1 is {n - 1}"
        )
    names = {key: key for key in DETECTED}
    names |= {"msid_short": f"msid_n{found['short_separation']}"}
    names |= {"msid_long": f"msid_n{n - 1}"}
    if found["axis"] == plan["axis"]:
        names["axial_order"] = "axial_order"
    m = len(record["parents"])
    out = {}
    for key, name in names.items():
        errors = _control_errors(record, key)
        if name not in plan["scales"] or errors is None:
            continue
        sigma_d = [
            _positive(e, f"{record['path']}: {key} error") * math.sqrt(m)
            for e in errors
        ]
        effect = options["effects"].get(name)
        out[name] = {
            "source": CONTROL,
            "replicas": m,
            "windows": record["windows"],
            "sigma_d_relative_uncertainty": 1.0 / math.sqrt(2.0 * (m - 1)),
            **_effects(
                sigma_d, options["replicas"], effect, options["z"], options["power"]
            ),
        }
    return out


def _control_errors(record: Mapping[str, Any], key: str) -> list[float] | None:
    """Return the control's paired s.e. per window of the first operator scoring key."""
    for operator in record["operators"].values():
        entry = (
            operator.get("diagnostics", {}).get(key)
            if isinstance(operator, dict)
            else None
        )
        if isinstance(entry, dict) and entry.get("status") == "scored":
            errors = entry["difference"]["error"][0]
            if len(errors) != len(record["windows"]):
                raise ValidationError(
                    f"{record['path']}: {key} has {len(errors)} control errors for "
                    f"{len(record['windows'])} windows"
                )
            return [float(e) for e in errors]
    return None


def _report(
    root: Path,
    out: Path,
    manifest: Mapping[str, Any],
    options: Mapping[str, Any],
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the parts of power.json that do not depend on the series."""
    return {
        "schema": POWER_SCHEMA,
        "manifest": str(out / MANIFEST),
        "set": str(root),
        "model": manifest.get("model"),
        "temperature": manifest.get("temperature"),
        "replicas": manifest.get("replicas"),
        "frames": manifest["frames"],
        "thermo_every": manifest["options"]["thermo_every"],
        "detection": options["detection"],
        "options": dict(options),
        "separations": plan["separations"],
        "conventions": {
            "autocorrelation_time": AUTOCORRELATION_TIME,
            "power_analysis": POWER_ANALYSIS,
            "window_variance": WINDOW_VARIANCE,
            "stage": POWER_ANALYSIS_STAGE,
        },
        "critical_values": {
            str(m): critical_value(m, z=options["z"]) for m in options["replicas"]
        },
    }


def _diagnostics(
    series: Mapping[str, FloatArray],
    plan: Mapping[str, Any],
    options: Mapping[str, Any],
    manifest: Mapping[str, Any],
    measured: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    """Return every diagnostic's entry, those not analysed, and the warnings."""
    spacing = {"pressure": float(manifest["options"]["thermo_every"])}
    every = float(manifest["frames"]["every"])
    entries, skipped, warnings = {}, {}, []
    limit = critical_value(plan["replicas"], z=options["z"])
    for name, scale in plan["scales"].items():
        x = series[name]
        if np.ptp(x) == 0.0:
            skipped[name] = "constant over every replica and frame: no decorrelation"
            continue
        effect = options["effects"].get(name)
        entry = diagnostic_power(
            x, spacing=spacing.get(name, every), windows=options["windows"],
            replicas=options["replicas"], effect=effect, z=options["z"],
            power=options["power"],
        )  # fmt: skip
        found = measured.get(name)
        preferred = "model" if entry["tau"]["value"] is not None else None
        entry |= {
            "scale": scale,
            "note": CHAIN_NOTE if scale == "chain" else None,
            "effect": effect,
            "measured": found,
            "preferred": "measured" if found is not None else preferred,
        }
        drift = entry["tau"]["drift_z"]
        if drift is not None and abs(drift) > limit:
            warnings.append(
                f"{name}: second- minus first-half drift_z = {drift:.3g} beyond "
                f"t_c = {limit:.3g}: the continuation may not be stationary"
            )
        entries[name] = entry
    if not entries:
        raise ValidationError(
            f"every diagnostic is constant over every replica and frame ({skipped}); "
            "the trajectories repeat one frame"
        )
    return {"diagnostics": entries, "not_analysed": skipped, "warnings": warnings}


if __name__ == "__main__":
    main()
