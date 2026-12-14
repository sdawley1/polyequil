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
  :mod:`polyequil.power_analysis.estimate` (``conventions.WINDOW_VARIANCE``)
  on the frames the WP8 test averages (:func:`production_grid`: every 1 tau
  to 100 tau, then every 10 tau to 3000 tau; every 1 tau for the pressure):
  for each --window [t0, t1] after the branch, the paired s.d. sigma_d of
  two branches of one parent and the detectable effect at each --replicas
  M (``conventions.POWER_ANALYSIS``), and for an --effect the parents and
  the window that detect it. tau is the exponential time of tau_int
  (:func:`~polyequil.power_analysis.estimate.ou_time`). For an observable
  with several modes (R_g^2, MSID, the order tensor) the model is
  approximate in either direction; every diagnostic says so
  (``model_accuracy``). Under ``below_spacing`` the model is a bracket of
  sigma_d over every tau that the bound allows;
- with --detection, the measured sigma_d of the zero1 - zero0 control of a
  WP8 detection.json of this set's model, temperature, N and options, in
  its windows, and what it implies; it is preferred to the model, which it
  does not share the bias of. The centred S_Q(0) carries the factor
  sqrt((M - 1) / (M - 2)) of each table's M (``conventions.S_Q_CENTRED_PAIRED``).

Chain-scale diagnostics (R_g^2, the MSID at N - 1, the order tensor)
decorrelate over times that grow with N, beyond what a short continuation
can resolve at large N: their status says so and their model is then null.
With --parents-from DIR --parent-window T_EQ T1 they are measured on the
parent productions instead (:mod:`polyequil.power_analysis.parents`,
``conventions.POWER_ANALYSIS_PARENTS``, D-165): DIR is the run set (or a
copy) whose productions the continuations branched from, every parent's
production is matched by its root_seed, the SHA-256 of its final.restart,
its timestep and its chains, and its frames in [T_EQ, T1] must be uniformly
spaced (the slow part of the production's two-rate grid). T_EQ, from when
the set is equilibrated, is a per-set choice and is never assumed: DIR
without a window is refused. The text dumps are converted into a temporary
directory, never into the set: under $TMPDIR (/tmp if unset), about 0.4
times the dumps' size (0.76 GB for 16 productions of 5000 beads), removed
at the end, on a refusal and on SIGTERM (exit 143; D-252). For each of those
diagnostics the continuation's tau_int is kept when it is resolved, since it
samples the short lags of the WP8 windows; otherwise tau_int, sigma and the
model come from the parents' series (``tau_source`` "parents", the other
source's series, sd and tau under ``dense`` or ``parents``; D-250). A
parents' model is computed only for windows from one parents' spacing on
(``model.window_status``): below it the faster modes were not sampled. On
the current N = 50 sets of 20000 tau, R_g^2 and the MSID at N - 1 are still
``too_short`` there (D-165, partially fixed). A tau_int resolved just above
the length rule tends to be low; do not move T_EQ or T1 to obtain it. A
drift between the halves of any series of 2 standard errors or more
(``drift_z``, ``conventions.POWER_ANALYSIS_DRIFT_Z``) is warned of (D-251).

Output, beside power_analysis.json (in <set>/power_analysis, or
<set>/power_analysis/T<temperature> for a set with a thermal history):
power_options.json, this invocation's options, written before any work;
power.json, the report (strict JSON, schema 1) with the SHA-256 of the
manifest it read, written last. An earlier power.json is removed first, so
a failure leaves none, and a rerun of polyequil-power-analysis removes it
with the manifest it describes. The directory is held for the invocation
(the stage driver holds it while it runs).

Usage::

    polyequil-power-analyse kg_runs/N50_k1.5_fjc --k-fit 1.5
    polyequil-power-analyse kg_runs/N50_k1.5_fjc --effect s0=0.05 \
        --detection kg_runs/N50_k1.5_fjc/artifacts/detection.json
    polyequil-power-analyse kg_runs/grest_N50 --temperature 0.6 \
        --window 1 10 --window 10 100 --replicas 8 16 32 --jobs 4
    polyequil-power-analyse kg_runs/N50_k1.5_fjc \
        --parents-from kg_runs/N50_k1.5_fjc --parent-window 4000 20000

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import hashlib
import json
import math
import re
import signal
import sys
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil._run import (
    add_verbose_argument,
    check_finite,
    configure_logging,
    finite_or_null,
    output_lock,
    read_json,
    write_json,
)
from polyequil.artifact_response.analysis import DETECTION_SCHEMA
from polyequil.artifact_response.driver import (
    FAST_EVERY,
    FAST_UNTIL,
    PRODUCTION,
    SLOW_EVERY,
    THERMO_TIME,
)
from polyequil.box import Box
from polyequil.conventions import (
    ARTIFACT_SHORT_SEPARATION,
    AUTOCORRELATION_PLATEAU_REPLICAS,
    AUTOCORRELATION_TIME,
    DETECTION_POWER,
    DETECTION_Z,
    POWER_ANALYSIS,
    POWER_ANALYSIS_DRIFT_Z,
    POWER_ANALYSIS_MEASURED,
    POWER_ANALYSIS_SPREAD,
    POWER_ANALYSIS_STAGE,
    POWER_ANALYSIS_WINDOW,
    S_Q_CENTRED,
    S_Q_CENTRED_MIN_PARENTS,
    S_Q_CENTRED_PAIRED,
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
    NO_PLATEAU,
    RESOLVED,
    TOO_SHORT,
    WINDOW_OPEN,
    WINDOW_SENSITIVE,
    AutocorrelationTime,
    autocorrelation_time,
)
from polyequil.power_analysis.driver import MANIFEST, MANIFEST_SCHEMA, STAGE
from polyequil.power_analysis.driver import POWER as POWER  # the report
from polyequil.power_analysis.estimate import (
    critical_value,
    detectable_effect,
    frame_paired_sd,
    frame_window_variance,
    ou_time,
    required_replicas,
    required_window,
)
from polyequil.power_analysis.parents import (
    Parents,
    check_parent_window,
    open_parents,
)
from polyequil.reciprocal import reciprocal_shells
from polyequil.trajectory import TIME_TOLERANCE_IN_STEPS, Trajectory

# ============================================================
# CONSTANTS
# ============================================================

# of POWER; 2 adds parents, tau_source, dense / parents, model.window_status
# and window_reason, and drift_warning_z (D-165, D-250, D-251)
POWER_SCHEMA = 2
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
# A manifest's frames and a log's thermo rows are compared with the files
# before any grid of that size is built (D-174)
TIME_MATCH = 1e-9  # relative, of a window end against a frame time
# below_spacing: sigma_d over this many tau in (0, the largest tau the bound
# allows], geometrically from BRACKET_SPAN of it; the fast end is the
# independent-frames limit to below 1e-6
BRACKET_POINTS = 64
BRACKET_SPAN = 1e-6
AXIS = 2  # of axial_order, as WP8's align operator (z)
K_MIN_MARGIN = 1e-6  # k_max = k_min (1 + margin): the lowest shell only
CONTROL = "zero1 - zero0 control of detection.json"
MODEL_ACCURACY = (
    "approximate: the model's sigma_d (single tau, conventions.WINDOW_VARIANCE) "
    "is exact for one mode; for several it can be too small (a fast mode "
    "decorrelating in a window much shorter than tau_int) or too large (a "
    "window comparable with tau_int), so its power and detectable effect are "
    "approximate in either direction; a measured sigma_d (--detection) has no "
    "such bias"
)
CHAIN_NOTE = (
    "chain-scale: tau_int grows with N (as the Rouse time for R_g^2 and the "
    "MSID at N - 1) and at N = {n} may exceed what this {run_time:g} tau "
    "continuation resolves; unless resolved here, take it from the parent "
    "productions (--parents-from DIR --parent-window T_EQ T1, D-165)"
)
PARENT_NOTE = (
    "chain-scale: tau_int, sd and the model from the parent productions over "
    "[t_eq = {t_eq:g}, {end:g}] tau, every {every:g} tau "
    "(conventions.POWER_ANALYSIS_PARENTS), as the {run_time:g} tau "
    "continuation's own (under dense) is not resolved; the model only for "
    "windows from one parents' spacing on (model.window_status). A tau_int "
    "resolved just above the length rule (conventions.AUTOCORRELATION_TIME) "
    "tends to be low: the runs that pass it are those that underestimate; do "
    "not move t_eq or t1 to obtain resolved"
)
PARENT_WINDOW_REASON = (
    "the window starts below the parents' spacing ({spacing:g} tau): their "
    "tau_int is measured at lags of {spacing:g} tau and more, and the "
    "autocorrelation at shorter lags, which a chain-scale diagnostic's faster "
    "modes dominate, was not measured (D-250); required_window, long after the "
    "branch, is kept"
)
KEPT_KEYS: tuple[str, ...] = ("series", "sd", "tau")  # of the source not chosen
STATUS_NOTES: dict[str, str | None] = {
    RESOLVED: None,
    BELOW_SPACING: "tau_int is below one spacing, the only statement supported "
    "(the model is a bracket over it); sample more often "
    "(polyequil-power-analysis --dump-every, or --thermo-every for the "
    "pressure) to measure it",
    WINDOW_SENSITIVE: "the autocorrelation oscillates: tau(W) swings beyond "
    "Sokal's window, and tau and the block value both overestimate tau_int, "
    "so the value is an upper bound only",
    TOO_SHORT: "the series is too short for its tau_int: run longer",
    NO_PLATEAU: "no replica's block scan has a plateau (fewer than "
    f"{AUTOCORRELATION_PLATEAU_REPLICAS} replicas): the run may be shorter than "
    "tau_int",
    WINDOW_OPEN: "Sokal's window does not close within half the run: "
    "tau_int is longer than the run can measure",
}
MODEL_KEYS: tuple[str, ...] = (
    "status", "reason", "tau_ou", "frames", "window_sd", "sigma_d",
    "detectable_effect", "required_replicas", "required_window",
    "required_window_form", "tau_ou_bracket", "sigma_d_bracket",
    "detectable_effect_bracket", "window_status", "window_reason",
)  # fmt: skip
NOT_COMPUTED = "not_computed"  # model statuses
COMPUTED = "computed"
BRACKET = "bracket"
CENTRED = "centred_s_q0"  # the diagnostic whose paired error has a factor in M
# --effect NAME=DELTA: a plain decimal or exponent number (float() alone also
# reads "1_0" and "nan")
EFFECT_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
# the WP8 production the model sums over (production_grid's defaults)
PRODUCTION_GRID: dict[str, float] = {
    "production": PRODUCTION, "fast_every": FAST_EVERY, "fast_until": FAST_UNTIL,
    "slow_every": SLOW_EVERY, "thermo_every": THERMO_TIME,
}  # fmt: skip
# diagnostics detection.json scores under the same name (its MSID keys,
# msid_short and msid_long, name a separation; _measured maps them)
DETECTED: tuple[str, ...] = ("s0", "centred_s_q0", "rg2", "pressure")
# integer options of detection.json and their least values
DETECTION_COUNTS: dict[str, int] = {
    "short_separation": 1, "long_separation": 1, "segment_bonds": 1, "axis": 0,
}  # fmt: skip

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]

# ============================================================
# PUBLIC API
# ============================================================


def production_grid(
    *,
    production: float = PRODUCTION,
    fast_every: float = FAST_EVERY,
    fast_until: float = FAST_UNTIL,
    slow_every: float = SLOW_EVERY,
) -> FloatArray:
    """Return the frame times of a WP8 artifact production, tau after the branch.

    Frames every ``fast_every`` up to ``fast_until`` and every ``slow_every``
    up to ``production``, t = 0 included, as polyequil-artifacts dumps them
    (its defaults); the test averages these frames, so the model sums over
    them (D-170). ``fast_until = 0`` and ``slow_every = THERMO_TIME`` give
    the thermo rows the pressure is averaged over.

    Parameters
    ----------
    production, fast_every, fast_until, slow_every : float, optional
        tau; positive and finite, except ``fast_until`` >= 0.

    Returns
    -------
    FloatArray
        The times, increasing, from 0.

    Raises
    ------
    ValidationError
        If a time is out of range, or the grid would hold more than 10^7
        frames.

    Examples
    --------
    >>> from polyequil.power_analysis.analysis import production_grid
    >>> grid = production_grid()
    >>> grid.size, float(grid[100]), float(grid[101]), float(grid[-1])
    (391, 100.0, 110.0, 3000.0)
    """
    end = _positive(production, "production")
    fast, slow = (
        _positive(fast_every, "fast_every"),
        _positive(slow_every, "slow_every"),
    )
    until = 0.0 if fast_until == 0 else _positive(fast_until, "fast_until")
    counts = (math.floor(min(until, end) / fast + 1e-9), math.floor(end / slow + 1e-9))
    if sum(counts) > 10**7:
        raise ValidationError(f"the production grid would hold {sum(counts)} frames")
    times = np.concatenate(
        [fast * np.arange(counts[0] + 1), slow * np.arange(counts[1] + 1)]
    )
    times = np.unique(np.round(times, 9))  # a time on both grids once
    return np.asarray(times, dtype=np.float64)


def diagnostic_power(
    samples: ArrayLike,
    *,
    spacing: float,
    grid: ArrayLike | None = None,
    windows: Sequence[tuple[float, float]] = WINDOWS,
    replicas: Sequence[int] = REPLICAS,
    effect: float | None = None,
    z: float = DETECTION_Z,
    power: float = DETECTION_POWER,
    centred: bool = False,
) -> dict[str, Any]:
    """Return tau_int, sigma and the OU power model of one diagnostic, as JSON values.

    tau_int is measured by :func:`~polyequil.observables.autocorrelation_time`
    (``allow_unresolved=True``). Only a :data:`RESOLVED` tau_int is written
    as a value and, converted to the exponential time tau
    (:func:`~polyequil.power_analysis.estimate.ou_time`), passed to the
    Ornstein-Uhlenbeck helpers of :mod:`polyequil.power_analysis.estimate`
    over the frames of ``grid`` in each window. Under ``below_spacing`` the
    model is a bracket of sigma_d over every tau the bound allows; under
    ``window_sensitive`` the measured value is reported as an upper bound
    only; for any other status the model is null, with the status and a
    note. sigma is the single-frame standard deviation across replicas
    (``conventions.POWER_ANALYSIS_SPREAD``).

    Parameters
    ----------
    samples : ArrayLike
        (n, M) series, M >= 2 replicas, as ``TimeResolvedResult.samples``.
    spacing : float
        Time between samples, tau; > 0.
    grid : ArrayLike or None, optional
        Frame times of the production the test averages, increasing from 0;
        default :func:`production_grid`.
    windows : Sequence[tuple[float, float]], optional
        Windows [t0, t1] after the branch, each holding a frame of ``grid``
        but not the one at t = 0, and ending within it. Default ``WINDOWS``.
    replicas : Sequence[int], optional
        Parents M of the detectable-effect table, integers >= 2. Default
        ``REPLICAS``.
    effect : float or None, optional
        A true mean difference delta > 0 to plan for: the parents that detect
        it in each window, and the window (long after the branch, frames
        spaced as the end of ``grid``) that M parents need. Default None.
    z, power : float, optional
        As in :func:`~polyequil.power_analysis.estimate.detectable_effect`.
    centred : bool, optional
        The centred S_Q(0): sigma_d at M is multiplied by sqrt((M - 1) / (M -
        2)), and M = 2 is null (``conventions.S_Q_CENTRED_PAIRED``).

    Returns
    -------
    dict[str, Any]
        ``series`` (spacing, length, replicas), ``sd``, ``tau`` (value,
        error, status, upper_bound, window in lags, drift_z, the block value
        when resolved, note), ``model`` (status, reason, ``tau_ou``, per
        window ``frames``, ``window_sd``, ``sigma_d``, ``detectable_effect``
        per M, ``required_replicas``; ``required_window`` per M; or the
        bracket) and ``model_accuracy``. Strict JSON: a value that could be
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
    >>> entry["model"]["status"], entry["model"]["sigma_d"]
    ('bracket', None)
    """
    step = _positive(spacing, "spacing")
    table = _check_table(windows, replicas, z, power)
    frames = _window_frames(production_grid() if grid is None else grid, table[0])
    delta = None if effect is None else _positive(effect, "effect")
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValidationError(
            f"samples must be (n, M) with at least 2 replicas, got shape {x.shape}"
        )
    result = autocorrelation_time(x, spacing=step, allow_unresolved=True)
    sd = float(np.sqrt(np.mean(np.var(x, axis=1, ddof=1))))
    tau = _tau_entry(result)
    setting = {"counts": table[1], "effect": delta, "z": z, "power": power}
    setting |= {"centred": bool(centred), "spacing": step}
    model = _model(sd, tau, frames, setting)
    model["window_status"] = [model["status"]] * len(frames["times"])
    return {
        "series": {"spacing": step, "length": int(x.shape[0]), "replicas": x.shape[1]},
        "sd": sd,
        "tau": tau,
        "model": model,
        "model_accuracy": MODEL_ACCURACY,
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
    parents_from: str | Path | None = None,
    parent_window: Sequence[float] | None = None,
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
    parents_from, parent_window : optional
        As in :func:`analyse`: both or neither.

    Returns
    -------
    dict[str, Any]
        The options, as power_options.json records them.

    Raises
    ------
    ValidationError
        If an option is out of range, or only one of ``parents_from`` and
        ``parent_window`` is given; the message names it.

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
        len(separations) == 0 or not all(_is_count(n, 1) for n in separations)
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
    window = _parent_options(parents_from, parent_window)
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
        "parents_from": None if parents_from is None else str(parents_from),
        "parent_window": window,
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
    parents_from: str | Path | None = None,
    parent_window: Sequence[float] | None = None,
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
    parents_from : str | Path or None, optional
        The run set (or a copy) holding the productions the continuations
        branched from: the chain-scale diagnostics (``scale`` "chain") are
        measured there (:func:`~polyequil.power_analysis.parents.open_parents`,
        ``conventions.POWER_ANALYSIS_PARENTS``). Needs ``parent_window``.
    parent_window : Sequence[float] or None, optional
        (t_eq, t1), tau, of the parent productions: t_eq, from when the set
        is equilibrated, is never assumed. Its frames must be uniformly
        spaced. Needs ``parents_from``.

    Returns
    -------
    dict[str, Any]
        The content of power.json: the set, model, temperature, replicas,
        frame grid, options, separations, conventions (AUTOCORRELATION_TIME,
        POWER_ANALYSIS, WINDOW_VARIANCE, POWER_ANALYSIS_STAGE), the critical
        value t_c of each M, ``diagnostics`` (each :func:`diagnostic_power`
        plus ``scale``, ``note``, ``effect``, ``measured``, ``preferred``:
        "measured", "model" or null, ``tau_source``: "dense" or "parents",
        and for "parents" ``dense``, the continuation's series, sd and
        tau), ``parents`` (null, or the productions, window, frame grid and
        convention), ``not_analysed`` with reasons, and ``warnings`` (a
        drift beyond the critical value).

    Raises
    ------
    ValidationError
        If an option is out of range, the set has no manifest (or several and
        no ``temperature``), the manifest or detection.json is inconsistent
        as above, the parent productions are not the manifest's (another
        set, a missing file, another N or timestep, an unrecorded
        restart_sha256) or their window is not uniform, the directory is in
        use, or every diagnostic is constant.
    FormatError
        If a trajectory is not a readable HDF5 file, a log has no thermo
        block or no ``time`` or ``press`` column, or a parent's dump or data
        file cannot be read.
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
        parents_from=parents_from, parent_window=parent_window,
    )  # fmt: skip
    found = None if detection is None else _read_detection(Path(detection))
    root = Path(set_dir)
    out = _manifest_directory(root, temperature)
    manifest, digest = _read_manifest(out)
    ensemble = _ensemble(root, manifest)
    plan = _plan(options, ensemble)
    measured = {} if found is None else _measured(found, plan, options, manifest)
    pressure = _pressure(root, manifest)
    # the parents' dumps are converted here, never into the set (D-165)
    with tempfile.TemporaryDirectory(prefix="polyequil-parents-") as scratch:
        parents = _parents(options, manifest, ensemble, scratch)
        with output_lock(out):
            write_json(out / OPTIONS, options, strict=True)
            (out / POWER).unlink(missing_ok=True)  # a failure leaves no report
            series = _series(ensemble, plan, execution) | {"pressure": pressure}
            chain = _parent_series(parents, plan, execution)
            report = _report(root, out, manifest, options, plan) | {
                "manifest_sha256": digest
            }
            report |= _diagnostics(series, plan, options, manifest, measured, chain)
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
        [--parents-from DIR --parent-window T_EQ T1] [--jobs J]``; None
        reads ``sys.argv``. ``--jobs`` above 1 evaluates
        in that many worker processes, with a result bit-identical to the
        serial one.

    Raises
    ------
    SystemExit
        With code 2 for a usage error, with code 1 if :func:`analyse`
        refuses the set or fails (any package error, or an OSError), the
        reason printed to stderr, and with 143 on SIGTERM, after the
        temporary directory of the parents is removed (D-252).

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
    configure_logging(a.verbose)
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
    # SIGTERM (scancel, a time limit) unwinds, so the scratch is removed (D-252)
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        report = analyse(
            a.set, temperature=a.temperature, separations=a.separations,
            k_fit=a.k_fit, axis=a.axis, segment_bonds=a.segment_bonds,
            windows=[tuple(w) for w in a.windows or WINDOWS],
            replicas=a.replicas, effects=dict(a.effects), z=a.z, power=a.power,
            detection=a.detection, execution=execution,
            parents_from=a.parents_from, parent_window=a.parent_window,
        )  # fmt: skip
    except (PolyequilError, OSError) as exc:
        print(f"{a.set}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
    finally:
        signal.signal(signal.SIGTERM, previous)
    print_report(report)


def print_report(report: Mapping[str, Any]) -> None:
    """Print one line per diagnostic of a power.json report, then its notes."""
    for name, entry in report["diagnostics"].items():
        tau = entry["tau"]
        if tau["value"] is not None:
            text = f"tau_int = {tau['value']:.4g} +- {tau['error']:.2g} tau"
        else:
            text = f"tau_int {tau['status']}"
        if entry.get("tau_source") == "parents":  # absent before schema 2
            text += " (parents)"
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


def _terminate(signum: int, frame: object) -> NoReturn:
    """Turn a signal into SystemExit(128 + signum), so context managers run."""
    raise SystemExit(128 + signum)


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
    ap.add_argument(
        "--parents-from", type=Path, metavar="DIR",
        help="the run set holding the parent productions: measure the "
        "chain-scale diagnostics there (needs --parent-window)",
    )  # fmt: skip
    ap.add_argument(
        "--parent-window", nargs=2, type=float, metavar=("T_EQ", "T1"),
        help="the parents' window, tau, from their equilibration time T_EQ; its "
        "frames must be uniformly spaced",
    )  # fmt: skip
    ap.add_argument("--z", type=float, default=DETECTION_Z)
    ap.add_argument("--power", type=float, default=DETECTION_POWER)
    ap.add_argument(
        "--jobs", type=int, default=1,
        help="worker processes of the evaluations (default: 1, serial)",
    )  # fmt: skip
    add_verbose_argument(ap)
    return ap


def _effect(text: str) -> tuple[str, float]:
    """Parse ``NAME=DELTA`` of --effect."""
    name, sign, value = text.partition("=")
    plain = EFFECT_NUMBER.fullmatch(value.strip()) is not None
    delta = float(value) if plain else math.nan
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


def _parent_options(
    parents_from: str | Path | None, parent_window: Sequence[float] | None
) -> list[float] | None:
    """Return the parent window as JSON once both options are given, or neither."""
    if parents_from is None and parent_window is None:
        return None
    if parent_window is None:
        raise ValidationError(
            f"t_eq is not recorded: --parents-from {parents_from} needs "
            "--parent-window T_EQ T1, the parents' window from the time T_EQ the "
            "set is equilibrated, a per-set choice that is never assumed"
        )
    if parents_from is None:
        raise ValidationError(
            "--parent-window (parent_window) needs --parents-from, the run set "
            "holding the parent productions"
        )
    return list(check_parent_window(parent_window))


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
        "upper_bound": _upper_bound(result),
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


def _window_frames(grid: ArrayLike, windows: FloatArray) -> dict[str, Any]:
    """Return the grid's frame times in each window and its final spacing.

    Raises unless the grid increases from t = 0 and every window ends within
    it, holds a frame and not the frame at t = 0 (as WP8's windows).
    """
    times = np.asarray(grid, dtype=np.float64)
    if (
        times.ndim != 1 or times.size < 2 or times[0] != 0.0
        or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0)
    ):  # fmt: skip
        raise ValidationError("the production grid must increase from t = 0")
    slack = TIME_MATCH * float(times[-1])
    found = []
    for t0, t1 in windows:
        if t1 > times[-1] + slack:
            raise ValidationError(
                f"window [{t0:g}, {t1:g}] ends after the production ({times[-1]:g})"
            )
        if t0 <= slack:
            raise ValidationError(
                f"window [{t0:g}, {t1:g}] holds the frame at t = 0, the branch "
                "point, which the paired test never scores"
            )
        inside = times[(times >= t0 - slack) & (times <= t1 + slack)]
        if inside.size == 0:
            raise ValidationError(
                f"window [{t0:g}, {t1:g}] holds no frame of the production grid"
            )
        found.append(inside)
    return {"times": found, "spacing": float(times[-1] - times[-2])}


def _factor(m: int, centred: bool) -> float | None:
    """Return the factor of sigma_d at M: 1, or the centred S_Q(0)'s (None at M = 2)."""
    if not centred:
        return 1.0
    if m < S_Q_CENTRED_MIN_PARENTS:
        return None
    return math.sqrt((m - 1) / (m - 2))


def _table(sigma_d: Sequence[float], setting: Mapping[str, Any]) -> dict[str, Any]:
    """Return the detectable effect of each window at each M (null where unscored)."""
    out: dict[str, Any] = {}
    for m in setting["counts"]:
        f = _factor(m, setting["centred"])
        out[str(m)] = [
            None if f is None
            else detectable_effect(s * f, m, z=setting["z"], power=setting["power"])
            for s in sigma_d
        ]  # fmt: skip
    return out


def _upper_bound(result: AutocorrelationTime) -> float | None:
    """Return what bounds tau_int from above: the spacing, or an oscillating tau."""
    if result.status == BELOW_SPACING:
        return float(result.spacing)
    if result.status == WINDOW_SENSITIVE:
        return float(result.tau.value)
    return None


def _model(
    sd: float,
    tau: Mapping[str, Any],
    frames: Mapping[str, Any],
    setting: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the OU model of a resolved tau_int, a bracket, or nulls."""
    model: dict[str, Any] = dict.fromkeys(MODEL_KEYS)
    model["frames"] = [t.size for t in frames["times"]]
    if tau["status"] == BELOW_SPACING:
        return model | _bracket(sd, float(tau["upper_bound"]), frames, setting)
    if tau["value"] is None:
        return model | {
            "status": NOT_COMPUTED,
            "reason": f"tau_int is {tau['status']}, not resolved: the model needs "
            "a measured decorrelation time and is never extrapolated",
        }
    tau_ou = ou_time(float(tau["value"]), setting["spacing"])
    sigma_d = [frame_paired_sd(sd, tau_ou, t) for t in frames["times"]]
    model |= {
        "status": COMPUTED,
        "tau_ou": tau_ou,
        "window_sd": [
            math.sqrt(frame_window_variance(sd, tau_ou, t)) for t in frames["times"]
        ],
        **_effects(sigma_d, setting),
        "required_window_form": POWER_ANALYSIS_WINDOW,
    }
    effect = setting["effect"]
    if effect is not None:
        model["required_window"] = {}
        for m in setting["counts"]:
            f = _factor(m, setting["centred"])
            compute = partial(
                required_window, effect, sd * (f or 1.0), tau_ou, m,
                z=setting["z"], power=setting["power"], spacing=frames["spacing"],
            )  # fmt: skip
            model["required_window"][str(m)] = (
                _unscored(m) if f is None else _guarded(compute)
            )
    return model


def _bracket(
    sd: float, bound: float, frames: Mapping[str, Any], setting: Mapping[str, Any]
) -> dict[str, Any]:
    """Return sigma_d's bracket over every tau with tau_int below ``bound``.

    tau_int < spacing means tau < ou_time(spacing, spacing) = 0.910 spacing;
    sigma_d is scanned over (0, that], its fast end the independent-frames
    limit sd sqrt(2 / n).
    """
    top = ou_time(bound, setting["spacing"])
    taus = np.geomspace(BRACKET_SPAN * top, top, BRACKET_POINTS)
    pairs = []
    for t in frames["times"]:
        values = [frame_paired_sd(sd, float(tau), t) for tau in taus]
        pairs.append([min(values), max(values)])
    ends = {key: _table([p[j] for p in pairs], setting) for j, key in enumerate("lh")}
    return {
        "status": BRACKET,
        "reason": f"tau_int is {BELOW_SPACING} (< {bound:g}): sigma_d is "
        f"bracketed over every exponential time tau in (0, {top:.4g}] it allows",
        "tau_ou_bracket": [0.0, top],
        "sigma_d_bracket": pairs,
        "detectable_effect_bracket": {
            m: [
                None if lo is None else [lo, hi]
                for lo, hi in zip(ends["l"][m], ends["h"][m], strict=True)
            ]
            for m in ends["l"]
        },
    }


def _effects(sigma_d: Sequence[float], setting: Mapping[str, Any]) -> dict[str, Any]:
    """Return sigma_d, the detectable effect per M, and the parents for an effect."""
    needed = None
    if setting["effect"] is not None:
        needed = [_replicas_needed(s, setting) for s in sigma_d]
    return {
        "sigma_d": list(sigma_d),
        "detectable_effect": _table(sigma_d, setting),
        "required_replicas": needed,
    }


def _replicas_needed(sigma_d: float, setting: Mapping[str, Any]) -> dict[str, Any]:
    """Return the fewest parents that detect the effect, with the centred factor.

    The factor falls with M, so the centred answer is at least the plain
    one (and 3); it is found by stepping up from there.
    """
    z, power, effect = setting["z"], setting["power"], setting["effect"]
    plain = _guarded(
        partial(
            required_replicas, effect, sigma_d, z=z, power=power,
            max_replicas=MAX_REPLICAS,
        )
    )  # fmt: skip
    if not setting["centred"] or plain["value"] is None:
        return plain
    for m in range(max(int(plain["value"]), S_Q_CENTRED_MIN_PARENTS), MAX_REPLICAS + 1):
        f = _factor(m, True)
        assert f is not None, "m >= S_Q_CENTRED_MIN_PARENTS"
        if detectable_effect(sigma_d * f, m, z=z, power=power) <= effect:
            return {"value": m, "status": None}
    return {
        "value": None,
        "status": f"even max_replicas = {MAX_REPLICAS} parents do not detect "
        f"effect {effect} with the centred factor",
    }


def _unscored(m: int) -> dict[str, Any]:
    """Return the null entry of the centred S_Q(0) below S_Q_CENTRED_MIN_PARENTS."""
    return {
        "value": None,
        "status": f"not scored at M = {m} < {S_Q_CENTRED_MIN_PARENTS}: the "
        "centred contributions share <q> (conventions.S_Q_CENTRED_PAIRED)",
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


def _read_manifest(out: Path) -> tuple[dict[str, Any], str]:
    """Return the manifest and the SHA-256 of its bytes; raise unless schema 1.

    The bytes are read once, so the digest is that of the manifest analysed
    (D-168).
    """
    path = out / MANIFEST
    try:
        raw = path.read_bytes()
        manifest = json.loads(raw)
    except (OSError, ValueError):
        manifest = None
    if not isinstance(manifest, dict):
        raise ValidationError(f"{path} is missing or not a JSON object")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValidationError(
            f"{path}: schema {manifest.get('schema')!r}, this reads {MANIFEST_SCHEMA}"
        )
    for key in ("trajectories", "logs", "parents", "frames", "timestep", "options"):
        if key not in manifest:
            raise ValidationError(f"{path} has no {key!r}")
    check_finite(manifest, str(path))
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
    for listed, log in zip(manifest["trajectories"], manifest["logs"], strict=True):
        if PurePosixPath(log).parent != PurePosixPath(listed).parent:
            raise ValidationError(
                f"{path}: log {log!r} is not in the run directory of its "
                f"trajectory {listed!r}: the logs must follow the replicas (D-174)"
            )
    return manifest, hashlib.sha256(raw).hexdigest()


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
        # the count first: the grid is built only at the file's size (D-174)
        grid = (
            None
            if times.size != frames["count"]
            else _grid(frames["first"], frames["every"], times.size)
        )
        if grid is None or not np.allclose(times, grid, rtol=0.0, atol=tolerance):
            raise ValidationError(
                f"{path}: its {times.size} frames are not on the manifest's grid "
                f"({frames['count']} frames every {frames['every']:g} from "
                f"{frames['first']:g})"
            )
        opened.append(trajectory)
    return TrajectoryEnsemble(opened)


def _grid(first: float, every: float, count: int) -> FloatArray:
    """Return ``count`` times from ``first``, ``every`` apart."""
    return np.asarray(first + every * np.arange(count), dtype=np.float64)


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
    *,
    times: FloatArray | None = None,
    names: Collection[str] | None = None,
) -> dict[str, FloatArray]:
    """Return each frame diagnostic's series, (T, M), one replica per column.

    ``times`` (default every frame) and ``names`` (default every frame
    diagnostic of the plan) select what is evaluated: the parents give the
    chain-scale ones in their window (D-165).
    """
    wanted = set(plan["scales"] if names is None else names) & set(plan["scales"])
    run: dict[str, Any] = {"execution": execution, "retain_samples": True}
    run["times"] = None if times is None else times.tolist()

    def samples(observable: Callable[..., Any], **parameters: Any) -> FloatArray:
        result = ensemble.evaluate(observable, **run, **parameters)
        assert result.samples is not None, "evaluated with retain_samples=True"
        return np.asarray(result.samples, dtype=np.float64)

    out = {}
    if "s_kmin" in wanted:
        out["s_kmin"] = samples(structure_factor, k_max=plan["k_max"])[..., 0]
    if "s0" in wanted:
        out["s0"] = samples(
            small_k_limit, frame_observable=structure_factor, k_fit=plan["k_fit"]
        )[..., 0]
    if wanted & {"centred_s_q0", "axial_order"}:
        bonds = plan["segment_bonds"]
        order = ensemble.evaluate(order_tensor, segment_bonds=bonds, **run)
        a = plan["axis"]
        out["axial_order"] = np.asarray(order.samples, dtype=np.float64)[..., a, a]
    if "centred_s_q0" in wanted:
        n_segments = ensemble.topology.pairs_at_separation(bonds)[0]
        centred = centred_orientational_fluctuation(order, n_segments=n_segments.size)
        out["centred_s_q0"] = np.asarray(centred.samples, dtype=np.float64)
    separations = [n for n in plan["separations"] if f"msid_n{n}" in wanted]
    if separations:
        chain = samples(msid, separations=separations)
        for j, n in enumerate(separations):
            out[f"msid_n{n}"] = chain[..., j]
    if "rg2" in wanted:
        out["rg2"] = samples(radius_of_gyration)
    return {name: x for name, x in out.items() if name in wanted}


def _parents(
    options: Mapping[str, Any],
    manifest: Mapping[str, Any],
    ensemble: TrajectoryEnsemble,
    scratch: str,
) -> Parents | None:
    """Return the parent productions over their window, or None without them."""
    if options["parents_from"] is None:
        return None
    return open_parents(
        options["parents_from"], manifest, window=options["parent_window"],
        topology=ensemble.topology, scratch=scratch,
    )  # fmt: skip


def _parent_series(
    parents: Parents | None,
    plan: Mapping[str, Any],
    execution: ExecutionPolicy | None,
) -> dict[str, Any] | None:
    """Return the chain-scale series of the parents, their spacing and record."""
    if parents is None:
        return None
    names = [name for name, scale in plan["scales"].items() if scale == "chain"]
    series = _series(
        parents.ensemble, plan, execution, times=parents.times, names=names
    )
    record = parents.record | {"diagnostics": sorted(series)}
    return {"series": series, "spacing": parents.spacing, "record": record}


def _pressure(root: Path, manifest: Mapping[str, Any]) -> FloatArray:
    """Return the pressure of every log on the manifest's thermo grid, (rows, M)."""
    every = float(manifest["options"]["thermo_every"])
    frames = manifest["frames"]
    last = float(frames["first"]) + float(frames["every"]) * (frames["count"] - 1)
    rows = math.floor(last / every + 1e-9) + 1  # thermo lines up to the last frame
    tolerance = TIME_TOLERANCE_IN_STEPS * float(manifest["timestep"])
    columns = []
    for listed in manifest["logs"]:
        path = root / listed
        if not path.is_file():
            raise ValidationError(f"{path} does not exist")
        thermo = read_log(path)
        missing = [c for c in ("time", "press") if c not in thermo]
        if missing:
            raise FormatError(f"{path}: no thermo column {', '.join(missing)}")
        time = thermo["time"]
        # the count first: the grid is built only at the log's size (D-174)
        grid = None if time.size != rows else _grid(frames["first"], every, rows)
        if grid is None or not np.allclose(time, grid, rtol=0.0, atol=tolerance):
            raise ValidationError(
                f"{path}: its {time.size} thermo rows are not on the manifest's "
                f"grid ({rows} rows every {every:g})"
            )
        columns.append(np.asarray(thermo["press"], dtype=np.float64))
    return np.column_stack(columns)


def _read_detection(path: Path) -> dict[str, Any]:
    """Return a detection.json of WP8; raise unless it has what this reads.

    Every refusal is a ValidationError that names the file (D-166, D-167);
    the control entries are checked as they are read (:func:`_control_errors`).
    """
    record = read_json(path)
    where = f"the detection file {path}"
    if record is None:
        raise ValidationError(f"{where} is missing or not a JSON object")
    if record.get("schema") != DETECTION_SCHEMA:
        raise ValidationError(
            f"{where}: schema {record.get('schema')!r}, this reads {DETECTION_SCHEMA}"
        )
    for key in ("parents", "windows", "operators", "options"):
        if key not in record:
            raise ValidationError(f"{where} has no {key!r}")
    check_finite(record, where)
    parents = record["parents"]
    if not isinstance(parents, list) or len(parents) < 2:
        raise ValidationError(f"{where}: needs at least 2 parents, got {parents!r}")
    try:
        windows = np.array(record["windows"], dtype=np.float64)
    except (TypeError, ValueError):
        windows = np.zeros(0)
    if windows.ndim != 2 or windows.shape[1:] != (2,) or windows.shape[0] == 0:
        raise ValidationError(f"{where}: windows must be [t0, t1] pairs")
    options = record["options"] if isinstance(record["options"], dict) else {}
    for key, least in DETECTION_COUNTS.items():
        if not _is_count(options.get(key), least):
            raise ValidationError(f"{where}: options has no int {key!r} >= {least}")
    k_fit = options.get("k_fit")
    if k_fit is not None:
        _positive(k_fit, f"{where}: options k_fit")
    operators = record["operators"]
    if not isinstance(operators, dict) or not all(
        isinstance(o, dict) and isinstance(o.get("diagnostics"), dict)
        for o in operators.values()
    ):
        raise ValidationError(
            f"{where}: operators must be objects, each with an object of diagnostics"
        )
    return record | {"path": str(path)}


def _check_detection(
    record: Mapping[str, Any],
    plan: Mapping[str, Any],
    options: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> None:
    """Raise unless detection.json scored this set's model, T, N and options (D-172).

    k_fit is compared only when this analysis fits S0 (with --k-fit).
    """
    found = record["options"]
    n = plan["chain_length"]
    if found["long_separation"] != n - 1:
        raise ValidationError(
            f"{record['path']} scores chains of N = {found['long_separation'] + 1} "
            f"(long separation {found['long_separation']}), but this set's "
            f"separation N - 1 is {n - 1}"
        )
    pairs = {
        "model": (record.get("model"), manifest.get("model")),
        "temperature": (record.get("temperature"), manifest.get("temperature")),
        "segment_bonds": (found["segment_bonds"], options["segment_bonds"]),
        "axis": (found["axis"], options["axis"]),
    }
    if options["k_fit"] is not None:
        pairs["k_fit"] = (found.get("k_fit"), options["k_fit"])
    for key, (theirs, ours) in pairs.items():
        numbers = all(
            isinstance(v, int | float) and not isinstance(v, bool)
            for v in (theirs, ours)
        )
        same = (
            abs(float(theirs) - float(ours)) <= TIME_MATCH * max(1.0, abs(float(ours)))
            if numbers
            else theirs == ours
        )
        if not same:
            raise ValidationError(
                f"{record['path']} was scored with {key} = {theirs!r}, this analysis "
                f"has {key} = {ours!r}: its sigma_d is not of these diagnostics"
            )


def _measured(
    record: Mapping[str, Any],
    plan: Mapping[str, Any],
    options: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return each diagnostic's measured sigma_d from detection.json's control.

    sigma_d = (paired s.e. of zero1 - zero0) sqrt(M), per window, from the
    first operator that scored the diagnostic; the centred S_Q(0)'s s.e. is
    first divided by its factor at the detection's M
    (``conventions.POWER_ANALYSIS_MEASURED``).
    """
    _check_detection(record, plan, options, manifest)
    found = record["options"]
    n = plan["chain_length"]
    names = {key: key for key in DETECTED}
    names |= {"msid_short": f"msid_n{found['short_separation']}"}
    names |= {"msid_long": f"msid_n{n - 1}", "axial_order": "axial_order"}
    m = len(record["parents"])
    out = {}
    for key, name in names.items():
        errors = _control_errors(record, key)
        if name not in plan["scales"] or errors is None:
            continue
        unbias = 1.0 if name != CENTRED else math.sqrt((m - 2) / (m - 1))
        sigma_d = [e * math.sqrt(m) * unbias for e in errors]
        effect = options["effects"].get(name)
        setting = {
            "counts": options["replicas"], "effect": effect, "z": options["z"],
            "power": options["power"], "centred": name == CENTRED,
        }  # fmt: skip
        out[name] = {
            "source": CONTROL,
            "replicas": m,
            "windows": record["windows"],
            "sigma_d_relative_uncertainty": 1.0 / math.sqrt(2.0 * (m - 1)),
            **_effects(sigma_d, setting),
        }
    return out


def _control_errors(record: Mapping[str, Any], key: str) -> list[float] | None:
    """Return the control's paired s.e. per window of the first operator scoring key.

    Raises a ValidationError naming the file and the diagnostic for an entry
    that is not as WP8 writes it (D-167).
    """
    where = f"{record['path']}: {key}"
    for operator in record["operators"].values():
        entry = operator["diagnostics"].get(key)
        if not isinstance(entry, dict) or entry.get("status") != "scored":
            continue
        try:
            errors = entry["difference"]["error"][0]
        except (KeyError, IndexError, TypeError):
            errors = None
        if not isinstance(errors, list) or len(errors) != len(record["windows"]):
            count = len(errors) if isinstance(errors, list) else "no"
            raise ValidationError(
                f"{where} has {count} control errors for {len(record['windows'])} "
                f"windows (its difference's error must hold one per window)"
            )
        return [_positive(e, f"{where} control error") for e in errors]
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
        "options": dict(options),
        "production_grid": PRODUCTION_GRID,
        "separations": plan["separations"],
        "conventions": {
            "autocorrelation_time": AUTOCORRELATION_TIME,
            "power_analysis": POWER_ANALYSIS,
            "spread": POWER_ANALYSIS_SPREAD,
            "window_variance": WINDOW_VARIANCE,
            "required_window": POWER_ANALYSIS_WINDOW,
            "measured": POWER_ANALYSIS_MEASURED,
            "s_q_centred": S_Q_CENTRED,
            "s_q_centred_paired": S_Q_CENTRED_PAIRED,
            "stage": POWER_ANALYSIS_STAGE,
        },
        "drift_warning_z": POWER_ANALYSIS_DRIFT_Z,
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
    parents: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return every diagnostic's entry, those not analysed, and the warnings.

    A diagnostic's model sums over the frames of the WP8 production, the
    pressure's over its thermo rows (``PRODUCTION_GRID``). A chain-scale
    diagnostic with ``parents`` (:func:`_parent_series`) keeps the
    continuation's entry if its tau_int is resolved, else takes the
    parents' (:func:`_chosen`, D-250). A refusal names the diagnostic.
    """
    notes = _notes(plan, manifest, parents)
    entries, skipped, warnings = {}, {}, []
    for name, scale in plan["scales"].items():
        entry = _chosen(name, series, parents, manifest, options)
        if entry is None:
            skipped[name] = "constant over every replica and frame: no decorrelation"
            continue
        found = measured.get(name)
        preferred = "model" if entry["model"]["status"] == COMPUTED else None
        from_parents = entry["tau_source"] == "parents"
        entry |= {
            "scale": scale,
            "note": None if scale != "chain" else notes[1 if from_parents else 0],
            "effect": options["effects"].get(name),
            "measured": found,
            "preferred": "measured" if found is not None else preferred,
        }
        where = "parent window" if from_parents else "continuation"
        drift = entry["tau"]["drift_z"]
        warning = None if drift is None else _drift_warning(name, drift, where)
        warnings += [w for w in (warning, _disagreement(name, entry, options)) if w]
        entries[name] = entry
    if not entries:
        raise ValidationError(
            f"every diagnostic is constant over every replica and frame ({skipped}); "
            "the trajectories repeat one frame"
        )
    record = None if parents is None else parents["record"]
    return {
        "diagnostics": entries, "not_analysed": skipped, "warnings": warnings,
        "parents": record,
    }  # fmt: skip


def _chosen(
    name: str,
    series: Mapping[str, FloatArray],
    parents: Mapping[str, Any] | None,
    manifest: Mapping[str, Any],
    options: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return a diagnostic's entry from its tau_int source, or None if constant.

    The continuation's entry, unless the parents measure the diagnostic and
    the continuation's tau_int is not resolved (D-250): a resolved tau_int
    of the continuation samples the short lags the WP8 windows need. The
    entry not chosen is kept under ``parents`` or ``dense`` (series, sd,
    tau).
    """
    x = series[name]
    dense = None
    if np.ptp(x) != 0.0:
        dense = _entry(name, x, _spacing(name, manifest), options)
    if parents is None or name not in parents["series"]:
        return None if dense is None else dense | {"tau_source": "dense"}
    y = parents["series"][name]
    other = None
    if np.ptp(y) != 0.0:
        other = _entry(name, y, parents["spacing"], options)
        other["model"] = _on_parent_grid(
            other["model"], options["windows"], parents["spacing"]
        )
    if dense is not None and (other is None or dense["tau"]["status"] == RESOLVED):
        return dense | {"tau_source": "dense", "parents": _kept(other)}
    if other is None:
        return None
    return other | {"tau_source": "parents", "dense": _kept(dense)}


def _kept(entry: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return the series, sd and tau of the entry not chosen, for comparison."""
    return None if entry is None else {key: entry[key] for key in KEPT_KEYS}


def _on_parent_grid(
    model: dict[str, Any], windows: Sequence[Sequence[float]], spacing: float
) -> dict[str, Any]:
    """Return a parents' model, not computed in windows below their spacing.

    The parents' tau_int is measured at lags of ``spacing`` and more; a
    window [t0, t1] with t0 < spacing sums the autocorrelation at shorter
    lags, which a single exponential gets wrong for a sum of modes (2x too
    small a sigma_d for the MSID at N - 1 of a Rouse chain in [1, 10] tau;
    D-250).
    """
    if model["status"] not in (COMPUTED, BRACKET):
        return model
    below = [w for w, (t0, _) in enumerate(windows) if t0 < spacing * (1 - TIME_MATCH)]
    for w in below:
        for key in ("window_sd", "sigma_d", "required_replicas", "sigma_d_bracket"):
            if isinstance(model[key], list):
                model[key][w] = None
        for key in ("detectable_effect", "detectable_effect_bracket"):
            for table in (model[key] or {}).values():
                table[w] = None
        model["window_status"][w] = NOT_COMPUTED
    if below:
        model["window_reason"] = PARENT_WINDOW_REASON.format(spacing=spacing)
    if all(status == NOT_COMPUTED for status in model["window_status"]):
        model["status"] = NOT_COMPUTED
        model["reason"] = model["window_reason"]
    return model


def _drift_warning(name: str, drift: float, where: str) -> str | None:
    """Return the warning of a drift at or beyond POWER_ANALYSIS_DRIFT_Z (D-251)."""
    if abs(drift) < POWER_ANALYSIS_DRIFT_Z:
        return None
    return (
        f"{name}: second- minus first-half drift_z = {drift:.3g}, |drift_z| >= "
        f"{POWER_ANALYSIS_DRIFT_Z:g} (conventions.POWER_ANALYSIS_DRIFT_Z): the "
        f"{where} may not be stationary"
    )


def _disagreement(
    name: str, entry: Mapping[str, Any], options: Mapping[str, Any]
) -> str | None:
    """Return a warning if both sources' tau_int resolve and differ beyond z errors."""
    other = entry.get("parents") or entry.get("dense")
    if other is None or other["tau"]["status"] != RESOLVED:
        return None
    if entry["tau"]["status"] != RESOLVED:
        return None
    pair = [entry["tau"], other["tau"]]
    if entry["tau_source"] == "parents":
        pair.reverse()
    (a, ea), (b, eb) = ((t["value"], t["error"]) for t in pair)
    if abs(a - b) <= options["z"] * math.hypot(ea, eb):
        return None
    return (
        f"{name}: tau_int of the continuation ({a:.4g} +- {ea:.2g} tau) and of "
        f"the parents ({b:.4g} +- {eb:.2g} tau) differ by more than "
        f"{options['z']:g} combined errors: the decay may have several modes"
    )


def _notes(
    plan: Mapping[str, Any],
    manifest: Mapping[str, Any],
    parents: Mapping[str, Any] | None,
) -> tuple[str, str | None]:
    """Return the note of a chain-scale entry: (dense, parents)."""
    frames = manifest["frames"]
    run_time = float(frames["every"]) * (frames["count"] - 1)
    dense = CHAIN_NOTE.format(n=plan["chain_length"], run_time=run_time)
    if parents is None:
        return dense, None
    record = parents["record"]
    found = PARENT_NOTE.format(
        t_eq=record["t_eq"], end=record["window"][1], every=record["grid"]["every"],
        run_time=run_time,
    )  # fmt: skip
    return dense, found


def _spacing(name: str, manifest: Mapping[str, Any]) -> float:
    """Return the continuation's spacing of a diagnostic: thermo or frames."""
    if name == "pressure":
        return float(manifest["options"]["thermo_every"])
    return float(manifest["frames"]["every"])


def _entry(
    name: str, x: FloatArray, spacing: float, options: Mapping[str, Any]
) -> dict[str, Any]:
    """Return :func:`diagnostic_power` of one series; a refusal names it."""
    pressure = name == "pressure"
    grid = _thermo_grid() if pressure else production_grid()
    try:
        return diagnostic_power(
            x, spacing=spacing, grid=grid, windows=options["windows"],
            replicas=options["replicas"], effect=options["effects"].get(name),
            z=options["z"], power=options["power"], centred=name == CENTRED,
        )  # fmt: skip
    except ValidationError as exc:
        raise ValidationError(f"{name}: {exc}") from exc


def _thermo_grid() -> FloatArray:
    """Return the times of the production's thermo rows, the pressure's grid."""
    return production_grid(fast_until=0.0, slow_every=THERMO_TIME)


if __name__ == "__main__":
    main()
