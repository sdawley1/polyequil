"""
Score the branched artifact runs of WP8 and find each diagnostic's lambda*.

Every artifact level and both lambda = 0 branches grow from the same M parent
frames (``polyequil.artifact_response``), so the branches of one parent share
its slow conformation. Each diagnostic is therefore scored by the per-parent
differences from the first lambda = 0 branch, ``zero0``
(:func:`polyequil.indices.paired_estimate`), and the second, ``zero1``, is
the false-positive control (``conventions.ARTIFACT_CONTROL``,
``conventions.DETECTION_PAIRED_SCORE``). The score is then a paired t
statistic with M - 1 degrees of freedom, and a factor or offset that every
branch of a parent shares, such as a response measured once (kappa_T, chi),
cancels from it (DEFECTS.md D-060). lambda* is in nominal lambda.

:func:`analyse` reads the manifest ``artifacts.json`` that the run driver
writes and scores, per operator and per time window, S0, the centred
S_Q(0), the signed order q_aa along the align axis (``align`` only: it is
the one diagnostic first order in the align lambda, since centring removes
the mean order and chain sizes change as lambda^2), the MSID at a short
separation and at N - 1, R_g^2 and, where the manifest lists logs, the
pressure, into ``detection.json``. X_rho and X_Q
are not scored separately: the paired score is unchanged when every branch
is divided by one positive response, so they are aliases of S0 and the
centred S_Q(0). The density is constant by construction in NVT (the
operators keep the volume). g(r) is scored on request (``g_r``) by the
``max-|t|`` rule for vector diagnostics (:func:`paired_vector_detection`,
:mod:`polyequil.artifact_response.vector`; a prototype with provisional
defaults).

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import itertools
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil._arrays import frozen_array
from polyequil._run import (
    add_verbose_argument,
    check_finite,
    configure_logging,
    non_finite,
    read_json,
    write_json,
)
from polyequil.artifact_response._manifest import (
    CONTROL,
    LEVEL,
    MANIFEST,
    MANIFEST_SCHEMA,
    REFERENCE,
    ROLES,
    branch_name,
)
from polyequil.artifact_response.vector import (
    bonferroni_critical,
    max_abs_t,
    sign_flip_critical,
    sign_flip_level,
    sign_flip_min_parents,
)
from polyequil.box import Box
from polyequil.conventions import (
    ARTIFACT_CONTROL,
    ARTIFACT_G_R,
    ARTIFACT_G_R_MIN_PAIRS,
    ARTIFACT_SHORT_SEPARATION,
    AXIAL_ORDER,
    DETECTION_PAIRED_SCORE,
    DETECTION_THRESHOLD,
    DETECTION_VECTOR_SCORE,
    DETECTION_Z,
    MEAN_ORDER_SQUARED,
    PAIRED_ESTIMATE,
    S_Q_CENTRED,
    S_Q_CENTRED_MIN_PARENTS,
    S_Q_CENTRED_PAIRED,
    SIGN_FLIP_MAX_PARENTS,
    VECTOR_RULE,
    VECTOR_RULES,
)
from polyequil.ensemble import TimeResolvedResult, TrajectoryEnsemble
from polyequil.errors import FormatError, PolyequilError, ValidationError
from polyequil.execution import ExecutionPolicy
from polyequil.indices import (
    Detection,
    Estimate,
    _centred_contributions,
    _centred_error_factor,
    detection_threshold,
    onset_amplitude,
    paired_estimate,
)
from polyequil.io.lammps import read_log
from polyequil.observables import (
    msid,
    order_tensor,
    pair_correlation,
    radius_of_gyration,
    small_k_limit,
    structure_factor,
    window_mean,
)
from polyequil.reciprocal import reciprocal_shells
from polyequil.trajectory import TIME_TOLERANCE_IN_STEPS, Trajectory

# ============================================================
# CONSTANTS
# ============================================================

DETECTION = "detection.json"  # written by analyse, beside the manifest
DETECTION_SCHEMA = 1  # of DETECTION
ALIASES = {"X_rho": "s0", "X_Q": "centred_s_q0"}
NOT_SCORED = {
    "density": "not scored: constant by construction",
    "g(r)": "not requested: pass g_r (--g-r R_MAX N_BINS) to score it by the "
    "max-|t| rule",
}
NO_PRESSURE = "not available: the manifest lists no logs"
# Bins of g(r) a request may ask for: far above any useful resolution, and it
# bounds the (W, M, B) samples and the enumeration's rows (D-222)
G_R_MAX_BINS = 10_000
NOT_SCORED_FOR = {
    "stiffen": {
        "axial_order": "not scored: stiffen has no axis, so the order along the "
        "align axis has no first-order response (its paired differences have "
        "mean zero by symmetry)",
    },
}
AXES = (0, 1, 2)
# copied from the manifest when it has them: the relaxation checks (lowest
# and highest T, FENE warnings, each run's longest bond at t = 0 and at the
# end) and zero0's end against its parent productions, so that a score is
# read beside the state its branches started from
COPIED = ("relaxation", "parent_check")

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]
# g(r)'s kept bins (a mask over every bin) and every bin's centre, sigma
GrBins = tuple[NDArray[np.bool_], FloatArray]


@dataclass(frozen=True, slots=True)
class AnalysedSet:
    """What the check of the analysis options needs to know of a set.

    ``times`` is the frame grid of every branch, from t = 0 (the end of the
    relaxation) to the end of the production, in the time unit of
    ``timestep``; ``box_lengths`` the parents' box, sigma. polyequil-artifacts
    builds it from the planned grid before any run, :func:`analyse` from the
    files. ``align_stretch`` is the largest ``align`` amplitude of the set (0
    without one) and ``axis`` its axis, which give the most deformed cell
    that g(r)'s ``r_max`` must fit. Raises ValidationError unless the grid is
    increasing from t = 0, the timestep and box positive, the chain length
    and segment ints of at least 1, the stretch finite and non-negative, and
    the axis 0, 1 or 2.
    """

    times: tuple[float, ...]
    timestep: float
    chain_length: int
    segment_bonds: int
    box_lengths: tuple[float, ...]
    align_stretch: float = 0.0
    axis: int = 2

    def __post_init__(self) -> None:
        grid = np.asarray(self.times, dtype=np.float64)
        if grid.size == 0 or grid[0] != 0.0 or np.any(np.diff(grid) <= 0.0):
            raise ValidationError(
                f"a frame grid must increase from t = 0, got {list(self.times)}"
            )
        lengths = np.asarray(self.box_lengths, dtype=np.float64)
        if not (self.timestep > 0.0 and lengths.shape == (3,) and np.all(lengths > 0)):
            raise ValidationError(
                f"need a positive timestep and three box lengths, got "
                f"{self.timestep!r} and {list(self.box_lengths)}"
            )
        for name in ("chain_length", "segment_bonds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValidationError(f"{name} must be an int >= 1, got {value!r}")
        stretch = self.align_stretch
        if not (_is_real(stretch) and math.isfinite(stretch) and stretch >= 0.0):
            raise ValidationError(
                f"align_stretch must be finite and >= 0, got {self.align_stretch!r}"
            )
        if self.axis not in AXES or isinstance(self.axis, bool):
            raise ValidationError(f"axis must be 0, 1 or 2, got {self.axis!r}")


@dataclass(frozen=True, slots=True, eq=False)
class VectorDetection:
    """The detection of a vector diagnostic by :func:`paired_vector_detection`.

    ``detection`` has the shapes of a scalar diagnostic's (score, critical
    value and detections ``(L + 1, T)``, lambda* ``(T,)``), with ``alpha``
    the family-wise level; ``peak_bin`` is the bin of the largest ``|t|`` of
    each branch and slice, ``(L + 1, T)``, stored read-only; ``family`` the
    bins scored, B; ``rule`` the critical value used
    (``conventions.VECTOR_RULES``). Results compare equal field by field.
    Raises ValidationError unless ``detection`` is a
    :class:`~polyequil.indices.Detection`, ``peak_bin`` holds ints in
    ``[0, family)`` of its score's shape, ``family`` is an int of at least 1,
    and ``rule`` is known.
    """

    detection: Detection
    peak_bin: IntArray
    family: int
    rule: str

    def __post_init__(self) -> None:
        if not isinstance(self.detection, Detection):
            raise ValidationError(
                f"detection must be a Detection, got {self.detection!r}"
            )
        if isinstance(self.family, bool) or not isinstance(
            self.family, int | np.integer
        ):
            raise ValidationError(f"family must be an int >= 1, got {self.family!r}")
        if self.family < 1:
            raise ValidationError(f"family must be an int >= 1, got {self.family!r}")
        if self.rule not in VECTOR_RULES:
            raise ValidationError(
                f"rule must be one of {VECTOR_RULES}, got {self.rule!r}"
            )
        peak = frozen_array(
            self.peak_bin,
            name="peak_bin",
            dtype=np.intp,
            shape=self.detection.score.shape,
        )
        if np.any(peak < 0) or np.any(peak >= self.family):
            raise ValidationError(
                f"peak_bin must lie in [0, {self.family}), got {peak.tolist()}"
            )
        object.__setattr__(self, "peak_bin", peak)
        object.__setattr__(self, "family", int(self.family))

    def __eq__(self, other: object) -> bool:
        """Return whether every field is equal."""
        if not isinstance(other, VectorDetection):
            return NotImplemented
        return bool(
            self.detection == other.detection
            and np.array_equal(self.peak_bin, other.peak_bin)
            and (self.family, self.rule) == (other.family, other.rule)
        )

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild through the constructor so the array comes back read-only."""
        return (type(self), (self.detection, self.peak_bin, self.family, self.rule))


# ============================================================
# PUBLIC API
# ============================================================


def paired_detection(
    levels: ArrayLike,
    base: ArrayLike,
    control: ArrayLike,
    amplitudes: ArrayLike,
    *,
    z: float = DETECTION_Z,
) -> Detection:
    """Return lambda* of one diagnostic from per-parent values of every branch.

    The control and each level are scored by their per-parent differences
    from ``base`` (:func:`~polyequil.indices.paired_estimate`), against an
    exact zero reference with M replicas on both sides, so each score is the
    paired t statistic and its critical value the Student t quantile with
    M - 1 degrees of freedom (``conventions.DETECTION_PAIRED_SCORE``).

    Parameters
    ----------
    levels : ArrayLike
        The artifact levels, shape ``(L, T, M, *S)``: level ``l``, time slice
        or window ``t``, parent ``i``. Parent ``i`` must be the same parent
        frame in every branch, and appear once.
    base : ArrayLike
        The first lambda = 0 branch (``zero0``), the reference every level is
        paired with, shape ``(T, M, *S)``.
    control : ArrayLike
        The second lambda = 0 branch (``zero1``), with its own seeds, scored
        like a level: the false-positive control. Shape ``(T, M, *S)``.
    amplitudes : ArrayLike
        The nominal amplitude of each level, shape (L,), positive, finite and
        distinct, in any order.
    z : float, optional
        As in :func:`~polyequil.indices.detection_threshold`.

    Returns
    -------
    Detection
        With amplitudes ``[0, *sorted(amplitudes)]``; row 0 is the control.

    Raises
    ------
    ValidationError
        If the shapes do not match as above, there are fewer than two
        parents, any value is not a finite real number, an amplitude is not
        positive and finite, the amplitudes repeat, ``z`` is not positive and
        finite, or a branch's per-parent differences from ``base`` have no
        spread (its standard error is zero).

    Examples
    --------
    Four parents; the level adds 1, 2, 3 and 6 to its parents' values, so
    its score is the paired t of mean 3 and standard error sqrt(14/3) / 2:

    >>> import numpy as np
    >>> from polyequil.artifact_response.analysis import paired_detection
    >>> base = np.array([[0.0, 1.0, -1.0, 2.0]])
    >>> control = base + np.array([0.1, -0.1, 0.2, -0.2])
    >>> level = base + np.array([1.0, 2.0, 3.0, 6.0])
    >>> result = paired_detection(level[None], base, control, [0.5])
    >>> round(float(result.score[1, 0]), 6), result.lambda_star.tolist()
    (2.77746, [inf])
    """
    stack, reference, spare, amplitude = _branches(levels, base, control, amplitudes)
    parents = reference.shape[1]
    return detection_threshold(
        _paired_estimates(stack, reference, spare),
        np.concatenate([[0.0], amplitude]),
        reference=Estimate(np.zeros(()), np.zeros(())),
        replicas=parents,
        reference_replicas=parents,
        z=z,
    )


def paired_vector_detection(
    levels: ArrayLike,
    base: ArrayLike,
    control: ArrayLike,
    amplitudes: ArrayLike,
    *,
    z: float = DETECTION_Z,
    rule: str = VECTOR_RULE,
) -> VectorDetection:
    """Return lambda* of a vector diagnostic, such as g(r), by its largest ``|t|``.

    The control and each level are differenced from ``base`` parent by
    parent; each bin has the paired t of :func:`paired_detection`, and the
    branch is scored by ``T = max_b |t_b|`` against a critical value that
    holds the false-positive probability of the whole vector at
    ``alpha = erfc(z / sqrt 2)``, the alpha of a scalar diagnostic
    (``conventions.DETECTION_VECTOR_SCORE``, a prototype): ``bonferroni``
    (:func:`~polyequil.artifact_response.vector.bonferroni_critical`, any M)
    or ``sign_flip``
    (:func:`~polyequil.artifact_response.vector.sign_flip_critical`, exact,
    from ``sign_flip_min_parents(alpha)`` to ``SIGN_FLIP_MAX_PARENTS``
    parents). lambda* follows :func:`~polyequil.indices.onset_amplitude`
    ("any bin detected"). With one bin and ``bonferroni`` this is
    :func:`paired_detection`.

    Parameters
    ----------
    levels : ArrayLike
        The artifact levels, shape ``(L, T, M, B)``.
    base, control : ArrayLike
        ``zero0`` and ``zero1``, shape ``(T, M, B)``.
    amplitudes : ArrayLike
        As in :func:`paired_detection`.
    z : float, optional
        As in :func:`~polyequil.indices.detection_threshold`.
    rule : str, optional
        ``"bonferroni"`` (default, ``conventions.VECTOR_RULE``) or
        ``"sign_flip"``.

    Returns
    -------
    VectorDetection
        With amplitudes ``[0, *sorted(amplitudes)]``; row 0 is the control.

    Raises
    ------
    ValidationError
        As :func:`paired_detection`; also if the branches are not 4-D and
        3-D as above, the rule is unknown, ``sign_flip`` has too few or too
        many parents, or a bin's paired differences have no spread in some
        branch (the message names the amplitude and the bin).

    Examples
    --------
    >>> import numpy as np
    >>> from polyequil.artifact_response.analysis import paired_vector_detection
    >>> rng = np.random.default_rng(0)
    >>> base = rng.normal(size=(1, 8, 5))
    >>> control = base + 0.1 * rng.normal(size=base.shape)
    >>> level = base + 0.1 * rng.normal(size=base.shape)
    >>> level[..., 3] += 1.0
    >>> result = paired_vector_detection(level[None], base, control, [0.1])
    >>> result.detection.lambda_star.tolist(), result.peak_bin[1].tolist()
    ([0.1], [3])
    """
    stack, reference, spare, amplitude = _branches(levels, base, control, amplitudes)
    if reference.ndim != 3:
        raise ValidationError(
            "a vector diagnostic has branches of shape (T, M, B), got "
            f"{reference.shape}"
        )
    if rule not in VECTOR_RULES:
        raise ValidationError(f"rule must be one of {VECTOR_RULES}, got {rule!r}")
    if not (_is_real(z) and 0 < z < math.inf):
        raise ValidationError(f"z must be positive and finite, got {z!r}")
    alpha = math.erfc(float(z) / math.sqrt(2.0))
    if alpha == 0.0:
        raise ValidationError(f"z = {z!r} leaves no false-positive probability")
    tested = np.concatenate([[0.0], amplitude])
    if np.unique(tested).size != tested.size:
        raise ValidationError(f"amplitudes must be distinct, got {amplitude.tolist()}")
    order = np.argsort(tested)
    branches = [spare, *stack]
    shape = (tested.size, reference.shape[0])
    score, critical = np.empty(shape), np.empty(shape)
    where = np.empty(shape, dtype=np.intp)
    for row, index in enumerate(order):
        difference = branches[index] - reference
        try:
            score[row], where[row], _ = max_abs_t(difference)
        except ValidationError as exc:
            raise ValidationError(f"at lambda = {tested[index]:g}: {exc}") from None
        critical[row] = (
            bonferroni_critical(alpha, reference.shape[1], reference.shape[2])
            if rule == "bonferroni"
            else sign_flip_critical(difference, alpha)
        )
    detected = score > critical
    detection = Detection(
        amplitudes=tested[order],
        score=score,
        critical=critical,
        detected=detected,
        lambda_star=onset_amplitude(tested[order], detected),
        false_positive=detected[0],
        alpha=alpha,
    )
    return VectorDetection(detection, where, int(reference.shape[2]), rule)


def analyse(
    out: str | Path,
    *,
    windows: Sequence[tuple[float, float]],
    k_fit: float,
    short_separation: int = ARTIFACT_SHORT_SEPARATION,
    z: float = DETECTION_Z,
    execution: ExecutionPolicy | None = None,
    g_r: tuple[float, int] | None = None,
    vector_rule: str = VECTOR_RULE,
) -> dict[str, Any]:
    """Score every diagnostic of a branched artifact set and write detection.json.

    Before computing anything, the manifest is checked: one reference
    (``zero0``) and one control (``zero1``) branch, the levels named by
    ``_manifest.branch_name`` (e.g. ``align+0.0250``), every list of files in
    ``parents``
    order (the run directory and the HDF5 ``root_seed`` of file ``i`` are
    parent ``i``'s in every branch), one frame grid starting at t = 0 in
    every file, and finite numbers only. Each diagnostic is then averaged
    over each window within each parent, never across parents, and scored by
    :func:`paired_detection`, one operator at a time. The order q_aa along
    the manifest's ``axis`` is scored for ``align`` only and reported as not
    scored for ``stiffen``, which has no axis.

    Every level and the control are paired against the same ``zero0``, so
    the tests of one diagnostic in one window share its noise and are
    positively correlated, not independent. Within a window every frame has
    equal weight, whatever the time between frames: a window that straddles
    the change from the fast to the slow frame spacing weights its fast part
    more per unit time, so keep each window within one spacing.

    Parameters
    ----------
    out : str | Path
        The output directory of the run driver, holding ``artifacts.json``;
        paths in the manifest are relative to it.
    windows : Sequence[tuple[float, float]]
        ``(t_start, t_stop)`` in the time unit of the files, both ends
        inclusive (as :meth:`~polyequil.trajectory.Trajectory.window`). No
        window may contain the frame at t = 0, the end of the relaxation, and
        no two may share a frame.
    k_fit : float
        The largest k of the S0 fit (``small_k_limit``), in each cell's own
        reciprocal lattice (an aligned cell has its own).
    short_separation : int, optional
        Bonds n of the short-n MSID, ``1 <= n < N - 1`` (default
        ``conventions.ARTIFACT_SHORT_SEPARATION``, [PILOT]); the long one is
        N - 1.
    z : float, optional
        As in :func:`~polyequil.indices.detection_threshold`.
    execution : ExecutionPolicy or None, optional
        Passed to the ensemble evaluations.
    g_r : tuple[float, int] or None, optional
        ``(r_max, n_bins)`` to score g(r) (``conventions.ARTIFACT_G_R``), or
        None (the default) to skip it: a pair histogram per frame is costly.
        ``r_max`` must fit half the shortest edge of the most aligned cell.
        g(r) is the spherical average of each frame normalized by its own
        volume, which the operators keep, so an aligned (orthorhombic) cell
        needs no other handling. Bins whose mean pair count per frame in
        ``zero0`` is below ``ARTIFACT_G_R_MIN_PAIRS`` (the excluded-volume
        core) are excluded from every branch; the rest are scored by
        :func:`paired_vector_detection`.
    vector_rule : str, optional
        The critical value of g(r): ``"bonferroni"`` (default,
        ``conventions.VECTOR_RULE``) or ``"sign_flip"``, which needs
        ``sign_flip_min_parents(alpha)`` parents (else g(r) is not scored).
        With ``bonferroni`` and enough parents (at most
        ``SIGN_FLIP_MAX_PARENTS``) the sign-flip detections are reported
        beside it.

    Returns
    -------
    dict[str, Any]
        The content of ``detection.json``: per operator and diagnostic, a
        status, ``scored`` or ``not_scored`` with a reason (the centred S_Q(0)
        below three parents, or paired differences with exactly no spread in
        some window), and when scored the amplitudes, windows, paired
        difference and error of the control and each level, scores, critical
        values, detections, lambda* per window (a number, or null with the
        status ``undetected`` or ``control_fired``), the control's count of
        detections, and the across-parent standard deviation of ``zero0``
        (the lambda = 0 spread). Also the aliases, what is not scored, the
        debiased squared mean order tensor of every branch with its jackknife
        error over parents (reported, not scored; null below three parents;
        ``conventions.MEAN_ORDER_SQUARED``), and
        ``retained`` copied from the manifest, with ``relaxation`` and
        ``parent_check`` where the manifest has them. g(r), when scored,
        has the fields of a scalar diagnostic (per bin for the differences)
        plus ``vector``: the rule and the ``level`` it attains (alpha, or
        ``floor(alpha n) / n`` for sign-flip), the family B, the kept bin
        centres ``r``, ``excluded_bins``, ``peak_r`` (the r of the largest
        ``|t|`` per branch and window), ``scalar_critical`` (a scalar's
        critical value at the same M) and ``smallest_detectable_difference``
        (critical value times each bin's paired standard error, per branch,
        window and bin: below about M = 10 it shows what "undetected" could
        not have seen) and, as above, ``sign_flip`` with its own ``level``.
        The diagnostic is keyed ``g_r``; the key ``g(r)`` of ``not_scored``,
        present when g(r) is not requested, predates it.

    Raises
    ------
    ValidationError
        If the manifest is missing or inconsistent as above (including a
        ``chain_length`` other than the files', a listed file that does not
        exist or lies elsewhere than ``<branch>/<parent>/``, and a trajectory
        without ``root_seed``), a window is invalid as above, ``k_fit``,
        ``short_separation`` or ``z`` is out of range, a log has no thermo
        row in a window, or no diagnostic of any operator can be scored (each
        alone is reported as not scored), or ``g_r`` or ``vector_rule`` is
        out of range as above. Once the manifest is read, a
        ``detection.json`` already in ``out`` is deleted, so a failure leaves
        none.
    FormatError
        If a trajectory is not a readable HDF5 file, or a log has no thermo
        block or no ``time`` or ``press`` column.
    EnsembleError
        If an observable fails on a frame of a trajectory
        (:class:`~polyequil.ensemble.TrajectoryEnsemble` names the task).
    OSError
        If ``detection.json`` cannot be written.

    Examples
    --------
    ``tests/test_artifact_response_analysis.py`` builds a set. Without one:

    >>> import tempfile
    >>> from polyequil.artifact_response.analysis import analyse
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     analyse(tmp, windows=[(1.0, 2.0)], k_fit=1.5)
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: ...artifacts.json is missing or not a JSON object
    """
    root = Path(out)
    axis = check_analysis_options(
        windows, k_fit, short_separation, z, g_r=g_r, vector_rule=vector_rule
    )
    manifest = _read_manifest(root)
    # an earlier result must not outlive a failure to replace it (D-088)
    (root / DETECTION).unlink(missing_ok=True)
    reference, control, levels = _roles(manifest["branches"])
    ensembles = _ensembles(root, manifest)
    analysed = _analysed_set(ensembles[reference].trajectories[0], manifest)
    check_analysis_options(
        windows,
        k_fit,
        short_separation,
        z,
        analysed=analysed,
        g_r=g_r,
        vector_rule=vector_rule,
    )
    frames = _window_frames(analysed, axis)
    options = {
        "k_fit": float(k_fit),
        "short_separation": int(short_separation),
        "long_separation": int(manifest["chain_length"]) - 1,
        "segment_bonds": int(manifest["segment_bonds"]),
        "axis": int(manifest["axis"]),
        "z": float(z),
        "g_r": _g_r_option(g_r),
        "vector_rule": vector_rule,
    }
    samples, order = {}, {}
    for name, ensemble in ensembles.items():
        samples[name], order[name] = _branch_samples(
            ensemble, axis, frames, options, execution
        )
        if "logs" in manifest:
            samples[name]["pressure"] = _pressure(
                root, manifest["logs"][name], axis, float(manifest["timestep"])
            )
        if g_r is not None:
            samples[name]["g_r"] = _pair_samples(ensemble, axis, g_r, execution)
    report = _report(manifest, root, axis, options)
    bins = None
    if g_r is not None:
        n_beads = ensembles[reference].topology.n_beads
        bins = _g_r_bins(samples[reference]["g_r"], g_r, analysed, n_beads)
    report["operators"] = {
        operator: _operator_report(
            operator, entries, samples, (reference, control), z, (bins, vector_rule)
        )
        for operator, entries in levels.items()
    }
    if g_r is not None:
        del report["not_scored"]["g(r)"]
    _check_scored(report["operators"])
    report["reported"] = {"mean_order_squared": order}
    if "logs" not in manifest:
        report["not_scored"]["pressure"] = NO_PRESSURE
    _write_report(root / DETECTION, report)
    return report


def main_analyse(argv: Sequence[str] | None = None) -> None:
    """Analyse one branched artifact set from the command line.

    Parameters
    ----------
    argv : Sequence[str] or None, optional
        ``OUT --window T0 T1 [--window ...] --k-fit K [--short-separation N]
        [--z Z] [--g-r R_MAX N_BINS] [--vector-rule RULE] [--jobs J]``; None
        reads ``sys.argv``. ``--jobs`` above 1
        evaluates in that many worker processes
        (:class:`~polyequil.execution.ExecutionPolicy` ``"outer"``), with a
        result bit-identical to the serial one.

    Raises
    ------
    SystemExit
        With code 2 for a usage error (``--jobs`` below 1), and with code 1
        if :func:`analyse` refuses the set or fails (any package error, or
        an OSError); the reason is printed to stderr.

    Examples
    --------
    >>> from polyequil.artifact_response.analysis import main_analyse
    >>> main_analyse(["/nonexistent", "--window", "1", "2", "--k-fit", "1.5"])
    Traceback (most recent call last):
    ...
    SystemExit: 1
    """
    ap = _analyse_parser()
    a = ap.parse_args(argv)
    configure_logging(a.verbose)
    if a.jobs < 1:
        ap.error(f"--jobs must be at least 1, got {a.jobs}")
    execution = (
        None
        if a.jobs == 1
        else ExecutionPolicy("outer", total_cpus=a.jobs, ensemble_workers=a.jobs)
    )
    try:
        report = analyse(
            a.out,
            windows=[tuple(w) for w in a.windows],
            k_fit=a.k_fit,
            short_separation=a.short_separation,
            z=a.z,
            execution=execution,
            g_r=None if a.g_r is None else tuple(a.g_r),  # checked as given (D-221)
            vector_rule=a.vector_rule,
        )
    except (PolyequilError, OSError) as exc:
        print(f"{a.out}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
    print_lambda_star(report)


def check_analysis_options(
    windows: Sequence[tuple[float, float]],
    k_fit: float,
    short_separation: int,
    z: float,
    *,
    analysed: AnalysedSet | None = None,
    g_r: tuple[float, int] | None = None,
    vector_rule: str = VECTOR_RULE,
) -> FloatArray:
    """Return the windows as a (W, 2) array once every analysis option is valid.

    The one check of the options of :func:`analyse`, which
    polyequil-artifacts also runs on its planned frame grid and parents
    before any LAMMPS run, so that an option the analysis would refuse is
    refused first (D-093). Without ``analysed``, only what needs no set is
    checked. With it, also: every window ends within the production and
    holds a frame of the grid, none holds the frame at t = 0, no two share a
    frame, ``short_separation < N - 1``, ``segment_bonds < N``, and
    ``k_fit`` reaches the two shells of the box that the S0 fit needs (so at
    least its smallest wavevector, 2 pi / L with L its longest side; an
    aligned cell, longer along its axis, has smaller ones, and is checked
    again when fitted), and g(r)'s ``r_max`` fits half the shortest edge of
    the most aligned cell (``AnalysedSet.align_stretch``). A frame within
    TIME_TOLERANCE_IN_STEPS timesteps of a window end is inside it, as in
    :meth:`~polyequil.trajectory.Trajectory.window`.

    Parameters
    ----------
    windows : Sequence[tuple[float, float]]
        ``(t_start, t_stop)`` pairs, finite, with ``t_start <= t_stop``; at
        least one.
    k_fit : float
        The largest k of the S0 fit, positive and finite.
    short_separation : int
        Bonds of the short-n MSID, an int of at least 1.
    z : float
        The detection threshold, positive and finite.
    analysed : AnalysedSet or None, optional
        The set the options are for.
    g_r : tuple[float, int] or None, optional
        ``(r_max, n_bins)`` of g(r): r_max positive and finite, n_bins an
        int of at least 1; or None.
    vector_rule : str, optional
        One of ``vector.VECTOR_RULES``.

    Returns
    -------
    FloatArray
        The windows, shape (W, 2).

    Raises
    ------
    ValidationError
        If an option is out of range as above; the message names it.

    Examples
    --------
    >>> from polyequil.artifact_response.analysis import (
    ...     AnalysedSet,
    ...     check_analysis_options,
    ... )
    >>> check_analysis_options([(1.0, 2.0), (3.0, 4.0)], 1.5, 2, 3.0).tolist()
    [[1.0, 2.0], [3.0, 4.0]]
    >>> grid = AnalysedSet((0.0, 1.0, 2.0), 0.01, 50, 1, (20.0, 20.0, 20.0))
    >>> try:
    ...     check_analysis_options([(1e-9, 1.0)], 1.5, 2, 3.0, analysed=grid)
    ... except ValidationError as exc:
    ...     print(exc)
    window [1e-09, 1] contains t = 0, the end of the relaxation, which is never scored
    """
    for name, value in (("k_fit", k_fit), ("z", z)):
        number = isinstance(value, int | float) and not isinstance(value, bool)
        if not number or not math.isfinite(value) or value <= 0.0:
            raise ValidationError(f"{name} must be positive and finite, got {value!r}")
    if (
        isinstance(short_separation, bool)
        or not isinstance(short_separation, int)
        or short_separation < 1
    ):
        raise ValidationError(
            f"short_separation must be a positive int, got {short_separation!r}"
        )
    try:
        axis = np.array(windows, dtype=np.float64).reshape(-1, 2)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"windows must be (t_start, t_stop) pairs: {exc}"
        ) from exc
    if axis.shape[0] == 0:
        raise ValidationError("give at least one window")
    if not np.all(np.isfinite(axis)):
        raise ValidationError(f"window ends must be finite, got {axis.tolist()}")
    if np.any(axis[:, 1] < axis[:, 0]):
        raise ValidationError(f"every window needs t_start <= t_stop: {axis.tolist()}")
    _check_g_r(g_r, vector_rule, float(z))
    if analysed is not None:
        _window_frames(analysed, axis)
        _check_against_set(analysed, k_fit, short_separation)
        if g_r is not None:
            _check_r_max(analysed, float(g_r[0]))
    return axis


def add_vector_arguments(
    ap: argparse.ArgumentParser, rule_default: str | None = VECTOR_RULE
) -> None:
    """Add ``--g-r R_MAX N_BINS`` and ``--vector-rule`` to a parser.

    Shared by polyequil-artifacts-analyse and polyequil-artifacts, which
    passes them through; both are checked by :func:`check_analysis_options`.
    """
    ap.add_argument(
        "--g-r", nargs=2, type=_int_or_float, metavar=("R_MAX", "N_BINS"),
        help="also score g(r) up to R_MAX in N_BINS bins by the max-|t| rule "
        "(opt-in: a pair histogram per frame; prototype)",
    )  # fmt: skip
    ap.add_argument(
        "--vector-rule", choices=VECTOR_RULES, default=rule_default,
        help=f"critical value of g(r) (default {VECTOR_RULE}; prototype)",
    )  # fmt: skip


def print_lambda_star(report: Mapping[str, Any]) -> None:
    """Print lambda* of every operator and diagnostic, one line each."""
    for operator, entry in report["operators"].items():
        for name, diagnostic in entry["diagnostics"].items():
            if diagnostic["status"] != "scored":
                print(f"{operator} {name}: {diagnostic['reason']}", flush=True)
                continue
            stars = ", ".join(_star_text(s) for s in diagnostic["lambda_star"])
            print(f"{operator} {name}: lambda* = {stars}", flush=True)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _analyse_parser() -> argparse.ArgumentParser:
    """Return the argument parser of :func:`main_analyse`."""
    ap = argparse.ArgumentParser(
        prog="polyequil-artifacts-analyse",
        description="Score the branched artifact runs of WP8 (detection.json).",
    )
    ap.add_argument("out", type=Path, help="output directory with artifacts.json")
    ap.add_argument(
        "--window",
        dest="windows",
        nargs=2,
        type=float,
        action="append",
        required=True,
        metavar=("T0", "T1"),
        help="a window, both ends inclusive and after t = 0; repeat for more",
    )
    ap.add_argument("--k-fit", type=float, required=True, help="largest k of S0")
    ap.add_argument("--short-separation", type=int, default=ARTIFACT_SHORT_SEPARATION)
    ap.add_argument("--z", type=float, default=DETECTION_Z)
    add_vector_arguments(ap)
    ap.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="worker processes of the ensemble evaluations; 1 (the default) "
        "runs serially, and every count gives the same result",
    )
    add_verbose_argument(ap)
    return ap


def _branches(
    levels: ArrayLike, base: ArrayLike, control: ArrayLike, amplitudes: ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return the branches and amplitudes as float arrays; validate their shapes."""
    reference = _real(base, "base")
    spare = _real(control, "control")
    stack = _real(levels, "levels")
    amplitude = _real(amplitudes, "amplitudes", finite=False)
    if reference.ndim < 2 or spare.shape != reference.shape:
        raise ValidationError(
            f"base {reference.shape} and control {spare.shape} must have one "
            "shape (T, M, ...)"
        )
    if stack.ndim < 1 or stack.shape[1:] != reference.shape:
        raise ValidationError(
            f"levels must have shape (L, *{reference.shape}), got {stack.shape}"
        )
    if amplitude.ndim != 1 or amplitude.size != stack.shape[0]:
        raise ValidationError(
            f"{amplitude.size} amplitudes for {stack.shape[0]} levels"
        )
    if not np.all(np.isfinite(amplitude)) or np.any(amplitude <= 0.0):
        raise ValidationError(
            f"every level's amplitude must be positive and finite, got "
            f"{amplitude.tolist()}"
        )
    return stack, reference, spare, amplitude


def _paired_estimates(
    levels: FloatArray, base: FloatArray, control: FloatArray
) -> list[Estimate]:
    """Return the control's and each level's paired difference from ``base``."""
    return [paired_estimate(branch, base) for branch in (control, *levels)]


def _real(values: ArrayLike, name: str, *, finite: bool = True) -> FloatArray:
    """Return ``values`` as a float array; raise unless (finite) real numbers."""
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValidationError(f"{name} must be real numbers, got dtype {array.dtype}")
    if finite and not np.all(np.isfinite(array)):
        index = tuple(int(i) for i in np.argwhere(~np.isfinite(array))[0])
        raise ValidationError(
            f"{name} must be finite, got {float(array[index])} at index {index}"
        )
    return np.asarray(array, dtype=np.float64)


def _read_manifest(root: Path) -> dict[str, Any]:
    """Return the manifest; raise unless schema 1 with the fields analyse needs."""
    path = root / MANIFEST
    manifest = read_json(path)
    if manifest is None:
        raise ValidationError(f"{path} is missing or not a JSON object")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValidationError(
            f"{path}: schema {manifest.get('schema')!r}, this reads {MANIFEST_SCHEMA}"
        )
    required = ("parents", "branches", "trajectories", "retained")
    for key in (*required, "chain_length", "segment_bonds", "timestep", "axis"):
        if key not in manifest:
            raise ValidationError(f"{path} has no {key!r}")
    check_finite(manifest, "the manifest")
    _check_sizes(manifest)
    parents = manifest["parents"]
    if not isinstance(parents, list) or len(parents) < 2:
        count = len(parents) if isinstance(parents, list) else "not a list"
        raise ValidationError(
            f"{path}: a paired score needs at least 2 parents, got {count}: {parents!r}"
        )
    _roles(manifest["branches"])
    names = [branch.get("name") for branch in manifest["branches"]]
    files = ["trajectories", *(["logs"] if "logs" in manifest else [])]
    for kind in files:
        for name in names:
            listed = manifest[kind].get(name)
            if listed is None:
                raise ValidationError(f"{path} lists no {kind} for branch {name!r}")
            if len(listed) != len(parents):
                raise ValidationError(
                    f"{path}: {len(listed)} {kind} for branch {name!r}, but "
                    f"{len(parents)} parents"
                )
            for i, (listed_path, parent) in enumerate(
                zip(listed, parents, strict=True)
            ):
                _check_place(listed_path, kind, i, (str(name), parent))
    return manifest


def _check_place(path: Any, kind: str, i: int, place: tuple[str, str]) -> None:
    """Raise unless ``path`` is relative, has no '..', and lies in branch/parent."""
    parts = PurePosixPath(path).parts if isinstance(path, str) else ()
    if (
        not parts
        or PurePosixPath(path).is_absolute()
        or ".." in parts
        or parts[:2] != place
    ):
        raise ValidationError(
            f"{kind} file {i} of branch {place[0]!r} is {path!r}, but parent "
            f"{i} is {place[1]!r}: it must be relative to the manifest, without "
            f"'..', under {'/'.join(place)}/"
        )


def _check_sizes(manifest: Mapping[str, Any]) -> None:
    """Raise unless the chain length, segment, timestep and axis are usable."""
    for key, least in (("chain_length", 3), ("segment_bonds", 1)):
        value = manifest[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise ValidationError(
                f"the manifest's {key} must be an int of at least {least}, "
                f"got {value!r}"
            )
    step = manifest["timestep"]
    if isinstance(step, bool) or not isinstance(step, int | float) or step <= 0:
        raise ValidationError(f"the manifest's timestep must be positive, got {step!r}")
    axis = manifest["axis"]
    if isinstance(axis, bool) or axis not in AXES:
        raise ValidationError(f"the manifest's axis must be 0, 1 or 2, got {axis!r}")


def _roles(
    branches: Sequence[Mapping[str, Any]],
) -> tuple[str, str, dict[str, list[tuple[float, str]]]]:
    """Return the reference, the control, and each operator's (amplitude, name)."""
    found: dict[str, list[str]] = {role: [] for role in ROLES}
    levels: dict[str, list[tuple[float, str]]] = {}
    for branch in branches:
        name, role = branch.get("name"), branch.get("role")
        if role not in ROLES:
            raise ValidationError(f"branch {name!r} has an unknown role {role!r}")
        found[role].append(str(name))
        if role != LEVEL:
            continue
        operator, amplitude = str(branch.get("operator")), _amplitude(branch)
        expected = branch_name(operator, amplitude)
        if name != expected:
            raise ValidationError(f"branch {name!r} should be named {expected!r}")
        levels.setdefault(operator, []).append((float(amplitude), expected))
    for role in (REFERENCE, CONTROL):
        if len(found[role]) != 1:
            raise ValidationError(
                f"the manifest needs exactly one {role} branch, found {found[role]}"
            )
    if not levels:
        raise ValidationError("the manifest has no artifact level")
    return (
        found[REFERENCE][0],
        found[CONTROL][0],
        {operator: sorted(entries) for operator, entries in levels.items()},
    )


def _amplitude(branch: Mapping[str, Any]) -> float:
    """Return a level's amplitude; raise unless a positive, finite number."""
    amplitude = branch.get("amplitude")
    if (
        isinstance(amplitude, bool)
        or not isinstance(amplitude, int | float)
        or not 0.0 < amplitude < math.inf
    ):
        raise ValidationError(
            f"branch {branch.get('name')!r}: amplitude must be positive, got "
            f"{amplitude!r}"
        )
    return float(amplitude)


def _ensembles(
    root: Path, manifest: Mapping[str, Any]
) -> dict[str, TrajectoryEnsemble]:
    """Return each branch's ensemble; raise unless paired by parent, on one grid."""
    parents = manifest["parents"]
    tolerance = TIME_TOLERANCE_IN_STEPS * float(manifest["timestep"])
    first: list[Trajectory] = []
    ensembles = {}
    for branch in manifest["branches"]:
        name = branch["name"]
        files = [_open(root / p) for p in manifest["trajectories"][name]]
        for i, (trajectory, path) in enumerate(
            zip(files, manifest["trajectories"][name], strict=True)
        ):
            seed = trajectory.attrs["root_seed"]
            if first and seed != first[i].attrs["root_seed"]:
                raise ValidationError(
                    f"{path} has root_seed {seed!r}, but parent {parents[i]!r} has "
                    f"{first[i].attrs['root_seed']!r} in branch "
                    f"{manifest['branches'][0]['name']!r}"
                )
            _check_grid(trajectory, first[0] if first else trajectory, tolerance)
        first = first or files
        ensembles[name] = TrajectoryEnsemble(files)
        lengths = ensembles[name].topology.chain_lengths
        if np.any(lengths != manifest["chain_length"]):
            raise ValidationError(
                f"the manifest's chain_length {manifest['chain_length']} does not "
                f"match branch {name!r}: chains of {sorted(set(lengths.tolist()))}"
            )
    return ensembles


def _analysed_set(trajectory: Trajectory, manifest: Mapping[str, Any]) -> AnalysedSet:
    """Return the set as the option check sees it, from one file and the manifest."""
    return AnalysedSet(
        times=tuple(float(t) for t in trajectory.times),
        timestep=float(manifest["timestep"]),
        chain_length=int(manifest["chain_length"]),
        segment_bonds=int(manifest["segment_bonds"]),
        box_lengths=tuple(float(x) for x in trajectory.frame(0).box.lengths),
        align_stretch=max(
            [
                float(b["amplitude"])
                for b in manifest["branches"]
                if b.get("operator") == "align"
            ],
            default=0.0,
        ),
        axis=int(manifest["axis"]),
    )


def _open(path: Path) -> Trajectory:
    """Return the trajectory at ``path``; raise unless readable with a root_seed."""
    if not path.is_file():
        raise ValidationError(f"{path} does not exist")
    try:
        trajectory = Trajectory(path)
    except OSError as exc:
        raise FormatError(f"{path} is not a readable HDF5 trajectory: {exc}") from exc
    if "root_seed" not in trajectory.attrs:
        raise ValidationError(
            f"{path} has no root_seed attribute, which ties a run to its parent"
        )
    return trajectory


def _check_grid(
    trajectory: Trajectory, reference: Trajectory, tolerance: float
) -> None:
    """Raise unless ``trajectory`` has the frame grid of ``reference``, from t = 0.

    Times agree within ``tolerance``, in the time unit of the files.
    """
    same = np.array_equal(trajectory.steps, reference.steps) and np.allclose(
        trajectory.times, reference.times, rtol=0.0, atol=tolerance
    )
    if not same:
        raise ValidationError(
            f"{trajectory.path} has another time grid than {reference.path}"
        )
    if trajectory.times.size == 0:
        raise ValidationError(f"{trajectory.path} has no frame")
    if abs(float(trajectory.times[0])) > tolerance:
        raise ValidationError(
            f"{trajectory.path}: the time grid starts at t = "
            f"{float(trajectory.times[0]):g}; it must start at t = 0, the end "
            "of the relaxation"
        )


def _window_frames(analysed: AnalysedSet, axis: FloatArray) -> list[tuple[int, int]]:
    """Return each window's frames ``start:stop`` of the grid.

    Refuses a window after the production, without a frame, holding t = 0,
    or sharing frames with another.
    """
    times = np.asarray(analysed.times)
    tolerance = TIME_TOLERANCE_IN_STEPS * analysed.timestep
    frames = []
    for t0, t1 in axis:
        if t1 > times[-1] + tolerance:
            raise ValidationError(
                f"window [{t0:g}, {t1:g}] ends after the production, which ends "
                f"at t = {times[-1]:g}"
            )
        inside = np.flatnonzero((times >= t0 - tolerance) & (times <= t1 + tolerance))
        if inside.size == 0:
            raise ValidationError(f"window [{t0:g}, {t1:g}] holds no frame of the grid")
        if inside[0] == 0:
            raise ValidationError(
                f"window [{t0:g}, {t1:g}] contains t = 0, the end of the "
                "relaxation, which is never scored"
            )
        frames.append((int(inside[0]), int(inside[-1]) + 1))
    ordered = sorted(range(len(frames)), key=lambda w: frames[w])
    for left, right in itertools.pairwise(ordered):
        if frames[right][0] < frames[left][1]:
            raise ValidationError(
                f"windows {axis[left].tolist()} and {axis[right].tolist()} share "
                "frames (both ends are inclusive)"
            )
    return frames


def _check_against_set(
    analysed: AnalysedSet, k_fit: float, short_separation: int
) -> None:
    """Raise unless the separations fit the chains and k_fit reaches a shell."""
    n = analysed.chain_length
    if short_separation >= n - 1:
        raise ValidationError(
            f"short_separation must be below N - 1 = {n - 1}, got {short_separation}"
        )
    if analysed.segment_bonds >= n:
        raise ValidationError(
            f"segment_bonds must be below N = {n}, got {analysed.segment_bonds}"
        )
    box = Box(lo=np.zeros(3), lengths=np.asarray(analysed.box_lengths))
    shells = reciprocal_shells(box, k_fit, include_zero=True).shell_k[1:]
    if shells.size < 2:  # small_k_limit fits two shells or more
        smallest = 2.0 * math.pi / max(analysed.box_lengths)
        raise ValidationError(
            f"k_fit {k_fit:g} reaches {shells.size} shell(s) of the box "
            f"{list(analysed.box_lengths)}, whose smallest wavevector is "
            f"2 pi / L = {smallest:g}; the S0 fit needs two"
        )


def _branch_samples(
    ensemble: TrajectoryEnsemble,
    axis: FloatArray,
    frames: Sequence[tuple[int, int]],
    options: Mapping[str, Any],
    execution: ExecutionPolicy | None,
) -> tuple[dict[str, FloatArray], dict[str, list[float | None]]]:
    """Return each diagnostic per window and parent, (W, M), and the mean order."""
    run: dict[str, Any] = {
        "windows": axis.tolist(),
        "execution": execution,
        "retain_samples": True,
    }
    s0 = ensemble.evaluate_windows(
        small_k_limit,
        frame_observable=structure_factor,
        k_fit=options["k_fit"],
        **run,
    )
    separations = [options["short_separation"], options["long_separation"]]
    chain = ensemble.evaluate_windows(
        window_mean, frame_observable=msid, separations=separations, **run
    )
    rg2 = ensemble.evaluate_windows(
        window_mean, frame_observable=radius_of_gyration, **run
    )
    times = ensemble.trajectories[0].times
    picked = np.concatenate([np.arange(a, b) for a, b in frames])
    order = ensemble.evaluate(
        order_tensor,
        times=times[picked].tolist(),
        execution=execution,
        retain_samples=True,
        segment_bonds=options["segment_bonds"],
    )
    n_segments = ensemble.topology.pairs_at_separation(options["segment_bonds"])[0]
    # the contributions alone: the paired score corrects its own error, and
    # M = 2 must reach _score_diagnostic to be reported as not scored
    centred = _centred_contributions(order, n_segments.size)
    rows = np.cumsum([0, *(b - a for a, b in frames)])
    q = _per_window(_samples(order), rows)
    axis = options["axis"]
    samples = {
        "s0": _samples(s0)[..., 0],
        "centred_s_q0": _per_window(centred, rows),
        "axial_order": q[..., axis, axis],
        "msid_short": _samples(chain)[..., 0],
        "msid_long": _samples(chain)[..., 1],
        "rg2": _samples(rg2),
    }
    reported: dict[str, list[float | None]] = {
        "value": list(_mean_order_squared(q)),
        "error": _mean_order_squared_error(q),
    }
    return samples, reported


def _samples(result: TimeResolvedResult) -> FloatArray:
    """Return a result's retained per-replica samples as floats, (T, M, ...)."""
    assert result.samples is not None, "evaluated with retain_samples=True"
    return np.asarray(result.samples, dtype=np.float64)


def _per_window(values: FloatArray, rows: NDArray[np.int64]) -> FloatArray:
    """Average frame rows ``rows[w]:rows[w + 1]`` within each parent, (W, M, ...)."""
    return np.stack([values[a:b].mean(axis=0) for a, b in itertools.pairwise(rows)])


def _mean_order_squared(q: FloatArray) -> list[float]:
    """Return |<q>|^2 debiased as |q_bar|^2 - tr Cov / M per window; q (W, M, 3, 3)."""
    m = q.shape[1]
    mean = q.mean(axis=1)
    spread = q.var(axis=1, ddof=1).sum(axis=(1, 2))
    debiased: FloatArray = np.sum(mean**2, axis=(1, 2)) - spread / m
    return [float(value) for value in debiased]


def _mean_order_squared_error(q: FloatArray) -> list[float | None]:
    """Return the jackknife error over parents of :func:`_mean_order_squared`.

    Leaving parent i out, the debiased |<q>|^2 is the U statistic
    ``(|S - q_i|^2 - (P - |q_i|^2)) / ((M - 1)(M - 2))`` with S the sum of
    q and P that of |q|^2; the jackknife variance is ``(M - 1) / M`` times
    the sum of squared deviations of these (``conventions.MEAN_ORDER_SQUARED``).
    None for every window below three parents, where no leave-one-out
    estimate exists. q has shape (W, M, 3, 3).
    """
    m = q.shape[1]
    if m < 3:
        return [None] * q.shape[0]
    flat = q.reshape(q.shape[0], m, -1)
    left_sum = flat.sum(axis=1, keepdims=True) - flat
    squares = np.sum(flat * flat, axis=2)
    left_squares = squares.sum(axis=1, keepdims=True) - squares
    left_out = (np.sum(left_sum**2, axis=2) - left_squares) / ((m - 1) * (m - 2))
    deviation = left_out - left_out.mean(axis=1, keepdims=True)
    variance = (m - 1) / m * np.sum(deviation**2, axis=1)
    return [math.sqrt(float(v)) for v in variance]


def _pressure(
    root: Path, logs: Sequence[str], axis: FloatArray, timestep: float
) -> FloatArray:
    """Return each parent's mean production pressure in each window, (W, M)."""
    tolerance = TIME_TOLERANCE_IN_STEPS * timestep
    out = np.empty((axis.shape[0], len(logs)))
    for i, log in enumerate(logs):
        if not (root / log).is_file():
            raise ValidationError(f"{root / log} does not exist")
        thermo = read_log(root / log)  # the last block: the production
        missing = [c for c in ("time", "press") if c not in thermo]
        if missing:
            raise FormatError(f"{log}: no thermo column {', '.join(missing)}")
        time = thermo["time"]
        for w, (t0, t1) in enumerate(axis):
            inside = (time >= t0 - tolerance) & (time <= t1 + tolerance)
            if not np.any(inside):
                raise ValidationError(f"{log} has no thermo row in [{t0:g}, {t1:g}]")
            out[w, i] = thermo["press"][inside].mean()
    return out


def _report(
    manifest: Mapping[str, Any],
    root: Path,
    axis: FloatArray,
    options: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the parts of detection.json that do not depend on the scores."""
    return {
        "schema": DETECTION_SCHEMA,
        "manifest": str(root / MANIFEST),
        "set": manifest.get("set"),
        "model": manifest.get("model"),
        "temperature": manifest.get("temperature"),
        "parents": list(manifest["parents"]),
        "windows": axis.tolist(),
        "options": dict(options),
        "conventions": {
            "score": DETECTION_PAIRED_SCORE,
            "paired_estimate": PAIRED_ESTIMATE,
            "threshold": DETECTION_THRESHOLD,
            "control": ARTIFACT_CONTROL,
            "centred_s_q0": S_Q_CENTRED,
            "centred_s_q0_paired": S_Q_CENTRED_PAIRED,
            "axial_order": AXIAL_ORDER,
            "mean_order_squared": MEAN_ORDER_SQUARED,
            "vector_score": DETECTION_VECTOR_SCORE,
            "g_r": ARTIFACT_G_R,
        },
        "aliases": dict(ALIASES),
        "not_scored": dict(NOT_SCORED),
        "retained": manifest["retained"],
        **{key: manifest[key] for key in COPIED if key in manifest},
    }


def _operator_report(
    operator: str,
    entries: Sequence[tuple[float, str]],
    samples: Mapping[str, Mapping[str, FloatArray]],
    roles: tuple[str, str],
    z: float,
    vector: tuple[GrBins | None, str],
) -> dict[str, Any]:
    """Return one operator's levels and the detection of every diagnostic.

    ``roles`` names the reference and the control; ``vector`` holds g(r)'s
    bins (None without g(r)) and its rule.
    """
    reference, control = roles
    amplitudes = [amplitude for amplitude, _ in entries]
    names = [name for _, name in entries]
    diagnostics = {}
    skipped = NOT_SCORED_FOR.get(operator, {})
    for key, base in samples[reference].items():
        if key in skipped:
            diagnostics[key] = {"status": "not_scored", "reason": skipped[key]}
            continue
        levels = np.stack([samples[name][key] for name in names])
        if key == "g_r":
            diagnostics[key] = _score_vector(
                levels, base, samples[control][key], amplitudes, z, vector
            )
        else:
            diagnostics[key] = _score_diagnostic(
                key, levels, base, samples[control][key], amplitudes, z
            )
    return {"branches": [control, *names], "diagnostics": diagnostics}


def _score_diagnostic(
    key: str,
    levels: FloatArray,
    base: FloatArray,
    control: FloatArray,
    amplitudes: Sequence[float],
    z: float,
) -> dict[str, Any]:
    """Return one diagnostic's detection, (L, W, M) levels, as JSON values.

    A diagnostic that cannot be scored is reported with the status
    ``not_scored`` and a reason, so that it never stops the others: the
    centred S_Q(0) below ``S_Q_CENTRED_MIN_PARENTS`` parents, and any
    diagnostic whose paired differences from ``base`` have exactly no spread
    in some window (every parent moved by one amount, as a copied file
    would). The centred S_Q(0) error is corrected for its shared <q>
    (``conventions.S_Q_CENTRED_PAIRED``).
    """
    parents = base.shape[1]
    if key == "centred_s_q0" and parents < S_Q_CENTRED_MIN_PARENTS:
        return {
            "status": "not_scored",
            "reason": f"not scored below M = {S_Q_CENTRED_MIN_PARENTS} parents "
            f"(M = {parents}): the contributions share <q>, so their paired "
            "differences are equal at M = 2",
        }
    estimates = _paired_estimates(levels, base, control)
    if key == "centred_s_q0":
        factor = _centred_error_factor(parents)
        estimates = [Estimate(e.value, factor * e.error) for e in estimates]
    flat = _no_spread(estimates, amplitudes)
    if flat is not None:
        return {"status": "not_scored", "reason": flat}
    detection = detection_threshold(
        estimates,
        np.concatenate([[0.0], amplitudes]),
        reference=Estimate(np.zeros(()), np.zeros(())),
        replicas=parents,
        reference_replicas=parents,
        z=z,
    )
    return {"status": "scored", **_diagnostic_report(detection, estimates, base)}


def _int_or_float(text: str) -> int | float:
    """Return a command-line number as an int when it is one, else a float."""
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None


def _check_g_r(g_r: Any, vector_rule: str, z: float) -> None:
    """Raise unless ``g_r`` is None or ``(r_max, n_bins)`` and the rule is known.

    NumPy numbers count as numbers (D-224). With g(r), z must leave a
    per-bin level ``alpha / (2 n_bins)`` of at least the smallest normal
    float, or the critical value would overflow after every run (D-223).
    """
    if vector_rule not in VECTOR_RULES:
        raise ValidationError(
            f"vector_rule must be one of {list(VECTOR_RULES)}, got {vector_rule!r}"
        )
    if g_r is None:
        return
    if not isinstance(g_r, tuple | list) or len(g_r) != 2:
        raise ValidationError(f"g_r must be (r_max, n_bins), got {g_r!r}")
    r_max, n_bins = g_r
    if not _is_real(r_max) or not math.isfinite(r_max) or r_max <= 0.0:
        raise ValidationError(f"g_r r_max must be positive and finite, got {r_max!r}")
    whole = isinstance(n_bins, int | np.integer) and not isinstance(n_bins, bool)
    if not whole or not 1 <= n_bins <= G_R_MAX_BINS:
        raise ValidationError(
            f"g_r n_bins must be an int from 1 to {G_R_MAX_BINS}, got {n_bins!r}"
        )
    per_bin = math.erfc(z / math.sqrt(2.0)) / (2.0 * int(n_bins))
    if per_bin < sys.float_info.min:
        raise ValidationError(
            f"z = {z:g} with {int(n_bins)} bins of g(r) leaves a per-bin level "
            f"alpha / (2 n_bins) = {per_bin:g}, below the smallest normal float; "
            "lower z"
        )


def _is_real(value: Any) -> bool:
    """Return whether ``value`` is a real number (NumPy included), not a bool."""
    return isinstance(value, int | float | np.integer | np.floating) and not (
        isinstance(value, bool | np.bool_)
    )


def _check_r_max(analysed: AnalysedSet, r_max: float) -> None:
    """Raise unless r_max fits half the shortest edge of the most aligned cell."""
    stretch = analysed.align_stretch
    edges = [
        length * math.exp(stretch if a == analysed.axis else -stretch / 2.0)
        for a, length in enumerate(analysed.box_lengths)
    ]
    if r_max > 0.5 * min(edges):
        raise ValidationError(
            f"g_r r_max {r_max:g} exceeds half the shortest edge of the most "
            f"aligned cell, {0.5 * min(edges):g} (box {list(analysed.box_lengths)}, "
            f"align {stretch:g} along axis {analysed.axis})"
        )


def _g_r_option(g_r: tuple[float, int] | None) -> dict[str, Any] | None:
    """Return the g(r) options as recorded in detection.json."""
    if g_r is None:
        return None
    return {
        "r_max": float(g_r[0]),
        "n_bins": int(g_r[1]),
        "min_pairs": float(ARTIFACT_G_R_MIN_PAIRS),
    }


def _pair_samples(
    ensemble: TrajectoryEnsemble,
    axis: FloatArray,
    g_r: tuple[float, int],
    execution: ExecutionPolicy | None,
) -> FloatArray:
    """Return g(r) per window and parent, (W, M, B), each window's frames averaged."""
    result = ensemble.evaluate_windows(
        window_mean,
        frame_observable=pair_correlation,
        r_max=float(g_r[0]),
        n_bins=int(g_r[1]),
        windows=axis.tolist(),
        execution=execution,
        retain_samples=True,
    )
    return _samples(result)


def _g_r_bins(
    g: FloatArray, g_r: tuple[float, int], analysed: AnalysedSet, n_beads: int
) -> GrBins:
    """Return the bins of g(r) to score and every bin's centre.

    A bin is kept when zero0's mean pair count per frame, ``mean(g_b) N (N -
    1) / 2 v_b / V`` over its windows and parents, is at least
    ``ARTIFACT_G_R_MIN_PAIRS`` (``pair_correlation``'s normalization
    inverted, V the parents' volume, which the operators keep).
    """
    edges = np.linspace(0.0, float(g_r[0]), int(g_r[1]) + 1)
    pairs = _g_r_pair_counts(g, g_r, analysed.box_lengths, n_beads)
    centres: FloatArray = 0.5 * (edges[:-1] + edges[1:])
    return pairs >= ARTIFACT_G_R_MIN_PAIRS, centres


def _g_r_pair_counts(
    g: FloatArray,
    g_r: tuple[float, int],
    box_lengths: Sequence[float],
    n_beads: int,
) -> FloatArray:
    """Return the mean pairs per frame in each bin, ``g`` of shape (..., B).

    ``pair_correlation``'s normalization inverted, ``g_b N (N - 1) / 2 v_b /
    V``, averaged over every leading axis (windows and parents). V is the
    volume of ``box_lengths``, the first parent's box: the sets this reads
    share one box, which the operators keep.
    """
    edges = np.linspace(0.0, float(g_r[0]), int(g_r[1]) + 1)
    shells = (4.0 * np.pi / 3.0) * np.diff(edges**3)
    volume = math.prod(box_lengths)
    mean = g.reshape(-1, g.shape[-1]).mean(axis=0)
    pairs: FloatArray = mean * (0.5 * n_beads * (n_beads - 1)) * shells / volume
    return pairs


def _score_vector(
    levels: FloatArray,
    base: FloatArray,
    control: FloatArray,
    amplitudes: Sequence[float],
    z: float,
    vector: tuple[GrBins | None, str],
) -> dict[str, Any]:
    """Return g(r)'s detection, (L, W, M, B) levels, as JSON values.

    Not scored, with a reason, when no bin has enough pairs, when the rule
    is ``sign_flip`` and M is outside its range, or when a kept bin's paired
    differences have no spread in some branch and window.
    """
    bins, rule = vector
    assert bins is not None, "g(r) is sampled only with its bins"
    keep = bins[0]
    if not keep.any():
        return {
            "status": "not_scored",
            "reason": "not scored: no bin of g(r) has "
            f"{ARTIFACT_G_R_MIN_PAIRS:g} pairs per frame in zero0 "
            "(ARTIFACT_G_R_MIN_PAIRS); a larger r_max or wider bins hold more",
        }
    parents = base.shape[1]
    least = sign_flip_min_parents(math.erfc(z / math.sqrt(2.0)))
    flips = least <= parents <= SIGN_FLIP_MAX_PARENTS
    if rule == "sign_flip" and not flips:
        return {
            "status": "not_scored",
            "reason": f"not scored: sign_flip needs M = {least} to "
            f"{SIGN_FLIP_MAX_PARENTS} parents at z = {z:g}, got M = {parents}",
        }
    levels, base, control = levels[..., keep], base[..., keep], control[..., keep]
    estimates = _paired_estimates(levels, base, control)
    for amplitude, estimate in zip([0.0, *amplitudes], estimates, strict=True):
        flat = np.argwhere(estimate.error == 0.0)
        if flat.size:
            return {
                "status": "not_scored",
                "reason": f"no spread: the paired differences at lambda = "
                f"{amplitude:g} have a zero standard error in (window, kept bin) "
                f"{flat.tolist()}",
            }
    result = paired_vector_detection(levels, base, control, amplitudes, z=z, rule=rule)
    report = _diagnostic_report(result.detection, estimates, base)
    report["vector"] = _vector_fields(result, estimates, bins, parents)
    if result.rule == "bonferroni" and flips:
        flip = paired_vector_detection(
            levels, base, control, amplitudes, z=z, rule="sign_flip"
        ).detection
        report["vector"]["sign_flip"] = {
            "level": sign_flip_level(flip.alpha, parents),
            "critical": flip.critical.tolist(),
            "detected": flip.detected.tolist(),
            "lambda_star": _stars(flip.lambda_star),
        }
    return {"status": "scored", **report}


def _vector_fields(
    result: VectorDetection,
    estimates: Sequence[Estimate],
    bins: GrBins,
    parents: int,
) -> dict[str, Any]:
    """Return the ``vector`` fields of g(r)'s report.

    The rule and the level it attains (alpha for Bonferroni, ``k / n`` for
    sign-flip), the family, the kept bin centres and the count excluded, the
    r of the largest ``|t|`` per branch and window, the critical value of a
    scalar at the same M, and the smallest per-bin paired difference each
    branch could have detected, ``critical x standard error`` (L + 1, W, B):
    at small M it shows that "undetected" means "could not have been".
    """
    keep, centres = bins
    r = centres[keep]
    detection = result.detection
    errors = np.stack([e.error for e in estimates])
    return {
        "rule": result.rule,
        "level": detection.alpha
        if result.rule == "bonferroni"
        else sign_flip_level(detection.alpha, parents),
        "family": result.family,
        "r": r.tolist(),
        "excluded_bins": int((~keep).sum()),
        "peak_r": r[result.peak_bin].tolist(),
        "scalar_critical": bonferroni_critical(detection.alpha, parents, 1),
        "smallest_detectable_difference": (
            detection.critical[..., None] * errors
        ).tolist(),
    }


def _check_scored(operators: Mapping[str, Mapping[str, Any]]) -> None:
    """Raise if no diagnostic of any operator could be scored (a broken set)."""
    entries = [
        (operator, key, entry)
        for operator, report in operators.items()
        for key, entry in report["diagnostics"].items()
    ]
    if entries and all(entry["status"] != "scored" for _, _, entry in entries):
        operator, key, entry = entries[0]
        raise ValidationError(
            "no diagnostic can be scored, as when the two lambda = 0 branches "
            f"are copies; e.g. {operator} {key}: {entry['reason']}"
        )


def _no_spread(
    estimates: Sequence[Estimate], amplitudes: Sequence[float]
) -> str | None:
    """Return why a branch's paired differences cannot be scored, or None."""
    for amplitude, estimate in zip([0.0, *amplitudes], estimates, strict=True):
        windows = np.flatnonzero(np.asarray(estimate.error).reshape(-1) == 0.0)
        if windows.size:
            return (
                f"no spread: the paired differences at lambda = {amplitude:g} "
                f"have a zero standard error in windows {windows.tolist()}"
            )
    return None


def _diagnostic_report(
    detection: Detection, estimates: Sequence[Estimate], base: FloatArray
) -> dict[str, Any]:
    """Return one diagnostic's detection as JSON values, every number finite."""
    return {
        "amplitudes": detection.amplitudes.tolist(),
        "difference": {
            "value": [e.value.tolist() for e in estimates],
            "error": [e.error.tolist() for e in estimates],
        },
        "score": detection.score.tolist(),
        "critical": detection.critical.tolist(),
        "detected": detection.detected.tolist(),
        "alpha": detection.alpha,
        "lambda_star": _stars(detection.lambda_star),
        "control": {
            "fired": int(detection.false_positive.sum()),
            "windows": int(detection.false_positive.size),
        },
        "zero_spread": base.std(axis=1, ddof=1).tolist(),
    }


def _stars(lambda_star: FloatArray) -> list[dict[str, Any]]:
    """Return lambda* per window as a number, or null with its status."""
    stars: list[dict[str, Any]] = []
    for star in lambda_star.tolist():
        if math.isnan(star):
            stars.append({"value": None, "status": "control_fired"})
        elif math.isinf(star):
            stars.append({"value": None, "status": "undetected"})
        else:
            stars.append({"value": star, "status": "detected"})
    return stars


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    """Write the report as strict JSON; a refusal names the non-finite number."""
    try:
        write_json(path, dict(report), strict=True)  # the one strict writer (D-070)
    except ValidationError:
        raise ValidationError(f"{path} would hold {non_finite(report)}") from None


def _star_text(star: Mapping[str, Any]) -> str:
    """Return one window's lambda* for printing."""
    return f"{star['value']:g}" if star["value"] is not None else star["status"]
