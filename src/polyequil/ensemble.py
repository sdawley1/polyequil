"""
Time-resolved averaging of observables over independent trajectories.

Adapted from heteromorph's ``ensemble.py``. A :class:`TrajectoryEnsemble` holds
M independent replicas (lazy :class:`~polyequil.trajectory.Trajectory` views).
Evaluation creates one task per (replica, frame) or (replica, window), runs the
tasks under an :class:`~polyequil.execution.ExecutionPolicy`, and reduces each
time slice across replicas only. Frames of one trajectory are never averaged
together: they are correlated, and the reported standard error assumes
independent samples.

Sam Dawley
10/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import contextlib
import functools
import inspect
import logging
import pickle
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

from polyequil._metadata import freeze_mapping, metadata_equal, thaw_metadata
from polyequil._randomness import (
    StreamRoot,
    child_generator,
    find_random_state,
    root_stream,
)

# ----- local -----
from polyequil._validation import is_int
from polyequil.accumulators import Accumulator, SampleStore, WelfordAccumulator
from polyequil.backends import BACKENDS
from polyequil.errors import EnsembleError, ValidationError
from polyequil.execution import ExecutionPolicy, execute
from polyequil.results import (
    Coordinates,
    ObservableResult,
    frozen_values,
    results_compatible,
)
from polyequil.topology import ChainTopology
from polyequil.trajectory import FrameRef, Trajectory, TrajectoryWindow

# ============================================================
# CONSTANTS
# ============================================================

KINDS: tuple[str, ...] = ("frame", "window")
RESERVED_PARAMETERS: tuple[str, ...] = ("threads", "rng")
_BY_KEYWORD = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
_LOG = logging.getLogger(__name__)

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
Observable = Callable[..., ObservableResult]
Payload = tuple[
    Any, Observable, Mapping[str, Any], int, StreamRoot | None, tuple[int, int]
]


@dataclass(frozen=True, slots=True, eq=False)
class TimeResolvedResult:
    """The ensemble mean of one observable at each time slice.

    Returned by :meth:`TrajectoryEnsemble.evaluate` and
    :meth:`TrajectoryEnsemble.evaluate_windows`; arrays are read-only. With
    one replica there is no uncertainty and both deviations are ``None``; an
    unavailable uncertainty is never reported as zero. ``==`` compares every
    field exactly (arrays with dtype and shape, NaN matching NaN in the same
    place); results are not hashable.

    Attributes
    ----------
    kind : str
        ``"frame"`` or ``"window"``.
    times : numpy.ndarray
        Frame times, shape (T,), or ``[t_start, t_stop]`` rows, shape (T, 2).
    mean : numpy.ndarray
        Mean across replicas, shape ``(T, *value_shape)``.
    standard_deviation : numpy.ndarray or None
        Sample standard deviation across replicas (``ddof=1``), or an
        effective value where ``metadata["uncertainty"]`` says so (the
        centred S_Q(0) of :mod:`polyequil.indices`), shape of ``mean``;
        ``None`` for one replica.
    standard_error : numpy.ndarray or None
        ``standard_deviation / sqrt(replica_count)``; ``None`` for one
        replica.
    replica_count : int
        Number of replicas M.
    coordinates : Coordinates
        What each axis of a value means (e.g. the ``k`` shells of a structure
        factor), shared by every slice.
    metadata : Mapping[str, Any]
        Provenance: observable, parameters, replica files, execution policy.
    samples : numpy.ndarray or None
        Every replica's value, shape ``(T, M, *value_shape)``; kept only with
        ``retain_samples=True``.

    Raises
    ------
    ValidationError
        If ``kind`` is not ``"frame"`` or ``"window"``, ``replica_count`` is
        not a positive int, ``times`` does not fit ``kind``, ``mean`` does not
        have one row per time slice, the coordinates do not fit the value
        shape, the deviations are given for one replica or missing for more
        (or negative, of the wrong shape, or with ``standard_error`` not
        ``standard_deviation / sqrt(M)``), ``samples`` is not of shape
        ``(T, M, *value_shape)``, or ``metadata`` is not a mapping.

    Examples
    --------
    A scalar observable from one replica at two frame times:

    >>> from polyequil.results import SeparableAxes
    >>> result = TimeResolvedResult(
    ...     "frame", [0.0, 1.0], [2.0, 3.0], None, None, 1, SeparableAxes(), {}
    ... )
    >>> result.mean.tolist(), result.has_uncertainty
    ([2.0, 3.0], False)
    >>> TimeResolvedResult(
    ...     "frame", [0.0, 1.0], [2.0], None, None, 1, SeparableAxes(), {}
    ... )
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: mean must have one row per time slice
    """

    kind: str
    times: FloatArray
    mean: NDArray[Any]
    standard_deviation: FloatArray | None
    standard_error: FloatArray | None
    replica_count: int
    coordinates: Coordinates
    metadata: Mapping[str, Any]
    samples: NDArray[Any] | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValidationError(f"kind must be one of {KINDS}, not {self.kind!r}")
        if not is_int(self.replica_count) or self.replica_count < 1:
            raise ValidationError("replica_count must be a positive int")
        times = np.array(self.times, dtype=np.float64)
        if times.shape[1:] != ((2,) if self.kind == "window" else ()):
            raise ValidationError(f"times shape {times.shape} does not fit {self.kind}")
        times.setflags(write=False)
        mean = frozen_values(self.mean)
        if mean.shape[:1] != times.shape[:1]:
            raise ValidationError("mean must have one row per time slice")
        self.coordinates.validate_against(mean.shape[1:])
        _validate_uncertainty(self, mean.shape)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "mean", mean)
        if self.samples is not None:
            samples = frozen_values(self.samples)
            expected = (mean.shape[0], self.replica_count, *mean.shape[1:])
            if samples.shape != expected:
                raise ValidationError(f"samples shape {samples.shape} != {expected}")
            object.__setattr__(self, "samples", samples)
        metadata = freeze_mapping(self.metadata, role="metadata", allow_opaque=True)
        object.__setattr__(self, "metadata", metadata)

    @property
    def has_uncertainty(self) -> bool:
        """Return whether standard deviations and errors are available."""
        return self.standard_error is not None

    def __eq__(self, other: object) -> bool:
        """Return whether every field is exactly equal, NaN matching NaN."""
        if not isinstance(other, TimeResolvedResult):
            return NotImplemented
        # bool(): a NumPy replica_count would make == return np.bool_.
        same = bool(
            self.kind == other.kind
            and self.replica_count == other.replica_count
            and self.coordinates == other.coordinates
        )
        return same and all(
            metadata_equal(getattr(self, name), getattr(other, name))
            for name in (
                "times",
                "mean",
                "standard_deviation",
                "standard_error",
                "metadata",
                "samples",
            )
        )

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild through the constructor so arrays and metadata stay frozen."""
        return (
            type(self),
            (
                self.kind,
                self.times,
                self.mean,
                self.standard_deviation,
                self.standard_error,
                self.replica_count,
                self.coordinates,
                thaw_metadata(self.metadata),
                self.samples,
            ),
        )


class TrajectoryEnsemble:
    """Independent replica trajectories of one system, evaluated slice by slice.

    Parameters
    ----------
    trajectories : Iterable[Trajectory | str | Path]
        One file per independent replica. Paths must be distinct, topologies
        identical, and any ``root_seed`` attributes distinct.

    Raises
    ------
    ValidationError
        If there is no trajectory, a file appears twice, two topologies or
        unit systems differ, or two replicas share a ``root_seed``.
    FileNotFoundError
        If a path does not exist (from :class:`~polyequil.trajectory.Trajectory`).
    FormatError
        If a file lacks the ``polyequil-1`` schema or its datasets (from
        :class:`~polyequil.trajectory.Trajectory`).

    Examples
    --------
    Two one-frame replicas of a three-bead rod, with bonds of length 1
    (``R_g^2 = 2/3``) and 2 (``R_g^2 = 8/3``); the mean is ``5/3`` and the
    standard error of two values ``a, b`` is ``|a - b| / 2 = 1``:

    >>> import tempfile
    >>> from pathlib import Path
    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.ensemble import TrajectoryEnsemble
    >>> from polyequil.io.hdf5 import TrajectoryWriter
    >>> from polyequil.observables.chain import radius_of_gyration
    >>> from polyequil.topology import linear_chains
    >>> topology = linear_chains([3])
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    >>> rod = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    >>> images = np.zeros((3, 3), dtype=np.int32)
    >>> folder = tempfile.TemporaryDirectory()
    >>> paths = [Path(folder.name) / f"replica{r}.h5" for r in (1, 2)]
    >>> for bond, path in zip((1.0, 2.0), paths):
    ...     with TrajectoryWriter(path, topology) as writer:
    ...         frame = ChainConfiguration(box, bond * rod, images, topology, 0, 0.0)
    ...         writer.append(frame)
    >>> ensemble = TrajectoryEnsemble(paths)
    >>> result = ensemble.evaluate(radius_of_gyration)
    >>> result.mean.round(12).tolist(), result.standard_error.round(12).tolist()
    ([1.666666666667], [1.0])
    >>> folder.cleanup()
    """

    __slots__ = ("_trajectories",)

    def __init__(self, trajectories: Iterable[Trajectory | str | Path]) -> None:
        items = tuple(
            t if isinstance(t, Trajectory) else Trajectory(t) for t in trajectories
        )
        if not items:
            raise ValidationError("an ensemble needs at least one trajectory")
        _check_independent(items)
        self._trajectories = items

    def __len__(self) -> int:
        return len(self._trajectories)

    def __repr__(self) -> str:
        return f"TrajectoryEnsemble({len(self)} replicas)"

    @property
    def trajectories(self) -> tuple[Trajectory, ...]:
        """Return the replicas in order."""
        return self._trajectories

    @property
    def topology(self) -> ChainTopology:
        """Return the topology shared by every replica."""
        return self._trajectories[0].topology

    def evaluate(
        self,
        observable: Observable,
        *,
        times: Sequence[float] | None = None,
        execution: ExecutionPolicy | None = None,
        retain_samples: bool = False,
        random_seed: object = None,
        **parameters: Any,
    ) -> TimeResolvedResult:
        """Evaluate a frame observable at each time and average across replicas.

        Each time slice is averaged across replicas only, never across times,
        because frames of one trajectory are correlated.

        Parameters
        ----------
        observable : Callable[..., ObservableResult]
            Called as ``observable(frame, *, threads=k, **parameters)``, with k
            the policy's ``threads_per_worker`` (1 unless asked for), on one
            :class:`~polyequil.configuration.ChainConfiguration`, e.g.
            :func:`~polyequil.observables.chain.radius_of_gyration`.
        times : Sequence[float] or None, optional
            Frame times to evaluate; ``None`` (default) uses every frame, which
            requires all replicas to share one step grid.
        execution : ExecutionPolicy or None, optional
            CPU budget; ``None`` (default) runs serially. Every policy gives
            bit-identical results.
        retain_samples : bool, optional
            Also keep each replica's value as ``result.samples``.
        random_seed : int, sequence of int, SeedSequence or None, optional
            Seeds the ``rng`` of observables that declare one (one stream per
            task); ``None`` draws fresh entropy and records it.
        **parameters : Any
            Passed to the observable on every call (``threads`` and ``rng`` are
            reserved).

        Returns
        -------
        TimeResolvedResult
            ``times`` of shape (T,); ``mean`` and ``standard_error`` of shape
            ``(T, *value_shape)``.

        Raises
        ------
        ValidationError
            If a requested time is missing from a replica (or, with
            ``times=None``, the step grids differ), or the observable, its
            parameters, ``random_seed`` or ``execution`` are invalid, or a
            device backend (``"cupy"``), passed as ``backend=`` or bound by
            ``functools.partial`` to the observable or ``frame_observable``,
            is given with a policy other than ``serial``.
        EnsembleError
            If the observable fails on a task or tasks return results that cannot
            be averaged; the message names the replica and time.

        Examples
        --------
        Two replicas of a three-bead rod, frames at t = 0 and 1. ``R_g^2 = 2 b^2 / 3``
        for bond length ``b``; at t = 1 the bonds are 2 and 4, so the mean of 8/3
        and 32/3 is 20/3 with standard error ``|a - b| / 2 = 4``:

        >>> import tempfile
        >>> from pathlib import Path
        >>> import numpy as np
        >>> from polyequil import Box, ChainConfiguration, TrajectoryEnsemble
        >>> from polyequil.topology import linear_chains
        >>> from polyequil.io.hdf5 import TrajectoryWriter
        >>> from polyequil.observables.chain import radius_of_gyration
        >>> chain, box = linear_chains([3]), Box(np.zeros(3), np.full(3, 10.0))
        >>> rod = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
        >>> images = np.zeros((3, 3), dtype=np.int32)
        >>> folder = tempfile.TemporaryDirectory()
        >>> paths = [Path(folder.name) / f"rep{r}.h5" for r in (1, 2)]
        >>> for bonds, path in zip([(1.0, 2.0), (1.0, 4.0)], paths):
        ...     with TrajectoryWriter(path, chain) as writer:
        ...         for t, b in enumerate(bonds):
        ...             frame = ChainConfiguration(box, b * rod, images, chain, t, t)
        ...             writer.append(frame)
        >>> ensemble = TrajectoryEnsemble(paths)
        >>> result = ensemble.evaluate(radius_of_gyration)
        >>> result.times.tolist(), result.mean.round(6).tolist()
        ([0.0, 1.0], [0.666667, 6.666667])
        >>> result.standard_error.round(6).tolist()
        [0.0, 4.0]
        >>> folder.cleanup()
        """
        indices, axis = self._frame_indices(times)
        grid = [
            [
                FrameRef(traj.path, int(column[r]))
                for r, traj in enumerate(self._trajectories)
            ]
            for column in indices
        ]
        return self._run(
            "frame",
            axis,
            grid,
            observable,
            execution,
            retain_samples,
            random_seed,
            parameters,
        )

    def evaluate_windows(
        self,
        observable: Observable,
        *,
        windows: Sequence[tuple[float, float]],
        execution: ExecutionPolicy | None = None,
        retain_samples: bool = False,
        random_seed: object = None,
        **parameters: Any,
    ) -> TimeResolvedResult:
        """Evaluate a window observable on each ``[t_start, t_stop]`` window.

        Like :meth:`evaluate`, but each task gets every frame of one window from
        one replica, for quantities that need several frames, such as a time
        average or a small-k limit.

        Parameters
        ----------
        observable : Callable[..., ObservableResult]
            Called as ``observable(window, *, threads=k, **parameters)``, with k
            the policy's ``threads_per_worker`` (1 unless asked for), on one
            :class:`~polyequil.trajectory.WindowData`, e.g.
            :func:`~polyequil.observables.window.window_mean` or
            :func:`~polyequil.observables.extrapolation.small_k_limit`.
        windows : Sequence[tuple[float, float]]
            ``(t_start, t_stop)`` pairs, both ends inclusive.
        execution, retain_samples, random_seed, **parameters
            As in :meth:`evaluate`.

        Returns
        -------
        TimeResolvedResult
            ``times`` holds the windows, shape (T, 2).

        Raises
        ------
        ValidationError
            If ``windows`` is empty or reversed, a replica has no frame in a
            window, or the arguments are invalid as in :meth:`evaluate`.
        EnsembleError
            As in :meth:`evaluate`.

        Examples
        --------
        The replicas of :meth:`evaluate`, with ``R_g^2`` first averaged over
        [0, 1] in each: 5/3 and 17/3, so the mean is 11/3 with standard error 2:

        >>> import tempfile
        >>> from pathlib import Path
        >>> import numpy as np
        >>> from polyequil import Box, ChainConfiguration, TrajectoryEnsemble
        >>> from polyequil.topology import linear_chains
        >>> from polyequil.io.hdf5 import TrajectoryWriter
        >>> from polyequil.observables.chain import radius_of_gyration
        >>> chain, box = linear_chains([3]), Box(np.zeros(3), np.full(3, 10.0))
        >>> rod = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
        >>> images = np.zeros((3, 3), dtype=np.int32)
        >>> folder = tempfile.TemporaryDirectory()
        >>> paths = [Path(folder.name) / f"rep{r}.h5" for r in (1, 2)]
        >>> for bonds, path in zip([(1.0, 2.0), (1.0, 4.0)], paths):
        ...     with TrajectoryWriter(path, chain) as writer:
        ...         for t, b in enumerate(bonds):
        ...             frame = ChainConfiguration(box, b * rod, images, chain, t, t)
        ...             writer.append(frame)
        >>> ensemble = TrajectoryEnsemble(paths)
        >>> from polyequil.observables.window import window_mean
        >>> result = ensemble.evaluate_windows(
        ...     window_mean, windows=[(0.0, 1.0)], frame_observable=radius_of_gyration
        ... )
        >>> result.mean.round(6).tolist(), result.standard_error.round(6).tolist()
        ([3.666667], [2.0])
        >>> folder.cleanup()
        """
        axis = np.array(windows, dtype=np.float64).reshape(-1, 2)
        if axis.shape[0] == 0 or np.any(axis[:, 1] < axis[:, 0]):
            raise ValidationError("windows must be non-empty (t_start <= t_stop) pairs")
        grid = [
            [traj.window(float(t0), float(t1)) for traj in self._trajectories]
            for t0, t1 in axis
        ]
        return self._run(
            "window",
            axis,
            grid,
            observable,
            execution,
            retain_samples,
            random_seed,
            parameters,
        )

    def _frame_indices(
        self, times: Sequence[float] | None
    ) -> tuple[list[NDArray[np.int64]], FloatArray]:
        """Return per-slice replica frame indices and the slice times."""
        first = self._trajectories[0]
        if times is None:
            for traj in self._trajectories[1:]:
                if not np.array_equal(traj.steps, first.steps):
                    raise ValidationError(
                        f"{traj.path.name} has a different step grid from "
                        f"{first.path.name}; pass explicit times="
                    )
            count = len(first)
            columns = [np.full(len(self), i, dtype=np.int64) for i in range(count)]
            return columns, np.array(first.times, dtype=np.float64)
        axis = np.array(times, dtype=np.float64).reshape(-1)
        if axis.size == 0:
            raise ValidationError("times must not be empty")
        columns = [
            np.array([traj.index_of_time(float(t)) for traj in self._trajectories])
            for t in axis
        ]
        return columns, axis

    def _run(
        self,
        kind: str,
        axis: FloatArray,
        grid: list[list[Any]],
        observable: Observable,
        execution: ExecutionPolicy | None,
        retain_samples: bool,
        random_seed: object,
        parameters: dict[str, Any],
    ) -> TimeResolvedResult:
        """Validate, execute (slice-major, replica-minor), and reduce per slice."""
        policy = _validated_call(observable, execution, retain_samples, parameters)
        accepts_rng = _validate_observable(observable)
        if random_seed is not None and not accepts_rng:
            raise ValidationError("random_seed given but the observable takes no rng")
        root, randomness = root_stream(random_seed) if accepts_rng else (None, None)
        m, threads = len(self), policy.threads_per_worker
        assert threads is not None, "resolved at construction"
        payloads: list[Payload] = [
            (handle, observable, parameters, threads, root, (r, t))
            for t, row in enumerate(grid)
            for r, handle in enumerate(row)
        ]
        worker = _evaluate_frame if kind == "frame" else _evaluate_window
        label = self._labeller(kind, axis)
        stores = [_new_accumulator(retain_samples) for _ in grid]
        _LOG.debug(
            "%s: %d tasks (%d replicas x %d %s slices), mode %s",
            _observable_name(observable), len(payloads), m, len(grid), kind,
            policy.mode,
        )  # fmt: skip
        reference = _reduce(
            execute(policy, worker, payloads, label=label), stores, m, label
        )
        metadata = self._metadata(
            kind, observable, parameters, reference, policy, randomness
        )
        return _assemble(kind, axis, stores, m, reference, metadata, retain_samples)

    def _labeller(self, kind: str, axis: FloatArray) -> Callable[[int], str]:
        """Return a function naming flat task ``i`` for error messages."""
        names = [traj.path.name for traj in self._trajectories]
        m = len(names)

        def label(index: int) -> str:
            t, r = divmod(index, m)
            where = (
                f"t = {axis[t]:g}" if kind == "frame" else f"window {axis[t].tolist()}"
            )
            return f"replica {r} ({names[r]}) at {where}"

        return label

    def _metadata(
        self,
        kind: str,
        observable: Observable,
        parameters: Mapping[str, Any],
        reference: ObservableResult,
        policy: ExecutionPolicy,
        randomness: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Return provenance for the result."""
        return {
            "kind": kind,
            "observable": _observable_name(observable),
            "parameters": freeze_mapping(
                parameters, role="parameters", allow_opaque=True
            ),
            "convention": reference.convention,
            "replica_files": tuple(str(t.path) for t in self._trajectories),
            "root_seeds": tuple(
                t.attrs.get("root_seed", -1) for t in self._trajectories
            ),
            "weighting": "equal across replicas",
            "uncertainty": {
                "standard_deviation": "sample_ddof_1 across replicas",
                "standard_error": "standard_deviation/sqrt(replica_count)",
                "assumption": "independent replicas",
            },
            "execution": policy.describe(),
            "randomness": randomness,
        }


# ============================================================
# WORKERS (module level so they pickle)
# ============================================================


def _evaluate_frame(payload: Payload) -> ObservableResult:
    """Load one frame and evaluate the observable on it."""
    ref: FrameRef = payload[0]
    return _call(ref.load(), payload)


def _evaluate_window(payload: Payload) -> ObservableResult:
    """Load one window and evaluate the observable on it."""
    window: TrajectoryWindow = payload[0]
    return _call(window.load(), payload)


def _call(item: object, payload: Payload) -> ObservableResult:
    """Call the observable with the reserved keywords and check its return."""
    _, observable, parameters, threads, root, key = payload
    if root is None:
        result = observable(item, threads=threads, **parameters)
    else:
        result = observable(
            item, threads=threads, rng=child_generator(root, key), **parameters
        )
    if not isinstance(result, ObservableResult):
        raise ValidationError("an observable must return an ObservableResult")
    return result


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _check_independent(items: tuple[Trajectory, ...]) -> None:
    """Refuse repeated files, differing topologies or units, and repeated seeds."""
    paths = [t.path for t in items]
    if len(set(paths)) != len(paths):
        raise ValidationError("the same trajectory file appears more than once")
    for traj in items[1:]:
        if traj.topology != items[0].topology:
            raise ValidationError(f"{traj.path.name} has a different topology")
        if traj.header.units != items[0].header.units:
            raise ValidationError(
                f"{traj.path.name} is in {traj.header.units!r} units, "
                f"{items[0].path.name} in {items[0].header.units!r}"
            )
    seeds = [t.attrs["root_seed"] for t in items if "root_seed" in t.attrs]
    if len(set(seeds)) != len(seeds):
        raise ValidationError(
            "two replicas share a root_seed; they are not independent"
        )


def _validated_call(
    observable: Observable,
    execution: ExecutionPolicy | None,
    retain_samples: bool,
    parameters: Mapping[str, Any],
) -> ExecutionPolicy:
    """Check every caller argument before any task runs; return the policy."""
    if execution is not None and not isinstance(execution, ExecutionPolicy):
        raise ValidationError("execution must be an ExecutionPolicy or None")
    if not isinstance(retain_samples, bool):
        raise ValidationError("retain_samples must be a bool")
    reserved = [name for name in RESERVED_PARAMETERS if name in parameters]
    if reserved:
        raise ValidationError(
            f"{reserved} are injected by the ensemble; pass random_seed= for rng"
        )
    for value, where in ((parameters, "parameters"), (observable, "observable")):
        found = find_random_state(value, where)
        if found is not None:
            raise ValidationError(
                f"{found} contains random state; stochastic observables must "
                "declare rng and receive streams through random_seed="
            )
    policy = execution or ExecutionPolicy()
    _check_device_policy(policy, observable, parameters)
    if policy.mode != "serial":
        try:
            pickle.dumps((observable, dict(parameters)))
        except Exception as exc:
            raise ValidationError(
                "parallel execution needs a picklable, module-level observable and "
                f"parameters ({exc})"
            ) from exc
    return policy


def _check_device_policy(
    policy: ExecutionPolicy, observable: Observable, parameters: Mapping[str, Any]
) -> None:
    """Refuse a device backend outside serial mode (design 5.1: one device user).

    A device backend is a ``backend`` value in ``BACKENDS`` other than
    ``"numpy"``, passed as a keyword parameter or bound by
    ``functools.partial`` to the observable or to a callable parameter (such
    as ``frame_observable``). A ``backend`` that names no array backend is
    another observable's option and is left alone. A backend hidden inside an
    opaque wrapper (a lambda or closure) cannot be seen here.
    """
    requested = [parameters.get("backend")]
    for candidate in (observable, *parameters.values()):
        if isinstance(candidate, functools.partial):
            requested.append(candidate.keywords.get("backend"))
    devices = sorted(
        {b for b in requested if isinstance(b, str) and b in BACKENDS} - {"numpy"}
    )
    if devices and policy.mode != "serial":
        raise ValidationError(
            f"backend {devices[0]!r} needs ExecutionPolicy('serial'): worker "
            f"processes would contend for the device, got mode {policy.mode!r}"
        )


def _validate_observable(observable: Observable) -> bool:
    """Require a keyword-bindable ``threads``; return whether ``rng`` is declared."""
    if not callable(observable):
        raise ValidationError("an observable must be callable")
    try:
        signature = inspect.signature(observable)
    except (TypeError, ValueError) as exc:
        raise ValidationError("an observable needs an inspectable signature") from exc
    params = signature.parameters
    threads = params.get("threads")
    var_keyword = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if (threads is None and not var_keyword) or (
        threads is not None and threads.kind not in _BY_KEYWORD
    ):
        raise ValidationError(
            "an observable must accept a keyword threads parameter, as in "
            "observable(item, *, threads=1, **parameters)"
        )
    rng = params.get("rng")
    if rng is not None and rng.kind not in _BY_KEYWORD:
        raise ValidationError("an observable rng parameter must be keyword-bindable")
    return rng is not None


def _observable_name(observable: Observable) -> str:
    """Return a module-qualified name for provenance."""
    qualname = getattr(observable, "__qualname__", None)
    if qualname is None:
        return repr(observable)
    module = getattr(observable, "__module__", None)
    return f"{module}.{qualname}" if module else str(qualname)


def _new_accumulator(retain_samples: bool) -> Accumulator:
    """Return an empty accumulator, retaining samples on request."""
    inner = WelfordAccumulator()
    return SampleStore(inner) if retain_samples else inner


def _reduce(
    stream: Generator[tuple[int, Any], None, None],
    stores: list[Accumulator],
    m: int,
    label: Callable[[int], str],
) -> ObservableResult:
    """Fold the ordered task stream into per-slice accumulators.

    Returns the first task's result, the compatibility reference.
    """
    reference: ObservableResult | None = None
    with contextlib.closing(stream) as results:
        for index, result in results:
            if reference is None:
                reference = result
            reason = results_compatible(reference, result)
            if reason is not None:
                raise EnsembleError(
                    f"{label(index)} is incompatible with {label(0)}: {reason}",
                    task_indices=(index,),
                )
            stores[index // m].update(result)
            if index % m == m - 1:  # the stream is ordered: the slice is complete
                _LOG.debug("slice %d reduced over %d replicas", index // m, m)
    if reference is None:
        raise ValidationError("an evaluation needs at least one task")
    return reference


def _assemble(
    kind: str,
    axis: FloatArray,
    stores: list[Accumulator],
    m: int,
    reference: ObservableResult,
    metadata: dict[str, Any],
    retain_samples: bool,
) -> TimeResolvedResult:
    """Stack per-slice statistics into a :class:`TimeResolvedResult`."""
    outcomes = [store.result() for store in stores]
    if any(count != m for _, _, count in outcomes):
        raise EnsembleError("a time slice did not receive every replica")
    mean = np.stack([mean for mean, _, _ in outcomes])
    deviation = error = None
    if m > 1:
        variances = [variance for _, variance, _ in outcomes]
        deviation = np.sqrt(np.stack([v for v in variances if v is not None]))
        error = deviation / np.sqrt(float(m))
    samples = None
    if retain_samples:
        samples = np.stack([s.samples() for s in stores if isinstance(s, SampleStore)])
    return TimeResolvedResult(
        kind, axis, mean, deviation, error, m, reference.coordinates, metadata, samples
    )


def _validate_uncertainty(result: TimeResolvedResult, shape: tuple[int, ...]) -> None:
    """Enforce the single-replica / multi-replica uncertainty contract."""
    deviation, error = result.standard_deviation, result.standard_error
    if result.replica_count == 1:
        if deviation is not None or error is not None:
            raise ValidationError("a single-replica result has no uncertainty")
        return
    if deviation is None or error is None:
        raise ValidationError("a multi-replica result needs deviation and error")
    frozen = []
    for name, value in (("standard_deviation", deviation), ("standard_error", error)):
        array = np.array(value, dtype=np.float64)
        if array.shape != shape or np.any(array < 0.0):
            raise ValidationError(f"{name} must be non-negative with shape {shape}")
        array.setflags(write=False)
        frozen.append(array)
    expected = frozen[0] / np.sqrt(float(result.replica_count))
    if not np.allclose(
        frozen[1], expected, rtol=32 * np.finfo(float).eps, atol=0.0, equal_nan=True
    ):
        raise ValidationError(
            "standard_error must equal deviation / sqrt(replica_count)"
        )
    object.__setattr__(result, "standard_deviation", frozen[0])
    object.__setattr__(result, "standard_error", frozen[1])
