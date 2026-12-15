"""Reusable Hypothesis strategies."""

import copy
from pathlib import Path
from typing import Any

import numpy as np
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.ensemble import TimeResolvedResult
from polyequil.results import ObservableResult, PointSet, SeparableAxes
from polyequil.topology import ChainTopology, linear_chains
from tests.conftest import (
    GREST_CELL,
    STUDY_STAGES,
    ar1_ensemble,
    random_walk_frame,
    study_table,
    window_from_unwrapped,
)

finite = st.floats(
    -1e3, 1e3, allow_nan=False, allow_infinity=False, allow_subnormal=False
)
lengths = st.floats(0.5, 50.0, allow_nan=False, allow_infinity=False)
# Contour distances in Kuhn lengths, from deep in the small-x series to the plateau.
contours = st.floats(1e-12, 1e3, allow_nan=False, allow_infinity=False)
# Small contour distances, where the closed form of the WLC reference cancels.
small_contours = st.floats(1e-12, 1e-4, allow_nan=False, allow_infinity=False)
# Values that are not a real number: what a validated scalar argument must refuse.
not_real_numbers = st.one_of(
    st.text(max_size=5),
    st.none(),
    st.booleans(),
    st.complex_numbers(allow_nan=False, allow_infinity=False),
    st.lists(st.floats(0.1, 10.0), min_size=2, max_size=3),
)
# Booleans, Python and NumPy: never a count or a real number (True is 1).
booleans_of_any_kind = st.sampled_from([True, False, np.True_, np.False_])
# A NumPy integer scalar of any width: a count from an array.
numpy_integers = st.sampled_from([np.int8, np.int16, np.int32, np.int64, np.uint8])
# Complex NumPy scalars: np.number, but not real numbers (D-365).
numpy_complex = st.builds(
    np.complex128, st.complex_numbers(allow_nan=False, allow_infinity=False)
)
# NumPy durations and dates: np.timedelta64 subclasses np.signedinteger, but a
# duration with a unit is not a count or a reduced-unit number (D-371).
numpy_times = st.one_of(
    st.builds(np.timedelta64, st.integers(-5, 5), st.sampled_from(["s", "ns", "D"])),
    st.builds(np.datetime64, st.integers(0, 10**6), st.sampled_from(["s", "D"])),
)
# Ints that no float can hold, of either sign: not finite (D-366, D-370).
ints_beyond_floats = st.integers(2**1024, 2**1100) | st.integers(-(2**1100), -(2**1024))
# Values equal to an axis (0, 1 or 2), or near one, that are not an int: a
# float, a bool, a NumPy float, a 0-d or 1-d array (D-368).
non_integer_axes = st.one_of(
    st.sampled_from([0.0, 1.0, 2.0]),
    st.floats(-3.0, 5.0),
    booleans_of_any_kind,
    st.builds(np.float64, st.sampled_from([0.0, 1.0, 2.0])),
    st.builds(np.array, st.integers(0, 2)),
    st.builds(lambda a: np.array([a]), st.integers(0, 2)),
)
# Temperatures of a melt, epsilon / k_B: from deep in the glass to a hot melt.
temperatures = st.floats(0.05, 5.0)
# What a positive, finite number read from a record must not be.
not_positive_finite = st.one_of(
    st.floats(max_value=0.0, allow_nan=False),
    st.sampled_from([float("nan"), float("inf"), "0.5", None, True]),
)
# Artifact amplitudes lambda the operators act on, and the stretch axis of align.
artifact_levels = st.floats(0.01, 0.4, allow_nan=False)
stretch_axes = st.integers(0, 2)
# An artifact amplitude in units of 1e-4 (an exact branch amplitude), up to 2.
amplitude_steps = st.integers(1, 20_000)
# JSON objects of plain values: what a run record holds.
json_records = st.dictionaries(
    st.text(max_size=8),
    st.one_of(st.integers(), st.floats(allow_nan=False), st.text(max_size=8)),
    max_size=5,
)


@st.composite
def boxes(draw: st.DrawFn) -> Box:
    lo = draw(hnp.arrays(np.float64, 3, elements=st.floats(-10, 10)))
    size = draw(hnp.arrays(np.float64, 3, elements=lengths))
    return Box(lo=lo, lengths=size)


@st.composite
def topologies(
    draw: st.DrawFn, max_chains: int = 6, max_length: int = 12, min_length: int = 1
) -> ChainTopology:
    sizes = draw(
        st.lists(st.integers(min_length, max_length), min_size=1, max_size=max_chains)
    )
    return linear_chains(sizes)


def points(n: int) -> st.SearchStrategy[np.ndarray]:
    return hnp.arrays(np.float64, (n, 3), elements=finite)


@st.composite
def frames(draw: st.DrawFn, box: Box) -> ChainConfiguration:
    """Random-walk chains (bond 0.97, every chain at least two beads) in ``box``."""
    top = draw(topologies(min_length=2))
    seed = draw(st.integers(0, 2**32 - 1))
    return random_walk_frame(top, box, np.random.default_rng(seed))


@st.composite
def uniform_frames(draw: st.DrawFn, max_beads: int = 60) -> ChainConfiguration:
    """Unbonded points, uniform in a box of drawn corner and unequal sides
    (1 to 12), some stored outside the box by up to two periods."""
    lo = draw(hnp.arrays(np.float64, 3, elements=st.floats(-10, 10)))
    size = draw(hnp.arrays(np.float64, 3, elements=st.floats(1.0, 12.0)))
    n = draw(st.integers(2, max_beads))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    shifts = rng.integers(-2, 3, size=(n, 3))
    x = lo + (rng.uniform(size=(n, 3)) + shifts) * size
    box = Box(lo=lo, lengths=size)
    topology = linear_chains(np.ones(n, dtype=np.int64))
    return ChainConfiguration(
        box, x, np.zeros((n, 3), dtype=np.int32), topology, 0, 0.0
    )


@st.composite
def frames_with_separations(
    draw: st.DrawFn, box: Box
) -> tuple[ChainConfiguration, list[int]]:
    """Random-walk chains (bond 0.97) in ``box`` and valid distinct msid separations."""
    frame = draw(frames(box))
    shortest = int(np.min(frame.topology.chain_lengths))
    ns = draw(st.lists(st.integers(1, shortest - 1), min_size=1, unique=True))
    return frame, ns


@st.composite
def directions(draw: st.DrawFn) -> np.ndarray:
    """A non-zero vector of any length in [0.1, 10], uniform in the two angles."""
    cosine = draw(st.floats(-1.0, 1.0, allow_nan=False))
    azimuth = draw(st.floats(0.0, 2.0 * np.pi, allow_nan=False))
    length = draw(st.floats(0.1, 10.0, allow_nan=False))
    sine = np.sqrt(1.0 - cosine * cosine)
    unit = np.array([sine * np.cos(azimuth), sine * np.sin(azimuth), cosine])
    return length * unit


@st.composite
def segment_spans(draw: st.DrawFn, max_segments: int = 20) -> np.ndarray:
    """Separations of 1 to ``max_segments`` segments, shape (S, 3), each 0.1-10 long."""
    count = draw(st.integers(1, max_segments))
    return np.array([draw(directions()) for _ in range(count)])


@st.composite
def calls_among_replicas(draw: st.DrawFn, max_replicas: int = 4) -> tuple[int, int]:
    """A number of replicas and the number (from 1) of one of their LAMMPS calls."""
    n_replicas = draw(st.integers(1, max_replicas))
    return n_replicas, draw(st.integers(1, n_replicas))


@st.composite
def locked_replicas(draw: st.DrawFn, max_replicas: int = 4) -> tuple[int, set[int]]:
    """A number of replicas and the numbers of those another invocation holds."""
    n_replicas = draw(st.integers(1, max_replicas))
    return n_replicas, draw(st.sets(st.integers(0, n_replicas - 1)))


@st.composite
def unreadable_checkpoints(
    draw: st.DrawFn, max_checkpoints: int = 4
) -> tuple[list[int], set[int]]:
    """Checkpoint steps of an interrupted run, oldest first, and those that fail."""
    count = draw(st.integers(1, max_checkpoints))
    steps = [200 * (index + 1) for index in range(count)]
    return steps, draw(st.sets(st.sampled_from(steps)))


@st.composite
def run_sets(draw: st.DrawFn) -> dict[str, Any]:
    """Arguments of ``tests.conftest.make_run_set`` for any model and history.

    One to five replicas with any numbers, one to three temperatures for a
    model with a switch-on (T = 1 alone for Kremer-Grest), and any subset of
    the productions finished.
    """
    model = draw(st.sampled_from(["kg", "grest", "hsu_kremer"]))
    replicas = draw(st.lists(st.integers(0, 40), min_size=1, max_size=5, unique=True))
    temperatures = [1.0]
    if model != "kg":
        choice = st.sampled_from([0.3, 0.45, 0.5, 0.8, 1.0, 1.2])
        temperatures = draw(st.lists(choice, min_size=1, max_size=3, unique=True))
    pairs = [(r, t) for r in replicas for t in temperatures]
    return {
        "model": model,
        "replicas": replicas,
        "temperatures": temperatures,
        "finished": set(draw(st.lists(st.sampled_from(pairs), unique=True))),
        "timestep": draw(st.sampled_from([0.002, 0.005, 0.01])),
        "damping": draw(st.sampled_from([None, 0.5, 2.0])),
    }


@st.composite
def detection_grids(draw: st.DrawFn) -> dict[str, Any]:
    """A lambda grid with diagnostics and a reference, for ``detection_threshold``.

    Two to five distinct amplitudes including the control 0, in drawn order,
    each with one to four time slices; values in [-10, 10] and standard errors
    in [0.01, 1], so every combined error is positive; 2 to 64 replicas on
    each side.
    """
    levels = draw(
        st.lists(
            st.sampled_from([0.05, 0.1, 0.2, 0.4, 0.8, 1.6]),
            min_size=1,
            max_size=4,
            unique=True,
        )
    )
    amplitudes = np.array(draw(st.permutations([0.0, *levels])))
    shape = (amplitudes.size, draw(st.integers(1, 4)))
    value = st.floats(-10.0, 10.0, allow_nan=False, allow_subnormal=False)
    error = st.floats(0.01, 1.0)
    return {
        "amplitudes": amplitudes,
        "values": draw(hnp.arrays(np.float64, shape, elements=value)),
        "errors": draw(hnp.arrays(np.float64, shape, elements=error)),
        "reference_value": draw(hnp.arrays(np.float64, shape[1:], elements=value)),
        "reference_error": draw(hnp.arrays(np.float64, shape[1:], elements=error)),
        "replicas": draw(st.integers(2, 64)),
        "reference_replicas": draw(st.integers(2, 64)),
    }


@st.composite
def estimate_arrays(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """A value array, NaN allowed, and a same-shape non-negative error array."""
    shape = draw(hnp.array_shapes(min_dims=0, max_dims=2, max_side=3))
    value = st.floats(-1e3, 1e3, allow_infinity=False, allow_subnormal=False)
    error = st.floats(0.0, 1e3, allow_subnormal=False)
    return (
        draw(hnp.arrays(np.float64, shape, elements=value)),
        draw(hnp.arrays(np.float64, shape, elements=error)),
    )


@st.composite
def chain_length_series(draw: st.DrawFn, min_size: int = 3) -> dict[str, Any]:
    """A chi(N) series: distinct chain lengths, a geometric-like ladder from
    2 to about 10^4 as a study runs them, with chi_inf, a slope a and errors.

    Keys ``chain_lengths`` (K,), ``chi_inf``, ``a`` and ``errors`` (K,).
    """
    count = draw(st.integers(min_size, 8))
    first = draw(st.integers(2, 50))
    factors = draw(
        st.lists(st.floats(1.2, 3.0), min_size=count - 1, max_size=count - 1)
    )
    lengths = [first]
    for factor in factors:
        lengths.append(int(np.ceil(lengths[-1] * factor)))
    error = st.floats(1e-3, 1.0, allow_subnormal=False)
    return {
        "chain_lengths": np.asarray(lengths, dtype=np.float64),
        "chi_inf": draw(st.floats(0.01, 10.0, allow_subnormal=False)),
        "a": draw(st.floats(-50.0, 50.0, allow_subnormal=False)),
        "errors": draw(hnp.arrays(np.float64, count, elements=error)),
    }


@st.composite
def paired_samples(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """Two same-shape ``(T, M, *S)`` replica sample arrays with M >= 2."""
    shape = (
        draw(st.integers(1, 3)),
        draw(st.integers(2, 6)),
        *draw(hnp.array_shapes(min_dims=0, max_dims=1, max_side=3)),
    )
    value = st.floats(-1e3, 1e3, allow_nan=False, allow_subnormal=False)
    return (
        draw(hnp.arrays(np.float64, shape, elements=value)),
        draw(hnp.arrays(np.float64, shape, elements=value)),
    )


@st.composite
def order_samples(draw: st.DrawFn, min_parents: int = 2) -> np.ndarray:
    """Per-replica 3 x 3 tensors, shape ``(T, M, 3, 3)`` with M >= min_parents."""
    shape = (draw(st.integers(1, 3)), draw(st.integers(min_parents, 6)), 3, 3)
    entry = st.floats(-1.0, 1.0, allow_nan=False, allow_subnormal=False)
    return draw(hnp.arrays(np.float64, shape, elements=entry))


def wavenumbers() -> st.SearchStrategy[list[float]]:
    """One to five wavenumbers q in [0, 20], 1/length, for the form factor."""
    return st.lists(st.floats(0.0, 20.0, allow_subnormal=False), min_size=1, max_size=5)


def wavevectors() -> st.SearchStrategy[np.ndarray]:
    """One to five wavevectors, shape (M, 3), components in [-20, 20], 1/length."""
    component = st.floats(-20.0, 20.0, allow_subnormal=False)
    return st.integers(1, 5).flatmap(
        lambda m: hnp.arrays(np.float64, (m, 3), elements=component)
    )


@st.composite
def equal_chain_frames(draw: st.DrawFn, min_beads: int = 3) -> ChainConfiguration:
    """Random-walk chains of one length (bond 0.97) in a drawn box, with velocities.

    One to six chains of ``min_beads`` to twelve beads: the equal-length
    cells the artifact operators act on.
    """
    n_chains = draw(st.integers(1, 6))
    n_beads = draw(st.integers(min_beads, 12))
    box = draw(boxes())
    seed = draw(st.integers(0, 2**32 - 1))
    topology = linear_chains([n_beads] * n_chains)
    return random_walk_frame(topology, box, np.random.default_rng(seed))


@st.composite
def paired_branch_sets(draw: st.DrawFn) -> dict[str, Any]:
    """Branches of the same parents for ``paired_detection``.

    One to three levels of shape ``(L, T, M)`` and the two lambda = 0 branches
    ``base`` and ``control`` of shape ``(T, M)``, with one to three slices and
    two to eight parents; every branch shares its parent's component (sd 3),
    and the levels are shifted by a drawn amount. The noise comes from a drawn
    seed, so no per-parent difference has zero spread. ``amplitudes`` are L
    distinct positive levels.
    """
    n_levels = draw(st.integers(1, 3))
    shape = (draw(st.integers(1, 3)), draw(st.integers(2, 8)))
    amplitudes = draw(
        st.lists(
            st.sampled_from([0.05, 0.1, 0.2, 0.4, 0.8]),
            min_size=n_levels,
            max_size=n_levels,
            unique=True,
        )
    )
    shift = draw(
        hnp.arrays(np.float64, (n_levels, 1, 1), elements=st.floats(-5.0, 5.0))
    )
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    parent = rng.normal(0.0, 3.0, shape)
    return {
        "levels": parent + shift + rng.normal(size=(n_levels, *shape)),
        "base": parent + rng.normal(size=shape),
        "control": parent + rng.normal(size=shape),
        "amplitudes": np.array(amplitudes),
    }


@st.composite
def paired_difference_arrays(
    draw: st.DrawFn, min_parents: int = 2, max_parents: int = 8
) -> np.ndarray:
    """Seeded per-parent differences of a vector diagnostic, shape (T, M, B).

    One to three slices, ``min_parents`` to ``max_parents`` parents and one
    to six bins, Gaussian with a drawn mean and scale, so that every bin has
    some spread.
    """
    shape = (
        draw(st.integers(1, 3)),
        draw(st.integers(min_parents, max_parents)),
        draw(st.integers(1, 6)),
    )
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    shift = draw(st.floats(-3.0, 3.0))
    out: np.ndarray = rng.normal(shift, draw(st.floats(0.01, 100.0)), shape)
    return out


def d060_branch_set() -> dict[str, Any]:
    """The D-060 repro as branch samples: S_Q(0) with a 5 % error at M = 16.

    Per-parent values of 1 with sd 0.2 (a standard error of 5 % of the mean
    over 16 parents) in both lambda = 0 branches, and one level 30 % higher.
    Divided by a chi 2 % off (1.02) and shifted by -1 they are the indices
    X_Q of the review's simulation.
    """
    rng = np.random.default_rng(60)
    shape = (1, 16)
    return {
        "levels": rng.normal(1.3, 0.2, (1, *shape)),
        "base": rng.normal(1.0, 0.2, shape),
        "control": rng.normal(1.0, 0.2, shape),
        "amplitudes": np.array([0.1]),
    }


@st.composite
def analysis_option_cases(draw: st.DrawFn) -> dict[str, Any]:
    """Analysis options and a set they are checked against (D-093).

    A frame grid from t = 0 in steps of ``dt`` and windows whose ends sit on
    or near frames (within and beyond the 1e-6-timestep tolerance), with a
    chain length, segment, short separation, k_fit and cubic box near their
    limits. Keys: times, dt, windows, chain_length, segment_bonds,
    short_separation, k_fit, box.
    """
    dt = draw(st.sampled_from([0.005, 0.01]))
    steps = draw(st.lists(st.integers(1, 30), unique=True, min_size=1, max_size=6))
    times = tuple(step * dt for step in [0, *sorted(steps)])
    nudge = st.sampled_from([0.0, 1e-9, -1e-9, 1e-7 * dt, 0.5 * dt])
    end = st.tuples(st.integers(0, 32), nudge).map(lambda e: e[0] * dt + e[1])
    pairs = st.tuples(end, end).map(lambda p: (min(p), max(p)))
    n = draw(st.integers(3, 8))
    box = draw(st.sampled_from([6.0, 20.0]))
    first = 2.0 * np.pi / box
    return {
        "times": times,
        "dt": dt,
        "windows": draw(st.lists(pairs, min_size=1, max_size=3)),
        "chain_length": n,
        "segment_bonds": draw(st.integers(1, n)),
        "short_separation": draw(st.integers(1, n)),
        "k_fit": draw(st.sampled_from([0.9, 1.0, 1.5, 2.0])) * np.sqrt(2.0) * first,
        "box": box,
    }


# ----- AR(1) ensembles (WP9 decorrelation times) -----


@st.composite
def ar1_cases(draw: st.DrawFn) -> tuple[float, np.ndarray]:
    """An AR(1) coefficient and samples (n, M) of M stationary replicas (T7).

    phi in [0, 0.8] (tau_int up to 4.5 spacings), n in [128, 512], M in [1, 5];
    the noise comes from a drawn seed, so a failure replays.
    """
    phi = draw(st.floats(0.0, 0.8))
    n = draw(st.integers(128, 512))
    replicas = draw(st.integers(1, 5))
    return phi, ar1_ensemble(phi, n, replicas, draw(st.integers(0, 2**32 - 1)))


@st.composite
def study_tables(draw: st.DrawFn, runs: Path) -> dict[str, Any]:
    """Random valid polyequil-study tables of Kremer-Grest and Grest cells."""
    stages = draw(st.lists(st.sampled_from(STUDY_STAGES[1:]), unique=True))
    with_melt = draw(st.booleans())
    stages = (["melt"] if with_melt else []) + stages
    cells = []
    for _ in range(draw(st.integers(1, 3))):
        kappas = draw(st.lists(st.sampled_from([0.0, 0.5, 1.5, 2.5]), min_size=1,
                               max_size=3, unique=True))  # fmt: skip
        n_beads = draw(st.sampled_from([20, 50]))
        preparations = draw(st.lists(st.sampled_from(["crude", "auhl2003"]),
                                     min_size=1, unique=True))  # fmt: skip
        cell: dict[str, Any] = (
            copy.deepcopy(GREST_CELL) if draw(st.booleans()) else {"model": "kg"}
        )
        cell |= {"kappa": kappas, "n_beads": n_beads, "n_chains": 100}
        cell |= {"preparation": preparations}
        cell.setdefault("options", {})
        cell["options"] |= {"chi": ["--discard", "10"]}
        cell["options"] |= {"artifacts": ["--production", "10"]}
        cells.append(cell)
    # one cell per (model, n_beads): two would make the same run sets
    cells = list({(c["model"], c["n_beads"]): c for c in cells}.values())
    return study_table(runs, cell=cells, study={"runs": str(runs), "stages": stages})


@st.composite
def diffusing_windows(
    draw: st.DrawFn, min_length: int = 1, max_length: int = 6, min_chains: int = 1
) -> dict[str, Any]:
    """Beads that each take Gaussian steps between frames on any time grid.

    ``min_chains`` to five chains of ``min_length`` to ``max_length`` beads in a drawn
    box; two to seven frames at strictly increasing steps times a timestep, so
    the grid may be non-uniform; steps with a standard deviation of up to three
    sigma per component, so beads cross the box. Keys: window, unwrapped
    (F, n, 3), times, box, lags (distinct time differences that exist on the
    grid, possibly 0).
    """
    sizes = st.integers(min_length, max_length)
    topology = linear_chains(draw(st.lists(sizes, min_size=min_chains, max_size=5)))
    box = draw(boxes())
    dt = draw(st.sampled_from([0.005, 0.01, 1.0, 100.0]))
    steps = sorted(draw(st.sets(st.integers(1, 40), min_size=1, max_size=6)))
    times = np.array([0, *steps], dtype=np.float64) * dt
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    scale = draw(st.floats(0.1, 3.0))
    n_frames, n = times.shape[0], topology.n_beads
    moves = scale * rng.normal(size=(n_frames, n, 3))
    moves[0] = box.lo + rng.uniform(0.0, 1.0, size=(n, 3)) * box.lengths
    unwrapped = np.cumsum(moves, axis=0)
    differences = sorted({b - a for a in [0, *steps] for b in [0, *steps] if b >= a})
    lags = draw(st.lists(st.sampled_from(differences), min_size=1, unique=True))
    return {
        "window": window_from_unwrapped(unwrapped, topology, box, times),
        "unwrapped": unwrapped,
        "times": times,
        "box": box,
        "lags": [lag * dt for lag in lags],
    }


# ----- result types and their equality (D-069) -----

# Values of a result: NaN and inf are allowed in observable values.
result_numbers = st.floats(-1e3, 1e3) | st.sampled_from([np.nan, np.inf])
# Metadata of a result: keys must be non-empty strings.
result_metadata = st.dictionaries(
    st.text(min_size=1, max_size=8),
    st.one_of(st.integers(), st.floats(), st.text(max_size=8)),
    max_size=4,
)


def changed(array: np.ndarray) -> np.ndarray:
    """Return a copy of ``array`` with its first entry replaced (NaN included)."""
    copy = np.array(array)
    copy.flat[0] = 2.0 if copy.flat[0] == 1.0 else 1.0
    return copy


def changed_coordinates(
    coordinates: SeparableAxes | PointSet,
) -> SeparableAxes | PointSet:
    """Return ``coordinates`` with the first entry of its array changed."""
    if isinstance(coordinates, PointSet):
        return PointSet(
            changed(coordinates.points), coordinates.components, coordinates.name
        )
    ((name, centres),) = coordinates.axes
    return SeparableAxes(((name, changed(centres)),), coordinates.edges)


@st.composite
def result_coordinates(draw: st.DrawFn, n: int) -> SeparableAxes | PointSet:
    """Coordinates for values whose axis 0 has ``n`` entries: axes or points."""
    if draw(st.booleans()):
        points = draw(hnp.arrays(np.float64, (n, 2), elements=finite))
        return PointSet(points, ("x", "y"), draw(st.sampled_from(["point", "k"])))
    edges = np.cumsum(draw(hnp.arrays(np.float64, n + 1, elements=lengths)))
    centres = 0.5 * (edges[1:] + edges[:-1])
    with_edges = draw(st.booleans())
    return SeparableAxes((("r", centres),), (("r", edges),) if with_edges else ())


@st.composite
def observable_results(draw: st.DrawFn) -> ObservableResult:
    """An ObservableResult with one value axis, metadata and possibly NaN values."""
    n = draw(st.integers(1, 4))
    values = draw(hnp.arrays(np.float64, n, elements=result_numbers))
    return ObservableResult(
        values,
        draw(result_coordinates(n)),
        convention=draw(result_metadata),
        auxiliary={"counts": np.arange(n)},
        provenance=draw(result_metadata),
    )


@st.composite
def time_resolved_results(draw: st.DrawFn) -> TimeResolvedResult:
    """A TimeResolvedResult of one or several replicas, with or without samples."""
    slices, n = draw(st.integers(1, 3)), draw(st.integers(1, 3))
    replicas = draw(st.integers(1, 3))
    kind = draw(st.sampled_from(["frame", "window"]))
    times = np.arange(float(slices))
    if kind == "window":
        times = np.stack([times, times + 0.5], axis=1)
    samples = draw(hnp.arrays(np.float64, (slices, replicas, n), elements=finite))
    deviation = np.std(samples, axis=1, ddof=1) if replicas > 1 else None
    return TimeResolvedResult(
        kind=kind,
        times=times,
        mean=np.mean(samples, axis=1),
        standard_deviation=deviation,
        standard_error=None if deviation is None else deviation / np.sqrt(replicas),
        replica_count=replicas,
        coordinates=draw(result_coordinates(n)),
        metadata=draw(result_metadata),
        samples=samples if draw(st.booleans()) else None,
    )


# ----- points at the box faces (D-067) -----

# Cells, a fraction of the box and a nudge: points on and a hair off the faces.
face_offsets = hnp.arrays(
    np.float64,
    (4, 3),
    elements=st.sampled_from([0.0, 1.0, 0.5, 0.999999999]) | st.floats(0.0, 1.0),
)
nudges = hnp.arrays(
    np.float64, (4, 3), elements=st.floats(-1e-12, 1e-12, allow_subnormal=False)
)


# ----- malformed LAMMPS files (D-072, D-100, D-101) -----

# A bound or coordinate: finite, or not.
finite_or_not = st.floats(-1e3, 1e3) | st.sampled_from([np.nan, np.inf, -np.inf])
# Tokens no reader can take for a number: never inf, nan or a hex float, and
# no "#", which starts a comment in a data file.
not_numbers = st.sampled_from(["np.float64(0.0)", "abc", "1.0.0", "--"]) | st.text(
    alphabet="xyz()_@", min_size=1, max_size=6
)


@st.composite
def sensitivity_samples(draw: st.DrawFn) -> tuple[np.ndarray, int]:
    """S0 samples of a k_fit scan, (T, M, K), T <= 2, M in 2..6, K in 2..4,
    and a reference column."""
    t, m, k = draw(st.integers(1, 2)), draw(st.integers(2, 6)), draw(st.integers(2, 4))
    s0 = draw(hnp.arrays(np.float64, (t, m, k), elements=finite))
    return s0, draw(st.integers(0, k - 1))


@st.composite
def crossing_cases(
    draw: st.DrawFn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Curves of M in 1..5 replicas on L in 2..8 increasing lags, a level per
    replica, and a direction: inputs of crossing_time."""
    m, n = draw(st.integers(1, 5)), draw(st.integers(2, 8))
    first = draw(st.floats(0.0, 10.0, allow_subnormal=False))
    steps = draw(hnp.arrays(np.float64, n - 1, elements=st.floats(0.01, 10.0)))
    lags = first + np.concatenate([[0.0], np.cumsum(steps)])
    curves = draw(hnp.arrays(np.float64, (m, n), elements=finite))
    level = draw(hnp.arrays(np.float64, m, elements=finite))
    return lags, curves, level, draw(st.sampled_from(["rising", "falling"]))


@st.composite
def power_law_cases(
    draw: st.DrawFn,
) -> tuple[np.ndarray, float, float, float]:
    """Positive increasing lags (first >= 0.01), an amplitude, an exponent, and
    a level between the first and last values of A t^alpha (fraction u in
    log)."""
    n = draw(st.integers(2, 8))
    first = draw(st.floats(0.01, 10.0))
    steps = draw(hnp.arrays(np.float64, n - 1, elements=st.floats(0.01, 10.0)))
    lags = first + np.concatenate([[0.0], np.cumsum(steps)])
    amplitude, alpha = draw(st.floats(0.1, 10.0)), draw(st.floats(0.1, 2.0))
    u = draw(st.floats(0.01, 0.99))
    y = amplitude * lags**alpha
    return lags, amplitude, alpha, float(y[0] ** (1 - u) * y[-1] ** u)


@st.composite
def scaling_cases(
    draw: st.DrawFn,
) -> tuple[list[int], float, float, np.ndarray]:
    """Two to six sorted chain lengths in [2, 2000], an exponent, an amplitude,
    and a relative error per length: exact power-law relaxation times."""
    lengths = draw(st.lists(st.integers(2, 2000), min_size=2, max_size=6, unique=True))
    exponent, amplitude = draw(st.floats(0.5, 4.0)), draw(st.floats(1e-2, 1e2))
    relative = draw(hnp.arrays(np.float64, len(lengths), elements=st.floats(1e-3, 0.3)))
    return sorted(lengths), exponent, amplitude, relative
