"""Shared fixtures and Hypothesis profiles."""

import ast
import functools
import json
import logging
import math
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numba
import numpy as np
import pytest
from hypothesis import HealthCheck, settings

from polyequil._run import STOP_SIGNALS, file_sha256
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.errors import ValidationError
from polyequil.io.atomistic import AtomisticTopology
from polyequil.io.hdf5 import TrajectoryWriter
from polyequil.melts import driver as melt_driver
from polyequil.melts import runset
from polyequil.melts.cell.build_melt import write_data
from polyequil.melts.history import temperature_label
from polyequil.orientational_susceptibility import native
from polyequil.reference import DEFAULT_SET, reference_paths
from polyequil.topology import ChainTopology, linear_chains
from polyequil.trajectory import WindowData

# ----- hypothesis profiles -----
settings.register_profile("dev", max_examples=100, deadline=None)
settings.register_profile(
    "ci", max_examples=300, derandomize=True, print_blob=True, deadline=None
)
settings.register_profile(
    "thorough",
    max_examples=5000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("dev")


@pytest.fixture(autouse=True)
def _restore_package_logger():
    """Restore the polyequil logger after every test (D-292).

    A command run in-process configures it (level, handler); left so, it
    would hide the library's records from every later test, --log-cli-level
    and the captured-log report included.
    """
    logger = logging.getLogger("polyequil")
    state = (logger.level, list(logger.handlers), logger.propagate)
    yield
    logger.setLevel(state[0])
    logger.handlers[:] = state[1]
    logger.propagate = state[2]


REPO = Path(__file__).resolve().parents[1]
# Only an unpacked sdist has PKG-INFO at its root; it ships no trajectories/ex.
SDIST = (REPO / "PKG-INFO").is_file()
SDIST_WITHOUT_SET = (
    "unpacked sdist without trajectories/ex: set POLYEQUIL_REFERENCE to a copy "
    "of the reference set kg_N20_k0"
)


def find_ex_files(root: Path) -> tuple[Path, ...]:
    """The reference set kg_N20_k0: trajectories/ex of ``root``, or, in an
    unpacked sdist, $POLYEQUIL_REFERENCE or the cache (never a download)."""
    found = tuple(sorted((root / "trajectories" / "ex").glob("*.h5")))
    if found or not (root / "PKG-INFO").is_file():
        return found
    try:
        return reference_paths(DEFAULT_SET)
    except ValidationError:  # not found anywhere; a corrupt copy still raises
        return ()


def require_ex_files(root: Path, files: tuple[Path, ...]) -> tuple[Path, ...]:
    """Return the three files; an sdist without them skips, any other tree fails."""
    if not files and (root / "PKG-INFO").is_file():
        pytest.skip(SDIST_WITHOUT_SET)
    assert len(files) == 3
    return files


EX_FILES = find_ex_files(REPO)
# Tests that need the files at trajectories/ex of a source checkout.
checkout_only = pytest.mark.skipif(SDIST, reason="needs a source checkout")
# Doctests that load the reference set (the README quick start, polyequil.reference).
SET_DOCTESTS = frozenset(
    {
        "README.md",
        "polyequil.reference.reference_paths",
        "polyequil.reference.reference_ensemble",
    }
)


def _skip_set_doctests(items: list[pytest.Item]) -> None:
    """In an unpacked sdist without the reference set, skip the doctests that
    load it (D-310); in a checkout they run and fail if it is missing."""
    if not SDIST or EX_FILES:
        return
    for item in items:
        if isinstance(item, pytest.DoctestItem) and item.name in SET_DOCTESTS:
            item.add_marker(pytest.mark.skip(reason=SDIST_WITHOUT_SET))


# Threads numba can start here: the CPU count, or NUMBA_NUM_THREADS (often 1
# in cluster job scripts). Tests that thread more skip below two.
NUMBA_THREADS: int = numba.config.NUMBA_NUM_THREADS  # type: ignore[attr-defined]
THREAD_COUNTS: tuple[int, ...] = tuple(t for t in (1, 2, 4) if t <= NUMBA_THREADS)
needs_two_threads = pytest.mark.skipif(
    NUMBA_THREADS < 2, reason="numba's thread pool has one thread"
)

# ----- the C++ compiler of the orient kernel (polyequil...native) -----
NO_CXX = "no C++ compiler: set CXX or put c++, clang++ or g++ on PATH"
REQUIRE_CXX = "POLYEQUIL_REQUIRE_CXX"  # "1" in CI: a missing compiler fails


def need_cxx() -> None:
    """Skip without a C++ compiler; fail instead when ``REQUIRE_CXX`` is 1."""
    if native.default_compiler() is not None:
        return
    if os.environ.get(REQUIRE_CXX) == "1":
        pytest.fail(f"{NO_CXX}, and {REQUIRE_CXX}=1 forbids skipping the C++ kernel")
    pytest.skip(NO_CXX)


def _skip_native_doctests(items: list[pytest.Item]) -> None:
    """Skip the doctests of native.py as need_cxx skips the tests (D-273).

    Under ``REQUIRE_CXX=1`` they are left to run, and fail, without a compiler.
    """
    if native.default_compiler() is not None or os.environ.get(REQUIRE_CXX) == "1":
        return
    source = Path(native.__file__).resolve()
    for item in items:
        if type(item).__name__ == "DoctestItem" and item.path.resolve() == source:
            item.add_marker(pytest.mark.skip(reason=NO_CXX))


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Apply both doctest skips (the reference set, D-310; the C++ kernel, D-273)."""
    _skip_set_doctests(items)
    _skip_native_doctests(items)


@pytest.fixture
def ex_files() -> tuple[Path, ...]:
    """The read-only reference trajectories (trajectories/ex/; D-310 in an sdist)."""
    return require_ex_files(REPO, EX_FILES)


def random_walk_frame(
    topology: ChainTopology,
    box: Box,
    rng: np.random.Generator,
    *,
    step: int = 0,
    dt: float = 0.01,
    bond: float = 0.97,
    velocities: bool = True,
    units: str = "lj",
    gaussian: bool = False,
) -> ChainConfiguration:
    """Return a frame of random-walk chains, stored wrapped with exact image flags.

    Bonds have length ``bond``, or with ``gaussian`` are independent Gaussian
    vectors with <b^2> = bond^2 (T3).
    """
    n = topology.n_beads
    steps = rng.normal(size=(n, 3))
    if gaussian:
        steps *= bond / np.sqrt(3.0)
    else:
        steps *= bond / np.linalg.norm(steps, axis=1, keepdims=True)
    starts = topology.chain_starts[topology.chain_id] == np.arange(n)
    steps[starts] = rng.uniform(0.0, 1.0, size=(int(starts.sum()), 3)) * box.lengths
    walked = np.cumsum(steps, axis=0)
    first = topology.chain_starts[topology.chain_id]
    unwrapped = walked - walked[first] + steps[first] + box.lo
    v = rng.normal(size=(n, 3)) if velocities else None
    return frame_from_unwrapped(
        unwrapped, topology, box, step=step, dt=dt, v=v, units=units
    )


def wrapped_with_images(
    unwrapped: np.ndarray, box: Box
) -> tuple[np.ndarray, np.ndarray]:
    """Return positions in ``[lo, hi)`` and the int32 images that unwrap them.

    ``x - n L`` can round a coordinate a hair below a face onto ``hi``, which
    no image fixes; it is stored as the largest float below ``hi``, one ulp
    off, as the artifact operators do (D-065, D-067).
    """
    images = box.image_flags(unwrapped)
    wrapped = np.clip(
        unwrapped - images * box.lengths, box.lo, np.nextafter(box.hi, box.lo)
    )
    return wrapped, images.astype(np.int32)


def frame_from_unwrapped(
    unwrapped: np.ndarray,
    topology: ChainTopology,
    box: Box,
    *,
    step: int = 0,
    dt: float = 0.01,
    v: np.ndarray | None = None,
    units: str = "lj",
) -> ChainConfiguration:
    """Return a frame storing ``unwrapped`` wrapped into the box, with exact images."""
    wrapped, images = wrapped_with_images(unwrapped, box)
    return ChainConfiguration(
        box, wrapped, images, topology, step, step * dt, v, units=units
    )


def window_from_unwrapped(
    unwrapped: np.ndarray,
    topology: ChainTopology,
    box: Box,
    times: Sequence[float] | np.ndarray,
    *,
    shifts: np.ndarray | None = None,
    images_source: str = "dump",
) -> WindowData:
    """Return a window storing the path ``unwrapped`` (F, n, 3) wrapped, exact images.

    ``shifts`` (F, n, 3) of ints moves each stored bead by whole box lengths
    and its image flag the other way: the same path, stored differently.
    ``x - n L`` can round onto ``hi``; it is clipped to the largest float
    below ``hi``, the rule of ``wrapped_with_images`` in the D-067 fix (P1).
    """
    images = box.image_flags(unwrapped).astype(np.int32)
    wrapped = np.clip(
        unwrapped - images * box.lengths, box.lo, np.nextafter(box.hi, box.lo)
    )
    if shifts is not None:
        wrapped = wrapped - shifts * box.lengths
        images = images + shifts.astype(np.int32)
    n_frames = unwrapped.shape[0]
    return WindowData(
        topology=topology,
        steps=np.arange(n_frames, dtype=np.int64),
        times=np.asarray(times, dtype=np.float64),
        box_lo=np.tile(box.lo, (n_frames, 1)),
        box_hi=np.tile(box.hi, (n_frames, 1)),
        positions=wrapped,
        images=images,
        velocities=None,
        images_source=images_source,
    )


def freely_rotating_frame(
    chain_lengths: tuple[int, ...],
    cos_gamma: float,
    seed: int,
    *,
    bond: float = 1.0,
    box_length: float = 10.0,
) -> ChainConfiguration:
    """Return freely rotating chains (T4): consecutive bonds have cosine ``cos_gamma``.

    The first bond of each chain is isotropic; each next bond keeps the fixed
    angle to the previous one with a uniformly random azimuth.
    """
    rng = np.random.default_rng(seed)
    topology = linear_chains(chain_lengths)
    box = Box(lo=np.zeros(3), lengths=np.full(3, box_length))
    n_chains, n_bonds = len(chain_lengths), max(chain_lengths) - 1
    bonds = np.empty((n_chains, max(n_bonds, 1), 3))
    bonds[:, 0] = rng.normal(size=(n_chains, 3))
    bonds[:, 0] /= np.linalg.norm(bonds[:, 0], axis=1, keepdims=True)
    for b in range(1, n_bonds):
        # The cross product with an isotropic vector is uniform in the plane
        # normal to the previous bond, so the azimuth is uniform.
        side = np.cross(bonds[:, b - 1], rng.normal(size=(n_chains, 3)))
        side /= np.linalg.norm(side, axis=1, keepdims=True)
        bonds[:, b] = cos_gamma * bonds[:, b - 1] + np.sqrt(1 - cos_gamma**2) * side
    starts = rng.uniform(0.0, box_length, size=(n_chains, 1, 3))
    walks = np.concatenate([starts, starts + bond * np.cumsum(bonds, axis=1)], axis=1)
    unwrapped = np.concatenate(
        [walks[c, :length] for c, length in enumerate(chain_lengths)]
    )
    return frame_from_unwrapped(unwrapped, topology, box)


def write_trajectory(
    path: Path,
    *,
    chain_lengths: tuple[int, ...] = (5, 5, 4),
    n_frames: int = 4,
    seed: int = 0,
    root_seed: int | None = None,
    stride: int = 10,
    velocities: bool = True,
    units: str = "lj",
    temperature: float | None = None,
    first_step: int = 0,
) -> Path:
    """Write a small synthetic trajectory and return its path."""
    rng = np.random.default_rng(seed)
    topology = linear_chains(chain_lengths)
    box = Box(lo=np.zeros(3), lengths=np.array([6.0, 7.0, 8.0]))
    attrs: dict[str, float] = {"dt": 0.01}
    if root_seed is not None:
        attrs["root_seed"] = root_seed
    if temperature is not None:
        attrs["temperature"] = temperature
    with TrajectoryWriter(path, topology, attrs, units=units) as writer:
        for k in range(n_frames):
            writer.append(
                random_walk_frame(
                    topology,
                    box,
                    rng,
                    step=first_step + k * stride,
                    velocities=velocities,
                    units=units,
                )
            )
    return path


@pytest.fixture
def synthetic(tmp_path: Path) -> Path:
    """One small synthetic trajectory."""
    return write_trajectory(tmp_path / "synthetic.h5")


def naive_amplitudes(
    positions: np.ndarray, weights: np.ndarray, box: Box, modes: np.ndarray
) -> np.ndarray:
    """Return ``sum_j w_j exp(-i k.r_j)`` (M, c) by one dense exponential (oracle)."""
    k = 2 * np.pi * modes / box.lengths
    amplitudes: np.ndarray = np.exp(-1j * k @ positions.T) @ weights
    return amplitudes


def point_configuration(positions: np.ndarray, box: Box) -> ChainConfiguration:
    """Return unbonded points (one-bead chains) stored wrapped with images."""
    wrapped, images = wrapped_with_images(positions, box)
    topology = linear_chains(np.ones(len(positions), dtype=np.int64))
    return ChainConfiguration(box, wrapped, images, topology, 0, 0.0)


def chain_frame(
    seed: int,
    *,
    chain_lengths: tuple[int, ...] = (20,) * 40,
    box_length: float = 10.0,
) -> ChainConfiguration:
    """Return random-walk chains with independent isotropic unit bonds."""
    topology = linear_chains(chain_lengths)
    box = Box(lo=np.zeros(3), lengths=np.full(3, box_length))
    return random_walk_frame(
        topology, box, np.random.default_rng(seed), bond=1.0, velocities=False
    )


# ----- all-atom chains with known roles (WP12, independent of the matcher) -----

ATOM_MASSES = {"H": 1.008, "C": 12.011, "O": 15.999, "Cl": 35.45}


@dataclass
class AtomChain:
    """A chain built atom by atom; ``monomer[i]`` is -1 for end-group atoms."""

    elements: list[str] = field(default_factory=list)
    bonds: list[tuple[int, int]] = field(default_factory=list)
    monomer: list[int] = field(default_factory=list)
    backbone: list[bool] = field(default_factory=list)

    def add(
        self, element: str, monomer: int, backbone: bool, bonded: int | None
    ) -> int:
        self.elements.append(element)
        self.monomer.append(monomer)
        self.backbone.append(backbone)
        if bonded is not None:
            self.bonds.append((bonded, len(self.elements) - 1))
        return len(self.elements) - 1

    def topology(self) -> AtomisticTopology:
        masses = np.array([ATOM_MASSES[e] for e in self.elements])
        return AtomisticTopology(tuple(self.elements), masses, np.array(self.bonds))


def ps_chain(n: int, *, methyl_ends: bool = False) -> AtomChain:
    """Polystyrene X-[CH2-CH(C6H5)]n-X with X = H (end) or CH3 (end group)."""
    chain = AtomChain()
    previous: int | None = None
    if methyl_ends:
        previous = chain.add("C", -1, False, None)
        for _ in range(3):
            chain.add("H", -1, False, previous)
    for k in range(n):
        ca = chain.add("C", k, True, previous)
        chain.add("H", k, True, ca)
        chain.add("H", k, True, ca)
        if k == 0 and not methyl_ends:
            chain.add("H", -1, False, ca)  # head end H: highest index on this carbon
        cb = chain.add("C", k, True, ca)
        chain.add("H", k, True, cb)
        ring = [chain.add("C", k, False, cb)]
        for _ in range(5):
            ring.append(chain.add("C", k, False, ring[-1]))
        chain.bonds.append((ring[0], ring[-1]))
        for atom in ring[1:]:
            chain.add("H", k, False, atom)
        previous = cb
    if methyl_ends:
        end = chain.add("C", -1, False, previous)
        for _ in range(3):
            chain.add("H", -1, False, end)
    else:
        chain.add("H", -1, False, previous)  # tail end H
    return chain


def pbd_chain(n: int) -> AtomChain:
    """1,4-Polybutadiene H-[CH2-CH=CH-CH2]n-H (bond orders are not stored)."""
    chain = AtomChain()
    previous: int | None = None
    for k in range(n):
        for position, hydrogens in enumerate((2, 1, 1, 2)):
            carbon = chain.add("C", k, True, previous)
            for _ in range(hydrogens):
                chain.add("H", k, True, carbon)
            if position == 0 and k == 0:
                chain.add("H", -1, False, carbon)
            previous = carbon
    chain.add("H", -1, False, previous)
    return chain


def joined(*chains: AtomChain) -> AtomChain:
    """Return several chains as one system, atoms and monomers renumbered in order."""
    total = AtomChain()
    for chain in chains:
        offset = len(total.elements)
        first = max(total.monomer, default=-1) + 1
        total.elements += chain.elements
        total.monomer += [k if k < 0 else k + first for k in chain.monomer]
        total.backbone += chain.backbone
        total.bonds += [(i + offset, j + offset) for i, j in chain.bonds]
    return total


def place_atoms(
    chain: AtomChain, rng: np.random.Generator, spread: float
) -> np.ndarray:
    """Return unwrapped positions: each molecule a random tree of 1.0-1.5 A bonds."""
    n = len(chain.elements)
    neighbours: list[list[int]] = [[] for _ in range(n)]
    for i, j in chain.bonds:
        neighbours[i].append(j)
        neighbours[j].append(i)
    x = np.full((n, 3), np.nan)
    for root in range(n):
        if not np.isnan(x[root, 0]):
            continue
        x[root] = rng.uniform(0.0, spread, size=3)
        frontier = [root]
        while frontier:
            atom = frontier.pop()
            for other in neighbours[atom]:
                if np.isnan(x[other, 0]):
                    step = rng.normal(size=3)
                    x[other] = x[atom] + step / np.linalg.norm(step) * rng.uniform(
                        1.0, 1.5
                    )
                    frontier.append(other)
    return x


def write_pdb(path: Path, chain: AtomChain, positions: np.ndarray) -> Path:
    """Write a PDB with element columns and CONECT records in both directions."""
    lines = []
    for i, (element, (x, y, z)) in enumerate(
        zip(chain.elements, positions, strict=True), 1
    ):
        name = f"{element}{i % 100}"
        lines.append(
            f"HETATM{i:5d} {name:<4s} MOL A   1    {x:8.3f}{y:8.3f}{z:8.3f}"
            f"  1.00  0.00          {element.upper():>2s}"
        )
    links: dict[int, list[int]] = {}
    for i, j in chain.bonds:
        links.setdefault(i + 1, []).append(j + 1)
        links.setdefault(j + 1, []).append(i + 1)
    for atom in sorted(links):
        lines.append("CONECT" + "".join(f"{k:5d}" for k in [atom, *links[atom]]))
    path.write_text("\n".join([*lines, "END"]) + "\n")
    return path


def write_dcd(
    path: Path,
    frames: list[np.ndarray],
    lengths: list[np.ndarray],
    *,
    first_step: int = 0,
    interval: int = 1,
    dt_ps: float = 0.001,
) -> Path:
    """Write a DCD byte for byte as OpenMM's DCDFile does (little endian, Å)."""
    n = frames[0].shape[0]
    akma = dt_ps / 0.04888821
    head = struct.pack(
        "<i4s9if",
        84,
        b"CORD",
        len(frames),
        first_step,
        interval,
        0,
        0,
        0,
        0,
        0,
        0,
        akma,
    )
    head += struct.pack("<13i", 1, 0, 0, 0, 0, 0, 0, 0, 0, 24, 84, 164, 2)
    head += struct.pack("<80s", b"Created by OpenMM") + struct.pack("<80s", b"test")
    head += struct.pack("<4i", 164, 4, n, 4)
    body = b""
    for x, box in zip(frames, lengths, strict=True):
        body += struct.pack("<i6di", 48, box[0], 0.0, box[1], 0.0, 0.0, box[2], 48)
        for k in range(3):
            mark = struct.pack("<i", 4 * n)
            body += mark + np.asarray(x[:, k], dtype="<f4").tobytes() + mark
    path.write_bytes(head + body)
    return path


def strict_json(text: str) -> Any:
    """Parse JSON as a strict reader does: NaN and Infinity are not JSON."""
    return json.loads(text, parse_constant=pytest.fail)


def read_strict(path: Path) -> Any:
    """A JSON file read as strict JSON (no NaN or Infinity)."""
    return strict_json(path.read_text())


def run_power_analyse(*arguments: object) -> subprocess.CompletedProcess[str]:
    """Run polyequil-power-analyse in a subprocess; return the finished process."""
    command = [sys.executable, "-m", "polyequil.power_analysis.analysis"]
    return subprocess.run(
        [*command, *map(str, arguments)], capture_output=True, text=True
    )


def frc_msid(n, c, b=1.0):
    """Exact <R^2(n)> of a freely rotating chain with bond cosine c (T4)."""
    return n * b**2 * ((1 + c) / (1 - c) - 2 * c * (1 - c**n) / (n * (1 - c) ** 2))


def ar1_series(phi: float, n: int, count: int, seed: int) -> np.ndarray:
    """Return ``count`` stationary AR(1) series x_t = phi x_(t-1) + e_t (T7).

    The noise e_t has unit variance; x_0 is drawn from the stationary
    distribution, variance 1 / (1 - phi^2), so every series is stationary
    from its first sample. Shape (count, n).
    """
    from scipy.signal import lfilter

    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(count, n))
    noise[:, 0] /= np.sqrt(1.0 - phi**2)
    series: np.ndarray = lfilter([1.0], [1.0, -phi], noise, axis=1)
    return series


def ar1_mean_variance(phi: float, n: int) -> float:
    """Exact variance of the mean of n samples of the stationary AR(1) (T7).

    Var(mean) = (gamma_0 / n) [1 + 2 sum_{k=1}^{n-1} (1 - k/n) phi^k],
    gamma_0 = 1 / (1 - phi^2).
    """
    k = np.arange(1, n)
    gamma0 = 1.0 / (1.0 - phi**2)
    return float(gamma0 / n * (1.0 + 2.0 * np.sum((1.0 - k / n) * phi**k)))


def ar1_ensemble(phi: float, n: int, replicas: int, seed: int) -> np.ndarray:
    """Return ``replicas`` stationary AR(1) series as samples of shape (n, M) (T7).

    Exact tau_int = (1 + phi) / (2 (1 - phi)) in units of the spacing
    (``conventions.AUTOCORRELATION_TIME``); the layout of
    ``TimeResolvedResult.samples`` for a scalar observable.
    """
    return ar1_series(phi, n, replicas, seed).T.copy()


def complex_ar1_ensemble(
    r: float, theta: float, n: int, replicas: int, seed: int
) -> np.ndarray:
    """Re z_t of a stationary complex AR(1), z_t = r e^(i theta) z_(t-1) + e_t.

    e_t has independent unit-variance real and imaginary parts, so Re z has
    rho_j = r^j cos(j theta) and tau_int / spacing = 1/2 + Re[c / (1 - c)],
    c = r e^(i theta): an oscillating autocorrelation (the sound mode).
    Shape (n, M).
    """
    from scipy.signal import lfilter

    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(replicas, n)) + 1j * rng.normal(size=(replicas, n))
    noise[:, 0] /= np.sqrt(1.0 - r**2)
    z = lfilter([1.0], [1.0, -r * np.exp(1j * theta)], noise, axis=1)
    return np.ascontiguousarray(z.real.T)


def complex_ar1_tau(r: float, theta: float) -> float:
    """Exact tau_int / spacing of Re z for :func:`complex_ar1_ensemble`."""
    c = r * np.exp(1j * theta)
    return float(0.5 + (c / (1.0 - c)).real)


def time_resolved(
    samples: np.ndarray,
    times: np.ndarray,
    *,
    kind: str = "frame",
    coordinates: Any = None,
    metadata: dict[str, Any] | None = None,
) -> Any:
    """A ``TimeResolvedResult`` that retained ``samples`` (T, M, ...).

    By default a frame result on axes ``axis0, axis1, ...`` with synthetic
    metadata; ``kind="window"`` needs ``times`` of shape (T, 2).
    """
    from polyequil.ensemble import TimeResolvedResult
    from polyequil.results import SeparableAxes

    samples = np.asarray(samples, dtype=np.float64)
    if coordinates is None:
        coordinates = SeparableAxes(
            tuple(
                (f"axis{i}", np.arange(float(m)))
                for i, m in enumerate(samples.shape[2:])
            )
        )
    count = samples.shape[1]
    sd = samples.std(axis=1, ddof=1) if count > 1 else None
    return TimeResolvedResult(
        kind=kind,
        times=times,
        mean=samples.mean(axis=1),
        standard_deviation=sd,
        standard_error=None if sd is None else sd / np.sqrt(count),
        replica_count=count,
        coordinates=coordinates,
        metadata={"observable": "synthetic"} if metadata is None else metadata,
        samples=samples,
    )


@dataclass(frozen=True)
class DiscreteRouse:
    """The exact dynamics of a free discrete Rouse chain (b = zeta = k_B T = 1)."""

    tau_rouse: float
    rg2: float
    n_beads: int
    variances: np.ndarray
    rates: np.ndarray
    end_weights: np.ndarray
    vectors: np.ndarray

    def g1(self, t: Any) -> np.ndarray:
        """Bead-averaged mean-squared displacement, centre of mass included."""
        t = np.asarray(t, dtype=np.float64)
        relaxed = 1.0 - np.exp(-np.multiply.outer(t, self.rates))
        return np.asarray(self.g3(t) + 6.0 * relaxed @ self.variances / self.n_beads)

    def g3(self, t: Any) -> np.ndarray:
        """Centre-of-mass mean-squared displacement, 6 D t with D = 1 / N."""
        return 6.0 * np.asarray(t, dtype=np.float64) / self.n_beads

    def c_ee(self, t: Any) -> np.ndarray:
        """End-to-end vector autocorrelation, summed over the normal modes."""
        decay = np.exp(-np.multiply.outer(np.asarray(t, dtype=np.float64), self.rates))
        weights = self.end_weights * self.variances
        return np.asarray(decay @ weights / weights.sum())


def discrete_rouse(n_beads: int) -> DiscreteRouse:
    """The Rouse oracle by eigen-decomposition of the connectivity matrix.

    No closed form is used: A is N x N with 2 on the diagonal (1 at both
    ends) and -1 beside it; with b^2 = 1 the spring constant is k = 3, each
    mode has variance 1 / (k w) per component and relaxes at rate k w.
    """
    a = 2.0 * np.eye(n_beads) - np.eye(n_beads, k=1) - np.eye(n_beads, k=-1)
    a[0, 0] = a[-1, -1] = 1.0
    w, v = np.linalg.eigh(a)
    w, v = w[1:], v[:, 1:]  # drop the zero (translation) mode
    k = 3.0
    variances = 1.0 / (k * w)
    return DiscreteRouse(
        tau_rouse=float(1.0 / (k * w[0])),
        rg2=float(3.0 * variances.sum() / n_beads),
        n_beads=n_beads,
        variances=variances,
        rates=k * w,
        end_weights=(v[-1] - v[0]) ** 2,
        vectors=v,
    )


def rouse_window(
    rng: np.random.Generator,
    rouse: DiscreteRouse,
    n_chains: int,
    times: np.ndarray,
    box: Box,
) -> WindowData:
    """An equilibrium window of free Rouse chains at ``times``, with no time step.

    Every normal mode of ``rouse`` is an Ornstein-Uhlenbeck process advanced
    by its exact transition density, and each centre of mass a Brownian path
    with D = 1 / N (Doi and Edwards, The Theory of Polymer Dynamics, 4.1).
    """
    shape = (n_chains, rouse.n_beads - 1, 3)
    sd = np.sqrt(rouse.variances)[:, None]
    amplitude = rng.normal(size=shape) * sd
    centre = rng.uniform(0.0, 1.0, (n_chains, 3)) * box.lengths + box.lo
    path = np.empty((times.size, n_chains, rouse.n_beads, 3))
    for f in range(times.size):
        if f:
            step = times[f] - times[f - 1]
            keep = np.exp(-rouse.rates * step)[:, None]
            noise = rng.normal(size=shape) * sd * np.sqrt(1.0 - keep**2)
            amplitude = keep * amplitude + noise
            centre = centre + math.sqrt(2.0 * step / rouse.n_beads) * rng.normal(
                size=centre.shape
            )
        path[f] = centre[:, None] + np.einsum("np,cpk->cnk", rouse.vectors, amplitude)
    topology = linear_chains([rouse.n_beads] * n_chains)
    return window_from_unwrapped(path.reshape(times.size, -1, 3), topology, box, times)


def per_chain_msid(frame: ChainConfiguration, n: int) -> np.ndarray:
    """Mean squared distance at separation n of each chain, by an explicit loop."""
    x, top = frame.unwrapped(), frame.topology
    return np.array(
        [
            np.mean([np.sum((x[s + i + n] - x[s + i]) ** 2) for i in range(length - n)])
            for s, length in zip(top.chain_starts, top.chain_lengths, strict=True)
        ]
    )


# ----- T3: the single-chain form factor of ideal chains -----


def ideal_chain_form_factor(bond_factor: np.ndarray, n_beads: int) -> np.ndarray:
    """Exact discrete P(q) of an ideal chain of N beads (T3).

    ``bond_factor`` is <exp(i q.b)> of one bond at each q, so a pair n bonds
    apart contributes its n-th power: exp(-q^2 b^2 / 6) for Gaussian bonds,
    sin(q b) / (q b) for freely jointed bonds of fixed length b. The N - k
    pairs at separation k are counted twice, the N self terms once.
    """
    k = np.arange(1, n_beads)
    powers = np.power.outer(np.asarray(bond_factor, dtype=float), k)
    form_factor: np.ndarray = (n_beads + 2.0 * powers @ (n_beads - k)) / n_beads**2
    return form_factor


def debye_function(x: np.ndarray) -> np.ndarray:
    """Continuous Debye function 2 (exp(-x) + x - 1) / x^2, x = q^2 R_g^2 > 0."""
    x = np.asarray(x, dtype=float)
    debye: np.ndarray = 2.0 * (np.expm1(-x) + x) / x**2
    return debye


def per_chain_form_factor(frame: ChainConfiguration, q: Sequence[float]) -> np.ndarray:
    """P(q) of each chain (n_chains, n_q) by an explicit double loop over beads."""
    x, top = frame.unwrapped(), frame.topology
    out = np.empty((top.n_chains, len(q)))
    for c, (s, n) in enumerate(zip(top.chain_starts, top.chain_lengths, strict=True)):
        for m, qm in enumerate(q):
            total = 0.0
            for i in range(s, s + n):
                for j in range(s, s + n):
                    qr = qm * math.dist(x[i], x[j])
                    total += 1.0 if qr == 0.0 else math.sin(qr) / qr
            out[c, m] = total / n**2
    return out


def rod_order(a: float) -> tuple[float, float]:
    """T8: mean and variance of P2 of one rod in the field -h P2, a = h / T.

    By quadrature over cos(theta) of the weight exp(a P2): the exact reference
    for the aligning-field response, independent of the series in a.
    """
    x = np.linspace(0.0, 1.0, 200_001)
    p2 = 1.5 * x * x - 0.5
    weight = np.exp(a * p2)
    norm = np.trapezoid(weight, x)
    mean = float(np.trapezoid(p2 * weight, x) / norm)
    return mean, float(np.trapezoid(p2 * p2 * weight, x) / norm) - mean * mean


# ----- branched artifact runs (WP8) -----


def planted_branches(
    rng: np.random.Generator,
    times: np.ndarray,
    amplitudes: Sequence[float],
    *,
    parents: int = 16,
    gain: float = 50.0,
    tau: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return levels, base and control of a planted artifact, no LAMMPS needed.

    Every branch of parent i at time t is ``p_i + e`` with a parent component
    ``p_i`` (sd 3, shared by the branches of one parent, so only a paired
    score cancels it) and independent unit noise ``e``; each level adds
    ``lambda g exp(-t / tau)``. Shapes ``(L, T, M)``, ``(T, M)``, ``(T, M)``.
    """
    shape = (times.size, parents)
    parent = rng.normal(0.0, 3.0, shape)
    decay = np.exp(-times / tau)[:, None]
    levels = np.stack(
        [parent + a * gain * decay + rng.normal(size=shape) for a in amplitudes]
    )
    return levels, parent + rng.normal(size=shape), parent + rng.normal(size=shape)


def shared_chi_indices(
    rng: np.random.Generator, slices: int, parents: int, *, chi_error: float = 0.02
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-parent X_Q of two lambda = 0 branches and one far level (D-060).

    S_Q(0) of each parent is 1 with sd ``0.05 sqrt(M)``, a 5 % standard error
    of the mean; every slice divides all its branches by one measured chi
    with a relative error ``chi_error``, so ``X_i = S_i / chi - 1`` (T = 1).
    Shapes ``(T, M)`` for the two branches and ``(1, T, M)`` for the level.
    """
    spread = 0.05 * np.sqrt(parents)
    chi = rng.normal(1.0, chi_error, (slices, 1))
    s = rng.normal(1.0, spread, (3, slices, parents))
    s[2] += 1.0
    x = s / chi - 1.0
    return x[2][None], x[0], x[1]


def centred_contributions(
    rng: np.random.Generator, windows: int, frames: int, parents: int
) -> np.ndarray:
    """Return window-mean centred S_Q(0) contributions of three null branches.

    Each frame's order tensor of each parent is five independent unit normal
    components in the orthonormal basis ``conventions.Q_BASIS`` (so |q|^2 is
    their sum of squares), and each branch's contribution of parent i is
    ``M / (M - 1) |q_i - <q>|^2`` (``conventions.S_Q_CENTRED`` without its
    constant prefactor, to which a paired score is blind), averaged over a
    window of ``frames`` frames. No branch has an artifact, so all three
    are lambda = 0 branches. Shape ``(3, windows, parents)``; drawn in chunks.
    """
    out = np.empty((3, windows, parents))
    chunk = 5_000
    for start in range(0, windows, chunk):
        size = min(chunk, windows - start)
        q = rng.normal(size=(3, size, frames, parents, 5))
        q -= q.mean(axis=3, keepdims=True)
        contribution = parents / (parents - 1) * np.sum(q * q, axis=-1)
        out[:, start : start + size] = contribution.mean(axis=2)
    return out


def gaussian_order_tensors(
    rng: np.random.Generator, shape: tuple[int, ...], sd: float
) -> np.ndarray:
    """Return traceless symmetric 3 x 3 tensors of five N(0, sd^2) components.

    The components are those of the orthonormal basis ``conventions.Q_BASIS``,
    so ``q:q`` is their sum of squares and the replica variance of ``q`` has
    trace ``5 sd^2`` exactly. Shape ``(*shape, 3, 3)``.
    """
    c = rng.normal(scale=sd, size=(*shape, 5))
    q = np.zeros((*shape, 3, 3))
    q[..., 0, 0] = c[..., 0] / math.sqrt(2.0) - c[..., 1] / math.sqrt(6.0)
    q[..., 1, 1] = -c[..., 0] / math.sqrt(2.0) - c[..., 1] / math.sqrt(6.0)
    q[..., 2, 2] = 2.0 * c[..., 1] / math.sqrt(6.0)
    for (i, j), a in (((0, 1), 2), ((0, 2), 3), ((1, 2), 4)):
        q[..., i, j] = q[..., j, i] = c[..., a] / math.sqrt(2.0)
    return q


def error_ratio_tolerance(samples: int) -> float:
    """Five standard errors of a reported-over-measured error ratio (D-341).

    The ratio of the rms reported error to the measured spread of the mean,
    over ``samples`` independent slices or windows, scatters by at most
    about ``0.85 / sqrt(samples)``, measured over seeds: 0.66 for the
    absolute centred S_Q(0) and 0.69-0.84 for its paired difference at
    M = 3-16. It is not the Gaussian ``sqrt(2 / samples)``: the
    contributions are scaled chi-squared variables, whose excess kurtosis
    sets the spread.
    """
    return 5.0 * 0.85 / math.sqrt(samples)


ARTIFACT_FRAMES = 5  # frames of every branch, at t = 0, 0.1, ..., 0.4
ARTIFACT_THERMO_EVERY = 5  # steps between log rows; frames are 10 steps apart


def branch_name(operator: str, amplitude: float) -> str:
    """Return the directory of a branch, as the WP8 contract names it."""
    return f"{operator}{amplitude:+.4f}"


def write_artifact_set(
    out: Path,
    *,
    parents: int = 4,
    levels: Sequence[tuple[str, float]] = (("align", 0.05), ("align", 0.1)),
    logs: bool = True,
    chains: int = 3,
) -> dict[str, Any]:
    """Write a branched artifact set (no LAMMPS) and its artifacts.json.

    The parents are :func:`write_trajectory` files (``chains`` chains of six
    beads, three by default, one ``root_seed`` each). Every branch of a
    parent keeps its root seed and frame grid; the lambda = 0 branches are
    the parent's frames and a level is its operator (``align`` along z, or
    ``stiffen``) of them, each with its own Gaussian jitter (sd 0.03) so
    that no two branches are identical. With ``logs``, each run also has a
    log.lammps of random pressures every ARTIFACT_THERMO_EVERY steps.
    Returns the manifest, plus ``pressure[branch]`` of shape (parents, rows)
    and ``log_times`` (not part of the manifest).
    """
    rng = np.random.default_rng(80)
    names = [f"rep{i:03d}" for i in range(parents)]
    sources = _artifact_parents(out, names, chains)
    manifest = _artifact_manifest(out, names, levels)
    manifest["n_chains"] = chains
    steps = np.arange(0, 10 * (ARTIFACT_FRAMES - 1) + 1, ARTIFACT_THERMO_EVERY)
    pressure: dict[str, np.ndarray] = {}
    for branch in manifest["branches"]:
        name = branch["name"]
        manifest["trajectories"][name] = [
            _write_branch_run(out / name / replica, source, branch, rng)
            .relative_to(out)
            .as_posix()
            for source, replica in zip(sources, names, strict=True)
        ]
        pressure[name] = rng.normal(5.0, 0.3, (parents, steps.size))
        if logs:
            manifest.setdefault("logs", {})[name] = [
                f"{name}/{replica}/log.lammps" for replica in names
            ]
            for replica, row in zip(names, pressure[name], strict=True):
                _write_log(out / name / replica / "log.lammps", steps, row)
    (out / "artifacts.json").write_text(json.dumps(manifest, indent=2))
    return manifest | {"pressure": pressure, "log_times": 0.01 * steps}


def correlated_noise(
    rng: np.random.Generator, shape: tuple[int, ...], rho: float
) -> np.ndarray:
    """Gaussian (..., M, B) noise of unit variance, bins correlated at rho."""
    bins = shape[-1]
    cholesky = np.linalg.cholesky(
        rho * np.ones((bins, bins)) + (1 - rho) * np.eye(bins)
    )
    out: np.ndarray = rng.standard_normal(shape) @ cholesky.T
    return out


def _artifact_parents(out: Path, names: Sequence[str], chains: int) -> list[Any]:
    """Write and open the parent trajectories of an artifact set."""
    from polyequil.trajectory import Trajectory

    (out / "parents").mkdir(parents=True)
    return [
        Trajectory(
            write_trajectory(
                out / "parents" / f"{name}.h5",
                chain_lengths=(6,) * chains,
                n_frames=ARTIFACT_FRAMES,
                seed=i,
                root_seed=1000 + i,
            )
        )
        for i, name in enumerate(names)
    ]


def _artifact_manifest(
    out: Path, names: Sequence[str], levels: Sequence[tuple[str, float]]
) -> dict[str, Any]:
    """Return the manifest of an artifact set, without its file lists."""
    branches: list[dict[str, Any]] = [
        {"name": "zero0", "operator": "none", "amplitude": 0.0, "role": "reference"},
        {"name": "zero1", "operator": "none", "amplitude": 0.0, "role": "control"},
    ] + [
        {"name": branch_name(op, a), "operator": op, "amplitude": a, "role": "level"}
        for op, a in levels
    ]
    return {
        "schema": 1,
        "set": str(out.parent),
        "model": "kg",
        "temperature": 1.0,
        "timestep": 0.01,
        "parents": list(names),
        "chain_length": 6,
        "n_chains": 3,
        "segment_bonds": 1,
        "axis": 2,
        "branches": branches,
        "trajectories": {},
        "retained": {
            branch_name(op, a): {
                "chain": {"t0": [a, 0.001], "final": [0.5 * a, 0.002]},
                "bond": {"t0": [0.1 * a, 0.001], "final": [0.0, 0.001]},
            }
            for op, a in levels
        },
        "relaxation": {b["name"]: {"peak_temperature": 1.2} for b in branches},
    }


def _write_branch_run(
    run: Path, source: Any, branch: dict[str, Any], rng: np.random.Generator
) -> Path:
    """Write one run of a branch, its parent's frames moved, as run/traj.h5."""
    from polyequil.artifacts import align, stiffen

    operators: dict[str, Callable[[ChainConfiguration, float], ChainConfiguration]]
    operators = {"align": align, "stiffen": stiffen}
    run.mkdir(parents=True)
    attrs = {"dt": 0.01, "root_seed": source.attrs["root_seed"]}
    with TrajectoryWriter(run / "traj.h5", source.topology, attrs) as writer:
        for index in range(len(source)):
            frame = source.frame(index)
            if branch["amplitude"] > 0.0:
                frame = operators[branch["operator"]](frame, branch["amplitude"])
            moved = frame.unwrapped() + rng.normal(0.0, 0.03, (frame.n_beads, 3))
            writer.append(
                frame_from_unwrapped(moved, frame.topology, frame.box, step=frame.step)
            )
    return run / "traj.h5"


def _write_log(path: Path, steps: np.ndarray, pressure: np.ndarray) -> None:
    """Write a LAMMPS log: a relaxation block, then the production block."""
    head = "Step Time Temp Press Pxx Pyy Pzz\n"
    relax = head + "0 0 1.4 9.0 9 9 9\n100 1.0 1.0 6.0 6 6 6\nLoop time of 1\n"
    rows = "".join(
        f"{s} {0.01 * s:.2f} 1.0 {float(p)!r} {float(p)!r} {float(p)!r} {float(p)!r}\n"
        for s, p in zip(steps, pressure, strict=True)
    )
    path.write_text("LAMMPS (fake)\n" + relax + head + rows + "Loop time of 2\n")


# ----- LAMMPS input files -----

MELTS = Path(__file__).resolve().parents[1] / "src/polyequil/melts"
PROTOCOLS = MELTS / "protocols"  # the preparation protocols and handover.in
STAGES = MELTS / "stages"  # production, switch-on, stages and their continuations
KG_FORCEFIELD = MELTS / "models/kg/forcefield.in"  # the Kremer-Grest force field


def _with_forcefield(text: str, variable: str, forcefield: Path) -> str:
    """Return a LAMMPS text with `include "${variable}/forcefield.in"` replaced
    by the lines of the file `forcefield`."""
    include = re.compile(
        rf"""^\s*["']?include\s+"\$\{{{variable}\}}/forcefield\.in".*$"""
    )
    lines = []
    for line in text.split("\n"):
        lines += forcefield.read_text().split("\n") if include.match(line) else [line]
    return "\n".join(lines)


def with_kg_forcefield(text: str) -> str:
    """Return a LAMMPS text with its includes of the Kremer-Grest force field
    replaced by that file's lines.

    The files of polyequil.melts include forcefield.in of models/kg as
    `${wca}/forcefield.in`; a test that compares the commands of two files
    reads them through this.
    """
    return _with_forcefield(text, "wca", KG_FORCEFIELD)


def with_model_forcefield(text: str, model: str) -> str:
    """Return a LAMMPS text with its includes of `${model}/forcefield.in`
    replaced by the lines of that file of the model named (models/<model>)."""
    return _with_forcefield(text, "model", MELTS / "models" / model / "forcefield.in")


def lammps_settings(text: str) -> list[str]:
    """Return the commands of a LAMMPS text that set interactions, neighbour
    lists, communication and fixes, each once, single-spaced and sorted."""
    keep = ("bond_", "angle_", "special_", "pair_", "neighbor", "neigh_", "comm_",
            "fix ")  # fmt: skip
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return sorted({line for line in lines if line.startswith(keep)})


# ----- processes -----


def process_alive(pid: int) -> bool:
    """Whether a process exists and is not a zombie."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # the pid was reused by another user's process
        return False
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


# ----- stand-ins for LAMMPS -----


def fake_lammps(path: Path, body: str) -> Path:
    """Write an executable stand-in for LAMMPS that runs `body` (shell lines).

    It answers `-h`, which the melt driver asks every LAMMPS first, with
    status 0 and no output.
    """
    path.write_text(f'#!/bin/sh\n[ "$1" = "-h" ] && exit 0\n{body}')
    path.chmod(0o755)
    return path


# A LAMMPS wrapper that does not exec (D-245, D-346): it answers -h as the
# melt driver asks, starts the "LAMMPS" (a sleeping grandchild of the
# command), ignores the stop signals itself if its last argument or
# $FAKE_LMP_MODE is "ignore", writes "<its pid> <the grandchild's pid>" to
# `pids` in its working directory, and waits.
NO_EXEC_WRAPPER = """#!{python}
import os, signal, subprocess, sys, time
if "-h" in sys.argv:
    sys.exit(0)
grandchild = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(60)"], stderr=subprocess.DEVNULL
)
if "ignore" in (sys.argv[-1], os.environ.get("FAKE_LMP_MODE")):
    for number in {signals!r}:
        signal.signal(number, signal.SIG_IGN)
open("pids.tmp", "w").write(f"{{os.getpid()}} {{grandchild.pid}}")
os.replace("pids.tmp", "pids")
grandchild.wait()
time.sleep(60)
"""


def no_exec_wrapper(path: Path) -> Path:
    """Write NO_EXEC_WRAPPER as an executable at `path`; return the path."""
    signals = tuple(int(s) for s in STOP_SIGNALS)
    path.write_text(NO_EXEC_WRAPPER.format(python=sys.executable, signals=signals))
    path.chmod(0o755)
    return path


# Stands in for LAMMPS under the melt driver: appends its call to
# $FAKE_LMP_CALLS, fails where $FAKE_LMP_FAIL (<part of the working
# directory>:<input file>) says, and otherwise writes what the input file
# would leave.
FAKE_MELT_LAMMPS = """\
#!{python}
import json, os, sys
from pathlib import Path

arguments = sys.argv[1:]
if "-h" in arguments:
    sys.exit(0)
script = Path(arguments[arguments.index("-in") + 1])
var = {{arguments[i + 1]: arguments[i + 2]
       for i, word in enumerate(arguments) if word == "-var"}}
cwd = Path.cwd()
call = {{"script": script.name, "folder": script.parent.name, "var": var,
        "cwd": str(cwd), "log": "-log" in arguments
        and arguments[arguments.index("-log") + 1]}}
with open(os.environ["FAKE_LMP_CALLS"], "a") as calls:
    calls.write(json.dumps(call) + "\\n")
where, _, what = os.environ.get("FAKE_LMP_FAIL", ":").partition(":")
if what == script.name and where in str(cwd):
    sys.exit(1)
interrupt = os.environ.get("FAKE_LMP_INTERRUPT_STAGE")
if script.name == "stage.in" and interrupt:  # checkpoints at these steps, then killed
    steps = [int(step) for step in interrupt.split(",")]
    frame = "ITEM: TIMESTEP\\n{{}}\\nITEM: ATOMS id x\\n1 0.5\\n"
    Path("traj.stage.lammpstrj").write_text(
        "".join(frame.format(step) for step in range(0, max(steps) + 101, 100)))
    for step in steps:
        Path(f"stage.checkpoint.{{step}}.restart").write_text("")
    sys.exit(1)
again = os.environ.get("FAKE_LMP_INTERRUPT_RESUME")
if script.name == "stage_resume.in" and again:  # a continuation killed in turn
    for step in again.split(","):
        Path(f"stage.checkpoint.{{step}}.restart").write_text("")
    sys.exit(1)
if script.name in ("stage.in", "stage_resume.in"):
    volume = 23000.0 + int(var["lseed"]) % 997 + 0.125
    drift = float(os.environ.get("FAKE_LMP_DRIFT", "0"))
    Path(var["restartout"]).write_text("restart")
    Path(var["volfile"]).write_text(
        f"{{volume:.17g}} {{800 / volume:.17g}} {{var['avgsteps']}} "
        f"{{volume - drift:.17g}} {{volume + drift:.17g}} 6.25\\n")
elif script.name == "nvt.in" and os.environ.get("FAKE_LMP_INTERRUPT"):
    frame = "ITEM: TIMESTEP\\n{{}}\\nITEM: ATOMS id x\\n1 0.5\\n"
    Path("traj.lammpstrj").write_text(
        "".join(frame.format(step) for step in (0, 100, 200, 300)))
    for step in (100, 200):
        Path(f"checkpoint.{{step}}.restart").write_text("")
    sys.exit(1)
elif script.name in ("nvt.in", "resume.in"):
    Path("final.data").write_text("data")
    Path("final.restart").write_text("restart")
elif Path(var.get("nextfile", "")).name == "production.in":
    Path("final.data").write_text("data")  # a kg protocol, then its production
    Path("final.restart").write_text("restart")
else:  # a kg protocol, ending with the switch-on
    Path("switchon.restart").write_text("restart")
"""


def signal_at_lammps_call(patch: pytest.MonkeyPatch, number: int) -> list[str]:
    """Make LAMMPS call `number` of the melt driver receive SIGTERM instead.

    The calls before it succeed without running anything and any after it
    fail; the list returned fills with the names of the files they were for.
    """
    made: list[str] = []

    def call(session: Any, directory: Path, script: Path, variables: Any) -> bool:
        made.append(script.name)
        if len(made) == number:
            session.on_signal(signal.SIGTERM, None)
        return len(made) < number

    patch.setattr(melt_driver, "_lammps", call)
    return made


# Short times of polyequil-power-analysis for the stand-in below (WP7).
POWER_SHORT = ["--run-time", "2", "--dump-every", "0.5", "--thermo-every", "0.1"]

# The frame writer of the stand-ins for LAMMPS that dump a run (the
# power-analysis and artifact commands; DEFECTS.md D-106): one frame of a
# velocity-free dump of a data file's beads, as LAMMPS writes it after
# read_restart. Plain Python, without braces, to go into a .format template.
FAKE_DUMP_FRAME = r"""
def dump_frame(data, step, positions, images):
    box = "".join("%r %r\n" % (float(a), float(b))
                  for a, b in zip(data.box.lo, data.box.hi))
    atoms = "".join(
        "%d %d 1 " % (i + 1, data.topology.chain_id[i] + 1)
        + " ".join(repr(float(c)) for c in positions[i]) + " "
        + " ".join(str(int(c)) for c in images[i]) + "\n"
        for i in range(len(positions)))
    return ("ITEM: TIMESTEP\n%d\nITEM: NUMBER OF ATOMS\n%d\n" % (step, len(positions))
            + "ITEM: BOX BOUNDS pp pp pp\n" + box
            + "ITEM: ATOMS id mol type x y z ix iy iz\n" + atoms)
"""

# Stands in for LAMMPS under power_analysis.in: records its variables (and
# its working directory in $FAKE_CALLS), fails where $FAKE_FAIL names a part
# of its directory, and otherwise logs the parent's step ($FAKE_PARENT_STEP,
# default 2000), a thermo block at the thermostat's temperature times
# $FAKE_TEMPERATURE_FACTOR, and dumps every dumpevery steps the parent's
# final.data (the production's last frame, beside the restart) without
# velocities, as LAMMPS would from read_restart; then the final files, and
# exits with $FAKE_EXIT (default 0). The thermo line of step 0 repeats the
# last line of the parent's log.production.lammps, if there is one, as a
# continuation of the same state does; where $FAKE_WRONG_ANGLE names a part
# of the directory its E_angle is 0 instead (another k_theta). Where
# $FAKE_NO_TEMP does, the log has no Temp column; where $FAKE_TRUNCATE does,
# the dump ends inside its last frame.
POWER_FAKE_LAMMPS = (
    """#!{python}
import os, sys
from pathlib import Path
from polyequil.io.lammps import read_data, read_log
"""
    + FAKE_DUMP_FRAME
    + """def here(name):
    return bool(os.environ.get(name)) and os.environ[name] in str(Path.cwd())
args = sys.argv[1:]
if "-h" in args:
    sys.exit(0)
v = {{args[i + 1]: args[i + 2] for i, w in enumerate(args) if w == "-var"}}
Path("variables.txt").write_text(repr(v))
if os.environ.get("FAKE_CALLS"):
    with open(os.environ["FAKE_CALLS"], "a") as calls:
        calls.write(str(Path.cwd()) + "\\n")
if os.environ.get("FAKE_FAIL") and os.environ["FAKE_FAIL"] in str(Path.cwd()):
    Path("log.lammps").write_text("ERROR: something\\n")
    sys.exit(1)
data = read_data(Path(v["restart"]).parent / "final.data")
n, dt = data.topology.n_beads, float(v["dt"])
nsteps, every = int(v["nsteps"]), int(v["dumpevery"])
temp = float(v["temp"]) * float(os.environ.get("FAKE_TEMPERATURE_FACTOR", "1"))
log = ["polyequil-power-analysis: parent step "
       + os.environ.get("FAKE_PARENT_STEP", "2000")]
names = ["Step", "Time", "Temp", "Press", "Pxx", "Pyy", "Pzz", "Pxy", "Pxz", "Pyz",
         "PotEng", "KinEng", "E_bond", "E_angle", "Density"]
row = {{"press": 5.0, "pxx": 5.0, "pyy": 5.0, "pzz": 5.0, "pxy": 0.0, "pxz": 0.0,
       "pyz": 0.0, "poteng": 1.0, "kineng": 1.5, "e_bond": 1.0, "e_angle": 1.0,
       "density": 0.85}}
parent = Path(v["restart"]).parent / "log.production.lammps"
first = dict(row)
if parent.exists():
    last = read_log(parent)
    first.update({{k: float(last[k][-1]) for k in row if k in last}})
if here("FAKE_WRONG_ANGLE"):
    first["e_angle"] = 0.0
if here("FAKE_NO_TEMP"):
    names[2] = "Tmp"
log += [" ".join(names)]
for step in range(0, nsteps + 1, int(v["thermoevery"])):
    values = first if step == 0 else row
    log.append(f"{{step}} {{step * dt}} {{temp}} "
               + " ".join(repr(float(values[k])) for k in row))
log += ["Loop time of 1 on 1 procs", "Total wall time: 0:00:00", ""]
Path("log.lammps").write_text("\\n".join(log))
with open("traj.lammpstrj", "w") as dump:
    for step in range(0, nsteps + 1, every):
        dump.write(dump_frame(data, step, data.positions, data.images))
    if here("FAKE_TRUNCATE"):
        dump.write("ITEM: TIMESTEP\\n")
Path("final.data").write_text("data")
Path("final.restart").write_text("restart")
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
"""
)

# The last thermo line of every parent production (its log.production.lammps):
# the state of final.restart, which the continuation's step 0 must repeat.
POWER_PARENT_ROW = {"pxx": 4.687048, "pyy": 4.6, "pzz": 4.7, "poteng": 21.505859,
              "e_bond": 19.2, "e_angle": 0.73832}  # fmt: skip


def write_power_parent_logs(set_dir, step=2000):
    """Give every finished production a log.production.lammps ending at step."""
    header = "Step Time Temp Press " + " ".join(POWER_PARENT_ROW)
    for restart in set_dir.rglob(runset.RESTART):
        if "power_analysis" in restart.parts:
            continue
        values = " ".join(map(repr, POWER_PARENT_ROW.values()))
        rows = [f"{s} {s * 0.01} 1.0 5.0 {values}" for s in (step - 100, step)]
        text = "\n".join([header, *rows, "Loop time of 1 on 1 procs", ""])
        (restart.parent / runset.PRODUCTION_LOG).write_text(text)


def power_stage_set(tmp_path, replicas=4, **options):
    """A made run set for polyequil-power-analysis (Kremer-Grest unless
    ``options`` say otherwise) and its stand-in for LAMMPS."""
    set_dir = make_run_set(tmp_path / "set", replicas=range(replicas), **options)
    write_power_parent_logs(set_dir)
    fake = tmp_path / "fake_lammps"
    fake.write_text(POWER_FAKE_LAMMPS.format(python=sys.executable))
    fake.chmod(0o755)
    return set_dir, fake


def run_power_stage(set_dir, fake, *arguments, env=None):
    """Run the command on a set with short times; return the finished process."""
    command = [sys.executable, "-m", "polyequil.power_analysis.driver"]
    command += [str(set_dir), "--lammps", str(fake), *POWER_SHORT, *arguments]
    return subprocess.run(command, capture_output=True, text=True, env=env)


# ----- run sets as the melt driver leaves them, without running anything -----

# What the model's write_files hands the driver (seeds.json: model.variables).
MODEL_VARIABLES: dict[str, dict[str, object]] = {
    "grest": {},
    "hsu_kremer": {"hkpairpoints": 28001, "hkanglepoints": 19636, "hkbend": 1},
}
SET_BEADS = 6  # beads of the one chain in a made set's initial.data
SET_CHAINS = 3  # chains of SET_BEADS beads in a made production's final.data
SET_BOX = 20.0  # box length of a made production's final.data, sigma


def dump_text(steps: Sequence[int]) -> str:
    """Return a LAMMPS dump of one atom with a frame at each step."""
    return "".join(f"ITEM: TIMESTEP\n{s}\nITEM: ATOMS id\n1\n" for s in steps)


def _chain_data(chain_lengths: Sequence[int] = (SET_BEADS,)) -> str:
    """Return a LAMMPS data file of straight chains along x, one per y row
    (one chain of SET_BEADS beads by default), wrapped into the box."""
    beads, bonds = sum(chain_lengths), sum(chain_lengths) - len(chain_lengths)
    lines = ["chain", "", f"{beads} atoms", f"{bonds} bonds"]
    lines += ["1 atom types", "1 bond types", ""]
    lines += [f"0 20.0 {a}lo {a}hi" for a in "xyz"]
    atoms, links, first = [], [], 1
    for chain, n in enumerate(chain_lengths):
        atoms += [
            f"{first + k} {chain + 1} 1 {(k + 0.5) % 20.0} {chain + 1.0} 1.0"
            for k in range(n)
        ]
        links += [f"{first + k} {first + k + 1}" for k in range(n - 1)]
        first += n
    lines += ["", "Masses", "", "1 1.0", "", "Atoms # angle", "", *atoms]
    lines += ["", "Bonds", ""]
    lines += [f"{k + 1} 1 {pair}" for k, pair in enumerate(links)]
    return "\n".join(lines) + "\n"


def _final_cell(seed: int) -> np.ndarray:
    """Return SET_CHAINS random walks of SET_BEADS beads, bonds of 0.97 sigma."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(SET_CHAINS, SET_BEADS, 3))
    steps *= 0.97 / np.linalg.norm(steps, axis=2, keepdims=True)
    steps[:, 0] = rng.uniform(0.0, SET_BOX, size=(SET_CHAINS, 3))
    return np.cumsum(steps, axis=1)


def make_run_set(
    set_dir: Path,
    *,
    model: str = "kg",
    replicas: Collection[int] = (0, 1, 2, 3),
    temperatures: Sequence[float] = (0.5,),
    finished: Collection[tuple[int, float]] | None = None,
    timestep: float = 0.005,
    damping: float | None = 2.0,
    kappa: float = 1.5,
    frames: Sequence[int] = (0, 500, 1000),
    chain_lengths: Sequence[int] = (SET_BEADS,),
) -> Path:
    """Write the files of a run set that the response commands read.

    A Kremer-Grest set (``model="kg"``) has its production in ``rep<NNN>/``,
    at T = 1, and a seeds.json that names no model (the reader reads no
    other record of it). Any other model has one stage per temperature, in the order
    given, with its production in ``rep<NNN>/T<temperature>/``;
    ``damping=None`` leaves out "damping_times" (replicas older than D-022).
    ``finished`` lists the (replica number, temperature) pairs whose
    production is finished (default: all; T = 1 for Kremer-Grest). Every
    production directory gets traj.lammpstrj with ``frames``, every replica
    initial.data (one chain per entry of ``chain_lengths``, by default one
    of SET_BEADS beads) and a seeds.json with its
    own root_seed. A finished production also gets the final.data a
    production writes (``runset.FINAL_DATA``): SET_CHAINS random walks of
    SET_BEADS beads in a cubic box of SET_BOX from 0, the same for the set
    and different for each replica and temperature.
    """
    switch_on = model != "kg"
    temperatures = tuple(temperatures) if switch_on else (1.0,)
    for number in replicas:
        replica = set_dir / f"rep{number:03d}"
        replica.mkdir(parents=True)
        (replica / "initial.data").write_text(_chain_data(chain_lengths))
        seeds: dict[str, Any] = {"kappa": kappa, "root_seed": 1000 + number}
        if switch_on:
            (replica / "tables").mkdir()
            seeds["model"] = {"name": model, "variables": MODEL_VARIABLES[model]}
            seeds["timestep"] = timestep
            seeds["stages"] = {
                temperature_label(t): {"index": i, "t_stop": t, "timestep": timestep}
                for i, t in enumerate(temperatures)
            }
            if damping is not None:
                seeds["damping_times"] = {"thermostat": damping, "barostat": 10.0}
        (replica / "seeds.json").write_text(json.dumps(seeds))
        for t in temperatures:
            directory = replica / temperature_label(t) if switch_on else replica
            directory.mkdir(exist_ok=True)
            (directory / "traj.lammpstrj").write_text(dump_text(frames))
            if finished is None or (number, t) in finished:
                seed = 100 * number + temperatures.index(t)
                write_data(directory / "final.data", _final_cell(seed), SET_BOX)
                (directory / "final.restart").write_bytes(b"")
    return set_dir


MELT_MODELS = ("kg", "grest", "hsu_kremer")  # the folders of polyequil/melts/models
# A system small enough for a test that runs LAMMPS: 40 chains of 20 beads.
SMALL_MELT = ["--n-chains", "40", "--n-beads", "20", "--switch-time", "20"]


def make_set(module: str, runs: Path, *arguments: str) -> Path:
    """Run a model's command (polyequil.melts.models.<module>) on SMALL_MELT
    with the arguments given, in LAMMPS; return its one run set under `runs`.

    polyequil-kg takes no switch-on, so it gets SMALL_MELT without
    --switch-time (DEFECTS.md D-105). Skips the test if there is no ``lmp``
    on PATH.
    """
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    small = list(SMALL_MELT)
    if module == "kg":
        at = small.index("--switch-time")
        del small[at : at + 2]
    command = [sys.executable, "-m", f"polyequil.melts.models.{module}"]
    command += ["--runs", str(runs), *small, *arguments]
    subprocess.run(command, check=True, capture_output=True)
    (set_dir,) = runs.iterdir()
    return set_dir


def passed_variables(out: Path) -> dict[str, dict[str, str]]:
    """Return the variables of every run under an output directory, by run
    directory: what the response commands' stand-ins for LAMMPS wrote to
    variables.txt."""
    return {
        path.parent.relative_to(out).as_posix(): ast.literal_eval(path.read_text())
        for path in out.rglob("variables.txt")
    }


def lammps_variables(command: Sequence[str]) -> dict[str, str]:
    """Return the ``-var name value`` pairs of a LAMMPS command line."""
    return {
        command[i + 1]: command[i + 2]
        for i, word in enumerate(command)
        if word == "-var"
    }


# ----- study files of polyequil-study (no SLURM anywhere) -----

STUDY_STAGES = ["melt", "kappa-t", "chi", "power-analysis", "artifacts"]


def study_table(runs: Path, **sections: Any) -> dict[str, Any]:
    """Return a small valid study (the parsed TOML of polyequil-study).

    One Kremer-Grest cell, N = 50 with 100 chains, k_theta 0 and 1.5, the
    crude preparation; every stage of STUDY_STAGES with a resources table.
    Keyword arguments replace whole top-level tables (``cell=[...]``).
    """
    table: dict[str, Any] = {
        "site": {"account": "acct", "partition": "", "modules": [], "setup": []},
        "lammps": {"binary": "/opt/lammps/bin/lmp", "flags": "-sf omp -pk omp 1"},
        "study": {"runs": str(runs), "replicas": 16, "stages": list(STUDY_STAGES)},
        "resources": {
            stage: {"time": "1-00:00:00", "cpus_per_task": 16}
            for stage in [*STUDY_STAGES, "artifacts-analyse"]
        },
        "preparation": {
            "crude": {"options": []},
            "auhl2003": {"options": ["--start-kuhn-length", "--protocol", "auhl2003"]},
        },
        "cell": [
            {
                "model": "kg",
                "kappa": [0.0, 1.5],
                "n_beads": 50,
                "n_chains": 100,
                "preparation": ["crude"],
            }
        ],
    }
    table.update(sections)
    return table


# A Grest cell at T = 0.6 for study_table(cell=[...]): its melt holds the
# temperature (isothermal), and chi and artifacts are given the options the
# pilot cell has defaults for.
GREST_CELL = {
    "model": "grest",
    "kappa": [1.5],
    "n_beads": 50,
    "n_chains": 100,
    "preparation": ["crude"],
    "temperatures": [0.6],
    "options": {
        "melt": [
            "--history",
            "isothermal",
            "--temperature",
            "0.6",
            "--switch-time",
            "1000",
            "--hold-time",
            "1000",
        ],
        "chi": ["--discard", "6000"],
        "artifacts": ["--production", "3000"],
    },
}


# Stands in for sbatch: logs its arguments to $FAKE_SBATCH_LOG, one JSON
# list per call, and prints the next job id (counted in $FAKE_SBATCH_LOG.n,
# from 1000), as `sbatch --parsable` does, followed by ";$FAKE_SBATCH_CLUSTER"
# if that is set (a multi-cluster site). Exits $FAKE_SBATCH_EXIT if set, or
# 1 from call number $FAKE_SBATCH_FAIL_AT (1 = the first) on.
FAKE_SBATCH = """\
#!{python}
import json, os, sys
from pathlib import Path

log = Path(os.environ["FAKE_SBATCH_LOG"])
with log.open("a") as calls:
    calls.write(json.dumps(sys.argv[1:]) + "\\n")
calls = len(log.read_text().splitlines())
fail_at = os.environ.get("FAKE_SBATCH_FAIL_AT")
if os.environ.get("FAKE_SBATCH_EXIT") or (fail_at and calls >= int(fail_at)):
    print("sbatch: error: refused", file=sys.stderr)
    sys.exit(int(os.environ.get("FAKE_SBATCH_EXIT") or 1))
counter = Path(str(log) + ".n")
number = int(counter.read_text()) + 1 if counter.exists() else 1000
counter.write_text(str(number))
cluster = os.environ.get("FAKE_SBATCH_CLUSTER")
text = f"{{number}};{{cluster}}" if cluster else str(number)
print(text if "--parsable" in sys.argv else f"Submitted batch job {{number}}")
"""

# Stands in for squeue: logs its arguments to $FAKE_SQUEUE_LOG (if set) and
# prints $FAKE_SQUEUE_JOBS ("<id> <state>" lines, ";" between them) whatever
# it is asked; exits 1 if $FAKE_SQUEUE_FAIL is set.
FAKE_SQUEUE = """\
#!/bin/sh
[ -n "$FAKE_SQUEUE_LOG" ] && echo "$*" >> "$FAKE_SQUEUE_LOG"
[ -n "$FAKE_SQUEUE_FAIL" ] && { echo "squeue: error: no controller" >&2; exit 1; }
printf '%s' "$FAKE_SQUEUE_JOBS" | tr ';' '\\n'
"""

# Stands in for scancel: logs its arguments to $FAKE_SBATCH_LOG.scancel.
FAKE_SCANCEL = """\
#!/bin/sh
echo "$*" >> "$FAKE_SBATCH_LOG.scancel"
"""


def fake_sbatch(directory: Path) -> Path:
    """Write stand-ins for sbatch, squeue and scancel into directory; return it.

    Put it first on PATH; sbatch logs to $FAKE_SBATCH_LOG (FAKE_SBATCH),
    squeue prints $FAKE_SQUEUE_JOBS (FAKE_SQUEUE), scancel logs to
    $FAKE_SBATCH_LOG.scancel (FAKE_SCANCEL).
    """
    directory.mkdir(parents=True, exist_ok=True)
    stand_ins = (("sbatch", FAKE_SBATCH), ("squeue", FAKE_SQUEUE),
                 ("scancel", FAKE_SCANCEL))  # fmt: skip
    for name, text in stand_ins:
        path = directory / name
        path.write_text(
            text.format(python=sys.executable) if name == "sbatch" else text
        )
        path.chmod(0o755)
    return directory


# ----- dense power-analysis sets (WP9) -----

POWER_DUMP_STEPS = 50  # steps between frames: 0.5 tau at dt = 0.01
POWER_THERMO_STEPS = 100  # steps between thermo lines: 1 tau


def ar1_bond_frames(
    topology: ChainTopology,
    box: Box,
    rng: np.random.Generator,
    *,
    n_frames: int,
    phi: float,
    stride: int = POWER_DUMP_STEPS,
) -> list[ChainConfiguration]:
    """Return frames whose bonds and chain starts are stationary Gaussian AR(1).

    Every bond vector (and every chain's first bead) is ``b_t = phi b_(t-1)
    + sqrt(1 - phi^2) e_t`` with unit-variance Gaussian components, so any
    quadratic function of the bonds (R_g^2, the MSID, the order tensor of
    unnormalised bonds) has rho_j = phi^(2j) and tau_int / spacing = (1 +
    phi^2) / (2 (1 - phi^2)) exactly (the square of a Gaussian AR(1)). No
    velocities.
    """
    n = topology.n_beads
    starts = topology.chain_starts[topology.chain_id] == np.arange(n)
    bonds = rng.normal(size=(n, 3))
    frames = []
    for k in range(n_frames):
        if k:
            bonds = phi * bonds + math.sqrt(1.0 - phi * phi) * rng.normal(size=(n, 3))
        steps = bonds.copy()
        steps[starts] += box.lo + box.lengths / 2.0
        walked = np.cumsum(steps, axis=0)
        first = topology.chain_starts[topology.chain_id]
        unwrapped = walked - walked[first] + steps[first]
        frames.append(frame_from_unwrapped(unwrapped, topology, box, step=k * stride))
    return frames


def write_power_set(
    set_dir: Path,
    *,
    replicas: int = 4,
    n_frames: int = 41,
    phi: float | None = None,
    velocities: bool = False,
    temperature: str | None = None,
    chain_lengths: tuple[int, ...] = (6, 6, 6),
    seed: int = 0,
) -> dict[str, Any]:
    """Write a set as polyequil-power-analysis leaves it, without LAMMPS.

    One continuation per replica, rep<NNN>/[<temperature>/]power_analysis/,
    with an HDF5 of ``n_frames`` frames every POWER_DUMP_STEPS steps at dt =
    0.01 (0.5 tau; random walks, or :func:`ar1_bond_frames` with ``phi``)
    keeping root_seed 1000 + i, and a log.lammps of Gaussian pressures
    (mean 5, sd 0.3) every POWER_THERMO_STEPS steps; and the manifest
    power_analysis.json (:func:`power_manifest`) in
    <set>/power_analysis[/<temperature>]. Returns the manifest plus ``out``,
    the manifest's directory, and ``pressure``, (rows, M).
    """
    rng = np.random.default_rng(seed)
    label = [temperature] if temperature else []
    out = set_dir.joinpath("power_analysis", *label)
    out.mkdir(parents=True)
    topology = linear_chains(chain_lengths)
    box = Box(lo=np.zeros(3), lengths=np.array([6.0, 7.0, 8.0]))
    nsteps = POWER_DUMP_STEPS * (n_frames - 1)
    thermo = np.arange(0, nsteps + 1, POWER_THERMO_STEPS)
    pressure = rng.normal(5.0, 0.3, (thermo.size, replicas))
    runs = []
    for i in range(replicas):
        run = set_dir.joinpath(f"rep{i:03d}", *label, "power_analysis")
        run.mkdir(parents=True)
        path = run / f"{set_dir.name}_rep{i:03d}_power_analysis.h5"
        if phi is None:
            write_trajectory(
                path,
                chain_lengths=chain_lengths,
                n_frames=n_frames,
                seed=seed + i,
                root_seed=1000 + i,
                stride=POWER_DUMP_STEPS,
                velocities=velocities,
            )
        else:
            frames = ar1_bond_frames(topology, box, rng, n_frames=n_frames, phi=phi)
            attrs = {"dt": 0.01, "root_seed": 1000 + i}
            with TrajectoryWriter(path, topology, attrs) as w:
                for frame in frames:
                    w.append(frame)
        write_power_log(run / "log.lammps", thermo, pressure[:, i])
        runs.append(run)
    manifest = power_manifest(set_dir, runs, n_frames)
    (out / "power_analysis.json").write_text(json.dumps(manifest, indent=2))
    return manifest | {"out": out, "pressure": pressure}


def write_power_log(path: Path, steps: np.ndarray, pressure: np.ndarray) -> None:
    """Write a continuation's log.lammps: one thermo block, Time and Press."""
    rows = "".join(
        f"{s} {0.01 * s:.2f} 1.0 {float(p)!r}\n"
        for s, p in zip(steps, pressure, strict=True)
    )
    path.write_text("LAMMPS (fake)\nStep Time Temp Press\n" + rows + "Loop time of 1\n")


def power_manifest(
    set_dir: Path, runs: Sequence[Path], n_frames: int
) -> dict[str, Any]:
    """Return power_analysis.json of :func:`write_power_set`'s runs (schema 1).

    The fields of the driver's ``_record`` that the analysis reads, for
    frames every POWER_DUMP_STEPS steps and thermo lines every
    POWER_THERMO_STEPS steps at dt = 0.01; replica i has root_seed 1000 + i.
    """
    nsteps = POWER_DUMP_STEPS * (n_frames - 1)
    names = [run.relative_to(set_dir).parts[0] for run in runs]
    return {
        "schema": 1,
        "set": str(set_dir),
        "model": "kg",
        "temperature": 1.0,
        "timestep": 0.01,
        "replicas": names,
        "unfinished": [],
        "trajectories": [
            (run / f"{set_dir.name}_{name}_power_analysis.h5")
            .relative_to(set_dir)
            .as_posix()
            for run, name in zip(runs, names, strict=True)
        ],
        "logs": [(run / "log.lammps").relative_to(set_dir).as_posix() for run in runs],
        "frames": {
            "count": n_frames,
            "every": 0.5,
            "first": 0.0,
            "last": 0.01 * nsteps,
        },
        "parents": [
            {"replica": name, "root_seed": 1000 + i} for i, name in enumerate(names)
        ],
        "options": {
            "run_time": 0.01 * nsteps,
            "dump_every": 0.5,
            "thermo_every": 0.01 * POWER_THERMO_STEPS,
            "dt": 0.01,
            "ktheta": 1.5,
            "root_seed": 20261213,
            "model": "kg",
            "temperature": 1.0,
        },
        "conventions": {"stage": "power analysis stage"},
    }


# ----- the parent productions of a power-analysis set (D-165) -----

# A production's two-rate frame grid (stages/production.in's defaults at
# dt = 0.01): every 5 tau up to 100 tau, then every 100 tau.
PARENT_FAST_STEPS = 500
PARENT_UNTIL_STEPS = 10000
PARENT_SLOW_STEPS = 10000


def parent_steps(slow_frames: int) -> np.ndarray:
    """Return the steps of a production's two-rate grid with ``slow_frames``
    frames on the slow grid (from step 0)."""
    fast = np.arange(0, PARENT_UNTIL_STEPS, PARENT_FAST_STEPS)
    slow = PARENT_SLOW_STEPS * np.arange(slow_frames)
    return np.unique(np.concatenate([fast, slow]))


def write_dump(path: Path, frames: Sequence[ChainConfiguration]) -> None:
    """Write frames as a LAMMPS ``dump custom`` text file (id mol type x y z ix
    iy iz vx vy vz, as stages/production.in), wrapped with image flags."""
    with path.open("w") as dump:
        for frame in frames:
            lo, hi = frame.box.lo.tolist(), frame.box.hi.tolist()
            dump.write(f"ITEM: TIMESTEP\n{frame.step}\nITEM: NUMBER OF ATOMS\n")
            dump.write(f"{frame.topology.n_beads}\nITEM: BOX BOUNDS pp pp pp\n")
            dump.write("".join(f"{a!r} {b!r}\n" for a, b in zip(lo, hi, strict=True)))
            dump.write("ITEM: ATOMS id mol type x y z ix iy iz vx vy vz\n")
            for k in range(frame.topology.n_beads):
                x, n = frame.positions[k].tolist(), frame.images[k].tolist()
                mol = int(frame.topology.chain_id[k]) + 1
                dump.write(
                    f"{k + 1} {mol} 1 {x[0]!r} {x[1]!r} {x[2]!r} "
                    f"{n[0]} {n[1]} {n[2]} 0.0 0.0 0.0\n"
                )


def write_parent_productions(
    set_dir: Path,
    *,
    phi: float,
    slow_frames: int = 201,
    chain_lengths: tuple[int, ...] = (6, 6, 6),
    seed: int = 0,
    out: Path | None = None,
    stages: Sequence[float] | None = None,
) -> list[Path]:
    """Give every parent of a :func:`write_power_set` manifest its production.

    Kremer-Grest layout by default (the production in rep<NNN>/); with
    ``stages``, a Grest thermal history with one production per stage
    temperature in rep<NNN>/T<temperature>/ (seeds.json records the model
    and the stages), of which the manifest's temperature is the one
    continued. Each production has final.data (the last frame),
    final.restart (a few bytes, distinct per production) and traj.lammpstrj
    on the two-rate grid of :func:`parent_steps`; seeds.json holds the
    parent's root_seed. The frames on the slow grid are
    :func:`ar1_bond_frames` with ``phi`` per slow spacing (100 tau), so a
    quadratic diagnostic has tau_int = 100 (1 + phi^2) / (2 (1 - phi^2)) tau
    exactly; the dense frames before 100 tau are independent random walks
    (a preparation the window leaves out). The manifest in ``out`` (default
    <set>/power_analysis) gains each parent's restart_sha256, as the stage
    driver records it. Returns the production directories it continued.
    """
    out = set_dir / "power_analysis" if out is None else out
    manifest = json.loads((out / "power_analysis.json").read_text())
    rng = np.random.default_rng(seed)
    topology = linear_chains(chain_lengths)
    box = Box(lo=np.zeros(3), lengths=np.array([6.0, 7.0, 8.0]))
    directories = []
    for i, parent in enumerate(manifest["parents"]):
        replica = set_dir / parent["replica"]
        replica.mkdir(parents=True, exist_ok=True)
        seeds = _parent_seeds(replica, parent["root_seed"], stages)
        (replica / "seeds.json").write_text(json.dumps(seeds))
        slow = ar1_bond_frames(
            topology, box, rng, n_frames=slow_frames, phi=phi, stride=PARENT_SLOW_STEPS
        )
        dense = [
            random_walk_frame(topology, box, rng, step=int(s), velocities=False)
            for s in parent_steps(1)
            if s % PARENT_SLOW_STEPS
        ]
        frames = sorted([*slow, *dense], key=lambda f: f.step)
        cell = frames[-1].unwrapped().reshape(len(chain_lengths), -1, 3)
        temperatures: list[float | None] = [None] if stages is None else [*stages]
        for t in temperatures:
            directory = replica if t is None else replica / temperature_label(t)
            directory.mkdir(exist_ok=True)
            write_dump(directory / runset.DUMP, frames)
            write_data(directory / runset.FINAL_DATA, cell, box.lengths)
            restart = directory / runset.RESTART
            restart.write_bytes(f"restart of {directory} {i}".encode())
            if t is None or t == manifest["temperature"]:
                parent["restart_sha256"] = file_sha256(restart)
                directories.append(directory)
    (out / "power_analysis.json").write_text(json.dumps(manifest, indent=2))
    return directories


def _parent_seeds(
    replica: Path, root_seed: int, stages: Sequence[float] | None
) -> dict[str, Any]:
    """Return a parent's seeds.json: Kremer-Grest, or a Grest history."""
    seeds: dict[str, Any] = {"root_seed": root_seed, "kappa": 1.5}
    if stages is None:
        return seeds
    (replica / "tables").mkdir(exist_ok=True)
    return seeds | {
        "model": {"name": "grest", "variables": MODEL_VARIABLES["grest"]},
        "timestep": 0.01,
        "stages": {
            temperature_label(t): {"index": k, "t_stop": t, "timestep": 0.01}
            for k, t in enumerate(stages)
        },
        "damping_times": {"thermostat": 2.0, "barostat": 10.0},
    }


# ----- exactly solvable systems: the Stage 2 science tests (WP15) -----
# Each builder's observable has a closed form at fixed N in a periodic box, so
# a test of it needs only a statistical tolerance (testing.md section 3).


def replica_mean(samples: Any) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error over axis 0 of independent samples (ddof 1)."""
    samples = np.asarray(samples, dtype=np.float64)
    return samples.mean(axis=0), samples.std(axis=0, ddof=1) / math.sqrt(len(samples))


def gaussian_clusters(
    rng: np.random.Generator, n_clusters: int, size: int, sigma: float, box: Box
) -> ChainConfiguration:
    """``n_clusters`` uniform centres, each with ``size`` points at N(0, sigma^2 I).

    At fixed N and any k != 0 of the reciprocal lattice,
    ``S(k) = 1 + (size - 1) exp(-k^2 sigma^2)`` exactly: wrapping does not
    change a characteristic function at a lattice vector.
    """
    centres = rng.uniform(0.0, 1.0, (n_clusters, 1, 3)) * box.lengths + box.lo
    points = centres + sigma * rng.normal(size=(n_clusters, size, 3))
    return point_configuration(points.reshape(-1, 3), box)


def cluster_structure_factor(k: Any, size: int, sigma: float) -> np.ndarray:
    """Exact S(k) of :func:`gaussian_clusters`."""
    return np.asarray(1.0 + (size - 1) * np.exp(-(np.asarray(k) ** 2) * sigma**2))


def cluster_pair_correlation(
    edges: np.ndarray, n_clusters: int, size: int, sigma: float, volume: float
) -> np.ndarray:
    """Exact <g(r)> per bin of :func:`gaussian_clusters`, as pair_correlation scales it.

    Same-cluster separations are N(0, 2 sigma^2 I), so |d| is Maxwell with
    scale sigma sqrt 2; other pairs are uniform on the torus. Valid while the
    Gaussian tail beyond L/2 is negligible.
    """
    x = edges / (sigma * math.sqrt(2.0))
    erf = np.array([math.erf(v / math.sqrt(2.0)) for v in x])
    cdf = erf - math.sqrt(2.0 / math.pi) * x * np.exp(-0.5 * x * x)
    n = n_clusters * size
    pairs = 0.5 * n * (n - 1)
    intra = 0.5 * n_clusters * size * (size - 1)
    shell = (4.0 * math.pi / 3.0) * np.diff(edges**3) / volume
    return np.asarray(
        (intra * np.diff(cdf) + (pairs - intra) * shell) / (pairs * shell)
    )


def einstein_crystal(
    rng: np.random.Generator, cells: int, spacing: float, sigma: float
) -> ChainConfiguration:
    """Simple cubic lattice of ``cells^3`` sites, each displaced by N(0, sigma^2 I).

    ``S(k) = 1 - exp(-k^2 sigma^2) + N exp(-k^2 sigma^2) [k a reciprocal
    vector of the crystal]`` (Debye-Waller): hyperuniform, S(k -> 0) = 0.
    """
    box = Box(lo=np.zeros(3), lengths=np.full(3, cells * spacing))
    grid = np.arange(cells) * spacing
    sites = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1)
    points = sites.reshape(-1, 3) + sigma * rng.normal(size=(cells**3, 3))
    return point_configuration(points, box)


def gaussian_chains(
    rng: np.random.Generator, n_chains: int, n_beads: int, bond: float, box: Box
) -> ChainConfiguration:
    """Ideal chains with Gaussian bonds, <b^2> = bond^2, at uniform starts (T3)."""
    steps = rng.normal(scale=bond / math.sqrt(3.0), size=(n_chains, n_beads, 3))
    steps[:, 0] = rng.uniform(0.0, 1.0, (n_chains, 3)) * box.lengths + box.lo
    unwrapped = np.cumsum(steps, axis=1).reshape(-1, 3)
    return frame_from_unwrapped(unwrapped, linear_chains([n_beads] * n_chains), box)


def write_gaussian_trajectory(
    path: Path, *, n_chains: int, n_beads: int, seed: int, bond: float = 1.0
) -> Path:
    """Write one frame of ``gaussian_chains`` as a replica with ``root_seed = seed``."""
    box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    frame = gaussian_chains(np.random.default_rng(seed), n_chains, n_beads, bond, box)
    attrs = {"dt": 0.01, "root_seed": seed}
    with TrajectoryWriter(path, frame.topology, attrs) as writer:
        writer.append(frame)
    return path


def debye_structure_factor(k: Any, n_beads: int, bond: float) -> np.ndarray:
    """Exact monomer S(k) of non-interacting Gaussian chains: the discrete Debye sum.

    ``S(k) = (1/n) sum_ij exp(-k^2 b^2 |i - j| / 6) = n P(k)``; chains at
    independent uniform positions add nothing at k != 0.
    """
    lag = np.arange(1, n_beads)
    decay = np.exp(-np.multiply.outer(np.asarray(k) ** 2, lag) * bond**2 / 6.0)
    return np.asarray(1.0 + 2.0 * (decay * (n_beads - lag)).sum(axis=-1) / n_beads)


def _hard_sphere_sweeps(
    x: np.ndarray, length: float, picks: np.ndarray, moves: np.ndarray
) -> int:  # pragma: no cover (numba-compiled by hard_sphere_frames)
    """Metropolis moves of hard spheres of diameter 1, in place.

    Move ``m`` displaces sphere ``picks[m]`` by ``moves[m]``; the random
    numbers come from the caller's Generator, so numba needs no seeding.
    """
    n = x.shape[0]
    accepted = 0
    # scalar arithmetic only: numba would allocate a vector per pair otherwise
    for m in range(picks.size):
        i = picks[m]
        tx = x[i, 0] + moves[m, 0]
        ty = x[i, 1] + moves[m, 1]
        tz = x[i, 2] + moves[m, 2]
        free = True
        for j in range(n):
            if j == i:
                continue
            dx = tx - x[j, 0]
            dy = ty - x[j, 1]
            dz = tz - x[j, 2]
            dx -= length * np.rint(dx / length)
            dy -= length * np.rint(dy / length)
            dz -= length * np.rint(dz / length)
            if dx * dx + dy * dy + dz * dz < 1.0:
                free = False
                break
        if free:
            x[i, 0] = tx - length * np.floor(tx / length)
            x[i, 1] = ty - length * np.floor(ty / length)
            x[i, 2] = tz - length * np.floor(tz / length)
            accepted += 1
    return accepted


@functools.cache
def _hard_sphere_kernel() -> Callable[..., int]:
    """The numba-compiled sweeps, compiled on first use only."""
    from numba import njit

    kernel: Callable[..., int] = njit(cache=False)(_hard_sphere_sweeps)
    return kernel


def hard_sphere_frames(
    cells: int,
    packing: float,
    *,
    seed: int,
    equilibration: int,
    frames: int,
    every: int,
    step: float = 0.35,
) -> tuple[Box, np.ndarray]:
    """Equilibrium hard spheres (diameter 1) by Metropolis Monte Carlo.

    From a simple cubic start of ``cells^3`` spheres at packing fraction
    ``packing``; returns the box and positions (frames, cells^3, 3), ``every``
    sweeps of single-sphere moves (uniform in a cube of side ``step``) apart,
    after ``equilibration`` sweeps. Frames of one call are correlated: an
    error bar needs independent calls (seeds).
    """
    sweep = _hard_sphere_kernel()
    rng = np.random.default_rng(seed)
    n = cells**3
    length = (n * math.pi / (6.0 * packing)) ** (1.0 / 3.0)
    assert length / cells > 1.0, "the simple cubic start must not overlap"
    grid = (np.arange(cells) + 0.5) * length / cells
    x = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)
    x = np.ascontiguousarray(x)
    out = np.empty((frames, n, 3))
    for f in range(-1, frames):
        count = n * (equilibration if f < 0 else every)
        moves = step * (rng.random((count, 3)) - 0.5)
        sweep(x, length, rng.integers(0, n, count), moves)
        if f >= 0:
            out[f] = x
    return Box(lo=np.zeros(3), lengths=np.full(3, length)), out


def percus_yevick_structure_factor(k: Any, packing: float) -> np.ndarray:
    """Percus-Yevick S(k) of hard spheres of diameter 1, by quadrature of c(r).

    Wertheim's ``c(r) = -(l1 + 6 eta l2 r + eta l1 r^3 / 2)`` in the core,
    ``l1 = (1 + 2 eta)^2 / (1 - eta)^4``, ``l2 = -(1 + eta/2)^2 / (1 - eta)^4``
    (Hansen and McDonald, Theory of Simple Liquids, 4th ed., 4.4), and
    ``S = 1 / (1 - rho c(k))``.
    """
    eta = packing
    l1 = (1.0 + 2.0 * eta) ** 2 / (1.0 - eta) ** 4
    l2 = -((1.0 + 0.5 * eta) ** 2) / (1.0 - eta) ** 4
    nodes, weights = np.polynomial.legendre.leggauss(200)
    r, w = 0.5 * (nodes + 1.0), 0.5 * weights
    c = -(l1 + 6.0 * eta * l2 * r + 0.5 * eta * l1 * r**3)
    kr = np.multiply.outer(np.asarray(k, dtype=np.float64), r)
    c_k = 4.0 * math.pi * (np.sinc(kr / math.pi) * (w * r * r * c)).sum(axis=-1)
    return np.asarray(1.0 / (1.0 - (6.0 * eta / math.pi) * c_k))


def percus_yevick_s0(packing: float) -> float:
    """PY S(0) = (1 - eta)^4 / (1 + 2 eta)^2, the closed form of the quadrature."""
    return (1.0 - packing) ** 4 / (1.0 + 2.0 * packing) ** 2


def carnahan_starling_s0(packing: float) -> float:
    """rho k_B T kappa_T of hard spheres, from the Carnahan-Starling equation."""
    eta = packing
    return (1.0 - eta) ** 4 / (1.0 + 4.0 * eta + 4.0 * eta**2 - 4.0 * eta**3 + eta**4)


def sample_rotors(
    rng: np.random.Generator,
    count: int,
    *,
    cubic: float,
    field: float,
    direction: Any,
) -> np.ndarray:
    """Unit vectors from ``exp(cubic sum_a u_a^4 + field P2(u.n))``, by rejection.

    ``cubic`` and ``field`` are already divided by the temperature: a crystal
    field of cubic symmetry and the aligning field U = -h P2(u.n).
    """
    n = np.asarray(direction, dtype=np.float64)
    n = n / np.linalg.norm(n)
    bound = max(cubic, cubic / 3.0) + max(field, -0.5 * field)
    kept: list[np.ndarray] = []
    have = 0
    while have < count:
        u = rng.normal(size=(2 * count, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        log_w = cubic * (u**4).sum(axis=1) + field * (1.5 * (u @ n) ** 2 - 0.5)
        u = u[np.log(rng.uniform(size=u.shape[0])) < log_w - bound]
        kept.append(u)
        have += u.shape[0]
    return np.concatenate(kept)[:count]


def rotor_susceptibility(cubic: float, direction: Any) -> float:
    """Exact T chi = <P2(u.n)^2> - <P2(u.n)>^2 of one rotor at zero field.

    By product quadrature over the sphere (Gauss-Legendre in cos theta,
    midpoints in phi) of the weight of :func:`sample_rotors`.
    """
    n = np.asarray(direction, dtype=np.float64)
    n = n / np.linalg.norm(n)
    nodes, weights = np.polynomial.legendre.leggauss(160)
    phi = 2.0 * math.pi * (np.arange(320) + 0.5) / 320
    sin = np.sqrt(1.0 - nodes**2)
    ux = np.multiply.outer(sin, np.cos(phi))
    uy = np.multiply.outer(sin, np.sin(phi))
    uz = np.multiply.outer(nodes, np.ones_like(phi))
    w = weights[:, None] * np.exp(cubic * (ux**4 + uy**4 + uz**4))
    p2 = 1.5 * (ux * n[0] + uy * n[1] + uz * n[2]) ** 2 - 0.5
    mean = float((w * p2).sum() / w.sum())
    return float((w * p2 * p2).sum() / w.sum()) - mean * mean


def dimers(u: np.ndarray, rng: np.random.Generator, box: Box) -> ChainConfiguration:
    """Two-bead chains with bond vectors ``u`` at independent uniform positions."""
    first = rng.uniform(0.0, 1.0, u.shape) * box.lengths + box.lo
    unwrapped = np.stack([first, first + u], axis=1).reshape(-1, 3)
    return frame_from_unwrapped(unwrapped, linear_chains([2] * u.shape[0]), box)


def frc_orientational_s0(n_bonds: int, cos_gamma: float) -> float:
    """Exact S_Q(0) of independent freely rotating chains of ``n_bonds`` bonds (T4).

    With free torsions <P2(u_i . u_j)> = P2(cos gamma)^|i-j| (Legendre
    addition theorem; Flory, Statistical Mechanics of Chain Molecules, ch. I)
    and q_i : q_j = (2/3) P2(u_i . u_j), so
    ``S_Q(0) = (1/5) (1/n) sum_ij p^|i-j|``, p = P2(cos gamma).
    """
    p = 1.5 * cos_gamma**2 - 0.5
    lag = np.arange(1, n_bonds)
    return 0.2 * (1.0 + 2.0 * float(((n_bonds - lag) * p**lag).sum()) / n_bonds)
