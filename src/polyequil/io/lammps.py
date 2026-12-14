"""
Readers for LAMMPS data files, text dumps, and log files, and HDF5 conversion.

Supported: orthogonal boxes; atom styles ``bond``, ``angle``, ``molecular``,
and ``full``; ``dump custom`` text files with an ``id`` column and one of the
coordinate sets ``x y z`` (as stored), ``xu yu zu`` (unwrapped), ``xs ys zs``
(scaled), or ``xsu ysu zsu`` (scaled unwrapped), optionally ``ix iy iz`` and
``vx vy vz``. Atom ids must be ``1..n``. When a dump has stored coordinates but
no image flags, flags are rebuilt per frame from bonds (see
:meth:`~polyequil.topology.ChainTopology.make_whole`).

Sam Dawley
10/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, TypeVar

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import IMAGES_FROM_BONDS, IMAGES_FROM_DUMP
from polyequil.errors import FormatError
from polyequil.io.hdf5 import TrajectoryWriter
from polyequil.topology import ChainTopology

# ============================================================
# CONSTANTS
# ============================================================

_LOG = logging.getLogger(__name__)

POSITION_COLUMNS: dict[str, tuple[tuple[str, ...], bool, bool]] = {
    # name set -> (columns, scaled, unwrapped)
    "stored": (("x", "y", "z"), False, False),
    "unwrapped": (("xu", "yu", "zu"), False, True),
    "scaled": (("xs", "ys", "zs"), True, False),
    "scaled_unwrapped": (("xsu", "ysu", "zsu"), True, True),
}
IMAGE_COLUMNS: tuple[str, ...] = ("ix", "iy", "iz")
VELOCITY_COLUMNS: tuple[str, ...] = ("vx", "vy", "vz")
ATOM_STYLE_COLUMNS: dict[str, int] = {"bond": 3, "angle": 3, "molecular": 3, "full": 4}

# ============================================================
# TYPES
# ============================================================

IntegerT = TypeVar("IntegerT", np.int32, np.int64)


@dataclass(frozen=True, slots=True, eq=False)
class LammpsData:
    """Topology, box, and coordinates read from a LAMMPS data file."""

    topology: ChainTopology
    box: Box
    positions: NDArray[np.float64]
    images: NDArray[np.int32]


# ============================================================
# DATA FILES
# ============================================================


def read_data(path: str | Path) -> LammpsData:
    """Read a LAMMPS data file with linear-chain topology.

    Raises
    ------
    FormatError
        On a triclinic box, an unsupported atom style, ids not ``1..n``, a
        section row that is not numeric, Atoms rows of a width the style
        does not have (with or without three image flags), a position that
        is not finite, an image flag, atom type or bond or angle atom that is
        not an integer, bytes that are not UTF-8, or a missing or malformed
        ``xlo xhi`` (``ylo yhi``, ``zlo zhi``) line: not two finite numbers
        with hi > lo.

    Examples
    --------
    A three-bead chain stored wrapped across the x boundary, without image
    flags, so they are rebuilt from the bonds:

    >>> import tempfile
    >>> from pathlib import Path
    >>> from polyequil.io.lammps import read_data
    >>> text = '''LAMMPS data file
    ...
    ... 3 atoms
    ... 2 bonds
    ...
    ... 0.0 10.0 xlo xhi
    ... 0.0 10.0 ylo yhi
    ... 0.0 10.0 zlo zhi
    ...
    ... Atoms # bond
    ...
    ... 1 1 1 9.5 5.0 5.0
    ... 2 1 1 0.5 5.0 5.0
    ... 3 1 1 1.5 5.0 5.0
    ...
    ... Bonds
    ...
    ... 1 1 1 2
    ... 2 1 2 3
    ... '''
    >>> folder = tempfile.TemporaryDirectory()
    >>> path = Path(folder.name) / "chain.data"
    >>> _ = path.write_text(text)
    >>> data = read_data(path)
    >>> data.topology.chain_lengths.tolist(), data.box.lengths.tolist()
    ([3], [10.0, 10.0, 10.0])
    >>> data.images[:, 0].tolist()
    [0, 1, 1]
    >>> folder.cleanup()
    """
    header, sections = _data_sections(_read_text(path).splitlines())
    if "xy xz yz" in header:
        raise FormatError(f"{path}: triclinic boxes are not supported")
    box = _bounds_box(_data_bounds(header, path), str(path))
    style, rows = sections.get("Atoms", ("", []))
    if style not in ATOM_STYLE_COLUMNS:
        raise FormatError(
            f"{path}: atom style {style!r} not in {list(ATOM_STYLE_COLUMNS)}"
        )
    table = _numeric_table(rows, f"{path} Atoms")
    order = _id_order(table[:, 0], f"{path} Atoms")
    table = table[order]
    positions, images = _atom_columns(table, style, f"{path} Atoms")
    _, mol_index = np.unique(table[:, 1], return_inverse=True)
    topology = ChainTopology(
        bonds=_index_rows(sections.get("Bonds", ("", []))[1], 2, f"{path} Bonds"),
        angles=_index_rows(sections.get("Angles", ("", []))[1], 3, f"{path} Angles"),
        chain_id=_first_appearance_labels(mol_index),
        bead_type=_integers(table[:, 2], "atom type", f"{path} Atoms", np.int64),
    )
    if images is None:
        images = topology.make_whole(positions, box)
    return LammpsData(topology, box, positions, images)


# ============================================================
# DUMP FILES
# ============================================================


def dump_images_source(path: str | Path) -> str:
    """Return where image flags of the dump's frames will come from."""
    columns = _first_atoms_columns(path)
    kind = _position_kind(columns, str(path))
    unwrapped = POSITION_COLUMNS[kind][2]
    has_images = all(c in columns for c in IMAGE_COLUMNS)
    return IMAGES_FROM_DUMP if unwrapped or has_images else IMAGES_FROM_BONDS


def iter_dump(
    path: str | Path, topology: ChainTopology, *, dt: float
) -> Iterator[ChainConfiguration]:
    """Stream the frames of a ``dump custom`` text file, sorted by atom id.

    Parameters
    ----------
    path : str | Path
        The dump file.
    topology : ChainTopology
        Topology from the matching data file.
    dt : float
        Timestep, so that ``time = step * dt``.

    Yields
    ------
    ChainConfiguration
        One frame at a time; memory use is one frame.

    Raises
    ------
    FormatError
        If ``dt`` is not positive, or a frame is malformed, truncated,
        triclinic, has the wrong atom count or ids not ``1..n``, a header or
        row that is not numeric, box bounds that are not finite or have
        hi <= lo, no ``id`` column, column names that do not match its rows,
        a position that is not finite, an image flag that is not an int32
        (stored, or implied by an unwrapped position), or bytes that are not
        UTF-8; the message names the frame.

    Examples
    --------
    Two frames of a dimer, atoms listed in any order:

    >>> import tempfile
    >>> from pathlib import Path
    >>> from polyequil.io.lammps import iter_dump
    >>> from polyequil.topology import linear_chains
    >>> frame = '''ITEM: TIMESTEP
    ... {step}
    ... ITEM: NUMBER OF ATOMS
    ... 2
    ... ITEM: BOX BOUNDS pp pp pp
    ... 0.0 10.0
    ... 0.0 10.0
    ... 0.0 10.0
    ... ITEM: ATOMS id type x y z ix iy iz
    ... 2 1 {x2} 5.0 5.0 0 0 0
    ... 1 1 1.0 5.0 5.0 0 0 0
    ... '''
    >>> folder = tempfile.TemporaryDirectory()
    >>> path = Path(folder.name) / "dimer.dump"
    >>> text = frame.format(step=0, x2=2.0) + frame.format(step=50, x2=2.5)
    >>> _ = path.write_text(text)
    >>> frames = list(iter_dump(path, linear_chains([2]), dt=0.01))
    >>> [(f.step, f.time) for f in frames]
    [(0, 0.0), (50, 0.5)]
    >>> frames[1].positions[:, 0].tolist()
    [1.0, 2.5]
    >>> folder.cleanup()
    """
    if not dt > 0.0:
        raise FormatError(f"dt must be positive, got {dt}")
    with open(path, encoding="utf-8") as handle:
        for index in range(np.iinfo(np.int64).max):
            frame = _read_dump_frame(handle, topology, dt, f"{path} frame {index}")
            if frame is None:
                return
            yield frame


# ============================================================
# LOG FILES
# ============================================================


def read_log(path: str | Path, block: int = -1) -> dict[str, NDArray[Any]]:
    """Return one thermo block of a LAMMPS log as lower-case named columns.

    Blocks start at a header line beginning with ``Step`` and end at
    ``Loop time``; non-numeric lines inside a block (warnings) are skipped.
    ``step`` is int64; every other column is float64. A file that is not
    UTF-8, has no such block, or has a step that is not an integer raises
    FormatError.
    """
    blocks = _thermo_blocks(_read_text(path).splitlines())
    if not blocks:
        raise FormatError(f"{path}: no thermo block found")
    try:
        header, rows = blocks[block]
    except IndexError as exc:
        raise FormatError(f"{path}: has {len(blocks)} thermo blocks") from exc
    data = np.asarray(rows, dtype=np.float64).reshape(-1, len(header))
    columns: dict[str, NDArray[Any]] = {
        name.lower(): data[:, k] for k, name in enumerate(header)
    }
    columns["step"] = _integers(columns["step"], "step", str(path), np.int64)
    return columns


# ============================================================
# CONVERSION
# ============================================================


def convert_lammps(
    data: str | Path,
    dump: str | Path,
    out: str | Path,
    *,
    log: str | Path | None = None,
    dt: float | None = None,
    attrs: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Convert a LAMMPS data file + dump (+ log) into one ``polyequil-1`` HDF5 file.

    The output is what :class:`~polyequil.trajectory.Trajectory` and
    :class:`~polyequil.ensemble.TrajectoryEnsemble` read. Frames are streamed
    one at a time.

    Parameters
    ----------
    data : str | Path
        Data file with the chain topology (see :func:`read_data`).
    dump : str | Path
        Text dump with ``id`` and positions (see :func:`iter_dump`).
    out : str | Path
        HDF5 file to write.
    log : str | Path or None, optional
        LAMMPS log; its last thermo block is stored too.
    dt : float or None, optional
        Time per step; ``None`` reads it from the log's ``Time`` column.
    attrs : Mapping[str, Any] or None, optional
        Extra root attributes, e.g. a ``root_seed``.
    overwrite : bool, optional
        Replace ``out`` if it exists.

    Returns
    -------
    Path
        ``out``.

    Raises
    ------
    FormatError
        If an input is malformed or unsupported, or ``dt`` is neither given
        nor readable from the log.
    ValidationError
        If ``out`` exists and ``overwrite`` is false.

    Examples
    --------
    A two-bead chain and a one-frame dump:

    >>> import tempfile
    >>> from pathlib import Path
    >>> from polyequil.io.lammps import convert_lammps
    >>> from polyequil.trajectory import Trajectory
    >>> data = '''LAMMPS data file
    ...
    ... 2 atoms
    ... 1 bonds
    ...
    ... 0 10 xlo xhi
    ... 0 10 ylo yhi
    ... 0 10 zlo zhi
    ...
    ... Atoms # bond
    ...
    ... 1 1 1 1.0 5.0 5.0
    ... 2 1 1 2.0 5.0 5.0
    ...
    ... Bonds
    ...
    ... 1 1 1 2
    ... '''
    >>> dump = '''ITEM: TIMESTEP
    ... 100
    ... ITEM: NUMBER OF ATOMS
    ... 2
    ... ITEM: BOX BOUNDS pp pp pp
    ... 0 10
    ... 0 10
    ... 0 10
    ... ITEM: ATOMS id x y z
    ... 1 1.0 5.0 5.0
    ... 2 2.5 5.0 5.0
    ... '''
    >>> folder = tempfile.TemporaryDirectory()
    >>> root = Path(folder.name)
    >>> _ = (root / "c.data").write_text(data), (root / "c.dump").write_text(dump)
    >>> out = convert_lammps(root / "c.data", root / "c.dump", root / "c.h5", dt=0.01)
    >>> frame = Trajectory(out).frame(0)
    >>> frame.time, frame.positions[:, 0].tolist()
    (1.0, [1.0, 2.5])
    >>> folder.cleanup()
    """
    topology = read_data(data).topology
    thermo = read_log(log) if log is not None else None
    if dt is None:
        dt = _dt_from_thermo(thermo)
    record = {"dt": dt, "source_data": str(data), "source_dump": str(dump)}
    if log is not None:
        record["source_log"] = str(log)
    source = dump_images_source(dump)
    with TrajectoryWriter(
        out,
        topology,
        {**dict(attrs or {}), **record},
        images_source=source,
        overwrite=overwrite,
    ) as writer:
        count = 0
        for frame in iter_dump(dump, topology, dt=dt):
            writer.append(frame)
            count += 1
        if thermo is not None:
            writer.write_thermo(thermo)
    _LOG.info(
        "converted %d frames of %s into %s (image flags: %s)", count, dump, out, source
    )
    return Path(out)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _is_section_header(text: str) -> bool:
    """Return whether a comment-stripped line is a data-file section keyword."""
    return bool(text) and all(word.isalpha() for word in text.split())


def _data_sections(
    lines: list[str],
) -> tuple[dict[str, tuple[float, ...]], dict[str, tuple[str, list[str]]]]:
    """Split a data file into header keywords and (style comment, rows) sections."""
    header: dict[str, tuple[float, ...]] = {}
    sections: dict[str, tuple[str, list[str]]] = {}
    current: str | None = None
    for line in lines[1:]:
        text, _, comment = line.partition("#")
        text = text.strip()
        if not text:
            continue
        if _is_section_header(text):
            current = text
            sections[current] = (comment.strip(), [])
        elif current is None:
            values, keyword = _header_entry(text)
            header[keyword] = values
        else:
            sections[current][1].append(text)
    return header, sections


def _header_entry(text: str) -> tuple[tuple[float, ...], str]:
    """Split a header line into its leading numbers and trailing keyword."""
    words = text.split()
    count = 0
    for word in words:
        try:
            float(word)
        except ValueError:
            break
        count += 1
    return tuple(float(w) for w in words[:count]), " ".join(words[count:])


def _numeric_table(rows: list[str], where: str) -> NDArray[np.float64]:
    """Parse whitespace-separated rows of equal width into a float array."""
    if not rows:
        raise FormatError(f"{where}: section is empty")
    widths = {len(row.split()) for row in rows}
    if len(widths) != 1:
        raise FormatError(
            f"{where}: rows have differing column counts {sorted(widths)}"
        )
    try:
        flat = np.array(" ".join(rows).split(), dtype=np.float64)
    except ValueError as exc:  # D-099: name the file, not only the token
        raise FormatError(f"{where}: a row is not numeric ({exc})") from exc
    return flat.reshape(len(rows), widths.pop())


def _read_text(path: str | Path) -> str:
    """Return a text file's contents; bytes that are not UTF-8 name the file (D-102)."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise FormatError(f"{path}: the file is not UTF-8 text ({exc})") from exc


def _readline(handle: IO[str], where: str) -> str:
    """Return the next line of a dump; bytes that are not UTF-8 name the frame.

    The decoder reads ahead, so the bad bytes may lie in a later frame.
    """
    try:
        return handle.readline()
    except UnicodeDecodeError as exc:
        raise FormatError(f"{where}: the file is not UTF-8 text ({exc})") from exc


def _first_atoms_columns(path: str | Path) -> list[str]:
    """Return the column names of a dump's first ``ITEM: ATOMS`` line."""
    with open(path, encoding="utf-8") as handle:
        for _ in range(np.iinfo(np.int64).max):
            line = _readline(handle, str(path))
            if not line:
                break
            if line.startswith("ITEM: ATOMS"):
                return line.split()[2:]
    raise FormatError(f"{path}: no ITEM: ATOMS line")


def _finite_positions(
    positions: NDArray[np.float64], where: str
) -> NDArray[np.float64]:
    """Return the positions, or name the first row that is not finite."""
    bad = ~np.all(np.isfinite(positions), axis=1)
    if np.any(bad):
        k = int(np.flatnonzero(bad)[0])
        raise FormatError(
            f"{where}: the position of atom {k + 1} is not finite: "
            f"{positions[k].tolist()}"
        )
    return positions


def _integers(
    values: NDArray[np.float64], what: str, where: str, dtype: type[IntegerT]
) -> NDArray[IntegerT]:
    """Return values cast to ``dtype``; each must be an integer in its range.

    Rows are named by their position (for id-sorted atoms, the atom id).
    """
    info = np.iinfo(dtype)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(values) & (values == np.rint(values))
        ok &= (values >= info.min) & (values <= info.max)
    if not np.all(ok):
        index = tuple(int(k) for k in np.argwhere(~ok)[0])
        raise FormatError(
            f"{where}: {what} {float(values[index])!r} in row {index[0] + 1} is "
            f"not an integer of {np.dtype(dtype).name}"
        )
    return values.astype(dtype)


def _atom_columns(
    table: NDArray[np.float64], style: str, where: str
) -> tuple[NDArray[np.float64], NDArray[np.int32] | None]:
    """Return the positions and image flags (None if absent) of id-sorted Atoms rows.

    A style has its fixed columns, then x y z, then optionally ix iy iz;
    any other width is refused (D-102).
    """
    first = ATOM_STYLE_COLUMNS[style]
    if table.shape[1] not in (first + 3, first + 6):
        raise FormatError(
            f"{where}: atom style {style!r} needs {first + 3} or {first + 6} "
            f"columns, got {table.shape[1]}"
        )
    positions = _finite_positions(table[:, first : first + 3], where)
    if table.shape[1] == first + 3:
        return positions, None
    flags = table[:, first + 3 : first + 6]
    return positions, _integers(flags, "image flag", where, np.int32)


def _header_int(line: str, what: str, where: str) -> int:
    """Return the non-negative integer on a dump header line (D-072).

    Only ASCII digits, as LAMMPS writes them: ``int`` alone would also take
    ``1_000``, a sign or other Unicode digits.
    """
    token = line.strip()
    if not (token.isascii() and token.isdigit()):
        raise FormatError(f"{where}: {what} is not an integer: {token!r}")
    return int(token)


def _header_bounds(lines: list[str], where: str) -> NDArray[np.float64]:
    """Return the (3, 2) box bounds of a dump header, or name the frame (D-072)."""
    try:
        return np.array([line.split() for line in lines], dtype=np.float64)
    except ValueError as exc:
        text = " | ".join(line.strip() for line in lines)
        raise FormatError(f"{where}: box bounds are not numeric: {text!r}") from exc


def _data_bounds(
    header: dict[str, tuple[float, ...]], path: str | Path
) -> NDArray[np.float64]:
    """Return the (3, 2) bounds of a data file's header (D-101)."""
    bounds = np.empty((3, 2))
    for axis, a in enumerate("xyz"):
        values = header.get(f"{a}lo {a}hi")
        if values is None or len(values) != 2:
            raise FormatError(
                f"{path}: need a line of two numbers then '{a}lo {a}hi', got {values}"
            )
        bounds[axis] = values
    return bounds


def _bounds_box(bounds: NDArray[np.float64], where: str) -> Box:
    """Return the box of (3, 2) bounds: finite, with hi > lo in every axis (D-100)."""
    lo, hi = bounds[:, 0], bounds[:, 1]
    with np.errstate(over="ignore", invalid="ignore"):  # checked just below
        lengths = hi - lo
    if not (np.all(np.isfinite(bounds)) and np.all(np.isfinite(lengths))) or np.any(
        lengths <= 0.0
    ):
        raise FormatError(
            f"{where}: box bounds must be finite with hi > lo, got lo "
            f"{lo.tolist()} and hi {hi.tolist()}"
        )
    return Box(lo=lo, lengths=lengths)


def _id_order(ids: NDArray[np.float64], where: str) -> NDArray[np.int64]:
    """Return the permutation sorting atoms by id; ids must be exactly 1..n."""
    order = np.argsort(ids, kind="stable")
    if not np.array_equal(ids[order], np.arange(1, ids.size + 1)):
        raise FormatError(f"{where}: atom ids must be exactly 1..n")
    return order.astype(np.int64)


def _index_rows(rows: list[str], width: int, where: str) -> NDArray[np.int64]:
    """Return zero-based atom-index rows (dropping the id and type columns)."""
    if not rows:
        return np.empty((0, width), dtype=np.int64)
    table = _numeric_table(rows, where)
    if table.shape[1] != width + 2:
        raise FormatError(f"{where}: expected {width + 2} columns")
    return _integers(table[:, 2:], "atom", where, np.int64) - 1


def _first_appearance_labels(labels: NDArray[np.int64]) -> NDArray[np.int64]:
    """Relabel values 0, 1, ... in order of first appearance."""
    _, first = np.unique(labels, return_index=True)
    rank = np.empty(first.size, dtype=np.int64)
    rank[np.argsort(first)] = np.arange(first.size)
    relabelled: NDArray[np.int64] = rank[labels]
    return relabelled


def _position_kind(columns: list[str], where: str) -> str:
    """Return which coordinate set a dump carries (exactly one is required)."""
    kinds = [
        k for k, (cols, _, _) in POSITION_COLUMNS.items() if set(cols) <= set(columns)
    ]
    if len(kinds) != 1 or "id" not in columns:
        raise FormatError(f"{where}: need an id column and exactly one coordinate set")
    return kinds[0]


def _read_dump_table(
    handle: IO[str], n_atoms: int, where: str
) -> tuple[int, Box, NDArray[np.float64], list[str]] | None:
    """Read one dump frame as (step, box, id-sorted table, columns); None at EOF."""
    first = _readline(handle, where)
    if not first:
        return None
    lines = [first] + [_readline(handle, where) for _ in range(8)]
    if lines[0].strip() != "ITEM: TIMESTEP" or not lines[8].startswith("ITEM: ATOMS"):
        raise FormatError(f"{where}: malformed frame header")
    if len(lines[4].split()) > 6 or len(lines[5].split()) != 2:
        raise FormatError(f"{where}: triclinic boxes are not supported")
    step = _header_int(lines[1], "the timestep", where)
    n = _header_int(lines[3], "the atom count", where)
    if n != n_atoms:
        raise FormatError(f"{where}: {n} atoms but the topology has {n_atoms}")
    rows = [_readline(handle, where) for _ in range(n)]
    if not rows[-1].strip():
        raise FormatError(f"{where}: truncated frame")
    box = _bounds_box(_header_bounds(lines[5:8], where), where)
    columns = lines[8].split()[2:]
    if "id" not in columns:  # D-100
        raise FormatError(f"{where}: no id column in {lines[8].strip()!r}")
    table = _numeric_table([row.strip() for row in rows], where)
    if table.shape[1] != len(columns):
        raise FormatError(
            f"{where}: {len(columns)} column names but rows of {table.shape[1]} numbers"
        )
    table = table[_id_order(table[:, columns.index("id")], where)]
    return step, box, table, columns


def _read_dump_frame(
    handle: IO[str], topology: ChainTopology, dt: float, where: str
) -> ChainConfiguration | None:
    """Read one dump frame; return None at a clean end of file."""
    block = _read_dump_table(handle, topology.n_beads, where)
    if block is None:
        return None
    step, box, table, columns = block
    positions, images = _frame_coordinates(table, columns, box, topology, where)
    velocities = (
        table[:, [columns.index(c) for c in VELOCITY_COLUMNS]]
        if all(c in columns for c in VELOCITY_COLUMNS)
        else None
    )
    return ChainConfiguration(
        box, positions, images, topology, step, step * dt, velocities
    )


def _frame_coordinates(
    table: NDArray[np.float64],
    columns: list[str],
    box: Box,
    topology: ChainTopology,
    where: str,
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Return stored positions and image flags for one sorted dump frame."""
    kind = _position_kind(columns, where)
    names, scaled, unwrapped = POSITION_COLUMNS[kind]
    raw = _finite_positions(table[:, [columns.index(c) for c in names]], where)
    positions = box.to_cartesian(raw) if scaled else raw
    if unwrapped:
        wrapped = box.wrap(positions)
        shift = np.rint((positions - wrapped) / box.lengths)
        return wrapped, _integers(shift, "implied image flag", where, np.int32)
    if all(c in columns for c in IMAGE_COLUMNS):
        flags = table[:, [columns.index(c) for c in IMAGE_COLUMNS]]
        return positions, _integers(flags, "image flag", where, np.int32)
    return positions, topology.make_whole(positions, box)


def _thermo_blocks(lines: list[str]) -> list[tuple[list[str], list[list[float]]]]:
    """Return every (header, rows) thermo block of a log file."""
    blocks: list[tuple[list[str], list[list[float]]]] = []
    current: tuple[list[str], list[list[float]]] | None = None
    for line in lines:
        words = line.split()
        if words[:1] == ["Step"]:
            current = (words, [])
            blocks.append(current)
        elif line.startswith("Loop time"):
            current = None
        elif current is not None and len(words) == len(current[0]):
            try:
                current[1].append([float(w) for w in words])
            except ValueError:
                continue
    return blocks


def _dt_from_thermo(thermo: dict[str, NDArray[Any]] | None) -> float:
    """Return ``time / step`` from a thermo block with a Time column."""
    if thermo is None or "time" not in thermo:
        raise FormatError("dt is required when no log with a Time column is given")
    steps = thermo["step"]
    nonzero = np.flatnonzero(steps != 0)
    if nonzero.size == 0:
        raise FormatError("cannot infer dt: every thermo row is at step 0")
    k = int(nonzero[0])
    return float(thermo["time"][k] / float(steps[k]))
