"""
All-atom trajectories mapped to monomer beads.

Reads DCD + PDB (OpenMM / GAMERS output) and LAMMPS ``full`` data + dump
files, maps every repeat unit of every chain to one bead at the mass-weighted
centre of its selected atoms, and writes an ordinary ``polyequil-1`` HDF5 file
in ``real`` units (angstrom, fs; ``conventions.UNIT_SYSTEMS``) that every
observable and ``TrajectoryEnsemble`` read unchanged.

The repeat unit is a SMILES with two ``*`` attachment points (BigSMILES
``[$]``). Atom-map numbers choose the bead atoms: ``*[CH2:1][CH:1](*)c1ccccc1``
puts the polystyrene backbone carbons and their hydrogens in the bead and
leaves the ring out; with no map numbers the whole repeat unit is the bead.
End groups are SMILES with one ``*`` (``[H]*`` for hydrogen-terminated
chains); they are identified, recorded in the file, and excluded from beads.
Atoms in neither raise. Matching needs RDKit, the optional extra
``polyequil[atomistic]``; the readers do not.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import json
import struct
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil._arrays import frozen_array
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import IMAGES_FROM_BONDS, IMAGES_FROM_DUMP
from polyequil.errors import FormatError, ValidationError
from polyequil.io._monomers import match_molecules
from polyequil.io.hdf5 import TrajectoryWriter
from polyequil.io.lammps import (
    ATOM_STYLE_COLUMNS,
    IMAGE_COLUMNS,
    POSITION_COLUMNS,
    _atom_columns,
    _bounds_box,
    _data_bounds,
    _data_sections,
    _dt_from_thermo,
    _finite_positions,
    _first_atoms_columns,
    _id_order,
    _index_rows,
    _integers,
    _numeric_table,
    _position_kind,
    _read_dump_table,
    _read_text,
    read_log,
)
from polyequil.topology import ChainTopology, linear_chains

# ============================================================
# CONSTANTS
# ============================================================

ATOMISTIC_UNITS: str = "real"
AKMA_TIME_FS: float = 48.88821  # CHARMM/DCD time unit, in fs
# IUPAC abridged standard atomic weights (g/mol) of the supported elements
ELEMENT_MASSES: dict[str, float] = {
    "H": 1.008,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "Si": 28.085,
    "P": 30.974,
    "S": 32.06,
    "Cl": 35.45,
    "Br": 79.904,
    "I": 126.90,
}
MASS_TOLERANCE: float = 0.01  # g/mol, for elements inferred from LAMMPS masses
DCD_ANGLE_TOLERANCE: float = 1e-6

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True, eq=False)
class AtomisticTopology:
    """Elements, masses (g/mol), and bonds (zero-based, i < j) of an all-atom system."""

    elements: tuple[str, ...]
    masses: FloatArray
    bonds: IntArray

    def __post_init__(self) -> None:
        elements = tuple(str(e) for e in self.elements)
        n = len(elements)
        if n == 0 or not all(elements):
            raise ValidationError("an atomistic topology needs one element per atom")
        masses = frozen_array(self.masses, name="masses", dtype=np.float64, shape=(n,))
        if not np.all(masses > 0):
            raise ValidationError("atom masses must be positive")
        bonds = np.sort(np.asarray(self.bonds, dtype=np.int64).reshape(-1, 2), axis=1)
        bonds = np.unique(bonds, axis=0)
        if bonds.size and (np.min(bonds) < 0 or np.max(bonds) >= n):
            raise ValidationError(f"bond index out of range for {n} atoms")
        if np.any(bonds[:, 0] == bonds[:, 1]):
            raise ValidationError("an atom cannot bond to itself")
        object.__setattr__(self, "elements", elements)
        object.__setattr__(self, "masses", masses)
        object.__setattr__(
            self,
            "bonds",
            frozen_array(bonds, name="bonds", dtype=np.int64, shape=(None, 2)),
        )

    @property
    def n_atoms(self) -> int:
        """Return the number of atoms."""
        return len(self.elements)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AtomisticTopology):
            return NotImplemented
        return (
            self.elements == other.elements
            and np.array_equal(self.masses, other.masses)
            and np.array_equal(self.bonds, other.bonds)
        )

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild through the constructor so arrays come back read-only."""
        return (type(self), (self.elements, self.masses, self.bonds))


@dataclass(frozen=True, slots=True)
class MonomerMapping:
    """A repeat-unit SMILES (two ``*``, optional atom-map numbers) and end groups.

    Tells :func:`map_monomers`, :func:`convert_dcd` and
    :func:`convert_lammps_atomistic` how to cut an all-atom chain into one bead
    per monomer. Constructing one needs no RDKit; the SMILES are parsed when
    a mapping is applied.

    Parameters
    ----------
    repeat_unit : str
        SMILES of one monomer with exactly two ``*`` attachment points.
        Atom-map numbers on heavy atoms (``[CH2:1]``) pick the atoms whose
        mass-weighted centre is the bead, hydrogens following their heavy
        atom; without them the whole monomer is the bead.
    end_groups : tuple[str, ...]
        SMILES of the chain-end groups, each with exactly one ``*``; their
        atoms are recorded and left out of the beads.

    Raises
    ------
    ValidationError
        If ``repeat_unit`` is not a string with two ``*``, or an end group
        is not a string with one ``*``.

    Examples
    --------
    Polystyrene mapped to its backbone (CH2 and CH; the phenyl ring left
    out), with hydrogen end caps:

    >>> from polyequil.io.atomistic import MonomerMapping
    >>> backbone = MonomerMapping("*[CH2:1][CH:1](*)c1ccccc1", end_groups=("[H]*",))
    >>> backbone.end_groups
    ('[H]*',)
    >>> from polyequil.errors import ValidationError
    >>> try:
    ...     MonomerMapping("*CC", end_groups=())
    ... except ValidationError as error:
    ...     print(error)
    repeat_unit must be a SMILES with two '*', got '*CC'
    """

    repeat_unit: str
    end_groups: tuple[str, ...]

    def __post_init__(self) -> None:
        end_groups = tuple(self.end_groups)
        if not isinstance(self.repeat_unit, str) or self.repeat_unit.count("*") != 2:
            raise ValidationError(
                f"repeat_unit must be a SMILES with two '*', got {self.repeat_unit!r}"
            )
        for smiles in end_groups:
            if not isinstance(smiles, str) or smiles.count("*") != 1:
                raise ValidationError(
                    f"an end group must be a SMILES with one '*', got {smiles!r}"
                )
        object.__setattr__(self, "end_groups", end_groups)


@dataclass(frozen=True, slots=True, eq=False)
class BeadMap:
    """Which atoms make up each bead, with mass weights and the bead topology.

    ``atoms[offsets[b]:offsets[b + 1]]`` are the atoms of bead ``b`` and
    ``weights`` their masses divided by the bead mass. ``end_groups`` lists
    ``(smiles, atom indices)`` of every end group found (excluded from beads).
    """

    mapping: MonomerMapping
    atom_topology: AtomisticTopology
    topology: ChainTopology
    atoms: IntArray
    offsets: IntArray
    weights: FloatArray
    end_groups: tuple[tuple[str, tuple[int, ...]], ...]
    whole_order: tuple[tuple[IntArray, IntArray], ...]

    def centres(self, positions: ArrayLike, box: Box | None = None) -> FloatArray:
        """Return bead centres, shape (n_beads, 3), from atom positions (n_atoms, 3).

        With a ``box``, each molecule is first made whole along its bonds by
        the minimum image (valid while every bond is shorter than L/2);
        without one, ``positions`` must already be unwrapped.
        """
        shape = (self.atom_topology.n_atoms, 3)
        x = np.array(
            frozen_array(
                positions, name="positions", dtype=np.float64, shape=shape, finite=True
            )
        )
        if box is not None:
            for child, parent in self.whole_order:
                x[child] = x[parent] + box.minimum_image(x[child] - x[parent])
        weighted = x[self.atoms] * self.weights[:, None]
        centres: FloatArray = np.add.reduceat(weighted, self.offsets[:-1], axis=0)
        return centres


# ============================================================
# PUBLIC API
# ============================================================


def map_monomers(topology: AtomisticTopology, mapping: MonomerMapping) -> BeadMap:
    """Map every repeat unit of every chain to one bead (needs RDKit).

    Parameters
    ----------
    topology : AtomisticTopology
        Elements, masses, and bonds of the whole system.
    mapping : MonomerMapping
        Repeat-unit and end-group SMILES.

    Returns
    -------
    BeadMap
        One bead per repeat unit, chains ordered by their lowest atom index
        and beads along each chain from the end holding the lower atom index.

    Raises
    ------
    ImportError
        If RDKit is not installed (``pip install polyequil[atomistic]``).
    ValidationError
        If a SMILES does not parse or has the wrong number of ``*``; if an atom
        belongs to no repeat unit or declared end group; if a molecule has no
        tiling, or more than one, by them; if monomers are branched or cyclic;
        or if atom-map numbers break a symmetry of the repeat unit or name
        more than one bead.

    Examples
    --------
    An H-terminated polystyrene trimer, written atom by atom, mapped to its
    backbone (CH2 and CH with their hydrogens; the phenyl ring left out):

    >>> import numpy as np
    >>> from polyequil.io.atomistic import (
    ...     AtomisticTopology, ELEMENT_MASSES, MonomerMapping, map_monomers)
    >>> from rdkit import Chem
    >>> mol = Chem.AddHs(Chem.MolFromSmiles("CC(c1ccccc1)" * 3))
    >>> elements = tuple(a.GetSymbol() for a in mol.GetAtoms())
    >>> bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    >>> masses = [ELEMENT_MASSES[e] for e in elements]
    >>> topology = AtomisticTopology(elements, np.array(masses), np.array(bonds))
    >>> backbone = MonomerMapping("*[CH2:1][CH:1](*)c1ccccc1", ("[H]*",))
    >>> beads = map_monomers(topology, backbone)
    >>> beads.topology.chain_lengths.tolist(), np.diff(beads.offsets).tolist()
    ([3], [5, 5, 5])
    >>> [smiles for smiles, _ in beads.end_groups]
    ['[H]*', '[H]*']
    """
    if not isinstance(topology, AtomisticTopology) or not isinstance(
        mapping, MonomerMapping
    ):
        raise ValidationError("need an AtomisticTopology and a MonomerMapping")
    molecules = match_molecules(
        topology.elements, topology.bonds, mapping.repeat_unit, mapping.end_groups
    )
    beads = [bead for molecule in molecules for bead in molecule.beads]
    atoms = np.concatenate(beads)
    offsets = np.concatenate([[0], np.cumsum([b.size for b in beads])]).astype(np.int64)
    masses = topology.masses[atoms]
    bead_mass = np.add.reduceat(masses, offsets[:-1])
    weights = masses / np.repeat(bead_mass, np.diff(offsets))
    ends = tuple(end for molecule in molecules for end in molecule.end_groups)
    return BeadMap(
        mapping=mapping,
        atom_topology=topology,
        topology=linear_chains([len(m.beads) for m in molecules]),
        atoms=atoms.astype(np.int64),
        offsets=offsets,
        weights=weights,
        end_groups=ends,
        whole_order=_whole_order(topology.n_atoms, topology.bonds),
    )


def convert_dcd(
    pdb: str | Path,
    dcd: str | Path,
    out: str | Path,
    mapping: MonomerMapping,
    *,
    steps: Sequence[int] | None = None,
    times: Sequence[float] | None = None,
    attrs: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Convert a DCD trajectory + PDB topology into a ``real``-units bead HDF5 file.

    Parameters
    ----------
    pdb : str | Path
        PDB with an element column and ``CONECT`` bonds (first model only).
    dcd : str | Path
        CHARMM-format DCD (as OpenMM writes it) with an orthorhombic box per frame.
    out : str | Path
        HDF5 file to write.
    mapping : MonomerMapping
        Repeat-unit and end-group SMILES.
    steps, times : Sequence | None
        Per-frame timesteps and times (fs), for frames that are not evenly
        spaced; default to the DCD header (``ISTART + k * NSAVC``, ``DELTA``).
    attrs : Mapping[str, Any] | None
        Extra root attributes.
    overwrite : bool
        Replace an existing ``out``.

    Returns
    -------
    Path
        ``out``. Image flags are rebuilt per frame from bonds
        (``images_source`` ``reconstructed_from_bonds``).

    Raises
    ------
    FormatError
        If the PDB lacks elements, bonds, or a supported element, or the DCD is
        not CHARMM format, is truncated, has fixed atoms, a non-orthorhombic or
        missing box, or an atom count different from the PDB.
    ValidationError
        From :func:`map_monomers`, or if ``steps``/``times`` do not have one
        increasing (finite) value per frame.
    ImportError
        If RDKit is not installed.

    Examples
    --------
    One frame of butane, H-(CH2CH2)2-H, as a PDB (from RDKit) and a DCD laid
    out as OpenMM writes it (20 angstrom box, 1 fs timestep):

    >>> import struct, tempfile
    >>> from pathlib import Path
    >>> from rdkit import Chem
    >>> from rdkit.Chem import AllChem
    >>> from polyequil.io.atomistic import MonomerMapping, convert_dcd
    >>> from polyequil.trajectory import Trajectory
    >>> mol = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    >>> _ = AllChem.EmbedMolecule(mol, randomSeed=7)
    >>> xyz = mol.GetConformer().GetPositions() + 10.0
    >>> n = mol.GetNumAtoms()
    >>> dt = 0.001 / 0.04888821  # 1 fs in AKMA time units
    >>> head = struct.pack("<i4s9if", 84, b"CORD", 1, 0, 1, *[0] * 6, dt)
    >>> head += struct.pack("<13i", 1, *[0] * 8, 24, 84, 164, 2)
    >>> head += bytes(160) + struct.pack("<4i", 164, 4, n, 4)
    >>> cell = struct.pack("<i6di", 48, 20.0, 0.0, 20.0, 0.0, 0.0, 20.0, 48)
    >>> mark = struct.pack("<i", 4 * n)
    >>> xyz32 = [xyz[:, k].astype("<f4").tobytes() for k in range(3)]
    >>> frame = cell + b"".join(mark + block + mark for block in xyz32)
    >>> folder = tempfile.TemporaryDirectory()
    >>> pdb, dcd = Path(folder.name) / "b.pdb", Path(folder.name) / "b.dcd"
    >>> _ = pdb.write_text(Chem.MolToPDBBlock(mol))
    >>> _ = dcd.write_bytes(head + frame)
    >>> butane = MonomerMapping("*CC*", ("[H]*",))
    >>> trajectory = Trajectory(convert_dcd(pdb, dcd, dcd.with_suffix(".h5"), butane))
    >>> trajectory.header.units, trajectory.topology.chain_lengths.tolist()
    ('real', [2])
    >>> folder.cleanup()
    """
    topology, _ = read_pdb(pdb)
    header = _read_dcd_header(dcd)
    if header.n_atoms != topology.n_atoms:
        raise FormatError(
            f"{dcd}: {header.n_atoms} atoms but {pdb} has {topology.n_atoms}"
        )
    frame_steps, frame_times = _frame_clock(header, steps, times)
    beads = map_monomers(topology, mapping)
    record = {**_mapping_record(beads), "source_pdb": str(pdb), "source_dcd": str(dcd)}
    record["dt"] = header.timestep_fs
    with TrajectoryWriter(
        out,
        beads.topology,
        {**dict(attrs or {}), **record},
        images_source=IMAGES_FROM_BONDS,
        units=ATOMISTIC_UNITS,
        overwrite=overwrite,
    ) as writer:
        for k, (positions, lengths) in enumerate(_iter_dcd(dcd)):
            box = Box(lo=np.zeros(3), lengths=lengths)
            centres = beads.centres(positions, box)
            writer.append(
                _bead_frame(beads, centres, box, frame_steps[k], frame_times[k])
            )
    return Path(out)


def convert_lammps_atomistic(
    data: str | Path,
    dump: str | Path,
    out: str | Path,
    mapping: MonomerMapping,
    *,
    log: str | Path | None = None,
    dt: float | None = None,
    units: str | None = None,
    attrs: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    r"""Convert a LAMMPS ``full`` data file + dump into a ``real``-units bead HDF5 file.

    Parameters
    ----------
    data, dump : str | Path
        Data file (``Masses``, ``Atoms``, ``Bonds``) and ``dump custom`` file.
    out : str | Path
        HDF5 file to write.
    mapping : MonomerMapping
        Repeat-unit and end-group SMILES.
    log : str | Path | None
        LAMMPS log: supplies the ``units`` command and, from its thermo
        block, ``dt`` when not given.
    dt : float | None
        Timestep in fs.
    units : str | None
        The LAMMPS ``units`` of the run, needed when there is no log; only
        ``real`` is supported.
    attrs : Mapping[str, Any] | None
        Extra root attributes.
    overwrite : bool
        Replace an existing ``out``.

    Returns
    -------
    Path
        ``out``. Image flags come from the dump when it has them or unwrapped
        coordinates (continuous across frames), else are rebuilt from bonds.

    Raises
    ------
    FormatError
        If the units are not ``real`` or unknown, a mass matches no supported
        element, the files are malformed, or ``dt`` cannot be determined.
    ValidationError
        From :func:`map_monomers`.
    ImportError
        If RDKit is not installed.

    Examples
    --------
    Butane, H-(CH2CH2)2-H, as a data file and a two-frame dump without image
    flags (so molecules are made whole along their bonds):

    >>> import tempfile
    >>> from pathlib import Path
    >>> from rdkit import Chem
    >>> from rdkit.Chem import AllChem
    >>> import json
    >>> from polyequil.io.atomistic import MonomerMapping, convert_lammps_atomistic
    >>> from polyequil.trajectory import Trajectory
    >>> mol = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    >>> _ = AllChem.EmbedMolecule(mol, randomSeed=7)
    >>> xyz = mol.GetConformer().GetPositions() + 10.0
    >>> kind = {"C": 1, "H": 2}
    >>> atoms = [
    ...     f"{i + 1} 1 {kind[a.GetSymbol()]} 0.0 {x:.4f} {y:.4f} {z:.4f}"
    ...     for i, (a, (x, y, z)) in enumerate(zip(mol.GetAtoms(), xyz))
    ... ]
    >>> bonds = [
    ...     f"{k + 1} 1 {b.GetBeginAtomIdx() + 1} {b.GetEndAtomIdx() + 1}"
    ...     for k, b in enumerate(mol.GetBonds())
    ... ]
    >>> header = [f"{len(atoms)} atoms", f"{len(bonds)} bonds", "2 atom types",
    ...           "1 bond types", "0 20 xlo xhi", "0 20 ylo yhi", "0 20 zlo zhi"]
    >>> data = ["butane", "", *header, "", "Masses", "", "1 12.011", "2 1.008",
    ...         "", "Atoms # full", "", *atoms, "", "Bonds", "", *bonds]
    >>> rows = [f"{i + 1} {x:.4f} {y:.4f} {z:.4f}" for i, (x, y, z) in enumerate(xyz)]
    >>> def frame(step):
    ...     items = ["ITEM: TIMESTEP", str(step), "ITEM: NUMBER OF ATOMS",
    ...              str(len(rows)), "ITEM: BOX BOUNDS pp pp pp", "0 20", "0 20",
    ...              "0 20", "ITEM: ATOMS id x y z", *rows]
    ...     return "\n".join(items) + "\n"
    >>> folder = tempfile.TemporaryDirectory()
    >>> paths = [Path(folder.name) / name for name in ("b.data", "b.dump", "b.h5")]
    >>> _ = paths[0].write_text("\n".join(data) + "\n")
    >>> _ = paths[1].write_text(frame(0) + frame(100))
    >>> butane = MonomerMapping("*CC*", ("[H]*",))
    >>> out = convert_lammps_atomistic(*paths, butane, dt=1.0, units="real")
    >>> trajectory = Trajectory(out)
    >>> counts = json.loads(trajectory.attrs["mapping_end_group_counts"])
    >>> trajectory.times.tolist(), counts
    ([0.0, 100.0], {'[H]*': 2})
    >>> folder.cleanup()
    """
    run_units = units if log is None else _log_units(log)
    if run_units != ATOMISTIC_UNITS:
        raise FormatError(
            f"LAMMPS units must be {ATOMISTIC_UNITS!r} (from the log or `units`), "
            f"got {run_units!r}"
        )
    topology, _, _, _ = _read_lammps_atoms(data)
    thermo = read_log(log) if log is not None else None
    if dt is None:
        dt = _dt_from_thermo(thermo)
    beads = map_monomers(topology, mapping)
    record = {
        **_mapping_record(beads),
        "source_data": str(data),
        "source_dump": str(dump),
    }
    record["dt"] = dt
    source = _dump_images_source(dump)
    with TrajectoryWriter(
        out,
        beads.topology,
        {**dict(attrs or {}), **record},
        images_source=source,
        units=ATOMISTIC_UNITS,
        overwrite=overwrite,
    ) as writer:
        for step, box, positions, unwrapped in _iter_atom_dump(dump, topology.n_atoms):
            centres = beads.centres(positions, None if unwrapped else box)
            writer.append(_bead_frame(beads, centres, box, step, step * dt))
        if thermo is not None:
            writer.write_thermo(thermo)
    return Path(out)


# ============================================================
# READERS
# ============================================================


@dataclass(frozen=True, slots=True)
class _DcdHeader:
    """What a CHARMM-format DCD header says about its frames (lengths in bytes)."""

    n_atoms: int
    n_frames: int
    first_step: int
    step_interval: int
    timestep_fs: float
    endian: str
    header_bytes: int
    frame_bytes: int


def read_pdb(path: str | Path) -> tuple[AtomisticTopology, FloatArray]:
    r"""Return the topology and positions (angstrom) of a PDB's first model.

    Raises
    ------
    FormatError
        If an atom has no element or an unsupported one, there are no
        ``CONECT`` bonds, or a bond names an unknown atom serial.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> from polyequil.io.atomistic import read_pdb
    >>> lines = [
    ...     "HETATM    1  C1  MOL A   1       0.000   0.000   0.000"
    ...     "  1.00  0.00           C",
    ...     "HETATM    2  O1  MOL A   1       1.430   0.000   0.000"
    ...     "  1.00  0.00           O",
    ...     "CONECT    1    2",
    ...     "CONECT    2    1",
    ...     "END",
    ... ]
    >>> folder = tempfile.TemporaryDirectory()
    >>> path = Path(folder.name) / "co.pdb"
    >>> _ = path.write_text("\n".join(lines) + "\n")
    >>> topology, positions = read_pdb(path)
    >>> topology.elements, topology.bonds.tolist(), positions[1].tolist()
    (('C', 'O'), [[0, 1]], [1.43, 0.0, 0.0])
    >>> folder.cleanup()
    """
    serials: list[int] = []
    elements: list[str] = []
    rows: list[list[float]] = []
    links: list[tuple[int, int]] = []
    for line in Path(path).read_text().splitlines():
        record = line[:6].strip()
        if record in ("ATOM", "HETATM"):
            serials.append(_pdb_int(line[6:11], path))
            elements.append(_pdb_element(line, path))
            rows.append([float(line[c : c + 8]) for c in (30, 38, 46)])
        elif record == "CONECT":
            numbers = [
                _pdb_int(line[c : c + 5], path) for c in range(6, len(line.rstrip()), 5)
            ]
            links += [(numbers[0], other) for other in numbers[1:]]
        elif record in ("ENDMDL", "END") and serials:
            break
    index = {serial: k for k, serial in enumerate(serials)}
    if not links:
        raise FormatError(f"{path}: no CONECT bonds; the mapping needs the bond graph")
    if any(i not in index or j not in index for i, j in links):
        raise FormatError(f"{path}: a CONECT record names an unknown atom serial")
    bonds = np.array([(index[i], index[j]) for i, j in links], dtype=np.int64)
    masses = np.array([ELEMENT_MASSES[e] for e in elements])
    return AtomisticTopology(tuple(elements), masses, bonds), np.array(rows)


def _read_dcd_header(path: str | Path) -> _DcdHeader:
    """Read and check a CHARMM-format DCD header (FormatError if unsupported)."""
    raw = Path(path).read_bytes()[:1024]
    endian = "<" if struct.unpack("<i", raw[:4])[0] == 84 else ">"
    if struct.unpack(f"{endian}i", raw[:4])[0] != 84 or raw[4:8] != b"CORD":
        raise FormatError(f"{path}: not a DCD file (no 84-byte CORD record)")
    icntrl = struct.unpack(f"{endian}9if10i", raw[8:88])
    n_set, first, interval, fixed, delta = (
        icntrl[0],
        icntrl[1],
        icntrl[2],
        icntrl[8],
        icntrl[9],
    )
    has_box, four_d, version = icntrl[10], icntrl[11], icntrl[19]
    if version == 0 or fixed or four_d:
        raise FormatError(f"{path}: only CHARMM-format DCD without fixed atoms is read")
    if not has_box:
        raise FormatError(f"{path}: DCD has no unit cell; a periodic box is required")
    title = struct.unpack(f"{endian}i", raw[92:96])[0]
    n_atoms = struct.unpack(f"{endian}i", raw[96 + title + 8 : 100 + title + 8])[0]
    header_bytes = 96 + title + 4 + 12
    frame_bytes = 56 + 3 * (8 + 4 * n_atoms)
    body = Path(path).stat().st_size - header_bytes
    if body % frame_bytes or (n_set and n_set != body // frame_bytes):
        raise FormatError(f"{path}: truncated DCD ({body} bytes of frames)")
    timestep = float(delta) * AKMA_TIME_FS
    return _DcdHeader(
        n_atoms,
        body // frame_bytes,
        first,
        interval,
        timestep,
        endian,
        header_bytes,
        frame_bytes,
    )


def _iter_dcd(path: str | Path) -> Iterator[tuple[FloatArray, FloatArray]]:
    """Yield (positions (n, 3), box lengths (3,)) per DCD frame, in angstrom."""
    header = _read_dcd_header(path)
    n, e = header.n_atoms, header.endian
    with open(path, "rb") as handle:
        handle.seek(header.header_bytes)
        for _ in range(header.n_frames):
            raw = handle.read(header.frame_bytes)
            cell = struct.unpack(f"{e}i6di", raw[:56])
            if cell[0] != 48 or cell[7] != 48:
                raise FormatError(f"{path}: corrupt unit-cell record")
            _check_orthorhombic(cell[2], cell[4], cell[5], path)
            blocks = np.frombuffer(raw[56:], dtype=f"{e}i4").reshape(3, n + 2)
            if not np.all(blocks[:, [0, -1]] == 4 * n):
                raise FormatError(f"{path}: corrupt coordinate record")
            xyz = blocks[:, 1:-1].copy().view(f"{e}f4").astype(np.float64)
            yield xyz.T.copy(), np.array([cell[1], cell[3], cell[6]], dtype=np.float64)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _bead_frame(
    beads: BeadMap, centres: FloatArray, box: Box, step: int, time: float
) -> ChainConfiguration:
    """Return bead centres as a stored-wrapped frame with image flags."""
    images = box.image_flags(centres).astype(np.int32)
    wrapped = centres - images * box.lengths
    return ChainConfiguration(
        box,
        wrapped,
        images,
        beads.topology,
        int(step),
        float(time),
        units=ATOMISTIC_UNITS,
    )


def _mapping_record(beads: BeadMap) -> dict[str, Any]:
    """Return the root attributes recording how atoms became beads (JSON values)."""
    counts: dict[str, int] = {}
    for smiles, _ in beads.end_groups:
        counts[smiles] = counts.get(smiles, 0) + 1
    return {
        "mapping_repeat_unit": beads.mapping.repeat_unit,
        "mapping_end_groups": json.dumps(list(beads.mapping.end_groups)),
        "mapping_weights": "atomic mass (bead = mass-weighted centre)",
        "mapping_end_group_counts": json.dumps(dict(sorted(counts.items()))),
        "n_atoms": beads.atom_topology.n_atoms,
    }


def _whole_order(
    n_atoms: int, bonds: IntArray
) -> tuple[tuple[IntArray, IntArray], ...]:
    """Return (children, parents) per BFS depth of each molecule's spanning tree."""
    neighbours: list[list[int]] = [[] for _ in range(n_atoms)]
    for i, j in bonds.tolist():
        neighbours[i].append(j)
        neighbours[j].append(i)
    parent = np.full(n_atoms, -1, dtype=np.int64)
    depth = np.full(n_atoms, -1, dtype=np.int64)
    for root in range(n_atoms):
        if depth[root] >= 0:
            continue
        depth[root] = 0
        frontier = [root]
        while frontier:
            nxt: list[int] = []
            for atom in frontier:
                for other in neighbours[atom]:
                    if depth[other] < 0:
                        depth[other], parent[other] = depth[atom] + 1, atom
                        nxt.append(other)
            frontier = nxt
    levels = []
    for d in range(1, int(np.max(depth)) + 1):
        children = np.flatnonzero(depth == d)
        levels.append((children, parent[children]))
    return tuple(levels)


def _frame_clock(
    header: _DcdHeader, steps: Sequence[int] | None, times: Sequence[float] | None
) -> tuple[IntArray, FloatArray]:
    """Return per-frame steps and times (fs), from arguments or the DCD header."""
    n = header.n_frames
    if steps is None:
        step_array = header.first_step + header.step_interval * np.arange(
            n, dtype=np.int64
        )
    else:
        step_array = np.asarray(steps)
        if step_array.shape != (n,) or not np.issubdtype(step_array.dtype, np.integer):
            raise ValidationError(f"steps must hold {n} integers, one per frame")
    if n > 1 and np.any(np.diff(step_array) <= 0):
        raise ValidationError("frame steps must strictly increase")
    clock = step_array * header.timestep_fs if times is None else times
    time_array = np.asarray(clock, dtype=np.float64)
    if time_array.shape != (n,) or not np.all(np.isfinite(time_array)):
        raise ValidationError(f"times must hold {n} finite values, one per frame")
    return step_array.astype(np.int64), time_array


def _check_orthorhombic(
    first: float, second: float, third: float, path: str | Path
) -> None:
    """Accept cell angles stored as cosines (0) or degrees (90); raise otherwise."""
    angles = np.array([first, second, third])
    if not (
        np.all(np.abs(angles) < DCD_ANGLE_TOLERANCE)
        or np.all(np.abs(angles - 90.0) < DCD_ANGLE_TOLERANCE)
    ):
        raise FormatError(f"{path}: only orthorhombic DCD cells are supported")


def _pdb_int(text: str, path: str | Path) -> int:
    """Parse a PDB serial-number field; raise FormatError on overflow markers."""
    try:
        return int(text)
    except ValueError:
        raise FormatError(f"{path}: unreadable atom serial {text!r}") from None


def _pdb_element(line: str, path: str | Path) -> str:
    """Return the element of an ATOM/HETATM record (columns 77-78)."""
    symbol = line[76:78].strip().capitalize()
    if symbol not in ELEMENT_MASSES:
        raise FormatError(
            f"{path}: element {symbol!r} missing or not in {sorted(ELEMENT_MASSES)}"
        )
    return symbol


def _element_of_mass(mass: float, where: str) -> str:
    """Return the supported element whose standard weight matches ``mass``."""
    for symbol, weight in ELEMENT_MASSES.items():
        if abs(mass - weight) <= MASS_TOLERANCE:
            return symbol
    raise FormatError(
        f"{where}: mass {mass} matches no element in {sorted(ELEMENT_MASSES)} "
        f"within {MASS_TOLERANCE} g/mol (united-atom types are not supported)"
    )


def _read_lammps_atoms(
    path: str | Path,
) -> tuple[AtomisticTopology, Box, FloatArray, NDArray[np.int32] | None]:
    """Read an all-atom LAMMPS data file: topology, box, positions, image flags."""
    header, sections = _data_sections(_read_text(path).splitlines())  # D-102
    if "xy xz yz" in header:
        raise FormatError(f"{path}: triclinic boxes are not supported")
    box = _bounds_box(_data_bounds(header, path), str(path))  # D-101
    style, rows = sections.get("Atoms", ("", []))
    if style not in ATOM_STYLE_COLUMNS:
        raise FormatError(
            f"{path}: atom style {style!r} not in {list(ATOM_STYLE_COLUMNS)}"
        )
    masses_table = _numeric_table(sections.get("Masses", ("", []))[1], f"{path} Masses")
    type_mass = dict(
        zip(
            _integers(
                masses_table[:, 0], "atom type", f"{path} Masses", np.int64
            ).tolist(),
            masses_table[:, 1].tolist(),
            strict=True,
        )
    )
    table = _numeric_table(rows, f"{path} Atoms")
    table = table[_id_order(table[:, 0], f"{path} Atoms")]
    positions, images = _atom_columns(table, style, f"{path} Atoms")  # D-102
    types = _integers(table[:, 2], "atom type", f"{path} Atoms", np.int64).tolist()
    if any(t not in type_mass for t in types):
        raise FormatError(f"{path}: an atom type has no entry in Masses")
    masses = np.array([type_mass[t] for t in types], dtype=np.float64)
    elements = tuple(_element_of_mass(m, f"{path} Masses") for m in masses.tolist())
    bonds = _index_rows(sections.get("Bonds", ("", []))[1], 2, f"{path} Bonds")
    topology = AtomisticTopology(elements, masses, bonds)
    return topology, box, positions, images


def _dump_images_source(path: str | Path) -> str:
    """Return where bead image flags come from for an all-atom dump."""
    columns = _first_atoms_columns(path)  # D-102: refuses bytes that are not UTF-8
    unwrapped = POSITION_COLUMNS[_position_kind(columns, str(path))][2]
    flags = all(c in columns for c in IMAGE_COLUMNS)
    return IMAGES_FROM_DUMP if unwrapped or flags else IMAGES_FROM_BONDS


def _iter_atom_dump(
    path: str | Path, n_atoms: int
) -> Iterator[tuple[int, Box, FloatArray, bool]]:
    """Yield (step, box, positions, whether positions are unwrapped) per dump frame."""
    with open(path, encoding="utf-8") as handle:
        for index in range(np.iinfo(np.int64).max):
            where = f"{path} frame {index}"
            block = _read_dump_table(handle, n_atoms, where)
            if block is None:
                return
            step, box, table, columns = block
            names, scaled, unwrapped = POSITION_COLUMNS[
                _position_kind(columns, str(path))
            ]
            raw = _finite_positions(table[:, [columns.index(c) for c in names]], where)
            x = box.to_cartesian(raw) if scaled else raw
            if not unwrapped and all(c in columns for c in IMAGE_COLUMNS):
                raw_flags = table[:, [columns.index(c) for c in IMAGE_COLUMNS]]
                flags = _integers(raw_flags, "image flag", where, np.int32)
                x, unwrapped = x + flags * box.lengths, True
            yield step, box, x, unwrapped


def _log_units(path: str | Path) -> str | None:
    """Return the argument of the first ``units`` command echoed in a LAMMPS log."""
    for line in _read_text(path).splitlines():
        words = line.split()
        if len(words) >= 2 and words[0] == "units":
            return words[1]
    return None
