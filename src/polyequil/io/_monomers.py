"""
Match a repeat-unit SMILES against a bonded atom graph (needs RDKit).

Private engine of :mod:`polyequil.io.atomistic`. The atom graph carries only
elements and connectivity (all bonds single), which is all a PDB ``CONECT``
table or a LAMMPS ``Bonds`` section provides. Query atoms therefore match on
element and total degree (explicit hydrogens included); bond orders and
aromaticity are not compared. ``*`` attachment points match any atom.

Every molecule is tiled exactly once by non-overlapping copies of the repeat
unit and declared heavy-atom end groups; zero tilings or more than one raise.
Hydrogens follow their heavy atom: a heavy atom carrying more hydrogens than
the matched unit specifies (e.g. the CH3 of an H-terminated chain end) gives
the surplus to a declared hydrogen-only end group. Such hydrogens are
equivalent, so the choice is fixed by index: the highest-index ones are the
surplus.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil.errors import ValidationError

# ============================================================
# CONSTANTS
# ============================================================

MAX_MATCHES: int = 10**8
MAX_COVER_STEPS: int = 10**6
INSTALL_HINT: str = (
    "polyequil.io.atomistic needs RDKit to map atoms to monomers; install it "
    "with `pip install polyequil[atomistic]` (or `uv sync --extra atomistic`)"
)

# ============================================================
# TYPES
# ============================================================

IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class _Query:
    """A parsed SMILES fragment: RDKit query plus per-atom bookkeeping."""

    smiles: str
    mol: Any
    dummy: tuple[bool, ...]
    heavy: tuple[bool, ...]
    label: tuple[int, ...]
    n_hydrogens: tuple[int, ...]


# (heavy atoms covered, the query that covers them, every match of it there)
_Unit = tuple[frozenset[int], _Query, list[tuple[int, ...]]]


@dataclass(frozen=True, slots=True)
class MonomerMatch:
    """The atoms of one molecule, split into ordered monomer beads and end groups."""

    beads: tuple[IntArray, ...]
    end_groups: tuple[tuple[str, tuple[int, ...]], ...]


# ============================================================
# PUBLIC API
# ============================================================


def match_molecules(
    elements: Sequence[str],
    bonds: IntArray,
    repeat_unit: str,
    end_groups: Sequence[str],
) -> tuple[MonomerMatch, ...]:
    """Return every molecule's monomer beads (ordered along the chain) and end groups.

    Molecules are ordered by their lowest atom index; each chain is read from
    the end whose monomer holds the lower minimum atom index.
    """
    chem = _rdkit()
    graph = _atom_graph(chem, elements, bonds)
    unit = _parse(chem, repeat_unit, n_dummies=2)
    if len({v for v in unit.label if v}) > 1:
        raise ValidationError(
            f"{repeat_unit!r}: one bead per monomer is supported, so use one "
            "atom-map number (or none for the whole monomer)"
        )
    ends = [_parse(chem, smiles, n_dummies=1) for smiles in end_groups]
    unit_sets = _candidates(graph, unit)
    end_sets = {e.smiles: _candidates(graph, e) for e in ends}
    molecules = sorted(chem.GetMolFrags(graph, asMols=False), key=min)
    return tuple(
        _match_molecule(graph, frozenset(m), unit, unit_sets, ends, end_sets)
        for m in molecules
    )


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _rdkit() -> Any:
    """Return ``rdkit.Chem`` or raise ImportError naming the optional extra."""
    try:
        from rdkit import Chem, RDLogger
    except ImportError as error:
        raise ImportError(INSTALL_HINT) from error
    RDLogger.DisableLog("rdApp.*")  # type: ignore[attr-defined]  # missing stub
    return Chem


def _atom_graph(chem: Any, elements: Sequence[str], bonds: IntArray) -> Any:
    """Return an RDKit molecule of the bare atom graph: elements, single bonds."""
    table = chem.GetPeriodicTable()
    graph = chem.RWMol()
    for symbol in elements:
        atom = chem.Atom(int(table.GetAtomicNumber(symbol)))
        atom.SetNoImplicit(True)
        graph.AddAtom(atom)
    for i, j in np.asarray(bonds, dtype=np.int64).tolist():
        graph.AddBond(int(i), int(j), chem.BondType.SINGLE)
    mol = graph.GetMol()
    mol.UpdatePropertyCache(strict=False)
    return mol


def _parse(chem: Any, smiles: str, *, n_dummies: int) -> _Query:
    """Parse a SMILES fragment with explicit hydrogens into a degree-aware query."""
    params = chem.SmilesParserParams()
    params.removeHs = False
    parsed = chem.MolFromSmiles(smiles, params)
    if parsed is None:
        raise ValidationError(f"cannot parse SMILES {smiles!r}")
    if any(a.GetAtomicNum() == 1 and a.GetAtomMapNum() for a in parsed.GetAtoms()):
        raise ValidationError(
            f"{smiles!r}: put atom-map numbers on heavy atoms; hydrogens follow them"
        )
    mol = chem.AddHs(parsed)
    atoms = list(mol.GetAtoms())
    dummy = tuple(a.GetAtomicNum() == 0 for a in atoms)
    if sum(dummy) != n_dummies or any(
        atoms[i].GetDegree() != 1 for i, d in enumerate(dummy) if d
    ):
        raise ValidationError(
            f"{smiles!r} needs exactly {n_dummies} '*' attachment point(s), "
            "each bonded to one atom"
        )
    query = chem.RWMol()
    for a in atoms:
        text = (
            "*" if a.GetAtomicNum() == 0 else f"[#{a.GetAtomicNum()};D{a.GetDegree()}]"
        )
        query.AddAtom(chem.MolFromSmarts(text).GetAtomWithIdx(0))
    for b in mol.GetBonds():
        query.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), chem.BondType.SINGLE)
    heavy = tuple(a.GetAtomicNum() > 1 for a in atoms)
    label = tuple(_label(a) for a in atoms)
    n_h = tuple(sum(n.GetAtomicNum() == 1 for n in a.GetNeighbors()) for a in atoms)
    return _Query(smiles, query.GetMol(), dummy, heavy, label, n_h)


def _label(atom: Any) -> int:
    """Return an atom's map number; a hydrogen takes its heavy neighbour's."""
    if atom.GetAtomicNum() == 1:
        return int(atom.GetNeighbors()[0].GetAtomMapNum())
    return int(atom.GetAtomMapNum())


def _candidates(
    graph: Any, query: _Query
) -> dict[frozenset[int], list[tuple[int, ...]]]:
    """Group every match of ``query`` by the target heavy atoms it covers."""
    groups: dict[frozenset[int], list[tuple[int, ...]]] = {}
    for match in graph.GetSubstructMatches(
        query.mol, uniquify=False, maxMatches=MAX_MATCHES
    ):
        heavy = frozenset(
            t
            for t, h, d in zip(match, query.heavy, query.dummy, strict=True)
            if h and not d
        )
        groups.setdefault(heavy, []).append(match)
    return groups


def _match_molecule(
    graph: Any,
    atoms: frozenset[int],
    unit: _Query,
    unit_sets: dict[frozenset[int], list[tuple[int, ...]]],
    ends: list[_Query],
    end_sets: dict[str, dict[frozenset[int], list[tuple[int, ...]]]],
) -> MonomerMatch:
    """Tile one molecule and return its ordered beads and end groups."""
    heavy = frozenset(a for a in atoms if graph.GetAtomWithIdx(a).GetAtomicNum() > 1)
    units: list[_Unit] = [
        (s, unit, unit_sets[s]) for s in unit_sets if s and s <= heavy
    ]
    for e in ends:
        units += [(s, e, m) for s, m in end_sets[e.smiles].items() if s and s <= heavy]
    chosen = [units[i] for i in _exact_cover(graph, heavy, [u[0] for u in units])]
    owned, surplus = _hydrogens(graph, chosen)
    end_records = _end_records(chosen, owned, surplus, ends, unit)
    monomers = [s for s, q, _ in chosen if q is unit]
    if not monomers:
        raise ValidationError(f"molecule with atom {min(atoms)} has no repeat unit")
    beads = [
        _bead_atoms(s, owned, unit, unit_sets[s]) for s in _chain_order(graph, monomers)
    ]
    return MonomerMatch(tuple(beads), end_records)


def _exact_cover(
    graph: Any, universe: frozenset[int], sets: list[frozenset[int]]
) -> list[int]:
    """Return the unique choice of disjoint ``sets`` covering ``universe``."""
    by_atom: dict[int, list[int]] = {}
    for index, members in enumerate(sets):
        for atom in members:
            by_atom.setdefault(atom, []).append(index)
    missing = sorted(universe - set(by_atom))
    if missing:
        raise ValidationError(
            f"atom {missing[0]} ({graph.GetAtomWithIdx(missing[0]).GetSymbol()}) "
            "belongs to no repeat unit or declared end group"
        )
    solutions: list[tuple[int, ...]] = []
    stack: list[tuple[frozenset[int], tuple[int, ...]]] = [(universe, ())]
    for _ in range(MAX_COVER_STEPS):
        if not stack or len(solutions) == 2:
            break
        left, chosen = stack.pop()
        if not left:
            solutions.append(chosen)
            continue
        first = min(left)
        stack += [
            (left - sets[i], (*chosen, i)) for i in by_atom[first] if sets[i] <= left
        ]
    else:
        raise ValidationError(
            "monomer tiling did not finish; the molecule is too ambiguous"
        )
    if len(solutions) != 1:
        problem = "no consistent" if not solutions else "more than one"
        raise ValidationError(
            f"molecule with atom {min(universe)} has {problem} tiling by the repeat "
            "unit and declared end groups"
        )
    return list(solutions[0])


def _hydrogens(
    graph: Any, chosen: list[_Unit]
) -> tuple[dict[int, list[int]], list[tuple[int, int]]]:
    """Give each heavy atom its unit's hydrogens; return (owned, surplus (H, heavy))."""
    owned: dict[int, list[int]] = {}
    surplus: list[tuple[int, int]] = []
    for members, query, matches in chosen:
        match = matches[0]
        for target, q_heavy, n_h in zip(
            match, query.heavy, query.n_hydrogens, strict=True
        ):
            if not q_heavy or target not in members:
                continue
            hs = sorted(
                n.GetIdx()
                for n in graph.GetAtomWithIdx(target).GetNeighbors()
                if n.GetAtomicNum() == 1
            )
            owned[target] = hs[:n_h]
            surplus += [(h, target) for h in hs[n_h:]]
    return owned, surplus


def _end_records(
    chosen: list[_Unit],
    owned: dict[int, list[int]],
    surplus: list[tuple[int, int]],
    ends: list[_Query],
    unit: _Query,
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Record heavy end groups (with their H) and give surplus H an H-only end group."""
    records = [
        (q.smiles, tuple(sorted({*s, *(h for a in s for h in owned[a])})))
        for s, q, _ in chosen
        if q is not unit
    ]
    hydrogen_only = [e.smiles for e in ends if not any(e.heavy)]
    for h, heavy in surplus:
        if not hydrogen_only:
            raise ValidationError(
                f"hydrogen {h} on atom {heavy} is not in the repeat unit and no "
                "hydrogen end group (e.g. '[H]*') is declared"
            )
        records.append((hydrogen_only[0], (h,)))
    return tuple(sorted(records, key=lambda r: r[1]))


def _bead_atoms(
    members: frozenset[int],
    owned: dict[int, list[int]],
    unit: _Query,
    matches: list[tuple[int, ...]],
) -> IntArray:
    """Return the sorted atoms of one monomer bead (labelled heavy atoms + their H)."""
    labelled = any(unit.label)
    chosen: set[int] = set()
    for atom in members:
        labels = {unit.label[k] for m in matches for k, t in enumerate(m) if t == atom}
        if len(labels) != 1:
            raise ValidationError(
                f"atom-map numbers in {unit.smiles!r} distinguish atoms that are "
                f"equivalent by symmetry (atom {atom})"
            )
        if not labelled or labels.pop():
            chosen |= {atom, *owned[atom]}
    return np.array(sorted(chosen), dtype=np.int64)


def _chain_order(graph: Any, monomers: list[frozenset[int]]) -> list[frozenset[int]]:
    """Order a molecule's monomers along the chain; raise if branched or cyclic."""
    owner = {a: k for k, s in enumerate(monomers) for a in s}
    links: dict[int, set[int]] = {k: set() for k in range(len(monomers))}
    for k, members in enumerate(monomers):  # only this molecule's bonds
        for atom in members:
            for other in graph.GetAtomWithIdx(atom).GetNeighbors():
                j = owner.get(other.GetIdx())
                if j is not None and j != k:
                    links[k].add(j)
    ends = sorted(
        (k for k, n in links.items() if len(n) <= 1), key=lambda k: min(monomers[k])
    )
    if any(len(n) > 2 for n in links.values()) or (
        len(monomers) > 1 and len(ends) != 2
    ):
        raise ValidationError("monomers must form one linear chain per molecule")
    order = [ends[0]]
    for _ in range(len(monomers) - 1):
        nxt = links[order[-1]] - set(order[-2:])
        order.append(nxt.pop())
    return [monomers[k] for k in order]
