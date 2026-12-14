"""WP12: all-atom readers and the SMILES monomer mapping (polyequil.io.atomistic).

Bead membership is checked against chains built atom by atom with known roles
(tests/conftest.py), never against the matcher itself.
"""

import builtins
import json
import pickle
import re

import h5py
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from polyequil.box import Box
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import FormatError, ValidationError
from polyequil.io._monomers import INSTALL_HINT
from polyequil.io.atomistic import (
    AtomisticTopology,
    MonomerMapping,
    _iter_dcd,
    _read_dcd_header,
    convert_dcd,
    convert_lammps_atomistic,
    map_monomers,
    read_pdb,
)
from polyequil.observables.chain import radius_of_gyration
from polyequil.trajectory import Trajectory
from tests.conftest import (
    ATOM_MASSES,
    AtomChain,
    joined,
    pbd_chain,
    place_atoms,
    ps_chain,
    write_dcd,
    write_pdb,
)

PS_BACKBONE = MonomerMapping("*[CH2:1][CH:1](*)c1ccccc1", ("[H]*",))
PS_FULL = MonomerMapping("*CC(*)c1ccccc1", ("[H]*",))
PBD_FULL = MonomerMapping("*C/C=C\\C*", ("[H]*",))
PS_METHYL = MonomerMapping("*[CH2:1][CH:1](*)c1ccccc1", ("C*",))


def expected_centres(
    chain: AtomChain, x: np.ndarray, *, backbone_only: bool
) -> np.ndarray:
    """Mass-weighted centre of each monomer's selected atoms, in chain order."""
    masses = np.array([ATOM_MASSES[e] for e in chain.elements])
    monomer = np.array(chain.monomer)
    keep = np.array(chain.backbone) if backbone_only else np.ones(len(monomer), bool)
    centres = []
    for k in range(monomer.max() + 1):
        atoms = np.flatnonzero((monomer == k) & keep)
        centres.append(masses[atoms] @ x[atoms] / masses[atoms].sum())
    return np.array(centres)


def same_points(box: Box, a: np.ndarray, b: np.ndarray, tol: float = 1e-9) -> bool:
    """Whether two point sets coincide modulo the box, within ``tol`` A."""
    return bool(np.all(np.abs(box.minimum_image(a - b)) < tol))


FLOAT32_TOL = 1e-5  # DCD stores float32 angstrom: ~1e-6 A rounding at 15 A


# ----- exact references -----


@pytest.mark.parametrize(
    ("build", "mapping", "backbone_only", "bead_size"),
    [
        (lambda: ps_chain(4), PS_BACKBONE, True, 5),
        (lambda: ps_chain(4), PS_FULL, False, 16),
        (lambda: pbd_chain(5), PBD_FULL, False, 10),
    ],
    ids=["ps-backbone", "ps-whole", "pbd-whole"],
)
def test_beads_are_mass_weighted_centres_of_the_selected_atoms(
    build, mapping, backbone_only, bead_size
):
    chain = build()
    x = place_atoms(chain, np.random.default_rng(1), spread=5.0)
    box = Box(lo=np.zeros(3), lengths=np.full(3, 11.0))  # chains span several boxes
    beads = map_monomers(chain.topology(), mapping)
    assert np.diff(beads.offsets).tolist() == [bead_size] * (max(chain.monomer) + 1)
    got = beads.centres(box.wrap(x), box)
    assert same_points(
        box, got, expected_centres(chain, x, backbone_only=backbone_only)
    )


def test_chain_ends_are_recorded_and_left_out_of_beads():
    chain = ps_chain(3)
    beads = map_monomers(chain.topology(), PS_BACKBONE)
    ends = [i for i, k in enumerate(chain.monomer) if k == -1]
    assert beads.end_groups == (("[H]*", (ends[0],)), ("[H]*", (ends[1],)))
    assert not set(ends) & set(beads.atoms.tolist())


def test_heavy_end_groups_keep_their_hydrogens():
    chain = ps_chain(2, methyl_ends=True)
    beads = map_monomers(chain.topology(), PS_METHYL)
    ends = [i for i, k in enumerate(chain.monomer) if k == -1]
    assert [smiles for smiles, _ in beads.end_groups] == ["C*", "C*"]
    assert sorted(i for _, atoms in beads.end_groups for i in atoms) == ends


def test_each_molecule_is_one_chain_ordered_from_its_lowest_atom():
    system = joined(ps_chain(3), pbd_chain(1), ps_chain(2))
    mapping = MonomerMapping("*CC(*)c1ccccc1", ("[H]*",))
    with pytest.raises(ValidationError, match="belongs to no repeat unit"):
        map_monomers(system.topology(), mapping)
    system = joined(ps_chain(3), ps_chain(2))
    beads = map_monomers(system.topology(), mapping)
    assert beads.topology.chain_lengths.tolist() == [3, 2]
    firsts = [int(beads.atoms[beads.offsets[b]]) for b in range(5)]
    assert firsts == sorted(firsts)


# ----- properties -----


@settings(max_examples=25, deadline=None)
@given(
    st.integers(1, 4),
    st.integers(0, 2**32 - 1),
    st.integers(0, 2**32 - 1),
    st.integers(-2, 2),
)
def test_centres_are_invariant_under_relabelling_and_image_shifts(
    n, seed, order, shift
):
    chain = ps_chain(n, methyl_ends=True)  # no equivalent-H tie-breaks at the ends
    rng = np.random.default_rng(seed)
    x = place_atoms(chain, rng, spread=4.0)
    box = Box(lo=np.full(3, -3.0), lengths=np.full(3, 9.0))
    reference = map_monomers(chain.topology(), PS_METHYL).centres(box.wrap(x), box)

    perm = np.random.default_rng(order).permutation(len(chain.elements))
    inverse = np.argsort(perm)
    moved = AtomChain(
        elements=[chain.elements[p] for p in perm],
        bonds=[(int(inverse[i]), int(inverse[j])) for i, j in chain.bonds],
        monomer=[chain.monomer[p] for p in perm],
        backbone=[chain.backbone[p] for p in perm],
    )
    images = rng.integers(-1, 2, size=x.shape) * shift
    stored = box.wrap(x)[perm] + images * box.lengths
    got = map_monomers(moved.topology(), PS_METHYL).centres(stored, box)
    assert same_points(box, got, reference) or same_points(box, got[::-1], reference)


@settings(max_examples=25, deadline=None)
@given(st.integers(1, 3), st.integers(0, 2**32 - 1))
def test_centres_equal_a_brute_force_weighted_mean(n, seed):
    chain = pbd_chain(n)
    beads = map_monomers(chain.topology(), PBD_FULL)
    x = np.random.default_rng(seed).uniform(-50.0, 50.0, size=(len(chain.elements), 3))
    expected = []
    for b in range(beads.topology.n_beads):
        atoms = beads.atoms[beads.offsets[b] : beads.offsets[b + 1]]
        total = sum(ATOM_MASSES[chain.elements[a]] * x[a] for a in atoms)
        expected.append(total / sum(ATOM_MASSES[chain.elements[a]] for a in atoms))
    np.testing.assert_allclose(
        beads.centres(x), np.array(expected), rtol=1e-12, atol=1e-12
    )


@settings(max_examples=25, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.integers(1, 30), st.integers(1, 4), st.integers(0, 2**32 - 1))
def test_dcd_frames_round_trip_exactly_in_float32(tmp_path, n, n_frames, seed):
    rng = np.random.default_rng(seed)
    frames = [rng.uniform(-30, 60, size=(n, 3)) for _ in range(n_frames)]
    lengths = [rng.uniform(10, 40, size=3) for _ in range(n_frames)]
    path = write_dcd(
        tmp_path / f"r{seed}.dcd", frames, lengths, first_step=7, interval=3
    )
    header = _read_dcd_header(path)
    assert (header.n_atoms, header.n_frames) == (n, n_frames)
    assert (header.first_step, header.step_interval) == (7, 3)
    assert header.timestep_fs == pytest.approx(1.0, rel=1e-6)
    for (got, box), want, size in zip(_iter_dcd(path), frames, lengths, strict=True):
        np.testing.assert_array_equal(got, want.astype(np.float32).astype(np.float64))
        np.testing.assert_array_equal(box, size)


# ----- readers -----


def test_pdb_reader_returns_elements_bonds_and_positions(tmp_path):
    chain = pbd_chain(2)
    x = place_atoms(chain, np.random.default_rng(0), spread=5.0)
    topology, positions = read_pdb(write_pdb(tmp_path / "c.pdb", chain, x))
    assert topology == chain.topology()
    np.testing.assert_allclose(positions, x, atol=5e-4)  # %8.3f columns


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda t: t.replace("           C\n", "            \n", 1), "element"),
        (
            lambda t: "\n".join(
                x for x in t.splitlines() if not x.startswith("CONECT")
            ),
            "CONECT",
        ),
        (lambda t: t.replace("CONECT    1", "CONECT  999", 1), "unknown atom serial"),
    ],
    ids=["no-element", "no-bonds", "unknown-serial"],
)
def test_malformed_pdb_files_are_refused(tmp_path, edit, message):
    chain = pbd_chain(1)
    path = write_pdb(
        tmp_path / "c.pdb", chain, place_atoms(chain, np.random.default_rng(0), 4)
    )
    path.write_text(edit(path.read_text()))
    with pytest.raises(FormatError, match=message):
        read_pdb(path)


def test_malformed_dcd_files_are_refused(tmp_path):
    x = [np.zeros((3, 3))]
    good = write_dcd(tmp_path / "g.dcd", x, [np.full(3, 10.0)]).read_bytes()
    cases = {
        "not a DCD": b"\x00" * 300,
        "truncated": good[:-5],
        "orthorhombic": good.replace(
            np.array([10.0, 0.0], "<f8").tobytes(),
            np.array([10.0, 0.5], "<f8").tobytes(),
            1,
        ),
        "no unit cell": good[:48] + (0).to_bytes(4, "little") + good[52:],
    }
    for message, data in cases.items():
        path = tmp_path / "bad.dcd"
        path.write_bytes(data)
        with pytest.raises(FormatError, match=message):
            list(_iter_dcd(path))


# ----- mapping contract -----


@pytest.mark.parametrize(
    ("repeat_unit", "end_groups"),
    [("*CC", ("[H]*",)), ("*CC(*)*", ("[H]*",)), ("*CC*", ("[H]",)), (3, ("[H]*",))],
)
def test_mappings_need_two_and_one_attachment_points(repeat_unit, end_groups):
    with pytest.raises(ValidationError, match=r"'\*'"):
        MonomerMapping(repeat_unit, end_groups)


@pytest.mark.parametrize(
    ("chain", "mapping", "message"),
    [
        (ps_chain(2), MonomerMapping("*CC(*)c1ccccc1", ()), "no hydrogen end group"),
        (
            ps_chain(2),
            MonomerMapping("*CC(*)C1CCCCC1", ("[H]*",)),
            "belongs to no repeat unit",
        ),
        (ps_chain(2), MonomerMapping("*CC(*)c1ccccc1(", ("[H]*",)), "cannot parse"),
        (pbd_chain(2), MonomerMapping("*[CH2:1]C=CC*", ("[H]*",)), "symmetry"),
        (
            ps_chain(2),
            MonomerMapping("*[CH2:1][CH:2](*)c1ccccc1", ("[H]*",)),
            "one bead",
        ),
        (ps_chain(2), MonomerMapping("*CC(*)c1ccccc1[H:1]", ("[H]*",)), "heavy atoms"),
    ],
    ids=[
        "undeclared-H-end",
        "unmatched-atoms",
        "bad-smiles",
        "asymmetric-labels",
        "two-beads",
        "labelled-H",
    ],
)
def test_mapping_errors_name_the_problem(chain, mapping, message):
    with pytest.raises(ValidationError, match=message):
        map_monomers(chain.topology(), mapping)


def test_a_tiling_that_is_not_unique_is_refused():
    # HO-(CH2CH2O)2-H read as *CCO* with HO- and H- ends tiles two ways
    chain = AtomChain()
    o = chain.add("O", -1, False, None)
    chain.add("H", -1, False, o)
    previous = o
    for k in range(2):
        for element, hydrogens in (("C", 2), ("C", 2), ("O", 0)):
            atom = chain.add(element, k, True, previous)
            for _ in range(hydrogens):
                chain.add("H", k, True, atom)
            previous = atom
    chain.add("H", -1, False, previous)
    with pytest.raises(ValidationError, match="more than one"):
        map_monomers(chain.topology(), MonomerMapping("*CCO*", ("[H]*", "O*")))


def without_atoms(chain: AtomChain, drop: set[int], extra_bonds: list[tuple[int, int]]):
    """Return the topology of ``chain`` minus ``drop`` atoms plus ``extra_bonds``."""
    keep = [i for i in range(len(chain.elements)) if i not in drop]
    new = {old: k for k, old in enumerate(keep)}
    bonds = [
        (new[i], new[j])
        for i, j in [*chain.bonds, *extra_bonds]
        if i in new and j in new
    ]
    elements = tuple(chain.elements[i] for i in keep)
    masses = np.array([ATOM_MASSES[e] for e in elements])
    return AtomisticTopology(elements, masses, np.array(bonds))


def test_cyclic_chains_are_refused():
    chain = pbd_chain(3)
    ends = {i for i, k in enumerate(chain.monomer) if k == -1}
    carbons = [i for i, e in enumerate(chain.elements) if e == "C"]
    topology = without_atoms(chain, ends, [(carbons[0], carbons[-1])])
    with pytest.raises(ValidationError, match="linear chain"):
        map_monomers(topology, PBD_FULL)


def test_grafted_chains_are_refused():
    # a backbone CH2 hydrogen replaced by a bond to a second chain's head carbon
    graft = joined(pbd_chain(2), pbd_chain(1))
    carbon = graft.elements.index("C", 1)  # second carbon of the first chain? use a CH2
    ch2 = next(
        i
        for i in range(len(graft.elements))
        if graft.elements[i] == "C"
        and sum(graft.elements[b] == "H" for a, b in graft.bonds if a == i) == 2
        and graft.monomer[i] == 1
    )
    hydrogen = next(b for a, b in graft.bonds if a == ch2 and graft.elements[b] == "H")
    head = len(pbd_chain(2).elements)
    head_h = next(b for a, b in graft.bonds if a == head and graft.monomer[b] == -1)
    del carbon
    topology = without_atoms(graft, {hydrogen, head_h}, [(ch2, head)])
    with pytest.raises(ValidationError, match=r"no repeat unit|linear chain"):
        map_monomers(topology, PBD_FULL)


def test_missing_rdkit_names_the_optional_extra(monkeypatch):
    real_import = builtins.__import__

    def no_rdkit(name, *args, **kwargs):
        if name == "rdkit" or name.startswith("rdkit."):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_rdkit)
    with pytest.raises(ImportError, match=r"polyequil\[atomistic\]"):
        map_monomers(pbd_chain(1).topology(), PBD_FULL)
    assert "polyequil[atomistic]" in INSTALL_HINT


@pytest.mark.parametrize(
    "change",
    [
        {"masses": [1.0, -1.0]},
        {"bonds": [[0, 0]]},
        {"bonds": [[0, 2]]},
        {"elements": ("C", "")},
    ],
)
def test_invalid_atomistic_topologies_are_rejected(change):
    fields = {"elements": ("C", "O"), "masses": [12.0, 16.0], "bonds": [[0, 1]]}
    fields.update(change)
    with pytest.raises(ValidationError):
        AtomisticTopology(**fields)


def test_atomistic_topology_canonicalizes_bonds_and_pickles():
    topology = AtomisticTopology(
        ("C", "C", "O"), np.ones(3), np.array([[1, 0], [2, 1], [0, 1]])
    )
    assert topology.bonds.tolist() == [[0, 1], [1, 2]]
    assert pickle.loads(pickle.dumps(topology)) == topology


# ----- converters, end to end -----


def gamers_like(tmp_path, n_frames=3):
    """Two PS 3-mers in a 15 A box: PDB + OpenMM-layout DCD, molecules not whole."""
    system = joined(ps_chain(3), ps_chain(3))
    rng = np.random.default_rng(5)
    box = Box(lo=np.zeros(3), lengths=np.full(3, 15.0))
    xs = [place_atoms(system, rng, spread=15.0) for _ in range(n_frames)]
    pdb = write_pdb(tmp_path / "s.pdb", system, box.wrap(xs[0]))
    dcd = write_dcd(
        tmp_path / "s.dcd", [box.wrap(x) for x in xs], [box.lengths] * n_frames
    )
    return system, xs, box, pdb, dcd


def test_convert_dcd_writes_real_unit_beads_that_ensembles_evaluate(tmp_path):
    system, xs, box, pdb, dcd = gamers_like(tmp_path)
    out = convert_dcd(
        pdb,
        dcd,
        tmp_path / "s.h5",
        PS_BACKBONE,
        steps=[0, 5000, 20000],
        times=[0.0, 5000.0, 20000.0],
    )
    trajectory = Trajectory(out)
    assert trajectory.header.units == "real" and trajectory.steps.tolist() == [
        0,
        5000,
        20000,
    ]
    assert json.loads(trajectory.attrs["mapping_end_group_counts"]) == {"[H]*": 4}
    assert trajectory.attrs["mapping_repeat_unit"] == PS_BACKBONE.repeat_unit
    for k, x in enumerate(xs):
        frame = trajectory.frame(k)
        want = expected_centres(system, x, backbone_only=True)
        assert same_points(box, frame.unwrapped(), want, FLOAT32_TOL)
    rg = radius_of_gyration(trajectory.frame(1))
    assert rg.convention["units"] == "angstrom^2"
    result = TrajectoryEnsemble([out]).evaluate(radius_of_gyration)
    assert result.mean.shape == (3,)


def test_convert_dcd_checks_frame_clock_and_atom_count(tmp_path):
    _, _, _, pdb, dcd = gamers_like(tmp_path)
    with pytest.raises(ValidationError, match="increase"):
        convert_dcd(pdb, dcd, tmp_path / "a.h5", PS_BACKBONE, steps=[0, 0, 1])
    with pytest.raises(ValidationError, match="3 finite"):
        convert_dcd(pdb, dcd, tmp_path / "b.h5", PS_BACKBONE, times=[0.0, 1.0])
    short = write_dcd(tmp_path / "short.dcd", [np.zeros((4, 3))], [np.full(3, 9.0)])
    with pytest.raises(FormatError, match="4 atoms"):
        convert_dcd(pdb, short, tmp_path / "c.h5", PS_BACKBONE)


def lammps_files(tmp_path, chain, frames, box, *, images):
    """Write a `full` data file and a dump (with or without image flags)."""
    kind = {"C": 1, "H": 2}
    atoms = [
        f"{i + 1} 1 {kind[e]} 0.0 {x:.6f} {y:.6f} {z:.6f}"
        for i, (e, (x, y, z)) in enumerate(
            zip(chain.elements, box.wrap(frames[0]), strict=True)
        )
    ]
    bonds = [f"{k + 1} 1 {i + 1} {j + 1}" for k, (i, j) in enumerate(chain.bonds)]
    length = box.lengths[0]
    data = [
        "t",
        "",
        f"{len(atoms)} atoms",
        f"{len(bonds)} bonds",
        "2 atom types",
        "1 bond types",
        "",
        f"0 {length} xlo xhi",
        f"0 {length} ylo yhi",
        f"0 {length} zlo zhi",
        "",
        "Masses",
        "",
        "1 12.011",
        "2 1.008",
        "",
        "Atoms # full",
        "",
        *atoms,
        "",
        "Bonds",
        "",
        *bonds,
    ]
    (tmp_path / "t.data").write_text("\n".join(data) + "\n")
    text = ""
    for step, x in zip((0, 10, 20), frames, strict=True):
        flags = box.image_flags(x).astype(int)
        wrapped = x - flags * box.lengths
        cols = "id x y z ix iy iz" if images else "id x y z"
        rows = [
            f"{i + 1} {a:.6f} {b:.6f} {c:.6f}"
            + (" {} {} {}".format(*f) if images else "")
            for i, ((a, b, c), f) in enumerate(zip(wrapped, flags, strict=True))
        ]
        text += (
            "\n".join(
                [
                    "ITEM: TIMESTEP",
                    str(step),
                    "ITEM: NUMBER OF ATOMS",
                    str(len(rows)),
                    "ITEM: BOX BOUNDS pp pp pp",
                    f"0 {length}",
                    f"0 {length}",
                    f"0 {length}",
                    f"ITEM: ATOMS {cols}",
                    *rows,
                ]
            )
            + "\n"
        )
    (tmp_path / "t.dump").write_text(text)
    log = [
        "LAMMPS (29 Aug 2024)",
        "units real",
        "atom_style full",
        "Step Time Temp",
        "0 0.0 300.0",
        "10 20.0 300.0",
        "20 40.0 300.0",
        "Loop time of 1.0 on 1 procs",
    ]
    (tmp_path / "t.log").write_text("\n".join(log) + "\n")
    return tmp_path / "t.data", tmp_path / "t.dump", tmp_path / "t.log"


@pytest.mark.parametrize("images", [True, False])
def test_convert_lammps_atomistic_maps_every_frame(tmp_path, images):
    chain = pbd_chain(3)
    rng = np.random.default_rng(2)
    box = Box(lo=np.zeros(3), lengths=np.full(3, 12.0))
    frames = [place_atoms(chain, rng, spread=12.0) for _ in range(3)]
    data, dump, log = lammps_files(tmp_path, chain, frames, box, images=images)
    out = convert_lammps_atomistic(
        data, dump, tmp_path / "t.h5", PBD_FULL, log=log, dt=2.0
    )
    trajectory = Trajectory(out)
    assert trajectory.times.tolist() == [0.0, 20.0, 40.0]
    assert trajectory.header.images_source == (
        "dump" if images else "reconstructed_from_bonds"
    )
    for k, x in enumerate(frames):
        want = expected_centres(chain, x, backbone_only=False)
        got = trajectory.frame(k).unwrapped()
        if images:  # flags from the dump: continuous, so exact unwrapped centres
            np.testing.assert_allclose(got, want, atol=1e-5)
        else:
            assert np.all(np.abs(box.minimum_image(got - want)) < 1e-5)


def test_lammps_units_and_masses_are_checked(tmp_path):
    chain = pbd_chain(1)
    box = Box(lo=np.zeros(3), lengths=np.full(3, 12.0))
    frames = [place_atoms(chain, np.random.default_rng(0), spread=6.0)] * 3
    data, dump, log = lammps_files(tmp_path, chain, frames, box, images=True)
    with pytest.raises(FormatError, match="'lj'"):
        convert_lammps_atomistic(
            data, dump, tmp_path / "a.h5", PBD_FULL, dt=1.0, units="lj"
        )
    log.write_text(log.read_text().replace("units real", "units metal"))
    with pytest.raises(FormatError, match="'metal'"):
        convert_lammps_atomistic(
            data, dump, tmp_path / "b.h5", PBD_FULL, log=log, dt=1.0
        )
    with pytest.raises(FormatError, match="None"):
        convert_lammps_atomistic(data, dump, tmp_path / "c.h5", PBD_FULL, dt=1.0)
    data.write_text(data.read_text().replace("2 1.008", "2 14.027"))  # united-atom CH2
    with pytest.raises(FormatError, match=r"14\.027"):
        convert_lammps_atomistic(
            data, dump, tmp_path / "d.h5", PBD_FULL, dt=1.0, units="real"
        )


def _replace_in(path, pattern, new):
    text, count = re.subn(pattern, new, path.read_bytes(), count=1)
    assert count == 1
    path.write_bytes(text)


@pytest.mark.parametrize(
    ("which", "old", "new", "match"),
    [
        ("data", b"\n1 1 1 0.0 ", b"\n1 1 1.5 0.0 ", r"t\.data.*atom type"),
        ("data", b"\n2 1.008", b"\n2.5 1.008", r"t\.data Masses.*atom type"),
        ("data", rb"\n1 1 1 0\.0 \S+", b"\n1 1 1 0.0 nan", r"t\.data.*not finite"),
        ("data", b"Masses", b"Masses \xff", r"t\.data.*UTF-8"),
        ("dump", b" 0 0 0\n", b" 0.5 0 0\n", r"t\.dump frame 0.*image flag"),
        ("dump", rb"\n1 \S+", b"\n1 nan", r"t\.dump frame 0.*not finite"),
        ("dump", b"ITEM: TIMESTEP", b"ITEM: TIMESTEP \xff", r"t\.dump.*UTF-8"),
        ("log", b"units real", b"units real \xff", r"t\.log.*UTF-8"),
    ],
)
def test_regression_D102_malformed_atomistic_lammps_files_are_format_errors(
    tmp_path, which, old, new, match
):
    """D-102: io.atomistic shares the LAMMPS readers and their silent casts."""
    chain = pbd_chain(1)
    box = Box(lo=np.zeros(3), lengths=np.full(3, 12.0))
    frames = [place_atoms(chain, np.random.default_rng(0), spread=6.0)] * 3
    files = dict(
        zip(
            ("data", "dump", "log"),
            lammps_files(tmp_path, chain, frames, box, images=True),
            strict=True,
        )
    )
    _replace_in(files[which], old, new)
    with pytest.raises(FormatError, match=match):
        convert_lammps_atomistic(
            files["data"], files["dump"], tmp_path / "a.h5", PBD_FULL, log=files["log"]
        )


def test_converted_files_record_the_mapping(tmp_path):
    _, _, _, pdb, dcd = gamers_like(tmp_path, n_frames=1)
    out = convert_dcd(pdb, dcd, tmp_path / "m.h5", PS_BACKBONE, attrs={"note": "x"})
    with h5py.File(out, "r") as h5:
        attrs = dict(h5.attrs)
    assert json.loads(attrs["mapping_end_groups"]) == ["[H]*"]
    assert attrs["n_atoms"] == 2 * len(ps_chain(3).elements) and attrs["note"] == "x"
    assert attrs["units"] == "real" and attrs["dt"] == pytest.approx(1.0, rel=1e-6)
