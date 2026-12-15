import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import (
    BOND_ANGLE_DISTRIBUTION,
    BOND_ANGLES,
    FORM_FACTOR_NORMALIZATION,
    MSID_AVERAGE,
    UNIT_SYSTEMS,
)
from polyequil.errors import ValidationError
from polyequil.observables import (
    bond_angle_distribution,
    chain,
    chain_form_factor,
    msid,
)
from polyequil.observables.chain import (
    _same_chain,
    per_chain_rg2,
    radius_of_gyration,
)
from polyequil.topology import linear_chains
from tests.conftest import (
    chain_frame,
    debye_function,
    frame_from_unwrapped,
    frc_msid,
    freely_rotating_frame,
    ideal_chain_form_factor,
    per_chain_form_factor,
    per_chain_msid,
    random_walk_frame,
)
from tests.strategies import (
    equal_chain_frames,
    frames_with_separations,
    topologies,
    wavenumbers,
)


@given(topologies(), st.integers(0, 2**32 - 1))
def test_rg2_matches_a_brute_force_loop(top, seed):
    box = Box(lo=np.zeros(3), lengths=np.full(3, 6.0))
    x = random_walk_frame(top, box, np.random.default_rng(seed)).unwrapped()
    expected = [
        np.mean(
            np.sum((x[top.chain_id == c] - x[top.chain_id == c].mean(0)) ** 2, axis=1)
        )
        for c in range(top.n_chains)
    ]
    np.testing.assert_allclose(
        per_chain_rg2(x, top.chain_id), expected, rtol=1e-12, atol=1e-12
    )


@given(topologies(), st.integers(0, 2**32 - 1), st.integers(-3, 3))
def test_rg_is_invariant_under_periodic_image_shifts(top, seed, shift):
    box = Box(lo=np.zeros(3), lengths=np.full(3, 6.0))
    frame = random_walk_frame(top, box, np.random.default_rng(seed))
    moved = type(frame)(box, frame.positions, frame.images + shift, top, 0, 0.0)
    np.testing.assert_allclose(
        radius_of_gyration(moved).values,
        radius_of_gyration(frame).values,
        rtol=1e-9,
        atol=1e-12,
    )


def test_non_positive_threads_raise():
    """The radius_of_gyration Raises section (D-003)."""
    frame = random_walk_frame(
        linear_chains([3]),
        Box(lo=np.zeros(3), lengths=np.full(3, 6.0)),
        np.random.default_rng(0),
    )
    with pytest.raises(ValidationError, match="threads"):
        radius_of_gyration(frame, threads=0)


@pytest.mark.parametrize("threads", [1.5, True, "2"])
def test_regression_D006_non_integer_threads_raise_validation_error(threads):
    """D-006: ``threads`` must be an int, as for the structure observables."""
    frame = random_walk_frame(
        linear_chains([3]),
        Box(lo=np.zeros(3), lengths=np.full(3, 6.0)),
        np.random.default_rng(0),
    )
    with pytest.raises(ValidationError, match="threads"):
        radius_of_gyration(frame, threads=threads)


@given(st.one_of(st.integers(max_value=0), st.floats(), st.booleans(), st.text()))
@example(1.5)  # D-006 repros
@example(True)
@example("2")
def test_threads_that_are_not_a_positive_int_raise_validation_error(threads):
    frame = random_walk_frame(
        linear_chains([3]),
        Box(lo=np.zeros(3), lengths=np.full(3, 6.0)),
        np.random.default_rng(0),
    )
    with pytest.raises(ValidationError, match="threads"):
        radius_of_gyration(frame, threads=threads)


@pytest.mark.parametrize(
    ("units", "label"), [("lj", "sigma^2"), ("real", "angstrom^2")]
)
def test_rg_is_labelled_in_the_frame_units(units, label):
    top = linear_chains([4, 4])
    box = Box(lo=np.zeros(3), lengths=np.full(3, 9.0))
    frame = random_walk_frame(top, box, np.random.default_rng(3), units=units)
    assert radius_of_gyration(frame).convention["units"] == label


@pytest.mark.parametrize(
    ("units", "label"), [("lj", "sigma^2"), ("real", "angstrom^2")]
)
def test_regression_D009_msid_is_labelled_in_the_frame_units(units, label):
    top = linear_chains([4, 4])
    box = Box(lo=np.zeros(3), lengths=np.full(3, 9.0))
    frame = random_walk_frame(top, box, np.random.default_rng(3), units=units)
    assert msid(frame, separations=[1]).convention["units"] == label


@given(
    topologies(min_length=2),
    st.integers(0, 2**32 - 1),
    st.sampled_from(sorted(UNIT_SYSTEMS)),
)
@example(linear_chains([3]), 0, "real")  # D-009 repro
def test_chain_observables_are_labelled_in_the_frame_units(top, seed, units):
    frame = random_walk_frame(top, BIG_BOX, np.random.default_rng(seed), units=units)
    label = f"{UNIT_SYSTEMS[units][0]}^2"
    assert msid(frame, separations=[1]).convention["units"] == label
    assert radius_of_gyration(frame).convention["units"] == label


# ----- the T4 builder (tests/conftest.py::freely_rotating_frame) -----


@given(
    st.integers(0, 2**32 - 1),
    st.floats(-0.9, 0.9),
    st.lists(st.integers(1, 15), min_size=1, max_size=5),
)
def test_freely_rotating_chains_have_fixed_bonds_and_angles(seed, c, lengths):
    frame = freely_rotating_frame(tuple(lengths), c, seed, bond=0.97)
    x = frame.unwrapped()
    for start, length in zip(
        frame.topology.chain_starts, frame.topology.chain_lengths, strict=True
    ):
        bonds = np.diff(x[start : start + length], axis=0)
        np.testing.assert_allclose(np.linalg.norm(bonds, axis=1), 0.97, rtol=1e-12)
        cosines = np.sum(bonds[1:] * bonds[:-1], axis=1) / 0.97**2
        np.testing.assert_allclose(cosines, c, rtol=0, atol=1e-12)


# ----- msid -----

BIG_BOX = Box(lo=np.zeros(3), lengths=np.full(3, 20.0))


def _rods(spacings_and_lengths, box=BIG_BOX, start=(5.0, 5.0, 5.0)):
    """Straight rods along x, one per (bond length, bead count), stacked in y."""
    pieces = [
        np.column_stack(
            [
                start[0] + spacing * np.arange(length),
                np.full(length, start[1] + 2.0 * c),
                np.full(length, start[2]),
            ]
        )
        for c, (spacing, length) in enumerate(spacings_and_lengths)
    ]
    topology = linear_chains([length for _, length in spacings_and_lengths])
    return frame_from_unwrapped(np.vstack(pieces), topology, box)


@given(topologies(), st.integers(1, 12))
def test_same_chain_mask_selects_exactly_the_topology_pairs(top, n):
    """The flat-slice mask and ChainTopology.pairs_at_separation agree."""
    first, second = top.pairs_at_separation(n)
    mask = _same_chain(top.chain_id, n)
    np.testing.assert_array_equal(np.flatnonzero(mask), first)
    np.testing.assert_array_equal(np.flatnonzero(mask) + n, second)


def test_msid_of_a_straight_rod_across_the_boundary():
    rod = _rods(
        [(1.0, 5)],
        box=Box(lo=np.zeros(3), lengths=np.full(3, 10.0)),
        start=(7.5, 5.0, 5.0),
    )
    assert rod.images[:, 0].max() == 1  # the rod really crosses the boundary
    np.testing.assert_allclose(
        msid(rod, separations=[1, 2, 3, 4]).values, [1, 4, 9, 16], rtol=1e-12
    )


@given(topologies(min_length=2), st.integers(0, 2**32 - 1))
def test_msid_at_n1_is_the_squared_bond_length(top, seed):
    frame = random_walk_frame(top, BIG_BOX, np.random.default_rng(seed), bond=0.97)
    np.testing.assert_allclose(msid(frame, separations=[1]).values, [0.97**2])


def test_msid_uses_equal_weight_per_pair():
    """Pairs, not chains, are weighted equally (M2): 3 beads at b=1, 6 at b=2."""
    result = msid(_rods([(1.0, 3), (2.0, 6)]), separations=[1, 2])
    pair_weighted = [(2 * 1 + 5 * 4) / 7, (1 * 4 + 4 * 16) / 5]
    chain_weighted = [(1 + 4) / 2, (4 + 16) / 2]
    np.testing.assert_allclose(result.values, pair_weighted, rtol=1e-12)
    assert not np.allclose(result.values, chain_weighted)


def test_msid_reports_pair_counts():
    result = msid(_rods([(1.0, 3), (1.0, 5), (1.0, 5)]), separations=[1, 2])
    assert result.auxiliary["pair_counts"].tolist() == [10, 7]


def test_msid_result_layout():
    result = msid(_rods([(1.0, 6)]), separations=[4, 1, 2])
    ((name, axis),) = result.coordinates.axes
    assert name == "n" and axis.tolist() == [4.0, 1.0, 2.0]
    assert result.values.shape == (3,)
    assert result.convention["average"] == MSID_AVERAGE
    assert result.convention["units"] == "sigma^2"


def test_msid_of_freely_jointed_chains():
    """T3: independent isotropic bonds of length b give <R^2(n)> = n b^2."""
    frame = chain_frame(0, chain_lengths=(20,) * 200)
    ns = list(range(1, 20))
    got = msid(frame, separations=ns).values
    per_chain = np.array([per_chain_msid(frame, n) for n in ns])
    se = per_chain.std(axis=1, ddof=1) / np.sqrt(per_chain.shape[1])
    assert np.all(np.abs(got - np.array(ns)) < 5 * se)


def test_frc_reference_formula():
    """The T4 formula itself: b^2 at n = 1 and 2 b^2 (1 + c) at n = 2."""
    for c in (-0.5, 0.3, 0.7):
        assert frc_msid(1, c) == pytest.approx(1.0, rel=1e-12)
        assert frc_msid(2, c) == pytest.approx(2 * (1 + c), rel=1e-12)


@pytest.mark.parametrize("c", [-0.5, 0.3, 0.7])
def test_msid_of_freely_rotating_chains(c):
    """T4: closed-form <R^2(n)> for fixed bond cosine c and free azimuth."""
    frame = freely_rotating_frame((20,) * 200, c, seed=1)
    ns = list(range(1, 20))
    got = msid(frame, separations=ns).values
    per_chain = np.array([per_chain_msid(frame, n) for n in ns])
    se = per_chain.std(axis=1, ddof=1) / np.sqrt(per_chain.shape[1])
    expected = np.array([frc_msid(n, c) for n in ns])
    # n = 1 has no spread (every bond has length b), so allow round-off there.
    assert np.all(np.abs(got - expected) < 5 * se + 1e-12)


@given(frames_with_separations(BIG_BOX))
def test_msid_matches_a_brute_force_loop(case):
    frame, ns = case
    x, top = frame.unwrapped(), frame.topology
    expected = []
    for n in ns:
        squared = [
            np.sum((x[s + i + n] - x[s + i]) ** 2)
            for s, length in zip(top.chain_starts, top.chain_lengths, strict=True)
            for i in range(length - n)
        ]
        expected.append(np.mean(squared))
    np.testing.assert_allclose(msid(frame, separations=ns).values, expected, rtol=1e-12)


@given(frames_with_separations(BIG_BOX), st.integers(-3, 3))
def test_msid_is_invariant_under_periodic_image_shifts(case, shift):
    frame, ns = case
    top = frame.topology
    moved = type(frame)(BIG_BOX, frame.positions, frame.images + shift, top, 0, 0.0)
    np.testing.assert_allclose(
        msid(moved, separations=ns).values,
        msid(frame, separations=ns).values,
        rtol=1e-9,
    )


@given(
    frames_with_separations(BIG_BOX),
    st.tuples(*[st.floats(-50, 50, allow_subnormal=False)] * 3),
)
def test_msid_is_invariant_under_translation(case, vector):
    frame, ns = case
    moved = frame_from_unwrapped(
        frame.unwrapped() + np.array(vector), frame.topology, BIG_BOX
    )
    np.testing.assert_allclose(
        msid(moved, separations=ns).values,
        msid(frame, separations=ns).values,
        rtol=1e-9,
    )


def _rz(t):
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


@given(frames_with_separations(BIG_BOX), st.tuples(*[st.floats(0, 2 * np.pi)] * 3))
def test_msid_is_invariant_under_rotation(case, angles):
    frame, ns = case
    a, b, g = angles
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rotation = _rz(a) @ ry @ _rz(g)
    moved = frame_from_unwrapped(
        frame.unwrapped() @ rotation.T, frame.topology, BIG_BOX
    )
    np.testing.assert_allclose(
        msid(moved, separations=ns).values,
        msid(frame, separations=ns).values,
        rtol=1e-9,
    )


@given(frames_with_separations(BIG_BOX), st.data())
def test_msid_is_invariant_under_chain_reversal_and_relabelling(case, data):
    frame, ns = case
    top, x = frame.topology, frame.unwrapped()
    chains = [
        x[s : s + length]
        for s, length in zip(top.chain_starts, top.chain_lengths, strict=True)
    ]
    order = data.draw(st.permutations(range(len(chains))))
    flips = data.draw(
        st.lists(st.booleans(), min_size=len(chains), max_size=len(chains))
    )
    pieces = [chains[c][::-1] if flips[c] else chains[c] for c in order]
    relabelled = frame_from_unwrapped(
        np.vstack(pieces), linear_chains([len(p) for p in pieces]), BIG_BOX
    )
    np.testing.assert_allclose(
        msid(relabelled, separations=ns).values,
        msid(frame, separations=ns).values,
        rtol=1e-9,
    )


@given(frames_with_separations(BIG_BOX))
def test_msid_is_bounded_by_fully_stretched_chains(case):
    frame, ns = case
    values = msid(frame, separations=ns).values
    b_max = 0.97  # random_walk_frame bonds all have this length
    assert np.all(values >= 0)
    assert np.all(values <= (np.array(ns) * b_max) ** 2 * (1 + 1e-12))


@given(frames_with_separations(BIG_BOX), st.randoms(use_true_random=False))
def test_msid_follows_the_order_of_separations(case, rng):
    frame, ns = case
    shuffled = list(ns)
    rng.shuffle(shuffled)
    by_n = dict(zip(ns, msid(frame, separations=ns).values, strict=True))
    np.testing.assert_array_equal(
        msid(frame, separations=shuffled).values, [by_n[n] for n in shuffled]
    )


# ----- msid error contract -----

SHORTEST_FIVE = _rods([(1.0, 5), (1.0, 7)])


@pytest.mark.parametrize(
    ("separations", "match"),
    [
        ([], "empty"),
        ([0], "separation 0"),
        ([-1], "separation -1"),
        ([5], "separation 5"),  # the shortest chain has 5 beads
        ([1.5], "1.5"),
        ([True], "True"),
        (["2"], "'2'"),
        ([1, 1], "distinct"),
        (3, "sequence"),
    ],
)
def test_msid_rejects_bad_separations(separations, match):
    with pytest.raises(ValidationError, match=match):
        msid(SHORTEST_FIVE, separations=separations)


@given(st.one_of(st.integers(max_value=0), st.integers(min_value=5)))
def test_msid_rejects_out_of_range_separations(n):
    with pytest.raises(ValidationError, match=f"separation {n}"):
        msid(SHORTEST_FIVE, separations=[n])


def test_msid_rejects_any_separation_when_a_chain_has_one_bead():
    frame = _rods([(1.0, 1), (1.0, 4)])
    with pytest.raises(ValidationError, match="separation 1"):
        msid(frame, separations=[1])


@given(st.one_of(st.integers(max_value=0), st.floats(), st.booleans(), st.text()))
def test_msid_threads_that_are_not_a_positive_int_raise(threads):
    with pytest.raises(ValidationError, match="threads"):
        msid(SHORTEST_FIVE, separations=[1], threads=threads)


# ----- bond_angle_distribution -----

ANGLE_FLAGS = st.sampled_from([(a, v) for a in BOND_ANGLES for v in ("cos", "angle")])


def _cosines(frame, angle):
    """Brute force: the cosine of every angle of the topology, one at a time."""
    x = frame.unwrapped()
    sign = 1.0 if angle == "bond" else -1.0
    values = []
    for i, j, k in frame.topology.angles:
        b1, b2 = x[j] - x[i], x[k] - x[j]
        values.append(sign * np.dot(b1, b2) / np.linalg.norm(b1) / np.linalg.norm(b2))
    return np.clip(values, -1.0, 1.0)


def _width(result):
    return np.diff(result.coordinates.edges[0][1])


@pytest.mark.parametrize("c", [-0.6, 0.1, 0.3, 0.85])  # none on a bin edge
def test_freely_rotating_chains_have_one_bond_angle(c):
    """T4: every bond angle has cosine c, the vertex angle -c."""
    frame = freely_rotating_frame((30,) * 20, c, seed=4)
    bond = bond_angle_distribution(frame, n_bins=8)
    vertex = bond_angle_distribution(frame, n_bins=8, angle="vertex")
    np.testing.assert_allclose(bond.auxiliary["mean_cos"], c, rtol=0, atol=1e-12)
    np.testing.assert_allclose(vertex.auxiliary["mean_cos"], -c, rtol=0, atol=1e-12)
    counts = bond.auxiliary["counts"]
    assert bond.auxiliary["n_angles"] == 20 * 28
    assert counts[int((c + 1.0) / 0.25)] == 20 * 28  # the bin holding c
    # C_inf from <cos theta> is the large-n limit of the freely rotating MSID
    mean = float(bond.auxiliary["mean_cos"])
    n = 40000
    np.testing.assert_allclose((1 + mean) / (1 - mean), frc_msid(n, c) / n, rtol=2e-3)


@pytest.mark.parametrize("variable", ["cos", "angle"])
def test_independent_isotropic_bonds_give_the_isotropic_distribution(variable):
    """Random-walk bonds: cos theta uniform on [-1, 1], so theta has sin(theta)/2."""
    top = linear_chains([50] * 400)
    frame = random_walk_frame(top, BIG_BOX, np.random.default_rng(7))
    result = bond_angle_distribution(frame, n_bins=10, variable=variable)
    edges = result.coordinates.edges[0][1]
    if variable == "cos":
        probability = np.diff(edges) / 2.0
    else:
        probability = (np.cos(edges[:-1]) - np.cos(edges[1:])) / 2.0
    total = result.auxiliary["n_angles"]
    expected = total * probability
    spread = np.sqrt(expected * (1.0 - probability))
    assert np.all(np.abs(result.auxiliary["counts"] - expected) < 5.0 * spread)
    assert abs(float(result.auxiliary["mean_cos"])) < 5.0 / np.sqrt(3.0 * total)


@given(topologies(min_length=3), st.integers(0, 2**32 - 1), ANGLE_FLAGS)
def test_bond_angles_match_a_brute_force_loop(top, seed, flags):
    angle, variable = flags
    frame = random_walk_frame(top, BIG_BOX, np.random.default_rng(seed))
    result = bond_angle_distribution(frame, n_bins=6, angle=angle, variable=variable)
    cosines = _cosines(frame, angle)
    values = cosines if variable == "cos" else np.arccos(cosines)
    span = (-1.0, 1.0) if variable == "cos" else (0.0, np.pi)
    counts, _ = np.histogram(values, bins=6, range=span)
    np.testing.assert_array_equal(result.auxiliary["counts"], counts)
    np.testing.assert_allclose(
        result.auxiliary["mean_cos"], cosines.mean(), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(np.sum(result.values * _width(result)), 1.0, rtol=1e-12)


@given(
    topologies(min_length=3),
    st.integers(0, 2**32 - 1),
    ANGLE_FLAGS,
    st.permutations([0, 1, 2]),
    st.integers(-3, 3),
    st.lists(st.floats(-50.0, 50.0), min_size=3, max_size=3),
)
def test_bond_angles_do_not_depend_on_the_frame_placement(
    top, seed, flags, axes, shift, vector
):
    """Translation, image shifts and a permutation of the axes (cubic box)."""
    angle, variable = flags
    frame = random_walk_frame(top, BIG_BOX, np.random.default_rng(seed))
    moved = frame_from_unwrapped(
        frame.unwrapped()[:, axes] + np.asarray(vector), top, BIG_BOX
    )
    shifted = type(frame)(BIG_BOX, frame.positions, frame.images + shift, top, 0, 0.0)
    a = bond_angle_distribution(frame, n_bins=5, angle=angle, variable=variable)
    for other in (moved, shifted):
        b = bond_angle_distribution(other, n_bins=5, angle=angle, variable=variable)
        np.testing.assert_allclose(
            b.auxiliary["mean_cos"], a.auxiliary["mean_cos"], rtol=1e-9, atol=1e-12
        )
        np.testing.assert_array_equal(b.auxiliary["counts"], a.auxiliary["counts"])


@given(
    topologies(min_length=3),
    st.integers(0, 2**32 - 1),
    st.sampled_from(["cos", "angle"]),
)
def test_the_vertex_histogram_is_the_bond_histogram_reversed(top, seed, variable):
    frame = random_walk_frame(top, BIG_BOX, np.random.default_rng(seed))
    bond = bond_angle_distribution(frame, n_bins=7, variable=variable)
    vertex = bond_angle_distribution(frame, n_bins=7, angle="vertex", variable=variable)
    np.testing.assert_array_equal(
        vertex.auxiliary["counts"], bond.auxiliary["counts"][::-1]
    )


def test_bond_angle_result_layout():
    frame = _rods([(1.0, 4), (1.0, 3)])
    result = bond_angle_distribution(frame, n_bins=4, angle="vertex", variable="angle")
    assert result.auxiliary["counts"].tolist() == [0, 0, 0, 3]  # straight: pi
    name, centres = result.coordinates.axes[0]
    assert name == "theta"
    np.testing.assert_allclose(centres, (np.arange(4) + 0.5) * np.pi / 4)
    assert result.convention["angle"] == BOND_ANGLES["vertex"]
    assert result.convention["normalization"] == BOND_ANGLE_DISTRIBUTION
    assert result.convention["units"] == "rad^-1"
    cos = bond_angle_distribution(frame, n_bins=4)
    assert cos.coordinates.axes[0][0] == "cos_theta"
    assert cos.convention["units"] == "1"
    assert cos.auxiliary["counts"].tolist() == [0, 0, 0, 3]  # straight: cos 1


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_bins": 0}, "n_bins"),
        ({"n_bins": True}, "n_bins"),
        ({"n_bins": 2.0}, "n_bins"),
        ({"n_bins": 4, "angle": "lammps"}, "angle"),
        ({"n_bins": 4, "variable": "degrees"}, "variable"),
        ({"n_bins": 4, "threads": 0}, "threads"),
    ],
)
def test_bond_angle_distribution_rejects_bad_input(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        bond_angle_distribution(SHORTEST_FIVE, **kwargs)


def test_bond_angle_distribution_rejects_a_topology_without_angles():
    with pytest.raises(ValidationError, match="no angles"):
        bond_angle_distribution(_rods([(1.0, 2), (1.0, 2)]), n_bins=4)


def test_bond_angle_distribution_rejects_a_bond_of_zero_length():
    frame = _rods([(1.0, 5), (0.0, 3)])
    with pytest.raises(ValidationError, match=r"zero length.*\(5, 6, 7\)"):
        bond_angle_distribution(frame, n_bins=4)


# ----- chain_form_factor (T3: the Debye form factor) -----

Q_GRID = [0.0, 0.1, 0.3, 0.5, 1.0, 2.0, 4.0]


def _within_standard_errors(frame, q, expected, k=5.0):
    """Assert P(q) of ``frame`` is within k standard errors of ``expected``."""
    got = chain_form_factor(frame, q=q).values
    per_chain = per_chain_form_factor(frame, q)
    se = per_chain.std(axis=0, ddof=1) / np.sqrt(per_chain.shape[0])
    # q = 0 has no spread (P = 1 for every chain), so allow round-off there.
    assert np.all(np.abs(got - expected) < k * se + 1e-12), (got, expected, se)


def test_form_factor_of_gaussian_chains_is_the_exact_discrete_debye_sum():
    """T3: independent Gaussian bonds give (1/N^2) sum_ij exp(-q^2 b^2 |i-j| / 6)."""
    n = 12
    frame = random_walk_frame(
        linear_chains((n,) * 300),
        BIG_BOX,
        np.random.default_rng(4),
        bond=0.9,
        velocities=False,
        gaussian=True,
    )
    q = np.array(Q_GRID)
    _within_standard_errors(
        frame, q, ideal_chain_form_factor(np.exp(-(q**2) * 0.9**2 / 6), n)
    )


def test_form_factor_of_freely_jointed_chains_is_the_exact_discrete_sum():
    """T3: fixed-length isotropic bonds give (1/N^2) sum_ij (sin(qb)/(qb))^|i-j|."""
    n = 20
    frame = chain_frame(5, chain_lengths=(n,) * 300)
    q = np.array(Q_GRID)
    _within_standard_errors(frame, q, ideal_chain_form_factor(np.sinc(q / np.pi), n))


@pytest.mark.parametrize("x", [0.05, 0.5, 2.0, 8.0])
def test_the_discrete_sums_approach_the_continuous_debye_function(x):
    """Both exact references tend to 2 (e^-x + x - 1) / x^2 as N grows at fixed x."""
    errors = []
    for n in (100, 1000):
        q = np.sqrt(6.0 * x / n)  # x = q^2 R_g^2 with R_g^2 = N b^2 / 6, b = 1
        gaussian = ideal_chain_form_factor(np.exp(-(q**2) / 6), n)
        jointed = ideal_chain_form_factor(np.sinc(q / np.pi), n)
        errors.append(abs(gaussian - debye_function(x)))
        assert jointed == pytest.approx(gaussian, abs=5.0 / n)
    assert errors[1] < 0.2 * errors[0] and errors[1] < 2e-3  # O(1/N)


def test_form_factor_of_a_rigid_rod_is_the_direct_double_sum():
    """A straight rod of spacing b has r_ij = |i - j| b exactly."""
    n, b = 7, 1.3
    q = np.array([0.0, 0.2, 1.0, 3.0])
    i = np.arange(n)
    r = np.abs(i[:, None] - i[None, :]) * b
    expected = np.sinc(np.multiply.outer(q, r) / np.pi).sum(axis=(1, 2)) / n**2
    got = chain_form_factor(_rods([(b, n), (b, n)]), q=q).values
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)


def test_guinier_slope_is_the_radius_of_gyration_over_three():
    """At small q, P = 1 - q^2 R_g^2 / 3: the slope of P against q^2 is -R_g^2 / 3."""
    top = linear_chains((30,) * 20)
    frame = random_walk_frame(
        top, BIG_BOX, np.random.default_rng(6), velocities=False, gaussian=True
    )
    rg2 = float(radius_of_gyration(frame).values)
    # q R_g <= 0.12; the q^4 and q^6 terms are fitted too, so they do not bias
    # the slope (a quadratic fit left a q^6 bias near the tolerance)
    q = np.linspace(0.005, 0.05, 10)
    _, _, slope, intercept = np.polyfit(q**2, chain_form_factor(frame, q=q).values, 3)
    assert intercept == pytest.approx(1.0, abs=1e-8)
    assert slope == pytest.approx(-rg2 / 3.0, rel=1e-5)


@given(equal_chain_frames(min_beads=1), st.floats(0.0, 1.0))
def test_small_q_form_factor_is_bounded_by_the_guinier_expansion(frame, scale):
    """|1 - P - q^2 R_g^2 / 3| <= q^4 max r^4 / 120 (next term of sin x / x)."""
    x = frame.unwrapped()
    r_max = float(np.max(np.ptp(x, axis=0))) * np.sqrt(3.0) + 1.0
    q = 0.05 * scale / r_max
    rg2 = float(radius_of_gyration(frame).values)
    p = float(chain_form_factor(frame, q=[q]).values[0])
    assert abs(1.0 - p - q**2 * rg2 / 3.0) <= q**4 * r_max**4 / 120.0 + 1e-14


@given(equal_chain_frames(min_beads=1), wavenumbers())
def test_form_factor_matches_a_brute_force_loop(frame, q):
    np.testing.assert_allclose(
        chain_form_factor(frame, q=q).values,
        per_chain_form_factor(frame, q).mean(axis=0),
        rtol=1e-9,
        atol=1e-12,
    )


@given(equal_chain_frames(min_beads=1), wavenumbers())
def test_form_factor_is_one_at_zero_and_bounded(frame, q):
    values = chain_form_factor(frame, q=[0.0, *q]).values
    assert values[0] == 1.0
    assert np.all(values >= -1e-12) and np.all(values <= 1.0 + 1e-12)


@given(equal_chain_frames(min_beads=1), wavenumbers(), st.data())
def test_form_factor_is_invariant_under_periodic_image_shifts(frame, q, data):
    """Each chain is moved by its own whole number of box lengths."""
    top = frame.topology
    shifts = data.draw(
        hnp.arrays(np.int32, (top.n_chains, 3), elements=st.integers(-3, 3))
    )
    moved = type(frame)(
        frame.box, frame.positions, frame.images + shifts[top.chain_id], top, 0, 0.0
    )
    np.testing.assert_allclose(
        chain_form_factor(moved, q=q).values,
        chain_form_factor(frame, q=q).values,
        rtol=1e-9,
        atol=1e-12,
    )


@given(
    equal_chain_frames(min_beads=1),
    wavenumbers(),
    st.tuples(*[st.floats(-50, 50, allow_subnormal=False)] * 3),
)
def test_form_factor_is_invariant_under_translation(frame, q, vector):
    moved = frame_from_unwrapped(
        frame.unwrapped() + np.array(vector), frame.topology, frame.box
    )
    np.testing.assert_allclose(
        chain_form_factor(moved, q=q).values,
        chain_form_factor(frame, q=q).values,
        rtol=1e-9,
        atol=1e-9,
    )


@given(
    equal_chain_frames(min_beads=1),
    wavenumbers(),
    st.tuples(*[st.floats(0, 2 * np.pi)] * 3),
)
def test_form_factor_is_invariant_under_rotation(frame, q, angles):
    a, b, g = angles
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    moved = frame_from_unwrapped(
        frame.unwrapped() @ (_rz(a) @ ry @ _rz(g)).T, frame.topology, frame.box
    )
    np.testing.assert_allclose(
        chain_form_factor(moved, q=q).values,
        chain_form_factor(frame, q=q).values,
        rtol=1e-9,
        atol=1e-9,
    )


@given(equal_chain_frames(min_beads=1), wavenumbers(), st.data())
def test_form_factor_is_invariant_under_chain_reversal_and_relabelling(frame, q, data):
    top, x = frame.topology, frame.unwrapped()
    chains = [
        x[s : s + n] for s, n in zip(top.chain_starts, top.chain_lengths, strict=True)
    ]
    order = data.draw(st.permutations(range(len(chains))))
    flips = data.draw(
        st.lists(st.booleans(), min_size=len(chains), max_size=len(chains))
    )
    pieces = [chains[c][::-1] if flips[c] else chains[c] for c in order]
    relabelled = frame_from_unwrapped(np.vstack(pieces), top, frame.box)
    np.testing.assert_allclose(
        chain_form_factor(relabelled, q=q).values,
        chain_form_factor(frame, q=q).values,
        rtol=1e-9,
        atol=1e-12,
    )


def test_form_factor_result_layout():
    result = chain_form_factor(_rods([(1.0, 4)]), q=[2.0, 0.0, 1.0])
    ((name, axis),) = result.coordinates.axes
    assert name == "q" and axis.tolist() == [2.0, 0.0, 1.0]
    assert result.values.shape == (3,) and result.values[1] == 1.0
    assert result.convention["normalization"] == FORM_FACTOR_NORMALIZATION
    assert result.convention["units"] == "1"
    assert result.convention["q_units"] == "sigma^-1"


def test_form_factor_labels_q_in_the_frame_units():
    top = linear_chains([4, 4])
    frame = random_walk_frame(top, BIG_BOX, np.random.default_rng(3), units="real")
    assert chain_form_factor(frame, q=[1.0]).convention["q_units"] == "angstrom^-1"


def test_form_factor_refuses_chains_of_unequal_length():
    with pytest.raises(ValidationError, match=r"equal length.*\[3, 5\]"):
        chain_form_factor(_rods([(1.0, 3), (1.0, 5), (1.0, 3)]), q=[1.0])


@pytest.mark.parametrize(
    ("q", "match"),
    [
        ([], "must not be empty"),
        ("1.0", "sequence"),
        (1.0, "sequence"),
        ([1.0, -0.5], "-0.5"),
        ([float("nan")], "nan"),
        ([float("inf")], "inf"),
        ([True], "True"),
        (["1"], "'1'"),
        ([[1.0]], r"\[1.0\]"),
        (np.array(1.0), "one-dimensional"),
        (np.ones((1, 2)), "one-dimensional"),
    ],
)
def test_form_factor_rejects_bad_wavenumbers(q, match):
    with pytest.raises(ValidationError, match=match):
        chain_form_factor(_rods([(1.0, 3)]), q=q)


@given(st.one_of(st.integers(max_value=0), st.floats(), st.booleans(), st.text()))
def test_form_factor_threads_that_are_not_a_positive_int_raise(threads):
    with pytest.raises(ValidationError, match="threads"):
        chain_form_factor(_rods([(1.0, 3)]), q=[1.0], threads=threads)


def test_regression_D320_an_int_beyond_float_range_raises_validation_error():
    """D-320: q = [10**400] raised TypeError from np.isfinite, not ValidationError."""
    rod = _rods([(1.0, 3)])
    for q in ([10**400], [1.0, -(10**400)], [np.int64(5), 10**309]):
        with pytest.raises(ValidationError, match="finite"):
            chain_form_factor(rod, q=q)
    assert chain_form_factor(rod, q=[10**300]).values.shape == (1,)  # in range


def test_regression_D321_q_r_beyond_float_range_raises_validation_error():
    """D-321: q = [1e308] on a rod returned [nan]: q r overflowed to inf."""
    rod = _rods([(1.0, 3)])
    for q in ([1e308], [1.0, 6e307]):  # 6e307 x 2 x pi is beyond 1.8e308
        with pytest.raises(ValidationError, match="overflow"):
            chain_form_factor(rod, q=q)
    # q r = 1.4e300 is finite: P is defined (and about 1/N)
    assert chain_form_factor(rod, q=[1e300]).values[0] == pytest.approx(1 / 3)


@given(
    equal_chain_frames(min_beads=1),
    st.lists(
        st.one_of(
            st.integers(0, 10**400),
            st.floats(0.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=4,
    ),
)
@example(_rods([(1.0, 3)]), [10**400])  # D-320 repro
@example(_rods([(1.0, 3)]), [1e308])  # D-321 repro
def test_any_non_negative_q_gives_a_bounded_p_or_validation_error(frame, q):
    """D-320, D-321: every non-negative q is either refused or gives 0 <= P <= 1."""
    try:
        values = chain_form_factor(frame, q=q).values
    except ValidationError as error:
        refusal = str(error)
    else:
        refusal = ""
    if refusal:
        assert "finite" in refusal or "overflow" in refusal
    else:
        assert np.all(np.isfinite(values))
        assert np.all(values >= -1e-12) and np.all(values <= 1.0 + 1e-12)


@pytest.mark.parametrize("pairs_per_block", [1, 7, 20, 50, 106])
def test_form_factor_is_the_same_in_any_number_of_chain_blocks(
    monkeypatch, pairs_per_block
):
    """Blocks of 1 to 7 chains of 6 beads (15 pairs each), 23 chains: the last
    block is partial; the result equals the brute-force loop."""
    monkeypatch.setattr(chain, "_PAIRS_PER_BLOCK", pairs_per_block)
    top = linear_chains([6] * 23)
    frame = random_walk_frame(top, BIG_BOX, np.random.default_rng(8))
    q = [0.0, 0.4, 1.7, 5.0]
    np.testing.assert_allclose(
        chain_form_factor(frame, q=q).values,
        per_chain_form_factor(frame, q).mean(axis=0),
        rtol=1e-12,
        atol=1e-14,
    )


# ----- D-380: R_g^2 beyond the float range -----


def _far_dimer(separation):
    """Two beads ``separation`` apart along x in a box of side 1e300."""
    box = Box(lo=np.zeros(3), lengths=np.full(3, 1e300))
    x = np.array([[0.0, 0.0, 0.0], [separation, 0.0, 0.0]])
    return ChainConfiguration(
        box, x, np.zeros((2, 3), dtype=np.int32), linear_chains([2]), 0, 0.0
    )


def test_regression_D380_rg2_overflow_raises():
    """D-380: beads 9e299 apart gave R_g^2 = inf with only a RuntimeWarning;
    the square of half that distance is beyond float range. 1e154 apart (a
    square of 2.5e307) is the edge that still fits."""
    with pytest.raises(ValidationError, match="R_g\\^2 of chain 0 overflows"):
        radius_of_gyration(_far_dimer(9e299))
    assert float(radius_of_gyration(_far_dimer(1e154)).values) == pytest.approx(2.5e307)


@given(st.floats(0.0, 9.9e299))
@example(9e299)  # D-380 repro
def test_rg2_is_finite_or_refused(separation):
    """R_g^2 = (d / 2)^2 is returned finite, or ValidationError names the overflow."""
    # the sum of the two squares (d / 2)^2 is what leaves the float range
    if separation / 2 > np.sqrt(np.finfo(np.float64).max / 2):
        with pytest.raises(ValidationError, match="overflows"):
            radius_of_gyration(_far_dimer(separation))
    else:
        value = float(radius_of_gyration(_far_dimer(separation)).values)
        assert np.isfinite(value)
        assert value == pytest.approx((separation / 2) ** 2, rel=1e-12)
