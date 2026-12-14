"""Tests of the affine alignment step of Kremer-Grest cells (melts.cell.affine)."""

import itertools
import json
import math
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.artifact_response.analysis import AnalysedSet
from polyequil.errors import ValidationError
from polyequil.melts.cell import affine
from polyequil.melts.cell._data import read_cell, wrap
from polyequil.melts.cell.build_melt import bond_order_tensor
from polyequil.power_analysis.analysis import check_options

EPS = float(np.finfo(np.float64).eps)
# Strains up to a stretch ratio of e: far beyond what a bond survives, small
# enough that round-off bounds stay simple.
stretches = st.floats(-1.0, 1.0, allow_nan=False, allow_subnormal=False)
axes = st.integers(0, 2)
frames = st.sampled_from(affine.FRAMES)
seeds = st.integers(0, 2**32 - 1)


@st.composite
def cells(draw):
    """Random-walk chains (unit steps) with random starts, and their box.

    At most 7 bonds, so no chain outgrows the box (60 sigma or more) even
    after two stretches by e: frame "chains" never refuses these cells.
    """
    n_chains, n_beads = draw(st.integers(1, 5)), draw(st.integers(2, 8))
    rng = np.random.default_rng(draw(seeds))
    box = rng.uniform(60.0, 120.0, size=3)
    steps = rng.normal(size=(n_chains, n_beads, 3))
    steps /= np.linalg.norm(steps, axis=2, keepdims=True)
    steps[:, 0] = rng.uniform(-2.0, 3.0, size=(n_chains, 3)) * box
    return np.cumsum(steps, axis=1), box


def stretch(x, box, lam, axis=2, frame="cell"):
    """affine_stretch without the bond limit, for the mathematics."""
    return affine.affine_stretch(x, box, lam, axis=axis, frame=frame, max_bond=math.inf)


def isotropic_bonds(n, seed):
    """n independent chains of one unit bond each, isotropic directions."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return np.stack([np.zeros((n, 3)), u], axis=1)


def p2_moments(lam, n_nodes=400):
    """Mean and variance of P2(cos theta') of stretched isotropic bonds.

    Gauss-Legendre quadrature over c = cos theta, uniform on [0, 1]: a
    reference independent of the closed form in affine.isotropic_bond_order.
    """
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    c, w = 0.5 * (nodes + 1.0), 0.5 * weights
    along, across = math.exp(lam) * c, math.exp(-0.5 * lam) * np.sqrt(1.0 - c**2)
    p2 = 1.5 * along**2 / (along**2 + across**2) - 0.5
    mean = float(w @ p2)
    return mean, float(w @ (p2 - mean) ** 2)


# ----- the transformation -----


@given(cells(), axes, frames)
def test_zero_stretch_returns_the_configuration_bit_for_bit(case, axis, frame):
    x, box = case
    x_new, box_new = affine.affine_stretch(x, box, 0.0, axis=axis, frame=frame)
    assert np.array_equal(x_new, x) and np.array_equal(box_new, box)
    assert x_new is not x and affine.stretch_factors(0.0, axis).tolist() == [1.0] * 3


def test_zero_stretch_is_exact_where_rebuilding_from_the_centre_is_not():
    # Beads of very different magnitude: c + (x - c) rounds, so frame chains
    # must not rebuild positions from the centre of mass at stretch 0.
    x = np.array([[[0.1, 1e-7, 3.3], [1e3, 0.7, -1e-5], [0.3, 1e5, 1e-9]]])
    centre = x.mean(axis=1, keepdims=True)
    assert not np.array_equal(centre + (x - centre), x)
    for frame in affine.FRAMES:
        x_new, box_new = affine.affine_stretch(x, 5.0, 0.0, frame=frame)
        assert np.array_equal(x_new, x) and box_new.tolist() == [5.0] * 3


@given(cells(), stretches, axes)
def test_the_volume_and_bead_count_are_preserved_to_round_off(case, lam, axis):
    x, box = case
    x_new, box_new = stretch(x, box, lam, axis)
    assert x_new.shape == x.shape
    # Three factors and two products, each rounded once: a few ulp.
    assert np.prod(box_new) == pytest.approx(np.prod(box), rel=8 * EPS)
    assert np.prod(affine.stretch_factors(lam, axis)) == pytest.approx(1, rel=4 * EPS)
    _, box_same = stretch(x, box, lam, axis, "chains")
    assert np.array_equal(box_same, box)  # frame chains: the box is untouched


@given(cells(), stretches, axes, frames)
def test_every_intrachain_vector_is_multiplied_by_the_factors(case, lam, axis, frame):
    x, box = case
    x_new, _ = stretch(x, box, lam, axis, frame)
    factors = np.ones(3) * math.exp(-0.5 * lam)
    factors[axis] = math.exp(lam)
    scale = np.abs(x).max() + 1.0
    for first in range(x.shape[1] - 1):
        np.testing.assert_allclose(
            x_new[:, first + 1 :] - x_new[:, first : first + 1],
            (x[:, first + 1 :] - x[:, first : first + 1]) * factors,
            rtol=1e-12,
            atol=1e-12 * scale,
        )
    centres, new_centres = x.mean(axis=1), x_new.mean(axis=1)
    moved = centres * factors if frame == "cell" else centres
    np.testing.assert_allclose(new_centres, moved, rtol=1e-12, atol=1e-12 * scale)


@given(cells(), stretches, axes, frames)
def test_chain_dimensions_follow_the_affine_relations(case, lam, axis, frame):
    x, box = case
    x_new, _ = stretch(x, box, lam, axis, frame)
    ratio = math.exp(lam)
    r2 = ((x[:, -1] - x[:, 0]) ** 2).mean(axis=0)
    r2_new = ((x_new[:, -1] - x_new[:, 0]) ** 2).mean(axis=0)
    rg2 = x.var(axis=1).mean(axis=0)
    rg2_new = x_new.var(axis=1).mean(axis=0)
    scale = np.abs(x).max() ** 2 + 1.0
    for old, new in ((r2, r2_new), (rg2, rg2_new)):
        expected = old / ratio  # <R_t^2> -> <R_t^2> / Lambda
        expected[axis] = old[axis] * ratio**2  # <R_a^2> -> Lambda^2 <R_a^2>
        np.testing.assert_allclose(new, expected, rtol=1e-9, atol=1e-11 * scale)


@given(cells(), stretches, stretches, axes, frames)
def test_two_stretches_along_one_axis_add(case, first, second, axis, frame):
    x, box = case
    kwargs = {"axis": axis, "frame": frame, "max_bond": math.inf}
    step, step_box = affine.affine_stretch(x, box, first, **kwargs)
    twice, twice_box = affine.affine_stretch(step, step_box, second, **kwargs)
    once, once_box = affine.affine_stretch(x, box, first + second, **kwargs)
    scale = np.abs(x).max() * math.e**2 + 1.0
    np.testing.assert_allclose(twice, once, rtol=1e-12, atol=1e-12 * scale)
    np.testing.assert_allclose(twice_box, once_box, rtol=1e-12)


@given(cells(), stretches, axes, frames)
def test_a_stretch_is_undone_by_its_negative(case, lam, axis, frame):
    x, box = case
    there, there_box = stretch(x, box, lam, axis, frame)
    back, back_box = affine.affine_stretch(
        there, there_box, -lam, axis=axis, frame=frame, max_bond=math.inf
    )
    scale = np.abs(x).max() * math.e + 1.0
    np.testing.assert_allclose(back, x, rtol=1e-12, atol=1e-12 * scale)
    np.testing.assert_allclose(back_box, there_box if frame == "chains" else box)


@given(cells(), stretches, stretches, frames)
def test_stretches_along_different_axes_commute(case, first, second, frame):
    x, box = case
    a, a_box = stretch(*stretch(x, box, first, 0, frame), second, 2, frame)
    b, b_box = stretch(*stretch(x, box, second, 2, frame), first, 0, frame)
    scale = np.abs(x).max() * math.e**2 + 1.0
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12 * scale)
    np.testing.assert_allclose(a_box, b_box, rtol=1e-12)


@given(
    cells(),
    stretches,
    axes,
    frames,
    st.lists(st.floats(-50.0, 50.0), min_size=3, max_size=3),
)
def test_translating_the_cell_translates_the_result(case, lam, axis, frame, shift):
    x, box = case
    x_new, box_new = stretch(x, box, lam, axis, frame)
    moved, moved_box = stretch(x + np.array(shift), box, lam, axis, frame)
    # Frame cell: the whole result moves by F t. Frame chains: by t.
    factors = affine.stretch_factors(lam, axis) if frame == "cell" else np.ones(3)
    scale = (np.abs(x).max() + 50.0) * math.e
    np.testing.assert_allclose(
        moved, x_new + np.array(shift) * factors, rtol=1e-12, atol=1e-12 * scale
    )
    assert np.array_equal(moved_box, box_new)


@given(cells(), stretches, axes, frames, seeds)
def test_shifting_chains_by_periodic_images_gives_the_same_cell(
    case, lam, axis, frame, seed
):
    x, box = case
    images = np.random.default_rng(seed).integers(-3, 4, size=(len(x), 1, 3))
    kwargs = {"axis": axis, "frame": frame, "max_bond": math.inf}
    x_new, box_new = affine.affine_stretch(x, box, lam, **kwargs)
    moved, moved_box = affine.affine_stretch(x + images * box, box, lam, **kwargs)
    assert np.array_equal(moved_box, box_new)
    # The same beads, each chain displaced by whole edges of the new box.
    scale = (np.abs(x).max() + 4.0 * box.max()) * math.e
    np.testing.assert_allclose(
        moved, x_new + images * box_new, rtol=1e-12, atol=1e-12 * scale
    )


def test_a_tilted_bond_turns_and_stretches_as_the_closed_form_says():
    # A bond of length 1 at 60 degrees to z, stretched by Lambda = 1.44:
    # tan theta' = Lambda^(-3/2) tan 60 = sqrt(3) / 1.728 and
    # length^2 = Lambda^2 / 4 + 3 / (4 Lambda).
    x = np.array([[[0.0, 0.0, 0.0], [math.sqrt(0.75), 0.0, 0.5]]])
    x_new, box_new = affine.affine_stretch(x, 5.0, math.log(1.44))
    bond = x_new[0, 1] - x_new[0, 0]
    assert bond[0] / bond[2] == pytest.approx(math.sqrt(3.0) / 1.728, rel=1e-12)
    assert bond @ bond == pytest.approx(1.44**2 / 4 + 0.75 / 1.44, rel=1e-12)
    assert box_new.tolist() == pytest.approx([5 / 1.2, 5 / 1.2, 7.2], rel=1e-12)
    measured = affine.cell_measurements(x_new, box_new)
    cos2 = 1.0 / (1.0 + 3.0 / 1.728**2)
    assert measured["bond_order"] == pytest.approx(1.5 * cos2 - 0.5, rel=1e-12)
    assert measured["end_to_end_axis_fraction"] == pytest.approx(cos2, rel=1e-12)


# ----- bond order of stretched isotropic bonds -----


@given(st.floats(-2.0, 2.0, allow_nan=False, allow_subnormal=False))
@example(0.0)
@example(1e-3 / 3)  # around the switch from the series to the closed form
@example(math.log1p(affine._SERIES_BELOW) / 3)
@example(math.log1p(-affine._SERIES_BELOW) / 3)
def test_isotropic_bond_order_matches_quadrature(lam):
    mean, _ = p2_moments(lam)
    assert affine.isotropic_bond_order(lam) == pytest.approx(mean, abs=1e-12)
    assert -0.5 < affine.isotropic_bond_order(lam) < 1.0


@given(st.floats(-affine.MAX_STRETCH, affine.MAX_STRETCH), st.floats(1e-9, 1.0))
def test_isotropic_bond_order_is_bounded_and_increasing(lam, step):
    low = affine.isotropic_bond_order(lam)
    high = affine.isotropic_bond_order(min(lam + step, affine.MAX_STRETCH))
    assert -0.5 <= low <= high <= 1.0
    assert affine.isotropic_bond_order(0.0) == 0.0


def test_isotropic_bond_order_limits_and_first_order():
    # S = 3 lambda / 5 + O(lambda^2): the next term is 3 lambda^2 / 35 * 3.5.
    for lam in (1e-6, -1e-6):
        assert affine.isotropic_bond_order(lam) == pytest.approx(0.6 * lam, rel=1e-5)
    # Strong stretch: bonds along the axis; strong compression: across it.
    assert affine.isotropic_bond_order(affine.MAX_STRETCH) == pytest.approx(
        1.0, abs=1e-5
    )
    assert affine.isotropic_bond_order(-affine.MAX_STRETCH) == pytest.approx(
        -0.5, abs=1e-10
    )


@pytest.mark.parametrize("lam", [-0.6, -0.2, 0.0, 0.05, 0.2, 0.4, 1.0])
@pytest.mark.parametrize("axis", [0, 2])
def test_stretched_isotropic_bonds_have_the_closed_form_bond_order(lam, axis):
    n = 200_000
    x = isotropic_bonds(n, seed=20261208)
    x_new, _ = stretch(x, 10.0, lam, axis)
    # Independent bonds: the mean of n values of P2 has the standard error
    # sqrt(var(P2) / n), with the variance from quadrature (1/5 at lam = 0).
    _, variance = p2_moments(lam)
    error = math.sqrt(variance / n)
    measured = bond_order_tensor(x_new)[axis, axis]
    assert measured == pytest.approx(affine.isotropic_bond_order(lam), abs=4 * error)
    # The two transverse directions share the rest: Q is traceless.
    others = [k for k in range(3) if k != axis]
    for k in others:
        # P2 about a transverse axis: variance at most that of an isotropic
        # bond's range, (3/2)^2 / 4; use the bound, not a fitted number.
        assert bond_order_tensor(x_new)[k, k] == pytest.approx(
            -0.5 * affine.isotropic_bond_order(lam), abs=4 * 0.75 / math.sqrt(n)
        )


def test_isotropic_chains_gain_the_affine_share_of_r2_along_the_axis():
    # Isotropic chains have <R_a^2> = <R^2> / 3, so after the stretch
    # <R_a^2> / <R^2> = Lambda^2 / (Lambda^2 + 2 / Lambda), up to the sampling
    # error of the starting share. For one-bond chains the share is the mean
    # of cos^2 theta, variance 4/45, over n chains; the stretch multiplies
    # its error by d share' / d share <= max(Lambda^3, Lambda^-3).
    n, lam = 200_000, 0.3
    x = isotropic_bonds(n, seed=7)
    ratio = math.exp(lam)
    after = affine.cell_measurements(stretch(x, 10.0, lam)[0], 10.0)
    expected = ratio**2 / (ratio**2 + 2.0 / ratio)
    error = ratio**3 * math.sqrt(4.0 / 45.0 / n)
    assert after["end_to_end_axis_fraction"] == pytest.approx(expected, abs=4 * error)


# ----- limits -----


def test_a_bond_reaching_the_fene_limit_is_refused():
    # Straight chain along z with bonds of 1 sigma: length exp(stretch).
    x = np.zeros((1, 4, 3))
    x[0, :, 2] = np.arange(4.0)
    limit = math.log(affine.FENE_MAX_BOND)
    affine.affine_stretch(x, 20.0, limit - 1e-9)
    with pytest.raises(ValidationError, match=r"longest bond 1\.5000 .* is safe"):
        affine.affine_stretch(x, 20.0, limit + 1e-9)
    # Compression along z shortens these bonds; across the axis it is the
    # transverse bonds that grow, by exp(-stretch / 2).
    affine.affine_stretch(x, 20.0, -3.0)
    sideways = x[:, :, ::-1].copy()
    with pytest.raises(ValidationError, match=r"between 0 and -0\.8109"):
        affine.affine_stretch(sideways, 20.0, -2.0 * limit - 1e-9)
    assert affine.affine_stretch(x, 20.0, 1.0, max_bond=math.inf)[1][2] == (
        pytest.approx(20.0 * math.e)
    )
    # Nothing is checked when nothing changes.
    long = x * 2.0
    assert np.array_equal(affine.affine_stretch(long, 20.0, 0.0)[0], long)


def test_frame_chains_refuses_a_chain_that_outgrows_the_box():
    # 8 bonds of 1 sigma along z: 8 * 1.2 + 2^(1/6) = 10.72 sigma needed.
    x = np.zeros((1, 9, 3))
    x[0, :, 2] = np.arange(9.0)
    lam = math.log(1.2)
    x_new, box = affine.affine_stretch(x, 10.8, lam, frame="chains")
    assert box.tolist() == [10.8] * 3 and np.ptp(x_new[0, :, 2]) == pytest.approx(9.6)
    with pytest.raises(ValidationError, match=r"9\.6000 sigma long along z"):
        affine.affine_stretch(x, 10.7, lam, frame="chains")
    # The cell frame deforms the box with the chain, and compression along z
    # only lengthens the (zero) transverse extent.
    affine.affine_stretch(x, 10.7, lam)
    affine.affine_stretch(x, 8.0 + 1.2, -0.5, frame="chains", max_bond=math.inf)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((np.zeros((3, 3)), 5.0, 0.1), "shape"),
        ((np.zeros((2, 1, 3)), 5.0, 0.1), "shape"),
        ((np.zeros((0, 4, 3)), 5.0, 0.1), "shape"),
        ((np.full((1, 2, 3), np.nan), 5.0, 0.1), "not finite"),
        ((np.zeros((1, 2, 3)), -5.0, 0.1), "box lengths"),
        ((np.zeros((1, 2, 3)), np.ones(2), 0.1), "box lengths"),
        ((np.zeros((1, 2, 3)), 5.0, math.nan), "stretch .* got nan"),
        ((np.zeros((1, 2, 3)), 5.0, math.inf), "stretch .* got inf"),
        ((np.zeros((1, 2, 3)), 5.0, 10.5), "stretch .* got 10.5"),
        ((np.zeros((1, 2, 3)), 5.0, "0.1"), "real number, got '0.1'"),
        ((np.zeros((1, 2, 3)), 5.0, True), "real number, got True"),
    ],
)
def test_affine_stretch_names_the_bad_argument(arguments, message):
    with pytest.raises(ValidationError, match=message):
        affine.affine_stretch(*arguments)


def test_options_are_validated():
    x = np.zeros((1, 2, 3))
    x[0, 1, 2] = 1.0
    with pytest.raises(ValidationError, match="axis must be 0, 1 or 2, got 3"):
        affine.affine_stretch(x, 5.0, 0.1, axis=3)
    with pytest.raises(ValidationError, match="axis must be 0, 1 or 2, got -1"):
        affine.cell_measurements(x, 5.0, axis=-1)
    with pytest.raises(ValidationError, match=r"frame .* got 'chain'"):
        affine.affine_stretch(x, 5.0, 0.1, frame="chain")
    with pytest.raises(ValidationError, match="max_bond must be positive, got 0"):
        affine.affine_stretch(x, 5.0, 0.1, max_bond=0.0)
    with pytest.raises(ValidationError, match="axis"):
        affine.stretch_factors(0.1, axis=True)
    with pytest.raises(ValidationError, match="stretch"):
        affine.isotropic_bond_order(math.nan)
    with pytest.raises(ValidationError, match="shape"):
        affine.bond_length_range(np.zeros((4, 3)))


# ----- measurements -----


@given(cells(), axes)
def test_cell_measurements_match_a_loop_over_bonds_and_chains(case, axis):
    x, box = case
    measured = affine.cell_measurements(x, box, axis)
    p2, lengths, r2, r2_axis = [], [], [], []
    for chain in x:
        for a, b in itertools.pairwise(chain):
            length = math.sqrt(sum((b - a) ** 2))
            lengths.append(length)
            p2.append(1.5 * ((b - a)[axis] / length) ** 2 - 0.5)
        r2.append(sum((chain[-1] - chain[0]) ** 2))
        r2_axis.append((chain[-1] - chain[0])[axis] ** 2)
    assert measured["bond_order"] == pytest.approx(np.mean(p2), abs=1e-12)
    assert -0.5 - 1e-12 <= measured["bond_order"] <= 1.0 + 1e-12
    assert measured["shortest_bond"] == pytest.approx(min(lengths), rel=1e-12)
    assert measured["longest_bond"] == pytest.approx(max(lengths), rel=1e-12)
    assert affine.bond_length_range(x) == (
        measured["shortest_bond"],
        measured["longest_bond"],
    )
    assert measured["mean_square_end_to_end"] == pytest.approx(np.mean(r2), rel=1e-12)
    assert measured["end_to_end_axis_fraction"] == pytest.approx(
        np.mean(r2_axis) / np.mean(r2), abs=1e-12
    )
    extents = [max(np.ptp(chain[:, k]) for chain in x) for k in range(3)]
    assert measured["max_chain_extent"] == pytest.approx(extents, rel=1e-12)
    assert sum(measured["bond_order_eigenvalues"]) == pytest.approx(0.0, abs=1e-12)
    assert measured["box_lengths"] == box.tolist()


# ----- command line -----


@pytest.fixture
def replica(tmp_path):
    """A small replica directory as build_melt writes it (bonds 0.965 sigma)."""
    command = [sys.executable, "-m", "polyequil.melts.cell.build_melt", str(tmp_path)]
    command += ["--n-beads", "10", "--n-chains", "300", "--kappa", "1.5"]
    command += ["--root-seed", "7", "--start-kuhn-length"]
    subprocess.run(command, check=True, capture_output=True)
    return tmp_path


def sections(path):
    """Split a data file into its header, Atoms lines and the rest."""
    lines = path.read_text().split("\n")
    start, end = lines.index("Atoms # angle") + 2, lines.index("Bonds") - 1
    return lines[:start], lines[start:end], lines[end:]


@pytest.mark.parametrize("axis", ["z", "x"])
def test_the_command_deforms_the_cell_and_records_it(replica, axis, capsys):
    original = (replica / "initial.data").read_bytes()
    x, box, _ = read_cell(replica / "initial.data")
    before = json.loads((replica / "seeds.json").read_text())
    affine.main([str(replica), "--stretch", "0.2", "--axis", axis])
    assert "affine stretch 0.2 along " + axis in capsys.readouterr().out
    assert (replica / "initial_undeformed.data").read_bytes() == original

    k = "xyz".index(axis)
    expected, expected_box = affine.affine_stretch(
        x.reshape(300, 10, 3), box, 0.2, axis=k
    )
    x_new, box_new, data = read_cell(replica / "initial.data")
    assert np.array_equal(box_new, expected_box)  # written with repr: exact
    # Positions are printed with 10 decimals: half a unit of the last one,
    # plus the round-off of adding the image shift back.
    scale = np.abs(expected).max()
    np.testing.assert_allclose(
        x_new, expected.reshape(-1, 3), rtol=0, atol=0.5e-10 + 4 * EPS * scale
    )
    assert np.all((data.positions >= 0.0) & (data.positions < box_new))
    assert np.any(data.images != 0)
    _, images = wrap(expected.reshape(-1, 3), expected_box)
    assert np.array_equal(data.images, images)
    # Topology: only the box lines and the Atoms lines differ from the original.
    head, atoms, rest = sections(replica / "initial.data")
    old_head, old_atoms, old_rest = sections(replica / "initial_undeformed.data")
    assert rest == old_rest and len(atoms) == len(old_atoms) == 3000
    assert [line.split()[:3] for line in atoms] == [
        line.split()[:3] for line in old_atoms
    ]
    changed = [i for i, (a, b) in enumerate(zip(head, old_head, strict=True)) if a != b]
    assert changed == [9, 10, 11]

    seeds_now = json.loads((replica / "seeds.json").read_text())
    record = seeds_now.pop("affine")
    assert seeds_now.pop("box_lengths") == expected_box.tolist()
    assert "box_length" not in seeds_now and "box_length" in before
    del before["box_lengths"], before["box_length"]
    assert seeds_now == before  # everything else is as build_melt wrote it
    assert record["stretch"] == 0.2 and record["axis"] == axis
    assert record["frame"] == "cell" and record["max_bond"] == 1.5
    assert record["stretch_ratio"] == pytest.approx(math.exp(0.2))
    assert record["factors"] == affine.stretch_factors(0.2, k).tolist()
    assert record["undeformed"] == "initial_undeformed.data"
    assert record["bond_order_if_isotropic"] == affine.isotropic_bond_order(0.2)
    assert record["before"] == affine.cell_measurements(
        x.reshape(300, 10, 3), box, k
    ) | {"min_box_edge_over_rg_estimate": box.min() / before["rg_estimate"]}
    old, new = record["before"], record["after"]
    assert new["box_lengths"] == expected_box.tolist()
    assert np.prod(new["box_lengths"]) == pytest.approx(np.prod(box), rel=8 * EPS)
    assert old["shortest_bond"] == pytest.approx(0.965, abs=1e-9)
    assert old["longest_bond"] == pytest.approx(0.965, abs=1e-9)
    assert 0.965 * math.exp(-0.1) <= new["shortest_bond"] < new["longest_bond"]
    assert new["longest_bond"] <= 0.965 * math.exp(0.2) * (1 + 1e-12)
    assert new["bond_order"] > old["bond_order"]
    assert new["end_to_end_axis_fraction"] > old["end_to_end_axis_fraction"]
    # Exact affine relation between the recorded chain sizes:
    # R^2' = R^2 (f Lambda^2 + (1 - f) / Lambda), f the share along the axis.
    share, ratio = old["end_to_end_axis_fraction"], math.exp(0.2)
    assert new["mean_square_end_to_end"] == pytest.approx(
        old["mean_square_end_to_end"] * (share * ratio**2 + (1 - share) / ratio),
        rel=1e-12,
    )
    assert new["end_to_end_axis_fraction"] == pytest.approx(
        share * ratio**2 / (share * ratio**2 + (1 - share) / ratio), rel=1e-12
    )


def test_zero_stretch_rewrites_the_same_file(replica):
    original = (replica / "initial.data").read_bytes()
    affine.main([str(replica), "--stretch", "0"])
    assert (replica / "initial.data").read_bytes() == original
    seeds_now = json.loads((replica / "seeds.json").read_text())
    assert seeds_now["affine"]["before"] == seeds_now["affine"]["after"]
    assert seeds_now["affine"]["bond_order_if_isotropic"] == 0.0
    assert seeds_now["box_length"] == seeds_now["box_lengths"][0]


def test_frame_chains_keeps_the_box_and_the_chain_centres(replica):
    x, box, _ = read_cell(replica / "initial.data")
    affine.main([str(replica), "--stretch", "0.1", "--frame", "chains"])
    x_new, box_new, _ = read_cell(replica / "initial.data")
    assert np.array_equal(box_new, box)
    centres = x.reshape(300, 10, 3).mean(axis=1)
    np.testing.assert_allclose(
        x_new.reshape(300, 10, 3).mean(axis=1), centres, rtol=0, atol=1e-9
    )
    seeds_now = json.loads((replica / "seeds.json").read_text())
    assert (
        seeds_now["box_length"] == box[0] and seeds_now["box_lengths"] == box.tolist()
    )
    assert seeds_now["affine"]["frame"] == "chains"


def refused(replica, *arguments):
    """Run the command as a child process, which must exit with a usage error."""
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.cell.affine",
        str(replica),
        *arguments,
    ]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 2, done.stderr
    return done.stderr


def test_the_command_refuses_to_run_twice_or_after_make_protocol(replica):
    seeds_path = replica / "seeds.json"
    built = seeds_path.read_text()
    seeds_path.write_text(json.dumps(json.loads(built) | {"protocol_parameters": {}}))
    assert "make_protocol has already run" in refused(replica, "--stretch", "0.1")
    seeds_path.write_text(json.dumps(json.loads(built) | {"alignment": 0.3}))
    assert "built with --alignment 0.3" in refused(replica, "--stretch", "0.1")
    assert not (replica / "initial_undeformed.data").exists()
    seeds_path.write_text(built)

    command = [sys.executable, "-m", "polyequil.melts.cell.affine", str(replica)]
    subprocess.run([*command, "--stretch", "0.1"], check=True, capture_output=True)
    deformed = (replica / "initial.data").read_bytes()
    assert "already deformed" in refused(replica, "--stretch", "0.1")
    assert "already deformed" in refused(replica, "--stretch", "0")
    assert (replica / "initial.data").read_bytes() == deformed


def test_the_command_refuses_a_broken_bond_and_leaves_the_replica_alone(replica):
    files = {path.name: path.read_bytes() for path in replica.iterdir()}
    # 0.965 exp(0.45) = 1.513 > 1.5; some bond of 2700 lies close to the axis.
    message = refused(replica, "--stretch", "0.45")
    assert "not below max_bond = 1.5" in message and "0.4411 is safe" in message
    assert "required" in refused(replica)
    assert {path.name: path.read_bytes() for path in replica.iterdir()} == files
    # The same stretch with a higher limit goes through and warns about the
    # box only if it is now short of 3 R_g.
    affine.main([str(replica), "--stretch", "0.45", "--max-bond", "1.6"])
    record = json.loads((replica / "seeds.json").read_text())["affine"]
    assert 1.5 < record["after"]["longest_bond"] < 1.6


def test_regression_D368_axis_must_be_an_int():
    """D-368: axis=1.0 passed the check (1.0 in (0, 1, 2)), then indexing raised."""
    with pytest.raises(ValidationError, match=r"axis must be 0, 1 or 2, got 1\.0"):
        affine.stretch_factors(0.1, axis=1.0)
    with pytest.raises(ValidationError, match=r"axis must be 0, 1 or 2, got 1\.0"):
        check_options(windows=[(1, 10)], replicas=[8, 16], axis=1.0)
    with pytest.raises(ValidationError, match=r"axis must be 0, 1 or 2, got 1\.0"):
        AnalysedSet((0.0, 1.0), 0.01, 6, 1, (6.0, 6.0, 6.0), axis=1.0)


@given(st.sampled_from([0.0, 1.0, 2.0, np.float64(1.0), True, False]))
@example(1.0)
def test_stretch_factors_refuse_an_axis_that_is_not_an_int(axis):
    with pytest.raises(ValidationError, match="axis must be 0, 1 or 2"):
        affine.stretch_factors(0.1, axis=axis)
