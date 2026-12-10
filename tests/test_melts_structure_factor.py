"""Tests of the low-q structure factor diagnostic of polyequil.melts.cell.prepack.

References: a brute-force double loop over beads and wavevectors, the function
as it was before non-cubic boxes (cubic boxes must keep its numbers), a perfect
lattice (T2), the ideal gas (T1) and a density wave along z whose amplitude is
a Bessel function.
"""

import itertools
import json
import math
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy.special import jv

from polyequil.errors import ValidationError
from polyequil.melts.cell import _data, prepack

EPS = float(np.finfo(np.float64).eps)
CUBIC_KEYS = ["n_squared", "q", "S"]
ORTHORHOMBIC_KEYS = [*CUBIC_KEYS, "q_axial", "q_transverse", "n_modes"]
# The cell of aligned rods of 200 beads that build_melt makes (sigma).
ROD_BOX = np.array([23.09, 23.09, 194.15])

seeds = st.integers(0, 2**32 - 1)
# Edges on a grid of 0.1 sigma, so that two edges are either exactly equal or
# differ by far more than SHELL_RELATIVE_TOLERANCE: the grouping is then
# unambiguous and the brute-force reference can group on exact equality.
edges = st.integers(5, 500).map(lambda tenths: tenths / 10.0)
boxes = st.one_of(
    st.tuples(edges, edges, edges),
    st.tuples(edges, edges).map(lambda pair: (pair[0], pair[0], pair[1])),
    edges.map(lambda edge: (edge, edge, edge)),
).map(np.array)
# L_x = L_y < L_z, the shape of build_melt's aligned cells
long_boxes = st.tuples(edges, edges).map(
    lambda pair: np.array([pair[0], pair[0], pair[0] + pair[1]])
)


def chains(seed, lengths, n_chains=4, n_beads=5):
    """Random beads, shape (n_chains, n_beads, 3), from two boxes below to three up."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-2.0, 3.0, (n_chains, n_beads, 3)) * lengths


def rounding(x, lengths):
    """Bound on the round-off difference between two evaluations of S.

    A phase q.r_j is at most phi = 2 pi sum_a max|x_a| / L_a and carries a
    relative error of a few eps (4 eps allowed), so the amplitude A of N beads
    is off by at most 4 N eps phi and S = |A|^2 / N, with |A| <= N, by
    8 N eps phi. Two evaluations differ by twice that; the 1 covers the sums.
    """
    flat = np.asarray(x).reshape(-1, 3)
    phase = 2.0 * np.pi * float((np.abs(flat).max(axis=0) / lengths).sum())
    return 16.0 * len(flat) * EPS * (1.0 + phase)


def brute_force_groups(x, lengths):
    """S(q) of every group by a double loop over the 26 wavevectors and the beads.

    Groups are told apart on the wavevector itself: |n|^2 in a cubic box,
    (|n_z|, q_x^2 + q_y^2) in any other, listed across z first, each block by
    increasing |q|.
    """
    flat = x.reshape(-1, 3)
    cubic = lengths[0] == lengths[1] == lengths[2]
    values = {}
    for n in itertools.product((-1, 0, 1), repeat=3):
        if n == (0, 0, 0):
            continue
        q = [2.0 * math.pi * n[a] / lengths[a] for a in range(3)]
        real = imaginary = 0.0
        for r in flat:
            phase = q[0] * r[0] + q[1] * r[1] + q[2] * r[2]
            real += math.cos(phase)
            imaginary += math.sin(phase)
        transverse = q[0] ** 2 + q[1] ** 2
        key = (0, sum(c * c for c in n)) if cubic else (abs(n[2]), transverse)
        entry = values.setdefault(key, {"n": n, "q": q, "S": []})
        entry["S"].append((real**2 + imaginary**2) / len(flat))
    groups = []
    for key in sorted(values):
        n, q, s = (values[key][name] for name in ("n", "q", "S"))
        group = {
            "n_squared": sum(c * c for c in n),
            "q": math.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2),
            "S": sum(s) / len(s),
        }
        if not cubic:
            group["q_axial"] = abs(q[2])
            group["q_transverse"] = math.hypot(q[0], q[1])
            group["n_modes"] = len(s) // 2  # q and -q are one mode
        groups.append(group)
    return groups


def previous_shell_structure_factor(x, box):
    """Return what shell_structure_factor returned before non-cubic boxes existed."""
    flat = x.reshape(-1, 3)
    n = np.array(
        [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    )
    n = n[n.any(axis=1)]
    q = 2 * np.pi * n / _data.box_lengths(box)
    s = np.abs(np.exp(1j * (flat @ q.T)).sum(axis=0)) ** 2 / len(flat)
    n2 = (n**2).sum(axis=1)
    return [
        {
            "n_squared": k,
            "q": float(np.linalg.norm(q[n2 == k], axis=1).mean()),
            "S": float(s[n2 == k].mean()),
        }
        for k in (1, 2, 3)
    ]


def assert_same_groups(groups, reference, atol):
    """Compare two lists of groups: the same keys, wavevectors and S within atol."""
    assert [list(group) for group in groups] == [list(group) for group in reference]
    for group, expected in zip(groups, reference, strict=True):
        for key, value in expected.items():
            if key in ("n_squared", "n_modes"):
                assert group[key] == value and isinstance(group[key], int)
            elif key == "S":
                assert group[key] == pytest.approx(value, abs=atol)
            else:
                assert group[key] == pytest.approx(value, rel=1e-12, abs=1e-300)


def lattice(sites, lengths, offset=0.0):
    """Return a lattice of sites[a] equally spaced points along edge a, as one chain."""
    return (np.array(list(np.ndindex(*sites))) * (lengths / sites) + offset)[None]


# ============================================================
# ORACLE AND THE PREVIOUS BEHAVIOUR
# ============================================================


@given(seeds, boxes, st.integers(1, 4), st.integers(1, 6))
@example(1, (23.09, 23.09, 194.15), 4, 5)  # D-012: the cell of straight chains
def test_shell_structure_factor_matches_a_brute_force_double_loop(
    seed, lengths, n_chains, n_beads
):
    x = chains(seed, lengths, n_chains, n_beads)
    groups = prepack.shell_structure_factor(x, lengths)
    atol = rounding(x, lengths)
    assert_same_groups(groups, brute_force_groups(x, lengths), atol)
    # bounds: 0 <= S <= N, the upper one to round-off
    assert all(0.0 <= group["S"] <= x.size // 3 + atol for group in groups)


@given(seeds, edges, st.integers(1, 4), st.integers(1, 6))
def test_a_cubic_box_gives_the_previous_shells_and_values(
    seed, edge, n_chains, n_beads
):
    lengths = np.full(3, edge)
    x = chains(seed, lengths, n_chains, n_beads)
    previous = previous_shell_structure_factor(x, edge)
    for box in (edge, lengths):
        groups = prepack.shell_structure_factor(x, box)
        assert [list(group) for group in groups] == [CUBIC_KEYS] * 3
        assert_same_groups(groups, previous, rounding(x, lengths))


def test_cubic_shells_are_the_three_lowest_of_q_equal_2_pi_n_over_l():
    x = chains(3, np.full(3, 8.0))
    groups = prepack.shell_structure_factor(x, 8.0)
    assert [group["n_squared"] for group in groups] == [1, 2, 3]
    assert [group["q"] for group in groups] == pytest.approx(
        [2 * np.pi * math.sqrt(k) / 8.0 for k in (1, 2, 3)], rel=1e-12
    )


# ============================================================
# GROUPS OF A BOX THAT IS NOT CUBIC
# ============================================================


def test_regression_D012_shell_groups_hold_wavevectors_of_one_length():
    # The old |n|^2 = 1 "shell" of this box mixed q = 0.032 and q = 0.272.
    groups = prepack.shell_structure_factor(chains(1, ROD_BOX), ROD_BOX)
    assert [list(group) for group in groups] == [ORTHORHOMBIC_KEYS] * 5
    across, along = 2 * np.pi / ROD_BOX[0], 2 * np.pi / ROD_BOX[2]
    expected = [  # n_squared, q_axial, q_transverse, n_modes: across z first
        (1, 0.0, across, 2),
        (2, 0.0, math.sqrt(2) * across, 2),
        (1, along, 0.0, 1),
        (2, along, across, 4),
        (3, along, math.sqrt(2) * across, 4),
    ]
    for group, (n_squared, q_axial, q_transverse, n_modes) in zip(
        groups, expected, strict=True
    ):
        assert (group["n_squared"], group["n_modes"]) == (n_squared, n_modes)
        assert group["q_axial"] == pytest.approx(q_axial, rel=1e-12)
        assert group["q_transverse"] == pytest.approx(q_transverse, rel=1e-12)
        assert group["q"] == pytest.approx(math.hypot(q_axial, q_transverse))
    assert [round(group["q"], 3) for group in groups] == [
        0.272,
        0.385,
        0.032,
        0.274,
        0.386,
    ]


def test_three_different_edges_give_seven_groups_of_one_mode_family_each():
    lengths = np.array([8.0, 10.0, 20.0])
    groups = prepack.shell_structure_factor(chains(2, lengths), lengths)
    assert [group["n_modes"] for group in groups] == [1, 1, 2, 1, 2, 2, 4]
    assert [group["q_axial"] > 0.0 for group in groups] == [False] * 3 + [True] * 4
    # the first entry is the longest wavelength across z: along y, the longer edge
    assert groups[0]["q"] == pytest.approx(2 * np.pi / 10.0, rel=1e-12)
    assert groups[3]["q"] == pytest.approx(2 * np.pi / 20.0, rel=1e-12)


@given(seeds, boxes)
def test_groups_are_ordered_across_z_first_and_by_increasing_q(seed, lengths):
    groups = prepack.shell_structure_factor(chains(seed, lengths), lengths)
    if len(groups) == 3:  # cubic
        order = [group["q"] for group in groups]
    else:
        order = [(group["q_axial"], group["q"]) for group in groups]
        assert groups[0]["q_axial"] == 0.0
        assert groups[0]["q"] == pytest.approx(2 * np.pi / max(lengths[:2]), rel=1e-12)
    assert order == sorted(order) and len(set(order)) == len(order)


# ============================================================
# EXACT REFERENCES
# ============================================================


@given(
    st.tuples(st.integers(2, 5), st.integers(2, 5), st.integers(2, 5)),
    boxes,
    st.floats(-20.0, 20.0),
)
def test_a_lattice_has_no_density_mode_below_its_first_bragg_peak(
    sites, lengths, offset
):
    # T2: at least two sites per edge put the first Bragg peak at |n_a| >= 2.
    x = lattice(sites, lengths, offset)
    for group in prepack.shell_structure_factor(x, lengths):
        assert group["S"] == pytest.approx(0.0, abs=rounding(x, lengths))


def test_one_layer_of_sites_along_z_is_a_bragg_peak_of_the_axial_group_only():
    # T2: with one site along z every n = (0, 0, n_z) is a reciprocal-lattice
    # vector, where S = N; any n_x or n_y of +-1 is still off the lattice.
    lengths = np.array([6.0, 6.0, 15.0])
    x = lattice((4, 4, 1), lengths)
    groups = prepack.shell_structure_factor(x, lengths)
    axial = [group["q_transverse"] == 0.0 for group in groups]
    assert axial == [False, False, True, False, False]
    assert [group["S"] for group in groups] == pytest.approx(
        [0.0, 0.0, 16.0, 0.0, 0.0], abs=rounding(x, lengths)
    )


@pytest.mark.parametrize(
    "box", [8.0, np.array([9.0, 9.0, 21.0]), np.array([7.0, 9.0, 21.0])]
)
def test_an_ideal_gas_has_s_equal_1_in_every_group(box):
    # T1. For N uniform points and a mode q != 0, S has mean 1 and variance
    # 1 - 1/N exactly, and two modes q != +-q' are uncorrelated, so the mean
    # of a group of m modes over R cells has standard error
    # sqrt((1 - 1/N) / (m R)). Five standard errors are allowed.
    n_points, n_cells = 100, 400
    lengths = _data.box_lengths(box)
    rng = np.random.default_rng(20261208)
    cells = [
        prepack.shell_structure_factor(rng.uniform(0.0, lengths, (1, n_points, 3)), box)
        for _ in range(n_cells)
    ]
    for index, group in enumerate(cells[0]):
        n_modes = group.get("n_modes", {1: 3, 2: 6, 3: 4}[group["n_squared"]])
        error = math.sqrt((1.0 - 1.0 / n_points) / (n_modes * n_cells))
        mean = float(np.mean([cell[index]["S"] for cell in cells]))
        assert mean == pytest.approx(1.0, abs=5.0 * error)


@given(long_boxes, st.integers(2, 4), st.floats(0.01, 1.0))
def test_a_density_wave_along_z_shows_in_the_axial_group_only(lengths, sites, depth):
    # Layers at z_j = L_z (t_j + depth sin t_j) / 2 pi, t_j = 2 pi j / 32, each a
    # square lattice in x and y. By the Jacobi-Anger expansion the amplitude at
    # n = (0, 0, 1) is -N J_1(depth) (the next term, J_31(depth) < 1e-40, is
    # dropped), so S = N J_1(depth)^2. Every other group has n_x or n_y = +-1,
    # where the lattice of each layer cancels exactly.
    layers = 32
    t = 2.0 * np.pi * np.arange(layers) / layers
    z = lengths[2] * (t + depth * np.sin(t)) / (2.0 * np.pi)
    grid = np.arange(sites) * lengths[0] / sites
    x = np.array([(a, b, c) for a in grid for b in grid for c in z])[None]
    n = sites * sites * layers
    for group in prepack.shell_structure_factor(x, lengths):
        on_axis = group["q_transverse"] == 0.0
        expected = n * float(jv(1, depth)) ** 2 if on_axis else 0.0
        assert group["S"] == pytest.approx(
            expected, rel=1e-12, abs=rounding(x, lengths)
        )
    # in a cubic box of the same beads the wave is diluted over three axes
    cubic = np.full(3, lengths[0])
    x[..., 2] *= cubic[2] / lengths[2]
    lowest = prepack.shell_structure_factor(x, cubic)[0]["S"]
    assert lowest == pytest.approx(
        n * float(jv(1, depth)) ** 2 / 3.0, rel=1e-12, abs=rounding(x, cubic)
    )


# ============================================================
# INVARIANCE
# ============================================================


@given(seeds, boxes, st.tuples(*[st.floats(-100.0, 100.0)] * 3))
def test_shell_structure_factor_is_invariant_under_translation(seed, lengths, shift):
    x = chains(seed, lengths)
    moved = x + np.array(shift)
    assert_same_groups(
        prepack.shell_structure_factor(moved, lengths),
        prepack.shell_structure_factor(x, lengths),
        rounding(x, lengths) + rounding(moved, lengths),
    )


@given(seeds, boxes, seeds)
def test_shell_structure_factor_is_invariant_under_whole_box_shifts(
    seed, lengths, image_seed
):
    x = chains(seed, lengths)
    images = np.random.default_rng(image_seed).integers(-3, 4, x.shape)
    moved = x + images * lengths  # every bead by its own whole number of boxes
    assert_same_groups(
        prepack.shell_structure_factor(moved, lengths),
        prepack.shell_structure_factor(x, lengths),
        rounding(x, lengths) + rounding(moved, lengths),
    )


# ============================================================
# ERROR CONTRACT
# ============================================================


@pytest.mark.parametrize(
    "box", [-1.0, 0.0, math.inf, [4.0, 4.0], [4.0, 4.0, math.nan], [4.0, -4.0, 9.0]]
)
def test_shell_structure_factor_refuses_a_bad_box(box):
    with pytest.raises(ValidationError, match="box lengths"):
        prepack.shell_structure_factor(np.zeros((1, 2, 3)), np.array(box))


@pytest.mark.parametrize("shape", [(2, 5, 2), (0, 5, 3), (3, 0, 3), (6,), ()])
def test_shell_structure_factor_refuses_positions_that_are_not_beads(shape):
    with pytest.raises(ValidationError, match=re_escape(f"shape {shape}")):
        prepack.shell_structure_factor(np.zeros(shape), 4.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_shell_structure_factor_refuses_positions_that_are_not_finite(bad):
    x = np.zeros((1, 2, 3))
    x[0, 1, 2] = bad
    with pytest.raises(ValidationError, match="positions"):
        prepack.shell_structure_factor(x, 4.0)


def re_escape(text):
    """Escape the parentheses of a shape for pytest.raises(match=...)."""
    return text.replace("(", r"\(").replace(")", r"\)")


# ============================================================
# COMMAND LINE: WHAT IS RECORDED AND PRINTED
# ============================================================


def prepacked(tmp_path, *extra):
    """Build 200 chains of 20 beads with build_melt and pre-pack them."""
    command = [sys.executable, "-m", "polyequil.melts.cell.build_melt", str(tmp_path)]
    command += ["--n-beads", "20", "--n-chains", "200", "--kappa", "1.5"]
    subprocess.run([*command, "--root-seed", "7", *extra], check=True)
    command = [sys.executable, "-m", "polyequil.melts.cell.prepack", str(tmp_path)]
    command += ["--method", "gamers_style"]
    done = subprocess.run(command, check=True, capture_output=True, text=True)
    record = json.loads((tmp_path / "seeds.json").read_text())["prepack"]
    return done.stdout, record


def recomputed(tmp_path, name):
    """Return the groups of a data file of the replica, and its print-out error.

    initial.data holds 10 decimals, so a coordinate is off by at most 5e-11
    sigma and a phase q.r, |n_a| <= 1, by 2 pi 5e-11 sum_a 1 / L_a; S, with
    |A| <= N, then moves by at most 2 N times that (see rounding).
    """
    flat, box, _ = _data.read_cell(tmp_path / name)
    printed = 2.0 * len(flat) * 2.0 * np.pi * 5e-11 * float((1.0 / box).sum())
    return prepack.shell_structure_factor(flat, box), printed + rounding(flat, box)


def test_prepack_records_and_prints_the_transverse_group_of_an_aligned_cell(tmp_path):
    stdout, record = prepacked(tmp_path, "--alignment", "1")
    before, after = record["structure_factor_before"], record["structure_factor_after"]
    # main() read "before" from the file kept as initial_unpacked.data
    assert before == recomputed(tmp_path, "initial_unpacked.data")[0]
    assert_same_groups(after, *recomputed(tmp_path, "initial.data"))
    assert [list(group) for group in before] == [ORTHORHOMBIC_KEYS] * 5
    assert before[0]["q_axial"] == 0.0 and before[0]["n_squared"] == 1
    assert after[0]["S"] < before[0]["S"]
    assert stdout.rstrip().endswith(
        f"S(q) at the lowest q perpendicular to z (q = {before[0]['q']:.3f}) "
        f"{before[0]['S']:.3f} -> {after[0]['S']:.3f}"
    )
    # Rods that span the box have no density wave along z, packed or not: the
    # old shell average hid that the whole signal is transverse.
    axial = next(group for group in before if group["q_transverse"] == 0.0)
    assert axial["S"] < 1e-2 < 1.0 < before[0]["S"]


def test_prepack_records_and_prints_the_lowest_shell_of_a_cubic_cell(tmp_path):
    stdout, record = prepacked(tmp_path)
    before, after = record["structure_factor_before"], record["structure_factor_after"]
    # main() read "before" from the file kept as initial_unpacked.data
    assert before == recomputed(tmp_path, "initial_unpacked.data")[0]
    assert_same_groups(after, *recomputed(tmp_path, "initial.data"))
    assert [list(group) for group in before] == [CUBIC_KEYS] * 3
    assert [group["n_squared"] for group in before] == [1, 2, 3]
    assert stdout.rstrip().endswith(
        f"lowest-shell S(q) {before[0]['S']:.3f} -> {after[0]['S']:.3f}"
    )
