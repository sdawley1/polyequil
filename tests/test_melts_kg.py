"""Tests of the Kremer-Grest preparation modules (polyequil.melts).

The tests marked ``lammps`` run every protocol end to end and need ``lmp`` on
PATH.
"""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from polyequil import _run
from polyequil.errors import FormatError, ValidationError
from polyequil.melts import driver
from polyequil.melts.cell import _data, build_melt, make_protocol, prepack
from polyequil.melts.models import grest, kg
from tests import conftest
from tests.conftest import PROTOCOLS, STAGES, fake_lammps, signal_at_lammps_call
from tests.strategies import (
    calls_among_replicas,
    locked_replicas,
    unreadable_checkpoints,
)

TABLE_FILES = ("gamers.in", "svaneborg2016.in", "auhl2003.in")
PROTOCOL_FILES = ("fast_pushoff.in", "bruteforce.in", "21step.in", *TABLE_FILES)
kappas = st.floats(-1.0, 5.0)


def cell(tmp_path, *extra, kuhn=True, kappa=1.5, n_chains=40, n_beads=20, seed=7):
    """Build a small replica directory with build_melt and return it."""
    command = [sys.executable, "-m", "polyequil.melts.cell.build_melt", str(tmp_path)]
    command += ["--n-beads", str(n_beads), "--kappa", str(kappa)]
    command += ["--n-chains", str(n_chains)] if n_chains else []
    command += ["--root-seed", str(seed), *map(str, extra)]
    command += ["--start-kuhn-length"] if kuhn else []
    subprocess.run(command, check=True, capture_output=True)
    return tmp_path


def bond_order_about_z(x):
    """<P2(cos theta_z)> over the bonds of x, shape (n_chains, n_beads, 3)."""
    bonds = np.diff(x, axis=1).reshape(-1, 3)
    cos2 = bonds[:, 2] ** 2 / (bonds**2).sum(axis=1)
    return float((1.5 * cos2 - 0.5).mean())


def bond_order_eigenvalues(x):
    """Eigenvalues of <(3 u u - I) / 2> over the bonds of x, bond by bond."""
    q = np.zeros((3, 3))
    bonds = np.diff(x, axis=1).reshape(-1, 3)
    for bond in bonds:
        u = bond / math.sqrt(bond @ bond)
        q += (3.0 * np.outer(u, u) - np.eye(3)) / 2.0
    return np.linalg.eigvalsh(q / len(bonds))


# ----- build_melt -----


def test_kuhn_length_reference():
    # eqs. 8, 56, 57 at kappa = 0: l_b + 0.77 (tanh(0.16) + 1)
    assert build_melt.kuhn_length(0.0) == pytest.approx(
        0.965 + 0.77 * (math.tanh(0.16) + 1.0), abs=1e-12
    )


@given(kappas, kappas)
def test_bare_kuhn_ratio_is_monotonic(a, b):
    low, high = sorted((a, b))
    assert build_melt.bare_kuhn_ratio(low) <= build_melt.bare_kuhn_ratio(high) + 1e-6


@given(kappas)
def test_phantom_kappa_matches_the_melt_kuhn_length(kappa):
    target = build_melt.kuhn_length(kappa) / build_melt.MELT_MEAN_BOND_LENGTH
    assert build_melt.bare_kuhn_ratio(build_melt.phantom_kappa(kappa)) == (
        pytest.approx(target, abs=1e-6)
    )


def test_phantom_kappa_rejects_non_finite():
    with pytest.raises(ValidationError, match="finite"):
        build_melt.phantom_kappa(math.inf)


@given(st.floats(0.05, 8.0))
@settings(max_examples=20, deadline=None)
def test_boltzmann_cosines_have_the_langevin_mean(kappa_tilde):
    c = build_melt.sample_bond_cosines(np.random.default_rng(1), kappa_tilde, 200_000)
    exact = 1.0 / math.tanh(kappa_tilde) - 1.0 / kappa_tilde
    assert np.all(np.abs(c) <= 1.0)
    assert c.mean() == pytest.approx(exact, abs=6 * c.std() / math.sqrt(len(c)))


@given(st.integers(0, 2**32 - 1), st.floats(-1.0, 1.0))
def test_tilt_bonds_gives_unit_bonds_at_the_angle(seed, c):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(8, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    new = build_melt.tilt_bonds(u, c, rng.uniform(0.0, 2.0 * np.pi, size=(8, 1)))
    assert np.allclose(np.linalg.norm(new, axis=-1), 1.0)
    assert np.allclose((new * u).sum(axis=-1), c, atol=1e-7)


@pytest.mark.parametrize("distribution", build_melt.ANGLE_DISTRIBUTIONS)
def test_kuhn_length_walks_have_the_exact_internal_distances(distribution):
    kappa, n_beads, n_chains = 1.5, 30, 20_000
    sampler, record = build_melt.bond_cosine_sampler(distribution, kappa)
    x = build_melt.kuhn_length_walks(
        np.random.default_rng(3), n_chains, n_beads, 50.0, sampler
    )
    c, lb = record["mean_cos_theta"], build_melt.MELT_MEAN_BOND_LENGTH
    for n in (1, 2, 10, n_beads - 1):
        r2 = ((x[:, n] - x[:, 0]) ** 2).sum(axis=-1)
        exact = (
            n * lb**2 * ((1 + c) / (1 - c) - 2 * c * (1 - c**n) / (n * (1 - c) ** 2))
        )
        assert r2.mean() == pytest.approx(
            exact, abs=5 * r2.std() / math.sqrt(n_chains) + 1e-9
        )


def test_min_chains_meets_both_rules():
    n = build_melt.min_chains(50, 1.5, 0.85)
    box = (n * 50 / 0.85) ** (1 / 3)
    assert n * 50 >= build_melt.MIN_BEADS
    assert box >= build_melt.BOX_PER_RG * build_melt.rg_estimate(50, 1.5)
    with pytest.raises(ValidationError, match="density"):
        build_melt.min_chains(50, 1.5, -0.85)


box_edges = st.floats(3.0, 30.0)


@given(
    st.integers(0, 2**32 - 1),
    st.one_of(box_edges, st.tuples(box_edges, box_edges, box_edges).map(np.array)),
)
@settings(max_examples=40, deadline=None)
def test_data_file_round_trip(tmp_path_factory, seed, box):
    tmp = tmp_path_factory.mktemp("data")
    lengths = _data.box_lengths(box)
    x = np.random.default_rng(seed).uniform(-2 * lengths, 3 * lengths, size=(3, 4, 3))
    build_melt.write_data(tmp / "initial.data", x, box)
    read, read_box, data = _data.read_cell(tmp / "initial.data")
    assert read_box.tolist() == lengths.tolist()
    assert np.allclose(read, x.reshape(-1, 3), atol=2e-10)
    assert np.array_equal(data.topology.chain_id, np.arange(12) // 4)
    lines = (tmp / "initial.data").read_text().split("\n")
    start = lines.index("Atoms # angle") + 2
    assert lines[start : start + 12] == _data.atom_lines(x.reshape(-1, 3), box, 4)
    wrapped, images = _data.wrap(x.reshape(-1, 3), box)
    assert np.all((wrapped >= 0.0) & (wrapped < box))
    assert np.allclose(wrapped + images * box, x.reshape(-1, 3))


def test_orthorhombic_data_file_reference(tmp_path):
    # one bead, one image out along each axis of a 4 x 5 x 9 box
    x = np.array([[[0.5, 0.5, 0.5], [4.5, -0.5, 9.5]]])
    build_melt.write_data(tmp_path / "initial.data", x, np.array([4.0, 5.0, 9.0]))
    lines = (tmp_path / "initial.data").read_text().split("\n")
    assert lines[9:12] == ["0.0 4.0 xlo xhi", "0.0 5.0 ylo yhi", "0.0 9.0 zlo zhi"]
    assert lines[20] == "2 1 1 0.5000000000 4.5000000000 0.5000000000 1 -1 1"
    read, box, _ = _data.read_cell(tmp_path / "initial.data")
    assert box.tolist() == [4.0, 5.0, 9.0]
    assert np.allclose(read, x[0], atol=1e-12)


def test_read_cell_rejects_a_tilted_box_and_a_box_not_from_zero(tmp_path):
    x = np.random.default_rng(0).uniform(0.0, 4.0, size=(1, 4, 3))
    build_melt.write_data(tmp_path / "initial.data", x, np.array([4.0, 5.0, 6.0]))
    text = (tmp_path / "initial.data").read_text()
    assert "0.0 6.0 zlo zhi\n" in text
    tilted = text.replace("zlo zhi\n", "zlo zhi\n0.5 0.0 0.0 xy xz yz\n")
    (tmp_path / "tilted.data").write_text(tilted)
    with pytest.raises(FormatError, match="triclinic"):
        _data.read_cell(tmp_path / "tilted.data")
    (tmp_path / "moved.data").write_text(text.replace("0.0 5.0 ylo", "1.0 6.0 ylo"))
    with pytest.raises(ValidationError, match="box from 0"):
        _data.read_cell(tmp_path / "moved.data")


@pytest.mark.parametrize("box", [-1.0, np.array([4.0, 4.0]), np.array([4.0, 0.0, 4.0])])
def test_box_lengths_validates(box):
    with pytest.raises(ValidationError, match="box lengths"):
        _data.box_lengths(box)


def test_build_melt_is_reproducible(tmp_path):
    first, second = cell(tmp_path / "a"), cell(tmp_path / "b")
    for name in ("initial.data", "seeds.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    seeds = json.loads((first / "seeds.json").read_text())
    assert seeds["preparation"] == "msid_matching_fixed"
    assert 1 <= seeds["velocity_seed"] <= 900_000_000


@pytest.mark.parametrize(
    "arguments", [["--density", "-1"], ["--n-chains", "0"], ["--kappa", "nan"]]
)
def test_build_melt_rejects_bad_options(arguments):
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.cell.build_melt",
        "--n-beads",
        "20",
    ]
    done = subprocess.run([*command, "--dry-run", *arguments], capture_output=True)
    assert done.returncode == 2


# ----- build_melt: alignment -----


def walks_before_alignment(rng, n_chains, n_beads, box, sample_cosines=None):
    """The walks as build_melt grew them before --alignment existed."""
    if sample_cosines is None:
        steps = rng.normal(size=(n_chains, n_beads - 1, 3))
        steps *= build_melt.INITIAL_WALK_STEP_LENGTH / np.linalg.norm(
            steps, axis=-1, keepdims=True
        )
    else:
        u = rng.normal(size=(n_chains, 3))
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        bonds = [u]
        for _ in range(1, n_beads - 1):
            c = sample_cosines(rng, n_chains)[:, None]
            phi = rng.uniform(0.0, 2.0 * np.pi, size=(n_chains, 1))
            u = build_melt.tilt_bonds(u, c, phi)
            bonds.append(u)
        steps = build_melt.MELT_MEAN_BOND_LENGTH * np.stack(bonds, axis=1)
    start = rng.uniform(0.0, box, size=(n_chains, 1, 3))
    return np.concatenate([start, start + np.cumsum(steps, axis=1)], axis=1)


@pytest.mark.parametrize("distribution", [None, *build_melt.ANGLE_DISTRIBUTIONS])
def test_no_alignment_builds_the_cell_as_before(tmp_path, distribution):
    n_chains, n_beads, kappa, seed = 40, 20, 1.5, 7
    extra = ["--angle-distribution", distribution] if distribution else []
    replica = cell(tmp_path, "--alignment", 0, *extra, kuhn=distribution is not None)
    sampler, preparation = None, {"preparation": "fjc"}
    if distribution:
        sampler, preparation = build_melt.bond_cosine_sampler(distribution, kappa)
    states = np.random.SeedSequence(seed).generate_state(3, dtype=np.uint32)
    box = (n_chains * n_beads / 0.85) ** (1.0 / 3.0)
    x = walks_before_alignment(
        np.random.default_rng(states[0]), n_chains, n_beads, box, sampler
    )
    for walks in (build_melt.random_walks, build_melt.kuhn_length_walks):
        if (walks is build_melt.random_walks) == (sampler is None):
            arguments = [sampler] if sampler else []
            rng = np.random.default_rng(states[0])
            assert np.array_equal(walks(rng, n_chains, n_beads, box, *arguments), x)
    lines = (replica / "initial.data").read_text().split("\n")
    assert lines[9:12] == [f"0.0 {box!r} {a}lo {a}hi" for a in "xyz"]
    start = lines.index("Atoms # angle") + 2
    assert lines[start : start + n_chains * n_beads] == _data.atom_lines(
        x.reshape(-1, 3), box, n_beads
    )
    seeds = json.loads((replica / "seeds.json").read_text())
    before = {
        "root_seed": seed,
        "velocity_seed": int(states[1] % 900_000_000) + 1,
        "langevin_seed": int(states[2] % 900_000_000) + 1,
        "n_chains": n_chains,
        "n_beads_per_chain": n_beads,
        "density": 0.85,
        "box_length": box,
        "kappa": kappa,
        "kuhn_length_estimate": build_melt.kuhn_length(kappa),
        "rg_estimate": build_melt.rg_estimate(n_beads, kappa),
        "min_beads": build_melt.MIN_BEADS,
        "min_chains_default": build_melt.min_chains(n_beads, kappa, 0.85),
    } | preparation
    assert {key: seeds[key] for key in before} == before
    assert seeds["box_lengths"] == [box, box, box]
    assert (seeds["alignment"], seeds["alignment_eta"]) == (0.0, None)
    assert seeds["alignment_bias"] is seeds["alignment_candidates"] is None
    measured = {key: seeds[key] for key in build_melt.chain_statistics(x)}
    assert measured == pytest.approx(build_melt.chain_statistics(x))
    assert seeds["alignment_achieved"] == pytest.approx(bond_order_about_z(x))
    assert seeds["bond_order_eigenvalues"] == pytest.approx(
        bond_order_eigenvalues(x), abs=1e-12
    )


@pytest.mark.parametrize("kuhn", [False, True])
@pytest.mark.parametrize("n_chains", [30, None])
def test_full_alignment_builds_straight_chains(tmp_path, kuhn, n_chains):
    n_beads, min_beads = 20, 3000
    replica = cell(
        tmp_path, "--alignment", 1, "--min-beads", min_beads, kuhn=kuhn,
        n_chains=n_chains, n_beads=n_beads,
    )  # fmt: skip
    seeds = json.loads((replica / "seeds.json").read_text())
    flat, box, _ = _data.read_cell(replica / "initial.data")
    x = flat.reshape(-1, n_beads, 3)
    bonds = np.diff(x, axis=1)
    step = 0.965 if kuhn else 0.97
    assert np.allclose(np.abs(bonds[:, :, 2]), step, atol=1e-9)
    assert np.allclose(bonds[:, :, :2], 0.0, atol=1e-9)
    assert {-1.0, 1.0} == set(np.sign(bonds[:, 0, 2]).tolist())  # both directions
    assert seeds["alignment_achieved"] == 1.0
    assert seeds["alignment_eta"] is None and seeds["alignment_axis"] == "z"
    assert seeds["bond_order_eigenvalues"] == pytest.approx([-0.5, -0.5, 1.0])
    extent = np.ptp(x[:, :, 2], axis=1).max()
    assert seeds["max_chain_z_extent"] == pytest.approx((n_beads - 1) * step)
    assert extent <= box[2] and box[2] >= (n_beads - 1) * step + 2 ** (1 / 6) - 1e-12
    assert box[0] == box[1] and "box_length" not in seeds
    assert seeds["box_lengths"] == box.tolist()
    assert len(x) * n_beads / box.prod() == pytest.approx(0.85, rel=1e-12)
    assert seeds["n_chains"] == len(x) == (n_chains or len(x))
    assert seeds["same_chain_close_pairs"] == 0
    # labelled and measured as what it is: rods, not melt-like walks
    assert seeds["preparation"] == ("aligned_fixed" if kuhn else "aligned_fjc")
    assert "mean_cos_theta" not in seeds
    assert ("sampler_mean_cos_theta" in seeds) == kuhn
    assert seeds["mean_bond_cosine"] == seeds["end_to_end_z_fraction"] == 1.0
    assert seeds["mean_square_end_to_end"] == pytest.approx(((n_beads - 1) * step) ** 2)
    if n_chains is None:  # the default count keeps both rules of the cubic box
        assert len(x) * n_beads >= min_beads
        assert box[0] >= 3 * seeds["rg_estimate"] - 1e-9


@pytest.mark.parametrize("target", [0.3, 0.7])
@pytest.mark.parametrize("kappa", [0.0, 2.0])
@pytest.mark.parametrize("kuhn", [False, True])
def test_partial_alignment_reaches_the_target(tmp_path, target, kappa, kuhn):
    # The default --start-kuhn-length walks (one fixed bond angle) cannot reach
    # 0.7 (test_alignment_out_of_reach_is_refused), so 0.7 uses boltzmann.
    extra = ["--angle-distribution", "boltzmann"] if kuhn and target > 0.5 else []
    replica = cell(
        tmp_path, "--alignment", target, *extra, kuhn=kuhn, kappa=kappa,
        n_chains=200, n_beads=50,
    )  # fmt: skip
    seeds = json.loads((replica / "seeds.json").read_text())
    flat, box, _ = _data.read_cell(replica / "initial.data")
    x = flat.reshape(-1, 50, 3)
    achieved = bond_order_about_z(x)
    assert abs(achieved - target) <= build_melt.ALIGNMENT_TOLERANCE
    assert seeds["alignment_achieved"] == pytest.approx(achieved, abs=1e-8)
    assert seeds["alignment"] == target and seeds["alignment_eta"] > 0.0
    eigenvalues = seeds["bond_order_eigenvalues"]
    assert eigenvalues == pytest.approx(bond_order_eigenvalues(x), abs=1e-8)
    # traceless, and no axis is more ordered than the principal one
    assert sum(eigenvalues) == pytest.approx(0.0, abs=1e-12)
    assert eigenvalues[2] >= seeds["alignment_achieved"] - 1e-12
    extent = np.ptp(x[:, :, 2], axis=1).max()
    assert seeds["max_chain_z_extent"] == pytest.approx(extent, abs=1e-8)
    assert box[2] >= extent + 2 ** (1 / 6) - 1e-9 and box[0] == box[1]
    step = 0.965 if kuhn else 0.97
    assert box[2] == max((200 * 50 / 0.85) ** (1 / 3), 49 * step + 2 ** (1 / 6))
    assert len(flat) / box.prod() == pytest.approx(0.85, rel=1e-12)
    sampler = ("boltzmann" if target > 0.5 else "fixed") if kuhn else "fjc"
    assert seeds["preparation"] == f"aligned_{sampler}"
    assert "mean_cos_theta" not in seeds
    ends = x[:, -1] - x[:, 0]
    assert seeds["mean_square_end_to_end"] == pytest.approx(
        (ends**2).sum(axis=1).mean(), rel=1e-8
    )
    if sampler == "fixed":  # one bond angle: the bias only steers the azimuth
        assert seeds["mean_bond_cosine"] == pytest.approx(
            seeds["sampler_mean_cos_theta"], abs=1e-8
        )
    if sampler == "boltzmann":  # the bias also picks the straighter candidates
        assert seeds["mean_bond_cosine"] > seeds["sampler_mean_cos_theta"]


def test_replicas_of_an_aligned_set_share_one_box():
    # The box follows from the options alone (contour length), not from the
    # chains grown: other seeds give the same box and so the same wavevectors.
    options = ["--kappa", "1.5", "--alignment", "0.5", "--start-kuhn-length"]
    options += ["--angle-distribution", "boltzmann"]
    cells = [
        json.loads(dry_run(*options, "--root-seed", str(seed)).stdout)
        for seed in (1, 2, 3)
    ]
    lz = 49 * 0.965 + 2 ** (1 / 6)
    assert cells[0]["box_lengths"][2] == lz > (200 * 50 / 0.85) ** (1 / 3)
    assert all(c["box_lengths"] == cells[0]["box_lengths"] for c in cells)
    extents = [c["max_chain_z_extent"] for c in cells]
    assert len(set(extents)) == 3 and max(extents) + 2 ** (1 / 6) <= lz
    assert all(c["same_chain_close_pairs_through_image_by_axis"][2] == 0 for c in cells)
    # ... and the bias is recorded in full
    assert cells[0]["alignment_candidates"] == build_melt.ALIGNMENT_CANDIDATES
    assert "exp(alignment_eta P2(cos theta_z))" in cells[0]["alignment_bias"]
    rods = json.loads(dry_run("--alignment", "1", "--root-seed", "1").stdout)
    assert rods["alignment_bias"] == build_melt.ALIGNMENT_STRAIGHT
    assert rods["alignment_eta"] is rods["alignment_candidates"] is None
    plain = json.loads(dry_run("--root-seed", "1", "--n-chains", "20").stdout)
    assert "alignment_bias" not in plain  # nothing is grown in this dry run


def test_a_needle_box_is_refused_and_images_are_warned_about(tmp_path):
    # 4 rods of 50 beads at rho = 0.85 would be 2.2 sigma across.
    done = dry_run("--n-chains", "4", "--alignment", "1", "--root-seed", "1")
    assert done.returncode == 2
    needed = math.ceil(0.85 * 16 * (49 * 0.97 + 2 ** (1 / 6)) / 50)
    assert f"narrower than 4 sigma; use at least {needed} chains" in done.stderr
    fits = dry_run("--n-chains", str(needed), "--alignment", "1", "--root-seed", "1")
    assert json.loads(fits.stdout)["box_lengths"][0] >= 4.0
    assert dry_run(
        "--n-chains", str(needed - 1), "--alignment", "1", "--root-seed", "1"
    ).returncode == 2  # fmt: skip
    # Coils wider than a narrow box: a warning names the axis, nothing is refused.
    wide = dry_run("--n-chains", "20", "--alignment", "0.3", "--root-seed", "1")
    assert wide.returncode == 0
    assert re.search(r"warning: a chain spans [\d.]+ sigma along x", wide.stderr)
    assert "along z" not in wide.stderr


def test_a_stiffness_outside_the_fitted_range_is_warned_about():
    low, high = build_melt.KUHN_FIT_KAPPA_RANGE
    for kappa in (low, 0.0, high):
        assert "outside" not in dry_run("--kappa", str(kappa)).stderr
    for kappa in (low - 0.1, high + 0.1):
        done = dry_run("--kappa", str(kappa))
        assert done.returncode == 0
        assert f"kappa = {kappa:g} is outside -1 <= kappa <= 2.5" in done.stderr


def test_aligned_cells_do_not_reuse_the_stream_of_plain_walks():
    # numpy pads a seed list with zeros: default_rng([s, 0]) is default_rng(s).
    state = 12345
    plain = np.random.default_rng(state).random(4)
    assert np.array_equal(np.random.default_rng([state, 0]).random(4), plain)
    streams = [build_melt._stream(state, key).random(4) for key in (0, 1)]
    assert not np.array_equal(streams[0], streams[1])
    assert not any(np.array_equal(stream, plain) for stream in streams)


def dry_run(*arguments):
    command = [sys.executable, "-m", "polyequil.melts.cell.build_melt", "--dry-run"]
    command += ["--n-beads", "50", "--n-chains", "200", *arguments]
    return subprocess.run(command, capture_output=True, text=True)


def test_the_alignment_ceiling_is_reported(tmp_path):
    # Freely jointed: the best of 8 isotropic bonds has cos^2 distributed as the
    # largest of 8 uniform numbers squared, mean 8/10 and variance 8/12 - 0.64,
    # so P2 = 0.7 with variance 2.25 (8/12 - 0.64) over 200 x 49 bonds.
    error = math.sqrt(2.25 * (8 / 12 - 0.64) / (200 * 49))
    assert json.loads(dry_run().stdout)["alignment_ceiling"] == pytest.approx(
        0.7, abs=5 * error
    )
    # The ceiling is the bond order a target out of reach is refused with.
    kuhn = ["--kappa", "0", "--root-seed", "7", "--start-kuhn-length"]
    ceiling = json.loads(dry_run(*kuhn).stdout)["alignment_ceiling"]
    refused = dry_run(*kuhn, "--alignment", "0.7")
    assert f"the bond order is {ceiling:.3f} at eta = 4096" in refused.stderr
    reachable = json.loads(dry_run(*kuhn, "--alignment", "0.3").stdout)
    assert reachable["alignment_ceiling"] == ceiling
    assert ceiling >= reachable["alignment_achieved"]
    # Two bonds at a fixed angle Theta have cos^2 theta_z summing to at most
    # 1 + cos Theta: with 24 such pairs and one free bond in each chain,
    c = build_melt.frc_cos_theta(0.0)
    assert ceiling <= 1.5 * (24 * (1 + c) + 1) / 49 - 0.5
    # Stiffer chains, and a wider angle distribution, reach further.
    stiff = ["--kappa", "3", "--root-seed", "7", "--start-kuhn-length"]
    wide = [*kuhn, "--angle-distribution", "boltzmann"]
    assert json.loads(dry_run(*stiff).stdout)["alignment_ceiling"] > ceiling
    assert json.loads(dry_run(*wide).stdout)["alignment_ceiling"] > ceiling
    seeds = json.loads((cell(tmp_path, "--alignment", 1) / "seeds.json").read_text())
    assert -0.5 <= seeds["alignment_ceiling"] < seeds["alignment_achieved"] == 1.0


def test_alignment_out_of_reach_is_refused(tmp_path):
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.cell.build_melt",
        str(tmp_path / "a"),
    ]
    command += ["--n-beads", "50", "--n-chains", "200", "--kappa", "0"]
    command += ["--root-seed", "7", "--start-kuhn-length", "--alignment", "0.7"]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 2 and "out of reach" in done.stderr
    assert not (tmp_path / "a").exists()


@pytest.mark.parametrize(
    "arguments",
    [
        ["--n-chains", "100", "--max-beads", "1999"],
        ["--min-beads", "3000", "--max-beads", "2999"],
        # 300 beads when cubic, but the box of rods of 20 beads needs more
        ["--min-beads", "300", "--max-beads", "400", "--alignment", "1"],
    ],
)
def test_max_beads_refuses_an_oversized_cell(tmp_path, arguments):
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.cell.build_melt",
        str(tmp_path / "a"),
    ]
    command += ["--n-beads", "20", "--root-seed", "7", *arguments]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 2 and not (tmp_path / "a").exists()
    assert re.search(r"needs \d+ beads .* raise --max-beads", done.stderr)


@given(st.integers(0, 2**32 - 1), st.floats(0.0, 50.0), st.integers(1, 6))
def test_choose_aligned_picks_one_of_the_candidates(seed, eta, k):
    rng = np.random.default_rng(seed)
    candidates = rng.normal(size=(k, 5, 2, 3))
    picked = build_melt.choose_aligned(rng, candidates, eta)
    assert picked.shape == (5, 2, 3)
    assert np.all((picked == candidates).all(axis=-1).any(axis=0))


@pytest.mark.parametrize("eta", [0.0, 0.7, 3.0])
def test_choose_aligned_has_the_boltzmann_odds(eta):
    # candidates along z (P2 = 1) and x (P2 = -1/2), in either order
    n = 200_000
    candidates = np.zeros((2, n, 3))
    candidates[0, : n // 2, 2] = candidates[1, n // 2 :, 2] = -2.0
    candidates[1, : n // 2, 0] = candidates[0, n // 2 :, 0] = 1.0
    picked = build_melt.choose_aligned(np.random.default_rng(4), candidates, eta)
    exact = 1.0 / (1.0 + math.exp(-1.5 * eta))
    assert (picked[:, 2] != 0.0).mean() == pytest.approx(exact, abs=5 * 0.5 / n**0.5)
    with pytest.raises(ValidationError, match="eta"):
        build_melt.choose_aligned(np.random.default_rng(4), candidates, -1.0)
    with pytest.raises(ValidationError, match="candidates"):
        build_melt.choose_aligned(np.random.default_rng(4), np.zeros((2, 2)), 1.0)


@given(st.integers(0, 2**32 - 1))
def test_bond_order_tensor_is_a_traceless_symmetric_average(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(6, 5, 3)).cumsum(axis=1)
    q = build_melt.bond_order_tensor(x)
    assert np.allclose(q, q.T) and abs(np.trace(q)) < 1e-12
    assert q[2, 2] == pytest.approx(bond_order_about_z(x))
    eigenvalues = np.linalg.eigvalsh(q)
    assert eigenvalues[0] >= -0.5 - 1e-12 and eigenvalues[-1] <= 1.0 + 1e-12
    assert np.allclose(build_melt.bond_order_tensor(x[:, ::-1] * 3.0), q)


def test_bond_order_tensor_references():
    # isotropic bonds (T5): <Q> = 0; an element's variance is at most that of
    # P2, 1/5, over 2000 x 49 independent bonds
    walks = build_melt.random_walks(np.random.default_rng(2), 2000, 50, 10.0)
    error = math.sqrt(0.2 / (2000 * 49))
    assert np.allclose(build_melt.bond_order_tensor(walks), 0.0, atol=5 * error)
    rods = np.zeros((3, 4, 3))
    rods[:, :, 0] = np.arange(4)  # along x
    assert np.linalg.eigvalsh(build_melt.bond_order_tensor(rods)) == pytest.approx(
        [-0.5, -0.5, 1.0]
    )
    with pytest.raises(ValidationError, match="n_beads >= 2"):
        build_melt.bond_order_tensor(rods[:, :1])


@given(st.integers(0, 2**32 - 1), st.floats(-5.0, 5.0), st.floats(0.0, 2 * np.pi))
def test_chain_statistics_ignore_where_the_cell_is_and_turns_about_z(seed, shift, a):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(5, 6, 3)).cumsum(axis=1)
    turn = np.array(
        [[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]
    )
    stats = build_melt.chain_statistics(x)
    moved = build_melt.chain_statistics(x @ turn.T + shift)
    assert moved == pytest.approx(stats, rel=1e-9, abs=1e-9)
    assert 0.0 <= stats["end_to_end_z_fraction"] <= 1.0
    assert -1.0 <= stats["mean_bond_cosine"] <= 1.0
    # R_g^2 of a chain is at most its largest squared distance between beads
    spans = ((x[:, :, None] - x[:, None]) ** 2).sum(axis=-1).max(axis=(1, 2))
    assert stats["radius_of_gyration"] ** 2 <= spans.mean() + 1e-12


def test_chain_statistics_references():
    # Rods of N beads along x: R^2 = (N - 1)^2 b^2, R_g^2 = (N^2 - 1) b^2 / 12.
    rods = np.zeros((3, 7, 3))
    rods[:, :, 0] = 0.5 * np.arange(7)
    assert build_melt.chain_statistics(rods) == pytest.approx(
        {
            "mean_square_end_to_end": 9.0,
            "end_to_end_z_fraction": 0.0,
            "mean_bond_cosine": 1.0,
            "radius_of_gyration": math.sqrt(48 * 0.25 / 12),
        }
    )
    assert build_melt.chain_statistics(rods[:, :2])["mean_bond_cosine"] is None
    with pytest.raises(ValidationError, match="n_beads >= 2"):
        build_melt.chain_statistics(rods[:, :1])
    # Freely rotating chains (T4): every bond cosine is c.
    sampler, record = build_melt.bond_cosine_sampler("fixed", 1.5)
    walks = build_melt.kuhn_length_walks(np.random.default_rng(5), 50, 20, 9.0, sampler)
    assert build_melt.chain_statistics(walks)["mean_bond_cosine"] == pytest.approx(
        record["mean_cos_theta"], abs=1e-9
    )


def test_regression_D071_closed_chains_raise_a_validation_error():
    """D-071: a cell whose chains all end where they start divided by <R^2> = 0."""
    closed = np.array([[[0, 0, 0], [1, 0, 0], [0, 0, 0.0]]])
    with pytest.raises(ValidationError, match=r"<R\^2> = 0"):
        build_melt.chain_statistics(closed)
    # nearby edge: one open chain among closed ones is measured
    open_too = np.concatenate([closed, [[[0, 0, 0], [1, 0, 0], [1, 0, 1.0]]]])
    assert build_melt.chain_statistics(open_too)["end_to_end_z_fraction"] == 0.5


@given(st.integers(0, 2**32 - 1), st.integers(1, 5), st.integers(3, 8))
@example(seed=0, n_chains=1, n_beads=3)  # D-071 repro shape
def test_chain_statistics_refuse_every_cell_whose_chains_all_close(
    seed, n_chains, n_beads
):
    x = np.random.default_rng(seed).normal(size=(n_chains, n_beads, 3))
    x[:, -1] = x[:, 0]
    with pytest.raises(ValidationError, match=r"<R\^2> = 0"):
        build_melt.chain_statistics(x)


def test_regression_D098_zero_length_bond_raises_a_validation_error():
    """D-098: two coincident successive beads gave a NaN mean bond cosine."""
    x = np.array([[[0, 0, 0], [0, 0, 0], [0, 0, 1.0]]])
    with pytest.raises(ValidationError, match="bond 0 of chain 0 has zero length"):
        build_melt.chain_statistics(x)


@pytest.mark.parametrize(
    "measure", [build_melt.chain_statistics, build_melt.bond_order_tensor]
)
@given(
    st.integers(0, 2**32 - 1),
    st.integers(1, 4),
    st.integers(3, 8),
    st.integers(0, 3),
    st.integers(0, 6),
)
@example(seed=0, n_chains=1, n_beads=3, chain=0, bond=0)  # D-098 repro
@example(seed=0, n_chains=1, n_beads=3, chain=0, bond=1)  # D-234 repro
def test_zero_length_bonds_are_named(measure, seed, n_chains, n_beads, chain, bond):
    """chain_statistics (D-098) and bond_order_tensor (D-234) name the bond."""
    chain, bond = chain % n_chains, bond % (n_beads - 1)
    x = np.random.default_rng(seed).normal(size=(n_chains, n_beads, 3)).cumsum(1)
    x[chain, bond + 1] = x[chain, bond]
    with pytest.raises(
        ValidationError, match=f"bond {bond} of chain {chain} has zero length"
    ):
        measure(x)


def test_regression_D234_bond_order_tensor_refuses_a_zero_length_bond():
    """D-234: the bond order tensor of a cell with coincident beads was NaN."""
    x = np.array([[[0, 0, 0], [0, 0, 1.0], [0, 0, 1.0]]])
    with pytest.raises(ValidationError, match="bond 1 of chain 0 has zero length"):
        build_melt.bond_order_tensor(x)


def test_chain_statistics_of_two_bead_chains_skip_the_bond_check():
    """With one bond per chain there is no cosine, so a zero bond is not fatal."""
    x = np.array([[[0, 0, 0], [0, 0, 0.0]], [[0, 0, 0], [0, 0, 2.0]]])
    stats = build_melt.chain_statistics(x)
    assert stats["mean_bond_cosine"] is None
    assert stats["mean_square_end_to_end"] == 2.0


def test_aligned_default_walks_keep_their_size():
    # Independent bonds with <P2> = S have <cos^2 theta_z> = (1 + 2 S) / 3, so
    # <R^2> = n b^2 as without the bias, and <R_z^2> / <R^2> = (1 + 2 S) / 3.
    # R_z is close to Gaussian, so the mean of R_z^2 (and of R^2, less) over
    # n chains has relative standard error sqrt(2 / n).
    n_chains, n_beads = 20_000, 30
    x = build_melt.random_walks(np.random.default_rng(6), n_chains, n_beads, 9.0, 3.0)
    stats = build_melt.chain_statistics(x)
    order = bond_order_about_z(x)
    error = math.sqrt(2.0 / n_chains)
    assert order > 0.4
    assert stats["mean_square_end_to_end"] == pytest.approx(
        (n_beads - 1) * 0.97**2, rel=5 * error
    )
    assert stats["end_to_end_z_fraction"] == pytest.approx(
        (1 + 2 * order) / 3, rel=5 * 2 * error
    )
    # no memory between bonds, in either direction
    assert stats["mean_bond_cosine"] == pytest.approx(
        0.0, abs=5 / math.sqrt(n_chains * (n_beads - 2))
    )


@given(st.floats(0.02, 0.98), st.floats(0.05, 5.0))
def test_find_eta_meets_the_tolerance(target, rate):
    eta, achieved = build_melt.find_eta(lambda eta: math.tanh(rate * eta), target)
    assert achieved == math.tanh(rate * eta)
    assert abs(achieved - target) <= build_melt.ALIGNMENT_TOLERANCE


def test_find_eta_reference_and_failures():
    # 1 - exp(-eta) within the tolerance of 0.5 brackets eta around log 2
    eta, _ = build_melt.find_eta(lambda eta: 1.0 - math.exp(-eta), 0.5)
    tolerance = build_melt.ALIGNMENT_TOLERANCE
    assert -math.log(0.5 + tolerance) <= eta <= -math.log(0.5 - tolerance)
    with pytest.raises(ValidationError, match="out of reach"):
        build_melt.find_eta(lambda eta: 0.4 * math.tanh(eta), 0.7)
    with pytest.raises(ValidationError, match="in steps"):  # a jump over the target
        build_melt.find_eta(lambda eta: 0.2 if eta < 0.5 else 0.6, 0.4)
    with pytest.raises(ValidationError, match=r"\(0, 1\)"):
        build_melt.find_eta(lambda eta: eta, 1.0)


@given(
    st.floats(0.0, 300.0),
    st.integers(2, 200),
    st.floats(-1.0, 3.0),
    st.integers(100, 60_000),
    st.one_of(st.none(), st.integers(1, 2000)),
)
def test_aligned_box_meets_its_rules(extent, n_beads, kappa, min_beads, n_chains):
    box, n = build_melt.aligned_box(extent, n_beads, kappa, 0.85, min_beads, n_chains)
    needed = build_melt.min_chains(n_beads, kappa, 0.85, min_beads)
    cubic = ((n_chains or needed) * n_beads / 0.85) ** (1 / 3)
    assert box[0] == box[1]
    assert box[2] == max(cubic, extent + 2 ** (1 / 6))
    assert n * n_beads / box.prod() == pytest.approx(0.85, rel=1e-12)
    if n_chains is not None:
        assert n == n_chains
    else:
        assert n >= needed and n * n_beads >= min_beads
        assert box[0] >= 3 * build_melt.rg_estimate(n_beads, kappa) * (1 - 1e-9)
        # one chain fewer would break a rule: the count is the smallest
        fewer = math.sqrt((n - 1) * n_beads / (0.85 * box[2]))
        assert (n - 1) * n_beads < min_beads or fewer < 3 * build_melt.rg_estimate(
            n_beads, kappa
        ) * (1 + 1e-9)


def test_aligned_box_references():
    # chains short along z: the cubic box of min_chains, exactly
    box, n = build_melt.aligned_box(5.0, 50, 1.5, 0.85)
    assert n == 1000 and box.tolist() == [(1000 * 50 / 0.85) ** (1 / 3)] * 3
    # N = 50 rods: L_z = 49 bonds + 2^(1/6), still 5e4 beads
    box, n = build_melt.aligned_box(49 * 0.97, 50, 0.0, 0.85)
    assert box[2] == 49 * 0.97 + 2 ** (1 / 6) and n * 50 == 50_000
    with pytest.raises(ValidationError, match="extent"):
        build_melt.aligned_box(-1.0, 50, 1.5, 0.85)


def test_close_pairs_reference():
    # A straight chain of 6 beads, one sigma apart, along z.
    x = np.zeros((1, 6, 3))
    x[0, :, 2] = np.arange(6)
    assert build_melt.close_pairs(x, 9.0) == (0, 0, [0, 0, 0])
    # L_z = 5: beads 0 and 5 coincide through the image; no other pair is close.
    assert build_melt.close_pairs(x, np.array([9.0, 9.0, 5.0])) == (1, 1, [0, 0, 1])
    # L_z = 3: every pair 3 bonds apart coincides (3 pairs), as does 0 with 5
    # (two images away is 1 sigma: not close), so 3 pairs.
    assert build_melt.close_pairs(x, np.array([9.0, 9.0, 3.0])) == (3, 3, [0, 0, 3])
    # Folded back onto itself in free space: close without any image.
    x[0, 3:, 2] = [2.0, 1.0, 0.0]
    x[0, 3:, 0] = 0.5
    assert build_melt.close_pairs(x, 9.0) == (2, 0, [0, 0, 0])
    # The same rod along x in a box of 5 along x and y: the image lies along x.
    rod = np.zeros((1, 6, 3))
    rod[0, :, 0] = np.arange(6)
    assert build_melt.close_pairs(rod, np.array([5.0, 5.0, 9.0])) == (1, 1, [1, 0, 0])
    with pytest.raises(ValidationError, match="shape"):
        build_melt.close_pairs(x[0], 9.0)


@given(st.integers(0, 2**32 - 1), st.tuples(*[st.floats(2.0, 6.0)] * 3))
@settings(max_examples=30, deadline=None)
def test_close_pairs_match_brute_force(seed, box):
    rng = np.random.default_rng(seed)
    x = rng.normal(scale=0.5, size=(4, 9, 3)).cumsum(axis=1)
    # every periodic image a pair of this chain can be close through
    shifts = (np.array(list(np.ndindex(13, 13, 13))) - 6) * np.array(box)
    close = through_image = 0
    by_axis = [0, 0, 0]
    for chain in x:
        for i in range(9):
            for j in range(i + 3, 9):
                d = chain[i] - chain[j]
                assert np.all(np.abs(d) < 5.5 * np.array(box))
                distances = np.linalg.norm(d + shifts, axis=1)
                image = distances.min()
                close += int(image < 0.8)
                if image < 0.8 <= np.linalg.norm(d):
                    through_image += 1
                    for axis in range(3):  # the nearest image is displaced along it
                        by_axis[axis] += int(shifts[distances.argmin(), axis] != 0.0)
    assert build_melt.close_pairs(x, np.array(box)) == (close, through_image, by_axis)


# ----- prepack -----


def rigid_chains(seed, n_chains=20, n_beads=5, box=12.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, box, (n_chains, 1, 3)) + rng.normal(
        size=(n_chains, n_beads, 3)
    )
    return x, box, rng


def brute_force_counts(x, box, d):
    pos = x.reshape(-1, 3) % box
    dx = np.abs(pos[:, None] - pos[None])
    dx = np.minimum(dx, box - dx)
    return ((dx**2).sum(axis=-1) < d * d).sum(axis=1) - 1


@given(st.integers(0, 2**32 - 1), st.floats(1.0, 4.0))
@settings(max_examples=20, deadline=None)
def test_auhl_merit_matches_brute_force(seed, d):
    x, box, _ = rigid_chains(seed)
    n = brute_force_counts(x, box, d)
    assert prepack.auhl_merit(x, box, d) == pytest.approx(n.var(), abs=1e-9)


@pytest.mark.parametrize("seed", range(3))
def test_auhl_prepack_moves_rigid_chains_and_lowers_the_merit(seed):
    x, box, rng = rigid_chains(seed)
    shape = np.linalg.norm(x[:, :, None] - x[:, None], axis=-1)
    before = {d: prepack.auhl_merit(x, box, d) for d in (4.0, 3.0)}
    result = prepack.auhl_prepack(
        x, box, rng, [4.0, 3.0], 10, 0.0, box / 2, np.pi, [1.0] * 5
    )
    assert np.allclose(np.linalg.norm(x[:, :, None] - x[:, None], axis=-1), shape)
    assert result["stages"][0]["E_start"] == pytest.approx(before[4.0])
    for stage in result["stages"]:
        assert stage["E_end"] <= stage["E_start"]
    assert result["stages"][-1]["E_end"] == pytest.approx(
        prepack.auhl_merit(x, box, 3.0)
    )
    assert sum(result["attempted"].values()) == 2 * 10 * len(x)


def test_auhl_prepack_validates():
    x, box, rng = rigid_chains(0)
    with pytest.raises(ValidationError, match="3 d"):
        prepack.auhl_prepack(x, box, rng, [5.0], 1, 0.0, 1.0, 1.0, [1.0] * 5)
    with pytest.raises(ValidationError, match="weights"):
        prepack.auhl_prepack(x, box, rng, [3.0], 1, 0.0, 1.0, 1.0, [1.0] * 4)


@given(st.integers(0, 2**32 - 1), st.floats(1.0, 6.0))
@settings(max_examples=20, deadline=None)
def test_probe_counts_match_brute_force(seed, radius):
    x, box, _ = rigid_chains(seed)
    beads = x.reshape(-1, 3)
    centres = prepack.probe_centres(box, radius)
    assert len(centres) == math.ceil(box / radius) ** 3
    assert np.all((centres > 0.0) & (centres < box))
    expected = []
    for centre in centres:
        d = np.abs(beads - centre) % box
        d = np.minimum(d, box - d)
        expected.append(int(np.sum(np.sqrt((d**2).sum(axis=1)) < radius)))
    assert prepack.probe_counts(beads, centres, radius, box).tolist() == expected


@pytest.mark.parametrize("seed", range(3))
def test_gamers_style_prepack_moves_rigid_chains_and_lowers_the_merit(seed):
    x, box, _ = rigid_chains(seed)
    before = x.copy()
    record = prepack.gamers_style_prepack(x, box, np.random.default_rng(seed), 200, 3.0)
    assert record["attempted"] == 200 and 0 < record["accepted"] < 200
    assert record["merit_after"] < record["merit_before"]
    centres = prepack.probe_centres(box, 3.0)
    for positions, merit in ((before, "merit_before"), (x, "merit_after")):
        counts = prepack.probe_counts(positions.reshape(-1, 3), centres, 3.0, box)
        assert record[merit] == pytest.approx(np.var(counts))
    # every chain moved as a whole, without turning
    assert np.allclose(x - x[:, :1], before - before[:, :1], atol=1e-9)
    assert not np.allclose(x, before)


def test_gamers_style_prepack_validates():
    x, box, _ = rigid_chains(0)
    rng = np.random.default_rng(0)
    with pytest.raises(ValidationError, match="probe radius"):
        prepack.gamers_style_prepack(x, box, rng, 10, box)
    with pytest.raises(ValidationError, match="n_attempts"):
        prepack.gamers_style_prepack(x, box, rng, -1, 3.0)
    untouched = x.copy()
    assert prepack.gamers_style_prepack(x, box, rng, 0, 3.0)["accepted"] == 0
    assert np.array_equal(x, untouched)


def test_shell_structure_factor_of_a_lattice_vanishes():
    # A simple cubic lattice of spacing L / 4 has no density mode below 4.
    grid = np.arange(4) * 2.0
    x = np.array([[a, b, c] for a in grid for b in grid for c in grid])[None]
    assert [s["S"] for s in prepack.shell_structure_factor(x, 8.0)] == (
        pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    )


ORTHORHOMBIC = np.array([12.0, 13.5, 17.0])


def orthorhombic_chains(seed):
    x, box, rng = rigid_chains(seed)
    return x * (ORTHORHOMBIC / box), ORTHORHOMBIC, rng


@given(st.integers(0, 2**32 - 1), st.floats(1.0, 4.0))
@settings(max_examples=20, deadline=None)
def test_auhl_merit_matches_brute_force_in_an_orthorhombic_box(seed, d):
    x, box, _ = orthorhombic_chains(seed)
    n = brute_force_counts(x, box, d)
    assert prepack.auhl_merit(x, box, d) == pytest.approx(n.var(), abs=1e-9)
    with pytest.raises(ValidationError, match="at least 3 d"):
        prepack.auhl_merit(x, box, 4.1)  # the shortest edge is 12


def test_auhl_prepack_lowers_the_merit_in_an_orthorhombic_box():
    x, box, rng = orthorhombic_chains(1)
    before = prepack.auhl_merit(x, box, 3.0)
    # the neighbour counts it updates move by move are recounted at the end
    record = prepack.auhl_prepack(x, box, rng, [3.0], 10, 0.0, 6.0, np.pi, [1.0] * 5)
    assert sum(record["accepted"].values()) > 0
    assert prepack.auhl_merit(x, box, 3.0) < before


@given(st.integers(0, 2**32 - 1), st.floats(1.0, 6.0))
@settings(max_examples=20, deadline=None)
def test_probe_counts_match_brute_force_in_an_orthorhombic_box(seed, radius):
    x, box, _ = orthorhombic_chains(seed)
    beads = x.reshape(-1, 3)
    centres = prepack.probe_centres(box, radius)
    cells = [math.ceil(edge / radius) for edge in box]
    assert len(centres) == math.prod(cells)
    assert np.all((centres > 0.0) & (centres < box))
    # the lattice spacing along each edge is at most the radius
    assert np.allclose(np.unique(centres[:, 2])[0] * 2, box[2] / cells[2])
    expected = []
    for centre in centres:
        d = np.abs(beads - centre) % box
        d = np.minimum(d, box - d)
        expected.append(int(((d**2).sum(axis=1) < radius**2).sum()))
    assert prepack.probe_counts(beads, centres, radius, box).tolist() == expected
    with pytest.raises(ValidationError, match="probe radius"):
        prepack.probe_centres(box, 6.1)  # more than half the shortest edge


def test_gamers_style_prepack_lowers_the_merit_in_an_orthorhombic_box():
    x, box, rng = orthorhombic_chains(2)
    shapes = x - x.mean(axis=1, keepdims=True)
    record = prepack.gamers_style_prepack(x, box, rng, 200, 3.0)
    assert record["accepted"] > 0 and record["merit_after"] < record["merit_before"]
    assert np.allclose(x - x.mean(axis=1, keepdims=True), shapes)  # chains not turned
    centres = x.mean(axis=1)
    assert np.all((centres > -1e-9) & (centres < box + 1e-9))


def test_shell_structure_factor_in_an_orthorhombic_box():
    # A lattice with 4 sites along each edge has no density mode below 4.
    box = np.array([8.0, 10.0, 20.0])
    grid = np.array(list(np.ndindex(4, 4, 4))) * (box / 4)
    groups = prepack.shell_structure_factor(grid[None], box)
    # three different edges: 7 groups, each of wavevectors of one length
    assert [g["S"] for g in groups] == pytest.approx([0.0] * 7, abs=1e-9)
    # across z first (n = y, x, xy), then n_z = +-1 (z, yz, xz, xyz); "q" is
    # the one |q| of the group, no longer a mean over different lengths
    qx, qy, qz = 2 * np.pi / box
    transverse = [qy, qx, math.hypot(qx, qy)]
    assert [g["q_transverse"] for g in groups] == pytest.approx(
        [*transverse, 0.0, *transverse]
    )
    assert [g["q_axial"] for g in groups] == pytest.approx([0.0] * 3 + [qz] * 4)
    assert [g["q"] for g in groups] == pytest.approx(
        [math.hypot(g["q_transverse"], g["q_axial"]) for g in groups]
    )
    assert [g["n_modes"] for g in groups] == [1, 1, 2, 1, 2, 2, 4]
    cubic = prepack.shell_structure_factor(grid[None], 8.0)
    assert [list(s) for s in cubic] == [["n_squared", "q", "S"]] * 3
    assert [s["q"] for s in cubic] == pytest.approx(
        [2 * np.pi * math.sqrt(k) / 8.0 for k in (1, 2, 3)]
    )
    # one bead: S = 1 in every group, in any box
    one = prepack.shell_structure_factor(np.ones((1, 1, 3)), box)
    assert [s["S"] for s in one] == pytest.approx([1.0] * 7)


@pytest.mark.parametrize(
    ("method", "options"),
    [("gamers_style", []), ("auhl", ["--move-weights", "1", "0", "0", "1", "1"])],
)
def test_prepack_keeps_the_alignment_of_an_aligned_cell(tmp_path, method, options):
    # 200 rods of 20 beads: a 15.5 x 15.5 x 19.5 box, enough for auhl's 3 d = 12
    replica = cell(tmp_path, "--alignment", 1, n_chains=200)
    box = json.loads((replica / "seeds.json").read_text())["box_lengths"]
    assert box[0] == box[1] < box[2]
    command = [sys.executable, "-m", "polyequil.melts.cell.prepack", str(replica)]
    if method == "auhl":  # its rotations and reflections would turn the rods
        refused = subprocess.run(command, capture_output=True, text=True)
        assert refused.returncode == 2 and "aligned cell" in refused.stderr
    subprocess.run(
        [*command, "--method", method, *options], check=True, capture_output=True
    )
    flat, read_box, _ = _data.read_cell(replica / "initial.data")
    before, _, _ = _data.read_cell(replica / "initial_unpacked.data")
    assert read_box.tolist() == box
    assert not np.allclose(flat, before)
    assert bond_order_about_z(flat.reshape(200, 20, 3)) == pytest.approx(1.0)
    record = json.loads((replica / "seeds.json").read_text())["prepack"]
    after, start = record["structure_factor_after"], record["structure_factor_before"]
    assert after[0]["S"] < start[0]["S"]


def straight_rods(seed, n_chains, n_beads, box):
    """Rods along z with bonds of 0.97 and random centres, (n_chains, n_beads, 3)."""
    x = np.repeat(
        np.random.default_rng(seed).uniform(0.0, box, (n_chains, 1, 3)), n_beads, axis=1
    )
    x[:, :, 2] += (np.arange(n_beads) - (n_beads - 1) / 2) * 0.97
    return x


def test_regression_D014_default_probes_even_the_density_across_long_rods():
    # 100 rods of 40 beads, longer (R_g = 11.2) than their box is wide
    box = np.array([10.99, 10.99, 38.95])
    x = straight_rods(0, 100, 40, box)
    radius = prepack.default_probe_radius(x, box)
    assert radius == pytest.approx(box[0] / 6, rel=1e-12)
    prepack.gamers_style_prepack(x, box, np.random.default_rng(1000), 30 * 100, radius)
    after = [group["S"] for group in prepack.shell_structure_factor(x, box)[:2]]
    # Rods placed at random have S = n_beads = 40 across z. Probes of half the
    # width, the default before, left 25 and 17 in these two groups of this
    # cell; a pre-packing that works leaves a small fraction of 40.
    assert max(after) < 40 / 10


@given(
    st.integers(0, 2**32 - 1),
    st.integers(2, 12),
    st.floats(0.05, 3.0),
    st.tuples(st.floats(4.0, 30.0), st.floats(4.0, 30.0), st.floats(4.0, 30.0)),
)
@example(0, 50, 1.0, (21.99, 21.99, 48.65))  # D-014: rods longer than the box is wide
def test_default_probe_radius_is_rg_or_a_sixth_of_the_shortest_edge(
    seed, n_beads, scale, lengths
):
    box = np.array(lengths)
    x = straight_rods(seed, 3, n_beads, box)
    x[:, :, 2] *= scale
    radius = prepack.default_probe_radius(x, box)
    rg = 0.97 * scale * math.sqrt((n_beads**2 - 1) / 12)  # a rod of n_beads sites
    if rg <= box.min() / 2:
        assert radius == pytest.approx(rg, rel=1e-9)
    else:
        assert radius == pytest.approx(box.min() / 6, rel=1e-12)
    # always a radius that probe_centres accepts
    assert 0.0 < radius <= box.min() / 2


@pytest.mark.parametrize(("stretch", "refused"), [(0.2, True), (0.0, False)])
def test_prepack_auhl_refuses_a_cell_aligned_by_an_affine_stretch(
    tmp_path, stretch, refused
):
    # 120 chains: the stretched box must still be 3 d = 12 sigma across for auhl
    replica = cell(tmp_path, n_chains=120)
    command = [sys.executable, "-m", "polyequil.melts.cell.affine", str(replica)]
    subprocess.run([*command, "--stretch", str(stretch)], check=True)
    command = [sys.executable, "-m", "polyequil.melts.cell.prepack", str(replica)]
    done = subprocess.run(command, capture_output=True, text=True)
    if refused:  # its rotations and reflections would undo the stretch
        assert done.returncode == 2 and "affine stretch 0.2" in done.stderr
        done = subprocess.run(
            [*command, "--move-weights", "1", "0", "0", "1", "1"], capture_output=True
        )
    assert done.returncode == 0


@pytest.mark.parametrize("method", ["auhl", "gamers_style"])
def test_prepack_is_reproducible_and_keeps_the_topology(tmp_path, method):
    outputs = []
    for name in ("a", "b"):
        # 80 chains: the box must be at least 3 d = 12 sigma for auhl
        replica = cell(tmp_path / name, n_chains=80)
        command = [sys.executable, "-m", "polyequil.melts.cell.prepack", str(replica)]
        subprocess.run([*command, "--method", method], check=True, capture_output=True)
        outputs.append((replica / "initial.data").read_text())
        again = subprocess.run([*command, "--method", method], capture_output=True)
        assert again.returncode == 2  # already pre-packed
    assert outputs[0] == outputs[1]
    packed = outputs[0].split("\n")
    original = (tmp_path / "a" / "initial_unpacked.data").read_text().split("\n")
    start, n = original.index("Atoms # angle") + 2, 80 * 20
    assert packed[:start] == original[:start]
    assert packed[start + n :] == original[start + n :]
    assert packed[start : start + n] != original[start : start + n]
    record = json.loads((tmp_path / "a" / "seeds.json").read_text())["prepack"]
    assert record["method"] == method


# ----- make_protocol -----


@given(st.floats(0.1, 500.0))
def test_cap_radius_gives_the_cap_energy(u0):
    rc = make_protocol.cap_radius(u0)
    at_zero = make_protocol.wca(rc) - rc * make_protocol.dwca(rc)
    assert at_zero == pytest.approx(u0, rel=1e-9)


def test_capped_table_is_capped_wca():
    rc = make_protocol.cap_radius(5)
    lines = make_protocol.capped_table(rc).split("\n")
    assert lines[:3] == ["CAPPED_WCA", "N 10000", ""]
    table = np.array([ln.split() for ln in lines[3:10003]], float)
    r, u, f = table[:, 1], table[:, 2], table[:, 3]
    assert r[0] == 0.0001
    assert r[-1] == make_protocol.WCA_CUTOFF
    below = r < rc
    assert np.allclose(f[below], f[0])  # constant force under the cap
    assert np.allclose(u[~below], make_protocol.wca(r[~below]))
    assert np.allclose(np.diff(u) / np.diff(r), -(f[1:] + f[:-1]) / 2, atol=2e-2)
    assert u[0] == pytest.approx(5.0, abs=1e-2)


def eq18_mismatch(kappa_cap, kappa, w):
    """The paper's eqs. 5, 17 and 18 written out: right side minus left side."""

    def bare(k):
        e = math.exp(-2 * k)
        return 0.965 * (2 * k + e - 1) / (1 - e * (2 * k + 1))

    def correction(k, w):
        cap = 1 - math.tanh(-5.481 * w**3 - 3.870 * w + 2.318)
        return 0.3638 * cap * (1 + math.tanh(0.002 * k**3 - 0.469 * k + 0.214))

    return (
        bare(kappa_cap) + correction(kappa_cap, w) - bare(kappa) - correction(kappa, 1)
    )


@given(st.floats(0.05, 3.0), st.sampled_from(make_protocol.GAMERS_U0))
@settings(deadline=None)
def test_kappa_cap_solves_eq18(kappa, u0):
    w = u0 ** (1 / 6) / (1 + u0 ** (1 / 6))
    root = make_protocol.kappa_cap(kappa, u0)
    assert root > kappa  # a softer core needs a stiffer chain
    assert abs(eq18_mismatch(root, kappa, w)) < 1e-6


@given(st.floats(-1.0, 3.0))
@settings(deadline=None)
def test_kappa_cap_tends_to_kappa_for_a_hard_cap(kappa):
    assert make_protocol.kappa_cap(kappa, 1e30) == pytest.approx(kappa, abs=1e-3)


def test_kappa_cap_reference_at_kappa_zero():
    # kappa = 0 uses the limit l_b of eq. 5; the softer the cap, the larger the root.
    roots = [make_protocol.kappa_cap(0.0, u0) for u0 in make_protocol.GAMERS_U0]
    assert roots == sorted(roots, reverse=True)
    assert roots[2] == pytest.approx(0.3065, abs=5e-5)
    with pytest.raises(ValidationError, match="U0"):
        make_protocol.kappa_cap(0.0, 0.0)


def test_gamers_warns_outside_the_fitted_range(tmp_path, capsys):
    make_protocol.gamers(tmp_path, 3.0, argparse.Namespace(mainsteps=10))
    assert "outside -1 <= kappa <= 2.5" in capsys.readouterr().err
    make_protocol.gamers(tmp_path, 1.5, argparse.Namespace(mainsteps=10))
    assert capsys.readouterr().err == ""


def test_add_13_bonds(tmp_path):
    replica = cell(tmp_path / "frc")
    n_13, r13 = make_protocol.add_13_bonds(replica, 0.9)
    assert n_13 == 40 * 18
    assert r13 > 0.9
    lines = (replica / "initial_auhl.data").read_text().split("\n")
    assert "2 bond types" in lines
    assert f"{40 * 19 + n_13} bonds" in lines
    with pytest.raises(ValidationError, match="i and i \\+ 2"):
        make_protocol.add_13_bonds(cell(tmp_path / "fjc", kuhn=False), 0.9)


def test_auhl2003_validates_before_writing(tmp_path):
    replica = cell(tmp_path)
    a = argparse.Namespace(
        min_r13=0.9, n_stages=0, r_fc_end=0.8, pushoff_time=10.0, dt=0.012, gamma=0.5
    )
    with pytest.raises(ValidationError, match="n_stages"):
        make_protocol.auhl2003(replica, 1.5, a)
    assert not (replica / "auhl_wca13.table").exists()


def defined_variables(text):
    return set(re.findall(r"^\s*\"?variable\s+(\w+)\s", text, re.MULTILINE))


@pytest.mark.parametrize("protocol", PROTOCOL_FILES)
def test_every_lammps_variable_is_defined(tmp_path, protocol):
    """Each ${name} a protocol uses comes from the driver, the files or
    protocol_vars.in."""
    replica = cell(tmp_path)
    defined = {"protocols", "wca", "nextfile", "vseed", "lseed", "ktheta"}
    defined |= {"nprod", "r0push", "checkpoint"}
    texts = [(PROTOCOLS / protocol).read_text(), (STAGES / "production.in").read_text()]
    texts += [(STAGES / "resume.in").read_text()]
    texts += [(kg.MODEL.directory / "forcefield.in").read_text()]
    if protocol in TABLE_FILES:
        command = [
            sys.executable,
            "-m",
            "polyequil.melts.cell.make_protocol",
            str(replica),
        ]
        subprocess.run([*command, protocol], check=True, capture_output=True)
        texts += [(PROTOCOLS / "handover.in").read_text()]
        texts += [(replica / "protocol_vars.in").read_text()]
        seeds = json.loads((replica / "seeds.json").read_text())
        assert seeds["protocol"] == protocol
        assert "protocol_parameters" in seeds
    used = set()
    for text in texts:
        code = "\n".join(line.split("#")[0] for line in text.split("\n"))
        defined |= defined_variables(code)
        used |= set(re.findall(r"\$\{(\w+)\}", code))
    assert used <= defined, used - defined


# ----- driver -----


def test_the_command_is_registered_and_is_the_driver_with_the_model():
    (entry,) = importlib.metadata.entry_points(
        group="console_scripts", name="polyequil-kg"
    )
    assert entry.value == "polyequil.melts.models.kg:main"
    assert entry.load() is kg.main and kg.__all__ == ["CITATION", "MODEL", "main"]


@pytest.mark.parametrize("name", ["kg", "grest", "hsu_kremer"])
def test_every_model_runs_as_a_module(name):
    command = [sys.executable, "-m", f"polyequil.melts.models.{name}", "--help"]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0 and done.stderr == ""
    assert done.stdout.startswith(f"usage: polyequil-{name.replace('_', '-')}")
    assert f"Model: {name} (" in done.stdout


def test_the_help_is_the_guide_of_the_preparation_and_takes_no_history(capsys):
    with pytest.raises(SystemExit) as stop:
        kg.main(["--help"])
    shown = capsys.readouterr().out
    flat = " ".join(shown.split())
    assert stop.value.code == 0 and "Model: kg (K. Kremer and G. S. Grest" in flat
    # the guide of polyequil-kg, to its usage examples, and its options
    assert "Build and run an ensemble of Kremer-Grest melts" in flat
    assert (
        "polyequil-kg --start-kuhn-length --protocol gamers --kappa 0.0 1.5 2.5" in flat
    )
    taken = ("--runs", "--kappa", "--protocol", "--prepack", "--stretch")
    taken += ("--production-steps", "--checkpoint-steps", "--lammps", "--jobs")
    for option in taken:
        assert f" {option} " in flat or f" {option}," in flat, option
    assert "bending stiffnesses, k_B T (default: 0.0 1.5)" in flat
    assert "production steps, dt = 0.01 tau (default: 2000000 = 20000 tau)" in flat
    # nothing of the models with a switch-on, nor the notes for developers
    others = ("--history", "--temperature", "--pressure", "--switch-time")
    others += ("--hold-time", "--timestep", "thermal history", "switch-on")
    others += ("polyequil-<model>", "For developers", "Andrea Aude", "_parser")
    for absent in others:
        assert absent not in shown, absent
    with pytest.raises(SystemExit) as stop:
        kg.main(["--history", "isothermal"])
    assert stop.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err


def test_the_force_field_is_written_once_and_included_elsewhere():
    """forcefield.in of models/kg is the one place with the Kremer-Grest force
    field: the protocols, handover.in and production.in include it."""
    melts = driver.HERE
    inputs = sorted(melts.rglob("*.in"))
    assert len(inputs) == 16  # 7 of protocols/, 6 of stages/, 3 models
    texts = {str(path.relative_to(melts)): path.read_text() for path in inputs}
    lines = ("bond_style  fene", "special_bonds fene")
    lines += ("pair_coeff  * * 1.0 1.0 1.122462048309373",)
    whole = {name for name, text in texts.items() if all(ln in text for ln in lines)}
    assert whole == {"models/kg/forcefield.in"}
    # FENE bonds and their special_bonds are set by a model's forcefield.in only
    fene = {name for name, text in texts.items() if "special_bonds fene" in text}
    models = ("kg", "grest", "hsu_kremer")
    assert fene == {f"models/{name}/forcefield.in" for name in models}
    include = 'include     "${wca}/forcefield.in"'
    for name in (*PROTOCOL_FILES, "handover.in"):
        text = (PROTOCOLS / name).read_text()
        assert (include in text) == (name != "auhl2003.in"), name  # by handover.in
    assert 'include "${wca}/forcefield.in"' in (STAGES / "production.in").read_text()
    assert kg.MODEL.directory / "forcefield.in" == melts / "models/kg/forcefield.in"


def test_a_run_set_has_the_name_layout_and_records_it_always_had(tmp_path):
    """No model prefix, the replica's files in rep<NNN>/, set.json with the
    options of the preparation and nothing of a thermal history."""
    body = 'echo "$@" > called\ntouch traj.lammpstrj final.data final.restart\n'
    fake = fake_lammps(tmp_path / "fake_lmp", body)
    done = run_driver(tmp_path / "runs", "--kappa", "1.5", "--replicas", "1",
                      lammps=str(fake))  # fmt: skip
    assert done.returncode == 0 and "1 replicas in" in done.stdout
    (set_dir,) = (tmp_path / "runs").iterdir()
    assert set_dir.name == "N20_k1.5_fjc"
    assert sorted(path.name for path in set_dir.iterdir()) == ["rep000", "set.json"]
    recorded = json.loads((set_dir / "set.json").read_text())
    assert list(recorded) == [*driver.SET_OPTIONS, "kappa"]
    made = {path.name for path in (set_dir / "rep000").iterdir()}
    assert made == {".prepared", "called", "initial.data", "seeds.json",
                    "traj.lammpstrj", "final.data", "final.restart"}  # fmt: skip
    seeds = json.loads((set_dir / "rep000/seeds.json").read_text())
    assert not {"model", "stages", "timestep", "later_provenance"} & set(seeds)
    words = (set_dir / "rep000/called").read_text().split()
    passed = {words[i + 1]: words[i + 2] for i, w in enumerate(words) if w == "-var"}
    assert words[words.index("-in") + 1] == str(PROTOCOLS / "fast_pushoff.in")
    assert passed == {
        "protocols": str(PROTOCOLS), "wca": str(kg.MODEL.directory),
        "model": str(kg.MODEL.directory),
        "nextfile": str(STAGES / "production.in"), "ktheta": "1.5",
        "nprod": "2000000", "fastuntil": "10000", "checkpointevery": "200000",
        "vseed": str(seeds["velocity_seed"]), "lseed": str(seeds["langevin_seed"]),
    }  # fmt: skip


def test_a_stiffness_given_twice_makes_one_set(tmp_path):
    """Repeated --kappa values, 0 and -0.0 among them, are one set each: its
    replicas are queued once, not built once and skipped as locked."""
    arguments = ["--kappa", "0", "1.5", "-0.0", "1.5", "--replicas", "1"]
    done = run_driver(tmp_path, *arguments, "--jobs", "1")
    assert done.returncode == 1 and "2 replicas in" in done.stdout
    assert "skip" not in done.stdout and done.stderr.count("FAILED") == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "N20_k0.0_fjc",
        "N20_k1.5_fjc",
    ]


def test_a_set_made_before_is_continued_and_keeps_its_first_provenance(tmp_path):
    """A replica recorded with the file names of an earlier version (kg's
    driver.py, fast_pushoff.in, ...) is continued; what is used now is added
    under later_provenance, once."""
    fake = fake_lammps(tmp_path / "fake_lmp", "exit 1\n")
    arguments = ["--kappa", "1.5", "--replicas", "1", "--jobs", "1"]
    assert run_driver(tmp_path, *arguments, lammps=str(fake)).returncode == 1
    replica = tmp_path / "N20_k1.5_fjc/rep000"
    seeds = json.loads((replica / "seeds.json").read_text())
    first = seeds["provenance"]
    assert "later_provenance" not in seeds or seeds["later_provenance"] == []
    # as an earlier version recorded it: other names, no model
    old = {key: first[key] for key in first if key not in ("model", "citation")}
    old["sha256"] = {"driver.py": "0" * 64, "fast_pushoff.in": "1" * 64}
    (replica / "seeds.json").write_text(json.dumps(seeds | {"provenance": old}))
    set_file = tmp_path / "N20_k1.5_fjc/set.json"
    for _ in range(2):
        assert run_driver(tmp_path, *arguments, lammps=str(fake)).returncode == 1
        seeds = json.loads((replica / "seeds.json").read_text())
        assert seeds["provenance"] == old
        (later,) = seeds["later_provenance"]
        assert later["first_used_for"] == "protocol and production"
        assert later["sha256"] == first["sha256"] and later["model"] == "kg"
    assert list(json.loads(set_file.read_text())) == [*driver.SET_OPTIONS, "kappa"]


def options(*arguments):
    return driver._parser(kg.MODEL).parse_args(list(arguments))


def test_set_suffix_names_the_preparation():
    assert driver._set_suffix(options()) == "_fjc"
    assert driver._set_suffix(options("--start-kuhn-length")) == "_msid_matching_fixed"
    full = options(
        "--start-kuhn-length", "--angle-distribution", "cone",
        "--prepack", "auhl", "--protocol", "gamers",
    )  # fmt: skip
    assert driver._set_suffix(full) == "_msid_matching_cone_prepack_auhl_gamers"
    assert driver._set_suffix(options("--alignment", "0")) == "_fjc"
    assert driver._set_suffix(options("--alignment", "0.5")) == "_fjc_align0.5"
    aligned = options("--start-kuhn-length", "--alignment", "1.0", "--prepack", "auhl")
    assert driver._set_suffix(aligned) == "_msid_matching_fixed_align1_prepack_auhl"
    # --stretch: after the pre-packing, as in the order of the steps; 0 is named too
    assert driver._set_suffix(options("--stretch", "0.2")) == "_fjc_affine0.2"
    assert driver._set_suffix(options("--stretch", "0")) == "_fjc_affine0"
    assert driver._set_suffix(options("--stretch=-0.25")) == "_fjc_affine-0.25"
    chains = options("--stretch", "0.2", "--stretch-frame", "chains")
    assert driver._set_suffix(chains) == "_fjc_affine0.2_chains"
    full = options(
        "--start-kuhn-length", "--prepack", "auhl", "--stretch", "0.2",
        "--protocol", "gamers",
    )  # fmt: skip
    assert (
        driver._set_suffix(full) == "_msid_matching_fixed_prepack_auhl_affine0.2_gamers"
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--prepak", "auhl"],
        ["--mainsteps", "5"],
        ["--steps-per-ps", "10"],
        ["--protocol", "21step", "--steps-per-ps", "0"],
        ["--angle-distribution", "cone"],
        ["--protocol", "auhl2003"],
        ["--alignment", "1.5"],
        ["--alignment", "0.5", "--prepack", "auhl"],
        ["--stretch", "nan"],
        ["--stretch", "inf"],
        ["--stretch", "0.2", "--alignment", "0.5"],
        ["--stretch-frame", "chains"],
        ["--kappa", "abc"],
        ["--kappa", "nan"],
        ["--kappa", "1_5"],
        ["--n-beads", "2"],
        ["--production-steps", "0"],
        ["--protocol", "gamers", "--mainsteps", "-1"],
        ["--root-seed", "-1"],
        ["--lammps", "no-such-lammps"],
    ],
)
def test_driver_rejects_bad_options(tmp_path, arguments):
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.models.kg",
        "--runs",
        str(tmp_path),
    ]
    done = subprocess.run([*command, *arguments], capture_output=True)
    assert done.returncode == 2
    assert not any(tmp_path.iterdir())


def run_driver(runs, *arguments, lammps="false"):
    """Run driver.py on a tiny system with a stand-in for LAMMPS."""
    command = [sys.executable, "-m", "polyequil.melts.models.kg", "--runs", str(runs)]
    command += ["--n-chains", "40", "--n-beads", "20", "--lammps", lammps]
    return subprocess.run([*command, *arguments], capture_output=True, text=True)


def test_driver_builds_and_reports_failure(tmp_path):
    """With a LAMMPS that fails, replicas are built and the exit status is 1."""
    done = run_driver(
        tmp_path, "--kappa", "1.5", "--replicas", "2", "--jobs", "2",
        "--start-kuhn-length", "--protocol", "gamers", "--mainsteps", "100",
    )  # fmt: skip
    assert done.returncode == 1 and done.stderr.count("FAILED") == 2
    set_dir = tmp_path / "N20_k1.5_msid_matching_fixed_gamers"
    replicas = sorted(set_dir.glob("rep*"))
    assert [r.name for r in replicas] == ["rep000", "rep001"]
    seeds = [json.loads((r / "seeds.json").read_text()) for r in replicas]
    assert seeds[0]["root_seed"] != seeds[1]["root_seed"]
    assert all(s["protocol"] == "gamers.in" for s in seeds)
    provenance = seeds[0]["provenance"]
    assert provenance["production_steps"] == 2_000_000
    assert set(provenance["sha256"]) == {
        "driver.py", "model.py", "../_run.py", "cell/build_melt.py", "cell/_data.py",
        "cell/make_protocol.py", "protocols/gamers.in", "protocols/handover.in",
        "stages/production.in", "stages/resume.in", "models/kg/forcefield.in",
    }  # fmt: skip
    assert (provenance["model"], provenance["citation"]) == ("kg", kg.CITATION)
    assert (replicas[0] / "protocol_vars.in").exists()
    assert not list(tmp_path.rglob(".lock"))
    assert json.loads((set_dir / "set.json").read_text())["mainsteps"] == 100


def test_replica_seeds_follow_identity_not_position():
    seeds = {
        (root, n, kappa, r): driver._replica_seed(root, n, kappa, r)
        for root in (1, 2, 20261202)
        for n in (20, 50)
        for kappa in (-1.0, 0.0, 1.5, 2.5)
        for r in range(200)
    }
    assert len(set(seeds.values())) == len(seeds)
    assert driver._replica_seed(1, 50, 1.5, 0) == driver._replica_seed(1, 50, 1.50, 0)


def test_cells_do_not_depend_on_the_kappa_list(tmp_path):
    run_driver(tmp_path / "a", "--kappa", "1.50", "--replicas", "1")
    run_driver(tmp_path / "b", "--kappa", "0", "1.5", "--replicas", "1")
    cells = [tmp_path / d / "N20_k1.5_fjc/rep000/initial.data" for d in "ab"]
    assert cells[0].read_bytes() == cells[1].read_bytes()
    other = tmp_path / "b" / "N20_k0.0_fjc/rep000/initial.data"
    assert other.read_bytes() != cells[1].read_bytes()


def test_a_set_refuses_other_options(tmp_path):
    assert run_driver(tmp_path, "--kappa", "1.5", "--replicas", "1").returncode == 1
    cell_file = tmp_path / "N20_k1.5_fjc/rep000/initial.data"
    before = cell_file.read_bytes()
    for change in (["--production-steps", "777"], ["--root-seed", "5"]):
        done = run_driver(tmp_path, "--kappa", "1.5", "--replicas", "2", *change)
        assert done.returncode == 1 and "other options" in done.stderr
        assert not (tmp_path / "N20_k1.5_fjc/rep001").exists()
    # The same options again: the prepared replica is kept as it is.
    assert run_driver(tmp_path, "--kappa", "1.5", "--replicas", "1").returncode == 1
    assert cell_file.read_bytes() == before


def test_alignment_names_the_set_and_reaches_the_builder(tmp_path):
    done = run_driver(
        tmp_path, "--kappa", "1.5", "--replicas", "2", "--alignment", "1",
        "--prepack", "gamers_style",
    )  # fmt: skip
    assert done.returncode == 1 and done.stderr.count("FAILED") == 2  # no LAMMPS
    set_dir = tmp_path / "N20_k1.5_fjc_align1_prepack_gamers_style"
    assert json.loads((set_dir / "set.json").read_text())["alignment"] == 1.0
    for replica in ("rep000", "rep001"):
        seeds = json.loads((set_dir / replica / "seeds.json").read_text())
        assert seeds["alignment_achieved"] == 1.0 and seeds["n_chains"] == 40
        lx, ly, lz = seeds["box_lengths"]
        assert lx == ly < lz and "box_length" not in seeds
        # rods longer than the box is wide: probes a sixth of its width (D-014)
        assert seeds["prepack"]["our_choices"]["probe_radius"] == pytest.approx(
            lx / 6, rel=1e-12
        )


def test_stretch_names_the_set_and_deforms_the_cell_before_the_protocol(tmp_path):
    kuhn = ["--kappa", "1.5", "--replicas", "1", "--start-kuhn-length"]
    kuhn += ["--prepack", "gamers_style", "--protocol", "gamers", "--mainsteps", "100"]
    done = run_driver(tmp_path, *kuhn, "--stretch", "0.2")
    assert done.returncode == 1 and done.stderr.count("FAILED") == 1  # no LAMMPS
    name = "N20_k1.5_msid_matching_fixed_prepack_gamers_style"
    set_dir = tmp_path / f"{name}_affine0.2_gamers"
    assert json.loads((set_dir / "set.json").read_text())["stretch"] == 0.2
    replica = set_dir / "rep000"
    seeds = json.loads((replica / "seeds.json").read_text())
    affine = seeds["affine"]
    assert (affine["stretch"], affine["frame"], affine["axis"]) == (0.2, "cell", "z")
    # the pre-packed cell is the one deformed, and the protocol files follow it
    assert "prepack" in seeds and "protocol_parameters" in seeds
    packed, cube, _ = _data.read_cell(replica / "initial_undeformed.data")
    flat, box, _ = _data.read_cell(replica / "initial.data")
    factors = np.exp([-0.1, -0.1, 0.2])
    assert box == pytest.approx(cube * factors, rel=1e-12)
    assert seeds["box_lengths"] == box.tolist() and "box_length" not in seeds
    bonds = np.diff(flat.reshape(40, 20, 3), axis=1) / box
    bonds_before = np.diff(packed.reshape(40, 20, 3), axis=1) / cube
    # fractional coordinates are kept (bonds to the nearest image, to round-off)
    assert bonds - np.round(bonds) == pytest.approx(
        bonds_before - np.round(bonds_before), abs=1e-9
    )
    assert "cell/affine.py" in seeds["provenance"]["sha256"]
    # the same command with another stretch, or none, is another set
    run_driver(tmp_path, *kuhn, "--stretch", "0")
    run_driver(tmp_path, *kuhn)
    control = tmp_path / f"{name}_affine0_gamers/rep000"
    plain = tmp_path / f"{name}_gamers/rep000"
    assert (control / "initial.data").read_bytes() == (
        plain / "initial.data"
    ).read_bytes()
    assert "affine" not in json.loads((plain / "seeds.json").read_text())
    assert (
        "cell/affine.py"
        not in json.loads((plain / "seeds.json").read_text())["provenance"]["sha256"]
    )


@pytest.mark.parametrize(
    ("extra", "name", "dt"),
    [
        (["--stretch", "0.2"], "_affine0.2", 0.006),
        (["--stretch", "0"], "_affine0", 0.006),  # the control runs like its series
        (["--stretch", "0.2", "--dt", "0.012"], "_affine0.2", 0.012),
        ([], "", 0.012),
    ],
)
def test_regression_D013_auhl2003_gets_a_smaller_dt_for_stretched_cells(
    tmp_path, extra, name, dt
):
    done = run_driver(
        tmp_path, "--kappa", "1.5", "--replicas", "1", "--start-kuhn-length",
        "--protocol", "auhl2003", "--pushoff-time", "12", "--n-stages", "4", *extra,
    )  # fmt: skip
    assert done.returncode == 1 and done.stderr.count("FAILED") == 1  # no LAMMPS
    set_dir = tmp_path / f"N20_k1.5_msid_matching_fixed{name}_auhl2003"
    seeds = json.loads((set_dir / "rep000/seeds.json").read_text())
    assert seeds["protocol_parameters"]["timestep"] == dt
    assert (
        f"variable dt index {dt}\n" in (set_dir / "rep000/protocol_vars.in").read_text()
    )
    recorded = json.loads((set_dir / "set.json").read_text())["dt"]
    assert recorded == (dt if extra else None)


def test_stretch_frame_chains_keeps_the_box(tmp_path):
    done = run_driver(
        tmp_path, "--kappa", "1.5", "--replicas", "1", "--stretch", "0.1",
        "--stretch-frame", "chains",
    )  # fmt: skip
    assert done.returncode == 1 and done.stderr.count("FAILED") == 1  # no LAMMPS
    replica = tmp_path / "N20_k1.5_fjc_affine0.1_chains/rep000"
    seeds = json.loads((replica / "seeds.json").read_text())
    assert seeds["affine"]["frame"] == "chains"
    assert len(set(seeds["box_lengths"])) == 1 and "box_length" in seeds


def test_a_stretch_that_breaks_bonds_fails_the_replica(tmp_path):
    # bonds of 0.97 sigma reach the FENE limit 1.5 at lambda = ln(1.5 / 0.97) = 0.436
    done = run_driver(tmp_path, "--kappa", "1.5", "--replicas", "1", "--stretch", "0.5")
    assert done.returncode == 1 and "1.5" in done.stderr
    replica = tmp_path / "N20_k1.5_fjc_affine0.5/rep000"
    assert not (replica / ".prepared").exists()
    assert not (replica / "initial_undeformed.data").exists()


def test_a_set_recorded_before_alignment_is_still_accepted(tmp_path):
    assert run_driver(tmp_path, "--kappa", "1.5", "--replicas", "1").returncode == 1
    record = tmp_path / "N20_k1.5_fjc/set.json"
    options_then = json.loads(record.read_text())
    del options_then["alignment"]
    record.write_text(json.dumps(options_then))
    done = run_driver(tmp_path, "--kappa", "1.5", "--replicas", "2")
    assert "other options" not in done.stderr
    assert (tmp_path / "N20_k1.5_fjc/rep001/initial.data").exists()


def run_with_locked(runs, patch, n_replicas, locked):
    """Run polyequil-kg on one set whose replicas `locked` another run holds.

    The other replicas are prepared and simulated by stand-ins that succeed.
    Returns the exit status, the held replicas and the names of those run.
    """
    held = [runs / f"N20_k1.5_fjc/rep{r:03d}" for r in sorted(locked)]
    for replica in held:
        replica.mkdir(parents=True)
        (replica / ".lock").write_text("held by a test")
    ran = []
    patch.setattr(driver, "_prepare", lambda run, kappa, replica, r: True)
    patch.setattr(
        driver, "_simulate", lambda run, kappa, replica: not ran.append(replica.name)
    )
    arguments = ["--runs", str(runs), "--n-chains", "40", "--n-beads", "20"]
    arguments += ["--kappa", "1.5", "--replicas", str(n_replicas), "--jobs", "1"]
    try:
        kg.main([*arguments, "--lammps", "true"])
    except SystemExit as stop:
        return stop.code, held, ran
    return 0, held, ran


def test_regression_D037_a_replica_held_by_another_run_is_not_a_success(
    tmp_path, monkeypatch, capsys
):
    """D-037: polyequil-kg skipped a replica that held a .lock and exited with
    status 0, as if the set were complete (the other models exit with 1)."""
    status, (held,), ran = run_with_locked(tmp_path / "runs", monkeypatch, 3, {1})
    assert status == 1
    printed = capsys.readouterr()
    assert f"skip (locked by another run): {held}" in printed.out
    assert f"NOT RUN: {held}" in printed.err and ".lock" in printed.err
    assert ran == ["rep000", "rep002"]  # the others are not held up
    assert (held / ".lock").exists() and not (held / "initial.data").exists()


@settings(max_examples=25, deadline=None)
@given(locked_replicas())
@example((3, {1}))  # the repro of D-037
@example((1, {0}))
@example((2, set()))
def test_the_exit_status_says_whether_every_replica_was_run(case):
    """Generalizes D-037: the status is 0 exactly when no replica is held;
    the replicas that are not held are run either way, the held ones never."""
    n_replicas, locked = case
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        status, held, ran = run_with_locked(
            Path(tmp) / "runs", patch, n_replicas, locked
        )
        assert status == (1 if locked else 0)
        assert ran == [f"rep{r:03d}" for r in range(n_replicas) if r not in locked]
        assert all((replica / ".lock").exists() for replica in held)


def test_an_unreadable_record_is_rebuilt(tmp_path):
    run_driver(tmp_path, "--kappa", "1.5", "--replicas", "1")
    replica = tmp_path / "N20_k1.5_fjc/rep000"
    whole = (replica / "initial.data").read_bytes()
    (replica / "seeds.json").write_text("")  # as an interrupted write leaves it
    done = run_driver(tmp_path, "--kappa", "1.5", "--replicas", "2")
    assert done.returncode == 1 and "Traceback" not in done.stderr
    assert (replica / "initial.data").read_bytes() == whole
    assert json.loads((replica / "seeds.json").read_text())["n_chains"] == 40


def test_sigterm_stops_lammps(tmp_path):
    """SIGTERM ends the running stand-in for LAMMPS and frees the lock."""
    fake = fake_lammps(tmp_path / "fake_lmp", "touch started\nexec sleep 60\n")
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.models.kg",
        "--runs",
        str(tmp_path / "runs"),
    ]
    command += ["--n-chains", "40", "--n-beads", "20", "--lammps", str(fake)]
    command += ["--kappa", "1.5", "--replicas", "2", "--jobs", "1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    started = tmp_path / "runs/N20_k1.5_fjc/rep000/started"
    for _ in range(300):
        if started.exists():
            break
        time.sleep(0.1)
    process.send_signal(signal.SIGTERM)
    process.communicate(timeout=20)  # also closes the pipes
    assert process.returncode == 128 + signal.SIGTERM
    assert not list(tmp_path.rglob(".lock"))
    assert not (tmp_path / "runs/N20_k1.5_fjc/rep001/started").exists()


def test_prepack_refuses_to_run_after_make_protocol(tmp_path):
    replica = cell(tmp_path, n_chains=80)
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.cell.make_protocol",
        str(replica),
        "gamers.in",
    ]
    subprocess.run(command, check=True, capture_output=True)
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.cell.prepack",
        str(replica),
        "--method",
        "auhl",
    ]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 2 and "pre-pack before" in done.stderr


def dump_text(steps):
    return [
        f"ITEM: TIMESTEP\n{step}\nITEM: ATOMS id x\n1 0.5\n2 1.5\n" for step in steps
    ]


@given(
    st.lists(st.integers(0, 10**6), unique=True, max_size=8).map(sorted),
    st.integers(0, 10**6),
    st.sampled_from(["", "ITEM: TIMESTEP\n", "ITEM: TIMESTEP\n12", "ITEM: TIM"]),
)
def test_truncate_dump_keeps_the_frames_up_to_the_step(
    tmp_path_factory, steps, last, cut
):
    path = tmp_path_factory.mktemp("dump") / "traj.lammpstrj"
    frames = dump_text(steps)
    if cut and frames:  # the last frame was being written when the run stopped
        frames[-1] = frames[-1][:-4]
    path.write_text("".join(frames) + (cut if not frames else ""))
    driver.truncate_dump(path, last)
    whole = dump_text(steps)
    kept = [f for f, step in zip(whole, steps, strict=True) if step <= last]
    if cut and frames and steps[-1] <= last:
        kept[-1] = frames[-1]  # a cut frame at or before the step is not ours to judge
    assert path.read_text() == "".join(kept)


def test_truncate_dump_validates_and_ignores_a_missing_file(tmp_path):
    driver.truncate_dump(tmp_path / "none.lammpstrj", 5)
    assert not (tmp_path / "none.lammpstrj").exists()
    with pytest.raises(ValidationError, match="last_step"):
        driver.truncate_dump(tmp_path / "none.lammpstrj", -1)


def test_production_resumes_from_the_newest_checkpoint(tmp_path):
    """A prepared replica with checkpoints is continued with resume.in."""
    fake = fake_lammps(tmp_path / "fake_lmp", 'echo "$@" > called\n')
    arguments = ["--kappa", "1.5", "--replicas", "1", "--jobs", "1"]
    assert run_driver(tmp_path / "runs", *arguments).returncode == 1  # built
    replica = tmp_path / "runs/N20_k1.5_fjc/rep000"
    for step in (1000, 2000):
        (replica / f"checkpoint.{step}.restart").write_text("")
    (replica / "traj.lammpstrj").write_text("".join(dump_text([0, 1500, 2000, 2500])))
    done = run_driver(tmp_path / "runs", *arguments, lammps=str(fake))
    assert done.returncode == 0 and "resuming" in done.stdout
    called = (replica / "called").read_text()
    assert "resume.in" in called and "checkpoint.2000.restart" in called
    assert (replica / "traj.lammpstrj").read_text() == "".join(
        dump_text([0, 1500, 2000])
    )
    seeds = json.loads((replica / "seeds.json").read_text())
    (resume,) = seeds["resumes"]
    assert resume["from_step"] == 2000
    assert resume["langevin_seed"] != seeds["langevin_seed"]
    assert f"lseed {resume['langevin_seed']}" in called
    assert not list(replica.glob("checkpoint.*"))  # removed once finished


def interrupted_set(runs, n_replicas):
    """Return the replicas of a prepared set, each stopped after a checkpoint."""
    arguments = ["--runs", str(runs), "--n-chains", "40", "--n-beads", "20"]
    arguments += ["--kappa", "1.5", "--replicas", str(n_replicas), "--jobs", "1"]
    replicas = [runs / f"N20_k1.5_fjc/rep{r:03d}" for r in range(n_replicas)]
    for r, replica in enumerate(replicas):  # as _prepare leaves a replica
        replica.mkdir(parents=True)
        seeds = {"velocity_seed": 11 + r, "langevin_seed": 101 + r, "provenance": {}}
        seeds |= {"protocol": "fast_pushoff.in", "n_chains": 40}
        (replica / "seeds.json").write_text(json.dumps(seeds))
        (replica / ".prepared").touch()
        (replica / "checkpoint.200.restart").write_text("")
        (replica / "traj.lammpstrj").write_text("".join(dump_text([0, 100, 200, 300])))
    return arguments, replicas


@settings(max_examples=10, deadline=None)
@given(calls_among_replicas())
@example((3, 1))  # the repro of D-030: the signal comes with the first continuation
def test_a_signal_leaves_no_record_of_continuations_not_started(case):
    """Generalizes D-030 and D-035: whichever continuation the signal comes
    with, the replicas after it have no resume record and no new provenance,
    and their trajectories are whole."""
    n_replicas, number = case
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        arguments, replicas = interrupted_set(Path(tmp).resolve() / "runs", n_replicas)
        made = signal_at_lammps_call(patch, number)
        with pytest.raises(SystemExit) as stop:
            kg.main([*arguments, "--lammps", "true"])
        assert stop.value.code == 128 + signal.SIGTERM
        assert made == ["resume.in"] * number  # nothing was started after the signal
        for r, replica in enumerate(replicas):
            seeds = json.loads((replica / "seeds.json").read_text())
            frames = (replica / "traj.lammpstrj").read_text()
            assert len(seeds.get("resumes", [])) == (1 if r < number else 0)
            assert ("\n300\n" in frames) == (r >= number)
            # D-035: the files of this invocation are recorded where they ran
            assert len(seeds.get("later_provenance", [])) == (1 if r < number else 0)
        assert not list(Path(tmp).rglob(".lock"))


def test_regression_D030_a_signal_leaves_no_record_of_resumes_not_started(
    tmp_path, monkeypatch, capsys
):
    """D-030: stopping on a signal, polyequil-kg gave the replicas still queued
    a resume record, a cut trajectory and a 'resuming' line, although LAMMPS
    was never started for them."""
    arguments, replicas = interrupted_set(tmp_path / "runs", 3)
    made = signal_at_lammps_call(monkeypatch, 1)
    with pytest.raises(SystemExit) as stop:
        kg.main([*arguments, "--lammps", "true"])
    assert stop.value.code == 128 + signal.SIGTERM and made == ["resume.in"]
    out = capsys.readouterr().out
    assert out.count("resuming") == 1 and "rep000" in out.split("resuming")[1]
    whole = "".join(dump_text([0, 100, 200, 300]))
    for replica in replicas[1:]:
        assert "resumes" not in json.loads((replica / "seeds.json").read_text())
        assert (replica / "traj.lammpstrj").read_text() == whole
    # the first one's continuation was being started when the signal came
    first = json.loads((replicas[0] / "seeds.json").read_text())
    assert [resume["from_step"] for resume in first["resumes"]] == [200]
    # a single replica, the nearest edge: its record is that of the one attempt
    arguments, (alone,) = interrupted_set(tmp_path / "one", 1)
    with pytest.raises(SystemExit):
        kg.main([*arguments, "--lammps", "true"])
    assert len(json.loads((alone / "seeds.json").read_text())["resumes"]) == 1


def test_regression_D035_a_signal_adds_no_provenance_for_replicas_not_run(
    tmp_path, monkeypatch
):
    """D-035: stopping on a signal, the driver added this invocation's files
    to the provenance of replicas for which LAMMPS was never started."""
    arguments, replicas = interrupted_set(tmp_path / "runs", 3)
    signal_at_lammps_call(monkeypatch, 1)
    with pytest.raises(SystemExit) as stop:
        kg.main([*arguments, "--lammps", "true"])
    assert stop.value.code == 128 + signal.SIGTERM
    first, *queued = (json.loads((r / "seeds.json").read_text()) for r in replicas)
    for seeds in queued:
        assert seeds.get("later_provenance", []) == []
    # the one that was started names what it was started with, and for what
    (later,) = first["later_provenance"]
    assert later["first_used_for"] == "continued production"
    assert later["model"] == "kg" and "stages/resume.in" in later["sha256"]


def continue_with_unreadable(runs, patch, steps, unreadable):
    """Continue one interrupted replica whose checkpoints at `unreadable` fail.

    Returns the replica and the LAMMPS calls: (file, checkpoint or None).
    """
    arguments, (replica,) = interrupted_set(runs, 1)
    for step in steps:
        (replica / f"checkpoint.{step}.restart").write_text("")
    made = []

    def call(session, directory, script, variables):
        made.append((script.name, variables.get("checkpoint")))
        return variables.get("checkpoint") not in {
            f"checkpoint.{step}.restart" for step in unreadable
        }

    patch.setattr(driver, "_lammps", call)
    try:
        kg.main([*arguments, "--lammps", "true"])
    except SystemExit as stop:
        made.append(("exit", stop.code))
    return replica, made


@pytest.mark.parametrize(
    ("unreadable", "calls"),
    [
        # the repro of D-036: the two newest of three cannot be read
        ({600, 400}, [("resume.in", 600), ("resume.in", 400), ("resume.in", 200)]),
        # none can: the protocol is run again
        (
            {600, 400, 200},
            [
                ("resume.in", 600),
                ("resume.in", 400),
                ("resume.in", 200),
                ("fast_pushoff.in", None),
            ],
        ),
        ({600}, [("resume.in", 600), ("resume.in", 400)]),  # as it always was
    ],
)
def test_regression_D036_every_older_checkpoint_is_tried_then_the_protocol(
    tmp_path, monkeypatch, capsys, unreadable, calls
):
    """D-036: polyequil-kg gave up (FAILED, for every later invocation too)
    once two checkpoints could not be continued. It goes on to each older one
    and, if none can be continued, runs the replica's protocol again."""
    replica, made = continue_with_unreadable(
        tmp_path / "runs", monkeypatch, [200, 400, 600], unreadable
    )
    expected = [(n, s and f"checkpoint.{s}.restart") for n, s in calls]
    assert made == expected  # no exit status: the replica is done
    printed = capsys.readouterr()
    assert "FAILED" not in printed.err and f"done: {replica}" in printed.out
    seeds = json.loads((replica / "seeds.json").read_text())
    tried = [step for name, step in calls if name == "resume.in"]
    assert [resume["from_step"] for resume in seeds["resumes"]] == tried
    assert len({resume["langevin_seed"] for resume in seeds["resumes"]}) == len(tried)
    assert not list(replica.glob("checkpoint.*"))


@settings(max_examples=25, deadline=None)
@given(unreadable_checkpoints())
@example(([200, 400, 600], {400, 600}))  # the repro of D-036
@example(([200, 400, 600], {200, 400, 600}))
def test_a_production_continues_from_the_newest_checkpoint_that_can_be_read(case):
    """Generalizes D-036: whichever checkpoints fail, the newer ones are each
    tried once, newest first, then the newest readable one; with none
    readable the protocol runs. The replica finishes either way."""
    steps, unreadable = case
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        runs = Path(tmp).resolve() / "runs"
        replica, made = continue_with_unreadable(runs, patch, steps, unreadable)
        readable = [step for step in steps if step not in unreadable]
        tried = [s for s in reversed(steps) if not readable or s >= max(readable)]
        expected = [("resume.in", f"checkpoint.{step}.restart") for step in tried]
        if not readable:
            expected.append(("fast_pushoff.in", None))
        assert made == expected
        seeds = json.loads((replica / "seeds.json").read_text())
        assert [resume["from_step"] for resume in seeds["resumes"]] == tried
        assert not list(replica.glob("checkpoint.*"))


@pytest.mark.lammps
@pytest.mark.parametrize(
    "protocol", [name.removesuffix(".in") for name in PROTOCOL_FILES]
)
def test_protocols_run_end_to_end(tmp_path, protocol):
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.models.kg",
        "--runs",
        str(tmp_path),
    ]
    command += ["--kappa", "1.5", "--replicas", "1", "--n-chains", "40"]
    command += ["--n-beads", "20", "--production-steps", "200", "--start-kuhn-length"]
    command += ["--protocol", protocol]
    if protocol in ("gamers", "svaneborg2016"):
        command += ["--mainsteps", "500"]
    if protocol == "auhl2003":
        command += ["--pushoff-time", "12", "--n-stages", "4"]
    if protocol == "21step":
        command += ["--steps-per-ps", "1"]
    subprocess.run(command, check=True, capture_output=True)
    (replica,) = tmp_path.glob("*/rep000")
    assert (replica / "final.data").exists()
    log = (replica / "log.production.lammps").read_text()
    assert "ERROR" not in log
    again = subprocess.run(command, check=True, capture_output=True, text=True)
    assert "skip (done)" in again.stdout
    seeds = json.loads((replica / "seeds.json").read_text())
    assert "Simulator" in seeds["provenance"]["lammps_version"]


@pytest.mark.lammps
@pytest.mark.parametrize(
    "protocol", [name.removesuffix(".in") for name in PROTOCOL_FILES]
)
def test_a_stretched_cell_runs_end_to_end(tmp_path, protocol):
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.models.kg",
        "--runs",
        str(tmp_path),
    ]
    command += ["--kappa", "1.5", "--replicas", "1", "--n-chains", "40"]
    command += ["--n-beads", "20", "--production-steps", "200", "--start-kuhn-length"]
    command += ["--protocol", protocol, "--stretch", "0.3"]
    if protocol in ("gamers", "svaneborg2016"):
        command += ["--mainsteps", "500"]
    if protocol == "auhl2003":  # D-013: runs because the driver halves its dt
        command += ["--pushoff-time", "12", "--n-stages", "4"]
    if protocol == "21step":
        command += ["--steps-per-ps", "1"]
    subprocess.run(command, check=True, capture_output=True)
    (replica,) = tmp_path.glob("*_affine0.3*/rep000")
    assert "ERROR" not in (replica / "log.production.lammps").read_text()
    seeds = json.loads((replica / "seeds.json").read_text())
    _, box, _ = _data.read_cell(replica / "final.data")
    # every protocol returns the box it was given: the stretched one
    assert box == pytest.approx(seeds["box_lengths"], rel=1e-6)
    assert box[2] / box[0] == pytest.approx(math.exp(0.45), rel=1e-6)


@pytest.mark.lammps
@pytest.mark.parametrize("density", [0.85, 0.7])
def test_21step_returns_to_the_density_and_shape_of_its_cell(tmp_path, density):
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    replica = cell(tmp_path, "--alignment", 1, "--density", density, n_chains=60)
    seeds = json.loads((replica / "seeds.json").read_text())
    box = np.array(seeds["box_lengths"])
    assert box[2] > 1.5 * box[0]
    command = ["lmp", "-in", str(PROTOCOLS / "21step.in"), "-nocite", "-screen", "none"]
    variables = {"wca": kg.MODEL.directory, "ktheta": 1.5, "nprod": 100}
    variables |= {"nextfile": STAGES / "production.in", "stepsperps": 1}
    variables |= {"fastuntil": 100, "checkpointevery": 100}
    variables |= {"vseed": seeds["velocity_seed"], "lseed": seeds["langevin_seed"]}
    for name, value in variables.items():
        command += ["-var", name, str(value)]
    subprocess.run(command, check=True, capture_output=True, cwd=replica)
    _, final, _ = _data.read_cell(replica / "final.data")
    assert final / final[2] == pytest.approx(box / box[2], rel=1e-9)
    assert 60 * 20 / final.prod() == pytest.approx(density, rel=1e-9)
    # the log also echoes the command, so match the printed line only
    logs = (replica / "log.lammps").read_text()
    warned = re.search(r"^WARNING: the cell has density", logs, re.MULTILINE)
    assert bool(warned) == (density != 0.85)


@pytest.mark.lammps
def test_an_interrupted_production_continues(tmp_path):
    """Stopped after a checkpoint, a run resumes and has every frame once."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.models.kg",
        "--runs",
        str(tmp_path),
    ]
    command += ["--kappa", "1.5", "--replicas", "1", "--n-chains", "200"]
    command += ["--n-beads", "30", "--production-steps", "40000"]
    command += ["--checkpoint-steps", "2000"]
    replica = tmp_path / "N30_k1.5_fjc/rep000"
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for _ in range(1200):
        if (replica / "checkpoint.4000.restart").exists():
            break
        time.sleep(0.05)
    process.send_signal(signal.SIGINT)
    process.communicate(timeout=60)
    assert process.returncode == 128 + signal.SIGINT
    assert not (replica / "final.data").exists()
    done = subprocess.run(command, check=True, capture_output=True, text=True)
    assert "resuming" in done.stdout and (replica / "final.data").exists()
    text = (replica / "traj.lammpstrj").read_text()
    steps = [int(step) for step in re.findall(r"ITEM: TIMESTEP\n(\d+)", text)]
    assert steps == [*range(0, 10000, 500), 10000, 20000, 30000, 40000]
    assert not list(replica.glob("checkpoint.*"))


@pytest.mark.lammps
def test_the_package_works_from_a_directory_with_a_space(tmp_path):
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    copy = tmp_path / "site packages"
    shutil.copytree(PROTOCOLS.parents[1], copy / "polyequil")
    protocol = copy / "polyequil/melts/protocols/svaneborg2016.in"
    protocol.write_text("# the copy in use\n" + protocol.read_text())
    command = [sys.executable, "-m", "polyequil.melts.models.kg"]
    command += ["--runs", str(tmp_path / "my runs")]
    command += ["--kappa", "1.5", "--replicas", "1", "--n-chains", "40"]
    command += ["--n-beads", "20", "--production-steps", "200", "--start-kuhn-length"]
    command += ["--protocol", "svaneborg2016", "--mainsteps", "200"]
    environment = os.environ | {"PYTHONPATH": str(copy)}
    subprocess.run(command, check=True, capture_output=True, env=environment)
    (seeds,) = (tmp_path / "my runs").glob("*/rep000/seeds.json")
    assert (seeds.parent / "final.data").exists()
    assert "# the copy in use" in (seeds.parent / "log.lammps").read_text()


# ----- the provenance covers the shared helpers (D-034) -----

RUN_HELPERS = Path(_run.__file__)


def test_regression_D034_the_provenance_hashes_the_shared_run_helpers(tmp_path):
    """D-034: write_json, MAX_SEED and lammps_info moved out of the hashed
    files into polyequil/_run.py, which no record named."""
    done = run_driver(tmp_path, "--kappa", "1.5", "--replicas", "1")
    assert done.returncode == 1  # the stand-in for LAMMPS fails; the cell is built
    (seeds,) = tmp_path.glob("*/rep000/seeds.json")
    hashed = json.loads(seeds.read_text())["provenance"]["sha256"]
    digest = hashlib.sha256(RUN_HELPERS.read_bytes()).hexdigest()
    assert hashed["../_run.py"] == digest


@given(
    model=st.sampled_from([kg.MODEL, grest.MODEL]),
    protocol=st.sampled_from(driver.PROTOCOLS),
    prepack=st.sampled_from([None, "auhl", "gamers_style"]),
    stretch=st.sampled_from([None, 0.0, 0.2]),
)
@example(model=kg.MODEL, protocol="fast_pushoff", prepack=None, stretch=None)  # D-034
def test_the_provenance_names_the_helpers_its_modules_import(
    model, protocol, prepack, stretch
):
    """Whatever the model and the options, a hashed module that imports
    polyequil._run comes with _run.py, under the path that leads to it."""
    a = argparse.Namespace(protocol=protocol, prepack=prepack, stretch=stretch)
    run = argparse.Namespace(session=argparse.Namespace(a=a), model=model)
    files = driver._hashed_files(run)
    modules = [path for name, path in files.items() if name.endswith(".py")]
    assert [m for m in modules if "polyequil._run" in m.read_text()]
    assert files["../_run.py"].resolve() == RUN_HELPERS.resolve()


@pytest.mark.lammps
@pytest.mark.parametrize(
    ("nprod", "fastuntil", "steps"),
    [
        (5000, None, list(range(0, 5001, 500))),  # the repro logged in D-021
        (300, None, [0]),  # shorter than one dump interval
        (1200, None, [0, 500, 1000]),
        (1000, 1000, [0, 500, 1000]),  # the edge that always ran
        (800, 5000, [0, 500]),  # a fastuntil given by hand beyond nprod
    ],
)
def test_regression_D021_a_dense_part_beyond_the_run_is_cut_back(
    tmp_path, nprod, fastuntil, steps
):
    """D-021: production.in stopped with 'Invalid math function' when fastuntil
    (default 10000) was beyond nprod. It now runs, and gives the trajectory of
    the same run with fastuntil = nprod passed, which always ran."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    variables = {"wca": kg.MODEL.directory, "nextfile": STAGES / "production.in"}
    variables |= {"vseed": 11, "lseed": 12, "ktheta": 0.0, "npush": 200}
    variables |= {"nprod": nprod}
    trajectories = []
    for name, dense in (("default", fastuntil), ("reference", nprod)):
        replica = cell(tmp_path / name, kuhn=False, kappa=0.0)
        command = ["lmp", "-in", str(PROTOCOLS / "fast_pushoff.in"), "-nocite"]
        command += ["-screen", "none"]
        for variable, value in (variables | {"fastuntil": dense}).items():
            if value is not None:
                command += ["-var", variable, str(value)]
        done = subprocess.run(command, cwd=replica, capture_output=True, text=True)
        log = (replica / "log.production.lammps").read_text()
        assert done.returncode == 0 and "ERROR" not in log, log[-400:]
        assert (replica / "final.data").exists()
        trajectories.append((replica / "traj.lammpstrj").read_text())
    found = re.findall(r"ITEM: TIMESTEP\n(\d+)", trajectories[0])
    assert [int(step) for step in found] == steps
    assert trajectories[0] == trajectories[1]


DUMP_GRIDS = [("production.in", "nprod"), ("nvt.in", "nprod"), ("stage.in", "nstage")]


def dump_grid_lines(name):
    """The lines of a stage file that define the dump grid, in the file's order."""
    text = (STAGES / name).read_text()
    return re.findall(r"^variable\s+(?:fastend|dumpnext)\s+equal\s+\S+$", text, re.M)


@pytest.mark.lammps
@pytest.mark.parametrize(("name", "length"), DUMP_GRIDS)
@settings(max_examples=20, deadline=None)
@given(fastuntil=st.integers(0, 10**6), steps=st.integers(1, 10**6))
@example(fastuntil=10_000, steps=5000)  # D-021's repro: the default beyond nprod
@example(fastuntil=1000, steps=1000)  # the edge, which always ran
def test_lammps_accepts_the_dump_grid_whatever_the_dense_part(
    name, length, fastuntil, steps
):
    """Generalizes D-021: LAMMPS evaluates the dump grid of a file, as the file
    defines it, for any fastuntil and run length, and the dense part it is
    given ends at the smaller of the two."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    lines = [*dump_grid_lines(name), 'print "FASTEND ${fastend} NEXT ${dumpnext}"']
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "grid.in").write_text("\n".join(lines) + "\n")
        command = ["lmp", "-in", "grid.in", "-nocite", "-screen", "none"]
        values = {"fastuntil": fastuntil, length: steps}
        for variable, value in (
            values | {"slowevery": 10000, "dumpevery": 500}
        ).items():
            command += ["-var", variable, str(value)]
        done = subprocess.run(command, cwd=tmp, capture_output=True, text=True)
        log = (Path(tmp) / "log.lammps").read_text()
    assert done.returncode == 0 and "ERROR" not in log, log[-300:]
    # NEXT is the step of the next frame, or LAMMPS's largest integer for none
    (end,) = re.findall(r"^FASTEND (\d+) NEXT \S+$", log, re.M)
    assert int(end) == min(fastuntil, steps)


@pytest.mark.parametrize(("name", "length"), DUMP_GRIDS)
@given(fastuntil=st.integers(0, 10**9), steps=st.integers(1, 10**9))
@example(fastuntil=10_000, steps=5000)  # D-021's repro
def test_the_dump_grid_is_written_with_the_clamped_end(name, length, fastuntil, steps):
    """The text of the fix of D-021, without LAMMPS: a file defines fastend as
    a*(a<b)+b*(a>=b) with a = fastuntil and b = the run length, which is their
    minimum (a comparison is 0 or 1 in LAMMPS as here), and hands stride2
    that and not fastuntil. What LAMMPS makes of the lines is the test above."""
    fastend, grid = (line.split()[-1] for line in dump_grid_lines(name))
    a, b = "${fastuntil}", f"${{{length}}}"
    assert fastend == f"{a}*({a}<{b})+{b}*({a}>={b})"
    assert grid == f"stride2(0,{b},${{slowevery}},0,${{fastend}},${{dumpevery}})"
    clamp = fastuntil * (fastuntil < steps) + steps * (fastuntil >= steps)
    assert clamp == min(fastuntil, steps)


@example(module="kg")
@given(st.sampled_from(["kg", "grest", "hsu_kremer"]))
def test_regression_D105_make_set_passes_options_the_model_takes(module):
    """D-105: tests.conftest.make_set passed SMALL_MELT's --switch-time to
    polyequil-kg, which takes no switch-on and stopped with a usage error.
    The command line it builds (LAMMPS not run) parses for every model."""
    models = importlib.import_module("polyequil.melts.models")
    model = importlib.import_module(f"{models.__name__}.{module}").MODEL
    seen = []

    def record(command, **_):
        seen.append(command)
        (runs / "set").mkdir()

    with tempfile.TemporaryDirectory() as folder:
        runs = Path(folder)
        with (
            mock.patch.object(conftest.shutil, "which", return_value="/bin/lmp"),
            mock.patch.object(conftest.subprocess, "run", side_effect=record),
        ):
            arguments = ["--kappa", "1.5"]
            if model.switch_on:  # as the response commands' tests call it
                arguments += ["--history", "isothermal", "--temperature", "0.7"]
            assert conftest.make_set(module, runs, *arguments) == runs / "set"
    (command,) = seen
    at = command.index("--runs")
    assert command[at - 1] == f"polyequil.melts.models.{module}"
    driver._parser(model).parse_args(command[at:])  # a usage error exits
