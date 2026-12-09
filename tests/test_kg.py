"""Tests of the Kremer-Grest preparation modules (polyequil.kg).

The tests marked ``lammps`` run every protocol end to end and need ``lmp`` on
PATH.
"""

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from polyequil.errors import ValidationError
from polyequil.kg import _data, build_melt, driver, make_protocol, prepack

KG = Path(driver.__file__).resolve().parent
TABLE_FILES = ("gamers.in", "svaneborg2016.in", "auhl2003.in")
PROTOCOL_FILES = ("fast_pushoff.in", "bruteforce.in", "21step.in", *TABLE_FILES)
kappas = st.floats(-1.0, 5.0)


def cell(tmp_path, *, kuhn=True, kappa=1.5, n_chains=40, n_beads=20, seed=7):
    """Build a small replica directory with build_melt and return it."""
    command = [sys.executable, "-m", "polyequil.kg.build_melt", str(tmp_path)]
    command += ["--n-beads", str(n_beads), "--n-chains", str(n_chains)]
    command += ["--kappa", str(kappa), "--root-seed", str(seed)]
    command += ["--start-kuhn-length"] if kuhn else []
    subprocess.run(command, check=True, capture_output=True)
    return tmp_path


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


@given(st.integers(0, 2**32 - 1), st.floats(3.0, 30.0))
@settings(max_examples=25, deadline=None)
def test_data_file_round_trip(tmp_path_factory, seed, box):
    tmp = tmp_path_factory.mktemp("data")
    x = np.random.default_rng(seed).uniform(-2 * box, 3 * box, size=(3, 4, 3))
    build_melt.write_data(tmp / "initial.data", x, box)
    read, read_box, data = _data.read_cell(tmp / "initial.data")
    assert read_box == box
    assert np.allclose(read, x.reshape(-1, 3), atol=2e-10)
    assert np.array_equal(data.topology.chain_id, np.arange(12) // 4)
    lines = (tmp / "initial.data").read_text().split("\n")
    start = lines.index("Atoms # angle") + 2
    assert lines[start : start + 12] == _data.atom_lines(x.reshape(-1, 3), box, 4)
    wrapped, images = _data.wrap(x.reshape(-1, 3), box)
    assert np.all((wrapped >= 0.0) & (wrapped < box))
    assert np.allclose(wrapped + images * box, x.reshape(-1, 3))


def test_read_cell_rejects_a_box_that_is_not_cubic(tmp_path):
    x = np.random.default_rng(0).uniform(0.0, 4.0, size=(1, 4, 3))
    build_melt.write_data(tmp_path / "initial.data", x, 4.0)
    text = (tmp_path / "initial.data").read_text()
    (tmp_path / "initial.data").write_text(text.replace("4.0 ylo", "5.0 ylo"))
    with pytest.raises(ValidationError, match="cubic"):
        _data.read_cell(tmp_path / "initial.data")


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
    command = [sys.executable, "-m", "polyequil.kg.build_melt", "--n-beads", "20"]
    done = subprocess.run([*command, "--dry-run", *arguments], capture_output=True)
    assert done.returncode == 2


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


@pytest.mark.parametrize("method", ["auhl", "gamers_style"])
def test_prepack_is_reproducible_and_keeps_the_topology(tmp_path, method):
    outputs = []
    for name in ("a", "b"):
        # 80 chains: the box must be at least 3 d = 12 sigma for auhl
        replica = cell(tmp_path / name, n_chains=80)
        command = [sys.executable, "-m", "polyequil.kg.prepack", str(replica)]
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
    defined = {"kg", "vseed", "lseed", "ktheta", "nprod", "r0push", "checkpoint"}
    texts = [(KG / protocol).read_text(), (KG / "production.in").read_text()]
    texts += [(KG / "resume.in").read_text()]
    if protocol in TABLE_FILES:
        command = [sys.executable, "-m", "polyequil.kg.make_protocol", str(replica)]
        subprocess.run([*command, protocol], check=True, capture_output=True)
        texts += [(KG / "handover.in").read_text()]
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


def options(*arguments):
    return driver._parser().parse_args(list(arguments))


def test_set_suffix_names_the_preparation():
    assert driver._set_suffix(options()) == "_fjc"
    assert driver._set_suffix(options("--start-kuhn-length")) == "_msid_matching_fixed"
    full = options(
        "--start-kuhn-length", "--angle-distribution", "cone",
        "--prepack", "auhl", "--protocol", "gamers",
    )  # fmt: skip
    assert driver._set_suffix(full) == "_msid_matching_cone_prepack_auhl_gamers"


@pytest.mark.parametrize(
    "arguments",
    [
        ["--prepak", "auhl"],
        ["--mainsteps", "5"],
        ["--steps-per-ps", "10"],
        ["--protocol", "21step", "--steps-per-ps", "0"],
        ["--angle-distribution", "cone"],
        ["--protocol", "auhl2003"],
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
    command = [sys.executable, "-m", "polyequil.kg.driver", "--runs", str(tmp_path)]
    done = subprocess.run([*command, *arguments], capture_output=True)
    assert done.returncode == 2
    assert not any(tmp_path.iterdir())


def run_driver(runs, *arguments, lammps="false"):
    """Run driver.py on a tiny system with a stand-in for LAMMPS."""
    command = [sys.executable, "-m", "polyequil.kg.driver", "--runs", str(runs)]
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
    assert set(provenance["sha256"]) >= {"gamers.in", "handover.in", "driver.py"}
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


def test_a_locked_replica_is_skipped(tmp_path):
    replica = tmp_path / "N20_k1.5_fjc/rep000"
    replica.mkdir(parents=True)
    (replica / ".lock").write_text("held by a test")
    done = run_driver(tmp_path, "--kappa", "1.5", "--replicas", "1")
    assert done.returncode == 0 and "locked" in done.stdout
    assert not (replica / "initial.data").exists()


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
    fake = tmp_path / "fake_lmp"
    fake.write_text(
        '#!/bin/sh\n[ "$1" = "-h" ] && exit 0\ntouch started\nexec sleep 60\n'
    )
    fake.chmod(0o755)
    command = [
        sys.executable,
        "-m",
        "polyequil.kg.driver",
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
        "polyequil.kg.make_protocol",
        str(replica),
        "gamers.in",
    ]
    subprocess.run(command, check=True, capture_output=True)
    command = [
        sys.executable,
        "-m",
        "polyequil.kg.prepack",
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
    fake = tmp_path / "fake_lmp"
    fake.write_text('#!/bin/sh\n[ "$1" = "-h" ] && exit 0\necho "$@" > called\n')
    fake.chmod(0o755)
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


@pytest.mark.lammps
@pytest.mark.parametrize(
    "protocol", [name.removesuffix(".in") for name in PROTOCOL_FILES]
)
def test_protocols_run_end_to_end(tmp_path, protocol):
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    command = [sys.executable, "-m", "polyequil.kg.driver", "--runs", str(tmp_path)]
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
def test_an_interrupted_production_continues(tmp_path):
    """Stopped after a checkpoint, a run resumes and has every frame once."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    command = [sys.executable, "-m", "polyequil.kg.driver", "--runs", str(tmp_path)]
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
    shutil.copytree(KG.parent, copy / "polyequil")
    protocol = copy / "polyequil/kg/svaneborg2016.in"
    protocol.write_text("# the copy in use\n" + protocol.read_text())
    command = [sys.executable, "-m", "polyequil.kg.driver"]
    command += ["--runs", str(tmp_path / "my runs")]
    command += ["--kappa", "1.5", "--replicas", "1", "--n-chains", "40"]
    command += ["--n-beads", "20", "--production-steps", "200", "--start-kuhn-length"]
    command += ["--protocol", "svaneborg2016", "--mainsteps", "200"]
    environment = os.environ | {"PYTHONPATH": str(copy)}
    subprocess.run(command, check=True, capture_output=True, env=environment)
    (seeds,) = (tmp_path / "my runs").glob("*/rep000/seeds.json")
    assert (seeds.parent / "final.data").exists()
    assert "# the copy in use" in (seeds.parent / "log.lammps").read_text()
