"""The aligning field, the chi estimator, and the polyequil-chi command.

The tests marked ``lammps`` need ``lmp`` on PATH with the PYTHON package (and
NumPy in its interpreter). The one that checks the C++ fix also needs cmake
and the environment variable ``POLYEQUIL_LAMMPS_SRC``: the ``src`` directory
of the LAMMPS source tree of exactly the version of ``lmp``.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from polyequil._run import lammps_info
from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import CHI_DIRECTIONS, CHI_WEIGHTS
from polyequil.errors import ValidationError
from polyequil.io.lammps import read_data, read_log
from polyequil.observables.structure import order_tensor, q_components, segments
from polyequil.orientational_susceptibility import driver
from polyequil.orientational_susceptibility.estimate import (
    chi_from_response,
    fit_response,
    response_fit,
    run_means,
)
from polyequil.orientational_susceptibility.field import (
    TENSOR_COLUMNS,
    TENSOR_ROWS,
    chain_segments,
    component_weights,
    field_forces,
    lammps_setup,
    mean_p2,
    unit_direction,
)
from tests.conftest import chain_frame, rod_order, with_kg_forcefield
from tests.strategies import directions, frames

HERE = Path(driver.__file__).resolve().parent
STAGES = HERE.parent / "melts" / "stages"
BIG_BOX = Box(lo=np.zeros(3), lengths=np.full(3, 20.0))
strengths = st.floats(-2.0, 2.0, allow_nan=False)
SERIES = (1 / 5, 1 / 35, -1 / 175)  # <P2> = a/5 + a^2/35 - a^3/175, design T8
STANDARD_FIELDS = np.array(driver.field_strengths(driver.DEFAULT_STRENGTHS))


def field_of(frame, h, n):
    """Field forces, energy and tensor of a frame's one-bond segments."""
    first, last = frame.topology.pairs_at_separation(1)
    return field_forces(
        frame.positions, first, last, frame.box.lengths, strength=h, direction=n
    )


# ============================================================
# the field
# ============================================================


@settings(deadline=None)
@given(frames(BIG_BOX), strengths, directions())
def test_force_is_minus_the_gradient_of_the_energy(frame, h, n):
    forces, _, _ = field_of(frame, h, n)
    x = np.array(frame.positions)
    first, last = frame.topology.pairs_at_separation(1)
    step = 1e-6
    numeric = np.empty_like(x)
    for index in np.ndindex(*x.shape):
        energies = []
        for sign in (1.0, -1.0):
            moved = x.copy()
            moved[index] += sign * step
            energies.append(
                field_forces(
                    moved, first, last, BIG_BOX.lengths, strength=h, direction=n
                )[1]
            )
        numeric[index] = -(energies[0] - energies[1]) / (2.0 * step)
    np.testing.assert_allclose(forces, numeric, rtol=1e-5, atol=1e-6)


@settings(deadline=None)
@given(frames(BIG_BOX), strengths, directions())
def test_field_exerts_no_net_force_and_no_force_along_a_bond(frame, h, n):
    forces, energy, tensor = field_of(frame, h, n)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-9)
    first, last = frame.topology.pairs_at_separation(1)
    u, _ = segments(frame, 1)
    for s in range(first.size):  # one bond at a time: its pair force is transverse
        pair, _, _ = field_forces(
            frame.positions,
            first[s : s + 1],
            last[s : s + 1],
            BIG_BOX.lengths,
            strength=h,
            direction=n,
        )
        assert abs(pair[last[s]] @ u[s]) < 1e-9
    cosines = u @ (n / np.linalg.norm(n))  # U summed bond by bond, independently
    assert energy == pytest.approx(-h * np.sum(1.5 * cosines**2 - 0.5), abs=1e-9)
    assert -0.5 - 1e-12 <= mean_p2(tensor, n) <= 1.0 + 1e-12


@given(frames(BIG_BOX), directions())
def test_zero_field_exerts_no_force(frame, n):
    forces, energy, _ = field_of(frame, 0.0, n)
    assert not forces.any() and energy == 0.0


@settings(deadline=None)
@given(frames(BIG_BOX), strengths, directions(), st.integers(-2, 2))
def test_field_is_unchanged_by_image_shifts_and_by_reversing_the_axis(
    frame, h, n, shift
):
    forces, energy, tensor = field_of(frame, h, n)
    first, last = frame.topology.pairs_at_separation(1)
    moved = np.array(frame.positions)
    moved[::2] += shift * BIG_BOX.lengths  # every other bead into another image
    again = field_forces(
        moved, first, last, BIG_BOX.lengths, strength=h, direction=-np.asarray(n)
    )
    np.testing.assert_allclose(again[0], forces, atol=1e-8)
    assert again[1] == pytest.approx(energy, abs=1e-8)
    np.testing.assert_allclose(again[2], tensor, atol=1e-10)


@given(frames(BIG_BOX))
def test_tensor_and_segments_match_the_observables(frame):
    """Oracle: the field sees the segments and the order tensor S_Q(0) is made of."""
    _, _, tensor = field_of(frame, 0.3, (0, 0, 1))
    np.testing.assert_allclose(tensor, order_tensor(frame).values, atol=1e-12)
    first, last = chain_segments(frame.topology.chain_id)
    expected = frame.topology.pairs_at_separation(1)
    assert first.tolist() == expected[0].tolist()
    assert last.tolist() == expected[1].tolist()


@given(frames(BIG_BOX))
def test_the_two_directions_probe_the_two_classes_of_the_q_basis(frame):
    """conventions.CHI_DIRECTIONS: [001] is q2 alone, [111] is q3 + q4 + q5."""
    _, _, tensor = field_of(frame, 0.0, (0, 0, 1))
    q = q_components(segments(frame, 1)[0]).mean(axis=0)
    axis = mean_p2(tensor, CHI_DIRECTIONS["axis"])
    diagonal = mean_p2(tensor, CHI_DIRECTIONS["diagonal"])
    assert axis == pytest.approx(np.sqrt(6.0) / 2.0 * q[1], abs=1e-12)
    assert diagonal == pytest.approx((q[2] + q[3] + q[4]) / np.sqrt(2.0), abs=1e-12)


def test_force_on_one_bond_is_the_closed_form():
    # bond at 45 degrees to z in the xz plane: c = 1/sqrt2, |F| = 3 h c sqrt(1-c^2)/r
    r, h = 2.0, 0.4
    x = [[0.0, 0.0, 0.0], [r / np.sqrt(2.0), 0.0, r / np.sqrt(2.0)]]
    forces, energy, _ = field_forces(
        x, [0], [1], [50.0] * 3, strength=h, direction=[0, 0, 5]
    )
    assert np.linalg.norm(forces[1]) == pytest.approx(3.0 * h * 0.5 / r)
    assert forces[1][2] > 0.0 > forces[1][0]  # turns the bond towards z
    assert energy == pytest.approx(-h * 0.25)  # P2 = (3/2)(1/2) - 1/2


@pytest.mark.parametrize(
    "bad",
    [
        {"direction": [0, 0, 0]},
        {"direction": [1, np.nan, 0]},
        {"direction": [1, 0]},
        {"positions": [[0.0, 0.0]]},
        {"first": [], "last": []},
        {"first": [0], "last": [0]},
        {"lengths": [10.0, 10.0]},
    ],
)
def test_field_refuses_bad_input(bad):
    arguments = {
        "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        "first": [0],
        "last": [1],
        "lengths": [10.0, 10.0, 10.0],
        "direction": [0, 0, 1],
    } | bad
    direction = arguments.pop("direction")
    with pytest.raises(ValueError, match=r"direction|positions|first|zero length"):
        field_forces(**arguments, strength=0.1, direction=direction)


@given(frames(BIG_BOX), directions())
def test_component_weights_project_the_stored_components(frame, n):
    """The log's six components give the same <P2> as the 3 x 3 tensor."""
    _, _, tensor = field_of(frame, 0.0, n)
    stored = tensor[TENSOR_ROWS, TENSOR_COLUMNS]
    assert stored @ component_weights(n) == pytest.approx(mean_p2(tensor, n), abs=1e-12)
    u = segments(frame, 1)[0] @ (n / np.linalg.norm(n))  # and as the mean of P2
    assert mean_p2(tensor, n) == pytest.approx(np.mean(1.5 * u**2 - 0.5), abs=1e-12)


@given(directions())
def test_unit_direction_has_unit_length(n):
    assert np.linalg.norm(unit_direction(n)) == pytest.approx(1.0)


@given(frames(BIG_BOX), st.integers(1, 12))
def test_chain_segments_are_the_pairs_of_the_topology(frame, n_s):
    first, last = chain_segments(frame.topology.chain_id, n_s)
    want_first, want_last = frame.topology.pairs_at_separation(n_s)
    assert first.tolist() == want_first.tolist()
    assert last.tolist() == want_last.tolist()


@pytest.mark.parametrize("n_s", [2, 3])
def test_longer_segments_give_the_order_tensor_of_the_observable(n_s):
    """The field of n_s-bond segments drives exactly what S_Q of n_s measures."""
    frame = chain_frame(3, chain_lengths=(12, 7, 12) * 10, box_length=30.0)
    first, last = chain_segments(frame.topology.chain_id, n_s)
    assert first.size == 10 * (2 * (12 - n_s) + 7 - n_s)
    n = [1.0, 2.0, 3.0]
    forces, energy, tensor = field_forces(
        frame.positions, first, last, frame.box.lengths, strength=0.3, direction=n
    )
    want = order_tensor(frame, segment_bonds=n_s).values
    np.testing.assert_allclose(tensor, want, atol=1e-12)
    assert energy == pytest.approx(-0.3 * first.size * mean_p2(want, n), rel=1e-12)
    np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("molecule", "segment_bonds", "message"),
    [
        ([1, 2, 1, 2], 1, "not contiguous"),
        ([1, 1, 2, 2, 1], 2, "not contiguous"),
        ([1, 1, 1], 0, "at least 1"),
        ([1, 1, 1], 1.5, "integer"),
        ([1, 1, 1], True, "integer"),
        ([[1, 1], [2, 2]], 1, "one-dimensional"),
    ],
)
def test_chain_segments_refuse_what_they_cannot_tell_apart(
    molecule, segment_bonds, message
):
    with pytest.raises(ValueError, match=message):
        chain_segments(molecule, segment_bonds)


def test_chain_segments_of_chains_too_short_are_none():
    first, last = chain_segments([1, 1, 2, 2], 2)
    assert first.size == 0 and last.size == 0


@pytest.mark.parametrize("segment_bonds", [0, -2, 1.5])
def test_lammps_setup_refuses_a_bad_segment_length(segment_bonds):
    with pytest.raises(ValueError, match="segment_bonds"):
        lammps_setup(0.1, 0.0, 0.0, 1.0, segment_bonds)


# ============================================================
# the estimator
# ============================================================


def test_T8_sampled_rods_give_the_series_and_a_zero_index():
    """Rods drawn from exp(a P2): chi = 1/5 and c2 = 1/35 at T = 1 (design T8)."""
    rng = np.random.default_rng(20261209)
    replicas, rods = 6, 400_000
    order = np.empty((2, replicas, STANDARD_FIELDS.size))
    for index in np.ndindex(*order.shape):
        a = STANDARD_FIELDS[index[2]]
        x = rng.uniform(0.0, 1.0, 2 * rods)  # cos(theta); rejection sampling
        p2 = 1.5 * x * x - 0.5
        keep = rng.uniform(0.0, np.exp(abs(a)), x.size) < np.exp(a * p2)
        order[index] = p2[keep].mean()
    result = chi_from_response(STANDARD_FIELDS, order[0], order[1])
    assert abs(result.chi.value - SERIES[0]) < 4.0 * result.chi.error
    assert result.chi.error < 0.01 * SERIES[0]  # the test has the power to fail
    for fit in (result.axis, result.diagonal):
        assert abs(fit.curvature.value - SERIES[1]) < 4.0 * fit.curvature.error
        assert abs(fit.offset.value) < 4.0 * fit.offset.error
        assert abs(fit.chi_cubic.value - SERIES[0]) < 4.0 * fit.chi_cubic.error
        assert abs(fit.chi_pair.value - SERIES[0]) < 4.0 * fit.chi_pair.error
    assert abs(result.isotropy_z) < 4.0


def test_series_matches_quadrature():
    """The T8 coefficients against an independent integral, to the next order."""
    for a in (-0.2, -0.05, 0.05, 0.2):
        series = sum(c * a ** (k + 1) for k, c in enumerate(SERIES))
        assert rod_order(a)[0] == pytest.approx(series, abs=2.0 * abs(a) ** 4 / 175)


coefficients = hnp.arrays(
    np.float64, (3, 3), elements=st.floats(-1.0, 1.0, allow_nan=False, width=32)
)


@given(coefficients)
def test_fit_recovers_an_exact_quadratic(c):
    h = STANDARD_FIELDS
    order = c[:, :1] + c[:, 1:2] * h + c[:, 2:] * h**2
    np.testing.assert_allclose(fit_response(h, order), c, atol=1e-9)
    shuffled = np.argsort(np.sin(np.arange(h.size)))  # any order of the fields
    np.testing.assert_allclose(
        fit_response(h[shuffled], order[:, shuffled]), c, atol=1e-9
    )


@given(coefficients, coefficients)
def test_chi_is_the_weighted_mean_of_the_two_directions(c_axis, c_diagonal):
    h = STANDARD_FIELDS
    axis = c_axis[:, :1] + c_axis[:, 1:2] * h + c_axis[:, 2:] * h**2
    diagonal = c_diagonal[:, :1] + c_diagonal[:, 1:2] * h + c_diagonal[:, 2:] * h**2
    result = chi_from_response(h, axis, diagonal)
    se = [np.std(c[:, 1], ddof=1) / np.sqrt(3.0) for c in (c_axis, c_diagonal)]
    expected = 0.4 * c_axis[:, 1].mean() + 0.6 * c_diagonal[:, 1].mean()
    assert result.chi.value == pytest.approx(expected, abs=1e-9)
    assert result.chi.error == pytest.approx(
        np.hypot(0.4 * se[0], 0.6 * se[1]), abs=1e-9
    )
    assert CHI_WEIGHTS == {"axis": 0.4, "diagonal": 0.6}
    np.testing.assert_allclose(result.axis.per_replica, c_axis[:, 1], atol=1e-9)


def test_checks_expose_a_response_the_quadratic_cannot_describe():
    h = STANDARD_FIELDS
    cubic = np.array([0.2 * h - 2.0 * h**3, 0.2 * h - 2.0 * h**3 + 1e-4 * h])
    fit = response_fit(h, cubic)
    assert abs(fit.chi_cubic.value - 0.2) < 1e-3  # the cubic fit finds the slope
    assert fit.chi.value < 0.2 - 0.02  # the quadratic one is biased, visibly
    few = response_fit(h[2:5], cubic[:, 2:5])  # three fields: no cubic check
    assert few.chi_cubic is None and few.chi_pair is not None
    assert response_fit([0.0, 0.1, 0.2], cubic[:, :3]).chi_pair is None


@given(
    hnp.arrays(np.float64, st.integers(4, 30), elements=st.floats(-5, 5)),
    st.integers(0, 2),
)
def test_run_means_average_the_kept_samples(values, discard):
    time = np.arange(values.size, dtype=float)
    mean, first, second = run_means(time, values, discard=discard)
    kept = values[discard:]
    assert mean == pytest.approx(kept.mean(), abs=1e-12)
    half = kept.size // 2
    assert first == pytest.approx(kept[:half].mean(), abs=1e-12)
    assert second == pytest.approx(kept[half:].mean(), abs=1e-12)


def test_estimator_refuses_bad_input():
    h = [-0.1, 0.0, 0.1]
    good = [[-0.02, 0.0, 0.02], [-0.021, 0.0, 0.021]]
    with pytest.raises(ValidationError, match="at least two replicas"):
        response_fit(h, good[:1])
    with pytest.raises(ValidationError, match="strengths repeat"):
        fit_response([0.1, 0.1, 0.2], good)
    with pytest.raises(ValidationError, match="finite"):
        fit_response(h, [[np.nan, 0.0, 0.1]])
    with pytest.raises(ValidationError, match="degree"):
        fit_response(h, good, degree=3)
    with pytest.raises(ValidationError, match="more than 2 strengths"):
        response_fit(h[:2], [[0.0, 0.1], [0.0, 0.1]])
    with pytest.raises(ValidationError, match="real numbers"):
        fit_response(["a", "b", "c"], good)
    with pytest.raises(ValidationError, match="must be"):
        fit_response(h, [0.0, 0.1, 0.2])
    with pytest.raises(ValidationError, match="need two"):
        run_means([0.0, 1.0], [1.0, 2.0], discard=1.0)
    with pytest.raises(ValidationError, match="discard"):
        run_means([0.0, 1.0], [1.0, 2.0], discard=-1.0)


# ============================================================
# the command
# ============================================================

# Stands in for LAMMPS: writes the log a melt with chi = 0.2 (axis) or 0.3
# (diagonal) and c2 = 0.05 would give, without noise.
FAKE_LAMMPS = """#!{python}
import sys
start = sys.argv.index("-var")
v = dict(zip(sys.argv[start + 1::3], sys.argv[start + 2::3]))
h, n = float(v["h"]), [float(v[k]) for k in ("nx", "ny", "nz")]
norm = sum(c * c for c in n)
p = (0.2 if n[0] == 0 else 0.3) * h + 0.05 * h * h
pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
q = " ".join(repr(p * (n[i] * n[j] / norm - (i == j) / 3)) for i, j in pairs)
rows = ["Step Time Temp v_qxx v_qyy v_qzz v_qxy v_qxz v_qyz"]
for k in range(0, int(v["nsteps"]) + 1, 10):
    rows.append(f"{{k}} {{k * float(v['dt'])}} 1.0 {{q}}")
rows += ["Loop time of 1", "Total wall time: 0:00:00", ""]
open("log.lammps", "w").write("\\n".join(rows))
open("variables.txt", "w").write(repr(v))
"""


def fake_set(tmp_path, replicas=4):
    """A run set of finished replicas (empty restart files) and a fake LAMMPS."""
    set_dir = tmp_path / "N20_k1.5_fjc"
    for r in range(replicas):
        replica = set_dir / f"rep{r:03d}"
        replica.mkdir(parents=True)
        (replica / "final.restart").write_bytes(b"")
        (replica / "seeds.json").write_text(json.dumps({"kappa": 1.5}))
    fake = tmp_path / "fake_lammps"
    fake.write_text(FAKE_LAMMPS.format(python=sys.executable))
    fake.chmod(0o755)
    return set_dir, fake


def run_chi(set_dir, fake, *arguments):
    command = [sys.executable, "-m", "polyequil.orientational_susceptibility.driver"]
    command += [
        str(set_dir),
        "--lammps",
        str(fake),
        "--discard",
        "1",
        "--run-time",
        "2",
    ]
    return subprocess.run([*command, *arguments], capture_output=True, text=True)


def test_command_runs_every_field_and_combines_the_directions(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    done = run_chi(set_dir, fake)
    assert done.returncode == 0, done.stderr
    report = json.loads((set_dir / "chi" / "chi.json").read_text())
    assert report["fields"] == STANDARD_FIELDS.tolist()
    assert report["axis"]["parents"] == ["rep000", "rep002"]
    assert report["diagonal"]["parents"] == ["rep001", "rep003"]
    assert report["axis"]["chi"]["value"] == pytest.approx(0.2, abs=1e-9)
    assert report["diagonal"]["chi"]["value"] == pytest.approx(0.3, abs=1e-9)
    assert report["chi"]["value"] == pytest.approx(0.26, abs=1e-9)  # (2x0.2 + 3x0.3)/5
    assert report["axis"]["curvature"]["value"] == pytest.approx(0.05, abs=1e-9)
    assert np.allclose(report["diagonal"]["undriven_order"]["value"], 0.0, atol=1e-12)
    assert report["options"]["ktheta"] == 1.5
    logs = sorted(p.parent.name for p in (set_dir / "chi/rep001").glob("*/log.lammps"))
    assert logs == sorted(f"h{h:+.4f}" for h in STANDARD_FIELDS)
    # a second call runs nothing and agrees; other options are refused
    again = run_chi(set_dir, fake)
    assert "0 runs to do" in again.stdout
    refused = run_chi(set_dir, fake, "--strengths", "0.3")
    assert refused.returncode == 1 and "other options" in refused.stderr


def test_command_refuses_a_plugin_built_for_another_lammps(tmp_path):
    """LAMMPS only logs the mismatch and loads the plugin; the command must stop."""
    set_dir, fake = fake_set(tmp_path)
    text = fake.read_text().replace(
        'rows = ["Step',
        'rows = ["  compiled for LAMMPS version 1, loaded into 2", "Step',
    )
    assert text != fake.read_text()
    fake.write_text(text)
    done = run_chi(set_dir, fake)
    assert done.returncode == 1 and "another LAMMPS version" in done.stderr
    assert not (set_dir / "chi" / "chi.json").exists()


MISMATCH = '"  compiled for LAMMPS version 1, loaded into LAMMPS version 2", "Step'


def test_regression_D015_a_mismatched_plugin_is_refused_again_on_a_rerun(tmp_path):
    """D-015: the logs of an unsafe plugin are never analysed, however often asked."""
    set_dir, fake = fake_set(tmp_path)
    good = fake.read_text()
    fake.write_text(good.replace('"Step', MISMATCH))
    for _ in range(2):  # the second call used to find the runs "finished"
        done = run_chi(set_dir, fake)
        assert done.returncode == 1 and "another LAMMPS version" in done.stderr
        assert not (set_dir / "chi" / "chi.json").exists()
    fake.write_text(good)  # a plugin of the right version: every run is made again
    done = run_chi(set_dir, fake)
    assert done.returncode == 0 and "28 runs to do" in done.stdout


def test_regression_D016_options_are_recorded_before_the_first_run(tmp_path):
    """D-016: runs of an invocation that failed are not reused under other options."""
    set_dir, fake = fake_set(tmp_path)
    good = fake.read_text()
    # a LAMMPS that dies at the strongest field, after the other runs finished
    fake.write_text(good.replace("norm = sum", "h < 0.15 or sys.exit(1)\nnorm = sum"))
    assert run_chi(set_dir, fake).returncode == 1
    assert not (set_dir / "chi" / "chi.json").exists()
    fake.write_text(good)
    for other in (["--root-seed", "5"], ["--ktheta", "3.0"], ["--strengths", "0.3"]):
        refused = run_chi(set_dir, fake, *other)
        assert refused.returncode == 1 and "other options" in refused.stderr
    (set_dir / "chi" / "options.json").write_text("{")  # unreadable: refused by name
    broken = run_chi(set_dir, fake)
    assert broken.returncode == 1 and "options.json" in broken.stderr


def test_regression_D017_direction_follows_the_replica_number(tmp_path):
    """D-017: a replica that finishes later does not relabel the others' runs."""
    set_dir, fake = fake_set(tmp_path, replicas=6)
    late = set_dir / "rep003" / "final.restart"
    late.unlink()
    first = run_chi(set_dir, fake)
    assert first.returncode == 0, first.stderr
    report = json.loads((set_dir / "chi" / "chi.json").read_text())
    assert report["axis"]["parents"] == ["rep000", "rep002", "rep004"]
    assert report["diagonal"]["parents"] == ["rep001", "rep005"]
    late.write_bytes(b"")
    second = run_chi(set_dir, fake)
    assert second.returncode == 0 and "7 runs to do" in second.stdout
    report = json.loads((set_dir / "chi" / "chi.json").read_text())
    assert report["axis"]["parents"] == ["rep000", "rep002", "rep004"]
    assert report["diagonal"]["parents"] == ["rep001", "rep003", "rep005"]
    assert report["chi"]["value"] == pytest.approx(0.26, abs=1e-9)  # was 0.173
    assert report["axis"]["chi_per_parent"] == pytest.approx([0.2] * 3, abs=1e-9)


@example([0, 1, 2, 4, 5])
@given(st.lists(st.integers(0, 999), min_size=1, max_size=12, unique=True))
def test_direction_and_seed_depend_only_on_the_replica_number(numbers):
    """Generalizes D-017: whichever replicas are present, each keeps its own."""
    for number in numbers:
        name = f"rep{number:03d}"
        assert driver.replica_number(name) == number
        assert driver.direction_name(number) == ("axis", "diagonal")[number % 2]
    with pytest.raises(ValidationError, match="rep"):
        driver.replica_number("replica7")


def test_regression_D018_a_response_off_the_field_axis_is_reported(tmp_path):
    """D-018: a field that drives the wrong axis shows in the undriven response."""
    set_dir, fake = fake_set(tmp_path)
    # a LAMMPS whose field is along z whatever direction it is given
    wrong = fake.read_text().replace("norm = sum", "n = [0.0, 0.0, 1.0]\nnorm = sum")
    assert wrong != fake.read_text()
    fake.write_text(wrong)
    done = run_chi(set_dir, fake)
    assert done.returncode == 0, done.stderr
    report = json.loads((set_dir / "chi" / "chi.json").read_text())
    undriven = report["diagonal"]["undriven_response"]
    assert max(np.abs(undriven["value"])) > 0.05  # of the order of chi itself
    assert max(np.abs(report["axis"]["undriven_response"]["value"])) < 1e-9
    # the average over +-h, the only check before, sees next to nothing
    assert max(np.abs(report["diagonal"]["undriven_order"]["value"])) < 1e-3
    assert "undriven response" in done.stdout


def test_command_needs_two_parents_per_direction(tmp_path):
    set_dir, fake = fake_set(tmp_path, replicas=3)
    done = run_chi(set_dir, fake)
    assert done.returncode == 1 and "need at least 2 of each" in done.stderr


@pytest.mark.parametrize(
    "arguments",
    [
        ["--strengths", "0"],
        ["--strengths", "1.5"],
        ["--run-time", "0"],
        ["--jobs", "0"],
        ["--segment-bonds", "0"],
    ],
)
def test_command_refuses_bad_options(tmp_path, arguments):
    set_dir, fake = fake_set(tmp_path)
    assert run_chi(set_dir, fake, *arguments).returncode == 2


def test_command_passes_and_records_the_segment_length(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    done = run_chi(set_dir, fake, "--segment-bonds", "3")
    assert done.returncode == 0, done.stderr
    passed = [eval(p.read_text()) for p in (set_dir / "chi").glob("*/*/variables.txt")]
    assert len(passed) == 4 * STANDARD_FIELDS.size
    assert {v["nseg"] for v in passed} == {"3"}
    report = json.loads((set_dir / "chi" / "chi.json").read_text())
    assert report["options"]["segment_bonds"] == 3
    # chi of other segments is another quantity: never mixed into this set
    refused = run_chi(set_dir, fake)
    assert refused.returncode == 1 and "segment_bonds" in refused.stderr


def test_a_set_made_before_segment_bonds_existed_used_one_bond(tmp_path):
    set_dir, fake = fake_set(tmp_path)
    assert run_chi(set_dir, fake).returncode == 0
    path = set_dir / "chi" / "options.json"
    options = json.loads(path.read_text())
    assert options.pop("segment_bonds") == 1
    path.write_text(json.dumps(options))
    again = run_chi(set_dir, fake)
    assert again.returncode == 0 and "0 runs to do" in again.stdout
    refused = run_chi(set_dir, fake, "--segment-bonds", "2")
    assert refused.returncode == 1 and "segment_bonds" in refused.stderr


def test_seeds_are_valid_and_distinct():
    seeds = {driver.langevin_seed(0, r, k) for r in range(8) for k in range(7)}
    assert len(seeds) == 56 and all(1 <= s <= 900_000_000 for s in seeds)
    assert driver.langevin_seed(1, 0, 0) != driver.langevin_seed(0, 0, 0)


def lammps_lines(text):
    """The commands of a LAMMPS text: no comments, single spaces."""
    lines = [line.split("#")[0].split() for line in text.splitlines()]
    return [" ".join(words) for words in lines if words]


def test_response_runs_use_the_model_of_production():
    """response.in sets the force field and fixes exactly as a continued
    production does (production.in with resume = 1): the lines of the
    Kremer-Grest forcefield.in it includes, then the two fixes."""
    production = (STAGES / "production.in").read_text()
    resumed = lammps_lines(with_kg_forcefield(production))
    start = resumed.index("bond_style fene")
    assert resumed[start - 1] == '"read_restart ${checkpoint}" &'
    # the two fixes are commands of the same `if`: quoted, with a continuation
    model = [line.removesuffix(" &").strip('"') for line in resumed[start : start + 13]]
    assert model[11:] == [
        "fix integrate all nve",
        "fix thermostat all langevin 1.0 1.0 2.0 ${lseed} zero yes",
    ]
    response = lammps_lines((HERE / "response.in").read_text())
    start = response.index("bond_style fene")
    assert response[start : start + len(model)] == model
    assert f"timestep    {driver.PRODUCTION_DT}" in production


def test_every_lammps_variable_is_passed():
    text = (HERE / "response.in").read_text() + (HERE / "field.in").read_text()
    used = {word.split("}")[0] for word in text.split("${")[1:]}
    assert used == set(driver.LAMMPS_VARIABLES)


# ============================================================
# in LAMMPS
# ============================================================

RODS = 1000
ROD_BOX = 30.0
RODS_IN = """
units       lj
atom_style  angle
boundary    p p p
read_data   rods.data
bond_style  harmonic
bond_coeff  1 ${bondk} 1.0
pair_style  zero 1.0
pair_coeff  * *
comm_modify cutoff 2.5
velocity    all create 1.0 ${seed} dist gaussian
fix         integrate all nve
if "${langevin} == 1" then "fix thermostat all langevin 1.0 1.0 1.0 ${seed}"
include     "${here}/field.in"
variable    conserved equal etotal+${addfield}*v_efield
timestep    ${dt}
thermo_style custom step time temp pe etotal v_conserved v_efield &
            v_qxx v_qyy v_qzz v_qxy v_qxz v_qyz
thermo_modify norm no format float %.15g
thermo      ${thermoevery}
if "${dump} == 1" then "dump d all custom 1 forces.dump id fx fy fz" &
  "dump_modify d sort id format float %.17g"
run         ${nsteps}
"""


def need_lammps(package):
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    if package not in lammps_info(["lmp"])[1]:
        pytest.skip(f"lmp lacks the {package} package")


def write_rods(directory, seed=1, lengths=(1.0, 1.0)):
    """Dumbbells at random places and orientations, wrapped into the box.

    Their lengths are uniform in ``lengths``: unequal ones where the 1/r of
    the field's force has to be seen (DEFECTS.md D-019).
    """
    rng = np.random.default_rng(seed)
    centre = rng.uniform(0.0, ROD_BOX, (RODS, 3))
    u = rng.normal(size=(RODS, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    half = 0.5 * rng.uniform(*lengths, (RODS, 1)) * u
    ends = np.stack([centre - half, centre + half], axis=1).reshape(-1, 3)
    lines = ["rods", "", f"{2 * RODS} atoms", f"{RODS} bonds", "1 atom types"]
    lines += ["1 bond types", ""]
    lines += [f"0 {ROD_BOX} {a}lo {a}hi" for a in "xyz"]
    lines += ["", "Masses", "", "1 1.0", "", "Atoms # angle", ""]
    for k, x in enumerate((ends % ROD_BOX).tolist()):
        lines.append(f"{k + 1} {k // 2 + 1} 1 {x[0]!r} {x[1]!r} {x[2]!r}")
    lines += ["", "Bonds", ""]
    lines += [f"{k + 1} 1 {2 * k + 1} {2 * k + 2}" for k in range(RODS)]
    (directory / "rods.data").write_text("\n".join(lines) + "\n")
    (directory / "rods.in").write_text(RODS_IN)
    return ends % ROD_BOX


def run_rods(directory, **variables):
    """Run rods.in (bond stiffness bondk; 0 leaves the field as the only force)."""
    values = {
        "here": HERE, "h": 0.5, "nx": 0, "ny": 0, "nz": 1, "seed": 4711,
        "langevin": 0, "dt": 0.002, "nsteps": 0, "thermoevery": 10, "dump": 0,
        "bondk": 500.0, "addfield": 1, "fieldfix": "python", "plugin": "none",
        "nseg": 1,
    } | variables  # fmt: skip
    command = ["lmp", "-in", "rods.in", "-nocite", "-screen", "none"]
    for name, value in values.items():
        command += ["-var", name, str(value)]
    subprocess.run(command, check=True, capture_output=True, cwd=directory)
    return read_log(directory / "log.lammps")


@pytest.mark.lammps
def test_energy_is_conserved_with_the_field_on(tmp_path):
    """NVE: the field energy is the work its forces do (design WP7 acceptance)."""
    need_lammps("PYTHON")
    write_rods(tmp_path)
    thermo = run_rods(tmp_path, nsteps=4000, nx=1, ny=1, nz=1)
    assert np.ptp(thermo["v_efield"]) > 10.0  # the field energy does change
    assert np.ptp(thermo["v_conserved"]) < 0.05 * np.ptp(thermo["v_efield"])
    # LAMMPS's own total energy, which lacks the Python field's energy, is not
    assert np.ptp(thermo["toteng"]) > 0.5 * np.ptp(thermo["v_efield"])


@pytest.mark.lammps
def test_lammps_applies_the_reference_forces(tmp_path):
    """The Python hook gives LAMMPS exactly field_forces of the same positions."""
    need_lammps("PYTHON")
    ends = write_rods(tmp_path, lengths=(0.6, 1.4))
    thermo = run_rods(tmp_path, dump=1, h=0.37, nx=1, ny=2, nz=-0.5, bondk=0)
    dumped = np.loadtxt(tmp_path / "forces.dump", skiprows=9)[:, 1:4]
    first, last = np.arange(0, 2 * RODS, 2), np.arange(1, 2 * RODS, 2)
    forces, energy, tensor = field_forces(
        ends, first, last, [ROD_BOX] * 3, strength=0.37, direction=[1, 2, -0.5]
    )
    np.testing.assert_allclose(dumped, forces, atol=1e-12)
    assert thermo["v_efield"][0] == pytest.approx(energy, abs=1e-10)
    logged = [thermo[f"v_q{c}"][0] for c in ("xx", "yy", "zz", "xy", "xz", "yz")]
    np.testing.assert_allclose(logged, tensor[TENSOR_ROWS, TENSOR_COLUMNS], atol=1e-13)


@pytest.fixture(scope="module")
def plugin(tmp_path_factory):
    """orient_field_plugin.so built from fix_orient_field/, or a skip."""
    need_lammps("PLUGIN")
    source = os.environ.get("POLYEQUIL_LAMMPS_SRC")
    if not source or shutil.which("cmake") is None:
        pytest.skip("set POLYEQUIL_LAMMPS_SRC (LAMMPS src directory) and install cmake")
    build = tmp_path_factory.mktemp("plugin")
    configure = ["cmake", "-S", str(HERE / "fix_orient_field"), "-B", str(build)]
    subprocess.run(
        [*configure, f"-DLAMMPS_HEADER_DIR={source}"], check=True, capture_output=True
    )
    subprocess.run(["cmake", "--build", str(build)], check=True, capture_output=True)
    return build / "orient_field_plugin.so"


@pytest.mark.lammps
def test_cpp_fix_matches_the_python_field_to_round_off(tmp_path, plugin):
    """Forces, energy and tensor of fix orient/field against field.py."""
    need_lammps("PYTHON")
    results = {}
    for name in ("python", "plugin"):
        directory = tmp_path / name
        directory.mkdir()
        write_rods(directory, lengths=(0.6, 1.4))
        thermo = run_rods(
            directory, dump=1, h=0.37, nx=1, ny=2, nz=-0.5, fieldfix=name,
            plugin=plugin, bondk=0, addfield=0,
        )  # fmt: skip
        forces = np.loadtxt(directory / "forces.dump", skiprows=9)[:, 1:4]
        results[name] = (forces, {k: v[0] for k, v in thermo.items()})
    np.testing.assert_allclose(results["plugin"][0], results["python"][0], atol=1e-12)
    assert np.abs(results["python"][0]).max() > 0.1
    for column in ("v_efield", "v_qxx", "v_qyy", "v_qzz", "v_qxy", "v_qxz", "v_qyz"):
        assert results["plugin"][1][column] == pytest.approx(
            results["python"][1][column], abs=1e-11
        )
    # the fix adds its energy to LAMMPS's potential energy (the bonds have none)
    assert results["plugin"][1]["poteng"] == pytest.approx(
        results["plugin"][1]["v_efield"], abs=1e-9
    )


CHAINS, CHAIN_BEADS = 150, 8


def write_chains(directory, seed=1, interleaved=False):
    """Random-walk chains with unit bonds, wrapped into the box, as rods.data.

    Returns the wrapped positions and the molecule numbers, in atom-ID order.
    ``interleaved`` numbers the molecules so that no chain's atom IDs are
    consecutive, which segments of several bonds cannot be built from.
    """
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(CHAINS, CHAIN_BEADS, 3))
    steps /= np.linalg.norm(steps, axis=2, keepdims=True)
    steps[:, 0] = rng.uniform(0.0, ROD_BOX, (CHAINS, 3))
    x = np.cumsum(steps, axis=1).reshape(-1, 3) % ROD_BOX
    atoms = CHAINS * CHAIN_BEADS
    molecule = np.arange(atoms) // CHAIN_BEADS + 1
    if interleaved:
        molecule = np.arange(atoms) % CHAINS + 1
    bonds = [k for k in range(atoms - 1) if (k + 1) % CHAIN_BEADS]
    lines = ["chains", "", f"{atoms} atoms", f"{len(bonds)} bonds", "1 atom types"]
    lines += ["1 bond types", ""]
    lines += [f"0 {ROD_BOX} {a}lo {a}hi" for a in "xyz"]
    lines += ["", "Masses", "", "1 1.0", "", "Atoms # angle", ""]
    for k, p in enumerate(x.tolist()):
        lines.append(f"{k + 1} {molecule[k]} 1 {p[0]!r} {p[1]!r} {p[2]!r}")
    lines += ["", "Bonds", ""]
    lines += [f"{b + 1} 1 {k + 1} {k + 2}" for b, k in enumerate(bonds)]
    (directory / "rods.data").write_text("\n".join(lines) + "\n")
    (directory / "rods.in").write_text(RODS_IN)
    return x, molecule


@pytest.mark.lammps
@pytest.mark.parametrize("n_s", [2, 3])
def test_both_fields_apply_the_reference_forces_of_longer_segments(
    tmp_path, plugin, n_s
):
    """Segments of n_s bonds: Python hook and C++ fix against field_forces."""
    need_lammps("PYTHON")
    for name in ("python", "plugin"):
        directory = tmp_path / name
        directory.mkdir()
        x, molecule = write_chains(directory)
        thermo = run_rods(
            directory, dump=1, h=0.37, nx=1, ny=2, nz=-0.5, fieldfix=name,
            plugin=plugin, bondk=0, addfield=0, nseg=n_s,
        )  # fmt: skip
        first, last = chain_segments(molecule, n_s)
        assert first.size == CHAINS * (CHAIN_BEADS - n_s)
        forces, energy, tensor = field_forces(
            x, first, last, [ROD_BOX] * 3, strength=0.37, direction=[1, 2, -0.5]
        )
        # chains cross the periodic boundary, so some segments do too
        assert np.any(np.abs(x[last] - x[first]) > ROD_BOX / 2)
        dumped = np.loadtxt(directory / "forces.dump", skiprows=9)[:, 1:4]
        assert np.abs(forces).max() > 0.1
        np.testing.assert_allclose(dumped, forces, atol=1e-12)
        assert thermo["v_efield"][0] == pytest.approx(energy, abs=1e-10)
        logged = [thermo[f"v_q{c}"][0] for c in ("xx", "yy", "zz", "xy", "xz", "yz")]
        np.testing.assert_allclose(
            logged, tensor[TENSOR_ROWS, TENSOR_COLUMNS], atol=1e-13
        )


@pytest.mark.lammps
@pytest.mark.parametrize("name", ["python", "plugin"])
def test_longer_segments_need_chains_with_consecutive_atom_ids(tmp_path, plugin, name):
    need_lammps("PYTHON")
    write_chains(tmp_path, interleaved=True)
    with pytest.raises(subprocess.CalledProcessError) as failed:
        run_rods(tmp_path, bondk=0, fieldfix=name, plugin=plugin, nseg=2)
    said = failed.value.stderr.decode() + (tmp_path / "log.lammps").read_text()
    assert "not contiguous" in said or "must be consecutive" in said


@pytest.mark.lammps
def test_cpp_fix_refuses_a_bad_segment_length(tmp_path, plugin):
    write_chains(tmp_path)
    with pytest.raises(subprocess.CalledProcessError):
        run_rods(tmp_path, bondk=0, fieldfix="plugin", plugin=plugin, nseg=0)
    assert "nseg must be at least 1" in (tmp_path / "log.lammps").read_text()


@pytest.mark.lammps
def test_cpp_fix_conserves_energy_with_longer_segments(tmp_path, plugin):
    write_chains(tmp_path)
    thermo = run_rods(
        tmp_path, nsteps=4000, nx=1, ny=1, nz=1, fieldfix="plugin", plugin=plugin,
        addfield=0, nseg=2,
    )  # fmt: skip
    assert np.ptp(thermo["v_efield"]) > 10.0
    assert np.ptp(thermo["toteng"]) < 0.05 * np.ptp(thermo["v_efield"])


@pytest.mark.lammps
def test_cpp_fix_conserves_energy(tmp_path, plugin):
    write_rods(tmp_path)
    thermo = run_rods(
        tmp_path, nsteps=4000, nx=1, ny=1, nz=1, fieldfix="plugin", plugin=plugin,
        addfield=0,
    )  # fmt: skip
    assert np.ptp(thermo["v_efield"]) > 10.0
    assert np.ptp(thermo["toteng"]) < 0.05 * np.ptp(thermo["v_efield"])


@pytest.mark.lammps
@pytest.mark.slow
def test_T8_rods_in_lammps_respond_as_the_exact_result(tmp_path):
    """<P2>(h) of thermostatted dumbbells against quadrature, at +-h (design T8)."""
    need_lammps("PYTHON")
    samples_every, discard, total, blocks = 2.0, 20.0, 420.0, 10  # tau
    for a in (1.0, -1.0):
        directory = tmp_path / f"a{a:+.0f}"
        directory.mkdir()
        write_rods(directory)
        thermo = run_rods(
            directory, h=a, langevin=1, dt=0.005, nsteps=round(total / 0.005),
            thermoevery=round(samples_every / 0.005), bondk=200.0,
        )  # fmt: skip
        samples = 1.5 * thermo["v_qzz"][thermo["time"] >= discard]
        exact, variance = rod_order(a)
        # error from block means of this one trajectory (AGENTS.md rule 2) ...
        means = samples[: samples.size // blocks * blocks].reshape(blocks, -1).mean(1)
        error = means.std(ddof=1) / np.sqrt(blocks)
        # ... which must be near that of independent samples of RODS rods, or
        # the run was too correlated for the comparison below to mean much
        assert error < 2.0 * np.sqrt(variance / (RODS * samples.size))
        assert abs(samples.mean() - exact) < 5.0 * error
        assert abs(samples.mean() - a * SERIES[0]) > 5.0 * error  # not linear alone


@pytest.mark.lammps
@pytest.mark.slow
def test_polyequil_chi_measures_a_small_melt(tmp_path):
    """polyequil-kg makes four short replicas; polyequil-chi gives a finite chi."""
    need_lammps("PYTHON")
    make = [sys.executable, "-m", "polyequil.melts.models.kg", "--runs", str(tmp_path)]
    make += ["--kappa", "0", "--replicas", "4", "--n-chains", "40", "--n-beads", "20"]
    subprocess.run(
        [*make, "--production-steps", "2000"], check=True, capture_output=True
    )
    (set_dir,) = tmp_path.glob("N20_k0*")
    command = [sys.executable, "-m", "polyequil.orientational_susceptibility.driver"]
    command += [str(set_dir), "--strengths", "0.2", "0.4", "--discard", "10"]
    done = subprocess.run(
        [*command, "--run-time", "40"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    report = json.loads((set_dir / "chi" / "chi.json").read_text())
    # far too short for a measurement: only that every part works and is sane
    assert 0.05 < report["chi"]["value"] < 0.5
    assert report["chi"]["error"] > 0.0
    assert report["temperature"]["mean"] == pytest.approx(1.0, abs=0.05)


@pytest.mark.lammps
@pytest.mark.slow
def test_polyequil_chi_runs_a_small_melt_with_two_bond_segments(tmp_path, plugin):
    """--segment-bonds 2 with the C++ fix, through response.in on a real melt."""
    make = [sys.executable, "-m", "polyequil.melts.models.kg", "--runs", str(tmp_path)]
    make += ["--kappa", "0", "--replicas", "4", "--n-chains", "40", "--n-beads", "20"]
    subprocess.run(
        [*make, "--production-steps", "2000"], check=True, capture_output=True
    )
    (set_dir,) = tmp_path.glob("N20_k0*")
    command = [sys.executable, "-m", "polyequil.orientational_susceptibility.driver"]
    command += [str(set_dir), "--strengths", "0.2", "0.4", "--discard", "10"]
    command += ["--run-time", "40", "--segment-bonds", "2", "--plugin", str(plugin)]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    report = json.loads((set_dir / "chi" / "chi.json").read_text())
    assert report["options"]["segment_bonds"] == 2
    # far too short for a measurement: only that every part works and is sane
    assert 0.0 < report["chi"]["value"] < 1.0 and report["chi"]["error"] > 0.0
    assert report["temperature"]["mean"] == pytest.approx(1.0, abs=0.05)
    logs = list((set_dir / "chi").glob("rep*/h*/log.lammps"))
    assert len(logs) == 4 * 5
    assert all("ERROR" not in log.read_text() for log in logs)
    # the order LAMMPS logs at step 0 is that of the parent's two-bond segments
    for parent in sorted(set_dir.glob("rep*")):
        data = read_data(parent / "final.data")
        frame = ChainConfiguration(
            data.box, data.positions, data.images, data.topology, 0, 0.0
        )
        thermo = read_log(set_dir / "chi" / parent.name / "h+0.0000" / "log.lammps")
        logged = [thermo[f"v_q{c}"][0] for c in ("xx", "yy", "zz", "xy", "xz", "yz")]
        two = order_tensor(frame, segment_bonds=2).values[TENSOR_ROWS, TENSOR_COLUMNS]
        one = order_tensor(frame, segment_bonds=1).values[TENSOR_ROWS, TENSOR_COLUMNS]
        np.testing.assert_allclose(logged, two, atol=1e-8)
        assert np.abs(two - one).max() > 1e-4
