"""Tests of the Hsu-Kremer model (polyequil.melts.models.hsu_kremer).

The references typed in here are the printed equations of Hsu and Kremer,
J. Chem. Phys. 150, 091101 (2019), written out independently of the module.
The tests marked ``lammps`` need ``lmp`` on PATH.
"""

import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.errors import ValidationError
from polyequil.melts.cell import make_protocol
from polyequil.melts.models.hsu_kremer import potentials as hk

R_CUT = 2 ** (1 / 6)
R_ATT = math.sqrt(2.0) * R_CUT
ALPHA, A_THETA = 0.5145, 4.5
B_THETA = {0.5: 1.32, 1.0: 1.40, 1.5: 1.50, 2.0: 1.70}
stiffnesses = st.sampled_from(sorted(B_THETA.values()))


def printed_wca(r):
    """4 [(1/r)^12 - (1/r)^6] + 1, the KG excluded volume inside 2^(1/6)."""
    return 4.0 * (r**-12 - r**-6) + 1.0


def printed_attraction(r):
    """Eq. 1 of the 2019 paper as printed: alpha cos[pi (r / r_cut)^2]."""
    return ALPHA * math.cos(math.pi * (r / R_CUT) ** 2)


def printed_bending(theta, b_theta):
    """Eq. 2 of the 2019 paper as printed: -a sin^2(b theta), theta in rad."""
    return -A_THETA * math.sin(b_theta * theta) ** 2


# ----- pair potential -----


def test_published_constants():
    assert pytest.approx(R_CUT, rel=1e-15) == hk.R_CUT
    assert pytest.approx(R_ATT, rel=1e-15) == hk.R_ATT
    assert round(hk.R_ATT, 4) == 1.5874  # as printed below eq. 1
    assert hk.ALPHA == ALPHA and hk.A_THETA == A_THETA
    assert dict(hk.B_THETA) == B_THETA
    assert (hk.FENE_K, hk.FENE_R0) == (30.0, 1.5)


def test_regression_D212_tiny_distances_give_infinite_repulsion_not_nan():
    """The sibling of D-210: wca and dwca of make_protocol, which this pair
    uses in its core, returned NaN (arrays) or raised ZeroDivisionError
    (floats) below about 1e-26 sigma; the limit is +inf."""
    assert hk.pair_energy(1e-60) == math.inf
    assert hk.pair_force(1e-60) == math.inf
    assert hk.pair_energy(np.array([1e-60, 1e-30])).tolist() == [math.inf] * 2
    assert make_protocol.wca(1e-60) == math.inf
    assert make_protocol.dwca(1e-60) == -math.inf


@given(st.floats(1e-300, 0.8))
@example(1e-60)
@example(1e-30)
def test_the_core_repulsion_grows_without_nan_as_beads_approach(r):
    """Below sigma the energy and force are positive, possibly infinite,
    never NaN, and grow as r shrinks (no overflow warning either)."""
    energy, force = hk.pair_energy(r), hk.pair_force(r)
    assert energy > 0.0 and force > 0.0
    assert hk.pair_energy(r / 2.0) >= energy and hk.pair_force(r / 2.0) >= force
    assert make_protocol.wca(r) >= energy  # the well only lowers it
    assert -make_protocol.dwca(r) == force


@given(st.floats(R_ATT, 50.0))
def test_pair_energy_and_force_vanish_beyond_the_outer_cutoff(r):
    assert hk.pair_energy(r) == 0.0 and hk.pair_force(r) == 0.0


@pytest.mark.parametrize("r", [R_CUT, R_ATT])
def test_pair_energy_and_force_are_continuous_at_both_cutoffs(r):
    below, above = np.nextafter(r, 0.0), np.nextafter(r, 10.0)
    assert hk.pair_energy(below) == pytest.approx(hk.pair_energy(above), abs=1e-12)
    assert hk.pair_force(below) == pytest.approx(hk.pair_force(above), abs=1e-12)
    for x in (below, r, above):  # and the force is zero there
        assert hk.pair_force(x) == pytest.approx(0.0, abs=1e-12)


def test_pair_energy_references():
    """The well is 2 alpha deep; -alpha and the steepest pull at its middle."""
    assert hk.pair_energy(R_CUT) == pytest.approx(-2.0 * ALPHA, abs=1e-14)
    assert pytest.approx(1.029, abs=1e-15) == hk.WELL_DEPTH
    middle = math.sqrt(1.5) * R_CUT  # cos(3 pi / 2) = 0, sin = -1
    assert hk.pair_energy(middle) == pytest.approx(-ALPHA, abs=1e-14)
    pull = -ALPHA * 2.0 * math.pi * middle / R_CUT**2
    assert hk.pair_force(middle) == pytest.approx(pull, rel=1e-13)
    assert hk.pair_energy(1.0) == pytest.approx(1.0 - 2.0 * ALPHA, abs=1e-14)
    assert hk.pair_force(1.0) == pytest.approx(24.0, rel=1e-14)


@given(st.floats(R_CUT, R_ATT))
def test_the_well_is_the_printed_attraction_up_to_a_constant(r):
    """Ours is alpha [cos - 1] (2023 form): eq. 1 of 2019 minus alpha."""
    assert hk.pair_energy(r) == pytest.approx(printed_attraction(r) - ALPHA, abs=1e-13)
    assert -2.0 * ALPHA - 1e-13 <= hk.pair_energy(r) <= 0.0
    assert hk.pair_force(r) <= 1e-13  # attractive everywhere in the well


@given(st.floats(0.6, R_CUT))
def test_the_core_is_wca_shifted_by_the_well_depth(r):
    force = 24.0 * (2.0 * r**-13 - r**-7)
    assert hk.pair_force(r) == pytest.approx(force, rel=1e-12, abs=1e-12)
    energy = printed_wca(r) - 2.0 * ALPHA
    assert hk.pair_energy(r) == pytest.approx(energy, rel=1e-12, abs=1e-12)


@given(st.floats(0.7, 2.0))
@example(R_CUT)
@example(R_ATT)
def test_pair_force_is_minus_the_energy_derivative(r):
    h = 1e-6
    slope = (hk.pair_energy(r + h) - hk.pair_energy(r - h)) / (2.0 * h)
    # the force has kinks at the two cutoffs: O(h) there, O(h^2) elsewhere
    assert hk.pair_force(r) == pytest.approx(-slope, rel=1e-6, abs=1e-4)


def test_pair_functions_take_arrays_and_refuse_bad_distances():
    r = np.array([0.9, 1.0, R_CUT, 1.3, R_ATT, 2.0])
    energies, forces = hk.pair_energy(r), hk.pair_force(r)
    assert isinstance(energies, np.ndarray) and energies.shape == r.shape
    # NumPy's array and scalar powers may differ in the last bits (D-033)
    assert energies == pytest.approx([hk.pair_energy(float(x)) for x in r], rel=1e-12)
    assert forces == pytest.approx([hk.pair_force(float(x)) for x in r], rel=1e-12)
    assert isinstance(hk.pair_energy(1.0), float)
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValidationError, match="distance"):
            hk.pair_energy(bad)
        with pytest.raises(ValidationError, match="distance"):
            hk.pair_force(np.array([1.0, bad]))


# ----- bending potential -----


@given(st.floats(0.0, math.pi), stiffnesses)
def test_bending_energy_is_the_printed_one_below_the_cutoff_and_zero_beyond(
    theta, b_theta
):
    energy = hk.bending_energy(theta, b_theta)
    if theta < math.pi / b_theta:
        assert energy == pytest.approx(printed_bending(theta, b_theta), abs=1e-13)
    else:
        assert energy == 0.0 and hk.bending_derivative(theta, b_theta) == 0.0
    assert -A_THETA - 1e-13 <= energy <= 0.0


@given(stiffnesses)
def test_bending_energy_and_torque_are_continuous_at_the_cutoff(b_theta):
    cut = math.pi / b_theta
    for theta in (np.nextafter(cut, 0.0), cut, np.nextafter(cut, 4.0)):
        assert hk.bending_energy(theta, b_theta) == pytest.approx(0.0, abs=1e-13)
        assert hk.bending_derivative(theta, b_theta) == pytest.approx(0.0, abs=1e-13)


def test_bending_references():
    """b = 1.5: minimum -4.5 at 60 degrees, zero for a straight chain."""
    assert hk.bending_energy(0.0, 1.5) == 0.0
    assert hk.bending_derivative(0.0, 1.5) == 0.0
    assert hk.bending_energy(math.pi / 3.0, 1.5) == pytest.approx(-4.5, abs=1e-14)
    assert hk.bending_derivative(math.pi / 3.0, 1.5) == pytest.approx(0.0, abs=1e-14)
    assert hk.bending_energy(math.pi / 6.0, 1.5) == pytest.approx(-2.25, abs=1e-14)
    assert hk.bending_derivative(math.pi / 6.0, 1.5) == pytest.approx(-6.75, abs=1e-14)
    assert hk.bending_energy(2.5, 1.5) == 0.0  # beyond theta_c = 120 degrees
    for b_theta in B_THETA.values():  # the minimum, -a_theta, at pi / (2 b)
        lowest = hk.bending_energy(math.pi / (2.0 * b_theta), b_theta)
        assert lowest == pytest.approx(-A_THETA, abs=1e-14)


@given(st.floats(1e-3, math.pi - 1e-3), stiffnesses)
def test_bending_derivative_matches_finite_differences(theta, b_theta):
    h = 1e-6
    up, down = (
        hk.bending_energy(theta + h, b_theta),
        hk.bending_energy(theta - h, b_theta),
    )
    slope = (up - down) / (2.0 * h)
    # kink of the derivative at theta_c: O(h) there, O(h^2) elsewhere
    assert hk.bending_derivative(theta, b_theta) == pytest.approx(slope, abs=1e-4)


@given(st.floats(0.0, 180.0), stiffnesses)
@example(150.0, 1.5)
def test_lammps_angle_is_180_degrees_minus_the_bond_angle(angle, b_theta):
    """LAMMPS measures the angle at the middle bead: 180 = straight."""
    theta = math.radians(180.0 - angle)
    assert hk.angle_energy(angle, b_theta) == pytest.approx(
        hk.bending_energy(theta, b_theta), abs=1e-12
    )
    per_degree = -hk.bending_derivative(theta, b_theta) * math.pi / 180.0
    assert hk.angle_derivative(angle, b_theta) == pytest.approx(per_degree, abs=1e-12)


def test_lammps_angle_references():
    assert hk.angle_energy(180.0, 1.5) == 0.0
    assert hk.angle_energy(120.0, 1.5) == pytest.approx(-4.5, abs=1e-13)
    assert hk.angle_energy(150.0, 1.5) == pytest.approx(-2.25, abs=1e-13)
    assert hk.angle_derivative(150.0, 1.5) == pytest.approx(
        6.75 * math.pi / 180.0, abs=1e-13
    )
    assert hk.angle_energy(59.0, 1.5) == 0.0  # beyond theta_c
    values = hk.angle_energy(np.array([180.0, 120.0]), 1.5)
    assert isinstance(values, np.ndarray)
    assert values.tolist() == pytest.approx([0.0, -4.5], abs=1e-13)


@pytest.mark.parametrize("bad", [-0.1, 3.2, math.nan])
def test_bending_refuses_angles_outside_the_range(bad):
    with pytest.raises(ValidationError, match="angle"):
        hk.bending_energy(bad, 1.5)
    with pytest.raises(ValidationError, match="angle"):
        hk.bending_derivative(bad, 1.5)
    with pytest.raises(ValidationError, match="angle"):
        hk.angle_energy(math.degrees(bad) if bad == bad else bad, 1.5)
    with pytest.raises(ValidationError, match="angle"):
        hk.angle_derivative(math.degrees(bad) if bad == bad else bad, 1.5)


@pytest.mark.parametrize("bad", [0.0, 0.99, -1.5, math.nan, math.inf])
def test_bending_refuses_a_cutoff_beyond_180_degrees(bad):
    with pytest.raises(ValidationError, match="b_theta"):
        hk.bending_energy(1.0, bad)
    with pytest.raises(ValidationError, match="b_theta"):
        hk.angle_table(bad)


# ----- stiffness -----


@pytest.mark.parametrize("kappa", sorted(B_THETA))
def test_published_stiffnesses_are_accepted(kappa):
    assert hk.check_kappa(kappa) is None
    assert hk.bending_parameters(kappa) == {
        "a_theta": A_THETA,
        "b_theta": B_THETA[kappa],
        "theta_c_degrees": pytest.approx(180.0 / B_THETA[kappa], rel=1e-15),
    }


def test_zero_stiffness_runs_without_bending_and_says_so():
    warning = hk.check_kappa(0.0)
    assert warning is not None and "no bending" in warning
    assert hk.bending_parameters(0.0) is None


@given(st.floats(allow_nan=True, allow_infinity=True))
@example(1.25)
@example(-1.0)
@example(2.5)
@example(1.5000001)
def test_unpublished_stiffnesses_are_refused(kappa):
    if kappa in (0.0, *B_THETA):
        return
    with pytest.raises(ValidationError, match=r"0, 0\.5, 1\.0, 1\.5, 2\.0") as error:
        hk.check_kappa(kappa)
    assert repr(kappa) in str(error.value) or str(kappa) in str(error.value)
    with pytest.raises(ValidationError):
        hk.bending_parameters(kappa)


# ----- tables -----


def read_table(text, keyword):
    """Parse one section: (parameter words, array of index, x, energy, f)."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.split()[:1] == [keyword])
    words = lines[start + 1].split()
    n = int(words[words.index("N") + 1])
    assert lines[start + 2] == ""
    rows = np.array([line.split() for line in lines[start + 3 : start + 3 + n]], float)
    assert rows[:, 0].tolist() == list(range(1, n + 1))
    return words, rows


def linear(x, nodes, values):
    """Linear interpolation between the two surrounding table values."""
    return float(np.interp(x, nodes, values))


PAIR_WORDS, PAIR_ROWS = read_table(hk.pair_table(), hk.PAIR_KEYWORD)
ANGLE_ROWS = {
    b: read_table(hk.angle_table(b), hk.ANGLE_KEYWORD)[1] for b in (1.32, 1.7)
}


def test_pair_table_has_the_lammps_layout():
    """keyword / N n RSQ rlo rhi / blank / index r energy force (pair_table doc)."""
    lines = hk.pair_table().splitlines()
    assert lines[0].startswith("# DATE:") and "UNITS: lj" in lines[0]
    assert PAIR_WORDS[:2] == ["N", str(hk.PAIR_TABLE_POINTS)]
    assert PAIR_WORDS[2] == "RSQ"
    assert float(PAIR_WORDS[3]) == hk.PAIR_TABLE_R_MIN
    assert float(PAIR_WORDS[4]) == hk.R_ATT
    assert len(PAIR_ROWS) == hk.PAIR_TABLE_POINTS
    r = PAIR_ROWS[:, 1]
    # uniform in r^2 from rlo^2 to rhi^2, as LAMMPS recomputes them for RSQ
    grid = np.linspace(hk.PAIR_TABLE_R_MIN**2, hk.R_ATT**2, hk.PAIR_TABLE_POINTS)
    np.testing.assert_allclose(r**2, grid, rtol=1e-14)
    np.testing.assert_allclose(PAIR_ROWS[:, 2], hk.pair_energy(r), rtol=1e-15)
    np.testing.assert_allclose(
        PAIR_ROWS[:, 3], hk.pair_force(r), rtol=1e-15, atol=1e-15
    )
    assert PAIR_ROWS[-1, 2:].tolist() == [0.0, 0.0]
    # r_cut, where the slope of the force jumps, is a node
    assert np.abs(r - R_CUT).min() < 1e-14


def test_the_one_force_value_lammps_calls_inconsistent_is_the_node_at_r_cut():
    """LAMMPS warns: "1 of 28001 force values ... inconsistent with -dE/dr".

    forcefield.in's header explains it. The comparison made here is the
    tabulated force against the energy difference across the two neighbouring
    nodes: they disagree at the node of r_cut only, where the force is zero
    and its slope has a kink, and agree to 1e-3 of the force everywhere else.
    """
    r, energy, force = PAIR_ROWS[:, 1], PAIR_ROWS[:, 2], PAIR_ROWS[:, 3]
    slope = -(energy[2:] - energy[:-2]) / (r[2:] - r[:-2])
    off = np.abs(force[1:-1] - slope) > 1e-3 * np.abs(slope)
    (node,) = np.flatnonzero(off) + 1
    assert r[node] == pytest.approx(R_CUT, rel=1e-15)
    assert abs(force[node]) < 1e-14 and slope[node - 1] == pytest.approx(3.6e-4, 0.01)
    header = (hk.DIRECTORY / "forcefield.in").read_text()
    assert f"1 of {hk.PAIR_TABLE_POINTS} force" in header


@given(st.floats(hk.PAIR_ACCURACY_R_MIN, R_ATT))
def test_pair_table_reproduces_the_functions_between_nodes(r):
    """Linear in r^2 between nodes, as pair_style table linear does."""
    nodes = PAIR_ROWS[:, 1] ** 2
    energy = linear(r * r, nodes, PAIR_ROWS[:, 2])
    force = linear(r * r, nodes, PAIR_ROWS[:, 3])
    exact = hk.pair_force(r)
    assert abs(energy - hk.pair_energy(r)) <= hk.PAIR_ENERGY_ACCURACY
    assert abs(force - exact) <= hk.PAIR_FORCE_ACCURACY * max(1.0, abs(exact))


def test_pair_table_is_worst_at_the_middle_of_its_first_accurate_interval():
    """The stated accuracy holds at every interval's middle, not by luck."""
    nodes = PAIR_ROWS[:, 1] ** 2
    middle = (nodes[:-1] + nodes[1:]) / 2.0
    middle = middle[np.sqrt(middle) >= hk.PAIR_ACCURACY_R_MIN]
    r = np.sqrt(middle)
    energy = np.interp(middle, nodes, PAIR_ROWS[:, 2])
    force = np.interp(middle, nodes, PAIR_ROWS[:, 3])
    exact = hk.pair_force(r)
    assert np.abs(energy - hk.pair_energy(r)).max() <= hk.PAIR_ENERGY_ACCURACY
    scale = np.maximum(1.0, np.abs(exact))
    assert (np.abs(force - exact) / scale).max() <= hk.PAIR_FORCE_ACCURACY


@pytest.mark.parametrize("b_theta", [1.32, 1.7])
def test_angle_table_has_the_lammps_layout(b_theta):
    """keyword / N n / blank / index degrees energy -dE/d(degree), 0 to 180."""
    words, rows = read_table(hk.angle_table(b_theta), hk.ANGLE_KEYWORD)
    assert words == ["N", str(hk.ANGLE_TABLE_POINTS)]
    assert rows[0, 1] == 0.0 and rows[-1, 1] == 180.0
    grid = np.linspace(0.0, 180.0, hk.ANGLE_TABLE_POINTS)
    np.testing.assert_allclose(rows[:, 1], grid, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(
        rows[:, 2], hk.angle_energy(grid, b_theta), rtol=1e-15, atol=1e-15
    )
    np.testing.assert_allclose(
        rows[:, 3], -hk.angle_derivative(grid, b_theta), rtol=1e-15, atol=1e-15
    )
    # the cutoff, where the slope of the torque jumps, is a node
    assert np.abs(rows[:, 1] - (180.0 - 180.0 / b_theta)).min() < 1e-11


@given(st.floats(0.0, 180.0), st.sampled_from([1.32, 1.7]))
def test_angle_table_reproduces_the_functions_between_nodes(angle, b_theta):
    rows = ANGLE_ROWS[b_theta]
    energy = linear(angle, rows[:, 1], rows[:, 2])
    per_radian = linear(angle, rows[:, 1], rows[:, 3]) * 180.0 / math.pi
    assert abs(energy - hk.angle_energy(angle, b_theta)) <= hk.ANGLE_ACCURACY
    exact = -hk.angle_derivative(angle, b_theta) * 180.0 / math.pi
    assert abs(per_radian - exact) <= hk.ANGLE_ACCURACY


# ----- hooks for the shared driver -----


@pytest.mark.parametrize("kappa", [0.0, 0.5, 1.0, 1.5, 2.0])
def test_write_files_writes_the_tables_and_records_them(tmp_path, kappa):
    variables, record = hk.write_files(tmp_path / "tables", kappa)
    pair = tmp_path / "tables" / hk.PAIR_FILE
    angle = tmp_path / "tables" / hk.ANGLE_FILE
    assert pair.read_text() == hk.pair_table()
    if kappa == 0.0:
        assert not angle.exists() and variables["hkbend"] == 0
        assert record["parameters"]["bending"] is None
    else:
        assert angle.read_text() == hk.angle_table(B_THETA[kappa])
        assert variables["hkbend"] == 1
        assert record["parameters"]["bending"]["b_theta"] == B_THETA[kappa]
        assert record["parameters"]["bending"]["a_theta"] == A_THETA
    assert variables["hkpairpoints"] == hk.PAIR_TABLE_POINTS
    assert variables["hkanglepoints"] == hk.ANGLE_TABLE_POINTS
    assert record["model"] == hk.MODEL_NAME == "hsu_kremer"
    assert record["citation"] == hk.CITATION and "150, 091101" in hk.CITATION
    assert record["parameters"]["alpha"] == ALPHA
    assert record["parameters"]["k_theta"] == kappa
    assert record["tables"]["pair"]["points"] == hk.PAIR_TABLE_POINTS
    assert record["tables"]["angle"]["points"] == hk.ANGLE_TABLE_POINTS
    assert len(record["our_choices"]) >= 5
    assert json.loads(json.dumps(record)) == record


def test_write_files_refuses_an_unpublished_stiffness_before_writing(tmp_path):
    with pytest.raises(ValidationError, match=r"got 1\.2"):
        hk.write_files(tmp_path / "tables", 1.2)
    assert not (tmp_path / "tables").exists()


def test_the_model_files_exist():
    assert Path(hk.__file__).resolve().parent == hk.DIRECTORY
    assert "forcefield.in" in hk.FILES
    for name in hk.FILES:
        assert (hk.DIRECTORY / name).is_file()


def forcefield_code():
    text = (hk.DIRECTORY / "forcefield.in").read_text()
    return "\n".join(line.split("#")[0] for line in text.split("\n"))


def test_every_forcefield_variable_is_passed_in(tmp_path):
    """Each ${name} is `tables` (the driver's) or comes from write_files."""
    variables, _ = hk.write_files(tmp_path, 1.5)
    used = set(re.findall(r"\$\{(\w+)\}", forcefield_code()))
    assert used <= {"tables", *variables}, used - {"tables", *variables}
    assert {"tables", *variables} <= used  # and nothing is passed in vain
    assert not re.search(r"^\s*variable\s", forcefield_code(), re.MULTILINE)


def test_forcefield_sets_interactions_and_nothing_else():
    words = [line.split()[0] for line in forcefield_code().splitlines() if line.split()]
    commands = {word.strip("\"'") for word in words}  # also inside if "..."
    assert commands <= {
        *("bond_style", "bond_coeff", "angle_style", "angle_coeff"),
        *("special_bonds", "pair_style", "pair_coeff", "pair_modify"),
        *("neighbor", "neigh_modify", "comm_modify", "if", "else"),
    }
    code = forcefield_code()
    assert "bond_coeff  * 30.0 1.5 1.0 1.0" in code and "special_bonds fene" in code
    assert hk.PAIR_FILE in code and hk.PAIR_KEYWORD in code
    assert hk.ANGLE_FILE in code and hk.ANGLE_KEYWORD in code


# ----- LAMMPS -----

HEADER = """
units       lj
atom_style  angle
boundary    p p p
region      cell block -10 10 -10 10 -10 10
create_box  1 cell bond/types 1 angle/types 1 extra/bond/per/atom 2 &
            extra/angle/per/atom 3 extra/special/per/atom 4
mass        1 1.0
"""


def run_lammps(directory, script, kappa, **more):
    """Write the tables, run the script with the model's variables, return the log."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    variables, _ = hk.write_files(directory / "tables", kappa)
    # relative: LAMMPS cannot take a table path with a space from a variable
    variables |= {"tables": "tables", "model": hk.DIRECTORY} | more
    (directory / "in.test").write_text(script)
    command = ["lmp", "-in", "in.test", "-nocite", "-screen", "none"]
    for name, value in variables.items():
        command += ["-var", name, str(value)]
    done = subprocess.run(command, capture_output=True, text=True, cwd=directory)
    log = (directory / "log.lammps").read_text()
    assert done.returncode == 0 and "ERROR" not in log, log[-2000:]
    return log


def printed_rows(log, tag):
    """Rows of numbers that the script printed after the word `tag`."""
    rows = re.findall(rf"^{tag} (.*)$", log, re.MULTILINE)
    return np.array([row.split() for row in rows], float)


@pytest.mark.lammps
def test_lammps_pair_energies_and_forces_equal_the_functions(tmp_path):
    """Two free beads, `run 0`, with forcefield.in included twice."""
    distances = [0.8, 0.9, 1.0, 1.1, R_CUT, 1.2, 1.3, 1.37, 1.45, 1.55, 1.587, 1.6]
    script = HEADER + "create_atoms 1 single 0 0 0\ncreate_atoms 1 single 1 0 0\n"
    script += 'include "${model}/forcefield.in"\ninclude "${model}/forcefield.in"\n'
    script += "thermo_style custom pe evdwl ebond eangle\nthermo_modify norm no\n"
    script += "variable e equal pe\nvariable f equal fx[2]\n"
    for r in distances:
        script += f"set atom 2 x {r!r}\nrun 0\n"
        script += 'print "PAIR $(v_e:%.15g) $(v_f:%.15g)"\n'
    rows = printed_rows(run_lammps(tmp_path, script, 1.5), "PAIR")
    assert len(rows) == len(distances)
    for r, (energy, force) in zip(distances, rows, strict=True):
        exact = hk.pair_force(r)  # on the bead at +x: positive = repulsive
        assert abs(energy - hk.pair_energy(r)) <= hk.PAIR_ENERGY_ACCURACY, r
        assert abs(force - exact) <= hk.PAIR_FORCE_ACCURACY * max(1.0, abs(exact)), r
    assert rows[:, 0].min() == pytest.approx(-2.0 * ALPHA, abs=1e-5)


def three_beads(angle, bond):
    """Beads 1-2-3 with bead 2 at the origin and the given LAMMPS angle."""
    phi = math.radians(angle)
    return (
        f"set atom 1 x {bond!r} y 0.0 z 0.0\n"
        f"set atom 3 x {bond * math.cos(phi)!r} y {bond * math.sin(phi)!r} z 0.0\n"
    )


@pytest.mark.lammps
@pytest.mark.parametrize("kappa", [0.0, 0.5, 1.0, 1.5, 2.0])
def test_lammps_angle_energies_and_torques_equal_the_functions(tmp_path, kappa):
    """Three bonded beads: degrees, the 180 - theta convention, the sign.

    The energy alone would not catch a wrong unit of the derivative column,
    so the force on an end bead across its bond is compared as well: the
    angle's part is -(dE/d angle) / bond, FENE has none, and the pair
    interaction of the two end beads (which do feel the table: only bonded
    pairs are excluded) is taken from pair_force.
    """
    bond = 1.2  # the end beads then stay 0.86 apart or more
    angles = [180.0, 170.0, 150.0, 135.5, 120.0, 100.0, 90.0, 77.7, 60.0, 50.0, 42.0]
    script = HEADER
    script += "create_atoms 1 single 1 0 0\ncreate_atoms 1 single 0 0 0\n"
    script += "create_atoms 1 single -1 0 0\n"
    script += "bond_style zero\nbond_coeff *\nangle_style zero\nangle_coeff *\n"
    script += "create_bonds single/bond 1 1 2\ncreate_bonds single/bond 1 2 3\n"
    script += "create_bonds single/angle 1 1 2 3\n"
    script += 'include "${model}/forcefield.in"\ninclude "${model}/forcefield.in"\n'
    script += "thermo_style custom pe evdwl ebond eangle\nthermo_modify norm no\n"
    for name, value in {"a": "eangle", "p": "evdwl", "b": "ebond"}.items():
        script += f"variable {name} equal {value}\n"
    script += "variable fx equal fx[3]\nvariable fy equal fy[3]\n"
    for angle in angles:
        script += three_beads(angle, bond) + "run 0\n"
        script += 'print "ANGLE $(v_a:%.15g) $(v_p:%.15g) $(v_b:%.15g) '
        script += '$(v_fx:%.15g) $(v_fy:%.15g)"\n'
    rows = printed_rows(run_lammps(tmp_path, script, kappa), "ANGLE")
    assert len(rows) == len(angles)
    b_theta = B_THETA.get(kappa)
    # two FENE bonds; their own WCA is zero beyond 2^(1/6)
    fene = 2.0 * (-0.5 * 30.0 * 1.5**2 * math.log(1.0 - (bond / 1.5) ** 2))
    for angle, (e_angle, e_pair, e_bond, fx, fy) in zip(angles, rows, strict=True):
        phi = math.radians(angle)
        r13 = 2.0 * bond * math.sin(phi / 2.0)
        slope = 0.0  # dE / d angle, per radian
        if b_theta is None:
            assert e_angle == 0.0
        else:
            assert abs(e_angle - hk.angle_energy(angle, b_theta)) <= hk.ANGLE_ACCURACY
            slope = hk.angle_derivative(angle, b_theta) * 180.0 / math.pi
        # bonded pairs: FENE with its own WCA, no table; 1-3 pairs: the table
        assert e_bond == pytest.approx(fene, rel=1e-12)
        assert abs(e_pair - hk.pair_energy(r13)) <= hk.PAIR_ENERGY_ACCURACY
        # force on bead 3 across its bond, along the direction of growing angle
        across = -fx * math.sin(phi) + fy * math.cos(phi)
        pair = hk.pair_force(r13) * math.cos(phi / 2.0)
        tolerance = hk.ANGLE_ACCURACY + hk.PAIR_FORCE_ACCURACY * max(1.0, abs(pair))
        assert abs(across - (-slope / bond + pair)) <= tolerance, angle


def prepared_melt(directory, kappa=1.5):
    """A small Kremer-Grest melt (rho = 0.85, T = 1) from polyequil-kg."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    command = [
        sys.executable,
        "-m",
        "polyequil.melts.models.kg",
        "--runs",
        str(directory),
    ]
    command += ["--kappa", str(kappa), "--replicas", "1", "--n-chains", "60"]
    command += ["--n-beads", "20", "--production-steps", "3000", "--start-kuhn-length"]
    subprocess.run(command, check=True, capture_output=True)
    (replica,) = directory.glob("*/rep000")
    return replica


MELT = """
units       lj
atom_style  angle
boundary    p p p
bond_style  fene
angle_style cosine
pair_style  lj/cut 1.122462048309373
read_data   final.data
bond_coeff  1 30.0 1.5 1.0 1.0
angle_coeff 1 1.5
special_bonds fene
pair_modify shift yes
pair_coeff  * * 1.0 1.0 1.122462048309373
neighbor    0.4 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 2.0
fix         integrate all nve
fix         thermostat all langevin 1.0 1.0 2.0 4321 zero yes
timestep    0.005
thermo_style custom step temp press pe etotal
thermo      1000
variable    p equal press
reset_timestep 0
fix         mean all ave/time 1 4000 4000 v_p
run         4000
print       "PRESSURE WCA $(f_mean:%.10g)"
unfix       mean

include     "${model}/forcefield.in"
run         2000
reset_timestep 0
fix         mean all ave/time 1 4000 4000 v_p
run         4000
print       "PRESSURE HK $(f_mean:%.10g)"
unfix       mean

unfix       thermostat
variable    e equal etotal
thermo_modify norm yes
run         0
print       "ENERGY $(v_e:%.12g)"
run         4000
print       "ENERGY $(v_e:%.12g)"
"""


@pytest.mark.lammps
def test_the_attraction_brings_the_pressure_near_zero_and_nve_conserves_energy(
    tmp_path,
):
    """A Kremer-Grest melt switched to this force field at rho = 0.85, T = 1.

    The paper tunes alpha so that P = 0 there (N = 2000; shown for N = 50),
    from P about 5 with WCA. 60 chains of 20 beads are not that system, so
    only the direction and a loose bound are asserted. Then 20 tau of NVE at
    dt = 0.005 with the tabulated force field: the total energy per bead
    stays within 5e-4 epsilon (it moved by 7e-5 when this was written).
    """
    replica = prepared_melt(tmp_path)
    log = run_lammps(replica, MELT, 1.5)
    wca = float(re.search(r"^PRESSURE WCA (\S+)$", log, re.MULTILINE)[1])
    attractive = float(re.search(r"^PRESSURE HK (\S+)$", log, re.MULTILINE)[1])
    assert 4.0 < wca < 6.0
    assert attractive != 0.0  # an average that was never taken prints 0
    assert abs(attractive) < 1.0 and attractive < wca - 3.5
    start, end = (float(x) for x in re.findall(r"^ENERGY (\S+)$", log, re.MULTILINE))
    assert abs(end - start) < 5e-4


# The Kremer-Grest melt of final.data, at its stiffness ktheta; with usehk = 1
# switched to this model. 20 tau with the thermostat, then NVE: 30 tau at
# dt = 0.005 and 30 tau at dt = 0.01, the total energy per bead every tau.
NVE = """
units       lj
atom_style  angle
boundary    p p p
bond_style  fene
angle_style cosine
pair_style  lj/cut 1.122462048309373
read_data   final.data
bond_coeff  1 30.0 1.5 1.0 1.0
angle_coeff 1 ${ktheta}
special_bonds fene
pair_modify shift yes
pair_coeff  * * 1.0 1.0 1.122462048309373
neighbor    0.4 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 2.0
if "${usehk} == 1" then "include ${model}/forcefield.in"
fix         integrate all nve
fix         thermostat all langevin 1.0 1.0 2.0 4321 zero yes
timestep    0.005
thermo_style custom step temp press pe etotal
thermo_modify norm yes
thermo      1000
run         4000
unfix       thermostat
variable    e equal etotal

reset_timestep 0
fix         rows all print 200 "$(step) $(v_e:%.12g)" file energy_0.005.txt screen no
run         6000
unfix       rows

reset_timestep 0
timestep    0.01
fix         rows all print 100 "$(step) $(v_e:%.12g)" file energy_0.01.txt screen no
run         3000
"""
NVE_TIMESTEPS = (0.005, 0.01)  # the driver's default, the Kremer-Grest standard


def energy_drift(directory, timestep):
    """Slope (epsilon per bead per tau) and scatter about it of an NVE energy."""
    step, energy = np.loadtxt(directory / f"energy_{timestep}.txt", comments="#").T
    time = step * timestep
    slope, start = np.polyfit(time, energy, 1)
    return slope, float(np.std(energy - (start + slope * time)))


@pytest.mark.lammps
@pytest.mark.slow
@pytest.mark.parametrize("kappa", [0.0, 1.5])
def test_nve_conserves_energy_at_both_timesteps_as_well_as_kremer_grest(
    tmp_path, kappa
):
    """30 tau of NVE at dt = 0.005 and at 0.01, this model against WCA.

    The shared driver integrates everything with --timestep, 0.005 by
    default; 0.01 is what a user would try next, and the papers state no
    timestep for this model.
    The reference is the Kremer-Grest melt the model starts from (FENE, WCA,
    cosine bending) in the same test, for which 0.01 is the standard value.
    1200 beads, energy per bead every tau, a straight line fitted.

    Measured when this was written, on 2000 beads over 100 tau, drift in
    epsilon per bead per tau (scatter about the line in brackets):
    k_theta = 0:   0.005: +3.3e-6 (1.5e-4), WCA +3.3e-6 (2.0e-4);
                   0.01:  -1.9e-6 (7.7e-4), WCA -3.3e-6 (8.0e-4).
    k_theta = 1.5: 0.005: -1.2e-6 (1.9e-4), WCA +2.3e-6 (1.9e-4);
                   0.01:  +1.8e-5 (6.8e-4), WCA +3.2e-5 (8.7e-4).
    The tabulated force field is no worse than WCA at either timestep. The
    bounds: a drift below 2e-4 (ten times the largest measured; over the
    thermostat's damping time 2 tau that is 4e-4 epsilon per bead), and a
    scatter at most twice that of WCA at the same timestep.
    """
    replica = prepared_melt(tmp_path, kappa)
    measured = {}
    for use_hk in (0, 1):
        run_lammps(replica, NVE, kappa, ktheta=kappa, usehk=use_hk)
        measured[use_hk] = {dt: energy_drift(replica, dt) for dt in NVE_TIMESTEPS}
    for timestep in NVE_TIMESTEPS:
        (wca_drift, wca_scatter), (drift, scatter) = (
            measured[use_hk][timestep] for use_hk in (0, 1)
        )
        print(
            f"NVE k_theta = {kappa}, dt = {timestep}: drift {drift:+.2e} per bead "
            f"per tau (scatter {scatter:.1e}); WCA {wca_drift:+.2e} ({wca_scatter:.1e})"
        )
        assert abs(drift) < 2e-4, (kappa, timestep, drift)
        assert 0.0 < scatter < 2.0 * wca_scatter, (kappa, timestep, scatter)
