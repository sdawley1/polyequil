"""Tests of Grest's attractive Kremer-Grest model (polyequil.melts.models.grest).

The tests marked ``lammps`` load forcefield.in on a few beads and on a tiny
melt and need ``lmp`` on PATH.
"""

import dataclasses
import importlib.metadata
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
from polyequil.melts import driver
from polyequil.melts.cell import make_protocol
from polyequil.melts.model import Model
from polyequil.melts.models import grest
from polyequil.melts.models.grest import model
from tests.conftest import PROTOCOLS

FORCEFIELD = model.DIRECTORY / "forcefield.in"
WCA_CUTOFF = 2 ** (1 / 6)
# Variables forcefield.in may use without defining them: the driver passes them.
PASSED_IN = {"ktheta"}

distances = st.floats(0.8, 4.0)
cutoffs = st.floats(1.2, 5.0)


def lennard_jones(r):
    """Full Lennard-Jones energy, written independently of the module."""
    return 4.0 * (r**-12 - r**-6)


# ----- pair energy and force -----


def test_constants_are_the_papers():
    assert model.CUTOFF == 2.5
    assert model.NAME == "grest"
    assert "145, 141101" in model.CITATION and "Grest" in model.CITATION
    for name in model.FILES:
        assert (model.DIRECTORY / name).is_file()
    assert "forcefield.in" in model.FILES


def test_energy_shift_example():
    # 4 (2.5^-12 - 2.5^-6), evaluated by hand: 0.4^6 = 0.004096
    assert model.energy_shift(2.5) == pytest.approx(4 * (0.004096**2 - 0.004096))
    assert model.energy_shift(2.5) == pytest.approx(-0.016316891136, rel=1e-12)
    assert model.energy_shift(WCA_CUTOFF) == pytest.approx(-1.0, rel=1e-12)


def test_pair_energy_examples():
    shift = -0.016316891136
    assert model.pair_energy(1.0) == pytest.approx(-shift, rel=1e-12)
    # minimum of depth epsilon minus the shift
    assert model.pair_energy(WCA_CUTOFF) == pytest.approx(-1.0 - shift, rel=1e-12)
    assert model.pair_energy(2.0) == pytest.approx(
        4 * (2.0**-12 - 2.0**-6) - shift, rel=1e-12
    )
    assert model.pair_energy(2.5) == 0.0
    assert model.pair_energy(3.0) == 0.0
    assert isinstance(model.pair_energy(1.0), float)
    values = model.pair_energy(np.array([1.0, 2.5, 3.0]))
    assert values.shape == (3,) and values[1] == 0.0 and values[2] == 0.0


def test_pair_force_examples():
    assert model.pair_force(1.0) == pytest.approx(24.0, rel=1e-12)
    assert model.pair_force(WCA_CUTOFF) == pytest.approx(0.0, abs=1e-12)
    assert model.pair_force(2.0) == pytest.approx(
        24 * (2 * 2.0**-13 - 2.0**-7), rel=1e-12
    )
    # the "small discontinuity in the force at the cutoff" (Grest 2016)
    assert model.pair_force(2.5 - 1e-12) == pytest.approx(-0.0389994774528, rel=1e-9)
    assert model.pair_force(2.5) == 0.0
    assert model.pair_force(np.array([3.0, 4.0])).tolist() == [0.0, 0.0]


@given(cutoffs, st.floats(0.0, 1.0))
def test_pair_energy_is_continuous_and_zero_at_the_cutoff(cutoff, fraction):
    assert model.pair_energy(cutoff, cutoff) == 0.0
    assert model.pair_energy(cutoff * (1.0 + fraction), cutoff) == 0.0
    # just inside, the energy is within |F| dr of zero: no jump
    inside = cutoff * (1.0 - 1e-9)
    slope = abs(24 * (2 * cutoff**-13 - cutoff**-7)) + 1.0
    assert abs(model.pair_energy(inside, cutoff)) <= slope * cutoff * 2e-9


@given(distances, cutoffs)
def test_pair_energy_is_lennard_jones_minus_its_value_at_the_cutoff(r, cutoff):
    expected = lennard_jones(r) - lennard_jones(cutoff) if r < cutoff else 0.0
    np.testing.assert_allclose(
        model.pair_energy(r, cutoff), expected, rtol=1e-9, atol=1e-12
    )


@given(st.floats(0.8, WCA_CUTOFF * (1 - 1e-9)), st.floats(WCA_CUTOFF, 5.0))
@example(1.0, 2.5)
def test_inside_the_wca_range_the_energy_is_wca_minus_a_constant(r, cutoff):
    """So the force there is the WCA force, whatever the cutoff."""
    constant = 1.0 + model.energy_shift(cutoff)
    wca = make_protocol.wca(r)  # kg's WCA, an independent implementation
    scale = abs(wca) + 1.0
    np.testing.assert_allclose(
        model.pair_energy(r, cutoff), wca - constant, rtol=1e-9, atol=1e-9 * scale
    )
    np.testing.assert_allclose(
        model.pair_force(r, cutoff), -make_protocol.dwca(r), rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        model.pair_force(r, cutoff), model.pair_force(r, WCA_CUTOFF), rtol=1e-12
    )


def test_regression_D210_tiny_distances_give_infinite_repulsion_not_nan():
    """Both powers overflowed below about 1e-51 sigma and inf - inf was NaN."""
    assert model.pair_energy(1e-60) == math.inf
    assert model.pair_force(1e-60) == math.inf
    energies = model.pair_energy(np.array([1e-60, 1e-30]), WCA_CUTOFF)
    assert energies.tolist() == [math.inf, math.inf]


@given(st.floats(1e-300, 0.8), cutoffs)
@example(1e-60, 2.5)
@example(1e-30, 2.5)
def test_the_repulsion_grows_without_nan_as_beads_approach(r, cutoff):
    """Below sigma the energy and the force are positive, possibly infinite,
    never NaN, and grow as r shrinks (no overflow warning either)."""
    energy, force = model.pair_energy(r, cutoff), model.pair_force(r, cutoff)
    assert energy > 0.0 and force > 0.0
    assert model.pair_energy(r / 2.0, cutoff) >= energy
    assert model.pair_force(r / 2.0, cutoff) >= force


@given(distances, cutoffs)
def test_the_minimum_is_at_the_wca_cutoff(r, cutoff):
    depth = model.pair_energy(WCA_CUTOFF, cutoff)
    np.testing.assert_allclose(depth, -1.0 - model.energy_shift(cutoff), rtol=1e-9)
    assert model.pair_energy(r, cutoff) >= depth - 1e-12


@given(st.floats(0.8, 4.0), cutoffs, st.floats(1e-3, 0.999))
def test_pair_force_is_minus_the_derivative_of_the_energy(r, cutoff, where):
    r = min(r, cutoff * where)  # inside the cutoff, away from the jump
    r = max(r, 0.8)
    h = 1e-5
    if r + h >= cutoff:
        r = cutoff - 2 * h
    numeric = -(model.pair_energy(r + h, cutoff) - model.pair_energy(r - h, cutoff))
    numeric /= 2 * h
    scale = abs(numeric) + 1.0
    np.testing.assert_allclose(
        model.pair_force(r, cutoff), numeric, rtol=1e-6, atol=1e-6 * scale
    )


@given(st.lists(distances, min_size=1, max_size=8), cutoffs)
def test_arrays_give_the_scalar_values(rs, cutoff):
    r = np.array(rs)
    energy, force = model.pair_energy(r, cutoff), model.pair_force(r, cutoff)
    assert energy.shape == force.shape == r.shape
    for i, value in enumerate(rs):
        assert energy[i] == model.pair_energy(value, cutoff)
        assert force[i] == model.pair_force(value, cutoff)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_pair_functions_refuse_bad_distances_and_cutoffs(bad):
    for function in (model.pair_energy, model.pair_force):
        with pytest.raises(ValidationError):
            function(bad)
        with pytest.raises(ValidationError):
            function(np.array([1.0, bad]))
        with pytest.raises(ValidationError):
            function(1.0, bad)
    with pytest.raises(ValidationError):
        model.energy_shift(bad)


# ----- published reference values -----


def test_table_one_is_the_papers():
    assert model.TABLE_I_TEMPERATURES == (1.5, 1.0, 0.75, 0.60, 0.50)
    assert model.TABLE_I_DENSITIES == (0.765, 0.885, 0.952, 0.994, 1.022)
    assert model.TABLE_I_END_TO_END == (455.0, 532.0, 645.0, 734.0, 923.0)
    assert (model.TABLE_I_N_BEADS, model.TABLE_I_K_THETA) == (200, 1.5)
    assert model.DENSITY_T1_N200_K_THETA_1P5 == 0.885 == model.published_density(1.0)
    assert model.DENSITY_T1_N500_FLEXIBLE == 0.889
    assert (model.T_GLASS_FLEXIBLE, model.T_GLASS_K_THETA_1P5) == (0.43, 0.48)
    # the packing length the paper lists, p = N / (<R^2> rho), checks the rows
    packing = (0.57, 0.42, 0.33, 0.27, 0.21)
    for rho, r2, p in zip(
        model.TABLE_I_DENSITIES, model.TABLE_I_END_TO_END, packing, strict=True
    ):
        assert 200 / (r2 * rho) == pytest.approx(p, abs=0.0051)


def test_published_density_reproduces_the_table():
    for temperature, density in zip(
        model.TABLE_I_TEMPERATURES, model.TABLE_I_DENSITIES, strict=True
    ):
        assert model.published_density(temperature) == pytest.approx(density)
    # halfway between two rows, by hand
    assert model.published_density(1.25) == pytest.approx((0.765 + 0.885) / 2)
    assert model.published_density(0.55) == pytest.approx((0.994 + 1.022) / 2)


@given(st.floats(0.5, 1.5), st.floats(0.5, 1.5))
def test_published_density_falls_with_temperature_inside_the_table(first, second):
    low, high = sorted((first, second))
    rho_low, rho_high = model.published_density(low), model.published_density(high)
    assert 0.765 <= rho_high <= rho_low <= 1.022


outside = st.floats(-10.0, 0.5, exclude_max=True) | st.floats(
    1.5, 1e3, exclude_min=True
)


@given(outside)
@example(0.4999)
@example(1.5001)
def test_published_density_refuses_temperatures_outside_the_table(temperature):
    with pytest.raises(ValidationError, match="Table I"):
        model.published_density(temperature)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_published_density_refuses_what_is_not_a_number(bad):
    with pytest.raises(ValidationError):
        model.published_density(bad)


# ----- hooks for the shared driver -----


def test_check_kappa_accepts_the_flexible_model_silently():
    assert model.check_kappa(0.0) is None


@given(st.floats(1e-6, 100.0))
@example(1.5)
def test_check_kappa_warns_for_stiff_chains(kappa):
    warning = model.check_kappa(kappa)
    assert warning is not None
    assert "Table I" in warning and "455" in warning and f"{kappa:g}" in warning
    # the T = 0.5 value is a WCA run: the warning must say so
    assert "923 at T = 0.5 with r_c = 2^(1/6)" in warning


@given(st.floats(-100.0, -1e-6))
def test_check_kappa_warns_for_negative_stiffness_too(kappa):
    warning = model.check_kappa(kappa)
    assert warning is not None and "k_theta / k_B T" in warning


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_check_kappa_refuses_what_is_not_finite(bad):
    with pytest.raises(ValidationError):
        model.check_kappa(bad)


@given(st.floats(-1.0, 5.0))
def test_write_files_writes_nothing_and_records_the_model(kappa):
    missing = Path("no-such-directory-for-grest-tables")
    variables, record = model.write_files(missing, kappa)
    assert not missing.exists()  # no tables: the directory is not even needed
    assert variables == {}
    assert record["model"] == "grest"
    assert record["cutoff"] == 2.5 and record["shift"] is True
    assert record["energy_shift"] == model.energy_shift(2.5)
    assert record["tail_correction"] is False
    assert record["special_bonds"] == "fene"
    assert record["k_theta"] == kappa
    assert record["citation"] == model.CITATION
    assert record["published_pressure"] == model.PUBLISHED_PRESSURE == 0.02
    assert record["choices"][-3:] == list(model.RUN_CHOICES)
    assert len(record["choices"]) == 6
    assert json.loads(json.dumps(record)) == record


def test_write_files_refuses_what_check_kappa_refuses():
    with pytest.raises(ValidationError):
        model.write_files(Path("unused"), math.nan)


# ----- the join with the shared driver -----


def test_model_is_what_the_shared_driver_needs():
    assert isinstance(model.MODEL, Model)
    assert model.MODEL.name == "grest" == model.NAME
    assert model.MODEL.directory == model.DIRECTORY
    assert model.MODEL.citation == model.CITATION
    assert model.MODEL.hashed_files() == ("forcefield.in", "model.py")
    for name in model.MODEL.hashed_files():
        assert (model.MODEL.directory / name).is_file()
    # the hooks are the module's own
    assert model.MODEL.check_kappa is model.check_kappa
    assert model.MODEL.write_files is model.write_files
    assert model.MODEL.check_kappa(0.0) is None
    assert "Table I" in (model.MODEL.check_kappa(1.5) or "")
    with pytest.raises(dataclasses.FrozenInstanceError):
        model.MODEL.name = "other"


def test_the_command_is_registered_and_resolves():
    (entry,) = importlib.metadata.entry_points(
        group="console_scripts", name="polyequil-grest"
    )
    assert entry.value == "polyequil.melts.models.grest:main"
    assert entry.load() is grest.main is model.main
    assert grest.MODEL is model.MODEL and grest.HELP_NOTES is model.HELP_NOTES
    assert grest.__all__ == ["HELP_NOTES", "MODEL", "main"]


def grest_command(*arguments):
    command = [sys.executable, "-m", "polyequil.melts.models.grest", *arguments]
    return subprocess.run(command, capture_output=True, text=True)


def test_help_says_what_a_user_of_the_model_must_know():
    done = grest_command("--help")
    assert done.returncode == 0 and done.stderr == ""
    text = " ".join(done.stdout.split())  # the help is wrapped
    assert text.startswith("usage: polyequil-grest")
    assert "Model: grest (G. S. Grest" in text and "145, 141101" in text
    for option in ("--history", "--temperature", "--pressure", "--switch-time",
                   "--hold-time", "--cooling-rate", "--temperature-step",
                   "--step-time", "--protocol", "--kappa", "--replicas"):  # fmt: skip
        assert option in text
    # the model's own notes follow the driver's description, as written
    assert done.stdout.count(model.HELP_NOTES) == 1
    assert done.stdout.index(model.HELP_NOTES) < done.stdout.index("\noptions:")
    notes = " ".join(model.HELP_NOTES.split())
    assert "published densities are at P = 0.02" in notes
    assert "default --pressure is 0: pass --pressure 0.02" in notes
    assert "0.889 (N = 500, k_theta = 0)" in notes
    assert "0.885 (N = 200, k_theta = 1.5)" in notes
    assert "1.5: 0.765, 1: 0.885, 0.75: 0.952, 0.6: 0.994, 0.5: 1.022" in notes
    assert "about 0.43 for k_theta = 0 and 0.48 for k_theta = 1.5" in notes
    assert "With k_theta > 0 the chain dimensions drift on cooling" in notes
    assert "<R^2> = 532 at T = 1 and 734 at T = 0.6" in notes
    assert "above 5.8 sigma" in notes
    # what is ours where the paper differs or is silent
    assert (
        "Grest used Gamma = 0.01 / tau for N = 200 and 0.5 / tau for N = 500" in notes
    )
    assert "barostat: the shared driver's" in notes and "names none" in notes
    assert "timestep: the shared driver's --timestep, one value" in notes
    assert "Grest used 0.01 tau" in notes
    assert "rho = 0.85 and T = 1" in notes and "two-phase regime" in notes
    assert max(map(len, model.HELP_NOTES.split("\n"))) <= 79


def test_the_notes_are_the_models_and_only_help_shows_them(capsys):
    assert model.MODEL.notes == model.HELP_NOTES
    with pytest.raises(SystemExit) as stopped:
        model.main(["--help"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out.count(model.HELP_NOTES) == 1
    # a usage error is the driver's, without the notes
    with pytest.raises(SystemExit) as stopped:
        model.main(["--history", "isothermal", "--temperature", "0.5"])
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert "--switch-time" in captured.err
    assert "notes for Grest" not in captured.out + captured.err


def test_a_refused_stiffness_is_a_usage_error_before_anything_is_built(tmp_path):
    done = grest_command(
        "--runs", str(tmp_path / "runs"), "--kappa", "nan", "--history", "isothermal",
        "--temperature", "0.5", "--switch-time", "5", "--hold-time", "5",
    )  # fmt: skip
    assert done.returncode == 2
    assert not (tmp_path / "runs").exists()


def test_the_skin_is_forcefield_ins():
    (skin,) = re.findall(r"^neighbor\s+(\S+) bin\s*$", forcefield_code(), re.MULTILINE)
    assert float(skin) == model.SKIN


# ----- forcefield.in as text -----


def forcefield_code():
    """forcefield.in without its comments."""
    text = FORCEFIELD.read_text()
    return "\n".join(line.split("#")[0] for line in text.split("\n"))


def test_every_forcefield_variable_is_defined_or_passed_in():
    code = forcefield_code()
    defined = set(re.findall(r"^\s*variable\s+(\w+)\s", code, re.MULTILINE))
    variables, _ = model.write_files(Path("unused"), 1.5)
    used = set(re.findall(r"\$\{(\w+)\}", code)) | set(re.findall(r"v_(\w+)", code))
    assert used <= defined | PASSED_IN | set(variables), used
    # each variable passed in is named in the header, where a reader looks
    header = FORCEFIELD.read_text().split("\n\n")[0]
    for name in PASSED_IN:
        assert name in header


def test_forcefield_numbers_are_the_modules():
    code = forcefield_code()
    (style,) = re.findall(r"^pair_style\s+lj/cut\s+(\S+)\s*$", code, re.MULTILINE)
    (coeff,) = re.findall(r"^pair_coeff\s+(.*\S)\s*$", code, re.MULTILINE)
    assert float(style) == model.CUTOFF
    assert coeff.split() == ["*", "*", "1.0", "1.0"]  # the style's cutoff applies
    assert re.search(r"^pair_modify\s+shift yes tail no\s*$", code, re.MULTILINE)
    assert re.search(r"^special_bonds\s+fene\s*$", code, re.MULTILINE)
    assert re.search(r"^bond_coeff\s+1 30.0 1.5 1.0 1.0\s*$", code, re.MULTILINE)
    assert re.search(r"^angle_coeff\s+1 \$\{ktheta\}\s*$", code, re.MULTILINE)


def test_forcefield_sets_interactions_and_nothing_else():
    allowed = {
        "bond_style", "bond_coeff", "angle_style", "angle_coeff", "special_bonds",
        "pair_style", "pair_coeff", "pair_modify", "neighbor", "neigh_modify",
        "comm_modify",
    }  # fmt: skip
    commands = {
        line.split()[0] for line in forcefield_code().split("\n") if line.strip()
    }
    assert commands == allowed


# ----- LAMMPS -----

HEADER = """\
units       lj
atom_style  angle
boundary    p p p
"""

FEW_BEADS = """\
LAMMPS data file: a few beads for tests/test_melts_grest.py

{n} atoms
{n_bonds} bonds
{n_angles} angles
1 atom types
1 bond types
1 angle types

-10.0 10.0 xlo xhi
-10.0 10.0 ylo yhi
-10.0 10.0 zlo zhi

Masses

1 1.0

Atoms

{atoms}
{topology}
"""


def lammps(directory, script, *variables):
    """Run a LAMMPS script in directory and return its screen output."""
    (directory / "in.test").write_text(script)
    command = ["lmp", "-in", "in.test", "-log", "none", "-echo", "none"]
    for name, value in zip(variables[::2], variables[1::2], strict=True):
        command += ["-var", name, str(value)]
    done = subprocess.run(command, cwd=directory, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "ERROR" not in done.stdout
    return done.stdout


def results(output, key):
    """Rows of numbers printed as `key a b ...` by a script."""
    rows = [line.split()[1:] for line in output.split("\n") if line.startswith(key)]
    return np.array(rows, dtype=float)


def write_beads(directory, positions, bonded):
    """Write beads on the x axis; bonded makes them one chain."""
    n = len(positions)
    atoms = "\n".join(f"{i + 1} 1 1 {x:.17g} 0.0 0.0" for i, x in enumerate(positions))
    topology = ""
    if bonded:
        bonds = "\n".join(f"{i + 1} 1 {i + 1} {i + 2}" for i in range(n - 1))
        angles = "\n".join(f"{i + 1} 1 {i + 1} {i + 2} {i + 3}" for i in range(n - 2))
        topology = f"\nBonds\n\n{bonds}\n\nAngles\n\n{angles}\n"
    text = FEW_BEADS.format(
        n=n,
        n_bonds=n - 1 if bonded else 0,
        n_angles=n - 2 if bonded else 0,
        atoms=atoms,
        topology=topology,
    )
    (directory / "beads.data").write_text(text)


@pytest.mark.lammps
def test_lammps_pair_energy_and_force_are_the_python_functions(tmp_path):
    """Two free beads: `pe` and the force on bead 2 at each distance."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    write_beads(tmp_path, [0.0, 1.0], bonded=False)
    distances = [0.9, 1.0, WCA_CUTOFF, 1.3, 2.0, 2.49, 2.499999, 2.500001, 2.6, 3.0]
    script = (
        HEADER
        + f"""
read_data   beads.data
include     {FORCEFIELD}
thermo_modify norm no
variable    f2 equal fx[2]
variable    r index {" ".join(f"{r:.17g}" for r in distances)}
label       next
set         atom 2 x ${{r}}
run         0 post no
print       "RESULT ${{r}} $(pe:%.17g) $(v_f2:%.17g)"
next        r
jump        SELF next
"""
    )
    table = results(lammps(tmp_path, script, "ktheta", 0.0), "RESULT")
    assert table.shape == (len(distances), 3)
    np.testing.assert_allclose(table[:, 0], distances, rtol=1e-15)
    np.testing.assert_allclose(
        table[:, 1], model.pair_energy(table[:, 0]), rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(
        table[:, 2], model.pair_force(table[:, 0]), rtol=1e-12, atol=1e-14
    )
    assert table[-3:, 1].tolist() == [0.0, 0.0, 0.0]  # beyond the cutoff


@pytest.mark.lammps
def test_lammps_bonded_neighbours_keep_wca_and_second_neighbours_attract(tmp_path):
    """A straight trimer: the pair energy is that of beads 1 and 3 alone, the
    bond energy is FENE plus FENE's own WCA, and a second include changes
    nothing."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    # one bond shorter than 2^(1/6), one stretched beyond it
    first, second = 0.95, 1.2
    write_beads(tmp_path, [0.0, first, first + second], bonded=True)
    script = (
        HEADER
        + f"""
read_data   beads.data
include     {FORCEFIELD}
thermo_modify norm no
run         0 post no
print       "RESULT $(epair:%.17g) $(ebond:%.17g) $(eangle:%.17g)"
include     {FORCEFIELD}
thermo_modify norm no
run         0 post no
print       "RESULT $(epair:%.17g) $(ebond:%.17g) $(eangle:%.17g)"
"""
    )
    ktheta = 1.5
    table = results(lammps(tmp_path, script, "ktheta", ktheta), "RESULT")
    assert table.shape == (2, 3)
    assert table[0].tolist() == table[1].tolist()
    epair, ebond, eangle = table[0]
    assert epair == pytest.approx(model.pair_energy(first + second), rel=1e-12)

    def fene(r):
        return -0.5 * 30.0 * 1.5**2 * math.log(1.0 - (r / 1.5) ** 2)

    wca = float(make_protocol.wca(first))  # none for the stretched bond
    assert ebond == pytest.approx(fene(first) + fene(second) + wca, rel=1e-12)
    # U = k_theta (1 + cos theta), theta = 180 degrees for a straight chain
    assert eangle == pytest.approx(0.0, abs=1e-12)


@pytest.fixture(scope="module")
def melt(tmp_path_factory):
    """A tiny Kremer-Grest melt (WCA, rho = 0.85, T = 1): its final.restart."""
    if shutil.which("lmp") is None:
        pytest.skip("no lmp on PATH")
    replica = tmp_path_factory.mktemp("grest_melt")
    command = [sys.executable, "-m", "polyequil.melts.cell.build_melt", str(replica)]
    command += [
        "--n-beads",
        "20",
        "--n-chains",
        "60",
        "--kappa",
        "0",
        "--root-seed",
        "3",
    ]
    subprocess.run(command, check=True, capture_output=True)
    command = ["lmp", "-in", str(PROTOCOLS / "fast_pushoff.in"), "-log", "none"]
    command += ["-var", "wca", str(driver.WCA), "-var", "vseed", "11"]
    command += ["-var", "nextfile", str(driver.STAGES / "production.in")]
    command += ["-var", "lseed", "12", "-var", "nprod", "5000", "-var", "ktheta", "0.0"]
    # the dense frames end with the run: passed as the driver passes it
    command += ["-var", "fastuntil", "5000"]
    done = subprocess.run(command, cwd=replica, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-2000:]
    return replica / "final.restart"


# A restart keeps neither fixes nor all settings: the stages of the shared
# layer include forcefield.in after read_restart, as here.
MELT = """
read_restart {restart}
reset_timestep 0
# the state kg's production.in leaves (handover.in)
bond_style  fene
bond_coeff  1 30.0 1.5 1.0 1.0
angle_style cosine
angle_coeff 1 ${{ktheta}}
special_bonds fene
pair_style  lj/cut 1.122462048309373
pair_modify shift yes
pair_coeff  * * 1.0 1.0 1.122462048309373
neighbor    0.4 bin
neigh_modify every 1 delay 0 check yes
comm_modify cutoff 2.0
{include}
fix         integrate all nve
fix         thermostat all langevin 1.0 1.0 2.0 77 zero yes
timestep    0.005
thermo      1000
run         6000
# the mean over steps 6010 to 12000, written at step 12000
variable    p equal press
variable    rho equal density
fix         mean all ave/time 10 600 6000 v_p v_rho
run         6000
print       "RESULT $(f_mean[1]:%.10g) $(f_mean[2]:%.10g)"
"""


@pytest.mark.lammps
@pytest.mark.slow
def test_lammps_attraction_lowers_the_melt_pressure(tmp_path, melt):
    """At rho = 0.85 and T = 1 the WCA melt has P near 5; with the attraction
    the pressure is far lower (direction and rough size only)."""
    include = f"include     {FORCEFIELD}\n" * 2  # twice: must be harmless
    script = MELT.format(restart=melt, include=include)
    ((attractive, density),) = results(
        lammps(tmp_path, script, "ktheta", 0.0), "RESULT"
    )
    script = MELT.format(restart=melt, include="")
    ((repulsive, _),) = results(lammps(tmp_path, script, "ktheta", 0.0), "RESULT")
    assert density == pytest.approx(0.85, rel=1e-6)
    assert 4.0 < repulsive < 6.0
    assert attractive < repulsive - 2.5
    assert attractive < 2.0, (attractive, repulsive)
