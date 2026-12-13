r"""
Potentials of the Hsu-Kremer model, their LAMMPS tables, and the driver hooks.

The model is that of H.-P. Hsu and K. Kremer, "A coarse-grained polymer model
for studying the glass transition", J. Chem. Phys. 150, 091101 (2019),
arXiv:1812.09769. It was written from the text and equations of that paper
and of two restatements by the same authors, J. Chem. Phys. 153, 144902
(2020), arXiv:2009.08999 (section II.A), and J. Chem. Phys. 159, 071104
(2023), arXiv:2306.01560 (supplement, "Simulation models"). No simulation
code was consulted. The 2019 paper has an erratum, J. Chem. Phys. 150, 159902
(2019), which we have not read: it is reported to correct a figure and
labels, and it is cited so that a reader can check.

What the papers print (LJ units; theta is the angle between successive bond
vectors, 0 for a straight chain):

- Kremer-Grest chains: FENE bonds with k = 30, R0 = 1.5 and WCA, the LJ
  potential cut and shifted at r_cut = 2^(1/6) (2020, eqs. 1 to 3; the 2019
  paper says "standard bead spring model").
- Attraction "between all non-bonded monomers" (2019, eq. 1):
  U_ATT(r) = alpha cos[pi (r / r_cut)^2] for r_cut <= r < r_c^a, 0 otherwise,
  with r_c^a = sqrt(2) r_cut = 1.5874 and alpha = 0.5145, so that the force is
  zero at both ends and the pressure is 0 at rho = 0.85, T = 1.
- Bending (2019, eq. 2): U_BEND(theta) = -a_theta sin^2(b_theta theta) for
  0 < theta < theta_c = pi / b_theta, where the force vanishes, replacing
  k_theta (1 - cos theta). That is the bending energy of polyequil.melts and of
  LAMMPS's `angle_style cosine`, which write it k_theta (1 + cos theta) with
  the angle at the middle bead (180 degrees for a straight chain) in place of
  the angle between successive bonds: one potential, two angle conventions.
  The paper reports that a_theta = 4.5 and b_theta = 1.5 match the chain
  conformations of k_theta = 1.5 at T = 1 and nearly keep them on cooling;
  its summary gives, "keeping alpha = 0.5145", a_theta = 4.5 for
  0 <= k_theta <= 2 and b_theta = 1.32, 1.40, 1.50, 1.70 for
  k_theta = 0.5, 1.0, 1.5, 2.0. That match is the papers' statement, not a
  result of this package: see the notes of polyequil.melts.models.hsu_kremer.

Where the papers are silent or disagree, and what this module does (the list
`OUR_CHOICES` goes into every run's record):

- Additive constants of the pair energy. The three papers print three
  constants in the well: cos (2019), cos + 1 (2020), cos - 1 (2023), each with
  "0 otherwise"; only the force is the same in all. Here the pair energy is
  continuous everywhere and zero beyond r_c^a: alpha [cos - 1] in the well
  (the 2023 form) and, our choice, WCA - 2 alpha inside r_cut. The well is
  2 alpha = 1.029 deep.
- Beyond theta_c the bending energy is zero (our choice; the papers define
  the potential below theta_c only). Energy and torque are continuous there.
- The i / i + 2 neighbours along a chain are non-bonded and feel the well;
  bonded pairs feel FENE and its WCA only (our reading of "non-bonded").
- k_theta = 0 runs without a bending potential: WCA and the well on flexible
  chains. That is our choice, not a published parameter set (no b_theta is
  printed for it). Any stiffness other than 0 and the four
  published ones is refused.
- The potentials are tabulated for LAMMPS (`pair_style table`,
  `angle_style table`, both `linear`); see `pair_table` and `angle_table` for
  the resolution and the accuracy.
- The papers' simulations (ESPResSo++) state no timestep for this model; the
  2020 paper calls 0.01 the standard value for the Kremer-Grest melt.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil.errors import ValidationError
from polyequil.melts.cell.make_protocol import WCA_CUTOFF, dwca, wca

# ============================================================
# CONSTANTS
# ============================================================

# ----- the model (source of each number: module docstring) -----
R_CUT = WCA_CUTOFF  # 2^(1/6): end of WCA, start of the well
R_ATT = math.sqrt(2.0) * R_CUT  # r_c^a = 2^(2/3) = 1.5874: end of the well
ALPHA = 0.5145  # 2019 eq. 1 and summary; the same for every stiffness
WELL_DEPTH = 2.0 * ALPHA  # of the pair energy as defined here
A_THETA = 4.5  # 2019, text below eq. 2 and summary
# b_theta of each published k_theta (2019, summary paragraph)
B_THETA = MappingProxyType({0.5: 1.32, 1.0: 1.40, 1.5: 1.50, 2.0: 1.70})
FENE_K, FENE_R0 = 30.0, 1.5  # 2020 eq. 3; set in forcefield.in

# ----- tables (our choices) -----
# Pair table: uniform in r^2 from (r_cut / 2)^2 to r_c^a^2. The span is then
# 7 / 4 r_cut^2 and r_cut^2 lies 3 / 7 of the way, so with a multiple of 7
# intervals it is a node and no interval holds the kink of the force there.
PAIR_TABLE_POINTS, PAIR_TABLE_R_MIN = 28_001, R_CUT / 2.0
# Stated accuracy of linear interpolation in r^2, for r >= 0.8:
# |dU| <= 1e-5 and |dF| <= 1e-6 max(1, |F|).
PAIR_ACCURACY_R_MIN, PAIR_ENERGY_ACCURACY, PAIR_FORCE_ACCURACY = 0.8, 1.0e-5, 1.0e-6
# Angle table: 0 to 180 degrees in 5 * 3927 intervals. 3927 = 3 * 7 * 11 * 17
# makes theta_c = 180 / b_theta degrees a node for b_theta = 33/25, 7/5, 3/2
# and 17/10, so no interval holds the kink of the torque there.
ANGLE_TABLE_POINTS = 5 * 3927 + 1
# Stated accuracy of linear interpolation: energy (epsilon) and dE/dtheta
# (epsilon per radian) both within 1e-6.
ANGLE_ACCURACY = 1.0e-6
PAIR_FILE, PAIR_KEYWORD = "hsu_kremer_pair.table", "HSU_KREMER_PAIR"
ANGLE_FILE, ANGLE_KEYWORD = "hsu_kremer_angle.table", "HSU_KREMER_BEND"

# ----- what the shared driver's Model is built from -----
MODEL_NAME = "hsu_kremer"
DIRECTORY = Path(__file__).resolve().parent
FILES = ("forcefield.in", "potentials.py")  # hashed into a run's provenance
CITATION = (
    "H.-P. Hsu and K. Kremer, A coarse-grained polymer model for studying the "
    "glass transition, J. Chem. Phys. 150, 091101 (2019); erratum 150, 159902 "
    "(2019); restated in J. Chem. Phys. 153, 144902 (2020) and 159, 071104 (2023)"
)
OUR_CHOICES = (
    "pair energy continuous and zero beyond r_c^a: alpha [cos(pi (r/r_cut)^2) - 1] "
    "in the well (the 2023 paper's constant; 2019 prints cos, 2020 cos + 1) and "
    "WCA - 2 alpha inside r_cut; the forces are the papers'",
    "bending energy zero beyond theta_c = pi / b_theta (the papers define it "
    "below theta_c only)",
    "i / i + 2 neighbours along a chain feel the pair potential; bonded pairs "
    "feel FENE with its own WCA only (special_bonds fene)",
    "k_theta = 0 has no bending potential (not a published parameter set: no "
    "b_theta is printed for it); other stiffnesses than the published 0.5, "
    "1.0, 1.5, 2.0 are refused",
    "potentials tabulated for LAMMPS with linear interpolation; pair table "
    "from r_cut / 2, below which LAMMPS stops with an error",
    "FENE k = 30, R0 = 1.5 taken from the 2020 paper (2019 says 'standard "
    "bead spring model')",
    "neighbour skin 0.4 and ghost cutoff 2.0, as in the Kremer-Grest protocols",
)

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
FloatOrArray = float | FloatArray  # the potentials take a number or an array

# ============================================================
# PUBLIC API
# ============================================================


def pair_energy(r: FloatOrArray) -> FloatOrArray:
    """Return the pair energy of two non-bonded beads at distance r.

    WCA - 2 alpha for r < 2^(1/6), alpha [cos(pi (r / r_cut)^2) - 1] up to
    r_c^a = 2^(2/3), zero beyond: continuous everywhere (the additive
    constants are our choice, see the module docstring).

    Parameters
    ----------
    r : float or ndarray
        Distance, sigma; positive and finite.

    Returns
    -------
    float or ndarray
        Energy, epsilon; a float for a float, else an array of r's shape;
        +inf where r^-6 overflows, never NaN (D-212).

    Raises
    ------
    ValidationError
        If a distance is not positive and finite.

    Examples
    --------
    The well is 2 alpha deep at r_cut and ends at r_c^a:

    >>> round(pair_energy(R_CUT), 12), pair_energy(R_ATT), pair_energy(2.0)
    (-1.029, 0.0, 0.0)
    """
    x = _distances(r)
    core = np.minimum(x, R_CUT)  # keeps r^-12 out of the branches not taken
    well = np.clip(x, R_CUT, R_ATT)
    energy = np.where(
        x < R_CUT,
        wca(core) - WELL_DEPTH,
        ALPHA * (np.cos(np.pi * (well / R_CUT) ** 2) - 1.0),
    )
    return _like(r, np.where(x < R_ATT, energy, 0.0))


def pair_force(r: FloatOrArray) -> FloatOrArray:
    """Return the pair force -dU/dr of two non-bonded beads at distance r.

    The WCA force inside 2^(1/6), the force of the attractive well of Hsu
    and Kremer (2019, eq. 1) up to r_c^a, zero beyond; continuous, and zero
    at both cutoffs.

    Parameters
    ----------
    r : float or ndarray
        Distance, sigma; positive and finite.

    Returns
    -------
    float or ndarray
        Force, epsilon / sigma, positive when repulsive; a float for a
        float, else an array of r's shape; +inf where r^-6 overflows, never
        NaN (D-212).

    Raises
    ------
    ValidationError
        If a distance is not positive and finite.

    Examples
    --------
    Repulsive in the core, attractive in the well, zero beyond:

    >>> round(pair_force(1.0), 12), pair_force(1.3) < 0.0, pair_force(1.6)
    (24.0, True, 0.0)
    """
    x = _distances(r)
    core = np.minimum(x, R_CUT)
    well = np.clip(x, R_CUT, R_ATT)
    attraction = (
        ALPHA * np.sin(np.pi * (well / R_CUT) ** 2) * 2.0 * np.pi * well / R_CUT**2
    )
    force = np.where(x < R_CUT, -dwca(core), attraction)
    return _like(r, np.where(x < R_ATT, force, 0.0))


def bending_energy(theta: FloatOrArray, b_theta: float) -> FloatOrArray:
    """Return the bending energy at the angle theta between successive bonds.

    -a_theta sin^2(b_theta theta) below theta_c = pi / b_theta (Hsu and
    Kremer 2019, eq. 2, a_theta = 4.5) and zero from there on (our choice).

    Parameters
    ----------
    theta : float or ndarray
        Angle between successive bond vectors, radians, in [0, pi]; 0 is a
        straight chain.
    b_theta : float
        The paper's b_theta, at least 1 (so that theta_c <= pi).

    Returns
    -------
    float or ndarray
        Energy, epsilon, in [-4.5, 0].

    Raises
    ------
    ValidationError
        If an angle is outside [0, pi] or b_theta is not finite and >= 1.

    Examples
    --------
    b_theta = 1.5 has its minimum at 60 degrees and its cutoff at 120:

    >>> round(bending_energy(math.pi / 3, 1.5), 12), bending_energy(2.5, 1.5)
    (-4.5, 0.0)
    """
    return _like(theta, _bending(_angles(theta, math.pi), _checked_b(b_theta))[0])


def bending_derivative(theta: FloatOrArray, b_theta: float) -> FloatOrArray:
    """Return dU_BEND/dtheta, epsilon per radian (see `bending_energy`).

    Parameters
    ----------
    theta : float or ndarray
        Angle between successive bond vectors, radians, in [0, pi].
    b_theta : float
        The paper's b_theta, at least 1.

    Returns
    -------
    float or ndarray
        -a_theta b_theta sin(2 b_theta theta) below theta_c, zero beyond.

    Raises
    ------
    ValidationError
        If an angle is outside [0, pi] or b_theta is not finite and >= 1.

    Examples
    --------
    >>> round(bending_derivative(math.pi / 6, 1.5), 12)
    -6.75
    """
    return _like(theta, _bending(_angles(theta, math.pi), _checked_b(b_theta))[1])


def angle_energy(angle: FloatOrArray, b_theta: float) -> FloatOrArray:
    """Return the bending energy at a LAMMPS angle, in degrees.

    LAMMPS measures the angle at the middle bead between its two bonds: 180
    degrees for a straight chain, so angle = 180 - theta of `bending_energy`.

    Parameters
    ----------
    angle : float or ndarray
        LAMMPS angle, degrees, in [0, 180].
    b_theta : float
        The paper's b_theta, at least 1.

    Returns
    -------
    float or ndarray
        Energy, epsilon.

    Raises
    ------
    ValidationError
        If an angle is outside [0, 180] or b_theta is not finite and >= 1.

    Examples
    --------
    >>> angle_energy(180.0, 1.5), round(angle_energy(120.0, 1.5), 12)
    (0.0, -4.5)
    """
    theta = np.radians(180.0 - _angles(angle, 180.0))
    return _like(angle, _bending(theta, _checked_b(b_theta))[0])


def angle_derivative(angle: FloatOrArray, b_theta: float) -> FloatOrArray:
    """Return dE/d(angle) at a LAMMPS angle, epsilon per degree.

    Minus this is the fourth column of a LAMMPS angle table.

    Parameters
    ----------
    angle : float or ndarray
        LAMMPS angle, degrees, in [0, 180] (180 = straight).
    b_theta : float
        The paper's b_theta, at least 1.

    Returns
    -------
    float or ndarray
        Derivative of `angle_energy` with respect to the angle in degrees.

    Raises
    ------
    ValidationError
        If an angle is outside [0, 180] or b_theta is not finite and >= 1.

    Examples
    --------
    Opening a 150 degree angle towards straight costs energy:

    >>> round(angle_derivative(150.0, 1.5) * 180.0 / math.pi, 12)
    6.75
    """
    theta = np.radians(180.0 - _angles(angle, 180.0))
    slope = -_bending(theta, _checked_b(b_theta))[1] * (np.pi / 180.0)
    return _like(angle, slope)


def bending_parameters(kappa: float) -> dict[str, float] | None:
    """Return a_theta, b_theta and theta_c of a stiffness, None for kappa = 0.

    Parameters
    ----------
    kappa : float
        Bending constant k_theta of the Kremer-Grest melt the model replaces.

    Returns
    -------
    dict or None
        "a_theta" (epsilon), "b_theta" and "theta_c_degrees"; None for
        kappa = 0, which has no bending potential.

    Raises
    ------
    ValidationError
        If kappa is not 0 or one of the published 0.5, 1.0, 1.5, 2.0.

    Examples
    --------
    >>> bending_parameters(1.5)
    {'a_theta': 4.5, 'b_theta': 1.5, 'theta_c_degrees': 120.0}
    >>> bending_parameters(0.0) is None
    True
    """
    if kappa == 0.0:
        return None
    if kappa not in B_THETA:  # also catches NaN
        raise ValidationError(
            "the Hsu-Kremer model is published for k_theta = 0.5, 1.0, 1.5 and "
            "2.0 only (and runs without bending for 0); allowed values: "
            f"0, 0.5, 1.0, 1.5, 2.0; got {kappa!r}"
        )
    b_theta = B_THETA[kappa]
    return {
        "a_theta": A_THETA,
        "b_theta": b_theta,
        "theta_c_degrees": 180.0 / b_theta,
    }


def check_kappa(kappa: float) -> str | None:
    """Refuse a stiffness the model is not published for.

    Parameters
    ----------
    kappa : float
        Bending constant k_theta of the Kremer-Grest melt.

    Returns
    -------
    str or None
        A warning for kappa = 0 (no bending potential), else None.

    Raises
    ------
    ValidationError
        If kappa is not 0, 0.5, 1.0, 1.5 or 2.0; the message names them.

    Examples
    --------
    >>> check_kappa(1.5) is None
    True
    >>> "no bending" in check_kappa(0.0)
    True
    """
    if bending_parameters(kappa) is not None:
        return None
    return (
        "k_theta = 0: the Hsu-Kremer model runs with no bending potential "
        "(the papers give b_theta for k_theta = 0.5 to 2.0 only)"
    )


def pair_table() -> str:
    """Return the LAMMPS pair table of `pair_energy` and `pair_force`.

    `PAIR_TABLE_POINTS` points uniform in r^2 from (r_cut / 2)^2 to r_c^a^2,
    declared with the RSQ parameter, for `pair_style table linear` with the
    same number of points: LAMMPS then uses the file's values as its
    interpolation table, with no spline fit in between. Linear interpolation
    in r^2 reproduces the functions for r >= 0.8 to `PAIR_ENERGY_ACCURACY`
    (1e-5 epsilon) and to `PAIR_FORCE_ACCURACY` (1e-6) times max(1, abs(F));
    in the well both errors are below 1e-7. Below r_cut / 2 = 0.561, where
    the energy is 3968 epsilon, LAMMPS stops with an error.

    Returns
    -------
    str
        The file: a header, the keyword, "N <points> RSQ <rlo> <rhi>", a
        blank line, then index, r, energy, force (-dU/dr).

    Examples
    --------
    >>> lines = pair_table().splitlines()
    >>> lines[3], lines[4].split()[:3], len(lines)
    ('HSU_KREMER_PAIR', ['N', '28001', 'RSQ'], 28007)
    >>> [float(word) for word in lines[-1].split()[2:]]
    [0.0, 0.0]
    """
    squared = np.linspace(PAIR_TABLE_R_MIN**2, R_ATT**2, PAIR_TABLE_POINTS)
    r = np.sqrt(squared)
    r[-1] = R_ATT  # exactly: energy and force are zero from here on
    energy, force = pair_energy(r), pair_force(r)
    assert isinstance(energy, np.ndarray) and isinstance(force, np.ndarray)
    header = [
        "# DATE: 2026-12-09  UNITS: lj  CONTRIBUTOR: polyequil.melts.models.hsu_kremer",
        "# WCA plus the attractive well of Hsu and Kremer, J. Chem. Phys. 150,",
        "# 091101 (2019), alpha = 0.5145; columns: index, r, energy, force",
        PAIR_KEYWORD,
        f"N {PAIR_TABLE_POINTS} RSQ {PAIR_TABLE_R_MIN!r} {R_ATT!r}",
        "",
    ]
    rows = [
        f"{i + 1} {r[i]:.16e} {energy[i]:.16e} {force[i]:.16e}"
        for i in range(PAIR_TABLE_POINTS)
    ]
    return "\n".join([*header, *rows]) + "\n"


def angle_table(b_theta: float) -> str:
    """Return the LAMMPS angle table of the bending potential.

    `ANGLE_TABLE_POINTS` angles from 0 to 180 degrees (LAMMPS's angle, 180 =
    straight), for `angle_style table linear` with the same number of
    points, so that LAMMPS interpolates between the file's own values. The
    fourth column is -dE/d(angle) per degree, as LAMMPS reads it (it
    converts to radians itself). Linear interpolation reproduces the energy
    and its derivative per radian to `ANGLE_ACCURACY` (1e-6). The optional
    FP parameter (end slopes of the preliminary spline) is left out: with
    equal numbers of points that spline is only evaluated at its nodes.

    Parameters
    ----------
    b_theta : float
        The paper's b_theta, at least 1.

    Returns
    -------
    str
        The file: comments, the keyword, "N <points>", a blank line, then
        index, angle (degrees), energy, -dE/d(angle).

    Raises
    ------
    ValidationError
        If b_theta is not finite and >= 1.

    Examples
    --------
    >>> lines = angle_table(1.5).splitlines()
    >>> lines[2:4], len(lines)
    (['HSU_KREMER_BEND', 'N 19636'], 19641)
    >>> [float(word) for word in lines[-1].split()[1:]]
    [180.0, 0.0, 0.0]
    """
    angle = np.linspace(0.0, 180.0, ANGLE_TABLE_POINTS)
    energy, slope = angle_energy(angle, b_theta), angle_derivative(angle, b_theta)
    assert isinstance(energy, np.ndarray) and isinstance(slope, np.ndarray)
    minus_slope = -slope + 0.0  # + 0.0: no "-0" in the file
    header = [
        "# Bending potential of Hsu and Kremer, J. Chem. Phys. 150, 091101 (2019):",
        f"# a_theta = {A_THETA}, b_theta = {b_theta}; index, degrees, energy, -dE/ddeg",
        ANGLE_KEYWORD,
        f"N {ANGLE_TABLE_POINTS}",
        "",
    ]
    rows = [
        f"{i + 1} {angle[i]:.16e} {energy[i]:.16e} {minus_slope[i]:.16e}"
        for i in range(ANGLE_TABLE_POINTS)
    ]
    return "\n".join([*header, *rows]) + "\n"


def write_files(
    tables_dir: Path, kappa: float
) -> tuple[dict[str, object], dict[str, Any]]:
    """Write the model's tables and return what the driver passes on.

    Parameters
    ----------
    tables_dir : Path
        Directory for the tables (`tables` in forcefield.in); created if
        missing.
    kappa : float
        Bending constant k_theta: 0, 0.5, 1.0, 1.5 or 2.0.

    Returns
    -------
    tuple of dict
        The LAMMPS variables forcefield.in needs besides `tables`
        (hkpairpoints, hkanglepoints, hkbend), and the record of the model
        for seeds.json: model, citation, parameters, our choices, tables.

    Raises
    ------
    ValidationError
        If kappa is not one of the allowed values; nothing is written then.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     variables, record = write_files(Path(directory), 1.5)
    ...     sorted(path.name for path in Path(directory).iterdir())
    ['hsu_kremer_angle.table', 'hsu_kremer_pair.table']
    >>> variables
    {'hkpairpoints': 28001, 'hkanglepoints': 19636, 'hkbend': 1}
    >>> record["parameters"]["bending"]["b_theta"]
    1.5
    """
    bending = bending_parameters(kappa)
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / PAIR_FILE).write_text(pair_table())
    if bending is not None:
        (tables_dir / ANGLE_FILE).write_text(angle_table(bending["b_theta"]))
    variables: dict[str, object] = {
        "hkpairpoints": PAIR_TABLE_POINTS,
        "hkanglepoints": ANGLE_TABLE_POINTS,
        "hkbend": int(bending is not None),
    }
    return variables, _record(kappa, bending)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _record(kappa: float, bending: dict[str, float] | None) -> dict[str, Any]:
    """Return the model's entry for seeds.json."""
    parameters = {
        "k_theta": kappa,
        "alpha": ALPHA,
        "r_cut": R_CUT,
        "r_c_attraction": R_ATT,
        "well_depth": WELL_DEPTH,
        "fene_k": FENE_K,
        "fene_r0": FENE_R0,
        "bending": bending,
    }
    pair = {
        "file": PAIR_FILE,
        "keyword": PAIR_KEYWORD,
        "points": PAIR_TABLE_POINTS,
        "spacing": "uniform in r^2",
        "r_min": PAIR_TABLE_R_MIN,
        "r_max": R_ATT,
        "interpolation": "linear",
        "accuracy_from_r": PAIR_ACCURACY_R_MIN,
        "energy_accuracy": PAIR_ENERGY_ACCURACY,
        "relative_force_accuracy": PAIR_FORCE_ACCURACY,
    }
    angle = {
        "file": ANGLE_FILE if bending is not None else None,
        "keyword": ANGLE_KEYWORD,
        "points": ANGLE_TABLE_POINTS,
        "spacing": "uniform in the angle, 0 to 180 degrees",
        "interpolation": "linear",
        "accuracy": ANGLE_ACCURACY,
    }
    return {
        "model": MODEL_NAME,
        "citation": CITATION,
        "parameters": parameters,
        "our_choices": list(OUR_CHOICES),
        "tables": {"pair": pair, "angle": angle},
    }


def _bending(theta: FloatArray, b_theta: float) -> tuple[FloatArray, FloatArray]:
    """Bending energy and dU/dtheta at checked angles theta, radians."""
    below = theta < math.pi / b_theta
    energy = np.where(below, -A_THETA * np.sin(b_theta * theta) ** 2, 0.0)
    slope = np.where(below, -A_THETA * b_theta * np.sin(2.0 * b_theta * theta), 0.0)
    return energy + 0.0, slope + 0.0  # + 0.0: no -0.0 for a straight chain


def _checked_b(b_theta: float) -> float:
    """Return b_theta, or raise if theta_c = pi / b_theta is not in (0, pi]."""
    if not (math.isfinite(b_theta) and b_theta >= 1.0):
        raise ValidationError(f"b_theta must be finite and >= 1, got {b_theta!r}")
    return float(b_theta)


def _distances(r: FloatOrArray) -> FloatArray:
    """Return r as an array, or raise if a distance is not positive and finite."""
    x = np.asarray(r, dtype=np.float64)
    if not bool(np.all(np.isfinite(x) & (x > 0.0))):
        raise ValidationError(f"every distance must be positive and finite, got {r!r}")
    return x


def _angles(angle: FloatOrArray, largest: float) -> FloatArray:
    """Return the angles as an array, or raise if one is outside [0, largest]."""
    x = np.asarray(angle, dtype=np.float64)
    if not bool(np.all((x >= 0.0) & (x <= largest))):  # False for NaN too
        raise ValidationError(
            f"every angle must be in [0, {largest:.6g}], got {angle!r}"
        )
    return x


def _like(argument: FloatOrArray, values: FloatArray) -> FloatOrArray:
    """Return values as a float if the argument was one, else as an array."""
    if np.ndim(argument) == 0:
        return float(values)
    return np.asarray(values, dtype=np.float64)
