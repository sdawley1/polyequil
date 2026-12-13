r"""
Constants, published reference values and driver hooks of Grest's model.

The model (G. S. Grest, "Communication: Polymer entanglement dynamics: Role of
attractive interactions", J. Chem. Phys. 145, 141101, 2016; read in the arXiv
version, arXiv:1610.00391) is the Kremer-Grest bead-spring model with the
Lennard-Jones potential truncated and shifted at r_c = 2.5 sigma instead of
2^(1/6) sigma:

    U(r) = 4 eps [(sigma/r)^12 - (sigma/r)^6]
           - 4 eps [(sigma/r_c)^12 - (sigma/r_c)^6]     for r < r_c, else 0,

with FENE bonds (k = 30 eps/sigma^2, R0 = 1.5 sigma) and the bending potential
U_B = k_theta (1 + cos theta). forcefield.in in this directory sets it in
LAMMPS and says which choices are ours (bonded neighbours keep FENE's own WCA,
no tail correction, neighbour and communication settings).

Everything is in Lennard-Jones reduced units (sigma, eps, tau, k_B = 1).

This module holds the cutoff, the pair energy and force as Python functions
(for tests and documentation; LAMMPS computes its own), the paper's reference
values, the two hooks the shared driver (polyequil.melts.driver) calls,
check_kappa and write_files, and, at the end, the join with that driver:
MODEL and main(), the command polyequil-grest.

Published values kept here, with what the paper says about them:

- Table I is for 250 chains of N = 200 with k_theta = 1.5 eps. Densities are
  from slow cooling at constant pressure with r_c = 2.5 sigma (the paper does
  not say how the T = 1.5 state was reached). <R^2> at T >= 0.6 is for
  r_c = 2.5 sigma; at T = 0.5 it is from a run with r_c = 2^(1/6) sigma at the
  same density. "<R^2> is independent of r_c" (at T = 1).
- Pressure: P = 0.02 eps/sigma^3, not 0 (the arXiv text prints it for the
  equilibration at T = 1, for the cooling, for the T_g runs and in the
  caption of Figure 2). The densities 0.889 and 0.885 and all of Table I are
  at that pressure. The shared driver's default is P = 0; reproducing
  Grest's densities needs --pressure 0.02. The barostat is not stated.
- Stiffness: "above T_g the monomer density and coefficient of thermal
  expansion do not depend on k_theta" (the paper's Figure 2). The two
  densities it quotes at T = 1 still differ in the third digit: 0.889
  (N = 500, k_theta = 0) and 0.885 (N = 200, k_theta = 1.5).
- T_g, from the break in the slope of rho(T) on cooling: about 0.43 for
  k_theta = 0 and about 0.48 for k_theta = 1.5, the same at cooling rates
  1e-6 and 1e-7 eps/(k_B tau).
- The paper's runs: time step 0.01 tau (0.012 for N = 500 with
  r_c = 2^(1/6) sigma), Langevin thermostat with damping
  constant Gamma = 0.01 / tau (N = 200) and 0.5 / tau (N = 500); melts built
  following Auhl et al. 2003 and equilibrated for 1e4 tau at T = 1 with
  r_c = 2.5 sigma, a density "slightly larger than" 0.85 "since for
  r_c = 2.5 sigma, (rho = 0.85, T = 1) is in the two phase regime"; cooled
  from T = 1 to 0.2 at 1e-7 eps/(k_B tau) (Figure 2
  shows N = 200 at 1e-6 and 1e-7, and N = 500 at 1e-6).
- The potential is shifted in energy, not in force: "there is small
  discontinuity in the force at the cutoff".

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any, overload

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil.errors import ValidationError
from polyequil.melts import driver
from polyequil.melts.model import Model

# ============================================================
# CONSTANTS
# ============================================================

# ----- what fills polyequil.melts.model.Model -----
NAME = "grest"  # prefix of the run-set names
DIRECTORY = Path(__file__).resolve().parent  # holds forcefield.in
FILES = ("forcefield.in", "model.py")  # hashed into the provenance record
CITATION = (
    'G. S. Grest, "Communication: Polymer entanglement dynamics: Role of '
    'attractive interactions", J. Chem. Phys. 145, 141101 (2016), '
    "arXiv:1610.00391"
)

# ----- the model -----
CUTOFF = 2.5  # r_c, sigma; forcefield.in repeats it (tests compare the two)
SKIN = 0.4  # neighbour-list skin of forcefield.in, sigma (tests compare the two)

# ----- how the melts are run: ours, where the paper differs or is silent -----
# In the help of the command and in every replica's seeds.json. The values
# themselves are the shared driver's (polyequil.melts), which records
# them; only what Grest used is stated here.
RUN_CHOICES = (
    "Langevin friction: the shared driver's, the same for every system (Gamma "
    "= 0.5 / tau, damping time 2 tau); Grest used Gamma = 0.01 / tau for N = "
    "200 and 0.5 / tau for N = 500",
    "barostat: the shared driver's (fix nph, isotropic, with the Langevin "
    "thermostat); the paper names none",
    "timestep: the shared driver's --timestep, one value for the switch-on, the "
    "constant-pressure stages and the production, recorded with the set; Grest "
    "used 0.01 tau",
)

# ----- Grest 2016, Table I: N = 200, k_theta = 1.5 -----
TABLE_I_N_BEADS, TABLE_I_K_THETA = 200, 1.5
TABLE_I_TEMPERATURES = (1.5, 1.0, 0.75, 0.60, 0.50)  # k_B T / eps
TABLE_I_DENSITIES = (0.765, 0.885, 0.952, 0.994, 1.022)  # rho sigma^3
# <R^2> / sigma^2, end to end; the last is from a run with r_c = 2^(1/6).
TABLE_I_END_TO_END = (455.0, 532.0, 645.0, 734.0, 923.0)

# ----- Grest 2016, text -----
# Densities after 1e4 tau at T = 1 and the paper's pressure.
DENSITY_T1_N500_FLEXIBLE = 0.889  # 500 chains of N = 500, k_theta = 0
DENSITY_T1_N200_K_THETA_1P5 = 0.885  # 250 chains of N = 200, k_theta = 1.5
# eps / sigma^3: equilibration and cooling; the densities here are at this P.
PUBLISHED_PRESSURE = 0.02
# Glass transition, from the break in the slope of rho(T) on cooling.
T_GLASS_FLEXIBLE = 0.43
T_GLASS_K_THETA_1P5 = 0.48

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
ModelFiles = tuple[dict[str, object], dict[str, Any]]  # LAMMPS variables, record

# ============================================================
# PUBLIC API
# ============================================================


def energy_shift(cutoff: float = CUTOFF) -> float:
    """Lennard-Jones energy 4 (r_c^-12 - r_c^-6) at the cutoff r_c > 0, eps.

    pair_energy subtracts it, so the energy is zero at the cutoff. It is
    negative for r_c > sigma: -0.0163 at 2.5 sigma, -1 at 2^(1/6) sigma.
    """
    if not (math.isfinite(cutoff) and cutoff > 0.0):
        raise ValidationError(f"the cutoff must be positive and finite, got {cutoff}")
    return 4.0 * (cutoff**-12 - cutoff**-6)


@overload
def pair_energy(r: float, cutoff: float = CUTOFF) -> float: ...
@overload
def pair_energy(r: FloatArray, cutoff: float = CUTOFF) -> FloatArray: ...
def pair_energy(r: float | FloatArray, cutoff: float = CUTOFF) -> float | FloatArray:
    """Return the truncated and shifted Lennard-Jones energy at distance r.

    U(r) = 4 (r^-12 - r^-6) - 4 (r_c^-12 - r_c^-6) for r < r_c and 0 from r_c
    on (Grest 2016). The energy is continuous at r_c; the force is not. With
    r_c = 2^(1/6) this is WCA; for any r_c >= 2^(1/6) it is WCA minus the
    constant 1 + energy_shift(r_c) at r < 2^(1/6), with its minimum,
    -(1 + energy_shift(r_c)), at 2^(1/6).

    Parameters
    ----------
    r : float or NDArray[np.float64]
        Distance or distances, sigma; positive and finite.
    cutoff : float
        r_c, sigma; 2.5 is the model's.

    Returns
    -------
    float or NDArray[np.float64]
        Energy, eps: a float for a float, otherwise an array of r's shape;
        +inf where r^-6 or its square overflows (r below about 1e-26
        sigma), never NaN (D-210).

    Raises
    ------
    ValidationError
        If a distance or the cutoff is not positive and finite.

    Examples
    --------
    At sigma the Lennard-Jones energy is zero, which leaves minus the shift;
    the minimum is a little shallower than eps:

    >>> round(pair_energy(1.0), 6)
    0.016317
    >>> round(pair_energy(2 ** (1 / 6)), 6)
    -0.983683
    >>> pair_energy(np.array([2.5, 3.0])).tolist()
    [0.0, 0.0]
    >>> pair_energy(1e-60)
    inf
    """
    shift = energy_shift(cutoff)
    x = _distances(r)
    with np.errstate(over="ignore"):  # D-210: +inf as r -> 0, never inf - inf
        inverse6 = x**-6
        energy = np.where(x < cutoff, 4.0 * inverse6 * (inverse6 - 1.0) - shift, 0.0)
    return energy if isinstance(r, np.ndarray) else float(energy)


@overload
def pair_force(r: float, cutoff: float = CUTOFF) -> float: ...
@overload
def pair_force(r: FloatArray, cutoff: float = CUTOFF) -> FloatArray: ...
def pair_force(r: float | FloatArray, cutoff: float = CUTOFF) -> float | FloatArray:
    """Return the pair force -dU/dr of pair_energy at distance r.

    F(r) = 24 (2 r^-13 - r^-7) for r < r_c and 0 from r_c on: positive where
    the beads repel (r < 2^(1/6)), negative where they attract. It jumps at
    the cutoff, from -0.039 eps/sigma to 0 for r_c = 2.5 ("a small
    discontinuity in the force", Grest 2016).

    Parameters
    ----------
    r : float or NDArray[np.float64]
        Distance or distances, sigma; positive and finite.
    cutoff : float
        r_c, sigma; 2.5 is the model's.

    Returns
    -------
    float or NDArray[np.float64]
        Force, eps / sigma: a float for a float, otherwise an array of r's
        shape; +inf where r^-6 or its square overflows (r below about 1e-26
        sigma), never NaN (D-210).

    Raises
    ------
    ValidationError
        If a distance or the cutoff is not positive and finite.

    Examples
    --------
    >>> pair_force(1.0)
    24.0
    >>> round(pair_force(1.5), 3)
    -1.158
    >>> pair_force(2.5)
    0.0
    >>> pair_force(1e-60)
    inf
    """
    energy_shift(cutoff)  # checks the cutoff
    x = _distances(r)
    with np.errstate(over="ignore"):  # D-210: +inf as r -> 0, never inf - inf
        inverse6 = x**-6
        force = np.where(x < cutoff, 24.0 * inverse6 * (2.0 * inverse6 - 1.0) / x, 0.0)
    return force if isinstance(r, np.ndarray) else float(force)


def published_density(temperature: float) -> float:
    """Return the density of Grest's Table I at a temperature inside it.

    Linear interpolation between the five rows of Table I (T = 0.5, 0.6,
    0.75, 1.0, 1.5): melts of N = 200 with k_theta = 1.5 eps, cooled slowly at
    P = 0.02 eps/sigma^3 (PUBLISHED_PRESSURE; not the driver's default
    P = 0). It is meant for
    dry-run estimates of the box and as a rough target in tests, not as an
    equation of state: nothing is returned outside the table, and the T = 0.5
    row is just above that melt's T_g (about 0.48). For other stiffnesses the
    paper says that above T_g the density does not depend on k_theta (its
    Figure 2), though the T = 1 densities it quotes are 0.889 for N = 500,
    k_theta = 0 and 0.885 for this melt.

    Parameters
    ----------
    temperature : float
        k_B T / eps, in [0.5, 1.5].

    Returns
    -------
    float
        Monomer density rho sigma^3.

    Raises
    ------
    ValidationError
        If the temperature is outside [0.5, 1.5] or not a number.

    Examples
    --------
    >>> published_density(1.0)
    0.885
    >>> round(published_density(0.9), 4)
    0.9118
    """
    low, high = min(TABLE_I_TEMPERATURES), max(TABLE_I_TEMPERATURES)
    if not low <= temperature <= high:  # false for NaN too
        raise ValidationError(
            f"Grest 2016, Table I covers {low:g} <= T <= {high:g} only "
            f"(N = {TABLE_I_N_BEADS}, k_theta = {TABLE_I_K_THETA:g}); "
            f"no published density at T = {temperature}"
        )
    # np.interp wants increasing abscissae; the table is listed from hot to cold.
    return float(
        np.interp(temperature, TABLE_I_TEMPERATURES[::-1], TABLE_I_DENSITIES[::-1])
    )


def check_kappa(kappa: float) -> str | None:
    """Check the bending constant k_theta (eps); return a warning text or None.

    Every finite k_theta is accepted (the paper studies 0 and 1.5). For
    k_theta != 0 the text warns that the chain conformations depend on the
    temperature, with the numbers of Grest's Table I.

    Parameters
    ----------
    kappa : float
        Bending constant k_theta of U_B = k_theta (1 + cos theta), eps. It is
        kg's kappa, which is in k_B T at T = 1.

    Returns
    -------
    str or None
        The warning for the user, or None for k_theta = 0.

    Raises
    ------
    ValidationError
        If k_theta is not finite.

    Examples
    --------
    >>> check_kappa(0.0) is None
    True
    >>> check_kappa(1.5).split(":")[0]
    'k_theta = 1.5 eps'
    """
    if not math.isfinite(kappa):
        raise ValidationError(f"the bending constant must be finite, got {kappa}")
    if kappa == 0.0:
        return None
    r2_hot, r2_t1, r2_cold = (TABLE_I_END_TO_END[i] for i in (0, 1, 3))
    t_hot, t_cold = TABLE_I_TEMPERATURES[0], TABLE_I_TEMPERATURES[3]
    return (
        f"k_theta = {kappa:g} eps: the bending constant is fixed in eps, so the "
        "stiffness k_theta / k_B T, and with it the chain dimensions, changes "
        "with temperature. The melt is prepared at T = 1; at another temperature "
        "its conformations are out of equilibrium until the chains have relaxed "
        f"on all scales. Grest 2016, Table I (N = {TABLE_I_N_BEADS}, k_theta = "
        f"{TABLE_I_K_THETA:g}, r_c = 2.5): <R^2> = {r2_hot:g} at T = {t_hot:g}, "
        f"{r2_t1:g} at T = 1 and {r2_cold:g} at T = {t_cold:g} "
        f"({TABLE_I_END_TO_END[4]:g} at T = {TABLE_I_TEMPERATURES[4]:g} with "
        "r_c = 2^(1/6) at the same density); for k_theta = 0 the paper cites a "
        "change of only about 5% over the same range (Bennemann et al., Phys. "
        "Rev. E 57, 843, 1998; not measured by Grest)."
    )


def write_files(tables_dir: Path, kappa: float) -> ModelFiles:
    """Return the LAMMPS variables and the seeds.json record of the model.

    The hook the shared driver calls once per replica. The model needs no
    tabulated potential, so nothing is written and tables_dir is not touched;
    forcefield.in needs no variable besides ktheta, which the driver passes.

    Parameters
    ----------
    tables_dir : Path
        Directory for tabulated potentials; unused here.
    kappa : float
        Bending constant k_theta, eps; checked with check_kappa.

    Returns
    -------
    tuple[dict[str, object], dict[str, Any]]
        The extra LAMMPS variables (none) and the record: model, cutoff,
        shift, citation and our choices, as plain JSON values.

    Raises
    ------
    ValidationError
        If k_theta is not finite.

    Examples
    --------
    >>> variables, record = write_files(Path("tables"), 0.0)
    >>> variables
    {}
    >>> record["model"], record["cutoff"], record["shift"], record["special_bonds"]
    ('grest', 2.5, True, 'fene')
    """
    check_kappa(kappa)
    record: dict[str, Any] = {
        "model": NAME,
        "citation": CITATION,
        "pair_style": "lj/cut",
        "cutoff": CUTOFF,
        "shift": True,
        "energy_shift": energy_shift(CUTOFF),
        "tail_correction": False,
        "special_bonds": "fene",
        "k_theta": kappa,
        "published_pressure": PUBLISHED_PRESSURE,
        "choices": [
            "bonded neighbours keep the WCA of LAMMPS's bond_style fene and are "
            "excluded from the pair interaction (special_bonds fene); the paper "
            "says all beads interact via the LJ potential, which differs only "
            "for bonds longer than 2^(1/6) sigma",
            "no tail correction: the model is the truncated potential",
            "neighbor skin 0.4 sigma, rebuild check every step; communication "
            "cutoff left at LAMMPS's default (2.9 sigma)",
            *RUN_CHOICES,
        ],
    }
    return {}, record


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _distances(r: float | FloatArray) -> FloatArray:
    """Return r as a float array after checking that it is positive and finite."""
    x = np.asarray(r, dtype=np.float64)
    if not bool(np.all(np.isfinite(x) & (x > 0.0))):
        raise ValidationError(f"distances must be positive and finite, got {r}")
    return x


def _help_notes() -> str:
    """Return what a user of polyequil-grest must know, from the constants."""
    p, n, k = PUBLISHED_PRESSURE, TABLE_I_N_BEADS, TABLE_I_K_THETA
    rows = zip(TABLE_I_TEMPERATURES, TABLE_I_DENSITIES, strict=True)
    table = ", ".join(f"{t:g}: {rho:g}" for t, rho in rows)
    r2_t1, r2_cold, t_cold = (
        TABLE_I_END_TO_END[1],
        TABLE_I_END_TO_END[3],
        TABLE_I_TEMPERATURES[3],
    )
    notes = {
        "pressure": f"Grest's published densities are at P = {p:g} eps/sigma^3. "
        f"The default --pressure is 0: pass --pressure {p:g} to compare with them.",
        "densities": f"at T = 1 and P = {p:g}: {DENSITY_T1_N500_FLEXIBLE:g} "
        f"(N = 500, k_theta = 0) and {DENSITY_T1_N200_K_THETA_1P5:g} (N = {n}, "
        f"k_theta = {k:g}). Table I (N = {n}, k_theta = {k:g}), T: rho = {table}. "
        "No other chain length or stiffness is published.",
        "T_g": f"about {T_GLASS_FLEXIBLE:g} for k_theta = 0 and "
        f"{T_GLASS_K_THETA_1P5:g} for k_theta = {k:g}, from the break in the slope "
        "of rho(T) on cooling at 1e-6 and 1e-7 eps/(k_B tau). Our remark, not "
        "the paper's: below T_g expect the result to depend on the history.",
        "--kappa": "is k_theta in eps; any finite value is accepted, and the "
        "default is two sets, 0.0 and 1.5. With k_theta > 0 the chain dimensions "
        f"drift on cooling (<R^2> = {r2_t1:g} at T = 1 and {r2_cold:g} at T = "
        f"{t_cold:g} in Table I): a melt prepared at T = 1 is out of equilibrium "
        "at another temperature until its chains have relaxed on all scales. A "
        "warning says so at every run.",
        "switch-on": "starts where the melt was prepared, at rho = 0.85 and T = 1, "
        "which for r_c = 2.5 sigma the paper places in the two-phase regime: the "
        "melt is under tension there until the barostat has compressed it (to "
        "about 0.89 within a few tau in our short runs, at P = 0 and 0.02).",
        "times": "none has a default. Grest equilibrated for 1e4 tau at T = 1 "
        "with the attraction on and cooled at 1e-7 (and 1e-6) eps/(k_B tau).",
        "box": f"every edge must stay above {2 * (CUTOFF + SKIN):g} sigma (twice "
        "the cutoff plus the neighbour skin): about 210 beads at rho = 1.05.",
        "ours": "not the paper's: " + "; ".join(RUN_CHOICES) + ". Also ours: "
        "bonded neighbours keep FENE's own WCA, and the neighbour settings "
        '(forcefield.in). Each replica\'s seeds.json lists them under "model".',
    }
    lines = ["notes for Grest's model (polyequil.melts.models.grest.model):"]
    for name, text in notes.items():
        indent = " " * 14
        body = textwrap.fill(text, 78, initial_indent=indent, subsequent_indent=indent)
        lines.append(f"  {name:<12}{body[14:]}")
    return "\n".join(lines) + "\n"


# ============================================================
# JOIN WITH THE SHARED DRIVER (polyequil.melts)
# ============================================================

HELP_NOTES = _help_notes()  # what polyequil-grest --help adds to the driver's

MODEL = Model(
    name=NAME,
    directory=DIRECTORY,
    files=FILES,
    citation=CITATION,
    check_kappa=check_kappa,
    write_files=write_files,
    notes=HELP_NOTES,
)


def main(argv: Sequence[str] | None = None) -> None:
    """Build and run Grest melts: the command polyequil-grest.

    The shared driver with this module's MODEL
    (polyequil.melts.driver.main, whose docstring describes the options,
    the run sets and the files). --help shows the driver's description and
    then HELP_NOTES, what is particular to Grest's model.

    Parameters
    ----------
    argv : Sequence[str], optional
        Command-line arguments (default: sys.argv[1:]).

    Raises
    ------
    SystemExit
        As polyequil.melts.driver.main: status 0 after --help, 2 for a
        usage error, 1 if a set could not be completed, 128 + signal if
        interrupted.

    Examples
    --------
    The command line `polyequil-grest --history isothermal --temperature 0.6
    --pressure 0.02 --switch-time 10000 --hold-time 10000` is
    ``main(["--history", "isothermal", ...])`` with this model:

    >>> MODEL.name, MODEL.hashed_files()
    ('grest', ('forcefield.in', 'model.py'))
    """
    driver.main(MODEL, argv)
