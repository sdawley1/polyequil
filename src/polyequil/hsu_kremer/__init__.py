"""
The attractive bead-spring model of Hsu and Kremer for LAMMPS.

Kremer-Grest chains with a short-range attractive well added to WCA between
non-bonded beads and a bending potential that keeps chain conformations
nearly independent of temperature (H.-P. Hsu and K. Kremer, J. Chem. Phys.
150, 091101, 2019). `potentials` holds the potentials, their LAMMPS tables
and the hooks of the shared driver; forcefield.in switches a LAMMPS session
to the model; `MODEL` is the model as the shared driver
(polyequil.attractive.driver) sees it, and `main` is the command
polyequil-hsu-kremer, that driver run with `MODEL`.

The command builds an ensemble of melts and runs it: each replica is prepared
as polyequil-kg prepares it (the same options and protocols: FENE + WCA,
T = 1, rho = 0.85), then the model's interactions are switched on at constant
pressure and T = 1, a thermal history takes the melt to the target
temperature, and NVT production follows in the box all replicas of the set
share. ``polyequil-hsu-kremer --help`` describes every option, the files and
how a run is continued, and shows `NOTES`, the text of this module that says
what is particular to this model.

One example per thermal history (--history). The numbers are starting points,
not validated settings: no time here has been checked for equilibration, and
the defaults of the system (4 replicas of at least 50000 beads, N = 50,
--kappa 0.0 1.5, 2000000 production steps) apply where nothing is given::

    polyequil-hsu-kremer --kappa 1.5 --history isothermal --temperature 0.8
        --switch-time 500 --hold-time 5000
    polyequil-hsu-kremer --kappa 1.5 --history quench --temperature 0.5
        --switch-time 500 --hold-time 5000
    polyequil-hsu-kremer --kappa 1.5 --history cooling --temperature 0.5
        --cooling-rate 8.3e-7 --switch-time 500 --hold-time 5000
    polyequil-hsu-kremer --kappa 1.5 --history stepwise --temperature 0.5
        --temperature-step 0.05 --step-time 60000 --switch-time 500

(each command is one line). The stepwise example is the schedule of the 2019
paper: from T = 1 down in steps of 0.05, 60000 tau at each temperature; the
2020 and 2023 papers use steps of 0.025 every 30000 tau, the same mean rate,
8.3e-7 per tau, which the cooling example takes as a continuous ramp. The
papers found T_g near 0.64 (N = 50) and 0.67 (long chains) with it.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from collections.abc import Sequence

# ----- local -----
from polyequil.attractive import driver
from polyequil.attractive.model import Model
from polyequil.hsu_kremer import potentials

# ============================================================
# CONSTANTS
# ============================================================

__all__ = ["MODEL", "NOTES", "main"]

# What a user of the command must know about this model: MODEL.notes, which
# the shared driver shows in --help.
NOTES = """\
polyequil-hsu-kremer: the attractive bead-spring model of Hsu and Kremer
(J. Chem. Phys. 150, 091101, 2019), written from the papers only.

Stiffness (--kappa): 0, 0.5, 1.0, 1.5 or 2.0, nothing else; any other value
  is refused before anything is built. 0.5 to 2.0 are the published parameter
  sets. 0 is our choice, not a published one: it runs with no bending
  potential (WCA and the well on flexible chains) and says so in a warning.
  The default, --kappa 0.0 1.5, is accepted and makes two run sets, one of
  them the k_theta = 0 one: give --kappa to choose.
What --kappa means in the two parts of a run: the melt is prepared as a
  Kremer-Grest melt with the ordinary bending energy k_theta (1 - cos theta),
  k_theta = --kappa. At the switch-on the Hsu-Kremer bending potential
  -a_theta sin^2(b_theta theta) replaces it, with the b_theta the papers
  fitted so that the chains keep the conformations of that k_theta at T = 1.
The papers': the potentials and their parameters (alpha = 0.5145, a_theta =
  4.5, b_theta = 1.32, 1.40, 1.50, 1.70 for k_theta = 0.5, 1.0, 1.5, 2.0),
  chosen so that P = 0 at rho = 0.85 and T = 1; cooling in steps (0.05 every
  60000 tau in 2019, 0.025 every 30000 tau in 2020 and 2023) from T = 1.
Ours (the papers state none of them for this model): the timesteps (0.005 at
  constant pressure, 0.01 in NVT production), the Langevin damping time 2.0
  (friction 0.5), the barostat and its damping time, every duration
  (--switch-time, --hold-time, --step-time, --cooling-rate have no default),
  NVT production in the set's mean volume, the tabulation of the potentials
  for LAMMPS, the constants of the pair energy, k_theta = 0. Each replica's
  seeds.json lists the model's choices under "model".
LAMMPS needs pair_style table and angle_style table (package MOLECULE) besides
  what the chosen preparation protocol needs.
"""

MODEL = Model(
    name=potentials.MODEL_NAME,
    directory=potentials.DIRECTORY,
    files=potentials.FILES,
    citation=potentials.CITATION,
    check_kappa=potentials.check_kappa,
    write_files=potentials.write_files,
    notes=NOTES,
)

# ============================================================
# PUBLIC API
# ============================================================


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command polyequil-hsu-kremer: the shared driver with `MODEL`.

    Parameters
    ----------
    argv : Sequence[str], optional
        Command-line arguments (default: sys.argv[1:]); --help describes
        them and shows `NOTES`.

    Raises
    ------
    SystemExit
        As polyequil.attractive.driver.main: status 2 for a usage error (an
        unsupported stiffness among them), 1 for a set that could not be
        completed or was made with other options, 128 + signal if
        interrupted; 0 after --help.

    Examples
    --------
    An unsupported stiffness is refused before anything is built:

    >>> import contextlib, io
    >>> arguments = ["--kappa", "0.7", "--history", "isothermal"]
    >>> arguments += ["--temperature", "0.8", "--switch-time", "5", "--hold-time", "5"]
    >>> with contextlib.redirect_stderr(io.StringIO()) as stderr:
    ...     try:
    ...         main(arguments)
    ...     except SystemExit as stop:
    ...         print(stop.code)
    2
    >>> "allowed values: 0, 0.5, 1.0, 1.5, 2.0" in stderr.getvalue()
    True
    """
    driver.main(MODEL, argv)
