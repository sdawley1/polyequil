"""
The attractive bead-spring model of Hsu and Kremer for LAMMPS.

Kremer-Grest chains with a short-range attractive well added to WCA between
non-bonded beads and a bending potential which, the authors report, gives the
chain conformations of the Kremer-Grest melt at T = 1 and keeps them nearly
independent of temperature (H.-P. Hsu and K. Kremer, J. Chem. Phys. 150,
091101, 2019). `potentials` holds the potentials, their LAMMPS tables
and the hooks of the shared driver; forcefield.in switches a LAMMPS session
to the model; `MODEL` is the model as the shared driver
(polyequil.melts.driver) sees it, and `main` is the command
polyequil-hsu-kremer, that driver run with `MODEL`.

The command builds an ensemble of melts and runs it: each replica is prepared
as polyequil-kg prepares it (the same options and protocols: FENE + WCA,
T = 1, rho = 0.85), then the model's interactions are switched on at constant
pressure and T = 1, a thermal history takes the melt to the target
temperature, and NVT production follows in the box all replicas of the set
share. ``polyequil-hsu-kremer --help`` (or ``python -m polyequil.melts.models.hsu_kremer
--help``) describes every option, the files and how a run is continued, and
shows `NOTES`, the text of this module that says what is particular to this
model: the stiffnesses, the transient at the switch-on and the shortest
--switch-time we recommend, what our own short runs found for the chain
conformations, and which settings are the papers' and which are ours.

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
paper: from T = 1 down in steps of 0.05, 60000 tau at each temperature. Steps
of 0.025 every 30000 tau, the same mean rate, 8.3e-7 per tau, are the
schedule of Singh, Hsu and Kremer, Macromolecules 53, 7312 (2020), and of the
2023 paper (J. Chem. Phys. 159, 071104); the 2020 paper in J. Chem. Phys.
(153, 144902) restates the model and has no cooling schedule. The cooling
example takes that rate as a continuous ramp. The papers found T_g near 0.64
(N = 50) and 0.67 (long chains) with it.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from collections.abc import Sequence

# ----- local -----
from polyequil.melts import driver
from polyequil.melts.model import Model
from polyequil.melts.models.hsu_kremer import potentials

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
  k_theta = --kappa (theta between successive bonds, as the papers write it;
  it is the same potential as LAMMPS's cosine style and polyequil-kg's
  k_theta (1 + cos theta), where theta is the angle at the middle bead). At
  the switch-on the Hsu-Kremer bending potential -a_theta sin^2(b_theta
  theta) replaces it. The papers report that the b_theta of each k_theta
  reproduces the conformations of that Kremer-Grest melt at T = 1.
The switch-on is a strong transient for this model, because the bending
  potential changes under the chains. Our observation (5000 beads, N = 50,
  k_theta = 1.5): the temperature rose to 1.36 within 0.4 tau, the bending
  energy fell from -2.66 to -3.72 per bead, the pressure peaked near 1.8,
  and the density dipped to 0.807 at 4 tau before returning to 0.845 by
  20 tau and 0.851 after. Give --switch-time at least 50 tau, so that
  nothing of it is left when the history starts; longer costs little.
The conformations are the papers' claim, not yet ours. In short checks (one
  5000-bead melt, 150 to 300 tau after the switch-on) the chains came out
  slightly smaller than in the Kremer-Grest melt they started from: <cos
  theta> = 0.460 against 0.490 (the paper: 0.4846), and <R^2(s)>/s lower by
  2 to 5 percent at s = 3 to 5. No error was found in the potentials
  (energies, forces and the P = 0 density agree with the papers). Validate
  the conformations at pilot scale before relying on them.
The papers': the potentials and their parameters (alpha = 0.5145, a_theta =
  4.5, b_theta = 1.32, 1.40, 1.50, 1.70 for k_theta = 0.5, 1.0, 1.5, 2.0),
  chosen so that P = 0 at rho = 0.85 and T = 1; cooling in steps from T = 1
  (0.05 every 60000 tau in the 2019 paper; 0.025 every 30000 tau in Singh,
  Hsu and Kremer, Macromolecules 53, 7312, 2020, and in the 2023 paper).
Ours (the papers state none of them for this model): the timestep (0.005,
  --timestep, for the switch-on, the stages and the productions; our NVE
  check of the tables found 0.01 no worse than for Kremer-Grest, where it is
  the standard value), the Langevin damping time 2.0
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
        As polyequil.melts.driver.main: status 2 for a usage error (an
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
