"""
The Kremer-Grest model: bead-spring chains with purely repulsive interactions.

FENE bonds, the Lennard-Jones potential cut at its minimum, 2^(1/6) sigma,
and shifted (WCA), and a cosine bending potential k_theta (1 + cos theta) for
semiflexible chains (K. Kremer and G. S. Grest, J. Chem. Phys. 92, 5057,
1990). forcefield.in sets the interactions in LAMMPS; it is the one place in
polyequil.melts where they are written, and every preparation protocol
includes it, because the melts of every model are prepared as Kremer-Grest
melts. `MODEL` is the model as the shared driver (polyequil.melts.driver)
sees it: no switch-on and no thermal history, so NVT production at T = 1
follows the preparation at once, in the box the cell was built with, and the
run sets are named by their preparation alone. `main` is the command
polyequil-kg (also ``python -m polyequil.melts.models.kg``), that driver run
with `MODEL`; ``polyequil-kg --help`` describes every option.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# ----- local -----
from polyequil.melts import driver
from polyequil.melts.model import Model

# ============================================================
# CONSTANTS
# ============================================================

__all__ = ["CITATION", "MODEL", "main"]

CITATION = "K. Kremer and G. S. Grest, J. Chem. Phys. 92, 5057 (1990)"

# ============================================================
# PRIVATE HELPERS
# ============================================================


def _check_kappa(kappa: float) -> None:
    """Accept every bending stiffness: the command line admits finite ones only."""


def _write_files(
    tables_dir: Path, kappa: float
) -> tuple[dict[str, object], dict[str, Any]]:
    """Write nothing: forcefield.in takes the bending stiffness alone."""
    return {}, {}


# ============================================================
# PUBLIC API
# ============================================================

MODEL = Model(
    name="kg",
    directory=Path(__file__).resolve().parent,
    files=(),
    citation=CITATION,
    check_kappa=_check_kappa,
    write_files=_write_files,
    switch_on=False,
    set_prefix="",
)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command polyequil-kg: the shared driver with `MODEL`.

    Parameters
    ----------
    argv : Sequence[str], optional
        Command-line arguments (default: sys.argv[1:]); --help describes
        them.

    Raises
    ------
    SystemExit
        As polyequil.melts.driver.main: status 2 for a usage error, 1 for a
        replica that could not be completed or a set made with other
        options, 128 + signal if interrupted; 0 after --help.

    Examples
    --------
    A bad option is refused before anything is built:

    >>> import contextlib, io
    >>> with contextlib.redirect_stderr(io.StringIO()) as stderr:
    ...     try:
    ...         main(["--n-beads", "2"])
    ...     except SystemExit as stop:
    ...         print(stop.code)
    2
    >>> "--n-beads must be at least 3" in stderr.getvalue()
    True
    """
    driver.main(MODEL, argv)
