"""
Grest's attractive Kremer-Grest melts.

The standard Kremer-Grest model with the Lennard-Jones cutoff moved from
2^(1/6) sigma to 2.5 sigma, truncated and shifted (G. S. Grest, J. Chem. Phys.
145, 141101, 2016). forcefield.in sets the interactions in LAMMPS;
polyequil.melts.models.grest.model holds the constants, the published
reference values, the hooks of the shared driver of the attractive models and
the join with it: MODEL and main, the command polyequil-grest (also
`python -m polyequil.melts.models.grest`), which are importable from here.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- local -----
from polyequil.melts.models.grest.model import HELP_NOTES, MODEL, main

# ============================================================
# PUBLIC API
# ============================================================

__all__ = ["HELP_NOTES", "MODEL", "main"]
