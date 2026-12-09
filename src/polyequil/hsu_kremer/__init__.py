"""
The attractive bead-spring model of Hsu and Kremer for LAMMPS.

Kremer-Grest chains with a short-range attractive well added to WCA between
non-bonded beads and a bending potential that keeps chain conformations
nearly independent of temperature (H.-P. Hsu and K. Kremer, J. Chem. Phys.
150, 091101, 2019). `potentials` holds the potentials, their LAMMPS tables
and the hooks of the shared driver; forcefield.in switches a LAMMPS session
to the model.

Andrea Aude
12/2026
"""
