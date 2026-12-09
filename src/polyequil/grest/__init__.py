"""
Grest's attractive Kremer-Grest melts.

The standard Kremer-Grest model with the Lennard-Jones cutoff moved from
2^(1/6) sigma to 2.5 sigma, truncated and shifted (G. S. Grest, J. Chem. Phys.
145, 141101, 2016). forcefield.in sets the interactions in LAMMPS;
polyequil.grest.model holds the constants, the published reference values and
the hooks of the shared driver of the attractive models.

Andrea Aude
12/2026
"""
