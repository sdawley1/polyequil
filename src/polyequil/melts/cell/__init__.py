"""
The steps that build a melt before LAMMPS runs.

build_melt places the chains, prepack and affine optionally rework the cell,
and make_protocol writes the tables and numbers of a preparation protocol.
The drivers of polyequil.melts run them as child processes; the protocols'
LAMMPS files are in ../protocols.

Andrea Aude
12/2026
"""
