"""
Building and running ensembles of bead-spring melts with LAMMPS.

`polyequil-kg` (_kg_driver) builds Kremer-Grest melts with the modules of
cell/ and equilibrates them with one of the protocols in protocols/. The
attractive models (models/, each a folder with a forcefield.in and a `Model`
describing it) differ in their interactions only: their driver (driver)
prepares an ensemble of Kremer-Grest melts the same way, switches the model's
interactions on and takes every replica through a thermal history (history) to
NVT production at the set-wide mean volume (volume), with the LAMMPS files of
stages/. What these commands and the response protocols share is in
polyequil._run.

Andrea Aude
12/2026
"""
