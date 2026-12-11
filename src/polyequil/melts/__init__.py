"""
Building and running ensembles of bead-spring melts with LAMMPS.

One driver (driver) runs every model (models/, each a folder with a
forcefield.in and a `Model`, model, describing it). It builds an ensemble of
Kremer-Grest melts with the modules of cell/ and equilibrates them with one
of the protocols in protocols/. For the Kremer-Grest model (`polyequil-kg`)
NVT production follows. The attractive models (`polyequil-grest`,
`polyequil-hsu-kremer`) differ in their interactions only: after the same
preparation the driver switches the model's interactions on and takes every
replica through a thermal history (history) to NVT production at the
set-wide mean volume (volume). The LAMMPS files of the production, the
switch-on and the stages are in stages/. runset reads a finished set back
(its productions, with the model, temperature and timestep of each) for the
commands that measure a response on it. polyequil._run holds what these
commands and the response protocols share.

Andrea Aude
12/2026
"""
