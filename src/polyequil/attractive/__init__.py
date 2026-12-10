"""
What the attractive bead-spring models share.

The models (each in its own folder next to this one) differ in their
interactions only: a folder with a forcefield.in and a `Model` (model)
describing it. Everything else is here: the driver that prepares an ensemble
of Kremer-Grest melts with polyequil.kg, switches the model's interactions on
and takes every replica through a thermal history (history) to NVT production
at the set-wide mean volume (volume), and the LAMMPS files of those stages.

Andrea Aude
12/2026
"""
