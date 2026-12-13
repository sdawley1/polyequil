"""
Isothermal compressibility of a bead-spring melt, measured as a response.

`polyequil-kappa-t` (polyequil.isothermal_compressibility.driver) branches
short NVT runs at a few densities off frames of finished replicas of any
model of polyequil.melts (response.in), and estimate turns their pressures
into kappa_T with an error bar from the independent replicas: the response
side of the density index
(``docs/design.md`` section 3, item 3). The same runs give a glassy kappa_T
over an early window and test for a relaxation between it and the late
one (estimate.kappa_T_windows); optional constant-pressure runs (npt.in)
give the volume-fluctuation value, a cross-check only (fluctuation). Both
are prototypes with [PILOT] defaults.

Andrea Aude
12/2026
"""
