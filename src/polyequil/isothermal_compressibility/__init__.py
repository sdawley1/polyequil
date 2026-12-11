"""
Isothermal compressibility of a bead-spring melt, measured as a response.

`polyequil-kappa-t` (polyequil.isothermal_compressibility.driver) branches
short NVT runs at a few densities off frames of finished replicas of any
model of polyequil.melts (response.in), and estimate turns their pressures
into kappa_T with an error bar from the independent replicas: the response
side of the density index
(``docs/design.md`` section 3, item 3).

Andrea Aude
12/2026
"""
