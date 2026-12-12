"""
Power analysis of a run set: dense continuations and what they imply.

`polyequil-power-analysis` (polyequil.power_analysis.driver) continues every
finished production of a run set of any model of polyequil.melts from its
final.restart, with the production's force field, thermostat and timestep and
a new Langevin seed (power_analysis.in), and stores closely spaced frames
without velocities. `polyequil-decorrelation`
(polyequil.power_analysis.analysis) measures the integrated autocorrelation
time of each diagnostic on them, and estimate turns those times into the
window length and number of replicas needed to detect a given effect at z
standard errors (``docs/design.md`` section 6, WP9).

Andrea Aude
12/2026
"""
