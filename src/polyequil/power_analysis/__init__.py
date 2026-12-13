"""
Power analysis of a run set: dense continuations and what they imply.

`polyequil-power-analysis` (polyequil.power_analysis.driver) continues every
finished production of a run set of any model of polyequil.melts from its
final.restart, with the production's force field, thermostat and timestep and
a new Langevin seed (power_analysis.in), and stores closely spaced frames
without velocities. `polyequil-power-analyse`
(polyequil.power_analysis.analysis) measures the decorrelation time of each
diagnostic on them and the effect the paired artifact test of M parents
detects in a window (estimate); the chain-scale diagnostics, which a short
continuation cannot resolve, it can measure on the parent productions
instead (parents).

Andrea Aude
12/2026
"""
