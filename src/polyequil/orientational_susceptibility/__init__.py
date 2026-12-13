"""
Orientational susceptibility of a bead-spring melt, measured as a response.

`polyequil-chi` (polyequil.orientational_susceptibility.driver) continues
finished replicas of any model of polyequil.melts, at the temperature of
their production, in a weak aligning field of several strengths and both
signs (response.in, field.in), and estimate turns the mean segment order into
chi with an error bar from the independent replicas: the response side of
the orientational index (``docs/design.md`` section 3, items 7 and 8). The
field itself is in field.py (Python, run inside LAMMPS) and in
fix_orient_field/ (the same field as a C++ LAMMPS plugin, whose per-segment
kernel native.py calls through ctypes).
chain_length extrapolates chi(N) from run sets of several chain lengths
(command polyequil-chi-extrapolate; a prototype), for the entangled melts
that cannot be measured by response.

Andrea Aude
12/2026
"""
