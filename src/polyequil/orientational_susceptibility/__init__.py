"""
Orientational susceptibility of a Kremer-Grest melt, measured as a response.

`polyequil-chi` (polyequil.orientational_susceptibility.driver) continues
finished replicas in a weak aligning field of several strengths and both
signs (response.in, field.in), and estimate turns the mean segment order into
chi with an error bar from the independent replicas: the response side of
the orientational index (``docs/design.md`` section 3, items 7 and 8). The
field itself is in field.py (Python, run inside LAMMPS) and in
fix_orient_field/ (the same field as a C++ LAMMPS plugin).

Andrea Aude
12/2026
"""
