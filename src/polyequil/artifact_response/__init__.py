"""
Branched artifact runs of WP8 and their analysis.

Each parent frame of a finished production is branched once per artifact
level (``polyequil.artifacts``) and twice at lambda = 0, relaxed, and
produced again (``driver``); the analysis scores every level against the
first lambda = 0 branch by paired per-parent differences (``analysis``).

Andrea Aude
12/2026
"""
