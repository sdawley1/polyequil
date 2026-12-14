"""
The contract between the branched runs of WP8 and their analysis.

polyequil-artifacts (``driver``) writes the manifest artifacts.json and the
analysis (``analysis``) reads it. Both take from here, defined once: the
manifest's file name and schema, the artifact operators, the roles of the
branches, the branch names (``<operator>+<lambda>`` to DECIMALS decimals)
and the integer key of an amplitude that the seeds are drawn from.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math

# ----- local -----
from polyequil._validation import is_real
from polyequil.errors import ValidationError

# ============================================================
# CONSTANTS
# ============================================================

MANIFEST = "artifacts.json"  # in the output directory
MANIFEST_SCHEMA = 1  # of MANIFEST
DECIMALS = 4  # an amplitude is exact at this many decimals (its branch name)
NONE = "none"  # the operator of a lambda = 0 branch
OPERATORS: tuple[str, ...] = ("align", "stiffen")  # of polyequil.artifacts
# The roles of the branches: zero0 is the reference every level is paired
# against, zero1 the false-positive control (conventions.ARTIFACT_CONTROL).
REFERENCE, CONTROL, LEVEL = "reference", "control", "level"
ROLES: tuple[str, ...] = (REFERENCE, CONTROL, LEVEL)
ZERO_BRANCHES: tuple[str, ...] = ("zero0", "zero1")  # reference, control

# ============================================================
# PUBLIC API
# ============================================================


def branch_name(operator: str, amplitude: float) -> str:
    """Return the directory name of a level's branch, ``<operator>+<lambda>``.

    Parameters
    ----------
    operator : str
        One of OPERATORS.
    amplitude : float
        lambda of the level: positive, finite and exact at DECIMALS decimals.

    Returns
    -------
    str
        e.g. ``"align+0.0250"``.

    Raises
    ------
    ValidationError
        If the operator is not one of OPERATORS or the amplitude is not a
        level.

    Examples
    --------
    >>> branch_name("align", 0.025), branch_name("stiffen", 0.4)
    ('align+0.0250', 'stiffen+0.4000')
    """
    if operator not in OPERATORS:
        raise ValidationError(
            f"unknown operator {operator!r}; known: {', '.join(OPERATORS)}"
        )
    try:
        exact = is_real(amplitude, numpy=False) and (
            float(f"{amplitude:.{DECIMALS}f}") == amplitude
        )
    except OverflowError:  # an int beyond the float range (D-370)
        exact = False
    if not (exact and math.isfinite(amplitude) and amplitude > 0.0):
        raise ValidationError(
            f"{operator}: a level must be positive and exact at {DECIMALS} "
            f"decimals, got {amplitude!r}"
        )
    return f"{operator}{amplitude:+.{DECIMALS}f}"


def amplitude_key(amplitude: float) -> int:
    """Return the amplitude in units of 10^-DECIMALS: its part of a seed key.

    Parameters
    ----------
    amplitude : float
        lambda of a branch, finite and at least 0.

    Returns
    -------
    int
        ``round(10**DECIMALS * amplitude)``.

    Raises
    ------
    ValidationError
        If the amplitude is negative or not finite.

    Examples
    --------
    >>> amplitude_key(0.0), amplitude_key(0.025)
    (0, 250)
    """
    try:
        number = float(amplitude) if is_real(amplitude, numpy=False) else math.nan
    except OverflowError:  # an int beyond the float range is not finite (D-370)
        number = math.inf
    if not 0.0 <= number < math.inf:
        raise ValidationError(
            f"an amplitude must be finite and at least 0, got {amplitude!r}"
        )
    return round(number * 10.0**DECIMALS)
