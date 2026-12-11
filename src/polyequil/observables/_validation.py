"""
Argument checks shared by the observables.

Andrea Aude
11/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- third party -----
import numpy as np

# ----- local -----
from polyequil.errors import ValidationError

# ============================================================
# PUBLIC API
# ============================================================


def check_threads(threads: int) -> None:
    """Reject a non-positive thread count."""
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValidationError(f"threads must be a positive int, got {threads!r}")


def check_bin_count(n_bins: int, name: str = "n_bins") -> None:
    """Reject a bin count that is not a positive int (a bool included)."""
    if isinstance(n_bins, (bool, np.bool_)) or not isinstance(
        n_bins, (int, np.integer)
    ):
        raise ValidationError(f"{name} must be an int, got {n_bins!r}")
    if n_bins < 1:
        raise ValidationError(f"{name} must be >= 1, got {n_bins}")
