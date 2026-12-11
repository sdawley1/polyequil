"""
The number density of one frame, as a scalar or as a profile along an axis.

The scalar is the bead count over the box volume; the profile counts the
wrapped positions in equal slabs normal to one box axis
(``conventions.DENSITY``), so it shows an inhomogeneity (a void, a layer)
that the scalar averages away. The mean of the profile is the scalar.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- third party -----
import numpy as np

# ----- local -----
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import DENSITY, UNIT_SYSTEMS
from polyequil.errors import ValidationError
from polyequil.observables._validation import check_bin_count, check_threads
from polyequil.results import ObservableResult, SeparableAxes

# ============================================================
# PUBLIC API
# ============================================================


def density(
    configuration: ChainConfiguration,
    *,
    axis: int | None = None,
    n_bins: int | None = None,
    threads: int = 1,
) -> ObservableResult:
    """Return the number density of one frame, or its profile along one axis.

    Parameters
    ----------
    configuration : ChainConfiguration
        One frame; for a profile its positions are wrapped into the box.
    axis : int or None, optional
        None (default) for the scalar density; 0, 1 or 2 for a profile
        along x, y or z.
    n_bins : int or None, optional
        Number of equal slabs of a profile; given exactly when ``axis`` is.
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

    Returns
    -------
    ObservableResult
        Beads per volume, in the frame's length unit^-3
        (``conventions.DENSITY``): a scalar, or values (n_bins,) on axis
        ``x``, ``y`` or ``z`` (slab centres, with edges) and
        ``auxiliary["counts"]``, the beads in each slab.

    Raises
    ------
    ValidationError
        If ``threads`` or ``n_bins`` is not a positive int, ``axis`` is not
        None or an int in {0, 1, 2}, or only one of ``axis`` and ``n_bins``
        is given.

    Examples
    --------
    Three beads in a 2 x 2 x 2 box, two of them in its lower half along x:

    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.observables import density
    >>> from polyequil.topology import linear_chains
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 2.0))
    >>> positions = np.array([[0.5, 1, 1], [0.9, 1, 1], [1.5, 1, 1]])
    >>> images = np.zeros((3, 3), dtype=np.int32)
    >>> config = ChainConfiguration(box, positions, images, linear_chains([3]), 0, 0.0)
    >>> float(density(config).values)
    0.375
    >>> profile = density(config, axis=0, n_bins=2)
    >>> profile.values.tolist(), profile.auxiliary["counts"].tolist()
    ([0.5, 0.25], [2, 1])
    """
    check_threads(threads)
    box = configuration.box
    convention = {
        "quantity": "number density",
        "units": f"{UNIT_SYSTEMS[configuration.units][0]}^-3",
        "definition": DENSITY,
    }
    if axis is None and n_bins is None:
        return ObservableResult(
            values=np.asarray(configuration.topology.n_beads / box.volume),
            convention=convention,
        )
    if axis is None:
        raise ValidationError(f"n_bins = {n_bins!r} was given without an axis")
    if (
        isinstance(axis, (bool, np.bool_))
        or not isinstance(axis, (int, np.integer))
        or axis not in (0, 1, 2)
    ):
        raise ValidationError(f"axis must be None, 0, 1 or 2, got {axis!r}")
    if n_bins is None:
        raise ValidationError("a profile along an axis needs n_bins")
    check_bin_count(n_bins)
    lo, length = float(box.lo[axis]), float(box.lengths[axis])
    edges = np.linspace(lo, lo + length, int(n_bins) + 1)
    # Bin by the fraction of the box, not by the edges: a wrapped coordinate
    # just below lo + L can round to it, and must stay in the last slab.
    fraction = (box.wrap(configuration.positions)[:, axis] - lo) / length
    slab = np.minimum((fraction * n_bins).astype(np.int64), int(n_bins) - 1)
    counts = np.bincount(slab, minlength=int(n_bins))
    assert counts.sum() == configuration.topology.n_beads, "every bead in a slab"
    return ObservableResult(
        values=counts * (n_bins / box.volume),
        coordinates=SeparableAxes(
            (("xyz"[axis], 0.5 * (edges[:-1] + edges[1:])),),
            edges=(("xyz"[axis], edges),),
        ),
        convention=convention,
        auxiliary={"counts": counts},
    )
