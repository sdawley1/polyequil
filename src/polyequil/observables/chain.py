"""
Single-chain observables of one frame.

Sam Dawley
10/2026

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from collections.abc import Sequence

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import (
    BOND_ANGLE_DISTRIBUTION,
    BOND_ANGLES,
    MSID_AVERAGE,
    UNIT_SYSTEMS,
)
from polyequil.errors import ValidationError
from polyequil.observables._validation import check_bin_count, check_threads
from polyequil.results import ObservableResult, SeparableAxes

# ============================================================
# CONSTANTS
# ============================================================

# The convention "quantity" of radius_of_gyration, which readers check.
RADIUS_OF_GYRATION_QUANTITY: str = "mean squared radius of gyration"

# ============================================================
# PUBLIC API
# ============================================================


def radius_of_gyration(
    configuration: ChainConfiguration, *, threads: int = 1
) -> ObservableResult:
    """Return the chain-averaged squared radius of gyration, in length^2.

    Parameters
    ----------
    configuration : ChainConfiguration
        One frame; chains are unwrapped with the stored image flags.
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

    Returns
    -------
    ObservableResult
        Scalar ``<R_g^2>``, averaged with equal weight over chains.

    Raises
    ------
    ValidationError
        If ``threads`` is not a positive int.

    Examples
    --------
    A straight three-bead rod with unit bonds has ``R_g^2 = 2/3``; the second
    chain here crosses the periodic boundary and is unwrapped first:

    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.observables.chain import radius_of_gyration
    >>> from polyequil.topology import linear_chains
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    >>> rod = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    >>> wrapped = rod + [9.0, 5.0, 5.0] - [[0, 0, 0], [10, 0, 0], [10, 0, 0]]
    >>> positions = np.vstack([rod + 5.0, wrapped])
    >>> images = np.zeros((6, 3), dtype=np.int32)
    >>> images[4:, 0] = 1
    >>> topology = linear_chains([3, 3])
    >>> config = ChainConfiguration(box, positions, images, topology, 0, 0.0)
    >>> round(float(radius_of_gyration(config).values), 12)
    0.666666666667
    """
    check_threads(threads)
    topology = configuration.topology
    rg2 = per_chain_rg2(configuration.unwrapped(), topology.chain_id)
    return ObservableResult(
        values=np.asarray(rg2.mean()),
        convention={
            "quantity": RADIUS_OF_GYRATION_QUANTITY,
            "units": f"{UNIT_SYSTEMS[configuration.units][0]}^2",
        },
    )


def msid(
    configuration: ChainConfiguration,
    *,
    separations: Sequence[int],
    threads: int = 1,
) -> ObservableResult:
    """Return the mean-squared internal distance <R^2(n)> at each bond separation.

    Parameters
    ----------
    configuration : ChainConfiguration
        One frame; chains are unwrapped with the stored image flags.
    separations : Sequence[int]
        Distinct bond separations n, each in [1, N_min - 1] where N_min is the
        shortest chain length. The output follows their order.
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

    Returns
    -------
    ObservableResult
        Values (len(separations),) of <R^2(n)> in the frame's length unit
        squared on axis ``n``, averaged with equal weight over every same-chain
        pair (i, i + n) (``conventions.MSID_AVERAGE``);
        ``auxiliary["pair_counts"]`` holds the number of pairs at each n.

    Raises
    ------
    ValidationError
        If ``threads`` is not a positive int, or ``separations`` is not a
        non-empty sequence of distinct ints in [1, N_min - 1].

    Examples
    --------
    A straight three-bead rod with unit bonds that crosses the periodic
    boundary; it is unwrapped first:

    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.observables import msid
    >>> from polyequil.topology import linear_chains
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    >>> positions = np.array([[9.0, 5, 5], [0.0, 5, 5], [1.0, 5, 5]])
    >>> images = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=np.int32)
    >>> config = ChainConfiguration(box, positions, images, linear_chains([3]), 0, 0.0)
    >>> result = msid(config, separations=[1, 2])
    >>> result.values.tolist()
    [1.0, 4.0]
    >>> result.auxiliary["pair_counts"].tolist()
    [2, 1]
    """
    check_threads(threads)
    topology = configuration.topology
    ns = _checked_separations(separations, int(np.min(topology.chain_lengths)))
    x = configuration.unwrapped()
    assert x.shape == (topology.n_beads, 3), "one unwrapped position per bead"
    values = np.empty(len(ns), dtype=np.float64)
    counts = np.empty(len(ns), dtype=np.int64)
    for k, n in enumerate(ns):
        # Chains are contiguous, so slicing the flat array pairs every bead with
        # the one n later; masking drops pairs that span two chains. This avoids
        # building index arrays and gathering positions for every n.
        same = _same_chain(topology.chain_id, n)
        step = x[n:] - x[:-n]
        counts[k] = np.count_nonzero(same)
        values[k] = np.mean(np.einsum("ij,ij->i", step, step)[same])
    assert np.all(counts > 0), "every validated separation has pairs"
    return ObservableResult(
        values=values,
        coordinates=SeparableAxes((("n", np.array(ns, dtype=np.float64)),)),
        convention={
            "quantity": "mean-squared internal distance",
            "units": f"{UNIT_SYSTEMS[configuration.units][0]}^2",
            "average": MSID_AVERAGE,
        },
        auxiliary={"pair_counts": counts},
    )


def bond_angle_distribution(
    configuration: ChainConfiguration,
    *,
    n_bins: int,
    angle: str = "bond",
    variable: str = "cos",
    threads: int = 1,
) -> ObservableResult:
    """Return the distribution of the bond angles of the topology in one frame.

    Parameters
    ----------
    configuration : ChainConfiguration
        One frame; chains are unwrapped with the stored image flags, and
        every angle (i, j, k) of its topology is counted once.
    n_bins : int
        Number of equal bins of cos on [-1, 1] or of the angle on [0, pi].
    angle : {"bond", "vertex"}
        ``"bond"`` (default): the angle between consecutive bond vectors, 0
        for a straight chain, as in C_inf = (1 + <cos>) / (1 - <cos>).
        ``"vertex"``: the angle at the middle bead, pi for a straight chain,
        as LAMMPS measures it (``conventions.BOND_ANGLES``).
    variable : {"cos", "angle"}
        Bin the cosine (default; dimensionless) or the angle (radians).
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

    Returns
    -------
    ObservableResult
        A probability density, values (n_bins,), integrating to 1
        (``conventions.BOND_ANGLE_DISTRIBUTION``), on axis ``cos_theta`` or
        ``theta`` (bin centres, with edges); ``auxiliary`` holds ``counts``
        per bin, ``n_angles`` and ``mean_cos``, the mean cosine of the
        chosen angle from the unbinned values.

    Raises
    ------
    ValidationError
        If ``threads`` or ``n_bins`` is not a positive int, ``angle`` or
        ``variable`` is not one of its values, the topology has no angles,
        or a bond of an angle has zero length (its cosine is undefined; the
        message names the angle).

    Examples
    --------
    A straight four-bead rod: both bond angles have cosine 1, so their
    vertex angles are pi:

    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.observables import bond_angle_distribution
    >>> from polyequil.topology import linear_chains
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    >>> positions = np.array([[1.0, 5, 5], [2, 5, 5], [3, 5, 5], [4, 5, 5]])
    >>> images = np.zeros((4, 3), dtype=np.int32)
    >>> config = ChainConfiguration(box, positions, images, linear_chains([4]), 0, 0.0)
    >>> result = bond_angle_distribution(config, n_bins=4)
    >>> result.values.tolist(), float(result.auxiliary["mean_cos"])
    ([0.0, 0.0, 0.0, 2.0], 1.0)
    >>> vertex = bond_angle_distribution(
    ...     config, n_bins=4, angle="vertex", variable="angle"
    ... )
    >>> vertex.auxiliary["counts"].tolist()
    [0, 0, 0, 2]
    """
    check_threads(threads)
    check_bin_count(n_bins)
    if angle not in BOND_ANGLES:
        raise ValidationError(
            f"angle must be one of {sorted(BOND_ANGLES)}, got {angle!r}"
        )
    if variable not in ("cos", "angle"):
        raise ValidationError(f"variable must be 'cos' or 'angle', got {variable!r}")
    triples = configuration.topology.angles
    if triples.shape[0] == 0:
        raise ValidationError(
            "the topology has no angles: chains of three beads or more"
        )
    cosines = _bond_cosines(configuration.unwrapped(), triples)
    if angle == "vertex":
        cosines = -cosines
    if variable == "cos":
        values, span, name, units = cosines, (-1.0, 1.0), "cos_theta", "1"
    else:
        values, span, name, units = np.arccos(cosines), (0.0, np.pi), "theta", "rad^-1"
    counts, edges = np.histogram(values, bins=int(n_bins), range=span)
    total = cosines.size
    return ObservableResult(
        values=counts / (total * np.diff(edges)),
        coordinates=SeparableAxes(
            ((name, 0.5 * (edges[:-1] + edges[1:])),), edges=((name, edges),)
        ),
        convention={
            "quantity": "bond-angle distribution",
            "units": units,
            "angle": BOND_ANGLES[angle],
            "normalization": BOND_ANGLE_DISTRIBUTION,
        },
        auxiliary={
            "counts": counts,
            "n_angles": np.asarray(total),
            "mean_cos": np.asarray(cosines.mean()),
        },
    )


def per_chain_rg2(
    positions: NDArray[np.float64], chain_id: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Return R_g^2 of each chain from unwrapped positions of shape (n, 3)."""
    if positions.shape != (chain_id.shape[0], 3):
        raise ValidationError(f"positions shape {positions.shape} != (n, 3)")
    counts = np.bincount(chain_id).astype(np.float64)
    assert np.all(counts > 0), "chain ids are contiguous from zero"
    centres = (
        np.stack(
            [np.bincount(chain_id, weights=positions[:, k]) for k in range(3)], axis=1
        )
        / counts[:, None]
    )
    squared = np.sum((positions - centres[chain_id]) ** 2, axis=1)
    rg2: NDArray[np.float64] = np.bincount(chain_id, weights=squared) / counts
    return rg2


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _checked_separations(separations: Sequence[int], shortest: int) -> list[int]:
    """Return ``separations`` as ints after checking them against the shortest chain."""
    if isinstance(separations, (str, bytes)) or not isinstance(
        separations, (Sequence, np.ndarray)
    ):
        raise ValidationError(
            f"separations must be a sequence of ints, got {separations!r}"
        )
    if len(separations) == 0:
        raise ValidationError("separations must not be empty")
    for n in separations:
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
            raise ValidationError(f"separation must be an int, got {n!r}")
        if not 1 <= n <= shortest - 1:
            raise ValidationError(
                f"separation {n} is out of range: the shortest chain has "
                f"{shortest} beads, so n must be in [1, {shortest - 1}]"
            )
    ns = [int(n) for n in separations]
    if len(set(ns)) != len(ns):
        raise ValidationError(f"separations must be distinct, got {ns}")
    return ns


def _bond_cosines(
    x: NDArray[np.float64], triples: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Return the cosine between the two bonds of each angle, clipped to [-1, 1]."""
    first = x[triples[:, 1]] - x[triples[:, 0]]
    second = x[triples[:, 2]] - x[triples[:, 1]]
    norms = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    if np.any(norms == 0.0):
        bad = tuple(triples[int(np.argmax(norms == 0.0))].tolist())
        raise ValidationError(
            f"a bond of zero length in angle {bad}: its cosine is undefined"
        )
    # round-off can take a straight angle just past +-1, outside arccos
    cosines: NDArray[np.float64] = np.clip(
        np.einsum("ij,ij->i", first, second) / norms, -1.0, 1.0
    )
    return cosines


def _same_chain(chain_id: NDArray[np.int64], n: int) -> NDArray[np.bool_]:
    """Return which flat pairs (i, i + n) lie in one chain (as pairs_at_separation)."""
    same: NDArray[np.bool_] = chain_id[n:] == chain_id[:-n]
    return same
