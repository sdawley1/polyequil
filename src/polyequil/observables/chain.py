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
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil._validation import (
    check_bin_count,
    check_threads,
    is_int,
    is_real,
    positive_real,
    real_array,
)
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import (
    BOND_ANGLE_DISTRIBUTION,
    BOND_ANGLES,
    END_TO_END_DISTRIBUTION,
    END_TO_END_GYRATION_RATIO,
    END_TO_END_SQUARED,
    END_TO_END_VECTOR,
    FORM_FACTOR_NORMALIZATION,
    GAUSSIAN_END_TO_END,
    GYRATION_SHAPE,
    GYRATION_SHAPE_MEASURES,
    GYRATION_TENSOR,
    MSID_AVERAGE,
    UNIT_SYSTEMS,
)
from polyequil.errors import ValidationError
from polyequil.results import ObservableResult, SeparableAxes
from polyequil.topology import ChainTopology

# ============================================================
# CONSTANTS
# ============================================================

# The convention "quantity" of radius_of_gyration, which readers check.
RADIUS_OF_GYRATION_QUANTITY: str = "mean squared radius of gyration"
# The convention "quantity" of chain_form_factor, which guinier_fit checks.
FORM_FACTOR_QUANTITY: str = "single-chain form factor"
# Bead pairs chain_form_factor takes at once: about 85 bytes of temporaries
# each, so a peak of about 21 MB (measured) while a chain has at most 707 beads.
_PAIRS_PER_BLOCK: int = 250_000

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


def chain_form_factor(
    configuration: ChainConfiguration,
    *,
    q: Sequence[float],
    threads: int = 1,
) -> ObservableResult:
    """Return the single-chain form factor P(q), orientationally averaged.

    Parameters
    ----------
    configuration : ChainConfiguration
        One frame of chains of one length N; chains are unwrapped with the
        stored image flags.
    q : Sequence[float]
        Wavenumbers, each real, finite and >= 0, in the inverse length unit
        of the frame. The output follows their order.
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

    Returns
    -------
    ObservableResult
        Values (len(q),) of P(q) = (1/N^2) sum_ij sin(q r_ij) / (q r_ij) on
        axis ``q``, dimensionless, with P(0) = 1 and 0 <= P <= 1, averaged
        with equal weight over chains (``conventions.FORM_FACTOR_NORMALIZATION``).
        The small-q limit is 1 - q^2 <R_g^2> / 3 (Guinier); ideal chains
        approach the Debye function as N grows. sin(q r) / (q r) is the
        average over all directions of q, so P(q) of an aligned (anisotropic)
        state is that average too: it does not show the anisotropy.

    Raises
    ------
    ValidationError
        If ``threads`` is not a positive int, ``q`` is not a non-empty
        one-dimensional sequence of finite real numbers >= 0, q r_ij
        overflows for the largest q, or the chains differ in length (the
        message lists the lengths found).

    Examples
    --------
    A dimer with bond length 1 has P(q) = (1 + sin(q) / q) / 2; it crosses the
    periodic boundary and is unwrapped first:

    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.observables import chain_form_factor
    >>> from polyequil.topology import linear_chains
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    >>> positions = np.array([[9.5, 5, 5], [0.5, 5, 5]])
    >>> images = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32)
    >>> config = ChainConfiguration(box, positions, images, linear_chains([2]), 0, 0.0)
    >>> result = chain_form_factor(config, q=[0.0, np.pi])
    >>> [round(float(p), 12) for p in result.values]
    [1.0, 0.5]
    """
    check_threads(threads)
    qs = _checked_wavenumbers(q)
    x = unwrapped_chains(configuration, "chain_form_factor")
    n_chains, n = x.shape[0], x.shape[1]
    pair_sums = _pair_sinc_sums(x, qs)
    values = (n * n_chains + 2.0 * pair_sums) / (n**2 * n_chains)
    assert values.shape == qs.shape, "one value per wavenumber"
    return ObservableResult(
        values=values,
        coordinates=SeparableAxes((("q", qs),)),
        convention={
            "quantity": FORM_FACTOR_QUANTITY,
            "units": "1",
            "q_units": f"{UNIT_SYSTEMS[configuration.units][0]}^-1",
            "normalization": FORM_FACTOR_NORMALIZATION,
        },
    )


def gyration_tensor_shape(
    configuration: ChainConfiguration, *, threads: int = 1
) -> ObservableResult:
    """Return the chain-averaged gyration-tensor eigenvalues and shape measures.

    Parameters
    ----------
    configuration : ChainConfiguration
        One frame; chains are unwrapped with the stored image flags. Chains
        may differ in length; each needs at least two beads.
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

    Returns
    -------
    ObservableResult
        Values (6,) on axis ``measure``, named in order by
        ``convention["measures"]`` (``conventions.GYRATION_SHAPE_MEASURES``): the
        eigenvalues lambda1 >= lambda2 >= lambda3 of each chain's gyration
        tensor (``conventions.GYRATION_TENSOR``), the asphericity b and the
        acylindricity c, in the frame's length unit squared, and the
        dimensionless relative shape anisotropy kappa^2 in [0, 1]. Each is
        computed per chain, then averaged over chains with equal weight
        (``conventions.GYRATION_SHAPE``); the three eigenvalues sum to
        :func:`radius_of_gyration`.

    Raises
    ------
    ValidationError
        If ``threads`` is not a positive int, a chain has one bead, a
        chain's beads all coincide (R_g^2 at or below the round-off floor
        3 ((N + 1) eps max|x|)^2, kappa^2 undefined), or a
        tensor overflows; each message names the chain.

    Examples
    --------
    A square of side 1 (circumradius 1/sqrt 2) is a regular planar ring, so
    lambda1 = lambda2 = 1/4, lambda3 = 0 and kappa^2 = 1/4:

    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.observables import gyration_tensor_shape
    >>> from polyequil.topology import linear_chains
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    >>> square = np.array([[1.0, 1, 5], [2, 1, 5], [2, 2, 5], [1, 2, 5]])
    >>> images = np.zeros((4, 3), dtype=np.int32)
    >>> config = ChainConfiguration(box, square, images, linear_chains([4]), 0, 0.0)
    >>> result = gyration_tensor_shape(config)
    >>> list(result.convention["measures"])
    ['lambda1', 'lambda2', 'lambda3', 'b', 'c', 'kappa2']
    >>> [round(float(v), 12) for v in result.values]
    [0.25, 0.25, 0.0, 0.125, 0.25, 0.25]
    """
    check_threads(threads)
    topology = configuration.topology
    _check_two_beads(topology)
    x = configuration.unwrapped()
    tensors = per_chain_gyration_tensor(x, topology.chain_id)
    # eigvalsh is ascending; round-off can put a zero eigenvalue just below 0
    lam = np.clip(np.linalg.eigvalsh(tensors)[:, ::-1], 0.0, None)
    total = lam.sum(axis=1)
    degenerate = total <= _rg2_floor(x, topology)  # D-383
    if np.any(degenerate):
        raise ValidationError(
            f"chain {int(np.argmax(degenerate))} has R_g^2 = 0 to round-off (its "
            "beads coincide): its kappa^2 is undefined"
        )
    # 1 - 3 I2 / I1^2 as a sum of squares of the scale-free eigenvalues, so it
    # stays >= 0 and cannot overflow or underflow (D-382)
    frac = lam / total[:, None]
    spread = (
        (frac[:, 0] - frac[:, 1]) ** 2
        + (frac[:, 1] - frac[:, 2]) ** 2
        + (frac[:, 2] - frac[:, 0]) ** 2
    )
    measures = np.column_stack(
        [
            lam,
            lam[:, 0] - 0.5 * (lam[:, 1] + lam[:, 2]),
            lam[:, 1] - lam[:, 2],
            np.minimum(0.5 * spread, 1.0),
        ]
    )
    assert measures.shape == (topology.n_chains, len(GYRATION_SHAPE_MEASURES))
    length = UNIT_SYSTEMS[configuration.units][0]
    return ObservableResult(
        values=measures.mean(axis=0),
        coordinates=SeparableAxes(
            (("measure", np.arange(float(len(GYRATION_SHAPE_MEASURES)))),)
        ),
        convention={
            "quantity": "gyration tensor shape",
            "measures": GYRATION_SHAPE_MEASURES,
            "units": f"{length}^2 (kappa2: 1)",
            "tensor": GYRATION_TENSOR,
            "definition": GYRATION_SHAPE,
        },
    )


def end_to_end_squared(
    configuration: ChainConfiguration, *, threads: int = 1
) -> ObservableResult:
    """Return the chain-averaged squared end-to-end distance <R_ee^2>.

    Parameters
    ----------
    configuration : ChainConfiguration
        One frame; chains are unwrapped with the stored image flags. Chains
        may differ in length; each needs at least two beads.
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

    Returns
    -------
    ObservableResult
        Scalar <R_ee^2> in the frame's length unit squared, R_ee = last bead
        minus first (``conventions.END_TO_END_VECTOR``), averaged with equal
        weight over chains (``conventions.END_TO_END_SQUARED``).

    Raises
    ------
    ValidationError
        If ``threads`` is not a positive int, a chain has one bead, or an
        R_ee^2 overflows (the message names the chain).

    Examples
    --------
    A three-bead rod with unit bonds that crosses the periodic boundary:

    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.observables import end_to_end_squared
    >>> from polyequil.topology import linear_chains
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    >>> positions = np.array([[9.0, 5, 5], [0.0, 5, 5], [1.0, 5, 5]])
    >>> images = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=np.int32)
    >>> config = ChainConfiguration(box, positions, images, linear_chains([3]), 0, 0.0)
    >>> float(end_to_end_squared(config).values)
    4.0
    """
    check_threads(threads)
    ree2 = _end_to_end_squared(configuration.unwrapped(), configuration.topology)
    return ObservableResult(
        values=np.asarray(ree2.mean()),
        convention={
            "quantity": "mean squared end-to-end distance",
            "units": f"{UNIT_SYSTEMS[configuration.units][0]}^2",
            "vector": END_TO_END_VECTOR,
            "average": END_TO_END_SQUARED,
        },
    )


def end_to_end_distribution(
    configuration: ChainConfiguration,
    *,
    r_max: float,
    n_bins: int,
    threads: int = 1,
) -> ObservableResult:
    """Return the probability density P(R) of the end-to-end distance R = ``|R_ee|``.

    Parameters
    ----------
    configuration : ChainConfiguration
        One frame; chains are unwrapped with the stored image flags. Chains
        may differ in length; each needs at least two beads.
    r_max : float
        Upper end of the histogram, in the frame's length unit; there is no
        default range. A chain with ``|R_ee| >= r_max`` is counted in
        ``auxiliary["n_outside"]``, never dropped silently.
    n_bins : int
        Number of bins of equal width ``r_max / n_bins``; bin b covers
        ``[edges[b], edges[b + 1])`` with ``edges = linspace(0, r_max,
        n_bins + 1)``, as in :func:`~polyequil.observables.pair_correlation`.
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

    Returns
    -------
    ObservableResult
        Values (n_bins,) of P(R) in the inverse length unit, on axis ``r``
        (bin centres, with the edges attached), normalized by every chain of
        the frame (``conventions.END_TO_END_DISTRIBUTION``): it integrates
        to 1 when every chain is in range, else to 1 - n_outside / n_chains,
        and compares directly with :func:`gaussian_end_to_end_distribution`.
        ``auxiliary`` holds ``counts`` per bin, ``n_outside`` and
        ``n_chains``.

    Raises
    ------
    ValidationError
        If ``threads`` or ``n_bins`` is not a positive int, ``r_max`` is not
        a positive finite number or is so small that a bin has zero width,
        a chain has one bead, or an R_ee^2 overflows.

    Examples
    --------
    Two dimers, 1 and 3 apart, on [0, 2): the second is outside the range:

    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.observables import end_to_end_distribution
    >>> from polyequil.topology import linear_chains
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    >>> x = np.array([[1.0, 1, 1], [2, 1, 1], [1, 5, 5], [4, 5, 5]])
    >>> images = np.zeros((4, 3), dtype=np.int32)
    >>> config = ChainConfiguration(box, x, images, linear_chains([2, 2]), 0, 0.0)
    >>> result = end_to_end_distribution(config, r_max=2.0, n_bins=2)
    >>> result.values.tolist(), int(result.auxiliary["n_outside"])
    ([0.0, 0.5], 1)
    """
    check_threads(threads)
    check_bin_count(n_bins)
    top = positive_real(r_max, "r_max")
    edges: NDArray[np.float64] = np.linspace(0.0, top, int(n_bins) + 1)
    if not np.all(np.diff(edges) > 0.0):
        raise ValidationError(
            f"r_max {r_max!r} is too small for {n_bins} bins: a bin width is zero"
        )
    r = np.sqrt(_end_to_end_squared(configuration.unwrapped(), configuration.topology))
    inside = r < top
    counts, _ = np.histogram(r[inside], bins=edges)
    n_chains = r.size
    assert int(counts.sum()) == int(np.count_nonzero(inside)), "every chain binned"
    return ObservableResult(
        values=counts / (n_chains * np.diff(edges)),
        coordinates=SeparableAxes(
            (("r", 0.5 * (edges[:-1] + edges[1:])),), edges=(("r", edges),)
        ),
        convention={
            "quantity": "end-to-end distance distribution",
            "units": f"{UNIT_SYSTEMS[configuration.units][0]}^-1",
            "r_units": UNIT_SYSTEMS[configuration.units][0],
            "vector": END_TO_END_VECTOR,
            "normalization": END_TO_END_DISTRIBUTION,
            "reference": GAUSSIAN_END_TO_END,
        },
        auxiliary={
            "counts": counts,
            "n_outside": np.asarray(n_chains - int(np.count_nonzero(inside))),
            "n_chains": np.asarray(n_chains),
        },
    )


def end_to_end_gyration_ratio(
    configuration: ChainConfiguration, *, threads: int = 1
) -> ObservableResult:
    """Return <R_ee^2> / <R_g^2>, a ratio of chain averages in one frame.

    Parameters
    ----------
    configuration : ChainConfiguration
        One frame; chains are unwrapped with the stored image flags. Chains
        may differ in length; each needs at least two beads.
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

    Returns
    -------
    ObservableResult
        Dimensionless scalar (``conventions.END_TO_END_GYRATION_RATIO``):
        6 N / (N + 1) for ideal Gaussian chains of N beads, tending to 6.
        Nothing is aggregated here: the error bar across replicas comes
        from :class:`~polyequil.ensemble.TrajectoryEnsemble`. A ratio of
        the averages of one frame is biased by O(1/n_chains): about -0.75 %
        at 10 Gaussian chains of N = 16 per frame, negligible at hundreds.
        With few chains per frame, evaluate :func:`end_to_end_squared` and
        :func:`radius_of_gyration` over the ensemble and divide the means.

    Raises
    ------
    ValidationError
        If ``threads`` is not a positive int, a chain has one bead, every
        chain has R_g^2 at the round-off floor (its beads coincide), or an
        R_ee^2 or R_g^2 overflows.

    Examples
    --------
    A straight rod of N = 3 beads has the ratio 12 (N - 1) / (N + 1) = 6:

    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.observables import end_to_end_gyration_ratio
    >>> from polyequil.topology import linear_chains
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    >>> rod = np.array([[1.0, 5, 5], [2, 5, 5], [3, 5, 5]])
    >>> images = np.zeros((3, 3), dtype=np.int32)
    >>> config = ChainConfiguration(box, rod, images, linear_chains([3]), 0, 0.0)
    >>> round(float(end_to_end_gyration_ratio(config).values), 12)
    6.0
    """
    check_threads(threads)
    x, topology = configuration.unwrapped(), configuration.topology
    ree2 = _end_to_end_squared(x, topology)
    rg2 = per_chain_rg2(x, topology.chain_id)
    if np.all(rg2 <= _rg2_floor(x, topology)):  # D-383
        raise ValidationError(
            "<R_g^2> = 0 to round-off (every chain's beads coincide): the ratio "
            "is undefined"
        )
    mean_rg2 = float(rg2.mean())
    return ObservableResult(
        values=np.asarray(float(ree2.mean()) / mean_rg2),
        convention={
            "quantity": "end-to-end to gyration ratio",
            "units": "1",
            "vector": END_TO_END_VECTOR,
            "ratio": END_TO_END_GYRATION_RATIO,
        },
    )


def gaussian_end_to_end_distribution(
    r: ArrayLike, mean_square: float
) -> NDArray[np.float64]:
    """Return the ideal-chain density of the end-to-end distance at each ``r``.

    Parameters
    ----------
    r : ArrayLike
        End-to-end distances, each finite and >= 0, any shape.
    mean_square : float
        <R^2> of the chains, positive and finite, in the same length unit
        squared.

    Returns
    -------
    numpy.ndarray
        P(r) = 4 pi r^2 (3 / (2 pi <R^2>))^(3/2) exp(-3 r^2 / (2 <R^2>)), in
        the inverse length unit, of the shape of ``r``
        (``conventions.GAUSSIAN_END_TO_END``); it integrates to 1 over
        [0, inf).

    Raises
    ------
    ValidationError
        If ``r`` holds a value that is not a finite real number >= 0, or
        ``mean_square`` is not a positive finite real number.

    Examples
    --------
    >>> from polyequil.observables import gaussian_end_to_end_distribution
    >>> [round(float(p), 6) for p in gaussian_end_to_end_distribution([0, 1, 2], 3.0)]
    [0.0, 0.483941, 0.431928]
    """
    values = real_array(r, "r", finite=True)
    if np.any(values < 0.0):
        bad = float(values[values < 0.0].flat[0])
        raise ValidationError(f"r must be finite and >= 0, got {bad!r}")
    m2 = positive_real(mean_square, "mean_square")
    alpha = 1.5 / m2
    density: NDArray[np.float64] = (
        4.0 * np.pi * values**2 * (alpha / np.pi) ** 1.5 * np.exp(-alpha * values**2)
    )
    return density


def per_chain_rg2(
    positions: NDArray[np.float64], chain_id: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Return R_g^2 of each chain from unwrapped positions of shape (n, 3)."""
    offsets = _offsets_from_centres(positions, chain_id)
    counts = np.bincount(chain_id).astype(np.float64)
    with np.errstate(over="ignore"):  # D-380: an overflow raises below instead
        squared = np.sum(offsets**2, axis=1)
        rg2: NDArray[np.float64] = np.bincount(chain_id, weights=squared) / counts
    _check_finite(rg2, "R_g^2")
    return rg2


def per_chain_gyration_tensor(
    positions: NDArray[np.float64], chain_id: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Return each chain's gyration tensor, shape (n_chains, 3, 3).

    Parameters
    ----------
    positions : numpy.ndarray
        Unwrapped positions, shape (n, 3).
    chain_id : numpy.ndarray
        The chain of each bead, contiguous from zero, shape (n,).

    Returns
    -------
    numpy.ndarray
        S_c = (1/N_c) sum_i (r_i - r_cm)(r_i - r_cm)^T per chain
        (``conventions.GYRATION_TENSOR``); its trace is :func:`per_chain_rg2`.

    Raises
    ------
    ValidationError
        If ``positions`` is not of shape (n, 3), or a tensor overflows.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([[0.0, 0, 0], [2, 0, 0]])
    >>> per_chain_gyration_tensor(x, np.array([0, 0]))[0].tolist()
    [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    """
    offsets = _offsets_from_centres(positions, chain_id)
    counts = np.bincount(chain_id).astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):  # raised below instead
        outer = (offsets[:, :, None] * offsets[:, None, :]).reshape(-1, 9)
        sums = np.stack(
            [np.bincount(chain_id, weights=outer[:, k]) for k in range(9)], axis=1
        )
    tensors: NDArray[np.float64] = (sums / counts[:, None]).reshape(-1, 3, 3)
    _check_finite(tensors.reshape(tensors.shape[0], -1), "the gyration tensor")
    return tensors


def per_chain_end_to_end(
    positions: NDArray[np.float64], topology: ChainTopology
) -> NDArray[np.float64]:
    """Return each chain's end-to-end vector, last bead minus first.

    Parameters
    ----------
    positions : numpy.ndarray
        Unwrapped positions, shape (..., n_beads, 3): one frame, or frames
        stacked along leading axes.
    topology : ChainTopology
        The chains; each needs at least two beads.

    Returns
    -------
    numpy.ndarray
        R_ee per chain, shape (..., n_chains, 3)
        (``conventions.END_TO_END_VECTOR``).

    Raises
    ------
    ValidationError
        If ``positions`` does not end in (n_beads, 3), or a chain has one
        bead (the message names it).

    Examples
    --------
    >>> import numpy as np
    >>> from polyequil.topology import linear_chains
    >>> x = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [5, 5, 5], [5, 5, 7]])
    >>> per_chain_end_to_end(x, linear_chains([3, 2])).tolist()
    [[1.0, 1.0, 0.0], [0.0, 0.0, 2.0]]
    """
    if positions.ndim < 2 or positions.shape[-2:] != (topology.n_beads, 3):
        raise ValidationError(
            f"positions shape {positions.shape} does not end in ({topology.n_beads}, 3)"
        )
    _check_two_beads(topology)
    first = topology.chain_starts
    last = first + topology.chain_lengths - 1
    ends: NDArray[np.float64] = positions[..., last, :] - positions[..., first, :]
    return ends


def unwrapped_chains(
    configuration: ChainConfiguration, observable: str
) -> NDArray[np.float64]:
    """Return unwrapped chains of one length, (n_chains, N, 3); refuse unequal ones."""
    topology = configuration.topology
    lengths = topology.chain_lengths
    if np.any(lengths != lengths[0]):
        raise ValidationError(
            f"{observable} needs chains of equal length, got lengths "
            f"{sorted(set(lengths.tolist()))}"
        )
    n, n_chains = int(lengths[0]), topology.n_chains
    # Chains are contiguous, so equal lengths make the reshape exact.
    assert np.array_equal(topology.chain_starts, n * np.arange(n_chains))
    return configuration.unwrapped().reshape(n_chains, n, 3)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _offsets_from_centres(
    positions: NDArray[np.float64], chain_id: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Return each bead's position minus its chain's centre (equal bead masses)."""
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
    offsets: NDArray[np.float64] = positions - centres[chain_id]
    return offsets


def _end_to_end_squared(
    x: NDArray[np.float64], topology: ChainTopology
) -> NDArray[np.float64]:
    """Return |R_ee|^2 of each chain from unwrapped positions ``x`` of one frame."""
    ends = per_chain_end_to_end(x, topology)
    with np.errstate(over="ignore"):  # raised below instead
        squared: NDArray[np.float64] = np.einsum("ij,ij->i", ends, ends)
    _check_finite(squared, "R_ee^2")
    return squared


def _rg2_floor(x: NDArray[np.float64], topology: ChainTopology) -> NDArray[np.float64]:
    """Return, per chain, the largest R_g^2 that round-off alone can produce.

    The centre is a sum of N coordinates divided by N, so its error is at
    most about (N + 1) eps max|x| per axis (the bound for recursive
    summation); beads that coincide therefore get an R_g^2 of at most
    3 ((N + 1) eps max|x|)^2, which is zero only when the centre is exact
    (D-383).
    """
    largest = np.maximum.reduceat(np.max(np.abs(x), axis=1), topology.chain_starts)
    eps = float(np.finfo(np.float64).eps)
    scale = (topology.chain_lengths + 1).astype(np.float64) * eps
    floor: NDArray[np.float64] = 3.0 * np.square(scale * largest, dtype=np.float64)
    return floor


def _check_two_beads(topology: ChainTopology) -> None:
    """Raise unless every chain has two beads or more, naming the first that has not."""
    if np.any(topology.chain_lengths < 2):
        raise ValidationError(
            "this observable needs chains of at least two beads; chain "
            f"{int(np.argmin(topology.chain_lengths))} has one bead"
        )


def _check_finite(per_chain: NDArray[np.float64], name: str) -> None:
    """Raise naming the first chain (row) whose value is not finite."""
    finite = np.isfinite(per_chain)
    if finite.ndim > 1:
        finite = np.all(finite, axis=1)
    if not np.all(finite):
        raise ValidationError(
            f"{name} of chain {int(np.argmin(finite))} overflows: the positions "
            "are beyond the float range of its squares"
        )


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
        if not is_int(n):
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


def _checked_wavenumbers(q: Sequence[float]) -> NDArray[np.float64]:
    """Return ``q`` as floats after checking each is real, finite and >= 0."""
    if isinstance(q, (str, bytes)) or not isinstance(q, (Sequence, np.ndarray)):
        raise ValidationError(f"q must be a sequence of wavenumbers, got {q!r}")
    if isinstance(q, np.ndarray) and q.ndim != 1:
        raise ValidationError(f"q must be one-dimensional, got shape {q.shape}")
    if len(q) == 0:
        raise ValidationError("q must not be empty")
    qs = np.empty(len(q), dtype=np.float64)
    for m, value in enumerate(q):
        if not is_real(value):
            raise ValidationError(f"wavenumber must be a real number, got {value!r}")
        try:
            qs[m] = float(value)
        except OverflowError:  # D-320: an int beyond float range
            qs[m] = np.inf
        if not (np.isfinite(qs[m]) and qs[m] >= 0):
            raise ValidationError(f"wavenumber must be finite and >= 0, got {value!r}")
    return qs


def _pair_sinc_sums(
    x: NDArray[np.float64], qs: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return sum over chains and pairs i < j of sin(q r_ij) / (q r_ij), per q.

    ``x`` holds unwrapped chains, shape (n_chains, N, 3). Chains are taken in
    blocks of about ``_PAIRS_PER_BLOCK`` pairs, but at least one chain, so a
    chain of N beads holds N (N - 1) / 2 pairs at once: memory grows as N^2
    beyond about 700 beads (about 0.2 GB at N = 2000).
    """
    first, second = np.triu_indices(x.shape[1], k=1)
    sums = np.zeros(qs.shape, dtype=np.float64)
    if first.size == 0:
        return sums
    block = max(1, _PAIRS_PER_BLOCK // first.size)
    for start in range(0, x.shape[0], block):
        chains = x[start : start + block]
        r = np.linalg.norm(chains[:, first] - chains[:, second], axis=-1).ravel()
        # Python floats overflow to inf quietly; np.sinc multiplies q r / pi
        # by pi again, so that product must stay finite too.
        largest = float(np.max(qs)) * float(np.max(r)) * np.pi
        if not np.isfinite(largest):  # D-321: sin(q r) would be NaN
            raise ValidationError(
                f"q r overflows for q = {float(np.max(qs))!r}: the largest wavenumber "
                "times a pair distance is beyond float range"
            )
        for m, qm in enumerate(qs):
            # np.sinc(t) = sin(pi t) / (pi t), and 1 at t = 0 (coincident beads)
            sums[m] += np.sinc(qm * r / np.pi).sum()
    return sums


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
