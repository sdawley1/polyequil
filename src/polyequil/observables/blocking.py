"""
Standard error of a time average within one trajectory, by block averaging.

Successive samples of a trajectory are correlated, so std / sqrt(n) of the
samples underestimates the standard error of their mean (AGENTS.md rule 2).
Averaging over blocks longer than the correlation time makes the block means
nearly independent. :func:`block_average` scans block lengths 1, 2, 4, ...
and picks the plateau (Flyvbjerg and Petersen, J. Chem. Phys. 91, 461
(1989); ``conventions.BLOCK_AVERAGE``); :func:`block_standard_error` is the
estimate at one given number of blocks.

One trajectory cannot show a mode slower than a few blocks at the plateau:
a weak slow mode under a fast one leaves the scan flat where it can be
judged, and the error comes out too small. :func:`replica_consistency`
catches that from several independent replicas, by testing their block
errors against the spread of their means (``conventions.REPLICA_CONSISTENCY``).
Run it whenever replicas exist.

The input is a time series of one replica, oldest sample first: a logged
quantity or a frame observable evaluated at each frame.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from collections.abc import Sequence
from dataclasses import dataclass

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import chi2 as chi_squared

# ----- local -----
from polyequil.conventions import (
    BLOCK_AVERAGE,
    BLOCK_PLATEAU_LEVELS,
    BLOCK_PLATEAU_MIN_COUNT,
    BLOCK_PLATEAU_TOLERANCE,
    REPLICA_CONSISTENCY,
    REPLICA_SIGNIFICANCE,
)
from polyequil.errors import ValidationError
from polyequil.indices import Estimate
from polyequil.observables._validation import check_bin_count

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True, eq=False)
class BlockAverage:
    """The mean of a series and its standard error from a block scan.

    Parameters
    ----------
    estimate : Estimate
        Mean of the whole series and the largest standard error over
        ``plateau_level`` and the ``BLOCK_PLATEAU_LEVELS`` levels after it
        (the deepest level tested if ``converged`` is False). Taking the
        largest removes most of the small-error bias of a level that has
        not quite reached the plateau. If ``converged`` is False it is not a
        usable error bar: the series is correlated over a large part of its
        length, and the true error can be many times larger.
    block_sizes, block_counts : IntArray
        Samples per block (2^l) and number of blocks (n >> l) at each level
        l, read-only.
    standard_errors, errors : FloatArray
        Standard error of the mean at each level, and its own standard
        error ``se_l / sqrt(2 (m_l - 1))``, read-only.
    plateau_level : int
        The first level of the plateau; without a plateau, the deepest level
        the rule could test.
    converged : bool
        Whether a level met the plateau rule (only False when
        :func:`block_average` was called with ``allow_unconverged=True``).
    convention : str
        ``conventions.BLOCK_AVERAGE``.

    Examples
    --------
    Built by :func:`block_average`:

    >>> import numpy as np
    >>> from polyequil.observables import block_average
    >>> result = block_average(np.tile([1.0, -1.0], 64))
    >>> float(result.estimate.value), result.block_sizes.tolist()[:3]
    (0.0, [1, 2, 4])
    """

    estimate: Estimate
    block_sizes: IntArray
    block_counts: IntArray
    standard_errors: FloatArray
    errors: FloatArray
    plateau_level: int
    converged: bool
    convention: str


@dataclass(frozen=True, slots=True)
class ReplicaConsistency:
    """Whether the block errors of independent replicas match their spread.

    Parameters
    ----------
    chi2 : float
        ``sum_i (mean_i - mu)^2 / se_i^2``, mu the inverse-variance weighted
        mean of the replicas.
    dof : int
        M - 1.
    p_value : float
        Upper tail probability of ``chi2`` under chi2(M - 1).
    consistent : bool
        Whether ``p_value >= REPLICA_SIGNIFICANCE``. If not, the block errors
        are too small for how far apart the replicas are: a slow mode, or
        replicas that do not share one expectation.
    spread : Estimate
        Plain mean of the replica means and its standard error from their
        spread, ``std(ddof=1) / sqrt(M)``; needs no correlation time.
    convention : str
        ``conventions.REPLICA_CONSISTENCY``.

    Examples
    --------
    Built by :func:`replica_consistency`.

    >>> from polyequil.observables.blocking import ReplicaConsistency
    >>> ReplicaConsistency.__name__
    'ReplicaConsistency'
    """

    chi2: float
    dof: int
    p_value: float
    consistent: bool
    spread: Estimate
    convention: str


# ============================================================
# PUBLIC API
# ============================================================


def block_standard_error(series: ArrayLike, n_blocks: int) -> Estimate:
    """Return the mean of a series and its standard error from n equal blocks.

    The blocks hold ``len(series) // n_blocks`` samples each; the samples
    left over are dropped from the start, so the end of the run is kept.

    Parameters
    ----------
    series : ArrayLike
        (n,) samples of one trajectory, oldest first.
    n_blocks : int
        Number of blocks, at least 2 and at most n.

    Returns
    -------
    Estimate
        Mean of the kept samples, and ``std(block means, ddof=1) /
        sqrt(n_blocks)``.

    Raises
    ------
    ValidationError
        If ``series`` is not 1-D finite real numbers, ``n_blocks`` is not an
        int of at least 2, or there are fewer samples than blocks.

    Examples
    --------
    The first sample is dropped; the blocks [1, 2], [3, 4], [5, 6] have means
    1.5, 3.5, 5.5:

    >>> from polyequil.observables import block_standard_error
    >>> result = block_standard_error([0.0, 1, 2, 3, 4, 5, 6], 3)
    >>> float(result.value), round(float(result.error), 6)
    (3.5, 1.154701)
    """
    x = _series(series)
    check_bin_count(n_blocks, "n_blocks")
    if n_blocks < 2:
        raise ValidationError(f"n_blocks must be >= 2, got {n_blocks}")
    if x.size < n_blocks:
        raise ValidationError(f"{x.size} samples are fewer than n_blocks = {n_blocks}")
    kept = x[x.size - n_blocks * (x.size // n_blocks) :]
    return Estimate(np.asarray(kept.mean()), np.asarray(_blocked(kept, int(n_blocks))))


def block_average(
    series: ArrayLike, *, allow_unconverged: bool = False
) -> BlockAverage:
    """Return the mean of a series and its standard error from a block scan.

    Level l cuts the last ``m_l 2^l`` samples into ``m_l = n >> l`` blocks of
    ``2^l`` and takes the standard error of their means, down to two blocks.
    The plateau is the first level with at least ``BLOCK_PLATEAU_MIN_COUNT``
    blocks that none of the next ``BLOCK_PLATEAU_LEVELS`` levels exceeds by
    more than ``BLOCK_PLATEAU_TOLERANCE`` of their own error bars
    (``conventions.BLOCK_AVERAGE``); the error is the largest over those
    levels. A slow mode under a fast one can hide
    from this scan; check replicas with :func:`replica_consistency`.

    Parameters
    ----------
    series : ArrayLike
        (n,) samples of one trajectory, oldest first;
        n >= ``BLOCK_PLATEAU_MIN_COUNT``.
    allow_unconverged : bool, optional
        Return a scan without a plateau (``converged`` False) instead of
        raising, to inspect it. Default False.

    Returns
    -------
    BlockAverage
        The estimate and every level of the scan.

    Raises
    ------
    ValidationError
        If ``series`` is not 1-D finite real numbers or has fewer than
        ``BLOCK_PLATEAU_MIN_COUNT`` samples, or if no level is a plateau and
        ``allow_unconverged`` is False: the series is correlated over a large
        part of its length (the message gives the deepest level tested).

    Examples
    --------
    Independent samples need no blocking: the plateau is the first level, whose
    error is std / sqrt(n), and the reported error is the largest of it and the
    next two levels, close to 1 / sqrt(1024):

    >>> import numpy as np
    >>> from polyequil.observables import block_average
    >>> x = np.random.default_rng(0).normal(size=1024)
    >>> result = block_average(x)
    >>> result.converged, result.plateau_level
    (True, 0)
    >>> bool(np.isclose(result.standard_errors[0], x.std(ddof=1) / 32))
    True
    >>> bool(float(result.estimate.error) == result.standard_errors[:3].max())
    True
    """
    x = _series(series)
    if x.size < BLOCK_PLATEAU_MIN_COUNT:
        raise ValidationError(
            f"block averaging needs at least {BLOCK_PLATEAU_MIN_COUNT} samples, "
            f"got {x.size}"
        )
    levels = int(np.log2(x.size))  # the last level has 2 or 3 blocks
    sizes = 2 ** np.arange(levels, dtype=np.int64)
    counts = x.size // sizes
    se = np.empty(levels)
    for level in range(levels):
        se[level] = _blocked(
            x[x.size - counts[level] * sizes[level] :], int(counts[level])
        )
    err = se / np.sqrt(2.0 * (counts - 1))
    plateau, converged = _plateau(se, err, counts)
    if not converged and not allow_unconverged:
        raise ValidationError(
            f"no plateau: the standard error still rises below level {plateau} "
            f"({counts[plateau]} blocks of {sizes[plateau]} samples, se = "
            f"{se[plateau]:.4g}); the series is correlated over a large part of its "
            "length. Run longer or use independent replicas; pass "
            "allow_unconverged=True to inspect the scan"
        )
    for array in (sizes, counts, se, err):
        array.setflags(write=False)
    last = plateau + BLOCK_PLATEAU_LEVELS if converged else plateau
    return BlockAverage(
        estimate=Estimate(
            np.asarray(x.mean()), np.asarray(np.max(se[plateau : last + 1]))
        ),
        block_sizes=sizes,
        block_counts=counts,
        standard_errors=se,
        errors=err,
        plateau_level=plateau,
        converged=converged,
        convention=BLOCK_AVERAGE,
    )


def replica_consistency(results: Sequence[BlockAverage]) -> ReplicaConsistency:
    """Test the block errors of independent replicas against their spread.

    If every replica's block error is right and the replicas share one
    expectation, ``sum (mean_i - mu)^2 / se_i^2`` follows chi2(M - 1)
    (``conventions.REPLICA_CONSISTENCY``). A slow mode that one trajectory
    cannot show makes the means spread more than their block errors allow.

    Parameters
    ----------
    results : Sequence[BlockAverage]
        :func:`block_average` of the same quantity in M >= 2 independent
        replicas, each converged.

    Returns
    -------
    ReplicaConsistency
        The statistic, its p-value, the verdict, and the error of the mean
        from the replicas' spread.

    Raises
    ------
    ValidationError
        If fewer than two results are given, one is not a
        :class:`BlockAverage`, or one did not converge.

    Examples
    --------
    Four replicas of independent samples agree with their block errors:

    >>> import numpy as np
    >>> from polyequil.observables import block_average, replica_consistency
    >>> rng = np.random.default_rng(1)
    >>> results = [block_average(rng.normal(size=1024)) for _ in range(4)]
    >>> check = replica_consistency(results)
    >>> check.dof, check.consistent
    (3, True)
    """
    if isinstance(results, BlockAverage) or len(results) < 2:
        raise ValidationError("replica_consistency needs at least two replicas")
    for i, result in enumerate(results):
        if not isinstance(result, BlockAverage):
            raise ValidationError(f"replica {i} is not a BlockAverage: {result!r}")
        if not result.converged:
            raise ValidationError(
                f"replica {i} has no plateau; it has no error to test"
            )
    means = np.array([float(r.estimate.value) for r in results])
    errors = np.array([float(r.estimate.error) for r in results])
    statistic = _chi2(means, errors)
    dof = means.size - 1
    p_value = float(chi_squared.sf(statistic, dof))
    spread = Estimate(
        np.asarray(means.mean()), np.asarray(means.std(ddof=1) / np.sqrt(means.size))
    )
    return ReplicaConsistency(
        chi2=statistic,
        dof=dof,
        p_value=p_value,
        consistent=p_value >= REPLICA_SIGNIFICANCE,
        spread=spread,
        convention=REPLICA_CONSISTENCY,
    )


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _series(values: ArrayLike) -> FloatArray:
    """Return ``values`` as a float array; raise unless 1-D finite real numbers."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError):
        array = np.asarray(None)
    if array.dtype.kind not in "iuf":
        raise ValidationError(f"the series must be real numbers, got {values!r}")
    if array.ndim != 1:
        raise ValidationError(f"the series must be 1-D, got shape {array.shape}")
    result = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValidationError("every value of the series must be finite")
    return result


def _blocked(kept: FloatArray, count: int) -> float:
    """Return std(block means, ddof=1) / sqrt(count) of ``count`` equal blocks."""
    means = kept.reshape(count, kept.size // count).mean(axis=1)
    return float(means.std(ddof=1) / np.sqrt(count))


def _plateau(se: FloatArray, err: FloatArray, counts: IntArray) -> tuple[int, bool]:
    """Return the plateau level and True, or the deepest level tested and False."""
    deepest = 0
    for level in range(se.size - BLOCK_PLATEAU_LEVELS):
        if counts[level] < BLOCK_PLATEAU_MIN_COUNT:
            break
        deepest = level
        deeper = range(level + 1, level + 1 + BLOCK_PLATEAU_LEVELS)
        if all(se[k] <= se[level] + BLOCK_PLATEAU_TOLERANCE * err[k] for k in deeper):
            return level, True
    return deepest, False


def _chi2(means: FloatArray, errors: FloatArray) -> float:
    """Return sum (mean_i - mu)^2 / se_i^2, mu weighted by 1 / se_i^2.

    A replica with zero error weighs infinitely: the statistic is 0 if every
    such replica has one mean and the others agree exactly, else infinite.
    """
    exact = errors == 0.0
    if np.any(exact):
        if np.ptp(means[exact]) == 0.0 and np.all(means[~exact] == means[exact][0]):
            return 0.0
        return float("inf")
    weights = 1.0 / errors**2
    mu = float(np.sum(weights * means) / np.sum(weights))
    return float(np.sum(weights * (means - mu) ** 2))
