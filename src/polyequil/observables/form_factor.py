"""
Single-chain scattering: Gaussian references, P(q) by wavevector, Guinier.

The orientationally averaged form factor itself is
:func:`polyequil.observables.chain.chain_form_factor`. This module adds the
two Gaussian-chain references it is checked against (the continuous Debye
function, ``conventions.DEBYE_FUNCTION``, and the exact discrete chain,
``conventions.GAUSSIAN_CHAIN_FORM_FACTOR``); the direction-resolved form
factor :func:`chain_form_factor_vector`, a frame observable that keeps the
anisotropy of aligned chains (``conventions.FORM_FACTOR_VECTOR``); and
:func:`guinier_fit`, which acts on an ensemble result of
``chain_form_factor``, not on frames (``conventions.GUINIER_FIT``). The fit
is made per replica and its error is the spread of the replicas, as for
:func:`polyequil.observables.extrapolation.small_k_limit` and the crossing
times of :mod:`polyequil.observables.relaxation`: the values of P(q) at
different q of one replica are strongly correlated, and the spread across
independent replicas carries that covariance without a model for it.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil._arrays import frozen_array
from polyequil._validation import (
    check_int,
    check_threads,
    is_int,
    positive_real,
    real_array,
)
from polyequil.configuration import ChainConfiguration
from polyequil.conventions import (
    FORM_FACTOR_VECTOR,
    GUINIER_FIT,
    GUINIER_MIN_DROP,
    GUINIER_MIN_POINTS,
    GUINIER_Q_RG_MAX,
    UNIT_SYSTEMS,
)
from polyequil.ensemble import TimeResolvedResult
from polyequil.errors import ValidationError
from polyequil.indices import Estimate
from polyequil.observables.chain import FORM_FACTOR_QUANTITY, unwrapped_chains
from polyequil.results import ObservableResult, PointSet, SeparableAxes

# ============================================================
# CONSTANTS
# ============================================================

FloatArray = NDArray[np.float64]

# The closed form of the Debye function loses about 2 eps / x to
# cancellation (1e-15 at x = 0.1); below x = 1 its series is used, whose
# eighteen terms leave a remainder below 2 / 20! < 1e-18.
_DEBYE_SERIES_BELOW: float = 1.0
_DEBYE_SERIES_TERMS: int = 18
# The closed geometric sum of the discrete chain cancels as 2 eps / (N u),
# u = q^2 b^2 / 6 (measured 2e-15 at N u = 0.1, 1e-12 at 1e-4); below N u =
# 0.1 the moment series is used, whose term m is at most (N u)^m / m!.
_GAUSSIAN_SERIES_BELOW: float = 0.1
_GAUSSIAN_SERIES_TERMS: int = 12
# Phases chain_form_factor_vector takes at once: a few arrays of 8 MB.
_PHASES_PER_BLOCK: int = 1_000_000
# Every chain has P >= 1 - q^2 R_g^2 / 3 (sin t / t >= 1 - t^2 / 6), so P
# cannot reach 0 below q R_g = sqrt(3); a q_rg_max at or above it would let
# the cut at the first P <= 0, not the range rule, end the fit.
_Q_RG_CEILING: float = math.sqrt(3.0)
# q_rg may exceed q_rg_max by the rounding of sqrt(q^2 R_g^2).
_Q_RG_SLACK: float = 1e-12

# ============================================================
# TYPES
# ============================================================


@dataclass(frozen=True, slots=True, eq=False)
class GuinierFit:
    """R_g^2 from the Guinier range of P(q), returned by :func:`guinier_fit`.

    Parameters
    ----------
    rg2 : Estimate
        R_g^2 (0-d) in length^2, the mean of ``per_replica``, with its
        standard error ``std(ddof=1) / sqrt(M)``.
    per_replica : ArrayLike
        (M,) the fit of each replica, M >= 2.
    q : ArrayLike
        (K,) the wavenumbers used, positive and increasing, K >=
        ``conventions.GUINIER_MIN_POINTS``.
    q_rg : float
        max(q) sqrt(R_g^2): the largest q R_g of the fit.
    q_rg_max : float
        The range rule the fit was held to: ``q_rg <= q_rg_max``.
    convention : str
        ``conventions.GUINIER_FIT``.

    Raises
    ------
    ValidationError
        If ``rg2`` is not a 0-d Estimate, ``per_replica`` is not (M,) finite
        floats with M >= 2, ``q`` is not (K,) positive increasing floats with
        K >= ``GUINIER_MIN_POINTS``, ``q_rg_max`` is not a float in (0, sqrt(3)),
        ``q_rg`` is not finite, negative or above ``q_rg_max``, or
        ``convention`` is empty.

    Examples
    --------
    Built by :func:`guinier_fit`; ``n_points`` is the number of q used:

    >>> from polyequil.indices import Estimate
    >>> from polyequil.observables.form_factor import GuinierFit
    >>> fit = GuinierFit(Estimate(1.0, 0.1), [0.9, 1.1], [0.1, 0.2, 0.3], 0.3, 1.0, "x")
    >>> fit.n_points, float(fit.rg2.value)
    (3, 1.0)
    """

    rg2: Estimate
    per_replica: FloatArray
    q: FloatArray
    q_rg: float
    q_rg_max: float
    convention: str

    def __post_init__(self) -> None:
        if not isinstance(self.rg2, Estimate) or self.rg2.value.shape != ():
            raise ValidationError(f"rg2 must be a 0-d Estimate, got {self.rg2!r}")
        per = frozen_array(
            self.per_replica,
            name="per_replica",
            dtype=np.float64,
            shape=(None,),
            finite=True,
        )
        if per.size < 2:
            raise ValidationError(f"per_replica needs at least two, got {per.tolist()}")
        q = frozen_array(self.q, name="q", dtype=np.float64, shape=(None,), finite=True)
        if q.size < GUINIER_MIN_POINTS:
            raise ValidationError(
                f"q needs at least {GUINIER_MIN_POINTS} wavenumbers, got {q.tolist()}"
            )
        if q[0] <= 0.0 or np.any(np.diff(q) <= 0.0):
            raise ValidationError(
                f"q must be positive and increasing, got {q.tolist()}"
            )
        object.__setattr__(self, "per_replica", per)
        object.__setattr__(self, "q", q)
        _check_q_rg(self.q_rg, self.q_rg_max)
        if not isinstance(self.convention, str) or not self.convention:
            raise ValidationError(
                f"convention must be a non-empty str, got {self.convention!r}"
            )

    @property
    def n_points(self) -> int:
        """Return the number of wavenumbers the fit used."""
        return int(self.q.size)

    def __eq__(self, other: object) -> bool:
        """Return whether every field is equal."""
        if not isinstance(other, GuinierFit):
            return NotImplemented
        return bool(
            self.rg2 == other.rg2
            and np.array_equal(self.per_replica, other.per_replica)
            and np.array_equal(self.q, other.q)
            and (self.q_rg, self.q_rg_max, self.convention)
            == (other.q_rg, other.q_rg_max, other.convention)
        )

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild through the constructor so arrays come back read-only."""
        return (type(self), tuple(getattr(self, name) for name in _GUINIER_FIELDS))


_GUINIER_FIELDS: tuple[str, ...] = (
    "rg2",
    "per_replica",
    "q",
    "q_rg",
    "q_rg_max",
    "convention",
)

# ============================================================
# PUBLIC API
# ============================================================


def debye_function(q: ArrayLike, rg2: float) -> FloatArray:
    """Return the Debye function, the form factor of a continuous Gaussian chain.

    ``conventions.DEBYE_FUNCTION``: P = 2 (exp(-x) + x - 1) / x^2 with x =
    q^2 R_g^2. Below x = 1 it is summed as its series 2 sum_k (-x)^k /
    (k + 2)!, so P -> 1 - x/3 + x^2/12 without cancellation; P(0) = 1, and
    where q^2 R_g^2 overflows P is 0, its limit 2 / x below the float range.

    Parameters
    ----------
    q : ArrayLike
        Wavenumbers, any shape, real, finite and >= 0, in inverse length.
    rg2 : float
        R_g^2 of the chain, positive and finite, in length^2.

    Returns
    -------
    FloatArray
        P in the shape of ``q``, dimensionless, in [0, 1].

    Raises
    ------
    ValidationError
        If ``q`` is not real numbers that are finite and >= 0 (a bool, a
        string or a complex number is refused), or ``rg2`` is not a
        positive finite real number.

    Examples
    --------
    >>> from polyequil.observables import debye_function
    >>> [round(p, 12) for p in debye_function([0.0, 1.0], 1.0).tolist()]
    [1.0, 0.735758882343]
    """
    qs = _checked_wavenumber_array(q)
    r = positive_real(rg2, "rg2")
    with np.errstate(over="ignore"):  # x = inf has the limit P = 0
        x = qs**2 * r
    small = x < _DEBYE_SERIES_BELOW
    out = np.empty_like(x)
    k = np.arange(_DEBYE_SERIES_TERMS)
    factorials = np.array([math.factorial(int(n) + 2) for n in k], dtype=np.float64)
    coefficients = 2.0 * (-1.0) ** k / factorials
    out[small] = np.polynomial.polynomial.polyval(x[small], coefficients)
    large = x[~small]
    # 2 / x (1 + expm1(-x) / x): no x^2, so no overflow before x itself does
    out[~small] = (2.0 / large) * (1.0 + np.expm1(-large) / large)
    assert np.all((out >= 0.0) & (out <= 1.0 + 1e-15)), "P of a Gaussian chain"
    return out


def gaussian_chain_form_factor(
    q: ArrayLike, *, n_beads: int, bond: float
) -> FloatArray:
    """Return the exact form factor of a discrete Gaussian chain of N beads.

    ``conventions.GAUSSIAN_CHAIN_FORM_FACTOR``: P = (1/N^2) [N + 2 sum_k
    (N - k) a^k], a = exp(-q^2 b^2 / 6), the chain whose bonds are
    independent Gaussian vectors with <b^2> = b^2. Summed in closed form,
    P = [N (1 + a)(1 - a) - 2 a (1 - a^N)] / [N (1 - a)]^2 with 1 - a and
    1 - a^N from ``expm1``, where N u >= 0.1 (u = q^2 b^2 / 6); below, where
    that form cancels, as the series sum_m (-u)^m mu_m / m! in the moments
    mu_m = (2 / N^2) sum_k (N - k) k^m (O(N) memory, once per call). As N
    grows at fixed x = q^2 R_g^2 it tends to :func:`debye_function` with R_g^2
    = b^2 (N^2 - 1) / (6N), the R_g^2 of this chain, with an error O(1/N).

    Parameters
    ----------
    q : ArrayLike
        Wavenumbers, any shape, real, finite and >= 0, in inverse length.
    n_beads : int
        N >= 1.
    bond : float
        b, the root-mean-square bond length, positive and finite.

    Returns
    -------
    FloatArray
        P in the shape of ``q``, dimensionless, from 1 at q = 0 to 1/N.

    Raises
    ------
    ValidationError
        If ``q`` is not real numbers that are finite and >= 0, ``n_beads``
        is not an int >= 1 (a bool is refused), or ``bond`` is not a
        positive finite real number.

    Examples
    --------
    Two beads: P = (1 + exp(-q^2 b^2 / 6)) / 2.

    >>> import math
    >>> from polyequil.observables import gaussian_chain_form_factor
    >>> p = gaussian_chain_form_factor([0.0, 1.0], n_beads=2, bond=1.0)
    >>> [round(v, 12) for v in p.tolist()], round((1 + math.exp(-1 / 6)) / 2, 12)
    ([1.0, 0.923240862445], 0.923240862445)
    """
    qs = _checked_wavenumber_array(q)
    n = check_int(n_beads, "n_beads", least=1)
    b = positive_real(bond, "bond")
    with np.errstate(over="ignore"):  # u = inf has the limit P = 1/N
        u = qs**2 * (b * b / 6.0)
        nu = n * u
    small = nu < _GAUSSIAN_SERIES_BELOW
    out = np.empty_like(u)
    if np.any(small):
        out[small] = np.polynomial.polynomial.polyval(u[small], _moment_series(n))
    large = u[~small]
    with np.errstate(over="ignore"):
        d = -np.expm1(-large)
        e = -np.expm1(-n * large)
    a = 1.0 - d
    out[~small] = (n * (1.0 + a) * d - 2.0 * a * e) / (n * d) ** 2
    assert np.all((out > 0.0) & (out <= 1.0 + 1e-13)), "P of a Gaussian chain"
    return out


def chain_form_factor_vector(
    configuration: ChainConfiguration,
    *,
    q_vectors: ArrayLike,
    threads: int = 1,
) -> ObservableResult:
    """Return the single-chain form factor P(q) at each given wavevector q.

    ``conventions.FORM_FACTOR_VECTOR``: ``P(q) = (1/N^2) |sum_j exp(-i
    q.r_j)|^2`` over the beads of one chain, averaged over chains with equal
    weight. It is not averaged over directions, so the anisotropy of an
    aligned state shows; its average over the directions of q at fixed
    ``|q|`` is :func:`~polyequil.observables.chain.chain_form_factor`. q need
    not lie on the reciprocal lattice 2 pi n / L of the box: the chains are
    unwrapped and each sum runs over one chain, with no periodic images, so
    the box imposes no q grid (unlike
    :func:`~polyequil.observables.structure.structure_factor`). Each chain is
    centred on its mean position first, which changes no P and keeps the
    phases small. The sign of the kernel (``conventions.FOURIER_KERNEL``)
    does not enter the squared modulus.

    Parameters
    ----------
    configuration : ChainConfiguration
        One frame of chains of one length N; chains are unwrapped with the
        stored image flags.
    q_vectors : ArrayLike
        (M,) wavevectors as an (M, 3) array of finite real numbers, M >= 1,
        in the inverse length unit of the frame; any direction and sign.
    threads : int
        Reserved by the execution layer; this observable is single-threaded.

    Returns
    -------
    ObservableResult
        Values (M,) of P, dimensionless, in [0, 1] (round-off clipped), with
        P(0) = 1 exactly and P(q) = P(-q) to round-off, on a ``PointSet``
        named ``q`` with components ``q_x, q_y, q_z``.

    Raises
    ------
    ValidationError
        If ``threads`` is not a positive int, ``q_vectors`` is not an (M, 3)
        array of finite real numbers with M >= 1, the chains differ in
        length (the message lists the lengths found), or q.r overflows.

    Examples
    --------
    A dimer along x, one sigma long: P = (1 + cos(q_x)) / 2, and 1 across it:

    >>> import numpy as np
    >>> from polyequil.box import Box
    >>> from polyequil.configuration import ChainConfiguration
    >>> from polyequil.observables import chain_form_factor_vector
    >>> from polyequil.topology import linear_chains
    >>> box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    >>> positions = np.array([[4.0, 5, 5], [5.0, 5, 5]])
    >>> images = np.zeros((2, 3), dtype=np.int32)
    >>> config = ChainConfiguration(box, positions, images, linear_chains([2]), 0, 0.0)
    >>> q = [[np.pi, 0, 0], [0, np.pi, 0], [np.pi / 2, 0, 0]]
    >>> result = chain_form_factor_vector(config, q_vectors=q)
    >>> [round(float(p), 12) for p in result.values]
    [0.0, 1.0, 0.5]
    """
    check_threads(threads)
    qv = _checked_wavevectors(q_vectors)
    x = unwrapped_chains(configuration, "chain_form_factor_vector")
    n_chains, n = x.shape[0], x.shape[1]
    centred = x - x.mean(axis=1, keepdims=True)
    totals = _squared_moduli(centred, qv)
    # A guard only: no input was found where round-off takes the sum past
    # N^2 (none in 15 000 random draws in the review of #82), so no test
    # exercises it.
    values = np.clip(totals / (n**2 * n_chains), 0.0, 1.0)
    assert values.shape == (qv.shape[0],), "one value per wavevector"
    return ObservableResult(
        values=values,
        coordinates=PointSet(qv, ("q_x", "q_y", "q_z"), name="q"),
        convention={
            "quantity": "direction-resolved single-chain form factor",
            "units": "1",
            "q_units": f"{UNIT_SYSTEMS[configuration.units][0]}^-1",
            "normalization": FORM_FACTOR_VECTOR,
        },
    )


def guinier_fit(
    form_factor: TimeResolvedResult,
    *,
    index: int = 0,
    q_rg_max: float = GUINIER_Q_RG_MAX,
) -> GuinierFit:
    """Return R_g^2 from the Guinier range of an ensemble P(q).

    ``conventions.GUINIER_FIT``. ln P = -q^2 R_g^2 / 3 through the origin
    (P(0) = 1 by construction), not P = 1 - q^2 R_g^2 / 3: the next term of
    ln P is three times smaller for a Gaussian chain (x^2/36 against x^2/12),
    so the truncation bias is too. Each replica's R_g^2 is the mean over the
    used q of -3 ln P / q^2, least squares with weights 1 / q^4, the inverse
    variance of the leading noise of ln P; the estimate is the mean over
    replicas and its error their spread. The q used are the smallest
    positive q, as many as satisfy q R_g <= ``q_rg_max`` at the fitted R_g
    (found by dropping the largest q until the set is stable, at most once
    per q); q at and beyond the first where any replica has P <= 0 are left
    out first, as they lie beyond q R_g = sqrt(3) in that replica (P >= 1 -
    q^2 R_g^2 / 3 for every chain). How many are used is ``n_points``.

    The truncation bias, relative to R_g^2, is the mean over used points of
    -x (<r^4> / (10 <r^2>^2) - 1/6), x = q^2 R_g^2: -x/12 for the Debye
    function, between -x/12 and -x/6 for Gaussian chains of any N (so at
    most 8.3 % to 17 % at q R_g = 1); pass a smaller ``q_rg_max`` to reduce
    it, at the cost of noise.

    Parameters
    ----------
    form_factor : TimeResolvedResult
        ``TrajectoryEnsemble.evaluate(chain_form_factor, q=...,
        retain_samples=True)``, or ``evaluate_windows`` of ``window_mean``
        with ``frame_observable=chain_form_factor``; M >= 2 replicas.
    index : int, optional
        The time slice (frame or window) to fit; default 0.
    q_rg_max : float, optional
        The Guinier range rule, q R_g <= q_rg_max, below sqrt(3); default
        ``conventions.GUINIER_Q_RG_MAX`` (1).

    Returns
    -------
    GuinierFit
        R_g^2 with its error, each replica's fit, the q used and q R_g.

    Raises
    ------
    ValidationError
        If ``form_factor`` is not a TimeResolvedResult of the single-chain
        form factor on a single ``q`` axis with retained, finite samples of
        at least two replicas; the q are not distinct; ``index`` is not an
        int (a bool is refused) in [0, T); ``q_rg_max`` is not positive and
        below sqrt(3); a positive q has 1 - P below
        ``conventions.GUINIER_MIN_DROP`` in some replica, so that P is at
        round-off of 1 there (the message names q, 1 - P and the replica;
        D-390); or fewer than ``conventions.GUINIER_MIN_POINTS`` positive q
        lie in the range (the message gives how many do).

    Examples
    --------
    Two replicas of exact Debye curves with R_g^2 = 1 and 1.2; q = 1.5 lies
    beyond q R_g = 1 and is left out, and the bias at q R_g <= 0.44 is below
    2 % (x/12 at most):

    >>> import numpy as np
    >>> from polyequil.ensemble import TimeResolvedResult
    >>> from polyequil.observables import debye_function, guinier_fit
    >>> from polyequil.results import SeparableAxes
    >>> q = np.array([0.1, 0.2, 0.3, 0.4, 1.5])
    >>> samples = np.stack([debye_function(q, 1.0), debye_function(q, 1.2)])[None]
    >>> sd = samples.std(axis=1, ddof=1)
    >>> result = TimeResolvedResult(
    ...     "frame", [0.0], samples.mean(axis=1), sd, sd / np.sqrt(2), 2,
    ...     SeparableAxes((("q", q),)),
    ...     {"convention": {"quantity": "single-chain form factor"}}, samples,
    ... )
    >>> fit = guinier_fit(result)
    >>> fit.n_points, fit.q.tolist()
    (4, [0.1, 0.2, 0.3, 0.4])
    >>> round(float(fit.rg2.value), 3), round(float(fit.rg2.error), 3)
    (1.092, 0.099)
    """
    limit = positive_real(q_rg_max, "q_rg_max")
    _check_q_rg(0.0, limit)
    q, p, n_positive = _guinier_candidates(form_factor, index)
    count = _guinier_count(q, p, limit, n_positive)
    per_replica = _per_replica_rg2(q[:count], p[:, :count])
    rg2 = float(np.mean(per_replica))
    # every 1 - P >= GUINIER_MIN_DROP > 0, so each point's R_g^2 is positive
    assert rg2 > 0.0, "R_g^2 of points checked against GUINIER_MIN_DROP"
    error = float(np.std(per_replica, ddof=1)) / math.sqrt(per_replica.size)
    return GuinierFit(
        rg2=Estimate(np.asarray(rg2), np.asarray(error)),
        per_replica=per_replica,
        q=q[:count],
        q_rg=float(q[count - 1]) * math.sqrt(rg2),
        q_rg_max=limit,
        convention=GUINIER_FIT,
    )


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _checked_wavenumber_array(q: ArrayLike) -> FloatArray:
    """Return ``q`` as floats of any shape after checking each is finite and >= 0."""
    qs = np.array(real_array(q, "q"), dtype=np.float64)
    bad = ~(np.isfinite(qs) & (qs >= 0.0))
    if np.any(bad):
        value = qs.reshape(-1)[int(np.argmax(bad.reshape(-1)))]
        raise ValidationError(f"wavenumber must be finite and >= 0, got {value!r}")
    return qs


def _checked_wavevectors(q_vectors: ArrayLike) -> FloatArray:
    """Return ``q_vectors`` as an (M, 3) float array of finite wavevectors, M >= 1."""
    qv = np.array(real_array(q_vectors, "q_vectors"), dtype=np.float64)
    if qv.ndim != 2 or qv.shape[1] != 3:
        raise ValidationError(f"q_vectors must have shape (M, 3), got {qv.shape}")
    if qv.shape[0] == 0:
        raise ValidationError("q_vectors needs at least one wavevector")
    finite = np.all(np.isfinite(qv), axis=1)
    if not np.all(finite):
        row = qv[int(np.argmin(finite))]
        raise ValidationError(f"every wavevector must be finite, got {row.tolist()}")
    return qv


def _moment_series(n: int) -> FloatArray:
    """Return the coefficients (-1)^m mu_m / m! of P in powers of u, N beads.

    The power sums are taken over an array of the N - 1 separations, so the
    memory is O(N): 16 N bytes, fine up to N of about 1e8 (closed forms of
    the power sums exist, but no chain is that long).
    """
    k = np.arange(1, n, dtype=np.float64)
    weights = n - k
    coefficients = np.empty(_GAUSSIAN_SERIES_TERMS, dtype=np.float64)
    coefficients[0] = 1.0
    for m in range(1, _GAUSSIAN_SERIES_TERMS):
        moment = 2.0 * float(np.dot(weights, k**m)) / n**2
        coefficients[m] = (-1.0) ** m * moment / math.factorial(m)
    return coefficients


def _squared_moduli(x: FloatArray, qv: FloatArray) -> FloatArray:
    """Return sum over chains of |sum_j exp(-i q.r_j)|^2 per wavevector.

    ``x`` holds centred chains, (n_chains, N, 3). Wavevectors and chains are
    taken in blocks of about ``_PHASES_PER_BLOCK`` phases, at least one chain
    and one wavevector each.
    """
    n_chains, n = x.shape[0], x.shape[1]
    totals = np.zeros(qv.shape[0], dtype=np.float64)
    q_block = max(1, _PHASES_PER_BLOCK // n)
    for q0 in range(0, qv.shape[0], q_block):
        qs = qv[q0 : q0 + q_block]
        chain_block = max(1, _PHASES_PER_BLOCK // (n * qs.shape[0]))
        for c0 in range(0, n_chains, chain_block):
            with np.errstate(over="ignore", invalid="ignore"):
                phase = x[c0 : c0 + chain_block] @ qs.T  # (chains, N, q)
            finite = np.all(np.isfinite(phase), axis=(0, 1))
            if not np.all(finite):
                bad = qs[int(np.argmin(finite))].tolist()
                raise ValidationError(
                    f"q.r overflows for q = {bad}: a wavevector times a bead "
                    "offset is beyond float range"
                )
            cosines = np.cos(phase).sum(axis=1)
            sines = np.sin(phase).sum(axis=1)
            totals[q0 : q0 + qs.shape[0]] += np.sum(cosines**2 + sines**2, axis=0)
    return totals


def _guinier_candidates(
    form_factor: object, index: int
) -> tuple[FloatArray, FloatArray, int]:
    """Return the sorted q > 0 below the first P <= 0, their (M, Q) samples, count.

    The count is of every positive q, for the message of a refused fit.
    """
    if not isinstance(form_factor, TimeResolvedResult):
        raise ValidationError(
            "form_factor must be a TimeResolvedResult, got "
            f"{type(form_factor).__name__}"
        )
    convention = form_factor.metadata.get("convention")
    quantity = convention.get("quantity") if isinstance(convention, Mapping) else None
    if quantity != FORM_FACTOR_QUANTITY:
        raise ValidationError(
            f"expected a result of the {FORM_FACTOR_QUANTITY}, got {quantity!r}"
        )
    axes = form_factor.coordinates
    if not isinstance(axes, SeparableAxes) or axes.names() != ("q",):
        found = axes.names() if isinstance(axes, SeparableAxes) else type(axes).__name__
        raise ValidationError(f"the result must be on a single q axis, got {found}")
    samples = _checked_samples(form_factor, index)
    q = np.asarray(axes.axes[0][1], dtype=np.float64)
    values, counts = np.unique(q, return_counts=True)
    if np.any(counts > 1):
        repeated = float(values[counts > 1][0])
        raise ValidationError(f"wavenumbers must be distinct, got {repeated!r} twice")
    positive = np.flatnonzero(q > 0.0)
    order = positive[np.argsort(q[positive], kind="stable")]
    p = samples[:, order]
    _check_drop(q[order], p)
    valid = np.all(p > 0.0, axis=0)
    cut = valid.size if np.all(valid) else int(np.argmin(valid))
    return q[order][:cut], p[:, :cut], int(positive.size)


def _check_drop(q: FloatArray, p: FloatArray) -> None:
    """Refuse a q where 1 - P of some replica is below GUINIER_MIN_DROP (D-390).

    Each point enters as -3 ln P / q^2, so there round-off in P, not the
    chain, would set its R_g^2.
    """
    drop = 1.0 - p
    low = drop < GUINIER_MIN_DROP
    if np.any(low):
        column = int(np.argmax(np.any(low, axis=0)))
        replica = int(np.argmax(low[:, column]))
        raise ValidationError(
            f"q = {float(q[column])!r} has 1 - P = {float(drop[replica, column])!r} "
            f"in replica {replica}, within round-off of P(0) = 1 (below "
            f"GUINIER_MIN_DROP = {GUINIER_MIN_DROP!r}); remove q below about "
            "1e-4 / R_g"
        )


def _checked_samples(form_factor: TimeResolvedResult, index: int) -> FloatArray:
    """Return the finite (M, Q) samples of slice ``index``, M >= 2."""
    if form_factor.samples is None:
        raise ValidationError(
            "form_factor has no samples; evaluate with retain_samples=True"
        )
    if form_factor.replica_count < 2:
        raise ValidationError(
            "the Guinier fit needs at least two replicas, got "
            f"{form_factor.replica_count}"
        )
    count = form_factor.times.shape[0]
    if not is_int(index):
        raise ValidationError(f"index must be an int, got {index!r}")
    if not 0 <= index < count:
        raise ValidationError(f"index {index} is not in [0, {count})")
    samples = np.asarray(form_factor.samples[index], dtype=np.float64)
    if not np.all(np.isfinite(samples)):
        raise ValidationError("the form factor samples must be finite")
    return samples


def _guinier_count(q: FloatArray, p: FloatArray, limit: float, n_positive: int) -> int:
    """Return K, the q[:K] with q^2 R_g^2 <= limit^2 at the R_g^2 they give."""
    count, rg2 = q.size, math.nan
    for _ in range(q.size + 1):  # each pass drops a q or stops
        if count == 0:
            break
        rg2 = float(np.mean(_per_replica_rg2(q[:count], p[:, :count])))
        keep = int(np.count_nonzero(q[:count] ** 2 * rg2 <= limit**2))
        if keep == count:
            break
        count = keep
    if count < GUINIER_MIN_POINTS:
        raise ValidationError(
            f"only {count} of {n_positive} positive wavenumbers satisfy q R_g <= "
            f"{limit!r} (R_g^2 = {rg2:.6g} from them); the Guinier fit needs at "
            f"least {GUINIER_MIN_POINTS}: add smaller q"
        )
    return count


def _per_replica_rg2(q: FloatArray, p: FloatArray) -> FloatArray:
    """Return each replica's mean over q of -3 ln P / q^2; p is (M, K)."""
    per: FloatArray = np.mean(-3.0 * np.log(p) / q**2, axis=1)
    return per


def _check_q_rg(q_rg: object, q_rg_max: object) -> None:
    """Refuse a q_rg_max that is not positive, or a q_rg outside [0, q_rg_max]."""
    if not isinstance(q_rg_max, float) or not (0.0 < q_rg_max < _Q_RG_CEILING):
        raise ValidationError(
            f"q_rg_max must be a float in (0, sqrt(3)), got {q_rg_max!r}: at q R_g "
            ">= sqrt(3) P can reach 0 and the Guinier form has no meaning"
        )
    if not isinstance(q_rg, float) or not (math.isfinite(q_rg) and q_rg >= 0.0):
        raise ValidationError(f"q_rg must be a finite float >= 0, got {q_rg!r}")
    if q_rg > q_rg_max * (1.0 + _Q_RG_SLACK):
        raise ValidationError(f"q_rg = {q_rg!r} exceeds q_rg_max = {q_rg_max!r}")
