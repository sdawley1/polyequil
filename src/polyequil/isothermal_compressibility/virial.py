"""
Virial equation of state of the dilute WCA fluid: the exact reference of test T9.

T9 (``docs/design.md`` section 7.1) is the density-channel twin of T8: the
response pipeline (``estimate.kappa_T_from_response``) and the fluctuation
pipeline (``structure_factor`` and ``small_k_limit``) must both give the
kappa_T of a system whose kappa_T is known, hence a density index of zero.
The system is the monatomic WCA fluid of ``wca_fluid.in`` at low density,
where the virial series is exact once B4 is carried: at rho = 0.05 the B3
term is 0.67 % of P and the B4 term 0.033 %, which the check resolves
(``conventions.VIRIAL_EOS``, ``conventions.WCA_FLUID``). LAMMPS logs the
pressure of 3N - 3 kinetic degrees of freedom, :func:`lammps_pressure`
(``conventions.VIRIAL_CHECK_PRESSURE``).

Prototype (WP7, T9): the functions here are exact, but the state point,
run lengths and acceptance of the check that uses them are provisional
defaults, set in ``tests/test_virial.py`` and listed in ``docs/design.md``
section 7.1.

B2 and B3 are integrals of the Mayer function f = exp(-u / T) - 1 by
Gauss-Legendre quadrature on [0, cutoff], where f must vanish beyond
``cutoff``. The Mayer function is passed as a callable so that hard
spheres and the square well, which have closed forms, can check the
quadrature.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
from collections.abc import Callable
from dataclasses import dataclass

# ----- third party -----
import numpy as np
from numpy.typing import ArrayLike, NDArray

# ----- local -----
from polyequil.errors import ValidationError
from polyequil.melts.cell.make_protocol import WCA_CUTOFF
from polyequil.melts.models.grest.model import pair_energy

# ============================================================
# CONSTANTS
# ============================================================

# Gauss-Legendre nodes for B2: the WCA B2 agrees with scipy quad to 6e-14.
QUADRATURE_NODES: int = 400
# Nodes per axis for B3 (nodes^2 inner integrals of nodes points): the
# hard-sphere B3 is 1.8e-5 relative off at 120, set by the kink of the
# inner limit min(r + s, cutoff) on the outer grid.
QUADRATURE_NODES_B3: int = 120
# Temperatures at which wca_virial_coefficients is validated (D-214): B2
# against adaptive quadrature to 1e-12 and B3 converged in the node count
# to 3e-6. Beyond 1e6 the core, r* = (4 / T)^(1/12), shrinks below what the
# fixed grid on [0, 2^(1/6)] resolves (B3 off by 14 % at T = 1e30).
VALIDATED_TEMPERATURES: tuple[float, float] = (1e-3, 1e6)
# B4 of the WCA fluid at T = 1, sigma^9: 2.968 +- 0.004 from a Monte Carlo
# of the three four-point Mayer diagrams, B4 = -(1/8V) int [3 ring + 6 ring
# f13 + ring f13 f24] (2.4e7 samples, science review of test T9,
# 2026-12-12); the same code gives 2.635 +- 0.007 for hard spheres, exact
# 2.636. Valid at T = 1 only; tests/test_virial.py repeats the Monte Carlo.
WCA_B4: float = 2.968

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
Mayer = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True, slots=True)
class VirialState:
    """The virial series to B4 at one density and temperature (k_B = 1).

    Parameters
    ----------
    pressure : float
        P = rho T Z, Z = 1 + B2 rho + B3 rho^2 + B4 rho^3, epsilon / sigma^3.
    bulk_modulus : float
        K = dP/dln(rho) = rho T (1 + 2 B2 rho + 3 B3 rho^2 + 4 B4 rho^3),
        epsilon / sigma^3.
    kappa_t : float
        kappa_T = 1 / K, sigma^3 / epsilon.
    s0 : float
        S(0) = rho T kappa_T = 1 / (1 + 2 B2 rho + 3 B3 rho^2 + 4 B4 rho^3).
    truncation : float
        abs(B_n rho^(n-1)) / Z for the highest n with a nonzero B_n: the
        share of P of the last term kept (0 for the ideal gas). Reported,
        not used; the first neglected term is usually far smaller (for the
        WCA fluid at rho = 0.05, B3 is 0.67 % of P and B4 0.033 %).

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.virial import virial_state
    >>> state = virial_state(0.1, 1.0, 0.0)  # the ideal gas
    >>> state.pressure, state.s0, round(state.kappa_t, 12)
    (0.1, 1.0, 10.0)
    """

    pressure: float
    bulk_modulus: float
    kappa_t: float
    s0: float
    truncation: float


# ============================================================
# PUBLIC API
# ============================================================


def wca_potential(r: ArrayLike) -> FloatArray:
    """Return u(r) = 4 (r^-12 - r^-6) + 1 for r < 2^(1/6), else 0 (epsilon).

    ``conventions.WCA_FLUID``; evaluated by the shifted Lennard-Jones energy
    of :mod:`polyequil.melts.models.grest` with the WCA cutoff, +inf where
    r^-6 overflows (D-210).

    Parameters
    ----------
    r : ArrayLike
        Distances, sigma; positive and finite, any shape.

    Returns
    -------
    FloatArray
        Energies, epsilon, with the shape of ``r`` (0-d for a number).

    Raises
    ------
    ValidationError
        If ``r`` is not real numbers, or a distance is not positive and
        finite.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.virial import wca_potential
    >>> [round(float(u), 12) for u in wca_potential([1.0, 2 ** (1 / 6), 1.5])]
    [1.0, 0.0, 0.0]
    """
    return pair_energy(_real(r, "r"), WCA_CUTOFF)


def mayer_function(potential: ArrayLike, temperature: float) -> FloatArray:
    """Return f = exp(-u / T) - 1, exactly -1 where u = +inf.

    +inf where exp(-u / T) overflows (a deep attraction at a low T); the
    quadratures refuse it, naming it.

    Parameters
    ----------
    potential : ArrayLike
        Pair energies u, epsilon; real, not NaN, +inf allowed.
    temperature : float
        T, epsilon / k_B; positive and finite.

    Returns
    -------
    FloatArray
        f with the shape of ``potential``, in [-1, +inf].

    Raises
    ------
    ValidationError
        If ``temperature`` is not positive and finite, or ``potential`` is
        not real numbers, holds NaN or -inf.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.virial import mayer_function
    >>> [round(float(f), 6) for f in mayer_function([float("inf"), 1.0], 2.0)]
    [-1.0, -0.393469]
    """
    t = _positive(temperature, "temperature")
    u = _real(potential, "potential")
    if np.any(np.isnan(u)) or np.any(u == -np.inf):
        raise ValidationError(f"potential must not be NaN or -inf, got {potential!r}")
    with np.errstate(over="ignore"):  # D-214: +inf, documented, not a warning
        result: FloatArray = np.expm1(-u / t)
    return result


def second_virial(
    mayer: Mayer, *, cutoff: float, nodes: int = QUADRATURE_NODES
) -> float:
    """Return B2 = -2 pi int_0^cutoff f(r) r^2 dr by Gauss-Legendre quadrature.

    The quadrature converges fast only if f is smooth on [0, cutoff]; for a
    step (a square well), B2 is linear in f, so add the integrals of the
    smooth pieces, each over [0, its own end].

    Parameters
    ----------
    mayer : Callable[[FloatArray], FloatArray]
        f(r) for an array of distances in (0, cutoff), sigma; zero beyond
        ``cutoff``. Errors it raises propagate unchanged.
    cutoff : float
        Where f vanishes, sigma; positive and finite.
    nodes : int, optional
        Number of nodes, at least 2 (default ``QUADRATURE_NODES``).

    Returns
    -------
    float
        B2, sigma^3.

    Raises
    ------
    ValidationError
        If ``cutoff`` is not positive and finite, ``nodes`` is not an
        integer of at least 2, or ``mayer`` returns values of another shape
        or that are not finite real numbers.

    Examples
    --------
    Hard spheres of unit diameter, B2 = 2 pi / 3:

    >>> import numpy as np
    >>> from polyequil.isothermal_compressibility.virial import second_virial
    >>> b2 = second_virial(lambda r: np.full_like(r, -1.0), cutoff=1.0)
    >>> round(b2 / (2 * np.pi / 3), 12)
    1.0
    """
    rc = _positive(cutoff, "cutoff")
    x, w = _legendre(nodes)
    r = 0.5 * rc * (x + 1.0)
    f = _mayer_values(mayer, r)
    return float(-2.0 * np.pi * np.sum(0.5 * rc * w * f * r * r))


def third_virial(
    mayer: Mayer, *, cutoff: float, nodes: int = QUADRATURE_NODES_B3
) -> float:
    """Return B3 = -(1/3) int int f12 f13 f23 in bipolar coordinates.

    B3 = -(8 pi^2 / 3) int dr int ds int dt f(r) f(s) f(t) r s t, with r and
    s over [0, rc] and t from abs(r - s) to min(r + s, rc); r and s on the
    product Gauss-Legendre grid, each inner integral over t by
    Gauss-Legendre on its own interval
    (``conventions.VIRIAL_EOS``). The inner limit has a kink along
    r + s = rc, so convergence is algebraic, not exponential: 1.8e-5
    relative for hard spheres at the default.

    Parameters
    ----------
    mayer : Callable[[FloatArray], FloatArray]
        f(r) for an array of distances in (0, cutoff), sigma; zero beyond
        ``cutoff``. Errors it raises propagate unchanged.
    cutoff : float
        Where f vanishes, sigma; positive and finite.
    nodes : int, optional
        Nodes per axis, at least 2 (default ``QUADRATURE_NODES_B3``); the
        cost is nodes^3 evaluations of ``mayer``, nodes^2 at a time.

    Returns
    -------
    float
        B3, sigma^6.

    Raises
    ------
    ValidationError
        If ``cutoff`` is not positive and finite, ``nodes`` is not an
        integer of at least 2, or ``mayer`` returns values of another shape
        or that are not finite real numbers.

    Examples
    --------
    Hard spheres of unit diameter, B3 = 5 pi^2 / 18:

    >>> import numpy as np
    >>> from polyequil.isothermal_compressibility.virial import third_virial
    >>> b3 = third_virial(lambda r: np.full_like(r, -1.0), cutoff=1.0)
    >>> abs(b3 / (5 * np.pi**2 / 18) - 1.0) < 5e-5
    True
    """
    rc = _positive(cutoff, "cutoff")
    x, w = _legendre(nodes)
    r = 0.5 * rc * (x + 1.0)
    weight = 0.5 * rc * w * _mayer_values(mayer, r) * r  # w_r f(r) r
    total = 0.0
    for i in range(r.size):  # one row of the (r, s) grid at a time
        low = np.abs(r[i] - r)
        half = 0.5 * (np.minimum(r[i] + r, rc) - low)  # > 0 for r, s in (0, rc)
        t = low[:, None] + half[:, None] * (x[None, :] + 1.0)
        inner = half * np.sum(w * _mayer_values(mayer, t) * t, axis=1)
        total += float(weight[i] * np.sum(weight * inner))
    return -8.0 * np.pi**2 / 3.0 * total


def wca_virial_coefficients(temperature: float) -> tuple[float, float]:
    """Return (B2, B3) of the WCA fluid at a temperature, sigma^3 and sigma^6.

    Both by quadrature at the default node counts, which are validated for
    T in ``VALIDATED_TEMPERATURES`` (1e-3 to 1e6): B2 to 1e-12 and B3 to
    3e-6 relative.

    Parameters
    ----------
    temperature : float
        T, epsilon / k_B; inside ``VALIDATED_TEMPERATURES``.

    Returns
    -------
    tuple[float, float]
        B2 and B3.

    Raises
    ------
    ValidationError
        If ``temperature`` is not a finite number inside
        ``VALIDATED_TEMPERATURES``.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.virial import (
    ...     wca_virial_coefficients,
    ... )
    >>> b2, b3 = wca_virial_coefficients(1.0)
    >>> round(b2, 9), round(b3, 3)
    (2.204723155, 3.011)
    """
    t = _positive(temperature, "temperature")
    low, high = VALIDATED_TEMPERATURES
    if not low <= t <= high:
        raise ValidationError(
            f"temperature {t} is outside [{low:g}, {high:g}], where the WCA "
            f"coefficients are validated (D-214)"
        )

    def mayer(r: FloatArray) -> FloatArray:
        return mayer_function(wca_potential(r), t)

    b2 = second_virial(mayer, cutoff=WCA_CUTOFF)
    return b2, third_virial(mayer, cutoff=WCA_CUTOFF)


def virial_state(
    density: float,
    temperature: float,
    b2: float,
    b3: float = 0.0,
    b4: float = 0.0,
) -> VirialState:
    """Return P, K, kappa_T and S(0) of the virial series truncated after B4.

    Parameters
    ----------
    density : float
        rho, sigma^-3; positive and finite.
    temperature : float
        T, epsilon / k_B; positive and finite.
    b2 : float
        B2, sigma^3; finite.
    b3 : float, optional
        B3, sigma^6; finite (default 0: the series to B2).
    b4 : float, optional
        B4, sigma^9; finite (default 0: the series to B3).

    Returns
    -------
    VirialState
        The state (``conventions.VIRIAL_EOS``).

    Raises
    ------
    ValidationError
        If ``density`` or ``temperature`` is not positive and finite, a
        coefficient is not one finite number, Z or
        1 + 2 B2 rho + 3 B3 rho^2 + 4 B4 rho^3 is not positive (no gas
        state: the series is outside its range), or a field of the state
        overflows or underflows to a value that is not finite and positive.

    Examples
    --------
    The WCA fluid at the state point of test T9:

    >>> from polyequil.isothermal_compressibility.virial import virial_state
    >>> state = virial_state(0.05, 1.0, 2.204723155, 3.0114648)
    >>> round(state.pressure, 6), round(state.s0, 4)
    (0.055888, 0.8045)
    >>> state = virial_state(0.05, 1.0, 2.204723155, 3.0114648, 2.968)
    >>> round(state.pressure, 6), round(state.s0, 4)
    (0.055907, 0.8035)
    """
    rho = np.float64(_positive(density, "density"))  # numpy: inf, not raise
    t = np.float64(_positive(temperature, "temperature"))
    coefficients = np.array([_finite(b2, "b2"), _finite(b3, "b3"), _finite(b4, "b4")])
    with np.errstate(all="ignore"):  # D-214: the checks below catch it all
        powers = rho ** np.arange(1.0, 4.0)
        terms = np.where(coefficients != 0.0, coefficients * powers, 0.0)
        z = 1.0 + float(terms.sum())
        stiffness = 1.0 + float((np.arange(2.0, 5.0) * terms).sum())
        if not (z > 0.0 and stiffness > 0.0):
            raise ValidationError(
                f"Z = {z} and 1 + 2 B2 rho + 3 B3 rho^2 + 4 B4 rho^3 = {stiffness} "
                f"must both be positive (rho = {rho}, B = {coefficients.tolist()})"
            )
        modulus = rho * t * stiffness
        kept = np.flatnonzero(terms)
        fields = [rho * t * z, modulus, 1.0 / modulus, 1.0 / stiffness]
        truncation = abs(float(terms[kept[-1]])) / z if kept.size else 0.0
    if not all(np.isfinite(v) and v > 0.0 for v in [*fields, z]) or not (
        np.isfinite(truncation)
    ):
        raise ValidationError(
            f"rho = {rho}, T = {t}, B = {coefficients.tolist()} give a state that "
            f"is not finite and positive: P, K, kappa_T, S(0) = {fields}"
        )
    pressure, bulk, kappa_t, s0 = (float(v) for v in fields)
    return VirialState(pressure, bulk, kappa_t, s0, float(truncation))


def lammps_pressure(
    density: float,
    temperature: float,
    b2: float,
    b3: float = 0.0,
    b4: float = 0.0,
    *,
    atoms: int,
) -> float:
    """Return the pressure LAMMPS logs for N atoms at the virial state.

    ``conventions.VIRIAL_CHECK_PRESSURE``: LAMMPS counts the kinetic energy
    of 3N - 3 degrees of freedom (the centre of mass at rest), so the ideal
    part of its pressure is (N - 1) T / V: the virial P less rho T / N.

    Parameters
    ----------
    density, temperature, b2, b3, b4 : float
        As in :func:`virial_state`; ``temperature`` is the logged one.
    atoms : int
        N, at least 2.

    Returns
    -------
    float
        P - rho T / N, epsilon / sigma^3.

    Raises
    ------
    ValidationError
        If ``atoms`` is not an integer of at least 2, or :func:`virial_state`
        refuses the other arguments.

    Examples
    --------
    The ideal gas of 1000 atoms at rho = 0.05, T = 1: (N - 1) T / V.

    >>> from polyequil.isothermal_compressibility.virial import lammps_pressure
    >>> round(lammps_pressure(0.05, 1.0, 0.0, atoms=1000), 12)
    0.04995
    """
    if isinstance(atoms, bool) or not isinstance(atoms, int | np.integer):
        raise ValidationError(f"atoms must be an integer of at least 2, got {atoms!r}")
    if atoms < 2:
        raise ValidationError(f"atoms must be an integer of at least 2, got {atoms!r}")
    state = virial_state(density, temperature, b2, b3, b4)
    return state.pressure - float(density) * float(temperature) / int(atoms)


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _real(values: ArrayLike, name: str) -> FloatArray:
    """Return ``values`` as a float array; raise unless real numbers."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError):
        array = np.asarray(None)
    if array.dtype.kind not in "iuf":
        raise ValidationError(f"{name} must be real numbers, got {values!r}")
    return np.asarray(array, dtype=np.float64)


def _finite(value: float, name: str) -> float:
    """Return ``value`` as a float; raise unless one finite real number."""
    array = _real(value, name)
    if array.ndim != 0 or not np.isfinite(array):
        raise ValidationError(f"{name} must be one finite number, got {value!r}")
    return float(array)


def _positive(value: float, name: str) -> float:
    """Return ``value`` as a float; raise unless positive and finite."""
    number = _finite(value, name)
    if number <= 0.0:
        raise ValidationError(f"{name} must be positive and finite, got {value!r}")
    return number


def _legendre(nodes: object) -> tuple[FloatArray, FloatArray]:
    """Return the Gauss-Legendre nodes and weights on [-1, 1]; check the count."""
    if isinstance(nodes, bool) or not isinstance(nodes, int | np.integer) or nodes < 2:
        raise ValidationError(f"nodes must be an integer of at least 2, got {nodes!r}")
    x, w = np.polynomial.legendre.leggauss(int(nodes))
    return np.asarray(x, dtype=np.float64), np.asarray(w, dtype=np.float64)


def _mayer_values(mayer: Mayer, r: FloatArray) -> FloatArray:
    """Return mayer(r); raise unless finite real values of r's shape.

    ``mayer`` gets a read-only view, so a callable that writes into its
    argument fails loudly instead of corrupting the nodes.
    """
    view = r.view()
    view.flags.writeable = False
    values = _real(mayer(view), "the values of mayer")
    if values.shape != r.shape:
        raise ValidationError(
            f"mayer must return values of shape {r.shape}, got {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        bad = values[~np.isfinite(values)][:3].tolist()
        raise ValidationError(f"mayer must return finite values, got {bad}")
    return values
