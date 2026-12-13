r"""
Write the per-replica files of a preparation protocol and record them.

The protocols gamers.in, svaneborg2016.in and auhl2003.in need tables and
numbers that depend on the replica (kappa, the chosen lengths). This module
computes them, writes them into the replica directory, and records every
value under "protocol_parameters" in the replica's seeds.json (and the
protocol's file name under "protocol"). Run it after build_melt (and prepack,
if used) and before LAMMPS; the driver (polyequil-kg) does. fast_pushoff.in
needs none of this.

All three protocols use force-capped WCA: below a cap radius r_c the energy is
the tangent line U(r) = U_WCA(r_c) + (r - r_c) U'_WCA(r_c), above it full WCA.
The cap is given by r_c, or by U0 = U(0) with
r_c(U0) = 26^(1/6) / (7 + sqrt(36 + 13 U0))^(1/6) (Svaneborg and Everaers,
J. Chem. Phys. 158, 054903, 2023). Tables are LAMMPS pair tables of 10000
points, r from 0.0001 to 2^(1/6) (our choice).

Files written, besides protocol_vars.in (the LAMMPS variables):

gamers.in (Metcalfe, Szukalo and Webb, "General Equilibration of
Macromolecular Systems by Kuhn-Scale Mapping and Dynamic Backmapping",
J. Chem. Theory Comput. 22, 441, 2026, section 3.2.2; written from the
paper's description, see gamers.in for what is the paper's and what is ours):

  capped_wca_U0_<U0>.table for U0 = 1, 2, 5, 10, 20, 50, 75, 100, and the
  bending constant kappa_cap(kappa, U0) of each capped stage, which keeps the
  Kuhn length at the target melt's while the excluded volume is soft. It is
  the root of the paper's eq. 18,

      l_K0(kappa) + D(kappa, 1) = l_K0(kappa_cap) + D(kappa_cap, W(U0)),

  with W = U0^(1/6) / (1 + U0^(1/6)), the bare Kuhn length l_K0 of eq. 5
  (l_b = 0.965 sigma; build_melt.bare_kuhn_ratio, which also covers
  kappa = 0) and the correction D of eq. 17. The left side grows with kappa
  and the right side with kappa_cap, so the root is bracketed and found with
  scipy's brentq; "kappa_zero_limit" in seeds.json marks kappa = 0. The
  paper states no stiffness range for eq. 17; a warning is printed outside
  -1 <= kappa <= 2.5, the range Svaneborg et al. 2016 give for their fit.

svaneborg2016.in (Svaneborg et al., Phys. Rev. E 94, 032502, 2016):
  capped_wca_U0_5.table and kappa_fc(kappa) = 0.298 + 0.722 kappa
  + 0.099 kappa^2 - 0.012 kappa^3 (eq. 10, valid for -1 <= kappa <= 2.5).

auhl2003.in (Auhl et al., J. Chem. Phys. 119, 12718, 2003, section VI.B):
  auhl_capped.table, one section RFC_<s> per stage, r_fc going linearly from
  2^(1/6) to --r-fc-end; auhl_wca13.table, full WCA as a bond table for the
  i / i + 2 pairs (0.5 to 3 sigma, the longest two FENE bonds can span); and
  initial_auhl.data, initial.data plus one type-2 bond per angle, between its
  end beads. The paper gives the two r_fc and the 5000 tau; the schedule, the
  number of stages and the rest are our choices (see auhl2003.in).
  Freely jointed cells (build_melt's default) are refused: beads i and
  i + 2 keep full WCA from the first step and can start on top of each other
  there. The module stops if any i / i + 2 distance in initial.data is below
  --min-r13 (0.9 sigma); build the cell with build_melt --start-kuhn-length
  (--angle-distribution fixed or cone) instead.

Usage::

    python -m polyequil.melts.cell.make_protocol REPDIR gamers.in
        [--mainsteps 1000000]
    python -m polyequil.melts.cell.make_protocol REPDIR svaneborg2016.in
        [--mainsteps 1000000]
    python -m polyequil.melts.cell.make_protocol REPDIR auhl2003.in
        [--pushoff-time 5000] [--n-stages 50] [--dt 0.012] [--gamma 0.5]
        [--r-fc-end 0.8]

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
import sys
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from polyequil._run import write_json

# ----- local -----
from polyequil.errors import ValidationError
from polyequil.melts.cell._data import read_cell
from polyequil.melts.cell.build_melt import MELT_MEAN_BOND_LENGTH, bare_kuhn_ratio

# ============================================================
# CONSTANTS
# ============================================================

WCA_CUTOFF = 2 ** (1 / 6)
TABLE_POINTS, TABLE_R_MIN = 10_000, 1.0e-4  # pair tables: points, first r (sigma)
# The numbers below are written to protocol_vars.in, so the .in files do not
# repeat them.
TIMESTEP = 0.01  # gamers.in and svaneborg2016.in, tau
# gamers.in (paper section 3.2.2): caps U0, steps of every stage but the main
# one (U0 = 5), Langevin damping 1 / Gamma of the short stages (Gamma = 5) and
# of the main stage (Gamma = 0.5), steps after the switch to FENE, and the
# quartic bond's l0 (eq. 16).
GAMERS_U0 = (1, 2, 5, 10, 20, 50, 75, 100)
GAMERS_MAIN_U0 = 5
GAMERS_SHORT_STEPS, GAMERS_SHORT_DAMP, GAMERS_MAIN_DAMP = 10_000, 0.2, 2.0
GAMERS_FENE_STEPS = 50_000
GAMERS_QUARTIC_L0 = 0.960897
# svaneborg2016.in: Langevin damping, steps after the switch to KG, quartic bond.
SVANEBORG_DAMP, SVANEBORG_WARMUP_STEPS, SVANEBORG_QUARTIC_L0 = 2.0, 50_000, 0.9609
# Stiffness range of the Kremer-Grest fits (Svaneborg et al. 2016, eq. 10).
KAPPA_RANGE = (-1.0, 2.5)

# ============================================================
# TYPES
# ============================================================

FloatArray = NDArray[np.float64]
FloatOrArray = float | FloatArray  # the formulas take a number or an array
ProtocolFiles = tuple[dict[str, Any], dict[str, Any]]  # LAMMPS variables, record

# ============================================================
# PUBLIC API
# ============================================================


def wca(x: FloatOrArray) -> FloatOrArray:
    """WCA energy 4 (r^-12 - r^-6) + 1 at r = x <= 2^(1/6), k_B T; +inf as r -> 0."""
    with np.errstate(over="ignore", divide="ignore"):  # D-212: never inf - inf
        inverse6 = np.asarray(x, dtype=np.float64) ** -6.0
        energy = 4.0 * inverse6 * (inverse6 - 1.0) + 1.0
    return _same_kind(x, energy)


def dwca(x: FloatOrArray) -> FloatOrArray:
    """WCA energy derivative dU/dr at r = x <= 2^(1/6); -inf as r -> 0."""
    with np.errstate(over="ignore", divide="ignore"):  # D-212
        r = np.asarray(x, dtype=np.float64)
        inverse6 = r**-6.0
        derivative = -24.0 * inverse6 * (2.0 * inverse6 - 1.0) / r
    return _same_kind(x, derivative)


def cap_radius(u0: float) -> float:
    """r_c of the cap with U(0) = u0 > 0 (Svaneborg and Everaers 2023)."""
    if not u0 > 0.0:
        raise ValidationError(f"the cap energy U0 must be positive, got {u0}")
    return float(26 ** (1 / 6) / (7 + np.sqrt(36 + 13 * u0)) ** (1 / 6))


def capped_table(rc: float, keyword: str = "CAPPED_WCA") -> str:
    """Return a LAMMPS pair table of WCA capped at rc.

    Parameters
    ----------
    rc : float
        Cap radius, sigma, in (0, 2^(1/6)]; below it the force is constant.
    keyword : str
        Name of the table section.

    Returns
    -------
    str
        The section: keyword, "N <points>", then index, r, energy, force.

    Raises
    ------
    ValidationError
        If rc is not in (0, 2^(1/6)].

    Examples
    --------
    The energy at r -> 0 of the cap radius for U0 = 5 is 5:

    >>> lines = capped_table(cap_radius(5.0)).splitlines()
    >>> lines[:2], len(lines)
    (['CAPPED_WCA', 'N 10000'], 10003)
    >>> round(float(lines[3].split()[2]), 2)
    5.0
    """
    if not 0.0 < rc <= WCA_CUTOFF:
        raise ValidationError(f"the cap radius must be in (0, 2^(1/6)], got {rc}")
    r = np.linspace(TABLE_R_MIN, WCA_CUTOFF, TABLE_POINTS)
    capped = r < rc
    energy = np.where(capped, wca(rc) + (r - rc) * dwca(rc), wca(r))
    force = np.where(capped, -dwca(rc), -dwca(r))
    rows = [
        f"{i + 1} {r[i]:.16e} {energy[i]:.16e} {force[i]:.16e}"
        for i in range(TABLE_POINTS)
    ]
    return "\n".join([keyword, f"N {TABLE_POINTS}", "", *rows]) + "\n"


def capped_kuhn_length(kappa: float, w: float) -> float:
    """Kuhn length of the force-capped model: eq. 5 plus the eq. 17 correction.

    Parameters
    ----------
    kappa : float
        Bending constant, k_B T.
    w : float
        Cap strength W = U0^(1/6) / (1 + U0^(1/6)) in [0, 1]; 1 is full WCA.

    Returns
    -------
    float
        l_K0(kappa) + 0.3638 (1 - tanh(-5.481 w^3 - 3.870 w + 2.318))
        (1 + tanh(0.002 kappa^3 - 0.469 kappa + 0.214)), sigma.

    Raises
    ------
    ValidationError
        If w is not in [0, 1].

    Examples
    --------
    >>> round(capped_kuhn_length(0.0, 1.0), 3)
    1.846
    >>> capped_kuhn_length(1.5, 0.5) < capped_kuhn_length(1.5, 1.0)
    True
    """
    if not 0.0 <= w <= 1.0:
        raise ValidationError(f"the cap strength W must be in [0, 1], got {w}")
    cap = 1.0 - np.tanh(-5.481 * w**3 - 3.870 * w + 2.318)
    stiffness = 1.0 + np.tanh(0.002 * kappa**3 - 0.469 * kappa + 0.214)
    bare = MELT_MEAN_BOND_LENGTH * bare_kuhn_ratio(kappa)
    return float(bare + 0.3638 * cap * stiffness)


def kappa_cap(kappa: float, u0: float) -> float:
    """Bending constant of the stage capped at u0: the root of the paper's eq. 18.

    Parameters
    ----------
    kappa : float
        Target bending constant, k_B T.
    u0 : float
        Cap energy U(0) > 0, k_B T.

    Returns
    -------
    float
        kappa_cap with capped_kuhn_length(kappa_cap, W(u0)) equal to
        capped_kuhn_length(kappa, 1), k_B T.

    Raises
    ------
    ValidationError
        If u0 <= 0, or there is no root in [-20, 20].

    Examples
    --------
    A softer cap needs a stiffer chain for the same Kuhn length:

    >>> round(kappa_cap(0.0, 5), 4)
    0.3065
    >>> kappa_cap(1.5, 5) > kappa_cap(1.5, 100) > 1.5
    True
    """
    if not u0 > 0.0:
        raise ValidationError(f"the cap energy U0 must be positive, got {u0}")
    w = u0 ** (1 / 6) / (1 + u0 ** (1 / 6))
    target = capped_kuhn_length(kappa, 1.0)

    def mismatch(k: float) -> float:
        return capped_kuhn_length(k, w) - target

    if mismatch(-20.0) * mismatch(20.0) > 0.0:
        raise ValidationError(
            f"no kappa_cap in [-20, 20] for kappa = {kappa}, U0 = {u0}"
        )
    root = float(brentq(mismatch, -20.0, 20.0, xtol=1e-14))
    # bare_kuhn_ratio has a 2e-7 step at |kappa| = 1e-3, hence the tolerance.
    if abs(mismatch(root)) > 1e-6:
        raise ValidationError(f"no kappa_cap found for kappa = {kappa}, U0 = {u0}")
    return root


def gamers(rep: Path, kappa: float, a: argparse.Namespace) -> ProtocolFiles:
    """Write the gamers.in tables; return its LAMMPS variables and record.

    Parameters
    ----------
    rep : Path
        Replica directory.
    kappa : float
        Bending constant of the replica, k_B T.
    a : argparse.Namespace
        Parsed command line (main); mainsteps is used.

    Returns
    -------
    variables : dict[str, Any]
        LAMMPS variables for protocol_vars.in.
    record : dict[str, Any]
        The "protocol_parameters" entry of seeds.json.

    Raises
    ------
    ValidationError
        If a.mainsteps < 1 or kappa_cap finds no root.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     variables, record = gamers(
    ...         Path(tmp), 1.5, argparse.Namespace(mainsteps=1000)
    ...     )
    ...     tables = sorted(path.name for path in Path(tmp).iterdir())
    >>> len(tables), tables[0]
    (8, 'capped_wca_U0_1.table')
    >>> variables["mainsteps"], variables["kcap_5"] > 1.5
    (1000, True)
    >>> [stage["steps"] for stage in record["capped_stages"][:3]]
    [10000, 10000, 1000]
    """
    if a.mainsteps < 1:
        raise ValidationError(f"mainsteps must be at least 1, got {a.mainsteps}")
    _warn_outside_range(kappa, "the Kuhn-length fit of gamers.in (paper eq. 17)")
    stages = []
    for u0 in GAMERS_U0:
        rc = cap_radius(u0)
        (rep / f"capped_wca_U0_{u0}.table").write_text(capped_table(rc))
        main = u0 == GAMERS_MAIN_U0
        stages.append(
            {
                "U0": u0,
                "r_c": rc,
                "kappa_cap": kappa_cap(kappa, u0),
                "steps": a.mainsteps if main else GAMERS_SHORT_STEPS,
                "damp": GAMERS_MAIN_DAMP if main else GAMERS_SHORT_DAMP,
            }
        )
    variables = {f"kcap_{s['U0']}": s["kappa_cap"] for s in stages}
    variables |= {
        "mainsteps": a.mainsteps,
        "dt": TIMESTEP,
        "shortsteps": GAMERS_SHORT_STEPS,
        "shortdamp": GAMERS_SHORT_DAMP,
        "maindamp": GAMERS_MAIN_DAMP,
        "fenesteps": GAMERS_FENE_STEPS,
        "l0": GAMERS_QUARTIC_L0,
    }
    last = {"kappa": kappa, "damp": GAMERS_SHORT_DAMP}
    record = {
        "source": "Metcalfe, Szukalo and Webb, J. Chem. Theory Comput. 22, 441 "
        "(2026), section 3.2.2, eqs. 15-18. Our choices (the paper is silent): "
        "Langevin with fix nve/limit in place of GJF, Gamma = 5 on the full-WCA "
        "and FENE stages, tables, neighbour settings, mainsteps (the paper's "
        "value by default); see gamers.in",
        "timestep": TIMESTEP,
        "max_displacement": 0.05,
        "mainsteps": a.mainsteps,
        "capped_stages": stages,
        "wca_stage": last | {"steps": GAMERS_SHORT_STEPS},
        "fene_stage": last | {"steps": GAMERS_FENE_STEPS},
        "quartic_bond_r0": GAMERS_QUARTIC_L0,
        "kappa_zero_limit": kappa == 0,
    }
    return variables, record


def svaneborg2016(rep: Path, kappa: float, a: argparse.Namespace) -> ProtocolFiles:
    """Write the svaneborg2016.in table; return its LAMMPS variables and record.

    A warning is printed if kappa is outside -1 <= kappa <= 2.5, where
    kappa_fc is valid.

    Parameters
    ----------
    rep : Path
        Replica directory.
    kappa : float
        Bending constant of the replica, k_B T.
    a : argparse.Namespace
        Parsed command line (main); mainsteps is used.

    Returns
    -------
    variables : dict[str, Any]
        LAMMPS variables for protocol_vars.in.
    record : dict[str, Any]
        The "protocol_parameters" entry of seeds.json.

    Raises
    ------
    ValidationError
        If a.mainsteps < 1.

    Examples
    --------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     variables, record = svaneborg2016(
    ...         Path(tmp), 1.0, argparse.Namespace(mainsteps=1000)
    ...     )
    ...     tables = [path.name for path in Path(tmp).iterdir()]
    >>> tables
    ['capped_wca_U0_5.table']
    >>> round(variables["kappa_fc"], 3)
    1.107
    """
    if a.mainsteps < 1:
        raise ValidationError(f"mainsteps must be at least 1, got {a.mainsteps}")
    _warn_outside_range(kappa, "kappa_fc (Svaneborg et al. 2016, eq. 10)")
    u0 = 5
    rc = float(cap_radius(u0))
    (rep / f"capped_wca_U0_{u0}.table").write_text(capped_table(rc))
    kappa_fc = 0.298 + 0.722 * kappa + 0.099 * kappa**2 - 0.012 * kappa**3
    record = {
        "source": "Svaneborg et al., Phys. Rev. E 94, 032502 (2016); our "
        "choices: mainsteps, minimizer",
        "timestep": TIMESTEP,
        "damp": SVANEBORG_DAMP,
        "U0": u0,
        "r_c": rc,
        "kappa_fc": kappa_fc,
        "mainsteps": a.mainsteps,
        "warmup_steps": SVANEBORG_WARMUP_STEPS,
        "quartic_bond_r0": SVANEBORG_QUARTIC_L0,
        "minimizer": "cg, etol 1e-6, ftol 1e-8, maxiter 10000, maxeval 100000",
    }
    variables = {
        "kappa_fc": kappa_fc,
        "mainsteps": a.mainsteps,
        "dt": TIMESTEP,
        "damp": SVANEBORG_DAMP,
        "warmupsteps": SVANEBORG_WARMUP_STEPS,
        "l0": SVANEBORG_QUARTIC_L0,
    }
    return variables, record


def add_13_bonds(rep: Path, min_r13: float) -> tuple[int, float]:
    r"""Write initial_auhl.data: initial.data plus a type-2 bond per angle.

    Each angle (i, i + 1, i + 2) gets one bond (i, i + 2).

    Parameters
    ----------
    rep : Path
        Replica directory with initial.data (as build_melt writes it).
    min_r13 : float
        Smallest allowed i / i + 2 distance, sigma.

    Returns
    -------
    n_13 : int
        Number of bonds added.
    r13 : float
        Smallest i / i + 2 distance in the cell, sigma.

    Raises
    ------
    ValidationError
        If initial.data has more than one bond type, two angles share their
        end beads, or an i / i + 2 distance is below min_r13 (a freely jointed
        cell).

    Examples
    --------
    One straight chain of three beads, one sigma apart:

    >>> import tempfile
    >>> from polyequil.melts.cell.build_melt import write_data
    >>> cell = np.array([[[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [3.0, 1.0, 1.0]]])
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     write_data(Path(tmp) / "initial.data", cell, 10.0)
    ...     n_13, r13 = add_13_bonds(Path(tmp), 0.9)
    ...     lines = (Path(tmp) / "initial_auhl.data").read_text().splitlines()
    >>> n_13, r13
    (1, 2.0)
    >>> lines[3], lines[6], lines[lines.index("Bonds") + 4]
    ('3 bonds', '2 bond types', '3 2 1 3')
    """
    lines = (rep / "initial.data").read_text().rstrip("\n").split("\n")

    def count(what: str) -> tuple[int, int]:
        (i,) = [i for i, ln in enumerate(lines[:20]) if ln.endswith(f" {what}")]
        return i, int(lines[i].split()[0])

    (i_bonds, n_bonds), (_, n_angles) = map(count, ("bonds", "angles"))
    i_types, n_types = count("bond types")
    if n_types != 1:
        raise ValidationError(
            f"{rep}/initial.data must have one bond type, has {n_types}"
        )
    x, _, cell = read_cell(rep / "initial.data")
    ends = cell.topology.angles[:, [0, 2]]
    if len(np.unique(np.sort(ends, axis=1), axis=0)) != n_angles:
        raise ValidationError("initial.data: two angles share their end beads")
    r13 = float(np.min(np.linalg.norm(x[ends[:, 0]] - x[ends[:, 1]], axis=1)))
    if r13 < min_r13:
        raise ValidationError(
            f"{rep}: beads i and i + 2 start {r13:.3f} sigma apart, inside the "
            f"full WCA core they keep in auhl2003.in (--min-r13 {min_r13:g}). "
            "Build the cell with --start-kuhn-length (--angle-distribution "
            "fixed or cone; polyequil-kg and build_melt)."
        )
    lines[i_bonds] = f"{n_bonds + n_angles} bonds"
    lines[i_types] = "2 bond types"
    last = lines.index("Bonds") + 2 + n_bonds
    lines[last:last] = [
        f"{n_bonds + k + 1} 2 {i + 1} {j + 1}" for k, (i, j) in enumerate(ends)
    ]
    (rep / "initial_auhl.data").write_text("\n".join(lines) + "\n")
    return n_angles, r13


def auhl2003(rep: Path, kappa: float, a: argparse.Namespace) -> ProtocolFiles:
    r"""Write the auhl2003.in tables and data file; return variables and record.

    Parameters
    ----------
    rep : Path
        Replica directory.
    kappa : float
        Bending constant of the replica, k_B T.
    a : argparse.Namespace
        Parsed command line (main); min_r13, n_stages, r_fc_end,
        pushoff_time, dt and gamma are used.

    Returns
    -------
    variables : dict[str, Any]
        LAMMPS variables for protocol_vars.in.
    record : dict[str, Any]
        The "protocol_parameters" entry of seeds.json.

    Raises
    ------
    ValidationError
        If initial.data has more than one bond type, two angles share their
        end beads, an i / i + 2 distance is below a.min_r13 (a freely
        jointed cell), a.n_stages < 1, a.pushoff_time, a.dt or a.gamma is not
        positive, or a.r_fc_end is outside (0, 2^(1/6)).

    Examples
    --------
    One straight chain of three beads, pushed off in two stages:

    >>> import tempfile
    >>> from polyequil.melts.cell.build_melt import write_data
    >>> cell = np.array([[[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [3.0, 1.0, 1.0]]])
    >>> a = argparse.Namespace(
    ...     min_r13=0.9, n_stages=2, r_fc_end=0.8, pushoff_time=12.0, dt=0.012,
    ...     gamma=0.5,
    ... )
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     write_data(Path(tmp) / "initial.data", cell, 10.0)
    ...     variables, record = auhl2003(Path(tmp), 1.5, a)
    ...     files = sorted(path.name for path in Path(tmp).iterdir())
    >>> files[:2], files[2:]
    (['auhl_capped.table', 'auhl_wca13.table'], ['initial.data', 'initial_auhl.data'])
    >>> variables
    {'nstages': 2, 'stagesteps': 500, 'dt': 0.012, 'damp': 2.0}
    >>> [round(r, 4) for r in record["r_fc"]]
    [0.9612, 0.8]
    """
    if a.n_stages < 1 or not min(a.pushoff_time, a.dt, a.gamma) > 0.0:
        raise ValidationError(
            f"need n_stages >= 1 and pushoff_time, dt, gamma > 0, got {a.n_stages}, "
            f"{a.pushoff_time}, {a.dt}, {a.gamma}"
        )
    if not 0.0 < a.r_fc_end < WCA_CUTOFF:
        raise ValidationError(f"r_fc_end must be in (0, 2^(1/6)), got {a.r_fc_end}")
    n_13, r13 = add_13_bonds(rep, a.min_r13)
    # Full WCA between beads i and i + 2, as a bond table.
    r = np.linspace(0.5, 3.0, 25001)
    inside = r < WCA_CUTOFF
    u, f = np.where(inside, wca(r), 0.0), np.where(inside, -dwca(r), 0.0)
    rows = "".join(f"{i + 1} {r[i]} {u[i]} {f[i]}\n" for i in range(len(r)))
    (rep / "auhl_wca13.table").write_text(f"WCA\nN {len(r)}\n\n{rows}")
    # r_fc schedule: linear, stage s = 1 .. n_stages, ending at r_fc_end.
    r_start = WCA_CUTOFF
    s = np.arange(1, a.n_stages + 1)
    r_fc = [float(v) for v in r_start + (a.r_fc_end - r_start) * s / a.n_stages]
    (rep / "auhl_capped.table").write_text(
        "\n".join(capped_table(rc, f"RFC_{i + 1}") for i, rc in enumerate(r_fc))
    )
    stage_steps = round(a.pushoff_time / a.n_stages / a.dt)
    variables = {
        "nstages": a.n_stages,
        "stagesteps": stage_steps,
        "dt": a.dt,
        "damp": 1.0 / a.gamma,
    }
    record = {
        "source": "Auhl et al., J. Chem. Phys. 119, 12718 (2003), sec. VI.B: "
        "r_fc from 2^(1/6) to 0.8 over 5000 tau, full WCA for i / i+2, "
        "FENE k = 30, R0 = 1.5; our choices: schedule, n_stages, timestep, "
        "gamma, bending, bonded pairs uncapped, the i / i+2 bond table",
        "r_fc_schedule": "linear, one table per stage of equal duration",
        "r_fc_start": r_start,
        "r_fc": r_fc,
        "n_stages": a.n_stages,
        "steps_per_stage": stage_steps,
        "timestep": a.dt,
        "pushoff_time_requested": a.pushoff_time,
        "pushoff_time": a.n_stages * stage_steps * a.dt,
        "gamma": a.gamma,
        "damp": 1.0 / a.gamma,
        "bending": "target kappa throughout",
        "n_13_bonds": n_13,
        "min_r13_initial": r13,
        "after": "full WCA for all pairs, then production",
    }
    return variables, record


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _same_kind(argument: FloatOrArray, values: FloatArray) -> FloatOrArray:
    """Return values as a float if the argument was a number, else as an array."""
    return float(values) if np.ndim(argument) == 0 else values


def _warn_outside_range(kappa: float, what: str) -> None:
    """Warn on stderr if kappa is outside the range the fits were made for."""
    low, high = KAPPA_RANGE
    if not low <= kappa <= high:
        print(
            f"warning: kappa = {kappa:g} is outside {low:g} <= kappa <= {high:g}, "
            f"the range of the Kremer-Grest fits behind {what}",
            file=sys.stderr,
            flush=True,
        )


# ============================================================
# __main__
# ============================================================

PROTOCOLS = {
    "gamers.in": gamers,
    "svaneborg2016.in": svaneborg2016,
    "auhl2003.in": auhl2003,
}


def main() -> None:
    """Write the protocol's files into the replica directory."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "rep", type=Path, help="replica directory (initial.data, seeds.json)"
    )
    ap.add_argument("protocol", choices=PROTOCOLS)
    ap.add_argument(
        "--mainsteps",
        type=int,
        default=1_000_000,
        help="main force-capped stage, steps (gamers.in, svaneborg2016.in)",
    )
    g = ap.add_argument_group("auhl2003.in (the paper's values)")
    g.add_argument("--pushoff-time", type=float, default=5000.0, help="tau")
    g.add_argument("--r-fc-end", type=float, default=0.8, help="last r_fc, sigma")
    g = ap.add_argument_group("auhl2003.in (our choices, not in the paper)")
    g.add_argument("--n-stages", type=int, default=50, help="r_fc tables")
    g.add_argument("--dt", type=float, default=0.012, help="timestep, tau")
    g.add_argument("--gamma", type=float, default=0.5, help="Langevin friction")
    g.add_argument(
        "--min-r13",
        type=float,
        default=0.9,
        help="refuse cells whose i / i + 2 distances start below this, sigma",
    )
    a = ap.parse_args()

    seeds_path = a.rep / "seeds.json"
    seeds = json.loads(seeds_path.read_text())
    try:
        variables, record = PROTOCOLS[a.protocol](a.rep, seeds["kappa"], a)
    except ValueError as error:  # e.g. a freely jointed cell for auhl2003.in
        raise SystemExit(str(error)) from error
    (a.rep / "protocol_vars.in").write_text(
        f"# {a.protocol}: written by make_protocol, recorded in seeds.json\n"
        + "".join(f"variable {k} index {v!r}\n" for k, v in variables.items())
    )
    seeds |= {"protocol": a.protocol, "protocol_parameters": record}
    write_json(seeds_path, seeds)
    print(f"{a.rep}: {a.protocol} files written", flush=True)


if __name__ == "__main__":
    main()
