"""
Measure the isothermal compressibility of finished run sets of the melt models.

kappa_T is the response side of the density index X_rho = S0 / (rho T
kappa_T) - 1 (``docs/design.md`` sections 1 and 3, item 3), so it is measured
as a response: the slope of the pressure against the density, from short NVT
runs, never from fluctuations.

For every replica (parent) of a run set made by polyequil-kg, polyequil-grest
or polyequil-hsu-kremer whose production is finished, and for every
requested age, this command reads the parent's frame at that age and runs
response.in at the densities rho0 (1 + eps), eps = 0 and +-each strain: the
box and the beads are rescaled affinely, then the melt runs with the force
field, integrator, thermostat and timestep of production, logging the
pressure. For each parent and age, P is then fitted by a quadratic in
ln(rho / rho0) over the mean pressures after the transient; its slope is the
bulk modulus K and kappa_T = 1 / K (estimate.bulk_modulus). Error bars come
from the spread across parents (estimate.pool_ages).

The set says how it was run. The model, the temperature, the timestep and
the damping time of the thermostat are read from the set's own records
(polyequil.melts.runset), and the runs include the forcefield.in the
production included: a Kremer-Grest set is at T = 1 with timestep 0.01, a
set of another model at the temperature and --timestep of its thermal
history. A set with several temperatures (a stepwise history has one
production per step) is measured at one of them per invocation: --temperature
names it, and without it the command lists the temperatures and stops. --dt
need not be given; a value other than the set's timestep is refused. The
mean kinetic temperature of the runs is compared with the production's: a
difference of more than 2 % (conventions.RESPONSE_TEMPERATURE_TOLERANCE) is
printed and recorded, and no number is changed for it. What is measured is
the relaxed response: below the glass transition the runs are too short for
that, and the result there is neither the relaxed nor the glassy
compressibility of docs/design.md section 3, item 3.

Ages. A melt that is still relaxing is measured in the state S(k) is taken
from, as Hopkins, Stillinger and Torquato (Phys. Rev. E 86, 021505, 2012)
and Marcotte, Stillinger and Torquato (J. Chem. Phys. 138, 12A508, 2013) do:
the response runs branch off the trajectory at the age t since preparation.
--ages takes times in tau (the nearest dumped frame is used and reported)
and the words first, mid and last; the default is all three, where mid is
the frame nearest the geometric mean of the first positive frame time and
the last (the middle of the trajectory on a logarithmic time axis; our
choice). kappa_T is reported at each age and pooled over the ages: each
parent's values are averaged first, because the branches of one parent are
not independent. A paired t test of each age against the last tells whether
pooling is justified; if not, the command says so and the per-age values are
the ones to use. A response run lasts --discard + --run-time, so an age is
resolved no better than that.

Defaults, from a pilot of the Kremer-Grest model at T = 1, N = 50, 5000
beads, rho = 0.85 (K = 22.3, kappa_T = 0.0449 at k_theta = 0); they are not
tuned for another model or temperature, where the linear range, the
transient and the run length must be checked from the two-point values and
the pressure drift that are reported: strains of 1 and 2 % (the two-point value
at 4 % was within 0.3 % of the fit, so these are in the linear range, and the
pressure changes by 0.45 and 0.9 against a standard error near 0.002 per
run); 50 tau discarded (the overshoot after the affine step was gone within
10 tau); a run of 1e7 bead tau (2000 tau at 5000 beads), which gave kappa_T
of one parent to 0.2 %.

Output, in OUT (default <set>/kappa_T for a Kremer-Grest set and
<set>/kappa_T/T<temperature> for the others): one LAMMPS log per run in
OUT/rep<NNN>/age<step>/eps<strain>/, and OUT/kappa_T.json with the model,
the temperature and the timestep, kappa_T per parent and age, per age,
pooled, the consistency test, and per parent and age the checks: densities,
mean pressures and kinetic temperatures with their offsets from the
production's temperature, the pressure drift (second half minus first half
of the kept rows) and the two-point kappa_T at each strain, which must agree
with the fit. Re-running skips finished runs and repeats the analysis; a
set keeps the options of its first invocation (recorded in the JSON file),
and other options, another model or another temperature are refused.

Seeds. A run's Langevin seed follows from --root-seed, the parent's replica
number, the frame's step and the strain (SEED_SCHEME), and for a production
of a thermal history from the index of its stage: a replica that finishes
later changes no other replica's seeds (DEFECTS.md D-038).

Needs a LAMMPS executable with the MOLECULE package.

Usage:
    polyequil-kappa-t kg_runs/N50_k0.0_fjc
    polyequil-kappa-t kg_runs/N50_k0.0_fjc --ages 0 100 last
    polyequil-kappa-t kg_runs/N50_k* --strains 0.01 --run-time 4000 --jobs 8
    polyequil-kappa-t kg_runs/grest_N50_k1.5_fjc_stepwise_T0.4_P0 --temperature 0.6
    polyequil-kappa-t --help

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
import math
import shlex
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil._run import MAX_SEED, default_jobs, temperature_offset, write_json
from polyequil.conventions import (
    KAPPA_T_POOLING,
    KAPPA_T_RESPONSE,
    RESPONSE_TEMPERATURE_TOLERANCE,
)
from polyequil.errors import FormatError, ValidationError
from polyequil.io.lammps import read_data, read_log
from polyequil.isothermal_compressibility.estimate import (
    AGE_SIGNIFICANCE,
    PooledCompressibility,
    bulk_modulus,
    pool_ages,
    run_average,
)
from polyequil.melts import runset

# ============================================================
# CONSTANTS
# ============================================================

HERE = Path(__file__).resolve().parent  # this directory: response.in
DEFAULT_AGES: tuple[str, ...] = ("first", "mid", "last")
DEFAULT_STRAINS: tuple[float, ...] = (0.01, 0.02)
DISCARD: float = 50.0  # tau dropped after the density step
BEAD_TIME: float = 1.0e7  # bead tau per run after the discard
MIN_RUN_TIME: float = 200.0  # tau
THERMO_EVERY: int = 10  # steps between logged pressures
MAX_STRAIN: float = 0.1
# The -var names the driver passes to response.in besides those of the
# model's force field (polyequil.melts.runset.forcefield_variables).
LAMMPS_VARIABLES: tuple[str, ...] = (
    "datafile", "dumpfile", "step", "eps", "lseed", "nsteps", "dt", "thermoevery",
    "temp", "tdamp",
)  # fmt: skip
# Options that change the result: recorded in kappa_T.json and compared.
RECORDED_OPTIONS: tuple[str, ...] = (
    "ages", "strains", "run_time", "discard", "dt", "ktheta", "root_seed",
)  # fmt: skip
# What the set must agree on for an output directory to be used again.
RECORDED_STATE: tuple[str, ...] = ("model", "temperature")
SEED_SCHEME = (
    "numpy SeedSequence(root_seed, spawn_key=(replica number, step, strain "
    "index)), with the index of the stage in the thermal history appended for "
    "a model with a switch-on; first uint32 mod MAX_SEED, plus 1"
)

# ============================================================
# PUBLIC API
# ============================================================


def dump_steps(path: Path) -> list[int]:
    r"""Return the timestep of every frame of a LAMMPS text dump, in file order.

    Parameters
    ----------
    path : Path
        Dump file (``traj.lammpstrj``).

    Returns
    -------
    list[int]
        One step per ``ITEM: TIMESTEP`` record.

    Raises
    ------
    ValidationError
        If the file holds no frame or a frame's step is not an integer.
    OSError
        If the file cannot be read.

    Examples
    --------
    >>> import tempfile
    >>> from polyequil.isothermal_compressibility.driver import dump_steps
    >>> frames = [f"ITEM: TIMESTEP\n{step}\nITEM: ATOMS id\n1\n" for step in (0, 500)]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = Path(tmp) / "traj.lammpstrj"
    ...     _ = path.write_text("".join(frames))
    ...     dump_steps(path)
    [0, 500]
    """
    steps: list[int] = []
    with path.open() as file:
        for line in file:
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            text = next(file, "").strip()
            if not text.isdigit():
                raise ValidationError(f"{path}: frame step {text!r} is not an integer")
            steps.append(int(text))
    if not steps:
        raise ValidationError(f"{path}: no frame found")
    return steps


def select_steps(steps: Sequence[int], dt: float, ages: Sequence[str]) -> list[int]:
    """Return the frame steps to branch from, one per requested age, oldest last.

    Parameters
    ----------
    steps : Sequence[int]
        Steps of the dumped frames, in increasing order.
    dt : float
        Timestep of the trajectory, tau, so that a frame's age is step * dt.
    ages : Sequence[str]
        Each a time in tau (the nearest frame is taken) or one of ``first``,
        ``mid`` and ``last``; ``mid`` is the frame nearest the geometric mean
        of the first positive frame time and the last.

    Returns
    -------
    list[int]
        The chosen steps in increasing order, each once.

    Raises
    ------
    ValidationError
        If ``steps`` or ``ages`` is empty, ``dt`` is not positive and finite,
        or an age is not a word above or a finite time between the first and
        the last frame.

    Examples
    --------
    Frames every 5 tau; ``mid`` is the frame nearest sqrt(5 x 80) = 20 tau:

    >>> from polyequil.isothermal_compressibility.driver import select_steps
    >>> steps = list(range(0, 8001, 500))
    >>> select_steps(steps, 0.01, ["first", "mid", "last"])
    [0, 2000, 8000]
    >>> select_steps(steps, 0.01, ["12", "last"])
    [1000, 8000]
    """
    if not steps or not ages:
        raise ValidationError("need at least one frame and one age")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValidationError(f"dt must be positive and finite, got {dt}")
    times = np.asarray(steps, dtype=np.float64) * dt
    positive = times[times > 0.0]
    words = {
        "first": float(times[0]),
        "last": float(times[-1]),
        "mid": math.sqrt(positive[0] * times[-1]) if positive.size else times[0],
    }
    chosen: set[int] = set()
    for age in ages:
        try:
            target = words[age] if age in words else float(age)
        except ValueError:
            raise ValidationError(
                f"age {age!r} is neither a time in tau nor first, mid or last"
            ) from None
        if not times[0] <= target <= times[-1]:  # also refuses NaN
            raise ValidationError(
                f"age {age} is outside the trajectory ({times[0]:g} to "
                f"{times[-1]:g} tau)"
            )
        chosen.add(int(steps[int(np.argmin(np.abs(times - target)))]))
    return sorted(chosen)


def default_run_time(n_beads: int) -> float:
    """Return the default run length after the discard, tau: BEAD_TIME / n_beads.

    Never below ``MIN_RUN_TIME``; raises ``ValidationError`` unless
    ``n_beads`` is positive.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.driver import default_run_time
    >>> default_run_time(5000)
    2000.0
    """
    if n_beads < 1:
        raise ValidationError(f"n_beads must be positive, got {n_beads}")
    return max(MIN_RUN_TIME, BEAD_TIME / n_beads)


def langevin_seed(
    root_seed: int,
    replica: int,
    step: int,
    strain_index: int,
    stage: int | None = None,
) -> int:
    """Return the Langevin seed of one response run (``SEED_SCHEME``).

    Parameters
    ----------
    root_seed : int
        Root of the seeds (--root-seed), at least 0.
    replica : int
        The parent's replica number (the NNN of rep<NNN>), never its place
        among the finished replicas (DEFECTS.md D-038).
    step : int
        Step of the frame the run branches from.
    strain_index : int
        Index of the run's strain among the strains in increasing order.
    stage : int, optional
        Index of the production's stage in the thermal history, for a model
        with a switch-on; None (default) for Kremer-Grest.

    Returns
    -------
    int
        A seed LAMMPS accepts, in [1, MAX_SEED].

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.driver import langevin_seed
    >>> 1 <= langevin_seed(20261209, 3, 2000, 2) <= 900_000_000
    True
    >>> langevin_seed(1, 3, 2000, 2) != langevin_seed(1, 3, 2000, 2, stage=0)
    True
    """
    key: tuple[int, ...] = (replica, step, strain_index)
    if stage is not None:
        key += (stage,)
    state = np.random.SeedSequence(root_seed, spawn_key=key).generate_state(1)
    return int(state[0]) % MAX_SEED + 1


def run_directory(out: Path, replica: str, step: int, strain: float) -> Path:
    """Return the directory of one response run under the output directory."""
    return out / replica / f"age{step}" / f"eps{strain:+g}"


def analyse(
    out: Path,
    replicas: Sequence[str],
    steps: Sequence[int],
    strains: Sequence[float],
    *,
    discard: float,
) -> tuple[NDArray[np.float64], list[dict[str, Any]]]:
    r"""Return kappa_T of every parent at every age from the finished runs' logs.

    Parameters
    ----------
    out : Path
        Output directory holding the runs (:func:`run_directory`).
    replicas : Sequence[str]
        Names of the parents' directories, e.g. ``rep000``.
    steps : Sequence[int]
        Frame steps the runs branched from (the ages), oldest last.
    strains : Sequence[float]
        Density strains of the runs, in increasing order, 0 included.
    discard : float
        Transient to drop from each log, tau.

    Returns
    -------
    tuple[NDArray[np.float64], list[dict[str, Any]]]
        kappa_T with shape (len(replicas), len(steps)), and one record of
        checks per parent and age: ``replica``, ``step``, ``density``,
        ``pressure``, ``temperature`` and ``pressure_drift`` per strain,
        ``kappa_t`` from the fit, and ``two_point_kappa_t`` per symmetric
        pair of strains.

    Raises
    ------
    ValidationError
        If a run is not finished, 0 is not among the strains, or
        :func:`~polyequil.isothermal_compressibility.estimate.run_average`
        or :func:`~polyequil.isothermal_compressibility.estimate.bulk_modulus`
        rejects the logged values.
    FormatError
        If a log has no thermo block.

    Examples
    --------
    Logs of an ideal gas at T = 1 (P = rho), for which kappa_T = 1 / rho0:

    >>> import tempfile
    >>> from polyequil.isothermal_compressibility.driver import analyse, run_directory
    >>> strains = [-0.01, 0.0, 0.01]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     for strain in strains:
    ...         rho = 0.85 * (1.0 + strain)
    ...         run = run_directory(Path(tmp), "rep000", 0, strain)
    ...         run.mkdir(parents=True)
    ...         rows = "".join(f"{i} {i}.0 1.0 {rho} {rho}\n" for i in range(3))
    ...         text = "Step Time Temp Press Density\n" + rows + "Loop time of 1 s\n"
    ...         _ = (run / "log.lammps").write_text(text)
    ...     kappa, checks = analyse(Path(tmp), ["rep000"], [0], strains, discard=0.0)
    >>> round(float(kappa[0, 0]) * 0.85, 4)
    1.0
    >>> [round(value, 4) for value in checks[0]["density"]]
    [0.8415, 0.85, 0.8585]
    """
    if 0.0 not in strains:
        raise ValidationError("the strains must include 0, the reference run")
    kappa = np.empty((len(replicas), len(steps)))
    checks = []
    for r, replica in enumerate(replicas):
        for a, step in enumerate(steps):
            runs = [run_directory(out, replica, step, strain) for strain in strains]
            record = _fit_runs(runs, strains, discard)
            kappa[r, a] = record["kappa_t"]
            checks.append({"replica": replica, "step": int(step), **record})
    return kappa, checks


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _finished(run: Path) -> bool:
    """Return whether the run's LAMMPS log reached the end of the run."""
    log = run / "log.lammps"
    return log.exists() and "Loop time of" in log.read_text()


def _fit_runs(
    runs: Sequence[Path], strains: Sequence[float], discard: float
) -> dict[str, Any]:
    """Return kappa_T and the checks of one parent at one age."""
    density, pressure, temperature, drift = [], [], [], []
    for run in runs:
        if not _finished(run):
            raise ValidationError(f"{run}: the response run is not finished")
        thermo = read_log(run / "log.lammps")
        time, press = thermo["time"], thermo["press"]
        density.append(float(thermo["density"][-1]))
        pressure.append(run_average(time, press, discard=discard))
        temperature.append(run_average(time, thermo["temp"], discard=discard))
        kept = press[time >= discard]
        half = kept.size // 2
        drift.append(float(kept[half:].mean() - kept[:half].mean()))
    reference = density[list(strains).index(0.0)]
    modulus = bulk_modulus(density, pressure, reference_density=reference)
    two_point = []
    for i, strain in enumerate(strains):
        if strain > 0.0 and -strain in strains:
            pair = [list(strains).index(-strain), i]
            two_point.append(
                1.0
                / bulk_modulus(
                    [density[j] for j in pair],
                    [pressure[j] for j in pair],
                    reference_density=reference,
                    degree=1,
                )
            )
    return {
        "density": density,
        "pressure": pressure,
        "temperature": temperature,
        "pressure_drift": drift,
        "kappa_t": 1.0 / modulus,
        "two_point_kappa_t": two_point,
    }


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    ap = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n\n", 1)[0].strip(),
        epilog="The header of this module describes the protocol and its defaults.",
    )
    ap.add_argument(
        "sets", nargs="+", type=Path,
        help="run-set directories of polyequil-kg, polyequil-grest or "
        "polyequil-hsu-kremer (each holds rep<NNN>/)",
    )  # fmt: skip
    # ----- what is measured -----
    ap.add_argument(
        "--temperature", type=float,
        help="which of the set's temperatures to measure at; needed for a set "
        "with several (a stepwise history)",
    )  # fmt: skip
    ap.add_argument(
        "--ages", nargs="+", default=list(DEFAULT_AGES), metavar="AGE",
        help="ages to branch from: times since preparation in tau (nearest "
        "frame), or first, mid, last (default: first mid last)",
    )  # fmt: skip
    ap.add_argument(
        "--strains", nargs="+", type=float, default=list(DEFAULT_STRAINS),
        help="density strains eps; runs are at rho0 (1 +- eps) and at rho0 "
        "(default: 0.01 0.02)",
    )  # fmt: skip
    ap.add_argument(
        "--run-time", type=float,
        help="tau per run after the discard (default: 1e7 / beads, at least 200)",
    )  # fmt: skip
    ap.add_argument(
        "--discard", type=float, default=DISCARD,
        help="tau dropped after the density step (default: 50)",
    )  # fmt: skip
    ap.add_argument(
        "--dt", type=float,
        help="timestep, tau; must be the production's (default: the set's)",
    )  # fmt: skip
    ap.add_argument(
        "--ktheta", type=float,
        help="bending stiffness (default: kappa in seeds.json)",
    )  # fmt: skip
    ap.add_argument("--root-seed", type=int, default=20261209)
    # ----- how it is run -----
    ap.add_argument(
        "--out", type=Path,
        help="output directory (default: <set>/kappa_T; one set only)",
    )  # fmt: skip
    ap.add_argument(
        "--lammps", default="lmp",
        help="LAMMPS command; may include a launcher, e.g. 'mpirun -np 4 lmp'",
    )  # fmt: skip
    ap.add_argument(
        "--jobs", type=int,
        help="simultaneous LAMMPS runs (default: one per core)",
    )  # fmt: skip
    return ap


def _check_values(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Stop with a usage error for option values that cannot be run."""
    if any(not 0.0 < s <= MAX_STRAIN for s in a.strains):
        ap.error(f"--strains must be in (0, {MAX_STRAIN}], got {a.strains}")
    if len(set(a.strains)) != len(a.strains):
        ap.error(f"--strains repeats a value: {a.strains}")
    if not (math.isfinite(a.discard) and a.discard >= 0.0):
        ap.error(f"--discard must be finite and at least 0, got {a.discard}")
    if a.run_time is not None and not (math.isfinite(a.run_time) and a.run_time > 0):
        ap.error(f"--run-time must be positive and finite, got {a.run_time}")
    if a.dt is not None and not (math.isfinite(a.dt) and a.dt > 0.0):
        ap.error(f"--dt must be positive and finite, got {a.dt}")
    if a.jobs is not None and a.jobs < 1:
        ap.error(f"--jobs must be at least 1, got {a.jobs}")
    if a.out is not None and len(a.sets) > 1:
        ap.error("--out names one directory; give one set, or leave it out")


def _productions(a: argparse.Namespace, set_dir: Path) -> list[runset.Production]:
    """Return the set's finished productions with the files a run starts from.

    Raises ValidationError unless there are two or more, or if --dt is not
    the set's timestep.
    """
    found = runset.productions(set_dir, a.temperature)
    if len(found) < 2:
        raise ValidationError(
            f"{set_dir}: {len(found)} finished replica(s) (final.restart in the "
            "production's directory); error bars need at least 2"
        )
    for production in found:
        for path in _start_files(production):
            if not path.exists():
                raise ValidationError(f"{path} is missing")
    timestep = found[0].timestep
    if a.dt is not None and not math.isclose(a.dt, timestep, rel_tol=1e-12):
        raise ValidationError(
            f"{set_dir}: --dt {a.dt:g} is not the timestep of the production, "
            f"{timestep:g}; leave --dt out"
        )
    return found


def _start_files(production: runset.Production) -> tuple[Path, Path]:
    """Return the data file (topology) and the dump (frames) of a production."""
    return (
        production.replica / "initial.data",
        production.directory / "traj.lammpstrj",
    )


def _ktheta(a: argparse.Namespace, parents: Sequence[Path]) -> float:
    """Return the bending stiffness: --ktheta, or kappa of every seeds.json."""
    if a.ktheta is not None:
        return float(a.ktheta)
    values = set()
    for parent in parents:
        try:
            values.add(float(json.loads((parent / "seeds.json").read_text())["kappa"]))
        except (OSError, ValueError, KeyError, TypeError):
            raise ValidationError(
                f"{parent}/seeds.json gives no kappa; pass --ktheta"
            ) from None
    if len(values) != 1:
        raise ValidationError(f"the replicas differ in kappa: {sorted(values)}")
    return values.pop()


def _plan(a: argparse.Namespace, set_dir: Path) -> dict[str, Any]:
    """Return what to run for one set: parents, frame steps, strains, run length."""
    found = _productions(a, set_dir)
    first = found[0]
    chosen = [
        select_steps(dump_steps(_start_files(p)[1]), first.timestep, a.ages)
        for p in found
    ]
    if any(steps != chosen[0] for steps in chosen):
        raise ValidationError(
            f"{set_dir}: the replicas' frames give different steps for ages "
            f"{a.ages}: {chosen}"
        )
    n_beads = read_data(_start_files(first)[0]).topology.n_beads
    run_time = a.run_time if a.run_time is not None else default_run_time(n_beads)
    strains = sorted({0.0, *a.strains, *(-s for s in a.strains)})
    ktheta = _ktheta(a, [p.replica for p in found])
    options = {
        "ages": list(a.ages), "strains": strains, "run_time": run_time,
        "discard": a.discard, "dt": first.timestep, "ktheta": ktheta,
        "root_seed": a.root_seed,
    }  # fmt: skip
    out = set_dir / "kappa_T"
    if first.stage is not None:  # one output directory per temperature
        out /= first.directory.name
    return {
        "out": (a.out or out).resolve(),
        "productions": found,
        # read here, so that a set whose force field cannot be run is refused
        "forcefield": [runset.forcefield_variables(p, ktheta) for p in found],
        "model": first.model,
        "temperature": first.temperature,
        "steps": chosen[0],
        "n_beads": n_beads,
        "nsteps": round((a.discard + run_time) / first.timestep),
        "options": options,
    }


def _check_recorded(plan: dict[str, Any]) -> None:
    """Refuse options that differ from those kappa_T.json was first made with."""
    path = plan["out"] / "kappa_T.json"
    if not path.exists():
        return
    record = json.loads(path.read_text())
    recorded = record.get("options", {})
    changed = {
        name: (recorded[name], plan["options"][name])
        for name in RECORDED_OPTIONS
        if name in recorded and recorded[name] != plan["options"][name]
    }
    # absent from the files made when every set was Kremer-Grest at T = 1
    changed |= {
        name: (record[name], plan[name])
        for name in RECORDED_STATE
        if name in record and record[name] != plan[name]
    }
    if changed:
        raise ValidationError(
            f"{path} was made with other options (recorded, now): {changed}; "
            "use another --out"
        )


def _commands(
    a: argparse.Namespace, plan: dict[str, Any]
) -> list[tuple[Path, list[str]]]:
    """Return (directory, LAMMPS command) of every run that is not finished."""
    options = plan["options"]
    todo = []
    pairs = zip(plan["productions"], plan["forcefield"], strict=True)
    for production, forcefield in pairs:
        datafile, dumpfile = _start_files(production)
        for step in plan["steps"]:
            for s, strain in enumerate(options["strains"]):
                parent = production.replica.name
                run = run_directory(plan["out"], parent, step, strain)
                if _finished(run):
                    continue
                values = {
                    "datafile": datafile.resolve(), "dumpfile": dumpfile.resolve(),
                    "step": step, "eps": repr(strain),
                    "lseed": langevin_seed(
                        options["root_seed"], production.number, step, s,
                        production.stage,
                    ),
                    "nsteps": plan["nsteps"], "dt": repr(options["dt"]),
                    "thermoevery": THERMO_EVERY,
                    "temp": repr(production.temperature),
                    "tdamp": repr(production.damping),
                }  # fmt: skip
                assert tuple(values) == LAMMPS_VARIABLES, "one value per variable"
                command = [*shlex.split(a.lammps), "-in", str(HERE / "response.in")]
                command += ["-nocite", "-screen", "none", "-log", "log.lammps"]
                for name, value in (values | forcefield).items():
                    command += ["-var", name, str(value)]
                todo.append((run, command))
    return todo


def _run(task: tuple[Path, list[str]]) -> bool:
    """Run one LAMMPS command in its directory; return whether it finished."""
    run, command = task
    run.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(command, cwd=run, check=False)
    except OSError as exc:
        print(f"{run}: cannot start LAMMPS: {exc}", file=sys.stderr, flush=True)
        return False
    return _finished(run)


def _report(plan: dict[str, Any]) -> None:
    """Analyse the finished runs of one set; write kappa_T.json and print it."""
    options = plan["options"]
    names = [production.replica.name for production in plan["productions"]]
    kappa, checks = analyse(
        plan["out"], names, plan["steps"], options["strains"],
        discard=options["discard"],
    )  # fmt: skip
    result = pool_ages(kappa)
    ages = [step * options["dt"] for step in plan["steps"]]
    offset = _check_temperatures(checks, plan["temperature"])
    record = {
        "quantity": KAPPA_T_RESPONSE,
        "pooling": KAPPA_T_POOLING,
        "model": plan["model"],
        "temperature": plan["temperature"],
        "timestep": options["dt"],
        "options": options,
        "seed_scheme": SEED_SCHEME,
        "n_beads": plan["n_beads"],
        "parents": names,
        "parent_count": result.parent_count,
        "ages_tau": ages,
        "steps": plan["steps"],
        "kappa_t_by_parent_and_age": kappa.tolist(),
        "per_age": {
            "kappa_t": result.per_age.value.tolist(),
            "standard_error": result.per_age.error.tolist(),
            "t_against_last_age": list(result.age_t),
        },
        "pooled": {
            "kappa_t": float(result.pooled.value),
            "standard_error": float(result.pooled.error),
        },
        "ages_consistent": result.consistent,
        "age_significance": AGE_SIGNIFICANCE,
        "temperature_tolerance": RESPONSE_TEMPERATURE_TOLERANCE,
        "mean_temperature_offset": offset,
        "temperature_within_tolerance": abs(offset) <= RESPONSE_TEMPERATURE_TOLERANCE,
        "checks": checks,
    }
    write_json(plan["out"] / "kappa_T.json", record)
    _print_report(record, result)


def _check_temperatures(checks: list[dict[str, Any]], temperature: float) -> float:
    """Add each run's temperature offset to the checks; return that of their mean.

    ``temperature_offset`` of a parent and age is (logged mean kinetic
    temperature - the production's) / the production's, per strain. Nothing
    else is changed: an offset beyond the tolerance is reported, not
    corrected.
    """
    logged = []
    for check in checks:
        logged += check["temperature"]
        check["temperature_offset"] = [
            temperature_offset(value, temperature) for value in check["temperature"]
        ]
    return temperature_offset(float(np.mean(logged)), temperature)


def _print_report(record: dict[str, Any], result: PooledCompressibility) -> None:
    """Print kappa_T per age and pooled, and what the checks found."""
    ages = record["ages_tau"]
    for age, value, error, t in zip(
        ages, result.per_age.value, result.per_age.error, result.age_t, strict=True
    ):
        print(
            f"  age {age:g} tau: kappa_T = {value:.5f} +/- {error:.5f} (t = {t:+.1f})"
        )
    print(
        f"  pooled over {len(ages)} age(s), {result.parent_count} parents: "
        f"kappa_T = {float(result.pooled.value):.5f} +/- "
        f"{float(result.pooled.error):.5f}",
        flush=True,
    )
    if not result.consistent:
        print(
            "  WARNING: the ages differ (paired t test at level "
            f"{AGE_SIGNIFICANCE}); use the per-age values, not the pooled one",
            flush=True,
        )
    if not record["temperature_within_tolerance"]:
        print(
            "  WARNING: the mean kinetic temperature of the runs is "
            f"{record['mean_temperature_offset']:+.1%} off the production's, T = "
            f"{record['temperature']:g} (tolerance "
            f"{RESPONSE_TEMPERATURE_TOLERANCE:.0%}); see temperature_offset "
            "under checks",
            flush=True,
        )


# ============================================================
# __main__
# ============================================================


def main() -> None:
    """Run the unfinished response runs of every set, then analyse each set."""
    ap = _parser()
    a = ap.parse_args()
    _check_values(ap, a)
    jobs = a.jobs or default_jobs()
    failed = False
    for set_dir in a.sets:
        try:
            plan = _plan(a, set_dir)
            _check_recorded(plan)
        except (ValidationError, FormatError, OSError) as exc:
            ap.error(str(exc))
        todo = _commands(a, plan)
        total = len(plan["productions"]) * len(plan["steps"])
        total *= len(plan["options"]["strains"])
        print(
            f"{set_dir}: {total} runs of {plan['nsteps']} steps "
            f"({len(plan['productions'])} parents, T = {plan['temperature']:g}, "
            f"steps {plan['steps']}, strains "
            f"{plan['options']['strains']}); {len(todo)} to run, {jobs} at a time",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            done = list(pool.map(_run, todo))
        if not all(done):
            print(f"{set_dir}: {done.count(False)} run(s) FAILED", flush=True)
            failed = True
            continue
        _report(plan)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
