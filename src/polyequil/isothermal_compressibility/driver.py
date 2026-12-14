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
bulk modulus K and kappa_T = 1 / K; error bars come from the spread across
parents (estimate.kappa_T_from_response).

The set says how it was run. The model, the temperature, the timestep and
the damping time of the thermostat are read from the set's own records
(polyequil.melts.runset), and the runs include the forcefield.in the
production included: a Kremer-Grest set is at T = 1 with timestep 0.01, a
set of another model at the temperature and --timestep of its thermal
history. A set with several temperatures (a stepwise history has one
production per step) is measured at one of them per invocation: --temperature
names it, and without it the command lists the temperatures and stops. --dt
and --ktheta need not be given; a value other than the set's timestep or
recorded stiffness is refused (--ktheta is needed only for replicas whose
seeds.json records no kappa). A set is refused if a directory in it is named
rep<anything but digits>, and if the path of a file the runs read contains
white space, which LAMMPS cannot take. Replicas whose production is not
finished are not measured; the command prints which. The
mean kinetic temperature of the runs is compared with the production's: a
difference of more than 2 % (conventions.RESPONSE_TEMPERATURE_TOLERANCE) is
printed and recorded, and no number is changed for it.

Glassy and late-window kappa_T (docs/design.md section 3, item 3;
prototype). The same fit is made over two windows of the same logs: an early
one, --glassy-window T0 T1 (rows with T0 <= t < T1 after the density step;
default 10 to 50 tau, a [PILOT] default), where the branches of one frame
still share its structure, gives the glassy kappa_T; the late one
(t >= --discard) gives the value reported as before, under the same keys. A
relaxation between them is detected (relaxation_status "relaxation_detected:
...", with a WARNING that the pooled value is a late-window value) if the
two windows, or the late window's two halves, differ by a paired t over
parents at the level of the age test. Otherwise the status is
"no_relaxation_detected", which is not evidence that the melt relaxed: a
glass whose relaxation is much slower than the run sits on its plateau in
both windows and reads the same, and detectable_relative_difference says
how large a glassy/late difference the test could have seen. With fewer than
4 parents, or windows that overlap (T1 > --discard), the status is
"not_tested: ..."; an early window that starts inside the late one is
refused. A run that ends before the early window gives a glassy record
"not_measured" with the reason. Both values are reported, each labelled;
which one enters X_rho below T_g is the user's choice and must be named.
--glassy-window is an analysis option: it changes no run, is not recorded in
options.json, and the window used is in kappa_T.json (glassy.window_tau).

NPT cross-check (prototype, opt-in). With --npt-time TAU, each parent's frame
at the last age also runs npt.in: constant pressure (fix nph, Nose-Hoover/MTK
with damping time --npt-damping, default 10 tau as stage.in, and the
production's Langevin thermostat), at the mean pressure of that parent's own
eps = 0 response run, for max(--discard, 5 x --npt-damping) + TAU; a TAU that
keeps fewer than 10 log rows is refused. kappa_T = <dV^2> / (T <V>) of each
run, with the finite-run bias of the variance corrected and its own standard
error (fluctuation.kappa_T_from_volume), is compared with the response
values of the same parents by a paired t: the verdict is "consistent",
"inconsistent" or, below 4 parents, "inconclusive", with the ratio, its
error and the smallest difference the test could see. It is a cross-check
only: it never changes a reported kappa_T; a disagreement, a large
finite-run bias or an unreadable NPT log is printed as a WARNING. The NPT
runs of one --npt-time and --npt-damping are in
OUT/rep<NNN>/age<step>/npt_t<TAU>_p<damping>/, with the pressure each was
started at (target_pressure.txt), so other NPT options make other runs and
leave the response runs alone. A re-run without --npt-time names the NPT
runs it does not report.

Ages. A melt that is still relaxing is measured in the state S(k) is taken
from, as Hopkins, Stillinger and Torquato (Phys. Rev. E 86, 021505, 2012)
and Marcotte, Stillinger and Torquato (J. Chem. Phys. 138, 12A508, 2013) do:
the response runs branch off the trajectory at the age t. For a
Kremer-Grest set t is the time since the end of the preparation, where its
production starts. For a set with a thermal history t is the time since the
start of the production at the temperature measured, which follows the
switch-on and the constant-pressure stages and begins with the rescaling to
the set's mean volume: not the time since the melt was prepared (AGES_SINCE,
recorded as ages_since). --ages takes times in tau (the nearest dumped frame
is used and reported)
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
the temperature, the options (the timestep is options.dt), kappa_T per
parent and age, per age, pooled, the consistency test, the comparison of the
runs' mean kinetic temperature with the production's (temperature_check),
and per parent and age the checks: densities, mean pressures and kinetic
temperatures with their offsets from the
production's temperature, the pressure drift (second half minus first half
of the kept rows, and the means of the two halves, pressure_halves), the
mean pressure over the glassy window (pressure_glassy) and the two-point
kappa_T at each strain, which must agree with the fit; and glassy,
relaxation_status, relaxation_test, window_t, window_t_per_age, drift_t,
detectable_relative_difference, glassy_minus_late and npt (see above).
kappa_T.json is strict JSON, schema 3 (KAPPA_T_SCHEMA; 3 only adds keys to
2): a t of an age against the last that is infinite (a nonzero difference
that is the same in every parent to rounding) is written as null, with
t_against_last_age_status saying "+inf: ..." or "-inf: ..." beside it; a
null t is never agreement of the ages (ages_consistent is then false), so
read its status; window_t, window_t_per_age, drift_t and the t of the NPT
check are written the same way. A kappa_T.json of before (no schema) wrote
the token Infinity there.
Re-running skips finished runs and repeats the analysis. A set keeps the
options of its first invocation: OUT/options.json, written before the first
run with the model and the temperature, and other options, another model or
another temperature are refused. A directory made before options.json
existed takes it from its kappa_T.json, where a file made before the model
and temperature were recorded is a Kremer-Grest one at T = 1; one with runs
and neither file is refused. A re-run removes the kappa_T.json of before
when it starts, so a set that then fails has none. One invocation at a time
works in OUT (OUT/.lock); a set whose OUT is in use is reported and the
next set measured.

A run is finished when its log.lammps ends with LAMMPS's closing line
("Total wall time") and its status.json records exit status 0. status.json
holds {"exit_status": null} from just before LAMMPS starts, so a run whose
end was not seen (the command killed) is never finished and is run again; a
non-zero status, or a status.json that cannot be read, is not finished
either; a run with no status.json was made before the file existed and is
judged by its log alone. On SIGTERM (what SLURM sends before a time limit)
the command stops the LAMMPS runs it started and exits with 143; the
signal reaches each run's whole process group, a wrapper's LAMMPS
included (mpirun passes it on to its ranks), and SIGINT, SIGHUP and SIGQUIT
stop the runs the same way
(DEFECTS.md D-125, D-245). Even a re-run that only repeats the analysis
needs --lammps to name a LAMMPS that is found.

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
    polyequil-kappa-t kg_runs/N50_k0.0_fjc --ages last --npt-time 2000
    polyequil-kappa-t --help

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import math
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np
from numpy.typing import NDArray

# ----- local -----
from polyequil._run import (
    SEED_STAGE,
    add_verbose_argument,
    checked_lammps,
    configure_logging,
    default_jobs,
    finished_run,
    finite_or_null,
    lammps_command,
    map_runs,
    output_lock,
    read_json,
    record_options,
    response_seed,
    run_lammps,
    stop_on_sigterm,
    temperature_check,
    temperature_offset,
    temperature_warning,
    write_json,
)
from polyequil.conventions import (
    KAPPA_T_FLUCTUATION,
    KAPPA_T_FLUCTUATION_CHECK,
    KAPPA_T_GLASSY,
    KAPPA_T_GLASSY_START,
    KAPPA_T_GLASSY_STOP,
    KAPPA_T_POOLING,
    KAPPA_T_RELAXATION_TEST,
    KAPPA_T_RESPONSE,
)
from polyequil.errors import FormatError, ValidationError
from polyequil.io.lammps import read_data, read_log
from polyequil.isothermal_compressibility.estimate import (
    AGE_SIGNIFICANCE,
    PooledCompressibility,
    WindowedCompressibility,
    bulk_modulus,
    kappa_T_from_response,
    kappa_T_windows,
    run_average,
)
from polyequil.isothermal_compressibility.fluctuation import (
    NPT_BLOCKS,
    NPT_MAX_CORRECTION,
    FluctuationCheck,
    compare_with_response,
    kappa_T_from_volume,
)
from polyequil.melts import runset
from polyequil.observables import block_standard_error

# ============================================================
# CONSTANTS
# ============================================================

HERE = Path(__file__).resolve().parent  # this directory: response.in, npt.in
RECORD = ("kappa_T", "kappa_T.json")  # a set's output folder and its last record
DEFAULT_AGES: tuple[str, ...] = ("first", "mid", "last")
DEFAULT_STRAINS: tuple[float, ...] = (0.01, 0.02)
DISCARD: float = 50.0  # tau dropped after the density step
BEAD_TIME: float = 1.0e7  # bead tau per run after the discard
MIN_RUN_TIME: float = 200.0  # tau
THERMO_EVERY: int = 10  # steps between logged pressures
MAX_STRAIN: float = 0.1
# The thermo columns of a response run's log that the fit reads (lower case).
THERMO_COLUMNS: tuple[str, ...] = ("time", "temp", "press", "density")
# The -var names the driver passes to response.in besides those of the
# model's force field (polyequil.melts.runset.forcefield_variables).
LAMMPS_VARIABLES: tuple[str, ...] = (
    "datafile", "dumpfile", "step", "eps", "lseed", "nsteps", "dt", "thermoevery",
    "temp", "tdamp",
)  # fmt: skip
# Options that change the result: recorded in options.json, with the state
# below, before the first run, and compared (D-039).
RECORDED_OPTIONS: tuple[str, ...] = (
    "ages", "strains", "run_time", "discard", "dt", "ktheta", "root_seed",
)  # fmt: skip
# What the set must agree on for an output directory to be used again, with
# what a kappa_T.json made before these were recorded stands for: every set
# was then Kremer-Grest at T = 1 (DEFECTS.md D-052). Read from kappa_T.json
# only in a directory made before options.json existed.
RECORDED_STATE: dict[str, object] = {
    "model": runset.KG,
    "temperature": runset.KG_TEMPERATURE,
}
# The NPT cross-check (docs/design.md section 3, item 3). The -var names
# npt.in takes besides the force field's: those of response.in without eps,
# with the barostat's pressure and damping time.
NPT_VARIABLES: tuple[str, ...] = (
    "datafile", "dumpfile", "step", "lseed", "nsteps", "dt", "thermoevery",
    "temp", "tdamp", "press", "pdamp",
)  # fmt: skip
# The thermo columns of an NPT run's log it reads: read_log lower-cases the
# header LAMMPS writes, and the keyword vol is headed "Volume" (D-226).
NPT_THERMO_COLUMNS: tuple[str, ...] = ("time", "temp", "press", "volume")
NPT_DAMPING: float = 10.0  # tau, stage.in's pdamp [PILOT]
NPT_DISCARD_DAMPINGS: float = 5.0  # NPT drops max(discard, this x pdamp) [PILOT]
# The strain index in an NPT run's seed key: no strain index reaches it.
NPT_SEED_INDEX: int = 2**31
# In an NPT run's folder: the pressure it was started at, so that the record
# states that and not a value recomputed from a response log redone since.
TARGET_PRESSURE = "target_pressure.txt"
# The checks' keys kappa_T_windows takes, in its order after the strains.
WINDOW_KEYS: tuple[str, ...] = (
    "density", "pressure_glassy", "pressure", "pressure_halves",
)  # fmt: skip
SEED_SCHEME = (
    "numpy SeedSequence(root_seed, spawn_key=(replica number, step, strain "
    f"index)); an NPT run's strain index is NPT_SEED_INDEX = {NPT_SEED_INDEX}, "
    "which no strain index reaches" + SEED_STAGE
)
# Of kappa_T.json; 1 (unrecorded) could hold Infinity (D-084); 3 adds the
# glassy window, the relaxation status and the NPT cross-check to 2, whose
# keys keep their meaning, so a reader of 2 reads 3.
KAPPA_T_SCHEMA = 3
# The status of an infinite t_against_last_age, after its sign (finite_or_null).
AGE_T_INFINITE = (
    "the difference from the last age is nonzero and the same in every parent "
    "to rounding (spread below estimate.ROUNDING_FLOOR times the largest kappa_T)"
)
# The status of an infinite window_t or drift_t, after its sign (finite_or_null).
WINDOW_T_INFINITE = (
    "the difference of the windows is nonzero and the same in every parent to rounding"
)
DRIFT_T_INFINITE = (
    "the difference of the halves is nonzero and the same in every parent to rounding"
)
NPT_T_INFINITE = (
    "the difference from the response is nonzero and the same in every parent "
    "to rounding"
)
# What the ages (ages_tau) are counted from: without and with a thermal history.
AGES_SINCE: dict[bool, str] = {
    False: "the end of the preparation",
    True: "the start of the production at this temperature",
}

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
        A seed LAMMPS accepts, in [1, MAX_SEED]
        (:func:`polyequil._run.response_seed`).

    Raises
    ------
    ValidationError
        If an argument is not an integer of at least 0.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.driver import langevin_seed
    >>> langevin_seed(1, 2, 500, 3)
    347471017
    >>> langevin_seed(1, 3, 2000, 2) != langevin_seed(1, 3, 2000, 2, stage=0)
    True
    """
    return response_seed(root_seed, (replica, step, strain_index), stage)


def run_directory(out: Path, replica: str, step: int, strain: float) -> Path:
    """Return the directory of one response run under the output directory."""
    return out / replica / f"age{step}" / f"eps{strain:+g}"


def npt_directory(
    out: Path, replica: str, step: int, npt_time: float, npt_damping: float
) -> Path:
    """Return the directory of one parent's NPT run under the output directory.

    Named by the run's options (D-229), so that NPT runs of other options are
    other runs and are never taken for these: ``npt_t<time>_p<damping>``,
    each written with ``repr``, which tells every two floats apart.

    Examples
    --------
    >>> from polyequil.isothermal_compressibility.driver import npt_directory
    >>> npt_directory(Path("out"), "rep000", 1000, 2000.0, 10.0).as_posix()
    'out/rep000/age1000/npt_t2000_p10'
    """
    name = f"npt_t{_number(npt_time)}_p{_number(npt_damping)}"
    return out / replica / f"age{step}" / name


def _number(value: float) -> str:
    """Return a float as a folder name takes it: repr, without a trailing .0."""
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


def analyse(
    out: Path,
    replicas: Sequence[str],
    steps: Sequence[int],
    strains: Sequence[float],
    *,
    discard: float,
    glassy_window: Sequence[float] | None = None,
) -> tuple[PooledCompressibility, list[dict[str, Any]]]:
    r"""Return kappa_T of the parents at their ages from the finished runs' logs.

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
    glassy_window : Sequence[float], optional
        (start, stop) of the early window, tau; if given, each check also
        holds ``pressure_glassy``, the mean pressure over it per strain
        (None for a run with fewer than two rows in it).

    Returns
    -------
    tuple[PooledCompressibility, list[dict[str, Any]]]
        kappa_T from
        :func:`~polyequil.isothermal_compressibility.estimate.kappa_T_from_response`,
        whose ``per_parent`` has shape (len(replicas), len(steps)), and one record of
        checks per parent and age: ``replica``, ``step``, ``density``,
        ``pressure``, ``temperature``, ``pressure_halves`` (the means of the
        first and the second half of the kept rows) and ``pressure_drift``
        (second minus first) per strain, ``kappa_t`` from the fit, and
        ``two_point_kappa_t`` per symmetric pair of strains.

    Raises
    ------
    ValidationError
        If a run is not finished, 0 is not among the strains, a two-point
        bulk modulus is 0, or
        :func:`~polyequil.isothermal_compressibility.estimate.run_average`
        or :func:`~polyequil.isothermal_compressibility.estimate.kappa_T_from_response`
        rejects the logged values, or there are fewer than two replicas.
    FormatError
        If a log has no thermo block, or lacks a column the fit reads
        (``THERMO_COLUMNS``).

    Examples
    --------
    Logs of two parents of an ideal gas at T = 1 (P = rho), for which
    kappa_T = 1 / rho0:

    >>> import tempfile
    >>> from polyequil.isothermal_compressibility.driver import analyse, run_directory
    >>> strains = [-0.01, 0.0, 0.01]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     for replica in ("rep000", "rep001"):
    ...         for strain in strains:
    ...             rho = 0.85 * (1.0 + strain)
    ...             run = run_directory(Path(tmp), replica, 0, strain)
    ...             run.mkdir(parents=True)
    ...             rows = "".join(f"{i} {i}.0 1.0 {rho} {rho}\n" for i in range(3))
    ...             head = "Step Time Temp Press Density\n"
    ...             text = head + rows + "Total wall time: 0:00:01\n"
    ...             _ = (run / "log.lammps").write_text(text)
    ...     replicas = ["rep000", "rep001"]
    ...     result, checks = analyse(Path(tmp), replicas, [0], strains, discard=0.0)
    >>> round(float(result.per_parent[0, 0]) * 0.85, 4)
    1.0
    >>> [round(value, 4) for value in checks[0]["density"]]
    [0.8415, 0.85, 0.8585]
    """
    if 0.0 not in strains:
        raise ValidationError("the strains must include 0, the reference run")
    shape = (len(replicas), len(steps), len(strains))
    density, pressure = np.empty(shape), np.empty(shape)
    checks = []
    for r, replica in enumerate(replicas):
        for a, step in enumerate(steps):
            runs = [run_directory(out, replica, step, strain) for strain in strains]
            record = _fit_runs(runs, strains, discard, glassy_window)
            density[r, a], pressure[r, a] = record["density"], record["pressure"]
            checks.append({"replica": replica, "step": int(step), **record})
    result = kappa_T_from_response(strains, density, pressure)
    for check, kappa in zip(checks, result.per_parent.ravel(), strict=True):
        check["kappa_t"] = float(kappa)
    return result, checks


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _finished(run: Path) -> bool:
    """Return whether LAMMPS finished the run (D-240, D-241).

    The shared rule, polyequil._run.finished_run: the log ends with LAMMPS's
    closing line and status.json records exit status 0 (or none, for a run
    made before the status was kept).
    """
    return finished_run(run)


def _fit_runs(
    runs: Sequence[Path],
    strains: Sequence[float],
    discard: float,
    glassy_window: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Return the run means and the checks of one parent at one age."""
    means = [_run_means(run, discard, glassy_window) for run in runs]
    density = [mean["density"] for mean in means]
    pressure = [mean["pressure"] for mean in means]
    reference = density[list(strains).index(0.0)]
    two_point = []
    for i, strain in enumerate(strains):
        if strain > 0.0 and -strain in strains:
            pair = [list(strains).index(-strain), i]
            modulus = bulk_modulus(
                [density[j] for j in pair],
                [pressure[j] for j in pair],
                reference_density=reference,
                degree=1,
            )
            if modulus == 0.0:  # D-146
                raise ValidationError(
                    f"{runs[i].parent}: the two-point bulk modulus at strain "
                    f"+-{strain:g} is 0 (the pressure does not change with the "
                    "density), so kappa_T is not defined"
                )
            two_point.append(1.0 / modulus)
    halves = [mean["halves"] for mean in means]
    record = {
        "density": density,
        "pressure": pressure,
        "temperature": [mean["temperature"] for mean in means],
        "pressure_drift": [second - first for first, second in halves],
        "two_point_kappa_t": two_point,
        "pressure_halves": halves,
    }
    if glassy_window is not None:
        record["pressure_glassy"] = [mean["glassy"] for mean in means]
    return record


def _thermo(run: Path, columns: Sequence[str]) -> dict[str, Any]:
    """Return the thermo block of a finished run's log; raise if it lacks a column."""
    if not _finished(run):
        raise ValidationError(f"{run}: the run is not finished")
    thermo = read_log(run / "log.lammps")
    missing = [name for name in columns if name not in thermo]
    if missing:  # D-146
        raise FormatError(
            f"{run / 'log.lammps'}: no thermo column {', '.join(missing)}"
        )
    return thermo


def _run_means(
    run: Path, discard: float, glassy_window: Sequence[float] | None
) -> dict[str, Any]:
    """Return the means of one response run over its windows.

    ``glassy`` is None where the early window holds fewer than two rows.
    """
    thermo = _thermo(run, THERMO_COLUMNS)
    time, press = thermo["time"], thermo["press"]
    means: dict[str, Any] = {
        "density": float(thermo["density"][-1]),
        "pressure": run_average(time, press, discard=discard),
        "temperature": run_average(time, thermo["temp"], discard=discard),
    }
    kept = press[time >= discard]
    half = kept.size // 2
    means["halves"] = [float(kept[:half].mean()), float(kept[half:].mean())]
    if glassy_window is not None:
        start, stop = glassy_window
        rows = np.count_nonzero((time >= start) & (time < stop))
        means["glassy"] = (
            run_average(time, press, discard=start, until=stop) if rows >= 2 else None
        )
    return means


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
        help="ages to branch from: times in tau since the start of the "
        "production measured (for Kremer-Grest the end of the preparation; "
        "nearest frame), or first, mid, last (default: first mid last)",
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
        help="bending stiffness; must be the set's (default: kappa in "
        "seeds.json; needed only for replicas that record none)",
    )  # fmt: skip
    ap.add_argument("--root-seed", type=int, default=20261209)
    _add_check_options(ap)
    # ----- how it is run -----
    ap.add_argument(
        "--out", type=Path,
        help="output directory; one set only (default: <set>/kappa_T, and "
        "<set>/kappa_T/T<temperature> for a set with a thermal history)",
    )  # fmt: skip
    ap.add_argument(
        "--lammps", default="lmp",
        help="LAMMPS command; may include a launcher, e.g. 'mpirun -np 4 lmp'",
    )  # fmt: skip
    ap.add_argument(
        "--jobs", type=int,
        help="simultaneous LAMMPS runs (default: one per core)",
    )  # fmt: skip
    add_verbose_argument(ap)
    return ap


def _add_check_options(ap: argparse.ArgumentParser) -> None:
    """Add the options of the glassy window and the NPT cross-check."""
    ap.add_argument(
        "--glassy-window", nargs=2, type=float, metavar=("T0", "T1"),
        help="early window [T0, T1) of the logs, tau after the density step, "
        "whose fit is the glassy kappa_T; T0 must be below --discard. Not in "
        "options.json, so another window re-analyses the same runs; recorded "
        "in kappa_T.json as glassy.window_tau (default: "
        f"{KAPPA_T_GLASSY_START:g} {KAPPA_T_GLASSY_STOP:g}, a pilot default)",
    )  # fmt: skip
    ap.add_argument(
        "--npt-time", type=float, default=0.0,
        help="tau of one constant-pressure run per parent at the last age, "
        "after its discard, for the volume-fluctuation cross-check (default: "
        "0, none)",
    )  # fmt: skip
    ap.add_argument(
        "--npt-damping", type=float,
        help="damping time of the barostat, tau; used only with --npt-time "
        f"(default: {NPT_DAMPING:g}, a pilot default)",
    )  # fmt: skip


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
    if a.ktheta is not None and not math.isfinite(a.ktheta):
        ap.error(f"--ktheta must be finite, got {a.ktheta}")
    if a.jobs is not None and a.jobs < 1:
        ap.error(f"--jobs must be at least 1, got {a.jobs}")
    if a.out is not None and len(a.sets) > 1:
        ap.error("--out names one directory; give one set, or leave it out")
    a.lammps = checked_lammps(ap, a.lammps)  # runs start in their own dirs (D-107)
    _check_window_and_npt(ap, a)


def _check_window_and_npt(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Stop with a usage error for a glassy window or NPT options that cannot be run.

    The default window is not refused for starting inside a short late
    window: it is then reported as overlapping, or as not measured (D-231).
    """
    if a.glassy_window is not None:
        error = _window_error(a.glassy_window, a.discard)
        if error is not None:
            ap.error(error)
    if not (math.isfinite(a.npt_time) and a.npt_time >= 0.0):
        ap.error(f"--npt-time must be finite and at least 0, got {a.npt_time}")
    if a.npt_damping is None:
        return
    if not a.npt_time:
        print("--npt-damping is ignored without --npt-time", file=sys.stderr)
    if not (math.isfinite(a.npt_damping) and a.npt_damping > 0.0):
        ap.error(f"--npt-damping must be positive and finite, got {a.npt_damping}")


def _window_error(window: Sequence[float], discard: float) -> str | None:
    """Return why a glassy window cannot be used with this discard, or None (D-231)."""
    start, stop = window
    if not (math.isfinite(stop) and 0.0 <= start < stop):  # also refuses NaN
        return f"--glassy-window needs 0 <= T0 < T1, both finite, got {list(window)}"
    if start >= discard:
        return (
            f"--glassy-window starts at {start:g} tau, inside the late window "
            f"(t >= --discard = {discard:g}): it would test a window against itself"
        )
    return None


def _windows_overlap(window: Sequence[float], discard: float) -> bool:
    """Return whether the glassy window [T0, T1) reaches into t >= discard (D-231)."""
    return bool(window[1] > discard)


def _productions(a: argparse.Namespace, set_dir: Path) -> list[runset.Production]:
    """Return the set's finished productions with the files a run starts from.

    Raises ValidationError unless there are two or more, or if a start file
    is missing or LAMMPS cannot take its path.
    """
    found = runset.productions(set_dir, a.temperature)
    if len(found) < 2:
        raise ValidationError(
            f"{set_dir}: {len(found)} finished replica(s) ({runset.RESTART} in the "
            "production's directory); error bars need at least 2"
        )
    for production in found:
        for path in _start_files(production):
            if not path.exists():
                raise ValidationError(f"{path} is missing")
    return found


def _start_files(production: runset.Production) -> tuple[Path, Path]:
    """Return the data file (topology) and the dump (frames) of a production.

    Absolute paths; raises ValidationError if LAMMPS cannot take one.
    """
    return (
        runset.lammps_path(production.replica / "initial.data"),
        runset.lammps_path(production.directory / "traj.lammpstrj"),
    )


def _plan(a: argparse.Namespace, set_dir: Path) -> dict[str, Any]:
    """Return what to run for one set: parents, frame steps, strains, run length."""
    found = _productions(a, set_dir)
    first = found[0]
    timestep = runset.timestep(found, a.dt)
    chosen = [
        select_steps(dump_steps(_start_files(p)[1]), timestep, a.ages) for p in found
    ]
    if any(steps != chosen[0] for steps in chosen):
        raise ValidationError(
            f"{set_dir}: the replicas' frames give different steps for ages "
            f"{a.ages}: {chosen}"
        )
    n_beads = read_data(_start_files(first)[0]).topology.n_beads
    run_time = a.run_time if a.run_time is not None else default_run_time(n_beads)
    strains = sorted({0.0, *a.strains, *(-s for s in a.strains)})
    ktheta = runset.kappa(found, a.ktheta)
    options = {
        "ages": list(a.ages), "strains": strains, "run_time": run_time,
        "discard": a.discard, "dt": timestep, "ktheta": ktheta,
        "root_seed": a.root_seed,
    }  # fmt: skip
    out = runset.output_directory(set_dir / "kappa_T", first)
    damping = NPT_DAMPING if a.npt_damping is None else a.npt_damping
    npt_discard = max(a.discard, NPT_DISCARD_DAMPINGS * damping)
    _check_npt_rows(a.npt_time, timestep)
    return {
        "out": (a.out or out).resolve(),
        "lammps": a.lammps,
        "glassy_window": list(
            a.glassy_window or (KAPPA_T_GLASSY_START, KAPPA_T_GLASSY_STOP)
        ),
        "npt": {
            "npt_time": a.npt_time,
            "npt_damping": damping,
            "discard": npt_discard,
            "nsteps": round((npt_discard + a.npt_time) / timestep),
        },
        "productions": found,
        "unfinished": runset.unfinished_note(set_dir, a.temperature),
        # read here, so that a set whose force field cannot be run is refused
        "forcefield": [
            runset.forcefield_variables(p, ktheta, {*LAMMPS_VARIABLES, *NPT_VARIABLES})
            for p in found
        ],
        "model": first.model,
        "temperature": first.temperature,
        "ages_since": AGES_SINCE[first.stage is not None],
        "steps": chosen[0],
        "n_beads": n_beads,
        "nsteps": round((a.discard + run_time) / timestep),
        "options": options,
    }


def _check_npt_rows(npt_time: float, timestep: float) -> None:
    """Refuse an --npt-time whose kept rows are fewer than the blocks (D-229)."""
    if not npt_time:
        return
    rows = math.floor(npt_time / (THERMO_EVERY * timestep) + 1e-9) + 1
    if rows < NPT_BLOCKS:
        raise ValidationError(
            f"--npt-time {npt_time:g} keeps {rows} logged volumes (one every "
            f"{THERMO_EVERY} steps of {timestep:g} tau); the variance's error "
            f"needs {NPT_BLOCKS} blocks: give a longer --npt-time"
        )


def _record_options(plan: dict[str, Any]) -> None:
    """Write options.json before the first run, or refuse other options (D-039).

    The record holds ``RECORDED_OPTIONS`` and ``RECORDED_STATE``. In an
    output directory made before options.json existed, the options are first
    compared with those of its kappa_T.json (:func:`_legacy_options`), so
    that the runs already there are kept only under their own options; one
    with runs and neither file is refused, since nothing says how its runs
    were made (D-148). A refused invocation records nothing.
    """
    options = plan["options"] | {name: plan[name] for name in RECORDED_STATE}
    path = plan["out"] / "options.json"
    if not path.exists():
        old = plan["out"] / "kappa_T.json"
        legacy = _legacy_options(old)
        runs = sorted(p.name for p in plan["out"].glob("rep*") if p.is_dir())
        if legacy is None and runs:
            raise ValidationError(
                f"{plan['out']} holds runs ({', '.join(runs)}) of unknown options: "
                "neither options.json nor kappa_T.json records them; use another "
                "--out, or remove them"
            )
        legacy = legacy or {}
        # an option the old file lacks was not compared then, nor now
        changed = {k: (v, options[k]) for k, v in legacy.items() if v != options[k]}
        if changed:
            raise ValidationError(
                f"{old} was made with other options (recorded, now): {changed}; "
                "use another --out"
            )
    record_options(path, options)


def _legacy_options(path: Path) -> dict[str, Any] | None:
    """Return the options a kappa_T.json of before options.json records.

    None if there is no such file. Absent model and temperature are
    ``RECORDED_STATE``'s (D-052); absent options are left out. The file may
    hold the token Infinity (D-084), which Python reads. Raises
    ValidationError for a file that is not a readable JSON object with
    options (D-050).
    """
    if not path.exists():
        return None
    record = read_json(path)
    if record is None or not isinstance(record.get("options"), dict):
        raise ValidationError(
            f"{path}: not a readable JSON object with the options of the runs; "
            "use another --out, or remove the file if the runs beside it were "
            "made with the present options"
        )
    recorded = record["options"]
    return {name: recorded[name] for name in RECORDED_OPTIONS if name in recorded} | {
        name: record.get(name, default) for name, default in RECORDED_STATE.items()
    }


def _commands(
    a: argparse.Namespace, plan: dict[str, Any]
) -> list[tuple[Path, list[str]]]:
    """Return (directory, LAMMPS command) of every run that is not finished."""
    options = plan["options"]
    todo = []
    pairs = zip(plan["productions"], plan["forcefield"], strict=True)
    for production, forcefield in pairs:
        datafile, dumpfile = _start_files(production)
        assert not set(forcefield) & set(LAMMPS_VARIABLES), "refused in _plan"
        for step in plan["steps"]:
            for s, strain in enumerate(options["strains"]):
                parent = production.replica.name
                run = run_directory(plan["out"], parent, step, strain)
                if _finished(run):
                    continue
                values = {
                    "datafile": datafile, "dumpfile": dumpfile,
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
                command = lammps_command(
                    a.lammps, HERE / "response.in", values | forcefield
                )
                todo.append((run, command))
    return todo


def _npt_commands(plan: dict[str, Any]) -> list[tuple[Path, list[str]]]:
    """Return (directory, LAMMPS command) of every NPT run that is not finished.

    One run per parent, from its frame at the last age, at the mean pressure
    of its eps = 0 response run there (:func:`_response_pressure`), written
    to ``TARGET_PRESSURE`` in the run's folder; none unless --npt-time is
    positive.
    """
    npt, options = plan["npt"], plan["options"]
    if not npt["npt_time"]:
        return []
    step = plan["steps"][-1]
    todo = []
    pairs = zip(plan["productions"], plan["forcefield"], strict=True)
    for production, forcefield in pairs:
        run = _npt_run(plan, production.replica.name)
        if _finished(run):
            continue
        datafile, dumpfile = _start_files(production)
        target = _response_pressure(plan, production.replica.name)
        run.mkdir(parents=True, exist_ok=True)
        (run / TARGET_PRESSURE).write_text(f"{target!r}\n")
        values = {
            "datafile": datafile, "dumpfile": dumpfile, "step": step,
            "lseed": langevin_seed(
                options["root_seed"], production.number, step, NPT_SEED_INDEX,
                production.stage,
            ),
            "nsteps": npt["nsteps"], "dt": repr(options["dt"]),
            "thermoevery": THERMO_EVERY,
            "temp": repr(production.temperature),
            "tdamp": repr(production.damping),
            "press": repr(target),
            "pdamp": repr(npt["npt_damping"]),
        }  # fmt: skip
        assert tuple(values) == NPT_VARIABLES, "one value per variable"
        assert not set(forcefield) & set(NPT_VARIABLES), "refused in _plan"
        command = lammps_command(plan["lammps"], HERE / "npt.in", values | forcefield)
        todo.append((run, command))
    return todo


def _npt_run(plan: dict[str, Any], replica: str) -> Path:
    """Return the folder of a parent's NPT run under this plan's options."""
    npt = plan["npt"]
    return npt_directory(
        plan["out"], replica, plan["steps"][-1], npt["npt_time"], npt["npt_damping"]
    )


def _response_pressure(plan: dict[str, Any], replica: str) -> float:
    """Return the mean pressure of a parent's eps = 0 response run at the last age.

    The same mean as the check's ``pressure`` (``options.discard``).
    """
    run = run_directory(plan["out"], replica, plan["steps"][-1], 0.0)
    thermo = _thermo(run, THERMO_COLUMNS)
    return run_average(
        thermo["time"], thermo["press"], discard=plan["options"]["discard"]
    )


def _run(task: tuple[Path, list[str]]) -> bool:
    """Run one LAMMPS command in its directory; return whether it finished."""
    run, command = task
    return run_lammps(run, command) == 0 and _finished(run)


def _run_set(
    set_dir: Path, plan: dict[str, Any], todo: list[tuple[Path, list[str]]], jobs: int
) -> bool:
    """Run one set's unfinished runs and analyse it; return whether it succeeded.

    The response runs first, then the NPT runs if any are asked for (they
    start at the response runs' pressure), then the analysis. A run that
    failed or an analysis that refuses the logs is reported on stderr,
    naming the set (D-145), and the next set is still measured. The
    kappa_T.json of an earlier invocation is removed first, so that it does
    not outlive a failure to replace it (D-149).
    """
    (plan["out"] / "kappa_T.json").unlink(missing_ok=True)
    if plan["unfinished"]:
        print(plan["unfinished"], flush=True)
    total = len(plan["productions"]) * len(plan["steps"])
    total *= len(plan["options"]["strains"])
    print(
        f"{set_dir}: {total} runs of {plan['nsteps']} steps "
        f"({len(plan['productions'])} parents, T = {plan['temperature']:g}, "
        f"steps {plan['steps']}, strains "
        f"{plan['options']['strains']}); {len(todo)} to run, {jobs} at a time",
        flush=True,
    )
    if not _run_all(set_dir, todo, jobs):
        return False
    _note_npt_left_out(plan)
    try:
        if plan["npt"]["npt_time"] and not _run_npt(
            set_dir, plan, _npt_commands(plan), jobs
        ):
            return False
        _report(plan)
    except (ValidationError, FormatError, OSError) as exc:
        print(f"{set_dir}: {exc}", file=sys.stderr, flush=True)
        return False
    return True


def _note_npt_left_out(plan: dict[str, Any]) -> None:
    """Print a note if finished NPT runs are left out of this analysis."""
    if plan["npt"]["npt_time"]:
        return
    found = sorted(
        {p.name for p in plan["out"].glob("rep*/age*/npt_*") if _finished(p)}
    )
    if found:
        print(
            f"NOTE: NPT runs ({', '.join(found)}) are not analysed without "
            "--npt-time: the record holds no cross-check",
            flush=True,
        )


def _run_all(set_dir: Path, todo: list[tuple[Path, list[str]]], jobs: int) -> bool:
    """Run the commands, jobs at a time; report on stderr if any failed."""
    done = map_runs(_run, todo, jobs)
    if not all(done):
        print(
            f"{set_dir}: {done.count(False)} run(s) FAILED",
            file=sys.stderr,
            flush=True,
        )
    return all(done)


def _run_npt(
    set_dir: Path, plan: dict[str, Any], todo: list[tuple[Path, list[str]]], jobs: int
) -> bool:
    """Say what the NPT runs are, run the unfinished ones; return whether all ran."""
    print(
        f"{set_dir}: {len(plan['productions'])} NPT runs of {plan['npt']['nsteps']} "
        f"steps (cross-check, step {plan['steps'][-1]}); {len(todo)} to run, "
        f"{jobs} at a time",
        flush=True,
    )
    return _run_all(set_dir, todo, jobs)


def _report(plan: dict[str, Any]) -> None:
    """Analyse the finished runs of one set; write kappa_T.json and print it."""
    options = plan["options"]
    names = [production.replica.name for production in plan["productions"]]
    result, checks = analyse(
        plan["out"], names, plan["steps"], options["strains"],
        discard=options["discard"], glassy_window=plan["glassy_window"],
    )  # fmt: skip
    ages = [step * options["dt"] for step in plan["steps"]]
    windows = _windows(checks, options["strains"], plan["glassy_window"])
    record = {
        "schema": KAPPA_T_SCHEMA,
        "quantity": KAPPA_T_RESPONSE,
        "pooling": KAPPA_T_POOLING,
        "model": plan["model"],
        "temperature": plan["temperature"],
        "options": options,
        "seed_scheme": SEED_SCHEME,
        "n_beads": plan["n_beads"],
        "parents": names,
        "parent_count": result.parent_count,
        "ages_tau": ages,
        "ages_since": plan["ages_since"],
        "steps": plan["steps"],
        "kappa_t_by_parent_and_age": result.per_parent.tolist(),
        "per_age": _per_age(result),
        "pooled": _pooled(result),
        "ages_consistent": result.consistent,
        "age_significance": AGE_SIGNIFICANCE,
        "temperature_check": _check_temperatures(checks, plan["temperature"]),
        **_glassy_record(windows, plan["glassy_window"], options["discard"]),
        "npt": _npt_record(plan, result, windows),
        "checks": checks,
    }
    write_json(plan["out"] / "kappa_T.json", record, strict=True)
    _print_report(record, result)


def _windows(
    checks: list[dict[str, Any]], strains: Sequence[float], window: Sequence[float]
) -> WindowedCompressibility | str:
    """Return the glassy and late-window kappa_T, or why the glassy one is not measured.

    ``checks`` are :func:`analyse`'s, parent by parent with the ages inside.
    """
    short = [c for c in checks if None in c["pressure_glassy"]]
    if short:
        return (
            f"fewer than two log rows in [{window[0]:g}, {window[1]:g}) tau after the "
            f"density step in {len(short)} of {len(checks)} parents and ages (e.g. "
            f"{short[0]['replica']} at step {short[0]['step']}); the runs are "
            "shorter, or the window is narrower than the logging interval"
        )
    try:
        return kappa_T_windows(
            strains,
            *(_stacked(checks, strains, key) for key in WINDOW_KEYS),
        )
    except ValidationError as exc:
        return f"the fit over the glassy window failed: {exc}"


def _stacked(
    checks: list[dict[str, Any]], strains: Sequence[float], key: str
) -> NDArray[np.float64]:
    """Return one key of the checks as an array (parents, ages, strains, ...)."""
    parents = len({check["replica"] for check in checks})
    values = np.array([check[key] for check in checks], dtype=np.float64)
    shape = (parents, len(checks) // parents, len(strains))
    return values.reshape(shape + values.shape[2:])


def _glassy_record(
    windows: WindowedCompressibility | str, window: Sequence[float], discard: float
) -> dict[str, Any]:
    """Return the glassy window's keys of kappa_T.json (schema 3).

    An infinite t is null with its sign and reason in its ``_status`` key
    (D-084), as ``t_against_last_age``. Windows that overlap are not tested
    (D-231), though the glassy value is reported.
    """
    base = {"window_tau": list(window), "definition": KAPPA_T_GLASSY, "pilot": True}
    if isinstance(windows, str):
        return {
            "glassy": {"status": "not_measured", "reason": windows, **base},
            "relaxation_status": "not_tested: the glassy window was not measured",
            "relaxation_test": KAPPA_T_RELAXATION_TEST,
            "window_t": None, "window_t_status": "not_tested",
            "window_t_per_age": None, "window_t_per_age_status": "not_tested",
            "drift_t": None, "drift_t_status": "not_tested",
            "detectable_relative_difference": None, "glassy_minus_late": None,
        }  # fmt: skip
    glassy = windows.glassy
    status = windows.relaxation_status
    if _windows_overlap(window, discard):
        status = (
            f"not_tested: the windows overlap (the glassy window ends at "
            f"{window[1]:g} tau, after the discard, {discard:g} tau)"
        )
    window_t, window_status = finite_or_null(windows.window_t, WINDOW_T_INFINITE)
    drift_t, drift_status = finite_or_null(windows.drift_t, DRIFT_T_INFINITE)
    per_age = [finite_or_null(t, WINDOW_T_INFINITE) for t in windows.window_t_per_age]
    return {
        "glassy": {
            "status": "measured", **base,
            "kappa_t_by_parent_and_age": glassy.per_parent.tolist(),
            "per_age": _per_age(glassy),
            "pooled": _pooled(glassy),
            "ages_consistent": glassy.consistent,
        },
        "relaxation_status": status,
        "relaxation_test": KAPPA_T_RELAXATION_TEST,
        "window_t": window_t, "window_t_status": window_status,
        "window_t_per_age": [value for value, _ in per_age],
        "window_t_per_age_status": [why for _, why in per_age],
        "drift_t": drift_t, "drift_t_status": drift_status,
        "detectable_relative_difference": windows.detectable,
        "glassy_minus_late": {
            "value": float(windows.difference.value),
            "standard_error": float(windows.difference.error),
        },
    }  # fmt: skip


def _pooled(result: PooledCompressibility) -> dict[str, float]:
    """Return a pooled kappa_T and its standard error as JSON."""
    return {
        "kappa_t": float(result.pooled.value),
        "standard_error": float(result.pooled.error),
    }


def _npt_record(
    plan: dict[str, Any],
    result: PooledCompressibility,
    windows: WindowedCompressibility | str,
) -> dict[str, Any]:
    """Return the NPT cross-check's key of kappa_T.json (schema 3).

    Each parent's NPT kappa_T against its response kappa_T at the last age,
    of the late window and, when measured, of the glassy one. Logs that
    cannot be read give ``"status": "failed"`` with the reason: the check
    never changes a reported kappa_T.
    """
    npt = plan["npt"]
    if not npt["npt_time"]:
        return {"status": "not_requested"}
    names = [production.replica.name for production in plan["productions"]]
    head = {
        "definition": KAPPA_T_FLUCTUATION, "check": KAPPA_T_FLUCTUATION_CHECK,
        "pilot": True, "npt_time": npt["npt_time"], "npt_damping": npt["npt_damping"],
        "discard": npt["discard"], "step": plan["steps"][-1],
        "age_tau": plan["steps"][-1] * plan["options"]["dt"],
        "blocks": NPT_BLOCKS, "max_correction": NPT_MAX_CORRECTION,
    }  # fmt: skip
    try:
        parents = [_npt_parent(plan, name) for name in names]
    except (ValidationError, FormatError) as exc:
        return {"status": "failed", "reason": str(exc), **head}
    kappa = [parent["kappa_t"] for parent in parents]
    late = compare_with_response(kappa, result.per_parent[:, -1])
    glassy = (
        {"status": "not_measured"}
        if isinstance(windows, str)
        else _check_record(
            compare_with_response(kappa, windows.glassy.per_parent[:, -1])
        )
    )
    return {
        "status": "measured", **head,
        "per_parent": parents,
        "pooled": {
            "kappa_t": float(late.fluctuation.value),
            "standard_error": float(late.fluctuation.error),
        },
        "all_bias_small": all(parent["bias_small"] for parent in parents),
        "against_late": _check_record(late),
        "against_glassy": glassy,
    }  # fmt: skip


def _npt_parent(plan: dict[str, Any], replica: str) -> dict[str, Any]:
    """Return one parent's NPT kappa_T and the checks of its run.

    The means are over t >= the NPT discard; the temperature's through
    run_average, which refuses a value that is not finite (D-228).
    ``target_pressure`` is the pressure the run was given, and
    ``response_pressure`` that of the eps = 0 response log now.
    """
    run = _npt_run(plan, replica)
    thermo = _thermo(run, NPT_THERMO_COLUMNS)
    discard = plan["npt"]["discard"]
    temperature = run_average(thermo["time"], thermo["temp"], discard=discard)
    kept = thermo["time"] >= discard
    fluctuation = kappa_T_from_volume(thermo["volume"][kept], plan["temperature"])
    pressure = block_standard_error(thermo["press"][kept], NPT_BLOCKS)
    return {
        "replica": replica,
        "kappa_t": fluctuation.kappa_t,
        "kappa_t_standard_error": fluctuation.kappa_t_standard_error,
        "mean_volume": fluctuation.mean_volume,
        "variance": fluctuation.variance,
        "correction": fluctuation.correction,
        "bias_small": fluctuation.bias_small,
        "target_pressure": _read_target(run),
        "response_pressure": _response_pressure(plan, replica),
        "pressure": float(pressure.value),
        "pressure_standard_error": float(pressure.error),
        "temperature": temperature,
    }


def _read_target(run: Path) -> float:
    """Return the pressure an NPT run was started at, from its TARGET_PRESSURE."""
    path = run / TARGET_PRESSURE
    try:
        return float(path.read_text())
    except (OSError, ValueError) as exc:
        raise FormatError(f"{path}: no target pressure ({exc})") from exc


def _check_record(check: FluctuationCheck) -> dict[str, Any]:
    """Return one comparison of the NPT and the response kappa_T as JSON."""
    t, status = finite_or_null(check.t, NPT_T_INFINITE)
    return {
        "difference": float(check.difference.value),
        "difference_standard_error": float(check.difference.error),
        "t": t,
        "t_status": status,
        "verdict": check.verdict,
        "ratio": check.ratio,
        "ratio_standard_error": check.ratio_error,
        "detectable_relative_difference": check.detectable,
    }


def _per_age(result: PooledCompressibility) -> dict[str, Any]:
    """Return kappa_T per age and the t of each age against the last, as JSON.

    An infinite t is null, with its sign and reason at the same place in
    ``t_against_last_age_status`` (D-084); a finite one has a null status.
    """
    encoded = [finite_or_null(t, AGE_T_INFINITE) for t in result.age_t]
    return {
        "kappa_t": result.per_age.value.tolist(),
        "standard_error": result.per_age.error.tolist(),
        "t_against_last_age": [value for value, _ in encoded],
        "t_against_last_age_status": [status for _, status in encoded],
    }


def _check_temperatures(
    checks: list[dict[str, Any]], temperature: float
) -> dict[str, Any]:
    """Add each run's temperature offset to the checks; return the set's check.

    ``temperature_offset`` of a parent and age is (logged mean kinetic
    temperature - the production's) / the production's, per strain; the
    set's check is polyequil._run.temperature_check over all runs. Nothing
    else is changed: an offset beyond the tolerance is reported, not
    corrected.
    """
    logged = []
    for check in checks:
        logged += check["temperature"]
        check["temperature_offset"] = [
            temperature_offset(value, temperature) for value in check["temperature"]
        ]
    return temperature_check(logged, temperature)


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
    warning = temperature_warning(record["temperature_check"])
    if warning:
        print(f"  {warning}; see temperature_offset under checks", flush=True)
    for line in _window_lines(record) + _npt_lines(record):
        print(f"  {line}", flush=True)


def _window_lines(record: dict[str, Any]) -> list[str]:
    """Return the lines of the report on the glassy window and the status."""
    glassy = record["glassy"]
    start, stop = glassy["window_tau"]
    if glassy["status"] != "measured":
        return [f"glassy: no value ({glassy['reason']})"]
    pooled = glassy["pooled"]
    status = record["relaxation_status"]
    verdict, _, why = status.partition(": ")
    lines = [
        f"glassy ({start:g} to {stop:g} tau after the step, pilot window): kappa_T "
        f"= {pooled['kappa_t']:.5f} +/- {pooled['standard_error']:.5f}; "
        f"{verdict.replace('_', ' ')}"
        + (f" ({why})" if verdict == "not_tested" else "")
    ]
    if verdict == "no_relaxation_detected":
        lines[0] += (
            " (a difference of "
            f"{record['detectable_relative_difference']:.0%} would have been; a "
            "glass on its plateau also detects none)"
        )
    if verdict == "relaxation_detected":
        lines.append(
            f"WARNING: relaxation was detected between the windows ({why}): the "
            "pooled kappa_T is a late-window value, not the relaxed response"
        )
    return lines


def _npt_lines(record: dict[str, Any]) -> list[str]:
    """Return the lines of the report on the NPT cross-check."""
    npt = record["npt"]
    if npt["status"] == "not_requested":
        return []
    if npt["status"] == "failed":
        return [f"WARNING: the NPT cross-check failed: {npt['reason']}"]
    check = npt["against_late"]
    lines = [
        f"NPT cross-check: kappa_T = {npt['pooled']['kappa_t']:.5f} +/- "
        f"{npt['pooled']['standard_error']:.5f}, {check['ratio']:.2f} +/- "
        f"{check['ratio_standard_error']:.2f} times the late window's, "
        f"{check['verdict']} (kappa_T unchanged)"
    ]
    against = {"late-window": check, "glassy": npt["against_glassy"]}
    differ = [n for n, c in against.items() if c.get("verdict") == "inconsistent"]
    if differ:
        lines.append(
            f"WARNING: the NPT cross-check differs from the {' and the '.join(differ)} "
            f"kappa_T (paired t test at level {AGE_SIGNIFICANCE})"
        )
    if not npt["all_bias_small"]:
        lines.append(
            "WARNING: the finite-run bias of an NPT variance is not small "
            f"(correction above {NPT_MAX_CORRECTION}): the run is too short for "
            "its volume's correlation time; see npt.per_parent"
        )
    return lines


# ============================================================
# __main__
# ============================================================


def main(argv: Sequence[str] | None = None) -> None:
    """Run the unfinished response runs of every set, then analyse each set."""
    ap = _parser()
    a = ap.parse_args(argv)
    configure_logging(a.verbose)
    _check_values(ap, a)
    jobs = a.jobs or default_jobs()
    failed = False
    with stop_on_sigterm():  # SLURM's warning stops the runs too (D-125)
        for set_dir in a.sets:
            with ExitStack() as held:
                try:
                    plan = _plan(a, set_dir)
                except (ValidationError, FormatError, OSError) as exc:
                    ap.error(str(exc))
                try:
                    # the lock first: a second invocation records nothing (D-040)
                    held.enter_context(output_lock(plan["out"]))
                except ValidationError as exc:
                    # a folder in use is not a usage error: go on (D-147)
                    print(f"{set_dir}: {exc}", file=sys.stderr, flush=True)
                    failed = True
                    continue
                try:
                    _record_options(plan)
                except (ValidationError, FormatError, OSError) as exc:
                    ap.error(str(exc))
                failed |= not _run_set(set_dir, plan, _commands(a, plan), jobs)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
