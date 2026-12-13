"""
The command ``polyequil``: what a trajectory holds, and its equilibration diagnostics.

The other commands (``polyequil-kg``, ``polyequil-kappa-t``, ...) run or read
LAMMPS run sets. This one works on trajectories alone::

    polyequil --version
    polyequil [-v] COMMAND ...      (-v: INFO log on stderr, -vv: DEBUG)
    polyequil info FILE.h5 [FILE.h5 ...] [--json [OUT]]
    polyequil convert DATA DUMP OUT.h5 [--log LOG] [--dt DT] [--overwrite]
    polyequil diagnose FILE.h5|DIR [...] [--window T0 T1] [--k-fit K]
                       [--kappa-t VALUE ERROR] [--chi VALUE ERROR] [--json [OUT]]

``python -m polyequil`` is the same command. ``--json`` alone prints strict
JSON to stdout; ``--json OUT`` writes it to OUT. A bad option or an input
that cannot be read exits 2 with the usage; a failure after that (in the
evaluation, the conversion or a write) exits 1 with ``polyequil COMMAND:
message``.

``diagnose`` reads every file (a directory stands for its ``*.h5`` files) as
one independent replica and reports, per time window, the window mean of
each diagnostic, averaged across replicas with its standard error and its
M - 1 degrees of freedom. It runs nothing of its own: every value comes
from :class:`~polyequil.ensemble.TrajectoryEnsemble` with an existing
observable and, for the indices, :func:`~polyequil.indices.density_index`
and :func:`~polyequil.indices.orientational_index`. The default set is small
and cheap, one pass over the window's frames each (so the frames are read
once per diagnostic):

- ``R_g^2`` (:func:`~polyequil.observables.chain.radius_of_gyration`);
- ``<R^2(n)>`` at ``n = N - 1`` for the shortest chain, the end-to-end MSID
  (:func:`~polyequil.observables.chain.msid`), the slowest chain diagnostic;
- the number density (:func:`~polyequil.observables.number_density.density`);
- ``S_Q(0)``, the direct k = 0 orientational structure factor
  (:func:`~polyequil.observables.structure.orientational_structure_factor`
  with ``k_max = 0``), uncentred: for an aligned melt use
  :func:`~polyequil.indices.centred_orientational_fluctuation`;
- ``S0``, the small-k limit of S(k), ``S0 + a k^2`` fitted up to ``k_fit``
  (:func:`~polyequil.observables.extrapolation.small_k_limit`), only with
  ``--k-fit``, because the fit range depends on the box and has no safe
  default (the pre-check of ``k_fit`` uses the box of the first frame of
  the first replica);
- ``X_rho`` and ``X_Q``, only with the response measured elsewhere
  (``--kappa-t`` from ``polyequil-kappa-t``, ``--chi`` from
  ``polyequil-chi``, measured with the same ``--segment-bonds``), at least
  two replicas, and a temperature.

An index of zero is necessary for equilibrium, not sufficient: a value
within its error means no violation above that resolution at M replicas.
Below 8 replicas each standard error has few degrees of freedom and is
itself uncertain, so the output says to read it as a t interval.

g(r), S(k) curves, bond angles and the dynamics are left out: they are
curves, not numbers, or need choices (bins, lags) a default cannot make.
The default window is the later half of the run, ``[(t_0 + t_end) / 2,
t_end]`` over the times every replica covers. With one file there is no
error bar: the frames of one trajectory are correlated, so they are never
used as independent samples.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import json
import logging
import math
import sys
from collections.abc import Callable, Sequence
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np
from scipy.stats import t as student_t

# ----- local -----
from polyequil import __version__
from polyequil._run import add_verbose_argument, configure_logging, write_json
from polyequil.conventions import UNIT_SYSTEMS
from polyequil.ensemble import TimeResolvedResult, TrajectoryEnsemble
from polyequil.errors import PolyequilError, ValidationError
from polyequil.execution import ExecutionPolicy
from polyequil.indices import Estimate, density_index, orientational_index
from polyequil.io.lammps import convert_lammps
from polyequil.observables.chain import msid, radius_of_gyration
from polyequil.observables.extrapolation import small_k_limit
from polyequil.observables.number_density import density
from polyequil.observables.structure import (
    orientational_structure_factor,
    structure_factor,
)
from polyequil.observables.window import window_mean
from polyequil.reciprocal import reciprocal_shells
from polyequil.topology import ChainTopology
from polyequil.trajectory import Trajectory

# ============================================================
# CONSTANTS
# ============================================================

_LOG = logging.getLogger(__name__)
PROG = "polyequil"
OK = "ok"
SMALL_M = 8  # below this many replicas the output warns about the error bars
SKIP_S0 = (
    "skipped: pass --k-fit K (largest k of the S0 fit; two k shells at "
    "least, more give a steadier fit)"
)
ONE_REPLICA = (
    "one replica: no standard error (the frames of one trajectory are "
    "correlated, so they are not independent samples; give two or more)"
)
NECESSARY = (
    "X = 0 is necessary for equilibrium, not sufficient; a value within its "
    "error means no violation above that resolution at M = {m} replicas."
)
X_Q_ESTIMATOR = (
    "X_Q uses the direct, uncentred S_Q(0) at k = 0; for an aligned melt use "
    "polyequil.indices.centred_orientational_fluctuation."
)
ONE_WINDOW = "one window: give two --window (early and late) to see a drift"
DIAGNOSE_HELP = """\
Each file is one independent replica (a directory stands for its *.h5
files). Per time window: the window mean of R_g^2, the end-to-end MSID
<R^2(N-1)>, the density and S_Q(0), averaged across replicas with their
standard errors and M - 1 degrees of freedom; S0 with --k-fit; the indices
X_rho and X_Q with the response measured elsewhere (--kappa-t, --chi). One
file gives values without error bars: its frames are correlated, not
independent samples. X = 0 is necessary for equilibrium, not sufficient; a
value within its error means no violation above that resolution at M
replicas."""
DIAGNOSE_EXAMPLES = """\
examples:
  polyequil diagnose trajectories/ex
  polyequil diagnose rep*.h5 --window 0 500 --window 4000 5000 --k-fit 1.5
  polyequil diagnose runs/ --k-fit 1.5 --kappa-t VALUE ERROR --json out.json"""
WINDOW_MEAN = "window mean per replica"
S0_FIT = "S0 + a k^2 fit up to k_fit"
DIRECT_SQ = "direct k = 0, uncentred"
# name -> (table label, unit as a power of the length unit, value component,
# estimator)
DIAGNOSTICS: dict[str, tuple[str, int, tuple[int, ...], str]] = {
    "rg2": ("R_g^2", 2, (), WINDOW_MEAN),
    "msid_end": ("<R^2(n)>", 2, (0,), WINDOW_MEAN),
    "density": ("rho", -3, (), WINDOW_MEAN),
    "s_q0": ("S_Q(0)", 0, (0,), DIRECT_SQ),
    "s0": ("S0", 0, (0,), S0_FIT),
    "x_rho": ("X_rho", 0, (), S0_FIT),
    "x_q": ("X_Q", 0, (), DIRECT_SQ),
}
Task = Callable[[], None]

# ============================================================
# PUBLIC API
# ============================================================


def main(argv: Sequence[str] | None = None) -> None:
    """Run ``polyequil`` with ``argv`` (``sys.argv[1:]`` when None)."""
    ap = _parser()
    a = ap.parse_args(argv)
    configure_logging(a.verbose)
    if a.command is None:
        ap.error("choose a command: info, convert or diagnose")
    sub = a.parser
    prepare = {"info": _info, "convert": _convert, "diagnose": _diagnose}
    try:  # options and inputs: a usage error, exit 2
        task = prepare[a.command](sub, a)
    except (PolyequilError, OSError) as exc:
        sub.error(str(exc))
    try:  # the work itself: exit 1, as the other commands do
        task()
    except (PolyequilError, OSError) as exc:
        print(f"{sub.prog}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None


# ============================================================
# PRIVATE HELPERS: parser
# ============================================================


def _parser() -> argparse.ArgumentParser:
    """Return the parser of ``polyequil`` and its three subcommands."""
    others = sorted(
        e.name
        for e in entry_points(group="console_scripts")
        if e.value.startswith("polyequil.") and e.name != PROG
    )
    epilog = "commands that run or read LAMMPS run sets (each has --help):\n  "
    ap = argparse.ArgumentParser(
        prog=PROG,
        description="Equilibration diagnostics for simulated polymer melts.",
        epilog=epilog + "\n  ".join(others) if others else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    commands = ap.add_subparsers(dest="command", metavar="COMMAND")
    info = commands.add_parser("info", help="summarise trajectory files")
    info.add_argument("files", nargs="+", type=Path, metavar="FILE")
    _json_argument(info)
    convert = commands.add_parser(
        "convert", help="convert a LAMMPS data file and dump to HDF5"
    )
    convert.add_argument("data", type=Path, help="data file with the bonds")
    convert.add_argument("dump", type=Path, help="text dump with id and positions")
    convert.add_argument("out", type=Path, help="HDF5 file to write")
    convert.add_argument("--log", type=Path, help="LAMMPS log (thermo, timestep)")
    convert.add_argument("--dt", type=float, help="time per step (else from --log)")
    convert.add_argument("--overwrite", action="store_true", help="replace OUT")
    _diagnose_arguments(
        commands.add_parser(
            "diagnose",
            help="equilibration diagnostics across replicas",
            description=DIAGNOSE_HELP,
            epilog=DIAGNOSE_EXAMPLES,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
    )
    add_verbose_argument(ap)
    for name, sub in commands.choices.items():
        sub.set_defaults(parser=sub, command=name)
        add_verbose_argument(sub, default=argparse.SUPPRESS)  # -v after it too
    return ap


def _json_argument(ap: argparse.ArgumentParser) -> None:
    """Add ``--json [OUT]``, the same in every subcommand."""
    ap.add_argument(
        "--json", nargs="?", const="-", metavar="OUT",
        help="strict JSON instead of text: to stdout, or written to OUT",
    )  # fmt: skip


def _diagnose_arguments(ap: argparse.ArgumentParser) -> None:
    """Add the arguments of ``polyequil diagnose``."""
    ap.add_argument(
        "paths", nargs="+", type=Path, metavar="PATH",
        help="replica files, or directories of *.h5 replicas",
    )  # fmt: skip
    ap.add_argument(
        "--window", nargs=2, type=float, action="append", metavar=("T0", "T1"),
        help="time window, both ends inclusive; repeat for several "
        "(default: the later half of the run)",
    )  # fmt: skip
    ap.add_argument(
        "--k-fit", type=float, metavar="K",
        help="largest k of the S0 fit, 1/length; two k shells at least, more "
        "give a steadier fit (trajectories/ex: 1.5; see "
        "observables.extrapolation.small_k_sensitivity)",
    )  # fmt: skip
    ap.add_argument(
        "--segment-bonds", type=int, default=1, metavar="N",
        help="bonds per segment of S_Q(0) (default 1)",
    )  # fmt: skip
    ap.add_argument(
        "--kappa-t", nargs=2, type=float, metavar=("VALUE", "ERROR"),
        help="kappa_T with its standard error (polyequil-kappa-t), for X_rho",
    )  # fmt: skip
    ap.add_argument(
        "--chi", nargs=2, type=float, metavar=("VALUE", "ERROR"),
        help="chi with its standard error (polyequil-chi), for X_Q; measured "
        "with the same --segment-bonds",
    )  # fmt: skip
    ap.add_argument(
        "--temperature", type=float,
        help="temperature for the indices (default: the files' attribute)",
    )  # fmt: skip
    ap.add_argument(
        "--jobs", type=int, default=1,
        help="worker processes (default 1); results are identical. Starting "
        "workers takes about a second, so this helps on large inputs only",
    )  # fmt: skip
    _json_argument(ap)


def _write(data: dict[str, Any], out: str) -> None:
    """Print strict JSON to stdout (``out == "-"``) or write it to ``out``."""
    if out == "-":
        print(json.dumps(data, indent=2, allow_nan=False), flush=True)
    else:
        write_json(Path(out), data, strict=True)


def _check_output(out: str | None) -> None:
    """Refuse a ``--json OUT`` whose directory does not exist."""
    if out is None or out == "-":
        return
    parent = Path(out).parent
    if not parent.is_dir():
        raise ValidationError(f"--json {out}: the directory {parent} does not exist")


# ============================================================
# PRIVATE HELPERS: info and convert
# ============================================================


def _info(ap: argparse.ArgumentParser, a: argparse.Namespace) -> Task:
    """Read every file's summary; return the task that prints it."""
    del ap  # info has no option to check against the files
    records = [_info_record(path) for path in a.files]
    _check_output(a.json)
    if a.json is not None:
        record = {"command": f"{PROG} info", "version": __version__}
        return lambda: _write({**record, "files": records}, a.json)
    return lambda: _print_info(records)


def _print_info(records: Sequence[dict[str, Any]]) -> None:
    """Print each file's summary as text."""
    for record in records:
        length, time = UNIT_SYSTEMS[record["units"]]
        first, last = record["times"]
        box = " x ".join(f"{x:g}" for x in record["box_first"])
        moving = record["box_first"] != record["box_last"]
        lines = [
            record["path"],
            f"  schema      {record['schema']}",
            f"  units       {record['units']} (length {length}, time {time})",
            f"  chains      {_chains_text(record['chains'], record['beads'])}",
            f"  frames      {record['frames']} frames, t = {first:g} to {last:g} "
            f"{time}",
            f"  box         {box} {length}"
            + (" (first frame; it changes)" if moving else ""),
            f"  images      {record['images_source']}",
            f"  velocities  {'yes' if record['velocities'] else 'no'}",
            f"  thermo      {', '.join(record['thermo']) or 'none'}",
            f"  root_seed   {record['root_seed']}",
        ]
        print("\n".join(lines), flush=True)


def _info_record(path: Path) -> dict[str, Any]:
    """Return what ``polyequil info`` reports about one file."""
    if path.is_dir():
        raise ValidationError(f"{path} is a directory; info takes trajectory files")
    try:
        trajectory = Trajectory(path)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValidationError(f"{path}: not an HDF5 trajectory ({exc})") from None
    header = trajectory.header
    seed = trajectory.attrs.get("root_seed")
    return {
        "path": str(path),
        "schema": str(trajectory.attrs.get("schema", "")),
        "units": header.units,
        "beads": trajectory.topology.n_beads,
        "chains": _chains(trajectory.topology),
        "frames": len(trajectory),
        "times": [float(trajectory.times[0]), float(trajectory.times[-1])],
        "box_first": trajectory.frame(0).box.lengths.tolist(),
        "box_last": trajectory.frame(-1).box.lengths.tolist(),
        "images_source": header.images_source,
        "velocities": header.has_velocities,
        "thermo": sorted(trajectory.thermo()),
        "root_seed": None if seed is None else int(seed),
    }


def _chains(topology: ChainTopology) -> dict[str, Any]:
    """Return the chain count and how many chains have each length."""
    lengths, counts = np.unique(topology.chain_lengths, return_counts=True)
    return {
        "count": topology.n_chains,
        "lengths": {str(n): int(c) for n, c in zip(lengths, counts, strict=True)},
    }


def _chains_text(chains: dict[str, Any], beads: int) -> str:
    """Return e.g. ``100 chains of 20 beads (2000 beads)``."""
    parts = [f"{c} of {n}" for n, c in chains["lengths"].items()]
    if len(parts) == 1:
        (n,) = chains["lengths"]
        return f"{chains['count']} chains of {n} beads ({beads} beads)"
    return f"{chains['count']} chains: {', '.join(parts)} beads ({beads} beads)"


def _convert(ap: argparse.ArgumentParser, a: argparse.Namespace) -> Task:
    """Check the inputs; return the task that converts and reports."""
    for path in (a.data, a.dump, a.log):
        if path is not None and not path.is_file():
            raise ValidationError(f"{path}: no such file")
    if a.out.exists() and not a.overwrite:
        raise ValidationError(f"{a.out} exists: pass --overwrite to replace it")
    if a.dt is None and a.log is None:
        raise ValidationError("the time per step is unknown: pass --dt or --log")
    if a.dt is not None and not (math.isfinite(a.dt) and a.dt > 0):
        ap.error(f"--dt must be positive and finite, got {a.dt}")
    return lambda: _run_convert(a)


def _run_convert(a: argparse.Namespace) -> None:
    """Convert with :func:`~polyequil.io.lammps.convert_lammps`; report the file."""
    out = convert_lammps(
        a.data, a.dump, a.out, log=a.log, dt=a.dt, overwrite=a.overwrite
    )
    trajectory = Trajectory(out)
    frames = len(trajectory)
    print(
        f"{out}: {frames} frame{'s' if frames != 1 else ''}, "
        f"{_chains_text(_chains(trajectory.topology), trajectory.topology.n_beads)}",
        flush=True,
    )


# ============================================================
# PRIVATE HELPERS: diagnose
# ============================================================


def _diagnose(ap: argparse.ArgumentParser, a: argparse.Namespace) -> Task:
    """Open the replicas and check the options; return the evaluation task."""
    files = _replica_files(a.paths)
    ensemble = TrajectoryEnsemble(files)
    temperature = _check_diagnose_options(ap, a, ensemble)
    windows = a.window or [_default_window(ensemble)]
    for t0, t1 in windows:
        if not (math.isfinite(t0) and math.isfinite(t1) and t0 <= t1):
            ap.error(f"--window {t0:g} {t1:g} must be finite with T0 <= T1")
    frames = [[_frame_count(t, w) for t in ensemble.trajectories] for w in windows]
    _check_output(a.json)

    def task() -> None:
        execution = (
            None if a.jobs == 1 else ExecutionPolicy("outer", ensemble_workers=a.jobs)
        )
        results = _evaluate(ensemble, windows, a, execution)
        record = _record(files, ensemble, windows, frames, results, a, temperature)
        if a.json is not None:
            _write(record, a.json)
        if a.json != "-":
            _print_table(record)

    return task


def _replica_files(paths: Sequence[Path]) -> list[Path]:
    """Return the replica files: each file, and each directory's ``*.h5``."""
    files: list[Path] = []
    for path in paths:
        if not path.is_dir():
            files.append(path)
            continue
        found = sorted(path.glob("*.h5"))
        if not found:
            raise ValidationError(f"{path} holds no *.h5 replica files")
        files.extend(found)
    return files


def _check_diagnose_options(
    ap: argparse.ArgumentParser, a: argparse.Namespace, ensemble: TrajectoryEnsemble
) -> tuple[float | None, str | None]:
    """Refuse options the files cannot serve; return the temperature and source."""
    lengths = ensemble.topology.chain_lengths
    if a.jobs < 1:
        ap.error(f"--jobs must be at least 1, got {a.jobs}")
    if int(np.min(lengths)) < 2:
        ap.error("diagnose needs chains of at least two beads")
    if not 1 <= a.segment_bonds < int(np.max(lengths)):
        ap.error(
            f"--segment-bonds must be from 1 to {int(np.max(lengths)) - 1} "
            f"(bonds of the longest chain), got {a.segment_bonds}"
        )
    for name, given in (("kappa_t", a.kappa_t), ("chi", a.chi)):
        if given is not None and not (
            math.isfinite(given[0]) and given[0] > 0 and math.isfinite(given[1])
            and given[1] >= 0
        ):  # fmt: skip
            flag = "--" + name.replace("_", "-")
            ap.error(f"{flag} needs a positive VALUE and an ERROR >= 0, got {given}")
    if a.temperature is not None and not (
        math.isfinite(a.temperature) and a.temperature > 0
    ):
        ap.error(f"--temperature must be positive and finite, got {a.temperature}")
    if a.k_fit is not None:
        _check_k_fit(ap, a.k_fit, ensemble)
    if a.temperature is not None:
        return float(a.temperature), "--temperature"
    if a.kappa_t is None and a.chi is None:
        return None, None
    return _file_temperature(ap, ensemble), "file attribute"


def _check_k_fit(
    ap: argparse.ArgumentParser, k_fit: float, ensemble: TrajectoryEnsemble
) -> None:
    """Refuse a k_fit that does not reach the two shells the S0 fit needs."""
    box = ensemble.trajectories[0].frame(0).box
    reach = math.sqrt(2.0) * 2.0 * math.pi / float(np.min(box.lengths))
    shells = reciprocal_shells(box, reach, include_zero=False).shell_k
    first, second = float(shells[0]), float(shells[1])
    if not (math.isfinite(k_fit) and k_fit >= second):
        ap.error(
            f"--k-fit {k_fit:g} must reach two k shells of the box: at least "
            f"{math.ceil(second * 1e4) / 1e4:g} (the two smallest k are {first:.6g} "
            f"and {second:.6g}); two shells fit S0 and a with no residual, so "
            "choose more for a steadier S0"
        )


def _file_temperature(
    ap: argparse.ArgumentParser, ensemble: TrajectoryEnsemble
) -> float:
    """Return the replicas' common ``temperature`` attribute, or refuse."""
    found = {t.attrs.get("temperature") for t in ensemble.trajectories}
    if len(found) != 1 or None in found:
        ap.error(
            "the indices need the temperature: pass --temperature (the files "
            f"record {sorted(map(str, found))})"
        )
    (value,) = found
    assert value is not None, "checked above"
    return float(value)


def _frame_count(trajectory: Trajectory, window: Sequence[float]) -> int:
    """Return how many frames of one replica lie in the window."""
    handle = trajectory.window(float(window[0]), float(window[1]))
    return handle.stop - handle.start


def _default_window(ensemble: TrajectoryEnsemble) -> list[float]:
    """Return the later half of the times every replica covers."""
    start = max(float(t.times[0]) for t in ensemble.trajectories)
    end = min(float(t.times[-1]) for t in ensemble.trajectories)
    return [(start + end) / 2.0, end]


def _evaluate(
    ensemble: TrajectoryEnsemble,
    windows: Sequence[Sequence[float]],
    a: argparse.Namespace,
    execution: ExecutionPolicy | None,
) -> dict[str, TimeResolvedResult | None]:
    """Evaluate every diagnostic on every window through the ensemble."""
    n_end = int(np.min(ensemble.topology.chain_lengths)) - 1
    plan: dict[str, tuple[Callable[..., Any], dict[str, Any]] | None] = {
        "rg2": (window_mean, {"frame_observable": radius_of_gyration}),
        "msid_end": (window_mean, {"frame_observable": msid, "separations": [n_end]}),
        "density": (window_mean, {"frame_observable": density}),
        "s_q0": (
            window_mean,
            {
                "frame_observable": orientational_structure_factor,
                "k_max": 0.0,
                "segment_bonds": a.segment_bonds,
            },
        ),
        "s0": None
        if a.k_fit is None
        else (small_k_limit, {"frame_observable": structure_factor, "k_fit": a.k_fit}),
    }
    results: dict[str, TimeResolvedResult | None] = {}
    for name, step in plan.items():
        if step is None:
            results[name] = None
            continue
        _LOG.info(
            "%s on %d window(s) of %d replica(s)", name, len(windows), len(ensemble)
        )
        observable, parameters = step
        results[name] = ensemble.evaluate_windows(
            observable,
            windows=[(float(w[0]), float(w[1])) for w in windows],
            execution=execution,
            **parameters,
        )
    return results


def _record(
    files: Sequence[Path],
    ensemble: TrajectoryEnsemble,
    windows: Sequence[Sequence[float]],
    frames: Sequence[Sequence[int]],
    results: dict[str, TimeResolvedResult | None],
    a: argparse.Namespace,
    temperature: tuple[float | None, str | None],
) -> dict[str, Any]:
    """Return the JSON record of ``polyequil diagnose``."""
    units = ensemble.trajectories[0].header.units
    n_end = int(np.min(ensemble.topology.chain_lengths)) - 1
    m = len(ensemble)
    blocks = []
    for w, window in enumerate(windows):
        entries = _entries(results, w, units, m)
        entries["msid_end"]["label"] = f"<R^2({n_end})>"
        entries.update(_indices(entries, a, temperature[0], m, units))
        blocks.append(
            {"window": [float(x) for x in window], "frames": list(frames[w]),
             "diagnostics": entries}
        )  # fmt: skip
    return {
        "command": f"{PROG} diagnose",
        "version": __version__,
        "files": [str(f) for f in files],
        "replica_count": m,
        "units": units,
        "chains": _chains(ensemble.topology),
        "temperature": temperature[0],
        "temperature_source": temperature[1],
        "options": {
            "k_fit": a.k_fit,
            "segment_bonds": a.segment_bonds,
            "kappa_t": a.kappa_t,
            "chi": a.chi,
        },
        "windows": blocks,
        "notes": _notes(blocks, m),
    }


def _notes(blocks: Sequence[dict[str, Any]], m: int) -> list[str]:
    """Return what the reader must know to read the numbers."""
    notes = []
    if m == 1:
        notes.append(ONE_REPLICA)
    elif m < SMALL_M:
        factor = float(student_t.ppf(0.975, m - 1))
        spread = 100.0 / math.sqrt(2.0 * (m - 1))
        notes.append(
            f"M = {m} replicas: each standard error has {m - 1} degree(s) of "
            f"freedom and is itself uncertain by about {spread:.0f} %; read +/- "
            f"as a t interval (95 %: {factor:.3g} standard errors), not a normal one."
        )
    if len(blocks) == 1:
        notes.append(ONE_WINDOW)
    shown = {
        n for b in blocks for n, e in b["diagnostics"].items() if e["value"] is not None
    }
    if shown & {"x_rho", "x_q"}:
        notes.append(NECESSARY.format(m=m))
    if "x_q" in shown:
        notes.append(X_Q_ESTIMATOR)
    return notes


def _entries(
    results: dict[str, TimeResolvedResult | None], w: int, units: str, m: int
) -> dict[str, dict[str, Any]]:
    """Return the entry of every evaluated diagnostic at window ``w``."""
    entries: dict[str, dict[str, Any]] = {}
    for name, result in results.items():
        if result is None:
            entries[name] = _entry(name, units, None, None, m, SKIP_S0)
            continue
        component = (w, *DIAGNOSTICS[name][2])
        error = result.standard_error
        entries[name] = _entry(
            name,
            units,
            float(result.mean[component]),
            None if error is None else float(error[component]),
            m,
        )
    return entries


def _indices(
    entries: dict[str, dict[str, Any]],
    a: argparse.Namespace,
    temperature: float | None,
    m: int,
    units: str,
) -> dict[str, dict[str, Any]]:
    """Return the X_rho and X_Q entries, or why each was skipped."""
    out: dict[str, dict[str, Any]] = {}
    for name, given, source, flag in (
        ("x_rho", a.kappa_t, "s0", "--kappa-t VALUE ERROR (polyequil-kappa-t)"),
        ("x_q", a.chi, "s_q0", "--chi VALUE ERROR (polyequil-chi)"),
    ):
        fluctuation = entries[source]
        skip = None
        if given is None:
            skip = f"skipped: pass {flag}"
        elif fluctuation["value"] is None:
            skip = f"skipped: needs S0; {SKIP_S0[9:]}"
        elif m < 2:
            skip = f"skipped: {ONE_REPLICA}"
        if skip is not None:
            out[name] = _entry(name, units, None, None, m, skip)
            continue
        assert temperature is not None, "checked with the options"
        est = Estimate(fluctuation["value"], fluctuation["standard_error"])
        response = Estimate(given[0], given[1])
        index = (
            density_index(
                est, density=entries["density"]["value"],
                temperature=temperature, kappa_t=response,
            )
            if name == "x_rho"
            else orientational_index(est, temperature=temperature, chi=response)
        )  # fmt: skip
        out[name] = _entry(name, units, float(index.value), float(index.error), m)
    return out


def _entry(
    name: str,
    units: str,
    value: float | None,
    error: float | None,
    m: int,
    status: str = OK,
) -> dict[str, Any]:
    """Return one diagnostic's entry; a non-finite number becomes null."""
    label, power, _, estimator = DIAGNOSTICS[name]
    length = UNIT_SYSTEMS[units][0]
    unit = "1" if power == 0 else f"{length}^{power}"
    if value is not None and not math.isfinite(value):
        value, error, status = None, None, f"not finite ({value})"
    if error is not None and not math.isfinite(error):
        error, status = None, f"standard error not finite ({error})"
    return {
        "label": label,
        "value": value,
        "standard_error": error,
        "degrees_of_freedom": None if error is None else m - 1,
        "unit": unit,
        "estimator": estimator,
        "status": status,
    }


def _print_table(record: dict[str, Any]) -> None:
    """Print the record as one table per window."""
    count = record["replica_count"]
    time = UNIT_SYSTEMS[record["units"]][1]
    names = ", ".join(Path(f).name for f in record["files"])
    chains = record["chains"]
    beads = sum(int(n) * c for n, c in chains["lengths"].items())
    lines = [
        f"{count} replica{'s' if count != 1 else ''}: {names}",
        f"{_chains_text(chains, beads)}, {record['units']} units",
        *_inputs_text(record),
        *record["notes"],
    ]
    row = "{:<12} {:>14} {:>10} {:>4}  {:<10} {}"
    for block in record["windows"]:
        t0, t1 = block["window"]
        frames = sorted(set(block["frames"]))
        lines += [
            "",
            f"window [{t0:g}, {t1:g}] {time}, frames per replica: "
            + ", ".join(map(str, frames)),
            row.format("diagnostic", "value", "std. error", "dof", "unit", "").rstrip(),
        ]
        for entry in block["diagnostics"].values():
            shown, spread = _shown(entry["value"], entry["standard_error"])
            dof = entry["degrees_of_freedom"]
            note = "" if entry["status"] == OK else entry["status"]
            line = row.format(
                entry["label"], shown, spread, "-" if dof is None else dof,
                entry["unit"], note,
            )  # fmt: skip
            lines.append(line.rstrip())
    print("\n".join(lines), flush=True)


def _inputs_text(record: dict[str, Any]) -> list[str]:
    """Return the line naming the temperature and responses used, if any."""
    parts = []
    if record["temperature"] is not None:
        parts.append(f"T = {record['temperature']:g} ({record['temperature_source']})")
    for name, key in (("kappa_T", "kappa_t"), ("chi", "chi")):
        given = record["options"][key]
        if given is not None:
            parts.append(f"{name} = {given[0]:g} +/- {given[1]:g}")
    return ["; ".join(parts)] if parts else []


def _shown(value: float | None, error: float | None) -> tuple[str, str]:
    """Return a value and its error as text, the error to 2 significant digits."""
    if value is None:
        return "-", "n/a"
    if error is None:
        return f"{value:.6g}", "n/a"
    if error == 0:
        return f"{value:.6g}", "0"
    decimals = max(0, 1 - math.floor(math.log10(error)))
    return f"{value:.{decimals}f}", f"{error:.2g}"
