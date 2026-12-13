"""
The umbrella command ``polyequil``: what a trajectory holds, and is it equilibrated.

The other commands (``polyequil-kg``, ``polyequil-kappa-t``, ...) run or read
LAMMPS run sets. This one works on trajectories alone::

    polyequil --version
    polyequil [-v] COMMAND ...      (-v: INFO log on stderr, -vv: DEBUG)
    polyequil info FILE.h5 [FILE.h5 ...] [--json]
    polyequil convert DATA DUMP OUT.h5 [--log LOG] [--dt DT] [--overwrite]
    polyequil diagnose FILE.h5|DIR [...] [--window T0 T1] [--k-fit K]
                       [--kappa-t VALUE ERROR] [--chi VALUE ERROR] [--json OUT]

``python -m polyequil`` is the same command.

``diagnose`` reads every file (a directory stands for its ``*.h5`` files) as
one independent replica and reports, per time window, the window mean of
each diagnostic, averaged across replicas with its standard error. It runs
nothing of its own: every value comes from
:class:`~polyequil.ensemble.TrajectoryEnsemble` with an existing observable
and, for the indices, :func:`~polyequil.indices.density_index` and
:func:`~polyequil.indices.orientational_index`. The default set is small and
cheap, one pass over the window's frames each:

- ``R_g^2`` (:func:`~polyequil.observables.chain.radius_of_gyration`);
- ``<R^2(n)>`` at ``n = N - 1`` for the shortest chain, the end-to-end MSID
  (:func:`~polyequil.observables.chain.msid`), the slowest chain diagnostic;
- the number density (:func:`~polyequil.observables.number_density.density`);
- ``S_Q(0)``, the k = 0 orientational structure factor
  (:func:`~polyequil.observables.structure.orientational_structure_factor`
  with ``k_max = 0``), uncentred: for an aligned melt use
  :func:`~polyequil.indices.centred_orientational_fluctuation`;
- ``S0``, the small-k limit of S(k)
  (:func:`~polyequil.observables.extrapolation.small_k_limit`), only with
  ``--k-fit``, because the fit range depends on the box and has no safe
  default;
- ``X_rho`` and ``X_Q``, only with the response measured elsewhere
  (``--kappa-t`` from ``polyequil-kappa-t``, ``--chi`` from
  ``polyequil-chi``), at least two replicas, and a temperature.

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
import math
from collections.abc import Sequence
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np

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

PROG = "polyequil"
OK = "ok"
SKIP_S0 = "skipped: pass --k-fit K (the largest k of the S0 fit)"
ONE_REPLICA = (
    "one replica: no standard error (the frames of one trajectory are "
    "correlated, so they are not independent samples; give two or more)"
)
DIAGNOSE_HELP = """\
Each file is one independent replica (a directory stands for its *.h5
files). Per time window: the window mean of R_g^2, the end-to-end MSID
<R^2(N-1)>, the density and S_Q(0), averaged across replicas with their
standard errors; S0 with --k-fit; the indices X_rho and X_Q with the
response measured elsewhere (--kappa-t, --chi). One file gives values
without error bars: its frames are correlated, not independent samples."""
DIAGNOSE_EXAMPLES = """\
examples:
  polyequil diagnose trajectories/ex
  polyequil diagnose rep*.h5 --window 0 500 --window 4000 5000 --k-fit 1.5
  polyequil diagnose runs/ --k-fit 1.5 --kappa-t 0.0812 0.0021 --json out.json"""
# name -> (table label, unit as a power of the length unit, value component)
DIAGNOSTICS: dict[str, tuple[str, int, tuple[int, ...]]] = {
    "rg2": ("R_g^2", 2, ()),
    "msid_end": ("<R^2(n)>", 2, (0,)),
    "density": ("rho", -3, ()),
    "s_q0": ("S_Q(0)", 0, (0,)),
    "s0": ("S0", 0, (0,)),
    "x_rho": ("X_rho", 0, ()),
    "x_q": ("X_Q", 0, ()),
}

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
    try:
        if a.command == "info":
            _info(a)
        elif a.command == "convert":
            _convert(a)
        else:
            _diagnose(sub, a)
    except (PolyequilError, OSError) as exc:
        sub.error(str(exc))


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
    ap = argparse.ArgumentParser(
        prog=PROG,
        description="Equilibration diagnostics for simulated polymer melts.",
        epilog="commands that run or read LAMMPS run sets (each has --help):\n  "
        + "\n  ".join(others),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    commands = ap.add_subparsers(dest="command", metavar="COMMAND")
    info = commands.add_parser("info", help="summarise trajectory files")
    info.add_argument("files", nargs="+", type=Path, metavar="FILE")
    info.add_argument("--json", action="store_true", help="print JSON instead")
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
        help="largest k of the S0 fit, 1/length; it must reach two k shells",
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
        help="chi with its standard error (polyequil-chi), for X_Q",
    )  # fmt: skip
    ap.add_argument(
        "--temperature", type=float,
        help="temperature for the indices (default: the files' attribute)",
    )  # fmt: skip
    ap.add_argument(
        "--jobs", type=int, default=1,
        help="worker processes (default 1); results are identical",
    )  # fmt: skip
    ap.add_argument(
        "--json", type=Path, metavar="OUT",
        help="write the result as strict JSON to OUT ('-' for stdout)",
    )  # fmt: skip


# ============================================================
# PRIVATE HELPERS: info and convert
# ============================================================


def _info(a: argparse.Namespace) -> None:
    """Print a summary of every file, as text or JSON."""
    records = [_info_record(path) for path in a.files]
    if a.json:
        print(json.dumps(records, indent=2, allow_nan=False), flush=True)
        return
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
    trajectory = Trajectory(path)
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


def _convert(a: argparse.Namespace) -> None:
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


def _diagnose(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Evaluate the diagnostics; print the table and/or write the JSON."""
    files = _replica_files(a.paths)
    ensemble = TrajectoryEnsemble(files)
    temperature = _check_diagnose_options(ap, a, ensemble)
    windows = a.window or [_default_window(ensemble)]
    execution = (
        None if a.jobs == 1 else ExecutionPolicy("outer", ensemble_workers=a.jobs)
    )
    results = _evaluate(ensemble, windows, a, execution)
    record = _record(files, ensemble, windows, results, a, temperature)
    if a.json is not None and str(a.json) == "-":
        print(json.dumps(record, indent=2, allow_nan=False), flush=True)
        return
    if a.json is not None:
        write_json(a.json, record, strict=True)
    _print_table(record)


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
) -> float | None:
    """Refuse options the files cannot serve; return the temperature (or None)."""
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
    if a.k_fit is not None:
        _check_k_fit(ap, a.k_fit, ensemble)
    if a.kappa_t is None and a.chi is None:
        return None if a.temperature is None else float(a.temperature)
    return _temperature(ap, a.temperature, ensemble)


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
            f"and {second:.6g})"
        )


def _temperature(
    ap: argparse.ArgumentParser, given: float | None, ensemble: TrajectoryEnsemble
) -> float:
    """Return the temperature of the indices: given, or the files' common one."""
    if given is not None:
        if not (math.isfinite(given) and given > 0):
            ap.error(f"--temperature must be positive and finite, got {given}")
        return given
    found = {t.attrs.get("temperature") for t in ensemble.trajectories}
    if len(found) != 1 or None in found:
        ap.error(
            "the indices need the temperature: pass --temperature (the files "
            f"record {sorted(map(str, found))})"
        )
    (value,) = found
    assert value is not None, "checked above"
    return float(value)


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
    run: dict[str, Any] = {
        "windows": [tuple(w) for w in windows],
        "execution": execution,
    }
    n_end = int(np.min(ensemble.topology.chain_lengths)) - 1
    mean = ensemble.evaluate_windows
    results: dict[str, TimeResolvedResult | None] = {
        "rg2": mean(window_mean, frame_observable=radius_of_gyration, **run),
        "msid_end": mean(
            window_mean, frame_observable=msid, separations=[n_end], **run
        ),
        "density": mean(window_mean, frame_observable=density, **run),
        "s_q0": mean(
            window_mean,
            frame_observable=orientational_structure_factor,
            k_max=0.0,
            segment_bonds=a.segment_bonds,
            **run,
        ),
        "s0": None,
    }
    if a.k_fit is not None:
        results["s0"] = mean(
            small_k_limit, frame_observable=structure_factor, k_fit=a.k_fit, **run
        )
    return results


def _record(
    files: Sequence[Path],
    ensemble: TrajectoryEnsemble,
    windows: Sequence[Sequence[float]],
    results: dict[str, TimeResolvedResult | None],
    a: argparse.Namespace,
    temperature: float | None,
) -> dict[str, Any]:
    """Return the JSON record of ``polyequil diagnose``."""
    units = ensemble.trajectories[0].header.units
    n_end = int(np.min(ensemble.topology.chain_lengths)) - 1
    blocks = []
    for w, window in enumerate(windows):
        entries = _entries(results, w, units)
        entries["msid_end"]["label"] = f"<R^2({n_end})>"
        entries.update(_indices(entries, a, temperature, len(ensemble), units))
        frames = [_frame_count(t, window) for t in ensemble.trajectories]
        blocks.append(
            {"window": [float(x) for x in window], "frames": frames,
             "diagnostics": entries}
        )  # fmt: skip
    notes = [ONE_REPLICA] if len(ensemble) == 1 else []
    return {
        "command": f"{PROG} diagnose",
        "version": __version__,
        "files": [str(f) for f in files],
        "replica_count": len(ensemble),
        "units": units,
        "chains": _chains(ensemble.topology),
        "temperature": temperature,
        "options": {
            "k_fit": a.k_fit,
            "segment_bonds": a.segment_bonds,
            "kappa_t": a.kappa_t,
            "chi": a.chi,
        },
        "windows": blocks,
        "notes": notes,
    }


def _frame_count(trajectory: Trajectory, window: Sequence[float]) -> int:
    """Return how many frames of one replica lie in the window."""
    handle = trajectory.window(float(window[0]), float(window[1]))
    return handle.stop - handle.start


def _entries(
    results: dict[str, TimeResolvedResult | None],
    w: int,
    units: str,
) -> dict[str, dict[str, Any]]:
    """Return the entry of every evaluated diagnostic at window ``w``."""
    entries: dict[str, dict[str, Any]] = {}
    for name, result in results.items():
        if result is None:
            entries[name] = _entry(name, units, None, None, SKIP_S0)
            continue
        component = (w, *DIAGNOSTICS[name][2])
        error = result.standard_error
        entries[name] = _entry(
            name,
            units,
            float(result.mean[component]),
            None if error is None else float(error[component]),
        )
    return entries


def _indices(
    entries: dict[str, dict[str, Any]],
    a: argparse.Namespace,
    temperature: float | None,
    replicas: int,
    units: str,
) -> dict[str, dict[str, Any]]:
    """Return the X_rho and X_Q entries, or why each was skipped."""
    out: dict[str, dict[str, Any]] = {}
    for name, given, source, flag in (
        ("x_rho", a.kappa_t, "s0", "--kappa-t VALUE ERROR (polyequil-kappa-t)"),
        ("x_q", a.chi, "s_q0", "--chi VALUE ERROR (polyequil-chi)"),
    ):
        fluctuation = entries[source]
        if given is None:
            out[name] = _entry(name, units, None, None, f"skipped: pass {flag}")
        elif fluctuation["value"] is None:
            out[name] = _entry(name, units, None, None, f"skipped: {SKIP_S0[9:]}")
        elif replicas < 2:
            out[name] = _entry(name, units, None, None, f"skipped: {ONE_REPLICA}")
        else:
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
            out[name] = _entry(name, units, float(index.value), float(index.error))
    return out


def _entry(
    name: str,
    units: str,
    value: float | None,
    error: float | None,
    status: str = OK,
) -> dict[str, Any]:
    """Return one diagnostic's entry; a non-finite number becomes null."""
    label, power, _ = DIAGNOSTICS[name]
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
        "unit": unit,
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
        *record["notes"],
    ]
    row = "{:<12} {:>14} {:>14}  {:<10} {}"
    for block in record["windows"]:
        t0, t1 = block["window"]
        frames = sorted(set(block["frames"]))
        lines += [
            "",
            f"window [{t0:g}, {t1:g}] {time}, frames per replica: "
            + ", ".join(map(str, frames)),
            row.format("diagnostic", "value", "std. error", "unit", "").rstrip(),
        ]
        for entry in block["diagnostics"].values():
            value, error = entry["value"], entry["standard_error"]
            shown = "-" if value is None else f"{value:.6g}"
            spread = "n/a" if error is None else f"{error:.6g}"
            note = "" if entry["status"] == OK else entry["status"]
            line = row.format(entry["label"], shown, spread, entry["unit"], note)
            lines.append(line.rstrip())
    print("\n".join(lines), flush=True)
