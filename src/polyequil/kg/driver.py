"""
Build and run an ensemble of Kremer-Grest melts: the one command to prepare them.

For every bending stiffness and replica this module builds the starting cell
(build_melt), optionally pre-packs the chains (prepack) and stretches the
cell (affine), writes the tables of the chosen preparation protocol
(make_protocol) and runs LAMMPS on the protocol file, which removes the
overlaps and then runs production (production.in, the same for every
protocol). Replicas run one LAMMPS process each, several at once. Re-running
skips replicas that already finished.

How a system is prepared is chosen by four groups of flags:

- the starting chains: freely jointed walks by default, or
  --start-kuhn-length (walks with the melt Kuhn length) with
  --angle-distribution fixed, cone or boltzmann (build_melt's header);
- --prepack auhl or gamers_style: rearrange whole chains to reduce density
  fluctuations before LAMMPS (prepack's header); default: none;
- --stretch LAMBDA: deform the cell, after any pre-packing, by a
  volume-preserving uniaxial stretch along z of Hencky strain LAMBDA, which
  orients whole chains (affine's header); default: no such step. 0 runs the
  step and leaves the cell as it is, the control of a series. --stretch-frame
  cell (default) deforms the box with the chains and changes only the
  orientation; chains deforms each chain about its centre of mass in the
  unchanged box, which also disturbs the density. Not with --alignment: a
  cell gets one alignment artifact. A stretch that would bring a bond to the
  FENE limit of 1.5 sigma is refused by affine and the replica fails
  (LAMBDA < 0.43 for the starting bonds). --protocol auhl2003 integrates the
  FENE bonds from its first step, where stretched bonds break at its usual
  dt = 0.012 ("Bad FENE bond"), so with --stretch (0 too: the control runs
  like its series) its default --dt is 0.006, recorded in set.json;
- --protocol fast_pushoff (default), bruteforce, 21step, gamers,
  svaneborg2016 or auhl2003: the LAMMPS file <protocol>.in in this directory;
  each file's header describes it. --steps-per-ps (21step), --mainsteps
  (gamers, svaneborg2016) and --pushoff-time, --n-stages, --dt, --gamma
  (auhl2003) set its parameters; their defaults are the file's (21step) or
  make_protocol's. auhl2003 needs --start-kuhn-length.

Runs go to RUNS (--runs; default kg_runs in the current directory), in
RUNS/N<n-beads>_k<kappa>_<preparation>[_align<S>][_prepack_<method>]
[_affine<LAMBDA>[_chains]][_<protocol>]/rep<NNN>, where <preparation> is the
"preparation" recorded in
seeds.json (fjc or msid_matching_<distribution>), _align<S> marks cells built
with --alignment S > 0 (build_melt: bonds start aligned along z, in a box
longer along z; e.g. _align0.5, _align1; the name keeps the sampler's
unaligned label, while seeds.json then records "aligned_<sampler>", because
aligned cells do not match the melt's internal distances),
_affine<LAMBDA> marks cells deformed with --stretch LAMBDA (e.g. _affine0.2,
_affine0 for the control; _chains for --stretch-frame chains) and the protocol
is named only when it is not fast_pushoff. Preparations therefore never share a set,
and new replicas of a set are built like its existing ones: without
--n-chains they reuse the set's chain count. The first invocation writes the
options that change the results to <set>/set.json; a later one with other
options is refused, so a set never mixes settings. <kappa> is the number in
Python's float format: 0, 0.0 and 0e0 all name N<n>_k0.0_....

Seeds: each replica's root seed comes from numpy's
SeedSequence(--root-seed, spawn_key=(n_beads, round(1e6 kappa), replica)), so
it depends on what the replica is, not on the order or number of the --kappa
values, and different replicas never share one. Preparation and protocol do
not enter: the same replica of two protocols starts from the same cell.

Each replica's seeds.json records its seeds, system, preparation, the
protocol file it is run with, and under "provenance" the command line, the
production length, the LAMMPS, Python and numpy versions and the SHA-256 of
the modules and LAMMPS files used.

Replicas are prepared and run --jobs at a time; each one is built and then
simulated by the same worker, so the first LAMMPS runs start while later
replicas are still being built.

Interrupting: Ctrl-C or SIGTERM stops the running child processes and exits.
A replica being worked on holds a .lock file, so a second invocation into the
same directory skips it; delete a .lock left behind by a crash. Re-running
the same command continues: a replica that was prepared is not rebuilt, and
one interrupted during production continues from its newest checkpoint
(production.in writes one every --checkpoint-steps steps; resume.in). The
continuation is recorded under "resumes" in seeds.json; it uses a new
Langevin seed, since a restart file does not keep the random-number state,
so it is another realisation from the checkpoint on, not the step-for-step
continuation. log.production.lammps then holds one thermo block per segment,
and the blocks overlap between the checkpoint and the interruption;
traj.lammpstrj is cut back to the checkpoint first, so it has every frame
once. A replica interrupted before production starts its protocol again.

Needs numpy (plus numba for --prepack and scipy for the protocols other than
fast_pushoff) and a LAMMPS executable with the MOLECULE package (and CLASS2
for gamers and svaneborg2016, which also needs fix gjf, LAMMPS 12 Jun 2025 or
later); nothing else about the machine is assumed.

Usage:
    polyequil-kg
    polyequil-kg --replicas 8 --production-steps 1000000
    polyequil-kg --start-kuhn-length --prepack auhl
    polyequil-kg --start-kuhn-length --stretch 0.2
    polyequil-kg --start-kuhn-length --protocol gamers --kappa 0.0 1.5 2.5
    polyequil-kg --lammps "mpirun -np 4 lmp" --jobs 1
    polyequil-kg --help

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import argparse
import hashlib
import importlib.util
import json
import math
import mmap
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np

# ----- local -----
from polyequil.errors import ValidationError
from polyequil.kg._data import write_json

# ============================================================
# CONSTANTS
# ============================================================

KG = Path(__file__).resolve().parent  # this directory: scripts and protocols
# Protocols whose tables and numbers make_protocol writes first.
TABLE_PROTOCOLS = ("gamers", "svaneborg2016", "auhl2003")
PROTOCOLS = ("fast_pushoff", "bruteforce", "21step", *TABLE_PROTOCOLS)
# Options of the protocols (make_protocol's, and 21step.in's stepsperps).
PROTOCOL_OPTIONS = {
    "steps_per_ps": ("21step",),
    "mainsteps": ("gamers", "svaneborg2016"),
    "pushoff_time": ("auhl2003",),
    "n_stages": ("auhl2003",),
    "dt": ("auhl2003",),
    "gamma": ("auhl2003",),
}
# LAMMPS packages and styles each protocol needs, beyond MOLECULE.
PROTOCOL_NEEDS = {"gamers": {"CLASS2"}, "svaneborg2016": {"CLASS2", "gjf"}}
MAX_SEED = 900_000_000  # LAMMPS seeds are positive and at most this
FAST_UNTIL = 10_000  # dense dumps for the first 100 tau of production
SEED_SCHEME = (
    "numpy SeedSequence(root_seed, spawn_key=(n_beads, round(1e6 kappa) mod 2^32, "
    "replica)), first uint32"
)
# auhl2003's default dt for cells deformed with --stretch: half of
# make_protocol's 0.012, at which stretched FENE bonds break (DEFECTS.md D-013).
AUHL_STRETCH_DT = 0.006
# Options that change a set's results: recorded in set.json and compared.
SET_OPTIONS: tuple[str, ...] = ("n_beads", "n_chains", "min_beads", "root_seed")
SET_OPTIONS += ("start_kuhn_length", "alignment")
# Options newer than some recorded sets: the value a set without them had.
SET_DEFAULTS = {"alignment": 0.0}
SET_OPTIONS += ("angle_distribution", "prepack", "stretch", "stretch_frame")
SET_OPTIONS += ("protocol", *PROTOCOL_OPTIONS)
SET_OPTIONS += ("production_steps",)

# ============================================================
# PRIVATE HELPERS
# ============================================================


def _kappa(text: str) -> float:
    """Return a bending stiffness given on the command line as a finite float."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(value) or "_" in text:
        raise argparse.ArgumentTypeError(f"not a finite number: {text!r}")
    return value


def _default_jobs() -> int:
    """Return the cores this process may use (macOS: the performance cores)."""
    if hasattr(os, "sched_getaffinity"):  # Linux: respects the scheduler's allocation
        return len(os.sched_getaffinity(0))
    for name in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
        try:
            out = subprocess.run(
                ["sysctl", "-n", name], capture_output=True, text=True, check=True
            )
            return int(out.stdout)
        except (OSError, subprocess.CalledProcessError, ValueError):
            continue
    return os.cpu_count() or 1


def _add_preparation_arguments(ap: argparse.ArgumentParser) -> None:
    """Add the options that choose how the melts are prepared."""
    g = ap.add_argument_group("preparation")
    g.add_argument(
        "--start-kuhn-length", action="store_true",
        help="grow chains with the melt Kuhn length, not freely jointed walks",
    )  # fmt: skip
    g.add_argument(
        "--angle-distribution", choices=("fixed", "cone", "boltzmann"),
        help="bond angles of the --start-kuhn-length walks (default: fixed)",
    )  # fmt: skip
    g.add_argument(
        "--alignment", type=float, default=0.0,
        help="start with the bonds aligned along z at this bond orientational "
        "order, in [0, 1] (build_melt; default 0: isotropic)",
    )  # fmt: skip
    g.add_argument(
        "--prepack", choices=("auhl", "gamers_style"),
        help="rearrange whole chains before LAMMPS (default: no pre-packing)",
    )  # fmt: skip
    g.add_argument(
        "--stretch", type=float,
        help="deform the cell by a volume-preserving stretch along z of this "
        "Hencky strain, after any pre-packing (affine; default: no such step)",
    )  # fmt: skip
    g.add_argument(
        "--stretch-frame", choices=("cell", "chains"),
        help="cell: deform the box with the chains, which changes only the "
        "orientation; chains: deform each chain in the unchanged box, which "
        "also disturbs the density (default: cell)",
    )  # fmt: skip
    g.add_argument(
        "--protocol", choices=PROTOCOLS, default=PROTOCOLS[0],
        help="LAMMPS preparation protocol (default: fast_pushoff)",
    )  # fmt: skip
    g.add_argument(
        "--steps-per-ps", type=int,
        help="21step: MD steps per ps of the published scheme (default: 1000)",
    )  # fmt: skip
    g.add_argument(
        "--mainsteps", type=int,
        help="gamers, svaneborg2016: main force-capped stage, steps",
    )  # fmt: skip
    g.add_argument("--pushoff-time", type=float, help="auhl2003: push-off, tau")
    g.add_argument("--n-stages", type=int, help="auhl2003: number of r_fc stages")
    g.add_argument(
        "--dt", type=float,
        help="auhl2003: push-off timestep, tau (default: 0.012; 0.006 with --stretch)",
    )  # fmt: skip
    g.add_argument("--gamma", type=float, help="auhl2003: Langevin friction")


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # ----- ensemble -----
    g = ap.add_argument_group("ensemble")
    g.add_argument(
        "--runs",
        type=Path,
        default=Path("kg_runs"),
        help="directory for the run sets (default: kg_runs in the current directory)",
    )
    g.add_argument(
        "--kappa", type=_kappa, nargs="+", default=[0.0, 1.5], metavar="K",
        help="bending stiffnesses, k_B T (default: 0.0 1.5)",
    )  # fmt: skip
    g.add_argument("--replicas", type=int, default=4, help="replicas per kappa")
    g.add_argument(
        "--n-beads", type=int, default=50, help="beads per chain, at least 3"
    )
    g.add_argument(
        "--n-chains", type=int,
        help="chains per melt (default: the set's existing count, else the "
        "fewest with box >= 3 R_g and >= --min-beads beads)",
    )  # fmt: skip
    g.add_argument(
        "--min-beads", type=int, default=50_000, help="smallest default system"
    )
    g.add_argument(
        "--root-seed", type=int, default=20261202,
        help="base seed, from which every replica's own seed is derived",
    )  # fmt: skip
    _add_preparation_arguments(ap)
    # ----- running -----
    g = ap.add_argument_group("running")
    g.add_argument(
        "--production-steps", type=int, default=2_000_000,
        help="production steps, dt = 0.01 tau (default: 2000000 = 20000 tau)",
    )  # fmt: skip
    g.add_argument(
        "--checkpoint-steps", type=int, default=200_000,
        help="production steps between checkpoints (default: 200000)",
    )  # fmt: skip
    g.add_argument(
        "--lammps", default="lmp",
        help="LAMMPS command; may include a launcher, e.g. 'mpirun -np 4 lmp'",
    )  # fmt: skip
    g.add_argument(
        "--jobs", type=int,
        help="simultaneous LAMMPS runs (default: one per available core; on "
        "macOS per performance core)",
    )  # fmt: skip
    return ap


def _lammps_info(command: list[str]) -> tuple[str, set[str]]:
    """Return the version line and the words LAMMPS prints with -h.

    The words include the installed packages and the style names. Both are
    empty if the command does not answer like LAMMPS.
    """
    try:
        done = subprocess.run(
            [*command, "-h"], capture_output=True, text=True, check=False, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired):
        return "", set()
    lines = done.stdout.split("\n")
    version = next((ln.strip() for ln in lines if "Simulator" in ln), "")
    if "Installed packages:" not in lines:
        return version, set()
    return version, set(done.stdout.split())


def _check_stretch(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Exit with a usage error if --stretch or --stretch-frame is misplaced.

    Sets a.dt to AUHL_STRETCH_DT for --protocol auhl2003 with --stretch and
    no --dt.
    """
    if a.stretch is None:
        if a.stretch_frame is not None:
            ap.error("--stretch-frame needs --stretch")
        return
    if not math.isfinite(a.stretch):
        ap.error(f"--stretch must be a finite number, got {a.stretch}")
    if a.alignment > 0.0:
        ap.error(
            "--stretch and --alignment are two alignment artifacts; a cell "
            "gets one of them"
        )
    if a.protocol == "auhl2003" and a.dt is None:
        a.dt = AUHL_STRETCH_DT


def _check_values(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Exit with a usage error if an option is out of range or misplaced."""
    if a.angle_distribution is not None and not a.start_kuhn_length:
        ap.error("--angle-distribution needs --start-kuhn-length")
    for option, protocols in PROTOCOL_OPTIONS.items():
        value = getattr(a, option)
        flag = "--" + option.replace("_", "-")
        if value is not None and a.protocol not in protocols:
            ap.error(f"{flag} is only for --protocol {' or '.join(protocols)}")
        if value is not None and not value > 0:
            ap.error(f"{flag} must be positive, got {value}")
    if not 0.0 <= a.alignment <= 1.0:
        ap.error(f"--alignment must be in [0, 1], got {a.alignment}")
    if a.alignment > 0.0 and a.prepack == "auhl":
        ap.error(
            "--prepack auhl rotates and reflects chains, which would undo "
            "--alignment; use --prepack gamers_style"
        )
    _check_stretch(ap, a)
    if a.protocol == "auhl2003" and not a.start_kuhn_length:
        ap.error(
            "--protocol auhl2003 needs --start-kuhn-length: beads i and i + 2 "
            "of freely jointed walks can start on top of each other"
        )
    if a.n_beads < 3:
        ap.error(
            f"--n-beads must be at least 3 (a chain needs an angle), got {a.n_beads}"
        )
    names = ("replicas", "min_beads", "production_steps", "n_chains", "jobs")
    for name in (*names, "checkpoint_steps"):
        value = getattr(a, name)
        if value is not None and value < 1:
            ap.error(f"--{name.replace('_', '-')} must be at least 1, got {value}")
    if not 0 <= a.root_seed < 2**63:
        ap.error(f"--root-seed must be a non-negative integer, got {a.root_seed}")


def _check_tools(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Exit with a usage error if LAMMPS or a Python package is missing.

    Sets a.lammps_command (the split --lammps) and a.lammps_version.
    """
    needed = {"numba": a.prepack, "scipy": a.protocol in TABLE_PROTOCOLS}
    for module, wanted in needed.items():
        if wanted and importlib.util.find_spec(module) is None:
            ap.error(f"this preparation needs the Python package {module}")
    a.lammps_command = shlex.split(a.lammps)
    if not a.lammps_command or shutil.which(a.lammps_command[0]) is None:
        ap.error(f"LAMMPS not found: {a.lammps!r} (set --lammps)")
    a.lammps_version, words = _lammps_info(a.lammps_command)
    # No package list: not checked (a wrapper script, say); LAMMPS will report.
    missing = ({"MOLECULE"} | PROTOCOL_NEEDS.get(a.protocol, set())) - words
    if words and missing:
        ap.error(
            f"{a.lammps!r} lacks the LAMMPS package or style "
            f"{', '.join(sorted(missing))}"
        )


def _set_suffix(a: argparse.Namespace) -> str:
    """Return the part of a run set's name that says how it is prepared."""
    suffix = "_fjc"  # seeds.json "preparation"
    if a.start_kuhn_length:
        suffix = f"_msid_matching_{a.angle_distribution or 'fixed'}"
    if a.alignment > 0.0:
        suffix += f"_align{a.alignment:g}"
    if a.prepack:
        suffix += f"_prepack_{a.prepack}"
    if a.stretch is not None:
        suffix += f"_affine{a.stretch:g}"
        suffix += "_chains" if a.stretch_frame == "chains" else ""
    if a.protocol != PROTOCOLS[0]:
        suffix += f"_{a.protocol}"
    return suffix


def _replica_seed(root_seed: int, n_beads: int, kappa: float, replica: int) -> int:
    """Return the root seed of one replica (SEED_SCHEME)."""
    key = (n_beads, round(1e6 * kappa) % 2**32, replica)
    return int(np.random.SeedSequence(root_seed, spawn_key=key).generate_state(1)[0])


def _read_json(path: Path) -> dict[str, Any] | None:
    """Return the JSON object in path, or None if it is missing or unreadable."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _check_set(a: argparse.Namespace, kappa: float, set_dir: Path) -> None:
    """Record the set's options in set.json, or stop if they differ from it.

    An option left at "not given" (None) now is not compared: the set's value
    applies (--n-chains) or make_protocol's default does.
    """
    now = {name: getattr(a, name) for name in SET_OPTIONS} | {"kappa": kappa}
    recorded = _read_json(set_dir / "set.json")
    if recorded is None:
        if any(set_dir.glob("rep*")):
            print(f"warning: {set_dir} has no set.json; its options are not checked",
                  file=sys.stderr, flush=True)  # fmt: skip
            return
        set_dir.mkdir(parents=True, exist_ok=True)
        write_json(set_dir / "set.json", now)
        return
    different = [
        f"{name}: set has {recorded.get(name)!r}, now {value!r}"
        for name, value in now.items()
        if value is not None and recorded.get(name, SET_DEFAULTS.get(name)) != value
    ]
    if different:
        raise SystemExit(
            f"{set_dir} was made with other options ({'; '.join(different)}). "
            "Use the same options, or another --runs directory."
        )


@dataclass
class _Session:
    """What one invocation holds: options, lock files, child processes, stop flag."""

    a: argparse.Namespace
    locks: set[Path] = field(default_factory=set)
    children: set[subprocess.Popen[bytes]] = field(default_factory=set)
    signals: list[int] = field(default_factory=list)
    guard: threading.Lock = field(default_factory=threading.Lock)
    stop: threading.Event = field(default_factory=threading.Event)

    def lock(self, replica: Path) -> bool:
        """Take the replica's lock file; return False if another run holds it."""
        replica.mkdir(parents=True, exist_ok=True)
        path = replica / ".lock"
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.write(descriptor, f"{os.getpid()}\n".encode())
        os.close(descriptor)
        with self.guard:
            self.locks.add(path)
        return True

    def unlock(self, replica: Path | None = None) -> None:
        """Remove the replica's lock file, or every lock file held (None)."""
        with self.guard:
            paths = set(self.locks) if replica is None else {replica / ".lock"}
            for path in paths & self.locks:
                path.unlink(missing_ok=True)
            self.locks -= paths

    def call(self, command: list[str], cwd: Path | None = None) -> int:
        """Run a child process to its end; return its status, 1 if stopping."""
        with self.guard:
            if self.stop.is_set():
                return 1
            child = subprocess.Popen(command, cwd=cwd)
            self.children.add(child)
        status = child.wait()
        with self.guard:
            self.children.discard(child)
        return status

    def on_signal(self, signum: int, _frame: object) -> None:
        """Signal handler: start nothing more and terminate the child processes."""
        self.signals.append(signum)
        self.stop.set()
        with self.guard:
            for child in self.children:
                child.terminate()
        print(f"stopping on signal {signum}", file=sys.stderr, flush=True)


def _module(session: _Session, name: str, *arguments: object) -> bool:
    """Run a module of this package as a child process; return whether it succeeded."""
    command = [sys.executable, "-m", f"polyequil.kg.{name}", *map(str, arguments)]
    return session.call(command) == 0


def _provenance(a: argparse.Namespace) -> dict[str, Any]:
    """Return what produced a replica besides its seeds.json parameters."""
    files = ["driver.py", "build_melt.py", "_data.py", "production.in", "resume.in"]
    files.append(f"{a.protocol}.in")
    if a.prepack:
        files.append("prepack.py")
    if a.stretch is not None:
        files.append("affine.py")
    if a.protocol in TABLE_PROTOCOLS:
        files += ["make_protocol.py", "handover.in"]
    return {
        "command_line": sys.argv[1:],
        "production_steps": a.production_steps,
        "fast_dumps_until_step": min(FAST_UNTIL, a.production_steps),
        "lammps_command": a.lammps_command,
        "lammps_version": a.lammps_version,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sha256": {
            name: hashlib.sha256((KG / name).read_bytes()).hexdigest()
            for name in sorted(files)
        },
    }


def _build(session: _Session, kappa: float, replica: Path, r: int) -> bool:
    """Build the cell and protocol files of one replica; return success."""
    a = session.a
    seeds_path = replica / "seeds.json"
    n_chains = a.n_chains
    if n_chains is None:  # match replicas already built for this set
        built = map(_read_json, sorted(replica.parent.glob("rep*/seeds.json")))
        n_chains = next((s["n_chains"] for s in built if s), None)
    seed = _replica_seed(a.root_seed, a.n_beads, kappa, r)
    build = ["--n-beads", a.n_beads, "--kappa", kappa, "--root-seed", seed]
    build += ["--min-beads", a.min_beads]
    if a.start_kuhn_length:
        build += ["--start-kuhn-length"]
        build += ["--angle-distribution", a.angle_distribution or "fixed"]
    if a.alignment > 0.0:
        build += ["--alignment", a.alignment]
    if n_chains is not None:
        build += ["--n-chains", n_chains]
    if not _module(session, "build_melt", replica, *build):
        return False
    seeds = json.loads(seeds_path.read_text())
    seeds |= {"protocol": f"{a.protocol}.in", "seed_scheme": SEED_SCHEME}
    write_json(seeds_path, seeds)
    if a.prepack and not _module(session, "prepack", replica, "--method", a.prepack):
        return False
    if a.stretch is not None and not _module(
        session, "affine", replica, f"--stretch={a.stretch!r}",
        "--frame", a.stretch_frame or "cell",
    ):  # fmt: skip
        return False
    if a.protocol not in TABLE_PROTOCOLS:
        return True
    options: list[object] = []
    for option in PROTOCOL_OPTIONS:
        if getattr(a, option) is not None:
            options += ["--" + option.replace("_", "-"), getattr(a, option)]
    return _module(session, "make_protocol", replica, f"{a.protocol}.in", *options)


def _prepare(session: _Session, kappa: float, replica: Path, r: int) -> bool:
    """Make one replica directory ready for LAMMPS; return success.

    A replica already prepared (it has a .prepared file and a readable
    seeds.json) is not rebuilt; only its provenance is refreshed.
    """
    seeds_path, marker = replica / "seeds.json", replica / ".prepared"
    if not (marker.exists() and _read_json(seeds_path)):
        marker.unlink(missing_ok=True)
        if not _build(session, kappa, replica, r):
            return False
    seeds = json.loads(seeds_path.read_text())
    write_json(seeds_path, seeds | {"provenance": _provenance(session.a)})
    marker.touch()
    return True


def _checkpoints(replica: Path) -> list[tuple[int, Path]]:
    """Return the replica's production checkpoints as (step, file), newest first."""
    found = []
    for path in replica.glob("checkpoint.*.restart"):
        step = path.name.split(".")[1]
        if step.isdigit():
            found.append((int(step), path))
    return sorted(found, reverse=True)


def _lammps(
    session: _Session, replica: Path, script: str, variables: dict[str, object]
) -> bool:
    """Run LAMMPS on a file of this directory in the replica directory."""
    command = [*session.a.lammps_command, "-in", str(KG / script), "-nocite"]
    command += ["-screen", "none"]
    if script == "resume.in":  # keep the log of the first part
        command += ["-log", "log.resume.lammps"]
    for name, value in variables.items():
        command += ["-var", name, str(value)]
    return session.call(command, cwd=replica) == 0


def _resume(
    session: _Session, replica: Path, variables: dict[str, object]
) -> bool | None:
    """Continue production from the newest readable checkpoint.

    Returns
    -------
    bool or None
        Whether the replica finished; None if no checkpoint could be read, so
        the replica must start again.
    """
    seeds_path = replica / "seeds.json"
    for step, path in _checkpoints(replica):
        seeds = json.loads(seeds_path.read_text())
        resumes = seeds.get("resumes", [])
        # A new seed: the restart file does not keep the random-number state.
        entropy = [seeds["langevin_seed"], step, len(resumes)]
        lseed = int(np.random.SeedSequence(entropy).generate_state(1)[0]) % MAX_SEED + 1
        resumes.append({"from_step": step, "langevin_seed": lseed})
        write_json(seeds_path, seeds | {"resumes": resumes})
        truncate_dump(replica / "traj.lammpstrj", step)
        print(f"resuming {replica} from step {step}", flush=True)
        extra = {"checkpoint": path.name, "lseed": lseed}
        if _lammps(session, replica, "resume.in", variables | extra):
            return True
        if session.stop.is_set() or _checkpoints(replica)[0][0] > step:
            return False  # interrupted, or it failed after reading the checkpoint
        print(f"{path} could not be continued; trying an earlier one",
              file=sys.stderr, flush=True)  # fmt: skip
    return None


def _simulate(session: _Session, kappa: float, replica: Path) -> bool:
    """Run LAMMPS in one prepared replica directory; return whether it finished.

    Production continues from its newest checkpoint if there is one; otherwise
    the replica runs its protocol, with the seeds recorded in its seeds.json,
    and then production.
    """
    a = session.a
    seeds = json.loads((replica / "seeds.json").read_text())
    variables: dict[str, object] = {
        "kg": KG,
        "ktheta": kappa,
        "nprod": a.production_steps,
        "fastuntil": min(FAST_UNTIL, a.production_steps),
        "checkpointevery": a.checkpoint_steps,
    }
    ok = _resume(session, replica, variables)
    if ok is None:
        for _, path in _checkpoints(replica):  # none usable: start again
            path.unlink()
        start = {"vseed": seeds["velocity_seed"], "lseed": seeds["langevin_seed"]}
        # Absent for freely jointed walks: fast_pushoff.in's default applies.
        if "initial_step_length" in seeds:
            start["r0push"] = seeds["initial_step_length"]
        if a.steps_per_ps is not None:
            start["stepsperps"] = a.steps_per_ps
        ok = _lammps(session, replica, seeds["protocol"], variables | start)
    if ok:
        for _, path in _checkpoints(replica):
            path.unlink()
        print(f"done: {replica}", flush=True)
    elif not session.stop.is_set():
        print(f"FAILED: {replica} (see {replica}/log*.lammps)",
              file=sys.stderr, flush=True)  # fmt: skip
    return ok


def _replica(session: _Session, kappa: float, replica: Path, r: int) -> bool:
    """Prepare and run one replica; return False if it failed or was stopped."""
    if (replica / "final.data").exists():
        print(f"skip (done): {replica}", flush=True)
        return True
    if not session.lock(replica):
        print(f"skip (locked by another run): {replica}", flush=True)
        return True
    try:
        if not _prepare(session, kappa, replica, r):
            if not session.stop.is_set():
                print(f"FAILED to prepare: {replica}", file=sys.stderr, flush=True)
            return False
        return _simulate(session, kappa, replica)
    finally:
        session.unlock(replica)


# ============================================================
# PUBLIC API
# ============================================================


def truncate_dump(path: Path, last_step: int) -> None:
    r"""Cut a LAMMPS text dump back to its frames with step <= last_step.

    Frames are searched from the end of the file, so the cost depends on what
    is removed, not on the file's size. A last frame that was cut off while
    being written is removed too. A missing file is left alone.

    Parameters
    ----------
    path : Path
        Dump file with frames in increasing step order.
    last_step : int
        Last step to keep.

    Raises
    ------
    ValidationError
        If last_step is negative.

    Examples
    --------
    >>> import tempfile
    >>> frames = [f"ITEM: TIMESTEP\n{step}\nITEM: ATOMS id\n1\n" for step in (0, 5, 10)]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = Path(tmp) / "traj.lammpstrj"
    ...     _ = path.write_text("".join(frames) + "ITEM: TIMESTEP\n1")
    ...     truncate_dump(path, 5)
    ...     path.read_text() == "".join(frames[:2])
    True
    """
    if last_step < 0:
        raise ValidationError(f"last_step must be at least 0, got {last_step}")
    if not path.exists() or path.stat().st_size == 0:
        return
    marker = b"ITEM: TIMESTEP\n"
    with path.open("r+b") as file, mmap.mmap(file.fileno(), 0) as text:
        end = len(text)
        for _ in range(end // len(marker) + 1):  # at most one pass per frame
            start = text.rfind(marker, 0, end)
            if start < 0:
                end = 0
                break
            line_end = text.find(b"\n", start + len(marker), end)
            step = text[start + len(marker) : max(line_end, 0)]
            if line_end > 0 and step.strip().isdigit() and int(step) <= last_step:
                break
            end = start
    os.truncate(path, end)


# ============================================================
# __main__
# ============================================================


def main() -> None:
    """Build and run every unfinished replica, several at once."""
    ap = _parser()
    a = ap.parse_args()
    _check_values(ap, a)
    session = _Session(a)
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, session.on_signal)
    _check_tools(ap, a)
    jobs = a.jobs or _default_jobs()
    runs = a.runs.resolve()  # absolute: each replica runs in its own directory
    suffix = _set_suffix(a)
    tasks = []
    for kappa in a.kappa:
        set_dir = runs / f"N{a.n_beads}_k{kappa}{suffix}"
        _check_set(a, kappa, set_dir)
        tasks += [(kappa, set_dir / f"rep{r:03d}", r) for r in range(a.replicas)]
    print(
        f"{len(tasks)} replicas in {runs}, {jobs} at a time, "
        f"{a.production_steps} production steps each",
        flush=True,
    )
    try:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            done = list(pool.map(lambda task: _replica(session, *task), tasks))
    finally:
        session.unlock()
    if session.signals:
        raise SystemExit(128 + session.signals[0])
    if not all(done):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
