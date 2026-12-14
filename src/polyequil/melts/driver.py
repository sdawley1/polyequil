"""
Build an ensemble of bead-spring melts and run it: the one driver of every model.

A model (polyequil.melts.model.Model) is a folder with a LAMMPS force field
and a few hooks, and main(model) is its command. Every melt is prepared as a
Kremer-Grest melt (WCA, T = 1, rho = 0.85). For the Kremer-Grest model itself
(polyequil-kg) NVT production follows at once. For a model with a switch-on
(polyequil-grest, polyequil-hsu-kremer) the model's interactions are then
switched on at constant pressure, a thermal history follows, and the
productions run in a box all replicas of a set share. Two user's guides
follow, which are what --help shows: the first for polyequil-kg, the second
for a model with a switch-on. Notes for developers end the text.

Build and run an ensemble of Kremer-Grest melts: the one command to prepare them.

For every bending stiffness and replica the driver builds the starting cell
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
  svaneborg2016 or auhl2003: the LAMMPS file protocols/<protocol>.in; each
  file's header describes it. --steps-per-ps (21step), --mainsteps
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
the modules and LAMMPS files used. If a later invocation continues the
replica with other files or versions, that provenance is appended to
"later_provenance" with what it was first used for when LAMMPS was started
with it ("continued production" from a checkpoint, or "protocol and
production").

Replicas are prepared and run --jobs at a time; each one is built and then
simulated by the same worker, so the first LAMMPS runs start while later
replicas are still being built.

Interrupting: SIGTERM, Ctrl-C (SIGINT), SIGHUP or Ctrl-backslash (SIGQUIT) is
passed to every running child process with the processes it started (each runs in
a session and process group of its own, so the LAMMPS of a --lammps wrapper
that does not exec stops too); nothing more starts, a child still running
10 s later is killed (SIGKILL), the .lock files are removed, and the command
exits with 128 + the signal once every child is gone. A signal ignored when
the command starts (SIGHUP under nohup) stays ignored: a command started with
& from a script ignores SIGINT and SIGQUIT, so send it SIGTERM. As the
children are in sessions of their own, Ctrl-Z does not suspend them, and
SIGKILL of the command leaves them running.
A replica being worked on holds a .lock file, so a second invocation into the
same directory skips it, says so on stderr (NOT RUN) and ends with exit status
1, since it leaves the set incomplete; delete a .lock left behind by a crash.
Re-running the same command continues: a replica that was prepared is not
rebuilt, and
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

Build an ensemble of melts of an attractive bead-spring model and run it.

A melt is prepared exactly as polyequil-kg prepares it (the same options, the
same cell, the same preparation protocol: WCA, T = 1, rho = 0.85; see
polyequil-kg --help). Then, instead of polyequil-kg's production:

1. switch-on: the model's interactions replace WCA and the melt relaxes at
   constant pressure --pressure and T = 1 for --switch-time;
2. the thermal history --history takes it to --temperature in one or more
   constant-pressure stages;
3. NVT production of --production-steps steps after each stage, in the box
   all replicas of the set share.

One timestep, --timestep (default 0.005 tau), is used for the switch-on, the
stages and the productions: the pressure of a Langevin melt depends on the
timestep, so a production at another timestep than the stage that fixed its
volume would not be at --pressure. Times (--switch-time, --hold-time,
--step-time) are in tau and become steps of --timestep; --production-steps
and --checkpoint-steps are in steps. A production writes frames every 500
steps for its first 10000 steps and every 10000 steps afterwards (every 2.5
tau for 50 tau, then every 50 tau, at the default timestep).

The histories and the options each needs (--temperature and --switch-time
always; a time has no default, and an option of another history is refused):

- isothermal (--hold-time): the same run as quench, except for the frames it
  writes: the thermostat's target jumps from 1 to --temperature and the melt
  is held there for --hold-time; then production. Any T > 0. It is "isothermal"
  only after the jump has decayed; a melt that was never away from
  --temperature is not made by this command.
- quench (--hold-time): that stage, for T < 1, with frames on the dense grid
  for the first 100 tau after the jump: the stage's trajectory is the record
  of the quench (below).
- cooling (--cooling-rate, --hold-time): the thermostat's target goes down
  linearly in time at --cooling-rate, (1 - T) / rate in all, then the hold
  and production.
- stepwise (--temperature-step, --step-time): down by --temperature-step at a
  time, --step-time at each temperature and a production at each (a last
  shorter step if the step does not divide 1 - T; none at T = 1).

A jump of the thermostat is not a jump of the temperature. What changes at
t = 0 is the thermostat's target; the kinetic temperature follows over a few
damping times (2 tau): after a jump from 1 to 0.5 it is about 0.8 at 1 tau,
0.7 at 2 tau and 0.6 at 5 tau.
The same holds, by a smaller amount, for a ramp and for every step of
stepwise cooling. Times are counted from the jump of the target.

Not every state point has a liquid. At --pressure 0 and a high enough
temperature an attractive model has no liquid at all, and the box of a
constant-pressure run grows without bound. The switch-on and every stage
stop with an ERROR in their log when the density falls below a floor
(LAMMPS variable rhomin, 0.3 by default; a model may pass another value):
choose another --temperature or --pressure.

The shared box, in two passes. Production is at constant volume, and every
replica of a set gets the same volume, so that all have the same box and the
same wavevectors: S(k) and the fluctuations that go into the indices can then
be averaged over replicas mode by mode, and V is one number in the
fluctuation formulas. The volume is the set's mean because at constant
pressure each replica settles at its own; the mean is the best estimate of
the volume at --pressure, and each replica is strained to it by a fraction
of a percent. Pass A: every replica of the set runs the stage, which ends
with the replica's own time-averaged volume (volume.txt: the mean over the
second half of the hold, sampled every step). Only when all replicas have
finished it does the driver average their volumes with equal weights and
record, in <set>/volumes.json, the mean, each replica's own volume and
density, the linear strain (V_mean / V)^(1/3) - 1 the replica is given, and
the production box ("box_lengths"): the mean volume in the shape of the cell
the set's replicas were built with (box_lengths in their seeds.json, which
must agree; constant pressure is isotropic and keeps the shape). Pass B:
every replica runs its production in that box. The three edges are computed
once per set and passed to every replica as the same text, so the replicas'
boxes are equal bit for bit, as averaging over replicas requires. Stepwise
cooling repeats the two passes at every temperature; a replica's next stage
continues from the end of its constant-pressure hold, not from its
production.

Is the averaged volume stationary? volume.txt also holds the means of the
first and of the second half of the averaging window and the variance of
the volume in it; volumes.json and seeds.json record them per replica
("volume_first_half", "volume_second_half", "volume_variance"). Per stage,
volumes.json records "half_mean_drift", the mean over the replicas of
(second-half mean - first-half mean), and "replica_spread", the sample
standard deviation (n - 1) of the replicas' mean volumes. The driver prints
a warning naming the set and the stage when abs(half_mean_drift) >
replica_spread: the volume was then still moving, during the window, by
more than the replicas differ from each other, and the hold was too short.
The productions are run all the same; judge them with that in mind, or make
another set with a longer --hold-time or --step-time. With one replica
there is no spread (null) and no warning.

A quench is recorded at constant pressure: its record is the stage's
trajectory, T<temperature>/traj.stage.lammpstrj, with t = 0 at the jump of
the thermostat's target, not the production's traj.lammpstrj. In that file
(as in every stage's) the box changes from frame to frame and differs from
replica to replica: each replica has its own volume at every instant, so
its wavevectors are its own, and S(k) of a stage cannot be averaged over
replicas mode by mode (average it in bins of the wavenumber, or use
real-space quantities). Only the productions share a box. The stage's box also does
not start at the origin (the barostat scales it about its centre, so its
lower corner moves): read the box of every frame, never that of the first
one for all. A production's box is put back at 0 <= x < L, where it stays.

When a replica fails. If a replica has not finished a stage (it failed, was
interrupted, or another invocation holds it), no average is taken over the
others and the set stops there, with the reason on stderr (FAILED: what
failed and where; NO MEAN VOLUME: the set) and exit status 1; other sets go
on. Look at the replica's log*.lammps files (in rep<NNN>/ for the
preparation and the switch-on, in rep<NNN>/T<temperature>/ for a stage or
production; a line starting with ERROR), fix the cause (a .lock left by a
crash is deleted by hand) and run the same command again: finished replicas
are skipped and the missing one continues from its last checkpoint. If the
driver says that no checkpoint of a stage could be continued, delete that
stage's stage.checkpoint.*.restart files to have the stage start again. The
seeds of a first attempt are fixed, so a replica that fails for a reason of
its own before its first checkpoint fails again; the set then cannot be
completed and another one is made (another --root-seed or --runs).

A replica is never dropped from a set, and a set has one box. The mean
volume is over all the replicas: once it is fixed, asking for more or fewer
--replicas is refused, because the mean, and with it the box of the
productions already run, would change; and before it is fixed, a set that
has replica directories beyond --replicas is refused too (a replica that
failed is not left out by asking for fewer). A volumes.json that cannot be
read is an error, and one that is missing is written again only if it comes
out as the box the productions already run were given. For more statistics
make another set with all the replicas wanted (another --runs directory, or
another --root-seed there); its box is its own.

Runs go to RUNS/<model>_N<n-beads>_k<kappa><polyequil-kg's preparation
suffix>_<history>_T<temperature>_P<pressure>/rep<NNN>/ (--runs; numbers in
%g format). A replica directory holds the cell and the protocol's files as
in polyequil-kg, tables/ (the model's tabulated potentials),
switchon.restart and one directory T<temperature>/ per stage with
log.stage.lammps, traj.stage.lammpstrj, stage.restart, volume.txt (and
log.stage_resume.lammps if the stage was continued) and then
log.production.lammps, traj.lammpstrj, final.data, final.restart. set.json
records the options that change results (polyequil-kg's and the history's,
the model, the timestep and the fraction of the hold that is averaged); a
later invocation with other options is refused.

Seeds: a replica's root seed is polyequil-kg's (the same replica starts from
the same cell for every model and history). Each stage, each production and
the switch-on take a Langevin seed of their own, derived from the root
seed. A continuation from a checkpoint takes a new seed: "stage_resumes" (a
stage) and "resumes" (a production) in seeds.json list them with the step
continued from. seeds.json records the seeds under "stages", with each
stage's schedule, volumes and strain; the timestep; the model's own record
under "model"; the damping times of the thermostat (2 tau) and of the
barostat (10 tau) under "damping_times"; and under "provenance" the command
line, the versions and the SHA-256 of the files used. If a later invocation
continues the replica with other files or versions, that provenance is
appended to "later_provenance" with what it was first used for.

Interrupting and re-running: as polyequil-kg. SIGTERM, Ctrl-C, SIGHUP or
Ctrl-backslash stops the child processes with the processes they started; a
replica being worked on holds a .lock file; re-running the same command
continues.
A finished stage or production is skipped. Stages
and productions write a checkpoint every --checkpoint-steps steps
(stage.checkpoint.<step>.restart and checkpoint.<step>.restart; deleted when
the stage or production is finished) and an interrupted one continues from
its newest, with a new Langevin seed and its trajectory cut back to the
checkpoint, so every frame is there once; it is another realisation from
the checkpoint on, not the step-for-step continuation. A stage keeps its
step counter, so a cooling ramp goes on from the temperature it had reached.
An interrupted stage without a checkpoint starts again from the restart
file it began with, with the same seed (it replaces the attempt). A
production whose checkpoints all fail to continue starts again by itself; a
stage does not (it may be a long cooling run): its checkpoints are kept and
deleted by the user only.

The volume of an interrupted stage. volume.txt is always the mean over the
whole averaging window (the last half of the hold), sampled in one run: its
third number, the sample count, is the same whether or not the stage was
interrupted. A stage writes no checkpoint inside the window and the driver
ignores one found there (saying so): a stage interrupted inside the window
continues from the last checkpoint before it and runs the whole window
again: at most the window and --checkpoint-steps more are repeated. A stage
with fewer than --checkpoint-steps steps before its window has no checkpoint
and is repeated whole. log.stage.lammps of a resumed stage has one thermo
block per run; the last (polyequil.io.lammps.read_log's default) runs from
the last checkpoint to the end and holds the whole window. For the whole
stage, take the blocks in order and drop from each the rows after the first
step of the next.

Choices that are ours: every time is required, none has a default
(--switch-time, --hold-time, --step-time, --cooling-rate: the models differ);
stepwise cooling has no production at T = 1; a quench must go to T < 1
(isothermal accepts any T > 0); the default --runs is polyequil-kg's
(kg_runs: the set names start with the model, so they do not collide).

Usage (one line each):
    polyequil-<model> --history isothermal --temperature 0.5 --switch-time 500
        --hold-time 5000
    polyequil-<model> --history cooling --temperature 0.3 --cooling-rate 1e-5
        --switch-time 500 --hold-time 5000 --replicas 8
    polyequil-<model> --history stepwise --temperature 0.4 --temperature-step 0.1
        --step-time 2000 --switch-time 500 --production-steps 500000


For developers. Everything above is the user's guide, in two parts: --help of
polyequil-kg shows the first, --help of a model with a switch-on the second,
with polyequil-<model> replaced by the command's name (polyequil-grest,
polyequil-hsu-kremer); the model's notes follow. This module is the script of
a command: each model's command calls main() with its Model
(polyequil.melts.model), and main() and its helpers report progress with
print (flush=True), as a script does; history, model and volume are library
code and print nothing.

The LAMMPS files. A replica's first session runs a protocol file of
protocols/. Where a protocol reaches the full Kremer-Grest force field it
includes forcefield.in of models/kg (variable wca: every model is prepared
with it), and it ends with `include "${nextfile}"`: the driver names
stages/production.in, the NVT production, for a model without a switch-on,
and stages/switch_on.in for the others. protocols is the directory
protocols/, passed to that session only (the table protocols include
handover.in from it); model is the model's folder, wca that of Kremer-Grest.
A continued production.in includes the force field from wca again, as the
protocol before it did.
After the switch-on a stage is stage.in (continued by stage_resume.in) and a
production nvt.in; resume.in continues a production, production.in or
nvt.in. The continuing files are told what to include by nextfile as well.
The driver passes the files of a model with a switch-on --timestep (as dtnpt
and dt), the damping times (TDAMP, PDAMP; the switch-on's as switchtdamp and
switchpdamp, names no protocol file defines, so no protocol's own value
replaces them) and the box edges (boxx, boxy, boxz), so no file's default
decides what seeds.json records. A stage starts its barostat anew
(stage.in), so that its thermostat and barostat have the stage's
temperature.

Seeds: stage_seeds takes them from SeedSequence(root seed,
spawn_key=(STAGE_SPAWN_KEY, stage, 0 or 1)) and switch_on_seed from
spawn_key=(STAGE_SPAWN_KEY, 0, 2) ("switch_on_langevin_seed" in seeds.json,
passed to switch_on.in as switchseed). The provenance names every file by
its path from this directory (driver.py, cell/build_melt.py,
protocols/gamers.in, stages/nvt.in, models/kg/forcefield.in; ../_run.py for
polyequil/_run.py), and the model's files as models/<model>/<file>, wherever
its folder is; only files the replica's runs use are listed.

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
import re
import shlex
import shutil
import sys
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ----- third party -----
import numpy as np

# ----- local -----
from polyequil._run import (
    MAX_SEED,
    add_verbose_argument,
    configure_logging,
    default_jobs,
    lammps_info,
    map_runs,
    read_json,
    start_run,
    stop_message,
    stop_on_sigterm,
    stop_runs,
    usage_errors,
    wait_run,
    write_json,
)
from polyequil.errors import FormatError, ValidationError
from polyequil.melts.history import (
    AVERAGE_FRACTION,
    HISTORIES,
    MAX_RUN_STEPS,
    Stage,
    schedule,
    temperature_label,
    time_steps,
)
from polyequil.melts.model import FORCEFIELD, Model
from polyequil.melts.runset import KG, MODELS, TABLES, TDAMP, model_variables
from polyequil.melts.volume import (
    box_edges,
    half_mean_drift,
    linear_strain,
    mean_volume,
    read_volume,
    read_volume_halves,
    replica_spread,
)

# ============================================================
# CONSTANTS
# ============================================================

HERE = Path(__file__).resolve().parent
PROTOCOLS_DIR = HERE / "protocols"  # the preparation protocols and handover.in
STAGES = HERE / "stages"  # production, switch-on, stages and their continuations
WCA = MODELS / KG  # the folder of the model every melt is prepared with
# The files of STAGES a model's replicas run, by Model.switch_on.
LAMMPS_FILES: dict[bool, tuple[str, ...]] = {
    False: ("production.in", "resume.in"),
    True: ("switch_on.in", "stage.in", "stage_resume.in", "nvt.in", "resume.in"),
}
# The modules a model's replicas use besides those that build the cell.
MODULES: dict[bool, tuple[str, ...]] = {
    False: ("driver.py", "model.py"),
    True: ("driver.py", "model.py", "history.py", "volume.py", "runset.py"),
}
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

# In the module docstring: where the user's guide of a model starts, by
# Model.switch_on, and where the notes for developers start.
GUIDES = {
    False: "Build and run an ensemble of Kremer-Grest melts",
    True: "Build an ensemble of melts of an attractive",
}
DEVELOPERS = "For developers."
DT_NPT = 0.005  # default --timestep, tau: switch-on, stages and productions
COMMAND = "polyequil-<model>"  # stands for the command's name in the guide
# Damping times, tau: passed to every run, so that what seeds.json records
# ("damping_times") is what was used and no file's default decides (D-022).
# The thermostat's, TDAMP, is in polyequil.melts.runset, with TABLES: the
# commands that read a set back share them.
PDAMP = 10.0  # barostat (fix nph): switch-on and stages
STAGE_SPAWN_KEY = 20261209  # marks the stage seeds among a root seed's streams
STAGE_SEED_SCHEME = (
    "numpy SeedSequence(root_seed, spawn_key=(20261209, stage, kind)), kind 0 "
    "stage and 1 production; first of 8 uint32 with (w mod 900000000) + 1 not "
    "used by the replica before; the switch-on likewise from spawn_key "
    "(20261209, 0, 2), taken after all of them"
)
SWITCH_ON_KIND = 2  # third entry of the switch-on's spawn key (stage 0)
# Options of the history: recorded in set.json after SET_OPTIONS and compared.
HISTORY_OPTIONS: tuple[str, ...] = ("history", "temperature", "pressure")
HISTORY_OPTIONS += ("switch_time", "hold_time", "cooling_rate", "temperature_step")
HISTORY_OPTIONS += ("step_time", "timestep")
# Named in the messages of polyequil.melts.history by parameter: a
# usage error names the flag that was typed as well.
HISTORY_FLAGS = ("temperature", *HISTORY_OPTIONS[3:8])
SWITCHED = ".switched"  # in a replica: the protocol and the switch-on are done
STAGE_DONE = ".stage_done"  # in a stage directory: the stage is done
STAGE_FILES = ("stage.restart", "volume.txt")  # what a stage leaves
STAGE_DUMP = "traj.stage.lammpstrj"  # the stage's trajectory (stage.in)
STAGE_CHECKPOINT = "stage.checkpoint.*.restart"  # stage.in's checkpoints
HALVES = ("volume_first_half", "volume_second_half", "volume_variance")

# ============================================================
# TYPES
# ============================================================


@dataclass
class _Session:
    """What one invocation holds: options, lock files, the signals, stop flag.

    The child processes are listed by polyequil._run (start_run), whose stop
    reaches their process groups (D-346).
    """

    a: argparse.Namespace
    locks: set[Path] = field(default_factory=set)
    signals: list[int] = field(default_factory=list)
    # The lock files' guard; on_signal never takes it (D-346).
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
        """Run a child process to its end; return its status, 1 if stopping.

        The child runs in a session of its own (start_run), so a stop signal
        reaches every process it starts, a --lammps wrapper's LAMMPS too.
        """
        if self.stop.is_set():
            return 1
        child = start_run(command, cwd)
        return 1 if child is None else wait_run(child)

    def on_signal(self, signum: int, _frame: object) -> None:
        """Signal handler: start nothing more, pass the signal to every child.

        The signal goes to each child's process group (stop_runs), and the
        handler returns: the threads wind down, main removes the lock files
        and exits with 128 + the first signal, and the main thread kills a
        group still alive after the grace period (map_runs, stop_on_sigterm).
        It takes no lock the main thread may hold (D-346): stop_runs takes an
        RLock, and only the first signal sets the flag, so a later one that
        interrupts Event.set does not wait for the event's own lock.
        """
        first = not self.signals
        self.signals.append(signum)
        if first:
            self.stop.set()
        stop_runs(signum)
        stop_message(
            lambda: print(f"stopping on signal {signum}", file=sys.stderr, flush=True)
        )


@dataclass
class _Run:
    """What one invocation works with besides the session."""

    model: Model
    session: _Session
    stages: list[Stage]
    switch_steps: int
    command_line: list[str]


@dataclass(frozen=True)
class _Part:
    """What differs between continuing a stage and continuing a production."""

    label: str  # after "resuming " in the progress line
    script: str  # the LAMMPS file that continues it
    nextfile: str  # the file that one includes: the run's own
    dump: str  # its trajectory, cut back to the checkpoint
    seed: str  # in its seeds.json record: the seed it started with
    resumes: str  # there: the list of its continuations
    used_for: str  # in the provenance, with the directory's name for {}
    checkpoints: Callable[[Path], list[tuple[int, Path]]]  # newest first
    starts_again: bool  # by itself, when no checkpoint can be continued


@dataclass
class _Set:
    """One run set: a stiffness, its directory and its replicas."""

    kappa: float
    directory: Path
    replicas: list[tuple[Path, int]]
    open: bool = True  # False once the set cannot go on in this invocation


# ============================================================
# PUBLIC API
# ============================================================


def stage_seeds(
    root_seed: int, n_stages: int, taken: Iterable[int] = ()
) -> list[tuple[int, int]]:
    """Return the Langevin seeds of a replica's stages and productions.

    Parameters
    ----------
    root_seed : int
        The replica's root seed (seeds.json "root_seed"), at least 0.
    n_stages : int
        Number of stages of the history, at least 0.
    taken : Iterable[int]
        Seeds the replica has used already (the protocol's velocity and
        Langevin seeds); none of them is returned.

    Returns
    -------
    list[tuple[int, int]]
        Per stage, (seed of the constant-pressure stage, seed of the NVT
        production that follows it): LAMMPS seeds in [1, 900000000], all
        different (STAGE_SEED_SCHEME).

    Raises
    ------
    ValidationError
        If root_seed or n_stages is negative.

    Examples
    --------
    >>> seeds = stage_seeds(20261202, 2)
    >>> len(seeds), len({seed for pair in seeds for seed in pair})
    (2, 4)
    >>> seeds == stage_seeds(20261202, 2)
    True
    """
    if root_seed < 0 or n_stages < 0:
        raise ValidationError(
            f"need root_seed >= 0 and n_stages >= 0, got {root_seed} and {n_stages}"
        )
    used = set(taken)
    seeds = []
    for index in range(n_stages):
        pair = []
        for kind in (0, 1):
            pair.append(_free_seed(root_seed, index, kind, used))
            used.add(pair[-1])
        seeds.append((pair[0], pair[1]))
    return seeds


def switch_on_seed(root_seed: int, taken: Iterable[int] = ()) -> int:
    """Return the Langevin seed of a replica's switch-on.

    Parameters
    ----------
    root_seed : int
        The replica's root seed (seeds.json "root_seed"), at least 0.
    taken : Iterable[int]
        Seeds the replica has used or been assigned already (the protocol's
        and those of stage_seeds); none of them is returned.

    Returns
    -------
    int
        A LAMMPS seed in [1, 900000000] from a stream of its own
        (STAGE_SEED_SCHEME), so the seeds stage_seeds gives do not depend on
        it.

    Raises
    ------
    ValidationError
        If root_seed is negative.

    Examples
    --------
    >>> seed = switch_on_seed(20261202)
    >>> seed == switch_on_seed(20261202), 1 <= seed <= 900000000
    (True, True)
    >>> switch_on_seed(20261202, taken=[seed]) != seed
    True
    """
    if root_seed < 0:
        raise ValidationError(f"need root_seed >= 0, got {root_seed}")
    return _free_seed(root_seed, 0, SWITCH_ON_KIND, set(taken))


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


def set_directories(model: Model, argv: Sequence[str]) -> list[Path]:
    """Return the run-set directories an invocation would make; makes nothing.

    One directory per distinct --kappa, in the order given, under --runs as
    given (not resolved): the names main gives the sets, so a job script
    that runs the command and the jobs that read its sets cannot disagree.
    The options are checked as main checks them before it looks for LAMMPS.

    Parameters
    ----------
    model : Model
        The model whose command would be run.
    argv : Sequence[str]
        Its command-line arguments.

    Returns
    -------
    list[Path]
        The run-set directories, one per stiffness.

    Raises
    ------
    ValidationError
        If the command would stop with a usage error; the message is the
        command's own.

    Examples
    --------
    >>> from polyequil.melts.models.kg import MODEL
    >>> argv = ["--runs", "runs", "--kappa", "0", "1.5", "--n-chains", "100"]
    >>> [path.as_posix() for path in set_directories(MODEL, argv)]
    ['runs/N50_k0.0_fjc', 'runs/N50_k1.5_fjc']
    """
    ap = _parser(model)
    with usage_errors(f"{ap.prog} {shlex.join(argv)}"):
        a = ap.parse_args(list(argv))
        _check_values(ap, a)
        if model.switch_on:
            _check_history(ap, a)
    return [a.runs / _set_name(model, a, kappa) for kappa in dict.fromkeys(a.kappa)]


def main(model: Model, argv: Sequence[str] | None = None) -> None:
    """Build and run every unfinished replica of a model's run sets.

    Parameters
    ----------
    model : Model
        The model: its folder, citation and hooks, and whether it has a
        switch-on and a thermal history.
    argv : Sequence[str], optional
        Command-line arguments (default: sys.argv[1:]); the module docstring
        and --help describe them.

    Raises
    ------
    SystemExit
        Status 2 for a usage error (a bad option, a stiffness the model
        refuses, LAMMPS not found); 1 if a set is recorded with other options
        or replicas, or a replica or set could not be completed; 128 + signal
        if interrupted.

    Examples
    --------
    A model's command is a function that calls main with its Model:

    >>> def command() -> None:
    ...     main(MODEL)  # MODEL: the Model of the model's folder
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    ap = _parser(model)
    a = ap.parse_args(arguments)
    configure_logging(a.verbose)
    _check_values(ap, a)
    stages, switch_steps = _check_history(ap, a) if model.switch_on else ([], 0)
    _check_model(ap, model, a.kappa)
    session = _Session(a)
    # The stop signals (polyequil._run.STOP_SIGNALS) are handled until every
    # stopped group is gone, the lock files' removal included (D-346).
    with stop_on_sigterm(handler=session.on_signal):
        try:
            _check_tools(ap, a)
            run = _Run(model, session, stages, switch_steps, arguments)
            sets = _sets(run)
            jobs = a.jobs or default_jobs()
            after = f"{len(stages)} stage(s), {a.production_steps} production "
            after += "steps after"
            if not model.switch_on:
                after = f"{a.production_steps} production steps"
            print(
                f"{sum(len(s.replicas) for s in sets)} replicas in "
                f"{a.runs.resolve()}, {jobs} at a time, {after} each",
                flush=True,
            )
            if model.switch_on:
                _run_sets(run, sets, jobs)
            else:
                _run_replicas(run, sets, jobs)
        finally:
            session.unlock()
    if session.signals:
        raise SystemExit(128 + session.signals[0])
    if not all(s.open for s in sets):
        raise SystemExit(1)


# ============================================================
# PRIVATE HELPERS
# ============================================================

# ----- seeds -----


def _replica_seed(root_seed: int, n_beads: int, kappa: float, replica: int) -> int:
    """Return the root seed of one replica (SEED_SCHEME)."""
    key = (n_beads, round(1e6 * kappa) % 2**32, replica)
    return int(np.random.SeedSequence(root_seed, spawn_key=key).generate_state(1)[0])


def _free_seed(root_seed: int, stage: int, kind: int, used: set[int]) -> int:
    """Return the first seed of the stream (stage, kind) that is not in used.

    STAGE_SEED_SCHEME: the first of 8 words of SeedSequence(root_seed,
    spawn_key=(STAGE_SPAWN_KEY, stage, kind)), as a LAMMPS seed.
    """
    key = (STAGE_SPAWN_KEY, stage, kind)
    words = np.random.SeedSequence(root_seed, spawn_key=key).generate_state(8)
    free = [s for s in (int(w) % MAX_SEED + 1 for w in words) if s not in used]
    assert free, "eight 32-bit words all collide with used seeds"
    return free[0]


def _continuation_seed(first: int, step: int, n_before: int) -> int:
    """Return the Langevin seed of a continuation from a checkpoint.

    From the seed the run started with, the step continued from and the
    number of continuations before this one.
    """
    words = np.random.SeedSequence([first, step, n_before]).generate_state(1)
    return int(words[0]) % MAX_SEED + 1


# ----- options -----


def _kappa(text: str) -> float:
    """Return a bending stiffness given on the command line as a finite float."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(value) or "_" in text:
        raise argparse.ArgumentTypeError(f"not a finite number: {text!r}")
    return value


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


def _add_running_arguments(ap: argparse.ArgumentParser, switch_on: bool) -> None:
    """Add the options that say how long and with what the melts are run.

    Two of them mean something else for a model with a switch-on, and say so.
    """
    g = ap.add_argument_group("running")
    steps = "production steps, dt = 0.01 tau (default: 2000000 = 20000 tau)"
    checkpoints = "production steps between checkpoints (default: 200000)"
    if switch_on:
        steps = (
            "NVT production steps of --timestep after each stage "
            "(default: 2000000 = 10000 tau at the default timestep)"
        )
        checkpoints = (
            "steps between checkpoints of a stage and of a "
            "production (default: 200000 = 1000 tau at the default timestep)"
        )
    g.add_argument("--production-steps", type=int, default=2_000_000, help=steps)
    g.add_argument("--checkpoint-steps", type=int, default=200_000, help=checkpoints)
    g.add_argument(
        "--lammps", default="lmp",
        help="LAMMPS command; may include a launcher, e.g. 'mpirun -np 4 lmp'",
    )  # fmt: skip
    g.add_argument(
        "--jobs", type=int,
        help="simultaneous LAMMPS runs (default: one per available core; on "
        "macOS per performance core)",
    )  # fmt: skip


def _add_history_arguments(ap: argparse.ArgumentParser) -> None:
    """Add the options of the thermal history of a model with a switch-on."""
    g = ap.add_argument_group("thermal history")
    g.add_argument(
        "--history", choices=HISTORIES, required=True,
        help="how the melt is taken from T = 1 to --temperature",
    )  # fmt: skip
    g.add_argument(
        "--temperature", type=float, required=True,
        help="target (final) temperature, epsilon / k_B",
    )  # fmt: skip
    g.add_argument(
        "--pressure", type=float, default=0.0,
        help="pressure of the constant-pressure stages (default: 0)",
    )  # fmt: skip
    g.add_argument(
        "--switch-time", type=float, required=True,
        help="time at constant pressure and T = 1 after the switch-on, tau",
    )  # fmt: skip
    g.add_argument(
        "--hold-time", type=float,
        help="isothermal, quench, cooling: time at the target before production, tau",
    )  # fmt: skip
    g.add_argument(
        "--cooling-rate", type=float,
        help="cooling: -dT/dt, epsilon / (k_B tau)",
    )  # fmt: skip
    g.add_argument(
        "--temperature-step", type=float,
        help="stepwise: temperature step, epsilon / k_B",
    )  # fmt: skip
    g.add_argument(
        "--step-time", type=float,
        help="stepwise: time at each temperature before its production, tau",
    )  # fmt: skip
    g.add_argument(
        "--timestep", type=float, default=DT_NPT,
        help="timestep of the switch-on, the stages and the productions, tau "
        f"(default: {DT_NPT})",
    )  # fmt: skip


def _add_ensemble_arguments(ap: argparse.ArgumentParser, switch_on: bool) -> None:
    """Add the options that say which melts are made, and where.

    Three of them are described otherwise for a model with a switch-on.
    """
    g = ap.add_argument_group("ensemble")
    runs = "directory for the run sets (default: kg_runs in the current directory)"
    kappa = "bending stiffnesses, k_B T (default: 0.0 1.5)"
    replicas = "replicas per kappa"
    if switch_on:
        runs = (
            "directory for the run sets (default: kg_runs in the current "
            "directory, the default of polyequil-kg; the names of the sets start "
            "with the model)"
        )
        kappa = "bending stiffnesses k_theta, epsilon (default: 0.0 1.5)"
        replicas = "replicas per kappa (default: 4)"
    g.add_argument("--runs", type=Path, default=Path("kg_runs"), help=runs)
    g.add_argument(
        "--kappa", type=_kappa, nargs="+", default=[0.0, 1.5], metavar="K", help=kappa
    )
    g.add_argument("--replicas", type=int, default=4, help=replicas)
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


def _parser(model: Model) -> argparse.ArgumentParser:
    """Return the command-line parser of a model's command.

    A model with a switch-on has the options of the thermal history as well.
    """
    program = "polyequil-" + model.name.replace("_", "-")
    ap = argparse.ArgumentParser(
        prog=program,
        description=_description(model, program),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_ensemble_arguments(ap, model.switch_on)
    _add_preparation_arguments(ap)
    _add_running_arguments(ap, model.switch_on)
    if model.switch_on:
        _add_history_arguments(ap)
    add_verbose_argument(ap)
    return ap


def _description(model: Model, program: str) -> str:
    """Return the description --help shows: the user's guide and the notes.

    The guide is the part of the module docstring for the model's kind
    (GUIDES), with the command's name in the examples.
    """
    ends = (GUIDES[True], DEVELOPERS)  # what follows each guide in the docstring
    start, end = GUIDES[model.switch_on], ends[model.switch_on]
    guide = start + (__doc__ or "").partition(start)[2].partition(end)[0]
    guide = guide.replace(COMMAND, program)
    description = f"Model: {model.name} ({model.citation}).\n{guide.rstrip()}\n"
    if model.notes:
        description += f"\n{model.notes}\n"
    return description


def _flagged(message: str) -> str:
    """Return a message of polyequil.melts.history led by the flags it means."""
    flags = [
        "--" + name.replace("_", "-")
        for name in HISTORY_FLAGS
        if re.search(rf"\b{name}\b", message)
    ]
    return f"{', '.join(flags)}: {message}" if flags else message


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
    a.lammps_version, words = lammps_info(a.lammps_command)
    # No package list: not checked (a wrapper script, say); LAMMPS will report.
    missing = ({"MOLECULE"} | PROTOCOL_NEEDS.get(a.protocol, set())) - words
    if words and missing:
        ap.error(
            f"{a.lammps!r} lacks the LAMMPS package or style "
            f"{', '.join(sorted(missing))}"
        )


def _check_history(
    ap: argparse.ArgumentParser, a: argparse.Namespace
) -> tuple[list[Stage], int]:
    """Return the stages and the switch-on steps, or exit with a usage error."""
    if not math.isfinite(a.pressure):
        ap.error(f"--pressure must be a finite number, got {a.pressure}")
    if not (math.isfinite(a.timestep) and a.timestep > 0.0):
        ap.error(f"--timestep must be positive and finite, got {a.timestep}")
    if a.production_steps > MAX_RUN_STEPS:
        ap.error(
            f"--production-steps must be at most {MAX_RUN_STEPS}, the most one "
            f"LAMMPS run takes, got {a.production_steps}"
        )
    try:
        switch_steps = time_steps(a.switch_time, a.timestep, "switch_time")
        stages = schedule(
            a.history,
            temperature=a.temperature,
            timestep=a.timestep,
            hold_time=a.hold_time,
            cooling_rate=a.cooling_rate,
            temperature_step=a.temperature_step,
            step_time=a.step_time,
        )
    except ValidationError as error:
        ap.error(_flagged(str(error)))
    return stages, switch_steps


def _check_model(
    ap: argparse.ArgumentParser, model: Model, kappas: list[float]
) -> None:
    """Exit with a usage error if the model refuses a stiffness or lacks a file."""
    names = LAMMPS_FILES[model.switch_on]
    missing = [name for name in names if not (STAGES / name).is_file()]
    missing += [n for n in model.hashed_files() if not (model.directory / n).is_file()]
    if missing:
        ap.error(f"the installation lacks the file(s) {', '.join(missing)}")
    for kappa in dict.fromkeys(kappas):
        try:
            warning = model.check_kappa(kappa)
        except ValidationError as error:
            ap.error(f"--kappa {kappa}: {error}")
        if warning:
            print(f"warning: --kappa {kappa}: {warning}", file=sys.stderr, flush=True)


# ----- run sets -----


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


def _set_name(model: Model, a: argparse.Namespace, kappa: float) -> str:
    """Return the name of the run set of one stiffness.

    The model's prefix and the preparation; with a switch-on, the history and
    the state point as well.
    """
    name = f"{model.prefix()}N{a.n_beads}_k{kappa}{_set_suffix(a)}"
    if not model.switch_on:
        return name
    state_point = f"{temperature_label(a.temperature)}_P{a.pressure:g}"
    return f"{name}_{a.history}_{state_point}"


def _check_set(now: dict[str, Any], set_dir: Path) -> None:
    """Record the set's options in set.json, or stop if they differ from it.

    An option left at "not given" (None) now is not compared: the set's value
    applies (--n-chains) or make_protocol's default does.
    """
    recorded = read_json(set_dir / "set.json")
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


def _check_replicas(set_dir: Path, names: list[str]) -> None:
    """Stop if the set has, or had its volume fixed for, other replicas.

    A set keeps its replicas: the mean volume is over all of them. Stops too
    if volumes.json is there and cannot be read (D-027), and if the set has
    replica directories beyond the ones asked for (D-028).
    """
    path = set_dir / "volumes.json"
    record = read_json(path)
    if record is None and path.exists():
        raise SystemExit(
            f"{path} cannot be read. It holds the volume and the box the "
            "productions of this set were run in; restore it, or delete it to "
            "have it written again from the replicas' volume.txt files (it is "
            "written only if it comes out as the box they were given)."
        )
    fixed = [] if record is None else list(record.get("replicas", []))
    if record is not None and fixed != names:
        raise SystemExit(
            f"{set_dir} has its volume fixed as the mean over {len(fixed)} replicas "
            f"({', '.join(fixed)}); {len(names)} are asked for now. "
            "Another number of replicas would change the mean volume, and with it the "
            "box of the productions already run, so the set keeps its replicas. Use "
            "the same --replicas, or make another set with all the replicas wanted "
            "(another --runs directory, or another --root-seed there)."
        )
    made = sorted(p.name for p in set_dir.glob("rep*") if p.is_dir())
    extra = [name for name in made if name not in names]
    if extra:
        raise SystemExit(
            f"{set_dir} has the replica(s) {', '.join(extra)}, beyond --replicas "
            f"{len(names)}. A replica is never dropped from a set: the mean volume "
            "is over all of them, also one that failed. Use --replicas "
            f"{len(made)} or more, or make another set (another --runs directory, "
            "or another --root-seed there)."
        )


def _sets(run: _Run) -> list[_Set]:
    """Return the run sets of this invocation, recorded and checked."""
    a, switch_on = run.session.a, run.model.switch_on
    runs = a.runs.resolve()  # absolute: LAMMPS runs in the replica directories
    options = {name: getattr(a, name) for name in SET_OPTIONS}
    if switch_on:
        options |= {name: getattr(a, name) for name in HISTORY_OPTIONS}
        # "timestep_npt": the name the stages' timestep was first recorded under.
        options |= {"model": run.model.name, "timestep_npt": a.timestep}
        options |= {"average_fraction": AVERAGE_FRACTION}
    sets = []
    for kappa in dict.fromkeys(a.kappa):
        set_dir = runs / _set_name(run.model, a, kappa)
        replicas = [(set_dir / f"rep{r:03d}", r) for r in range(a.replicas)]
        _check_set(options | {"kappa": kappa}, set_dir)
        if switch_on:  # the others have no shared volume: a set may grow
            _check_replicas(set_dir, [replica.name for replica, _ in replicas])
        sets.append(_Set(kappa, set_dir, replicas))
    return sets


def _open_tasks(sets: list[_Set]) -> list[tuple[_Set, Path, int]]:
    """Return (set, replica directory, replica number) of the sets still going."""
    return [(s, *replica) for s in sets if s.open for replica in s.replicas]


def _run_replicas(run: _Run, sets: list[_Set], jobs: int) -> None:
    """Prepare and run every replica of a model without a switch-on.

    Each replica is built and then simulated by the same worker, so the first
    LAMMPS runs start while later replicas are still being built.
    """
    tasks = _open_tasks(sets)

    def work(task: tuple[_Set, Path, int]) -> bool:
        return _replica(run, task[0].kappa, task[1], task[2])

    for task, finished in zip(tasks, map_runs(work, tasks, jobs), strict=True):
        task[0].open = task[0].open and finished


def _run_sets(run: _Run, sets: list[_Set], jobs: int) -> None:
    """Take every set of a model with a switch-on through the stages.

    Per stage: pass A, the mean volume, pass B.
    """
    volumes: dict[Path, dict[str, Any]] = {}
    for index, stage in enumerate(run.stages):

        def advance(task: tuple[_Set, Path, int], index: int = index) -> bool:
            return _stage(run, task[0].kappa, task[1], task[2], index)

        def produce(task: tuple[_Set, Path, int], index: int = index) -> bool:
            entry = volumes[task[0].directory]
            return _produce(run, task[0].kappa, task[1], index, entry)

        map_runs(advance, _open_tasks(sets), jobs)
        if run.session.stop.is_set():
            return
        for s in sets:
            entry = _fix_volume(s, stage) if s.open else None
            s.open = entry is not None
            if entry is not None:
                volumes[s.directory] = entry
        tasks = _open_tasks(sets)
        for task, finished in zip(tasks, map_runs(produce, tasks, jobs), strict=True):
            task[0].open = task[0].open and finished
        if run.session.stop.is_set():
            return
    for s in sets:
        if s.open:
            print(f"set complete: {s.directory}", flush=True)


# ----- the mean volume -----


def _set_shape(s: _Set) -> list[float]:
    """Return the box the replicas of a set were built with (seeds.json).

    Raises FormatError if a replica has no readable box_lengths or the
    replicas' differ: one production box needs one shape.
    """
    shapes = {}
    for replica, _ in s.replicas:
        seeds = read_json(replica / "seeds.json") or {}
        shape = seeds.get("box_lengths")
        if not (isinstance(shape, list) and len(shape) == 3):
            raise FormatError(
                f"{replica / 'seeds.json'}: no box_lengths of three edges"
            )
        shapes[replica.name] = [float(edge) for edge in shape]
    first = next(iter(shapes.values()))
    different = [name for name, shape in shapes.items() if shape != first]
    if different:
        raise FormatError(
            f"{s.directory}: the box_lengths of {', '.join(different)} (seeds.json) "
            f"differ from {next(iter(shapes))}'s: the replicas of a set are built "
            "with one cell, and one production box needs one shape"
        )
    return first


def _own_volumes(s: _Set, name: str) -> dict[str, dict[str, Any]]:
    """Return what each replica's volume.txt of the stage `name` says.

    Raises FormatError if a file cannot be read or has no half means.
    """
    own = {}
    for replica, _ in s.replicas:
        path = replica / name / "volume.txt"
        volume, density, n_samples = read_volume(path)
        mine = {"volume": volume, "density": density, "n_samples": n_samples}
        own[replica.name] = mine | dict(
            zip(HALVES, read_volume_halves(path), strict=True)
        )
    return own


def _volume_entry(s: _Set, stage: Stage) -> dict[str, Any]:
    """Return the set's volume, box and stationarity figures after a stage.

    Raises FormatError as _own_volumes and _set_shape do.
    """
    own = _own_volumes(s, stage.directory)
    mean = mean_volume([mine["volume"] for mine in own.values()])
    entry: dict[str, Any] = {"temperature": stage.t_stop, "mean_volume": mean}
    entry |= {"box_lengths": list(box_edges(mean, _set_shape(s)))}
    entry |= {"n_replicas": len(own)}
    entry["half_mean_drift"] = half_mean_drift(
        [mine[HALVES[0]] for mine in own.values()],
        [mine[HALVES[1]] for mine in own.values()],
    )
    entry["replica_spread"] = replica_spread([m["volume"] for m in own.values()])
    entry["replicas"] = {
        replica: mine | {"linear_strain": linear_strain(mine["volume"], mean)}
        for replica, mine in own.items()
    }
    return entry


def _other_box(s: _Set, name: str, entry: dict[str, Any]) -> str | None:
    """Return why `entry` is not the box of the set's productions, or None.

    A replica whose seeds.json has "set_volume" at the stage was given that
    box for its production (_produce records it before LAMMPS starts): the
    set has one box, so an entry with another is refused, whatever
    volumes.json says or does not say (D-027).
    """
    for replica, _ in s.replicas:
        seeds = read_json(replica / "seeds.json") or {}
        record = seeds.get("stages", {}).get(name, {})
        if "set_volume" not in record:
            continue
        given = (record["set_volume"], record.get("set_box_lengths"))
        if given != (entry["mean_volume"], entry["box_lengths"]):
            return (
                f"{replica.name} already has a production in the box "
                f"{given[1]} (volume {given[0]!r}; its seeds.json), and the "
                f"replicas' volume.txt files now give {entry['box_lengths']} "
                f"(mean volume {entry['mean_volume']!r} over "
                f"{entry['n_replicas']} replicas)"
            )
    return None


def _warn_if_drifting(s: _Set, name: str, entry: dict[str, Any]) -> None:
    """Warn if the averaged volume of a stage was still moving.

    The criterion of the module docstring: abs(half_mean_drift) > replica_spread;
    nothing is said for one replica, which has no spread.
    """
    drift, spread = entry["half_mean_drift"], entry["replica_spread"]
    if spread is None or not abs(drift) > spread:
        return
    print(
        f"warning: {s.directory} at {name}: the averaged volume is not "
        f"stationary. Over the averaging window it changed by {drift:g} (the "
        "mean over the replicas of second-half mean - first-half mean), more "
        f"than the replicas' mean volumes differ ({spread:g}, their sample "
        "standard deviation): the hold was too short for this volume. The "
        "productions run all the same; for an equilibrium volume make another "
        "set with a longer --hold-time or --step-time.",
        file=sys.stderr, flush=True,
    )  # fmt: skip


def _unfinished(s: _Set, name: str) -> str | None:
    """Return why no average can be taken at the stage `name` yet, or None."""
    missing = [r.name for r, _ in s.replicas if not (r / name / STAGE_DONE).exists()]
    if not missing:
        return None
    return (
        f"{s.directory} at {name}: {', '.join(missing)} did "
        "not finish the stage (failed, interrupted or held by another run; "
        "see above). No average is taken over the other replicas and the "
        "set stops here. Fix the cause and run the same command again."
    )


def _fix_volume(s: _Set, stage: Stage) -> dict[str, Any] | None:
    """Record and return the set's volume and box after a stage, or None.

    None, with the reason on stderr, if a replica has not finished the stage
    (no average over the others), a volume file or a replica's cell cannot
    be read, the replicas were built with different cells, the volumes
    differ from the ones the set's volume was fixed with, or a replica was
    given another box for a production already (_other_box). The box
    ("box_lengths") is the mean volume in the shape of the set's cell,
    computed here once so that every replica is given the same edges.
    """
    name = stage.directory
    path = s.directory / "volumes.json"
    reason = _unfinished(s, name)
    if reason is None:
        try:
            entry = _volume_entry(s, stage)
        except FormatError as error:
            reason = str(error)
    if reason is not None:
        print(f"NO MEAN VOLUME: {reason}", file=sys.stderr, flush=True)
        return None
    record = read_json(path) or {"replicas": [r.name for r, _ in s.replicas]}
    if record.setdefault("stages", {}).get(name, entry) != entry:
        reason = (
            f"{path} has other volumes at {name} than the "
            "replicas' volume.txt files: a stage was run again after the set's "
            "volume was fixed. Productions at the recorded volume would not "
            "match; restore the files or make another set."
        )
    elif (other := _other_box(s, name, entry)) is not None:
        reason = (
            f"{s.directory} at {name}: {other}. A set has one box; nothing is "
            "recorded. Run the set with the replicas it was made with (and "
            "their volume.txt files), or make another set."
        )
    if reason is not None:
        print(f"NO MEAN VOLUME: {reason}", file=sys.stderr, flush=True)
        return None
    record["stages"][name] = entry
    write_json(path, record)
    print(f"mean volume of {s.directory} at {name}: {entry['mean_volume']!r}",
          flush=True)  # fmt: skip
    _warn_if_drifting(s, name, entry)
    return entry


# ----- one replica -----


def _module(session: _Session, name: str, *arguments: object) -> bool:
    """Run a module of cell/ as a child process; return whether it succeeded."""
    command = [
        sys.executable,
        "-m",
        f"polyequil.melts.cell.{name}",
        *map(str, arguments),
    ]
    return session.call(command) == 0


def _hashed_files(run: _Run) -> dict[str, Path]:
    """Return the files a replica's runs use, by their path below this directory.

    The model's files are named models/<model>/<file>, wherever its folder is,
    and the helpers this module and those of cell/ import are ../_run.py.
    """
    a, model = run.session.a, run.model
    names = [*MODULES[model.switch_on], "cell/build_melt.py", "cell/_data.py"]
    names.append("../_run.py")
    names += [f"protocols/{a.protocol}.in", f"models/kg/{FORCEFIELD}"]
    if a.prepack:
        names.append("cell/prepack.py")
    if a.stretch is not None:
        names.append("cell/affine.py")
    if a.protocol in TABLE_PROTOCOLS:
        names += ["cell/make_protocol.py", "protocols/handover.in"]
    names += [f"stages/{name}" for name in LAMMPS_FILES[model.switch_on]]
    files = {name: HERE / name for name in names}
    return files | {
        f"models/{model.name}/{name}": model.directory / name
        for name in model.hashed_files()
    }


def _provenance(run: _Run) -> dict[str, Any]:
    """Return what produced a replica besides its seeds.json parameters."""
    a = run.session.a
    return {
        "command_line": run.command_line,
        "production_steps": a.production_steps,
        "fast_dumps_until_step": min(FAST_UNTIL, a.production_steps),
        "lammps_command": a.lammps_command,
        "lammps_version": a.lammps_version,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "model": run.model.name,
        "citation": run.model.citation,
        "sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in sorted(_hashed_files(run).items())
        },
    }


def _record_provenance(run: _Run, replica: Path, used_for: str) -> None:
    """Add this invocation's provenance to seeds.json if it is a new one.

    The command line alone does not make it new: the files and versions do.
    """
    seeds = json.loads((replica / "seeds.json").read_text())
    now = _provenance(run)
    later = seeds.setdefault("later_provenance", [])
    last = later[-1] if later else seeds["provenance"]
    ignored = ("command_line", "first_used_for")
    if all(last.get(k) == v for k, v in now.items() if k not in ignored):
        return
    later.append(now | {"first_used_for": used_for})
    write_json(replica / "seeds.json", seeds)


def _build(session: _Session, kappa: float, replica: Path, r: int) -> bool:
    """Build the cell and protocol files of one replica; return success."""
    a = session.a
    seeds_path = replica / "seeds.json"
    n_chains = a.n_chains
    if n_chains is None:  # match replicas already built for this set
        built = map(read_json, sorted(replica.parent.glob("rep*/seeds.json")))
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


def _model_record(run: _Run, kappa: float, replica: Path) -> dict[str, Any]:
    """Call the model's write_files for one replica; return what to record."""
    tables = replica / TABLES
    tables.mkdir(exist_ok=True)
    variables, record = run.model.write_files(tables, kappa)
    reserved = _variables(run, kappa, {}, "") | dict.fromkeys(
        ("switchsteps", "restartin", "restartout", "volfile", "tstart", "tstop",
         "rampsteps", "holdsteps", "avgsteps", "lseed", "vseed", "volume", "temp",
         "nprod", "checkpointevery", "fastuntil", "checkpoint", "resume",
         "switchseed", "targetevery", "boxx", "boxy", "boxz", "tdamp", "pdamp",
         "switchtdamp", "switchpdamp", "switchthermo", "dt", "nextfile", "protocols")
    )  # fmt: skip
    for name, value in variables.items():
        if name in reserved or not isinstance(value, str | int | float):
            raise ValidationError(
                f"model {run.model.name!r}: write_files returned the LAMMPS "
                f"variable {name!r} = {value!r}; need a string or number under a "
                "name the driver does not use"
            )
    return {"name": run.model.name, "citation": run.model.citation,
            "variables": variables, "record": record}  # fmt: skip


def _history_record(run: _Run, kappa: float, replica: Path, seeds: dict[str, Any]
                    ) -> dict[str, Any]:  # fmt: skip
    """Return what seeds.json records for the switch-on and the stages.

    The model's files are written here (_model_record).
    """
    taken = (seeds["velocity_seed"], seeds["langevin_seed"])
    pairs = stage_seeds(seeds["root_seed"], len(run.stages), taken)
    assigned = [*taken, *(seed for pair in pairs for seed in pair)]
    timestep = run.session.a.timestep
    return {
        "switch_on_langevin_seed": switch_on_seed(seeds["root_seed"], assigned),
        "model": _model_record(run, kappa, replica),
        "stage_seed_scheme": STAGE_SEED_SCHEME,
        "timestep": timestep,
        "stages": {
            stage.directory: {
                "index": index, "t_start": stage.t_start, "t_stop": stage.t_stop,
                "ramp_steps": stage.ramp_steps, "hold_steps": stage.hold_steps,
                "average_steps": stage.average_steps, "timestep": timestep,
                "stage_langevin_seed": pair[0], "production_langevin_seed": pair[1],
            }
            for index, (stage, pair) in enumerate(zip(run.stages, pairs, strict=True))
        },
    }  # fmt: skip


def _prepare(run: _Run, kappa: float, replica: Path, r: int) -> bool:
    """Make one replica directory ready for LAMMPS; return success.

    A replica already prepared (it has a .prepared file and a readable
    seeds.json) is not rebuilt. For a model with a switch-on the model's
    files and the seeds of the stages are part of the preparation.
    """
    seeds_path, marker = replica / "seeds.json", replica / ".prepared"
    if marker.exists() and read_json(seeds_path):
        return True
    marker.unlink(missing_ok=True)
    (replica / SWITCHED).unlink(missing_ok=True)
    if not _build(run.session, kappa, replica, r):
        return False
    seeds = json.loads(seeds_path.read_text())
    if run.model.switch_on:
        seeds |= _history_record(run, kappa, replica, seeds)
    write_json(seeds_path, seeds | {"provenance": _provenance(run)})
    marker.touch()
    return True


def _variables(
    run: _Run, kappa: float, seeds: dict[str, Any], up: str
) -> dict[str, object]:
    """Return the LAMMPS variables every file needs; `up` leads to the replica."""
    variables: dict[str, object] = {
        "wca": WCA,
        "model": run.model.directory,
        "ktheta": kappa,
    }
    if not run.model.switch_on:
        return variables
    variables |= {
        "tables": up + TABLES,  # relative: a path with a space stays one word
        "press": run.session.a.pressure,
        "dtnpt": run.session.a.timestep,
    }
    return variables | model_variables(seeds)


def _protocol_variables(seeds: dict[str, Any], a: argparse.Namespace
                        ) -> dict[str, object]:  # fmt: skip
    """Return the LAMMPS variables of a replica's protocol: its seeds and options."""
    variables: dict[str, object] = {
        "protocols": PROTOCOLS_DIR,
        "vseed": seeds["velocity_seed"],
        "lseed": seeds["langevin_seed"],
    }
    # Absent for freely jointed walks: fast_pushoff.in's default applies.
    if "initial_step_length" in seeds:
        variables["r0push"] = seeds["initial_step_length"]
    if a.steps_per_ps is not None:
        variables["stepsperps"] = a.steps_per_ps
    return variables


def _lammps(
    session: _Session, directory: Path, script: Path, variables: dict[str, object]
) -> bool:
    """Run LAMMPS on a file in a replica or stage directory; return success."""
    command = [*session.a.lammps_command, "-in", str(script), "-nocite"]
    command += ["-screen", "none"]
    # A continuation keeps the log of the first part.
    if script.name in ("resume.in", "stage_resume.in"):
        command += ["-log", f"log.{script.stem}.lammps"]
    for name, value in variables.items():
        command += ["-var", name, str(value)]
    return session.call(command, cwd=directory) == 0


def _start(
    run: _Run,
    replica: Path,
    used_for: str,
    directory: Path,
    script: Path,
    variables: dict[str, object],
) -> bool:
    """Run LAMMPS for a replica, after adding the invocation to its provenance.

    A stopping invocation records nothing: LAMMPS would not be started (D-035).
    `used_for` says what the files are first used for, if they are new.
    """
    if run.session.stop.is_set():
        return False
    _record_provenance(run, replica, used_for)
    return _lammps(run.session, directory, script, variables)


def _switch_on(run: _Run, kappa: float, replica: Path) -> bool:
    """Run the replica's protocol, which ends with the switch-on."""
    marker = replica / SWITCHED
    if marker.exists():
        return True
    seeds = json.loads((replica / "seeds.json").read_text())
    seeds["damping_times"] = {"thermostat": TDAMP, "barostat": PDAMP}
    write_json(replica / "seeds.json", seeds)
    variables = _variables(run, kappa, seeds, "") | {"switchsteps": run.switch_steps}
    variables |= {"nextfile": STAGES / "switch_on.in"}
    # Names of the switch-on's own: no Kremer-Grest file defines them, so no
    # protocol's tdamp or pdamp replaces these.
    variables |= {"switchtdamp": TDAMP, "switchpdamp": PDAMP}
    variables |= _protocol_variables(seeds, run.session.a)
    variables["switchseed"] = seeds["switch_on_langevin_seed"]
    script = PROTOCOLS_DIR / seeds["protocol"]
    ok = _start(run, replica, "switch-on", replica, script, variables)
    if ok and (replica / "switchon.restart").exists():
        marker.touch()
        return True
    return False


def _stage(run: _Run, kappa: float, replica: Path, r: int, index: int) -> bool:
    """Pass A for one replica: run a stage; return whether it is finished.

    The first stage is preceded by the preparation and the switch-on. A
    failure names what failed: the stage's directory exists only once the
    stage itself is reached.
    """
    session, stage = run.session, run.stages[index]
    directory = replica / stage.directory
    if (directory / STAGE_DONE).exists():
        return True
    if not session.lock(replica):
        print(f"skip (locked by another run): {replica}", flush=True)
        return False
    try:
        failed = None
        if index == 0 and not _prepare(run, kappa, replica, r):
            failed = f"FAILED to prepare: {replica}"
        elif index == 0 and not _switch_on(run, kappa, replica):
            failed = (f"FAILED: the preparation protocol or the switch-on of "
                      f"{replica} (see log*.lammps there)")  # fmt: skip
        elif not _run_stage(run, kappa, replica, index):
            failed = f"FAILED: {directory} (see log*.lammps there)"
        if failed is None:
            (directory / STAGE_DONE).touch()
            print(f"stage done: {directory}", flush=True)
        elif not session.stop.is_set():
            print(failed, file=sys.stderr, flush=True)
        return failed is None
    finally:
        session.unlock(replica)


def _checkpoints(replica: Path) -> list[tuple[int, Path]]:
    """Return the replica's production checkpoints as (step, file), newest first."""
    found = []
    for path in replica.glob("checkpoint.*.restart"):
        step = path.name.split(".")[1]
        if step.isdigit():
            found.append((int(step), path))
    return sorted(found, reverse=True)


def _stage_checkpoints(directory: Path) -> list[tuple[int, Path]]:
    """Return a stage's checkpoints as (step, file), newest first."""
    found = []
    for path in directory.glob(STAGE_CHECKPOINT):
        step = path.name.split(".")[2]
        if step.isdigit():
            found.append((int(step), path))
    return sorted(found, reverse=True)


STAGE_PART = _Part("stage ", "stage_resume.in", "stage.in", STAGE_DUMP,
                   "stage_langevin_seed", "stage_resumes", "{} stage",
                   _stage_checkpoints,
                   starts_again=False)  # fmt: skip
PRODUCTION_PART = _Part("", "resume.in", "nvt.in", "traj.lammpstrj",
                        "production_langevin_seed", "resumes", "{} production",
                        _checkpoints,
                        starts_again=True)  # fmt: skip
# The production of a model without a switch-on, in the replica directory.
PLAIN_PART = _Part("", "resume.in", "production.in", "traj.lammpstrj",
                   "langevin_seed", "resumes", "continued production",
                   _checkpoints,
                   starts_again=True)  # fmt: skip


def _newest(part: _Part, directory: Path, last: int | None) -> int:
    """Return the step of the newest checkpoint that may be used, or -1."""
    steps = [step for step, _ in part.checkpoints(directory)]
    return max((s for s in steps if last is None or s <= last), default=-1)


def _continue(
    run: _Run,
    replica: Path,
    directory: Path,
    part: _Part,
    variables: dict[str, object],
    last: int | None = None,
) -> bool | None:
    """Continue a stage or a production from its newest usable checkpoint.

    `directory` is where the run is: a stage directory, whose record is its
    entry under "stages" in the replica's seeds.json, or the replica
    directory itself (a model without a switch-on), whose record is
    seeds.json. True or False if a continuation was started or the invocation is
    stopping, None if there is no checkpoint to continue from (or, for a
    production, none could be continued), so the run must start again.
    Nothing is recorded, cut or announced unless LAMMPS is about to be
    started (D-029, D-030). A checkpoint after step `last` is never used: the
    volume of a stage is the mean over all of its averaging window, so a
    resumed stage runs the whole window again (stage.in writes no checkpoint
    there, and refuses one itself). After a failed continuation an earlier
    checkpoint is tried only if the failed one left no newer usable
    checkpoint: if it did, it ran, and the next invocation continues from
    there. A stage whose checkpoints all fail is not started again by
    itself (False; see the module docstring).
    """
    seeds_path = replica / "seeds.json"
    tried = False
    for step, path in part.checkpoints(directory):
        if last is not None and step > last:
            print(f"{path} is inside the averaging window (after step {last}) and "
                  "is not used: the volume would be averaged over part of it",
                  file=sys.stderr, flush=True)  # fmt: skip
            continue
        if run.session.stop.is_set():
            return False
        seeds = json.loads(seeds_path.read_text())
        record = seeds if directory == replica else seeds["stages"][directory.name]
        resumes = record.setdefault(part.resumes, [])
        # A new seed: the restart file does not keep the random-number state.
        lseed = _continuation_seed(record[part.seed], step, len(resumes))
        resumes.append({"from_step": step, "langevin_seed": lseed})
        write_json(seeds_path, seeds)
        truncate_dump(directory / part.dump, step)
        tried = True
        print(f"resuming {part.label}{directory} from step {step}", flush=True)
        before = _newest(part, directory, last)
        extra = {"checkpoint": path.name, "lseed": lseed}
        extra |= {"nextfile": STAGES / part.nextfile}
        used_for = part.used_for.format(directory.name)
        script = STAGES / part.script
        if _start(run, replica, used_for, directory, script, variables | extra):
            return True
        if run.session.stop.is_set() or _newest(part, directory, last) > before:
            return False  # interrupted, or it failed after a new checkpoint
        print(f"{path} could not be continued; trying an earlier one",
              file=sys.stderr, flush=True)  # fmt: skip
    if tried and not part.starts_again:
        print(f"no checkpoint of {directory} could be continued. To start the "
              f"stage again, delete its {STAGE_CHECKPOINT} files.",
              file=sys.stderr, flush=True)  # fmt: skip
        return False
    return None


def _run_stage(run: _Run, kappa: float, replica: Path, index: int) -> bool:
    """Run or continue one stage of a replica; return whether it left its files.

    An interrupted stage continues from a checkpoint (_continue); if it has
    none before its averaging window it starts again from the restart file
    it began with, with its first seed. The checkpoints of a finished stage
    are deleted.
    """
    stage = run.stages[index]
    directory = replica / stage.directory
    directory.mkdir(exist_ok=True)
    for name in STAGE_FILES:  # of an interrupted attempt
        (directory / name).unlink(missing_ok=True)
    seeds = json.loads((replica / "seeds.json").read_text())
    start = "../switchon.restart"
    if index > 0:
        start = f"../{run.stages[index - 1].directory}/stage.restart"
    variables = _variables(run, kappa, seeds, "../") | {
        "restartout": STAGE_FILES[0],
        "volfile": STAGE_FILES[1],
        "tstart": stage.t_start,
        "tstop": stage.t_stop,
        "rampsteps": stage.ramp_steps,
        "holdsteps": stage.hold_steps,
        "avgsteps": stage.average_steps,
        "fastuntil": stage.dense_steps,
        "lseed": seeds["stages"][stage.directory]["stage_langevin_seed"],
        "checkpointevery": run.session.a.checkpoint_steps,
        "tdamp": TDAMP,
        "pdamp": PDAMP,
    }
    last = stage.ramp_steps + stage.hold_steps - stage.average_steps
    ok = _continue(run, replica, directory, STAGE_PART, variables, last)
    if ok is None:
        for _, path in _stage_checkpoints(directory):  # none usable: start again
            path.unlink()
        fresh = {"restartin": start} | variables
        used_for = STAGE_PART.used_for.format(stage.directory)
        ok = _start(run, replica, used_for, directory, STAGES / "stage.in", fresh)
    ok = ok and all((directory / name).exists() for name in STAGE_FILES)
    if ok:
        for _, path in _stage_checkpoints(directory):
            path.unlink()
    return ok


def _produce(
    run: _Run, kappa: float, replica: Path, index: int, entry: dict[str, Any]
) -> bool:
    """Pass B for one replica: NVT production at the set's volume `entry`."""
    session, stage = run.session, run.stages[index]
    directory = replica / stage.directory
    if (directory / "final.data").exists():
        print(f"skip (done): {directory}", flush=True)
        return True
    if not session.lock(replica):
        print(f"skip (locked by another run): {replica}", flush=True)
        return False
    try:
        seeds = json.loads((replica / "seeds.json").read_text())
        record = seeds["stages"][stage.directory]
        record |= entry["replicas"][replica.name] | {"set_volume": entry["mean_volume"]}
        box = record["set_box_lengths"] = entry["box_lengths"]
        write_json(replica / "seeds.json", seeds)
        steps = session.a.production_steps
        variables = _variables(run, kappa, seeds, "../") | {
            "restartin": STAGE_FILES[0],
            "volume": repr(entry["mean_volume"]),
            "temp": stage.t_stop,
            "nprod": steps,
            "fastuntil": min(FAST_UNTIL, steps),
            "checkpointevery": session.a.checkpoint_steps,
            "lseed": record["production_langevin_seed"],
            "tdamp": TDAMP,
            "dt": session.a.timestep,
        }
        # The same text for every replica: the same box, bit for bit.
        variables |= dict(zip(("boxx", "boxy", "boxz"), map(repr, box), strict=True))
        ok = _continue(run, replica, directory, PRODUCTION_PART, variables)
        if ok is None:
            for _, path in _checkpoints(directory):  # none usable: start again
                path.unlink()
            used_for = PRODUCTION_PART.used_for.format(stage.directory)
            script = STAGES / "nvt.in"
            ok = _start(run, replica, used_for, directory, script, variables)
        ok = ok and (directory / "final.data").exists()
        if ok:
            for _, path in _checkpoints(directory):
                path.unlink()
            print(f"done: {directory}", flush=True)
        elif not session.stop.is_set():
            print(f"FAILED: {directory} (see {directory}/log*.lammps)",
                  file=sys.stderr, flush=True)  # fmt: skip
        return ok
    finally:
        session.unlock(replica)


def _simulate(run: _Run, kappa: float, replica: Path) -> bool:
    """Run LAMMPS in one prepared replica of a model without a switch-on.

    Production continues from its newest checkpoint if there is one
    (_continue); otherwise the replica runs its protocol, with the seeds
    recorded in its seeds.json, and then production. Returns whether it
    finished.
    """
    session = run.session
    a = session.a
    seeds = json.loads((replica / "seeds.json").read_text())
    variables = _variables(run, kappa, seeds, "") | {
        "nprod": a.production_steps,
        "fastuntil": min(FAST_UNTIL, a.production_steps),
        "checkpointevery": a.checkpoint_steps,
    }
    ok = _continue(run, replica, replica, PLAIN_PART, variables)
    if ok is None:
        for _, path in _checkpoints(replica):  # none usable: start again
            path.unlink()
        start = _protocol_variables(seeds, a) | {"nextfile": STAGES / "production.in"}
        script = PROTOCOLS_DIR / seeds["protocol"]
        used_for = "protocol and production"
        ok = _start(run, replica, used_for, replica, script, variables | start)
    if ok:
        for _, path in _checkpoints(replica):
            path.unlink()
        print(f"done: {replica}", flush=True)
    elif not session.stop.is_set():
        print(f"FAILED: {replica} (see {replica}/log*.lammps)",
              file=sys.stderr, flush=True)  # fmt: skip
    return ok


def _replica(run: _Run, kappa: float, replica: Path, r: int) -> bool:
    """Prepare and run one replica of a model without a switch-on.

    Returns False if it failed, was stopped, or is held by another invocation.
    """
    session = run.session
    if (replica / "final.data").exists():
        print(f"skip (done): {replica}", flush=True)
        return True
    if not session.lock(replica):
        print(f"skip (locked by another run): {replica}", flush=True)
        # not a success: this invocation cannot say that the replica will be run
        held = (
            f"NOT RUN: {replica} holds a .lock (delete it if no run is working there)"
        )
        print(held, file=sys.stderr, flush=True)
        return False
    try:
        if not _prepare(run, kappa, replica, r):
            if not session.stop.is_set():
                print(f"FAILED to prepare: {replica}", file=sys.stderr, flush=True)
            return False
        return _simulate(run, kappa, replica)
    finally:
        session.unlock(replica)
