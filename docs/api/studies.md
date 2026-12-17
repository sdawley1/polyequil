# Power analysis and study matrix

How long to run and how many replicas to use (the power analysis), and the study matrix as SLURM batch jobs.

```{eval-rst}
.. autosummary::

   polyequil.power_analysis
   polyequil.power_analysis.estimate
   polyequil.power_analysis.driver
   polyequil.power_analysis.analysis
   polyequil.power_analysis.parents
   polyequil.study
   polyequil.study.matrix
   polyequil.study.slurm
   polyequil.study.driver
```

## Power analysis: `polyequil.power_analysis`

The command `polyequil-power-analysis` continues every finished production of
a run set in its own ensemble, with a new Langevin seed, and stores frames
every 0.5 τ (no velocities) for 500 τ by default, from which the
decorrelation times of the power analysis are measured (WP9). Its `--help`
is its user's guide; the text is the docstring of the driver below.
`polyequil-power-analyse` reads those continuations and writes `power.json`:
the decorrelation time, single-frame spread and detectable effects of each
diagnostic (`polyequil.power_analysis.analysis`). With `--parents-from DIR
--parent-window T_EQ T1` it measures the chain-scale diagnostics on the
parent productions instead, over their equilibrated window
(`polyequil.power_analysis.parents`).

```{eval-rst}
.. automodule:: polyequil.power_analysis
   :no-members:

.. automodule:: polyequil.power_analysis.driver

.. automodule:: polyequil.power_analysis.analysis

.. automodule:: polyequil.power_analysis.parents
```

```{eval-rst}
.. automodule:: polyequil.power_analysis.estimate
```

## Study matrix and SLURM: `polyequil.study`

The command `polyequil-study` runs the matrix of design section 4 on a SLURM
cluster as batch jobs: one job per command on one run set at one
temperature (the melt, then `polyequil-kappa-t`, `polyequil-chi`,
`polyequil-power-analysis`, `polyequil-artifacts` and optionally
`polyequil-artifacts-analyse`), each depending on its set's melt by job id.
Every LAMMPS input file ships with the package; you supply the cluster
account, the modules and Python environment, the path to your LAMMPS
executable and its performance flags. On the login node it only reads the
study file, writes scripts and calls `sbatch`/`squeue`.

**On Princeton Research Computing clusters (Della, Stellar, Tiger).** The
shipped example is written for them, but every cluster fact in it (account,
module names and versions, partition, scratch path, time limits, cores) is a
**placeholder to confirm** with the cluster's documentation and
`module avail`; values to fill in are marked `CHANGE_ME`, and `submit`
refuses a script that still holds one.

```bash
# 1. Install polyequil on the cluster, in a conda env (module load anaconda3/...)
#    or a uv venv, and check the commands are on PATH: polyequil-kg --help
# 2. Build or locate LAMMPS: MOLECULE always; CLASS2 for --protocol gamers and
#    svaneborg2016 (plus fix gjf for svaneborg2016); PYTHON for polyequil-chi's
#    Python field, or build the plugin against the same LAMMPS source:
cmake -S <polyequil>/src/polyequil/orientational_susceptibility/fix_orient_field \
      -B plugin_build -D LAMMPS_HEADER_DIR=<lammps>/src
cmake --build plugin_build        # -> plugin_build/orient_field_plugin.so
# 3. Write and check a study
polyequil-study example > study.toml   # edit every CHANGE_ME
polyequil-study plan study.toml        # jobs, dependencies, estimated wall time
polyequil-study write study.toml --out study_jobs
polyequil-study submit study.toml --out study_jobs --dry-run
polyequil-study submit study.toml --out study_jobs --test-only   # first real check
# 4. Submit, and submit again whenever a job timed out or failed: what is
#    done or still queued is skipped; the commands resume their runs
polyequil-study submit study.toml --out study_jobs
polyequil-study status study.toml --out study_jobs
```

`[lammps] flags` are appended to every LAMMPS command (e.g. `-sf opt`,
`-sf omp -pk omp 4` with `threads = 4` and `cores_per_run = 4`, or Kokkos
`-k on t 4 -sf kk`, which chi accepts only with the plugin); accelerated
styles must leave the physics unchanged, so compare a short run with and
without them. `launcher` (e.g. `srun --exact -n 4`) runs each LAMMPS on
several ranks. A job runs `cores / cores_per_run` LAMMPS runs at once.
Outside the piloted cell (Kremer-Grest, N = 50, T = 1, $k_\theta \le 1.5$)
the study must give `polyequil-chi --discard` and
`polyequil-artifacts --production` itself; chi near or below $T_g$ cannot be
measured this way, which the study cannot check. Sets of one stiffness made
by two preparations share their replicas' seeds (the melt's seed scheme), so
replica $r$ of each is a common-random-number pair: compare them pairwise,
not as two independent groups. A stage counts as done when its record
(`kappa_T.json`, `chi.json`, ...) exists; after changing a stage's options,
delete its record. `plan` prints notes for fewer than 16 replicas with chi
or the artifacts, and for models whose cost is not measured.
After a time limit, the job script has passed SIGTERM to the command two
minutes before, and the melt commands stop cleanly, with the processes their
LAMMPS runs started (D-346), and remove their
`.lock` files. A melt killed harder leaves them, and the next melt skips
those replicas: `status` and `submit` name them, to be deleted when no job
runs there. The other commands lock with `flock`, which leaves nothing
behind, and on SIGTERM terminate their LAMMPS runs and exit with 143; the
next invocation runs those again (D-125). In every command, the melt
commands included (D-346), each LAMMPS run (and each other child process of
a melt) is started in a
session and process group of its own, and SIGTERM, SIGINT (Ctrl-C), SIGHUP
and SIGQUIT (Ctrl-\) are passed to the whole group, so a wrapper script
given as `--lammps` stops with the command; `mpirun` passes the signal on
to its ranks, which Open MPI puts in groups of their own. A group still
alive 10 s later is killed, and the command exits (128 + the signal) only
once every group is gone (D-245). As the runs are in their own session,
Ctrl-Z suspends the command but not its runs, and a command killed with
SIGKILL, which no handler sees, leaves its runs running. A cluster that
tracks a job's processes by process group (SLURM's `proctrack/pgid`) would
lose them; Della tracks them by cgroup. These commands run on POSIX systems
only. Since D-346 the melt commands also stop on SIGHUP and SIGQUIT (exit
129 and 131; before, they died of the signal and left their runs to the
terminal's own signal), kill a run still alive 10 s after the signal, and
leave a stop signal that was ignored when they started ignored, as the other
commands do (before, they handled SIGINT and SIGTERM even then). A command
started with `&` from a script (a job script, for one) has SIGINT and
SIGQUIT ignored, so it does not stop on them: send it SIGTERM, as the
study's job script and SLURM do.

```{eval-rst}
.. automodule:: polyequil.study
   :no-members:

.. automodule:: polyequil.study.matrix

.. automodule:: polyequil.study.slurm

.. automodule:: polyequil.study.driver
```
