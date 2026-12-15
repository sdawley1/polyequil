# API reference

Generated from the docstrings. The names re-exported by the top-level
package are documented in the module that defines them.

```{eval-rst}
.. automodule:: polyequil
   :no-members:

.. automodule:: polyequil.box

.. automodule:: polyequil.configuration

.. automodule:: polyequil.topology

.. automodule:: polyequil.trajectory

.. automodule:: polyequil.ensemble

.. automodule:: polyequil.execution

.. automodule:: polyequil.accumulators

.. automodule:: polyequil.results

.. automodule:: polyequil.reciprocal

.. automodule:: polyequil.backends

.. automodule:: polyequil.indices

.. automodule:: polyequil.artifacts

.. automodule:: polyequil.artifact_response
   :no-members:

.. automodule:: polyequil.artifact_response.driver

.. automodule:: polyequil.artifact_response.estimate

.. automodule:: polyequil.artifact_response.analysis

.. automodule:: polyequil.artifact_response.vector

.. automodule:: polyequil.power_analysis.estimate

.. automodule:: polyequil.conventions

.. automodule:: polyequil.errors

.. automodule:: polyequil.observables.blocking

.. automodule:: polyequil.observables.autocorrelation

.. automodule:: polyequil.observables.chain

.. automodule:: polyequil.observables.form_factor

.. automodule:: polyequil.observables.number_density

.. automodule:: polyequil.observables.pair

.. automodule:: polyequil.observables.structure

.. automodule:: polyequil.observables.extrapolation

.. automodule:: polyequil.observables.window

.. automodule:: polyequil.observables.dynamics

.. automodule:: polyequil.observables.relaxation

.. automodule:: polyequil.io.hdf5

.. automodule:: polyequil.io.lammps

.. automodule:: polyequil.io.atomistic

.. automodule:: polyequil.plotting

.. automodule:: polyequil.reference

.. automodule:: polyequil.cli
```

## Logging

The library logs through the standard `logging` module and never configures
it. The loggers are `polyequil.ensemble` (DEBUG: the tasks of an evaluation
and each reduced slice), `polyequil.reference` (INFO: the folder a set was
verified in, each download) and `polyequil.io.lammps` (INFO: the frames
converted). Every `polyequil-*` command takes `-v`/`--verbose` (INFO, then
DEBUG, on stderr). Details are in {doc}`dev/debugging`.

## Melts: `polyequil.melts`

One driver builds and runs ensembles of bead-spring melts with LAMMPS, for
three models, each a folder with one `forcefield.in` and a `Model`:

| Command | Model | What follows the preparation |
|---|---|---|
| `polyequil-kg` | Kremer-Grest (`polyequil.melts.models.kg`) | NVT production at $T = 1$, $\rho = 0.85$ |
| `polyequil-grest` | Grest's attractive melts (`polyequil.melts.models.grest`) | switch-on, thermal history, NVT productions |
| `polyequil-hsu-kremer` | Hsu-Kremer (`polyequil.melts.models.hsu_kremer`) | switch-on, thermal history, NVT productions |

Every melt is prepared as a Kremer-Grest melt, with one of six protocols.
`--help` of each command (or of `python -m polyequil.melts.models.<name>`) is
its user's guide; the text is the docstring of `polyequil.melts.driver` below.

```{eval-rst}
.. automodule:: polyequil.melts
   :no-members:

.. automodule:: polyequil.melts.driver

.. automodule:: polyequil.melts.model

.. automodule:: polyequil.melts.models.kg

.. automodule:: polyequil.melts.history

.. automodule:: polyequil.melts.volume

.. automodule:: polyequil.melts.runset

.. automodule:: polyequil.melts.cell
   :no-members:

.. automodule:: polyequil.melts.cell.build_melt

.. automodule:: polyequil.melts.cell.prepack

.. automodule:: polyequil.melts.cell.affine

.. automodule:: polyequil.melts.cell.make_protocol
```

### Attractive melts: `polyequil.melts.models.grest`

The command `polyequil-grest` builds and runs ensembles of melts of Grest's
attractive Kremer-Grest model (G. S. Grest, J. Chem. Phys. 145, 141101, 2016:
the Lennard-Jones cutoff at 2.5 sigma, truncated and shifted). Each melt is
prepared as a standard Kremer-Grest melt (WCA, $T = 1$, $\rho = 0.85$) by one
of the preparation protocols; then the attraction is switched on at constant
pressure and $T = 1$, the melt is taken to the target temperature by a thermal
history, and NVT production runs in the box all replicas of a set share.
`polyequil-grest --help` (or `python -m polyequil.melts.models.grest --help`) lists every option and describes the run sets and
their files.

What to know before running it:

- **Pressure.** Grest's published densities are at $P = 0.02$; the default
  `--pressure` is 0. Pass `--pressure 0.02` to compare with them: 0.889 at
  $T = 1$ ($N = 500$, $k_\theta = 0$), 0.885 ($N = 200$, $k_\theta = 1.5$), and
  Table I, which `polyequil.melts.models.grest.model.published_density` interpolates.
- **Stiffness.** `--kappa` is $k_\theta$ in $\epsilon$; any finite value is
  accepted, and the default is two sets, 0.0 and 1.5. With $k_\theta > 0$ the
  chain dimensions drift on cooling ($\langle R^2\rangle = 532$ at $T = 1$ and
  734 at $T = 0.6$ in Table I), so a melt prepared at $T = 1$ is out of
  equilibrium at another temperature until its chains have relaxed. The command
  prints a warning.
- **Glass transition.** $T_g \approx 0.43$ for $k_\theta = 0$ and 0.48 for
  $k_\theta = 1.5$. Below it expect the result to depend on the history (our remark, not the
  paper's).
- **Box.** Every edge must stay above 5.8 sigma (twice the cutoff plus the
  neighbour skin).
- **Ours, not the paper's.** The Langevin friction (the shared driver's,
  $\Gamma = 0.5/\tau$ for every system; Grest used $0.01/\tau$ for $N = 200$
  and $0.5/\tau$ for $N = 500$), the barostat (the paper names none) and the
  timestep (`--timestep`, default 0.005, one value for the switch-on, the
  constant-pressure stages and the production; Grest used $0.01\,\tau$); bonded
  neighbours keep FENE's own WCA. Each replica's `seeds.json` lists the
  model's choices under `"model"`.
- **Switch-on.** It starts where the melt was prepared, at $\rho = 0.85$ and
  $T = 1$, which for $r_c = 2.5\sigma$ the paper places in the two-phase
  regime: the melt is under tension until the barostat has compressed it (to
  about 0.89 within a few $\tau$ in our short runs). A switch-on or stage whose
  density falls below 0.3 is stopped with an error; that did not happen in any
  Grest run here.
- **Times.** `--switch-time`, `--hold-time`, `--cooling-rate`,
  `--temperature-step` and `--step-time` have no defaults.

One command per thermal history, for Grest's flexible melt (500 chains of
$N = 500$). The times follow what the paper reports (1e4 tau of equilibration
at $T = 1$ with the attraction on; cooling at 1e-6 and 1e-7
$\epsilon / (k_B \tau)$). They are starting points, not validated settings:
nothing in this package has been run at this scale.

```bash
# isothermal: jump from T = 1 to 0.6 (above T_g), hold, production.
# 1e4 tau at T = 1 as in the paper; the same again at the target (our guess).
polyequil-grest --kappa 0 --n-beads 500 --n-chains 500 --replicas 4 \
    --pressure 0.02 --history isothermal --temperature 0.6 \
    --switch-time 10000 --hold-time 10000

# quench: the same run to T = 0.3, below T_g; the stage's trajectory
# (T0.3/traj.stage.lammpstrj) has dense frames for the first 100 tau.
polyequil-grest --kappa 0 --n-beads 500 --n-chains 500 --replicas 4 \
    --pressure 0.02 --history quench --temperature 0.3 \
    --switch-time 10000 --hold-time 10000

# cooling: T = 1 to 0.2, the paper's range, at 1e-6, the faster of its two
# rates: 8e5 tau, 1.6e8 steps of 0.005. 1e-7 takes ten times as long.
polyequil-grest --kappa 0 --n-beads 500 --n-chains 500 --replicas 4 \
    --pressure 0.02 --history cooling --temperature 0.2 --cooling-rate 1e-6 \
    --switch-time 10000 --hold-time 1000

# stepwise: down to 0.4 in steps of 0.05 with 5e4 tau at each temperature (a
# mean rate of 1e-6) and 2500 tau of production (500000 steps of 0.005) at
# each of the 12.
polyequil-grest --kappa 0 --n-beads 500 --n-chains 500 --replicas 4 \
    --pressure 0.02 --history stepwise --temperature 0.4 \
    --temperature-step 0.05 --step-time 50000 --switch-time 10000 \
    --production-steps 500000
```

The paper built its melts following Auhl et al. (2003); add
`--start-kuhn-length --protocol auhl2003` for that preparation (the default is
`fast_pushoff`). A production trajectory converts with
`polyequil.io.lammps.convert_lammps` from the files of its stage directory:
`T<temperature>/final.data`, `traj.lammpstrj` and `log.production.lammps`.

```{eval-rst}
.. automodule:: polyequil.melts.models.grest

.. automodule:: polyequil.melts.models.grest.model
```

### Attractive melts: `polyequil.melts.models.hsu_kremer`

The command `polyequil-hsu-kremer` (or `python -m polyequil.melts.models.hsu_kremer`)
builds and runs ensembles of melts of the attractive bead-spring model of Hsu
and Kremer (H.-P. Hsu and K. Kremer, J. Chem. Phys. 150, 091101, 2019: a short
cosine well added to WCA between non-bonded beads, and a bending potential
$-a_\theta \sin^2(b_\theta \theta)$ in place of the Kremer-Grest one). Each
melt is prepared as a standard Kremer-Grest melt (WCA, $T = 1$,
$\rho = 0.85$) by one of the preparation protocols; then the model is
switched on at constant pressure and $T = 1$, the melt is taken to the target
temperature by a thermal history, and NVT production runs in the box all
replicas of a set share. `polyequil-hsu-kremer --help` lists every option,
describes the run sets and their files, and shows the notes below in full.

What to know before running it:

- **Stiffness.** `--kappa` is $k_\theta$ in $\epsilon$: 0.5, 1.0, 1.5 or 2.0,
  the published parameter sets, or 0, which is our choice (no bending
  potential; the command prints a warning). Any other value is refused before
  anything is built. The default is two sets, 0.0 and 1.5.
- **Two bending potentials.** The melt is prepared with the Kremer-Grest
  bending energy $k_\theta (1 - \cos\theta)$ ($\theta$ between successive
  bonds; the same potential as LAMMPS's `cosine` style, $k_\theta (1 +
  \cos\theta)$ with the angle at the middle bead). The Hsu-Kremer bending
  potential replaces it at the switch-on.
- **The switch-on is a strong transient.** In our run (5000 beads, $N = 50$,
  $k_\theta = 1.5$) the temperature rose to 1.36 within 0.4 tau, the pressure
  peaked near 1.8, and the density dipped to 0.807 before returning to 0.845
  by 20 tau. Give `--switch-time` at least 50 tau.
- **Conformations.** The papers report that the published $b_\theta$
  reproduce the Kremer-Grest conformations at $T = 1$ and nearly keep them on
  cooling. Our short checks found chains slightly smaller than in the
  Kremer-Grest melt ($\langle\cos\theta\rangle = 0.460$ against 0.490;
  $\langle R^2(s)\rangle / s$ lower by 2 to 5 percent at $s = 3$ to 5; one
  5000-bead melt, 150 to 300 tau after the switch-on). This must be validated
  at pilot scale.
- **Pressure and density.** The model is built for $P = 0$ at $\rho = 0.85$,
  $T = 1$; the default `--pressure` is 0.
- **Glass transition.** $T_g \approx 0.64$ for $N = 50$ and 0.67 for long
  chains ($k_\theta = 1.5$). Below it the result depends on the history.
- **Box.** Every edge must stay above 4.2 sigma (twice the cutoff 1.59 plus
  the neighbour skin).
- **Times.** `--switch-time`, `--hold-time`, `--cooling-rate`,
  `--temperature-step` and `--step-time` have no defaults. The papers state
  no timestep, friction or barostat parameters for this model at constant
  pressure; the ones used are ours.
- **A LAMMPS warning to ignore.** "1 of 28001 force values in table
  HSU_KREMER_PAIR are inconsistent with -dE/dr" is the node at $r = 2^{1/6}$,
  where the force is zero and its slope has a kink.

One command per thermal history, with the system's defaults (4 replicas of at
least 50000 beads, $N = 50$). They are starting points, not validated
settings: no time here has been checked for equilibration.

```bash
# isothermal: jump from T = 1 to 0.8 (above T_g), hold, production.
polyequil-hsu-kremer --kappa 1.5 --history isothermal --temperature 0.8 \
    --switch-time 500 --hold-time 5000

# quench: the same run to T = 0.5, below T_g; the stage's trajectory
# (T0.5/traj.stage.lammpstrj) has dense frames for the first 100 tau.
polyequil-hsu-kremer --kappa 1.5 --history quench --temperature 0.5 \
    --switch-time 500 --hold-time 5000

# cooling: T = 1 to 0.5 at 8.3e-7, the mean rate of the papers' stepwise
# schedules, as a continuous ramp: 6e5 tau.
polyequil-hsu-kremer --kappa 1.5 --history cooling --temperature 0.5 \
    --cooling-rate 8.3e-7 --switch-time 500 --hold-time 5000

# stepwise: the 2019 paper's schedule, steps of 0.05 with 60000 tau at each
# temperature, and a production at each of the 10. (Singh, Hsu and Kremer,
# Macromolecules 53, 7312, 2020, and the 2023 paper: 0.025 every 30000 tau.)
polyequil-hsu-kremer --kappa 1.5 --history stepwise --temperature 0.5 \
    --temperature-step 0.05 --step-time 60000 --switch-time 500
```

```{eval-rst}
.. automodule:: polyequil.melts.models.hsu_kremer

.. automodule:: polyequil.melts.models.hsu_kremer.potentials
```

## Response measurements: $\kappa_T$ and $\chi$

Two commands continue finished run sets of any melt model with LAMMPS and
turn the response into the inputs of the two global indices:
`polyequil-kappa-t` measures the isothermal compressibility $\kappa_T$
(density index) and `polyequil-chi` the orientational susceptibility $\chi$
(orientational index). `--help` of each command is its user's guide; the text
is the docstring of its `driver` module below.

**Glassy and late-window $\kappa_T$, and the NPT cross-check (prototype).**
`kappa_T.json` (schema 3) also holds `glassy`, the same fit over an early
window [T0, T1) of the same runs (`--glassy-window T0 T1`, default 10 to 50 τ
after the density step, a pilot default; T0 must be below `--discard`). The
window is not recorded in `options.json`, so another window re-analyses the
same runs; `kappa_T.json` records it as `glassy.window_tau`. Read
`relaxation_status` before using `pooled`. `"no_relaxation_detected"` means
neither the late window against the glassy one nor the late window's halves
differ (paired $t$ over parents, `window_t` and `drift_t`); it is not
evidence that the melt relaxed: a glass on its plateau reads the same, and
`detectable_relative_difference` is the smallest relative difference the
test would have caught. `"relaxation_detected: ..."` says which test fired,
and `pooled` is then a late-window value, not the relaxed response.
`"not_tested: ..."` means no test was made: fewer than four parents, windows
that overlap, or no glassy value (see `glassy.reason`). A relaxation slower
than the whole run leaves both windows at the glassy value. Below $T_g$
both values are legitimate inputs of
{func}`~polyequil.indices.density_index`, and $X_\rho$ differs between them:
pass `glassy.pooled` or `pooled` as an `Estimate` and name which one you
used. `--npt-time TAU` adds one constant-pressure run per parent at the last
age (`npt.in`; `--npt-damping`, default 10 τ) and reports `npt`: the
volume-fluctuation $\kappa_T$ of each parent, pooled, and compared with the
late-window and glassy values (`against_late`, `against_glassy`: a
`verdict`, the `ratio` with its standard error, and the detectable relative
difference; `inconclusive` below four parents). It is a cross-check only and
changes no reported $\kappa_T$. Each parent's precision is
`kappa_t_standard_error`; `bias_small` (and `all_bias_small`) says only that
the finite-run bias of the variance is small, not that the value is precise.
The NPT runs live in a folder named by `--npt-time` and `--npt-damping`, so
other values run new NPT runs and redo no response run.

```{eval-rst}
.. automodule:: polyequil.isothermal_compressibility
   :no-members:

.. automodule:: polyequil.isothermal_compressibility.estimate

.. automodule:: polyequil.isothermal_compressibility.fluctuation

.. automodule:: polyequil.isothermal_compressibility.driver

.. automodule:: polyequil.orientational_susceptibility
   :no-members:

.. automodule:: polyequil.orientational_susceptibility.estimate

.. automodule:: polyequil.orientational_susceptibility.driver

.. automodule:: polyequil.orientational_susceptibility.field
```

**The C++ kernel from Python.** The per-segment arithmetic of the C++ fix is
`fix_orient_field/orient_kernel.cpp`, a C ABI with no LAMMPS header.
`polyequil.orientational_susceptibility.native` compiles it with the system
C++ compiler (`$CXX`, else `c++`, `clang++` or `g++`), loads it with
`ctypes` and calls it on NumPy arrays; the tests check it against `field.py`
in CI, with no LAMMPS executable. It raises when there is no compiler. A
built library is named by a hash of what built it and reused. Without a
compiler the kernel tests skip, unless `POLYEQUIL_REQUIRE_CXX=1` (set in CI)
makes them fail.

```{eval-rst}
.. automodule:: polyequil.orientational_susceptibility.native
```

**Virial check (test T9, prototype).** `polyequil.isothermal_compressibility.virial`
holds the exact reference of the density-channel twin of T8: B2 and B3 of
the WCA fluid by quadrature, its B4 at T = 1, and P, κ_T and S(0) of the
virial series to B4, with the pressure LAMMPS logs for N atoms
(`lammps_pressure`). The `lammps`- and `slow`-marked test of
`tests/test_virial.py` runs `wca_fluid.in` (a dilute WCA fluid) at five
densities and checks that every run's pressure, κ_T by response and S(0)
by fluctuation match it, so that X_ρ = 0. Its defaults are provisional
(design section 7.1).

```{eval-rst}
.. automodule:: polyequil.isothermal_compressibility.virial
```

### chi(N) extrapolation: `polyequil.orientational_susceptibility.chain_length`

The command `polyequil-chi-extrapolate` reads the `chi.json` that
`polyequil-chi` wrote in run sets differing only in chain length, and
extrapolates chi to a target N (a prototype; its defaults are provisional).
In Python, read the status first, then take chi as an `Estimate` for
`orientational_index`. The target is the N of the melt being diagnosed (500
here), and the error of that chi is common to every melt of that N, so it
does not count as independent between them. `chi(systematic=True)` adds the
spread over the forms the data do not reject:

```python
from polyequil.indices import Estimate, orientational_index
from polyequil.orientational_susceptibility.chain_length import chi_extrapolation

result = chi_extrapolation(lengths, Estimate(chis, errors), target_n=500, segment_bonds=1)
print(result.status, result.warnings)  # consistent, form-limited, unchecked, inconsistent
x_q = orientational_index(sq0, temperature=1.0, chi=result.chi(systematic=True))
```

```{eval-rst}
.. automodule:: polyequil.orientational_susceptibility.chain_length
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
