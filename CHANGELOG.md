# Changelog

All notable changes to `polyequil` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Every pull request
adds a line under **Unreleased**; a release renames that section to the new
version and date.

## [Unreleased]

### Added

- A friendlier docs site (WP11): a landing page with link cards and a
  pipeline diagram, a sidebar grouped into Getting started, Reference,
  Development and Project, the house colors and a logo, copy buttons on code
  blocks and "edit on GitHub" links; the tutorial notebook rendered with its
  outputs and figures (executed by myst-nb at every build, the committed
  notebook still without outputs); the API reference split into nine pages,
  each opening with a table of its modules, with a diagram of the two layers
  and links to the Python, NumPy, SciPy and h5py docs (intersphinx). The
  diagrams are Mermaid text, so no generated figure is committed.
- `tests/test_packaging.py` checks that `CHANGELOG.md` has a dated section
  and a link for `project.version`, beside the tag check in `cd.yml` (WP11).
- Chain-shape and static end-to-end observables in `polyequil.observables`:
  `gyration_tensor_shape` (the chain-averaged sorted eigenvalues of the
  gyration tensor, asphericity, acylindricity and relative shape anisotropy
  kappa^2), `end_to_end_squared`, `end_to_end_distribution` (P(R_ee) on
  given bins, chains past `r_max` reported in `n_outside`),
  `end_to_end_gyration_ratio` (<R_ee^2> / <R_g^2>, 6N/(N+1) for ideal
  chains) and the reference `gaussian_end_to_end_distribution`, with the
  helpers `per_chain_gyration_tensor` and `per_chain_end_to_end`, which
  `end_to_end_autocorrelation` now shares (WP4, #80).
- `polyequil.observables.form_factor`: `debye_function` (the continuous
  Gaussian chain, summed as its series below q^2 R_g^2 = 1) and
  `gaussian_chain_form_factor` (the exact discrete Gaussian chain of N
  beads, closed form with a moment series at small q), the references of
  P(q); `chain_form_factor_vector`, P(q) of one chain at given wavevectors,
  not orientationally averaged, so aligned chains show their anisotropy;
  and `guinier_fit`, R_g^2 from ln P = -q^2 R_g^2 / 3 per replica of an
  ensemble P(q), over the smallest q with q R_g <= 1 (refused below three),
  with the replicas' standard error and the truncation bias stated
  (WP4, #82).

### Changed

- Module docstrings no longer end with an author and a date, so the API
  reference shows none; `docs/dev/style.md` §1 and `AGENTS.md` drop the
  rule, and git history records authorship (WP11).
- `docs/course.md` (week 1) and the WP11 row of `docs/design.md` name the
  v0.1.0 and v0.2.0 releases instead of "no release tag yet" (WP11).

### Fixed

- `radius_of_gyration` raises `ValidationError` instead of returning inf
  when R_g^2 leaves the float range (D-380) (WP4, #80).
- `gyration_tensor_shape` computes kappa^2 from the scale-free eigenvalues,
  so it is no longer NaN far from unit lengths (D-382), and it and
  `end_to_end_gyration_ratio` refuse chains whose beads coincide also when
  round-off leaves their centre inexact (D-383) (WP4, #80).
- `guinier_fit` refuses a q where 1 - P is below `GUINIER_MIN_DROP`
  (1e-8) in any replica, instead of returning an R_g^2 set by round-off
  (25 % low at q = 1e-8, and 0 +- 0 at q = 1e-9) (D-390), and refuses
  `q_rg_max` at or above sqrt(3) (WP4, #82).

## [0.2.0] - 2026-12-15

The simulation layer (LAMMPS preparation of Kremer--Grest and Grest melts,
the kappa_T and chi response protocols, controlled preparation artifacts and
the power analysis), the local and dynamic observables, the atomistic mapping,
the command-line interface and the GPU backend, with plotting, benchmarks and
the course map.

### Added

- `docs/course.md`: a page that maps each week of the APC 524 course to
  the polyequil feature, files, command and tests that cover it, honest
  about the partial weeks; `tests/test_docs_course_map.py` checks that every
  path and name the page cites exists (WP11, #72).
- `benchmarks/bench_kernels.py`: a benchmark harness that times g(r), S(k)
  at N_q = 10^2, 10^3 and 10^4 modes, S_Q(k), the order tensor, R_g^2, MSID,
  P(q), the aligning field in Python and in C++ through ctypes, S(k),
  S_Q(k) and the order tensor on each GPU backend of `--gpu` (a backend
  that cannot run is a row marked "not run" with its reason), and a
  `TrajectoryEnsemble` in serial, inner, outer and hybrid mode, with the
  strong scaling of g(r) over `--threads` and its Amdahl serial fraction, on
  random-walk melts of N = 2000 and 20000 beads at density 0.85 built in
  code; best of N after a warm-up that is reported on its own, the machine
  and its load average recorded, and a run on a loaded machine refused
  unless flagged. With `--profile` it adds a cProfile of one
  `polyequil diagnose`. The tables, g(r) before and after #68 among them,
  how to profile, and the Della command for the GPU column are in
  `docs/benchmarks.md` (WP6, #73).
- `noxfile.py`, a task runner run as `uvx nox` (nox is not a dependency):
  the default sessions `lint`, `mypy`, `tests` (Python 3.11-3.13), `docs`
  and `prek` run CI's exact commands in `uv sync --locked` environments, and
  `slow`, `gpu`, `lammps` and `extended` run the marked tests on request.
  `tests/test_noxfile.py` keeps the sessions in step with the CI workflow,
  the pytest markers, AGENTS.md and the docs; usage in `docs/dev/tasks.md`
  (WP11, #64).
- `polyequil.backends`: the array-namespace switch (`BACKENDS`,
  `array_namespace`, `to_numpy`, the `ArrayNamespace` protocol) and
  `backend="numpy" | "cupy"` on `structure_factor`,
  `orientational_structure_factor`, `order_tensor` and
  `reciprocal.collective_amplitudes`, which run the direct S(k) sum and the
  Q accumulation on a CUDA GPU through CuPy, imported lazily. A backend that
  cannot run raises the new `BackendUnavailableError`, never falls back;
  a device failure after the check (out of memory, a CUDA library) is
  raised as the same error with its cause (`device_errors`); results are
  host arrays with `provenance["backend"]`, so CPU and GPU results share
  one convention; `TrajectoryEnsemble` refuses a device backend, passed as
  `backend=` or bound by `functools.partial`, outside serial execution. CI
  drives the device path with a NumPy stand-in that refuses host arrays
  like CuPy and records each function's device calls and host copies; the
  `gpu`-marked CPU/GPU agreement tests run by hand (Slurm template in
  `docs/dev/testing.md`), and the tolerance `GPU_TOLERANCE` (amplitudes
  within 1e-13 per unit of summed weight) is not yet measured on a device
  (D-260) (WP6, #67).
- The command `polyequil` (also `python -m polyequil`), for trajectories
  without LAMMPS: `--version`; `info` (frames, chains, box, units, thermo
  columns of each file, `--json [OUT]`); `convert` (wraps `convert_lammps`);
  `diagnose` (each file or directory of `*.h5` one replica: per window, the
  window means of $R_g^2$, the end-to-end MSID, the density and $S_Q(0)$,
  with $S_0$ given `--k-fit` and $X_\rho$, $X_Q$ given `--kappa-t` and
  `--chi`, across replicas through `TrajectoryEnsemble` with standard
  errors and M - 1 degrees of freedom; none with one file; a table, or
  strict JSON with `--json [OUT]`). The notes say that a zero index is
  necessary, not sufficient, that errors below 8 replicas are t intervals,
  and which S_Q(0) X_Q uses. Default window: the later half of the run. Bad
  options exit 2, failures after them exit 1. `polyequil --help` lists the
  other commands (WP11, #69).
- `polyequil.observables.chain_form_factor`: the orientationally averaged
  single-chain form factor P(q) = (1/N^2) sum_ij sin(q r_ij) / (q r_ij) on
  unwrapped chains, normalised to P(0) = 1 and averaged with equal weight
  over chains (`conventions.FORM_FACTOR_NORMALIZATION`); chains of unequal
  length are refused. Test T3 now covers the Debye form factor: Gaussian and
  freely jointed chains against their exact discrete sums at finite N, a
  rigid rod, the continuous Debye limit of both, and the Guinier slope
  -R_g^2 / 3 against `radius_of_gyration` (WP4, #62).
- `.github/workflows/cd.yml`: on pull requests, by hand and on a pushed tag
  `v*`, builds the sdist and wheel, runs `twine check --strict`, compares
  both with the tracked files they should hold, installs the wheel in a
  clean Python 3.11 venv and runs `import polyequil` and every console
  script's `--help`, runs the reference-set tests from the unpacked sdist,
  and keeps both files as a run artifact; on a tag it first checks that the
  tag matches the version. It publishes nothing; how to turn on TestPyPI and
  how to tag a release are in `docs/dev/style.md` §6 (WP11, #63).
- `polyequil.orientational_susceptibility.native` (`build_kernel`,
  `load_kernel`, `OrientKernel.segment_forces`, `default_compiler`): the
  per-segment arithmetic of `fix orient/field` moves into
  `fix_orient_field/orient_kernel.cpp`, C++ with a C ABI and no LAMMPS
  header, which the fix calls and Python compiles on demand and calls through
  `ctypes`; its C functions carry a `polyequil_` prefix. A built library is
  named by a hash of its source, header, compiler and flags and reused
  (D-271). CI now checks the C++ against `field.py` without LAMMPS, and with
  `POLYEQUIL_REQUIRE_CXX=1` cannot skip it (D-273). The fix's forces are
  unchanged to the bit; its energy and order sums can differ in the last bits
  where the compiler fuses multiply-adds (WP7, #66).
- Logging: three library modules log through `logging.getLogger(__name__)`
  (`polyequil.ensemble` at DEBUG: the tasks of an evaluation and each
  reduced slice; `polyequil.reference` and `polyequil.io.lammps` at INFO:
  the set found or downloaded, the frames converted). The package logger
  has a `NullHandler`, and the library never configures logging or prints.
  Every console command takes `-v`/`--verbose` (repeatable: INFO, then
  DEBUG, to stderr; in `polyequil-study` before or after the subcommand).
  `docs/dev/debugging.md` lists the loggers and the
  debugging workflow (`pytest --pdb`, `--log-cli-level`, `caplog`)
  (WP11, #65).
- `polyequil-kappa-t` reports a glassy $\kappa_T$ beside the late-window one,
  from the same fit over an early window [T0, T1) of the same logs
  (`--glassy-window`, default 10 to 50 τ, a pilot default), and tests for a
  relaxation between them: a paired $t$ over parents of the two windows and of
  the late window's halves (`relaxation_status`: `no_relaxation_detected`,
  which is not evidence of relaxation, with the difference the test could
  detect; `relaxation_detected: ...`; `not_tested` below 4 parents or when the
  windows overlap); `estimate.kappa_T_windows`. Opt-in NPT volume-fluctuation
  cross-check: `--npt-time`/`--npt-damping` run `npt.in` (`fix nph` with the
  production's Langevin thermostat) per parent at its own unstrained pressure,
  in a folder named by those options, and `fluctuation.kappa_T_from_volume`
  (finite-run bias of the variance corrected, with a block standard error)
  and `compare_with_response` (ratio with its error, `inconclusive` below 4
  parents) report it beside $\kappa_T$, which it never changes;
  `polyequil-study` counts the NPT runs in its wall time (D-232). Prototype
  with pilot defaults (WP7, #59).
- `ExecutionPolicy("inner")` and the hybrid `ExecutionPolicy("outer",
  threads_per_worker=k)`: `threads_per_worker` threads per task within
  `ensemble_workers * threads_per_worker <= total_cpus`, passed to every
  observable as `threads` by `TrajectoryEnsemble` (which passed 1 before).
  Native BLAS and OpenMP pools, numba's OpenMP runtime included (D-281),
  stay at one thread in every mode, so results stay bit-identical across
  modes. `execute` refuses more threads per task than numba can start
  before any task runs (WP14, #68).
- `polyequil.artifact_response.vector` and `paired_vector_detection`: a
  vector diagnostic scored by its largest paired |t| over bins at a
  family-wise level equal to the scalar alpha, by Bonferroni critical values
  (default) or exact sign-flip enumeration over parents (M from 10 to 20 at
  z = 3). `polyequil-artifacts-analyse` and `polyequil-artifacts` score
  g(r) with it on request (`--g-r R_MAX N_BINS`, `--vector-rule`), with
  bins of fewer than `ARTIFACT_G_R_MIN_PAIRS` pairs per frame in `zero0`
  excluded and `r_max` checked against the most aligned cell before any
  run; with Bonferroni and enough parents the sign-flip detections are
  reported beside it, with the level each attains (sign-flip runs at
  floor(alpha n) / n), and the smallest detectable per-bin difference shows
  that below about M = 10 an undetected g(r) cannot test H1. On synthetic
  data sign-flip gains power only when many bins move together.
  `indices.onset_amplitude` makes the lambda* rule public (no change in
  behaviour). `DETECTION_SCHEMA` stays 1. A prototype: its defaults are
  provisional (WP8, #58).
- `polyequil.isothermal_compressibility.virial` and `wca_fluid.in`: test T9
  (prototype), the dilute WCA fluid against its virial equation of state,
  the density-channel twin of T8. B2 and B3 of the WCA Mayer function by
  Gauss-Legendre quadrature (checked on hard spheres, the square well,
  scipy quad and the Fourier route; validated for 1e-3 <= T <= 1e6),
  `WCA_B4` (2.968 at T = 1, a Monte Carlo of its three diagrams),
  `virial_state` (P, K, kappa_T, S(0) of the series to B4) and
  `lammps_pressure` (the pressure LAMMPS logs, which counts 3N - 3 kinetic
  degrees of freedom). A `lammps`- and `slow`-marked test runs the fluid at
  five densities, eight replicas each (40 runs, three minutes), and tests
  every run's pressure against the reference at its own logged
  temperature, per density and pooled, the bulk modulus of the residuals,
  and S(0) by fluctuation, so X_rho = 0 to about 0.013. Conventions
  `VIRIAL_EOS`, `WCA_FLUID` and `VIRIAL_CHECK_PRESSURE`. Every default of
  the check is provisional; `virial` joins the API section of #39 (D-211)
  (WP7, #57).
- `polyequil.orientational_susceptibility.chain_length` and the command
  `polyequil-chi-extrapolate` (prototype): chi(N) extrapolated from run sets
  of several chain lengths, chi_inf + a/M by default in M = N - n_s segments
  per chain, a weighted fit (1/se^2 or `--weights pooled`) whose errors are
  multiplied by max(1, sqrt(chi2/dof)); the forms 1/N + 1/N^2, 1/sqrt(N) and
  constant are always fitted. The status is `inconsistent`, `unchecked`,
  `form-limited` (a form the data do not reject differs by more than two
  errors) or `consistent`; the spread over the forms not rejected is reported
  beside the error, or added with `chi(systematic=True)`. Each set's parents,
  density, run options and own checks are recorded and warned on;
  Kremer-Grest sets must share their density; `--out` is never inside a set
  and replaces a file only with `--force`. The defaults are provisional
  (`conventions.CHI_CHAIN_LENGTH`) (WP7, #56).
- `.pre-commit-config.yaml`: file-hygiene hooks and `ruff check`/`ruff format`
  (pinned to the ruff in `uv.lock`), run with `prek` on every commit after
  `uvx prek install`, and on all files by a new CI job; `.github/dependabot.yml`
  opens a monthly grouped pull request that updates the GitHub Actions (WP11).
- `polyequil.reference`: the registry of reference trajectory sets
  (`REFERENCE_SETS`: files with SHA-256 and size, and the system's metadata,
  including from when it is equilibrated), `reference_paths` and
  `reference_ensemble`. Files are found under an explicit `root`, else
  `POLYEQUIL_REFERENCE`, the source checkout or the user cache, and every
  byte is verified; a mismatch raises `FormatError` naming the file.
  `download=True` fetches a set with a URL into the cache (standard library
  only). `kg_N20_k0` is `trajectories/ex`, with a URL pinned to a commit; the
  N = 50 sets are registered with `url=None` (not distributed yet) and a
  provisional t_eq (`equilibrated_after_provisional`). Downloads use a private
  temporary file and a timeout, so they are safe to interrupt or run in
  parallel (WP11, #45).
- `examples/tutorial.ipynb` and `docs/tutorial.md`: a guided tour on
  `kg_N20_k0`, committed without outputs and run by `tests/test_tutorial.py`
  (WP11, #45).
- `polyequil.study` and the command `polyequil-study` (`example`, `plan`,
  `write`, `submit`, `status`): the design section 4 matrix as SLURM jobs.
  A study file (TOML) names the cells (model, stiffnesses, N, chains,
  preparations, temperatures); each run set gets a melt job and one job
  per later stage (kappa-t, chi, power-analysis, artifacts,
  artifacts-analyse) and temperature, with `--dependency=afterok:` on the
  ids `sbatch --parsable` returned. Every command line is checked with
  the command's own parser when the study is read, and the set names come
  from the new `melts.driver.set_directories`. One template
  (`study/templates/job.slurm`) with `module purge`/`module load`, the
  Python set-up, the user's LAMMPS binary, flags and launcher, and SIGTERM
  forwarded before the time limit. `submit` asks squeue first, skips what
  is done or queued, cancels and resubmits a queued job whose parent is
  submitted again, records each id at once in `jobs.json` and refuses
  `CHANGE_ME`; the shipped Princeton (Della, Stellar, Tiger) example marks
  every cluster fact as a placeholder. `polyequil._run.usage_errors` now
  checks another command's options for both the melt driver and the study,
  and the kappa-t, chi and artifacts drivers name their output folders and
  records (`RECORD`, `FOLDER`). chi's `--discard` and the artifacts'
  `--production` must be given outside N = 50 Kremer-Grest at
  k_theta <= 1.5; a cell's temperatures must be productions of its
  history; chi needs the plugin with a launcher or Kokkos/GPU flags; the
  wall-time estimate follows each command's options and timestep
  (WP10, #49).
- `polyequil.power_analysis` and the command `polyequil-power-analysis`: the
  dense continuation of the power analysis. Every finished production of a
  run set (any model; one temperature per invocation) is continued from its
  final.restart with the production's force field, neighbour settings,
  thermostat and timestep and a new Langevin seed
  (`conventions.POWER_ANALYSIS_STAGE`), the step counter reset at the
  parent's last state; frames `id mol type x y z ix iy iz` every
  `--dump-every` (0.5 tau) for `--run-time` (500 tau), thermo every
  `--thermo-every` (1 tau), each a whole number of the set's timesteps. Runs
  go to `rep*/[T*/]power_analysis/` as `<set>_rep<NNN>[_T<T>]_power_analysis.h5`,
  keeping the parent's root_seed and step; `options.json` (before any run),
  the lock and the strict manifest `power_analysis.json` go to
  `<set>/power_analysis[/T<T>]/`. Step 0 of every continuation must repeat
  its parent's last thermo line (energies and pressure diagonal), which
  refuses a wrong `--ktheta`. A finished run is reused only if it was made
  from this parent's final.restart (SHA-256) with this seed, timestep and
  step counts; each run is converted as soon as it ends (WP7, #46).
- `polyequil.observables.dynamics`: the window observables `msd` (g1 of the
  monomers, g2 relative to their chain's centre of mass, g3 of the chain
  centres; optionally the inner beads of each chain) and
  `end_to_end_autocorrelation` (C_ee), at lags on the window's frame grid,
  uniform or not, averaged over every time origin of one replica; error bars
  come from replicas through `evaluate_windows`. Positions are unwrapped with
  dumped image flags and the system's drift is subtracted by default; windows
  whose flags were rebuilt from bonds are refused, and so are, by `msd`,
  windows whose box changes between frames (D-155) and time grids too fine
  for the lag tolerance (D-156). Conventions `MSD`, `MSD_KINDS`,
  `END_TO_END_AUTOCORRELATION` and `LAG_RELATIVE_TOLERANCE`. (WP5, #47)
- `polyequil.observables.relaxation`: `crossing_time` (where each replica's
  curve first reaches a level, interpolated inside its bracketing lags,
  never extrapolated; the statuses `crossed`, `not_reached` and
  `before_first_lag` with bounds, and an error bar from the replicas only
  when every one crossed), `chain_relaxation_time` (tau*: g3 reaches
  <R_g^2>) and `end_to_end_relaxation_time` (tau_ee: C_ee falls to 1/e) on
  `evaluate_windows` results, and the Rouse check: `relaxation_time_scaling`
  (nu of tau ~ N^nu against 2 for tau*, or with `expected="rouse_ee"` against
  the exact finite-N Rouse exponent of tau_ee, 1.9615 between N = 20 and 50)
  and `rouse_end_to_end_autocorrelation` (the exact C_ee of a discrete Rouse
  chain). Types `CrossingTime` and
  `ScalingExponent`; conventions `CROSSING_INTERPOLATIONS`, `CROSSING_TIME`,
  `END_TO_END_RELAXATION_LEVEL`, `CHAIN_RELAXATION_TIME`,
  `END_TO_END_RELAXATION_TIME`, `ROUSE_END_TO_END_AUTOCORRELATION`,
  `ROUSE_TIME_EXPONENT`, `RELAXATION_TIME_SCALING` and
  `ROUSE_END_TO_END_EXPONENT` (WP5, #52).
- `small_k_scan` fits S0 and a at several k_fit from one evaluation of the
  shells, and `small_k_sensitivity` (type `SmallKSensitivity`) reports S0 per
  k_fit with its across-replica error and the paired shift from the smallest
  k_fit, flagged where it exceeds the t_(M-1) quantile at `DETECTION_Z`,
  with the smallest shift that rule detects (`detectable_shift`), since an
  unflagged k_fit is not shown to be unbiased; conventions `SMALL_K_SCAN` and
  `SMALL_K_SENSITIVITY` (WP5, #52).
- `polyequil.artifact_response` and the command `polyequil-artifacts`: the
  branched runs of WP8. Every finished production's last frame (final.data)
  is branched twice at lambda = 0 (zero0, the reference, and zero1, the
  false-positive control, each with its own seeds) and once per level of
  `align` and `stiffen`; every branch gets fresh velocities, a relaxation
  capped at a speed (`--cap-speed`, sigma / tau) and then free (relax.in,
  `conventions.ARTIFACT_RELAXATION`) and a production with frames from
  t = 0. The operators are applied to every
  parent before any run, and a refused level refuses the set with the largest
  admissible lambda. `artifacts.json` (schema 1) lists the branches, their
  trajectories (HDF5, keeping the parent's root_seed) and logs in parent
  order, the retained amplitude lambda_eff of each level
  (`artifact_response.estimate`, `conventions.RETAINED_AMPLITUDE`) and the
  relaxation checks (lowest and highest temperature, each run's longest bond
  at t = 0 and at the end, and zero0's end against its parent production,
  `conventions.ARTIFACT_END_CHECK`); FENE warnings after the capped stage, or
  a bond beyond `conventions.ARTIFACT_BOND_BOUND`, refuse the set, naming
  every such run. A finished run is reused only if it was made from this
  set's parent with these seeds. Default cap and levels
  (`ARTIFACT_CAP_SPEED`, `ARTIFACT_DEFAULT_AMPLITUDES`: align up to 0.2,
  stiffen 0.025 to 0.1) from a relaxation pilot; `--delete-dump` drops the
  text dumps once converted (WP8, #41).
- `polyequil.artifact_response._manifest`: the manifest's name, schema,
  operators, roles, branch names and seed-key rounding, defined once for the
  driver and the analysis (WP8, #41).
- `polyequil._run.lammps_command`, `record_options` and `output_lock`, shared
  by the commands that run LAMMPS (the first two replace copies in
  polyequil-chi and polyequil-kappa-t), and `melts.runset.FINAL_DATA` and
  `PRODUCTION_LOG` (WP8, #41).
- `polyequil._run.write_json(..., strict=True)`: refuses a non-finite number
  instead of writing a NaN or Infinity token (D-070); `output_lock` reports a
  filesystem that refuses the lock as a ValidationError (D-075) (WP8, #41).
- `polyequil.artifact_response.analysis`: the analysis of the branched WP8
  artifact runs. `paired_detection` scores the second lambda = 0 branch and
  every artifact level by per-parent differences from the first
  (`paired_estimate` against an exact zero reference, the paired t with
  M - 1 degrees of freedom; `conventions.DETECTION_PAIRED_SCORE`).
  `analyse` reads the run driver's `artifacts.json`, checks the parent order,
  the frame grids and that no window contains t = 0 or shares a frame, and
  writes `detection.json` with, per operator, window and diagnostic (S0,
  centred S_Q(0), MSID at a short n and at N - 1, R_g^2, pressure from the
  logs), the paired differences, scores, lambda* (a number, or null with a
  status) and the control's false positives, beside the manifest's retained
  amplitudes, relaxation checks and parent check (`DETECTION_SCHEMA`). The
  command `polyequil-artifacts-analyse` (`main_analyse`) runs it alone, and
  `polyequil-artifacts --window T0 T1 --k-fit K` (with `--short-separation`
  and `--z`) runs it once the manifest is written. `check_analysis_options`
  (with an `AnalysedSet`: the frame grid, chain length, segment and box) is
  the one check of the analysis options, which polyequil-artifacts runs on
  its planned grid before any run; `print_lambda_star` prints the result
  (WP8, #42).
- The WP8 analysis also scores the signed order q_aa along the align axis
  (`axial_order`, align only: the one diagnostic first order in the align
  lambda; `conventions.AXIAL_ORDER`), reports the debiased |<q>|^2 with a
  jackknife error over parents (`conventions.MEAN_ORDER_SQUARED`), reports a
  diagnostic it cannot score with the status `not_scored` and a reason
  instead of failing, and `polyequil-artifacts-analyse --jobs J` evaluates in
  J worker processes. The short MSID separation is
  `conventions.ARTIFACT_SHORT_SEPARATION` (WP8, #42).
- `polyequil.indices.paired_estimate`: the mean and standard error of
  per-parent differences between two branches grown from the same parent
  frames (`conventions.PAIRED_ESTIMATE`). Fed to `detection_threshold` with an
  exact zero reference it is the paired t test with M - 1 degrees of freedom,
  which WP8 needs because branches of one parent are correlated (WP8, #40).
- `polyequil.indices.centred_orientational_fluctuation`: S_Q(0) about the
  ensemble mean order tensor, per time slice, from `order_tensor` samples; the
  numerator of X_Q when the mean order is nonzero. Unbiased (the replica
  covariance with M - 1), with per-replica contributions as samples
  (`conventions.S_Q_CENTRED`) (WP8, #40).
- `polyequil.indices.detection_threshold` and `Detection`: the sensitivity
  lambda*, the smallest tested artifact amplitude from which every larger
  one departs from the equilibrium reference, per time slice. Each score is
  compared with the two-sided Welch t quantile at the normal tail beyond
  z = `conventions.DETECTION_Z`, with degrees of freedom from the replica
  counts, so the false-positive rate is nominal at M = 16; the lambda = 0
  control's false positives are reported and lambda* is NaN there (WP8, #37).
- `polyequil.artifacts`: the artifact operators of WP8, pure functions from one
  frame to another. `align` is the volume-preserving uniaxial stretch of
  `melts.cell.affine` applied to a frame about its box corner; `stiffen` maps
  every bond angle so that the freely rotating C_inf changes by exp(lambda),
  keeping bond lengths and torsions, and fits each rebuilt chain rigidly onto
  where it was. Both return the frame itself at lambda = 0; conventions
  `ALIGNMENT_OPERATOR`, `STIFFNESS_OPERATOR` and `ARTIFACT_CONTROL` (WP8, #38).
- `polyequil.orientational_susceptibility` and the command `polyequil-chi`:
  the susceptibility chi of finished Kremer-Grest run sets, measured as the
  response of the mean bond order to an aligning field of three strengths and
  both signs, with the field along a box axis for half the replicas and along
  a body diagonal for the others (`chi = (2 chi_axis + 3 chi_diagonal) / 5`),
  error bars across replicas, and checks of linearity, plateau and isotropy.
  The field runs inside LAMMPS in Python (`field.py`) or as the C++ plugin
  `fix orient/field`, which is tested against it. `--segment-bonds N` (the
  fix's `nseg`) applies the field to segments of N bonds, for comparison with
  `S_Q(0)` at the same segment length; both implementations then refuse
  chains whose atom IDs are not consecutive (WP7, #23).
- `polyequil.isothermal_compressibility` and the `polyequil-kappa-t` command:
  kappa_T of finished Kremer-Grest run sets, measured as a response. Short NVT
  runs at rho0 (1 + eps), eps = 0, ±1 % and ±2 %, branch off each replica's
  frames at three ages by default (first, logarithmic middle, last; `--ages`
  takes any times); kappa_T = 1 / K from a quadratic fit of P against
  ln(rho / rho0), with the error bar from the spread across replicas, reported
  per age and pooled over the ages together with a paired t test of whether
  the ages agree. The pooled `Estimate` is the `kappa_t` input of
  `density_index` (WP7, #22).
- `polyequil.grest` and the `polyequil-grest` command: build and run ensembles
  of Grest's attractive Kremer-Grest melts (J. Chem. Phys. 145, 141101, 2016:
  LJ truncated and shifted at 2.5 sigma, `forcefield.in`). A melt is prepared
  by any of the six Kremer-Grest protocols, the attraction is switched on at
  constant pressure, and one of four thermal histories (`--history
  isothermal`, `quench`, `cooling`, `stepwise`) takes it to the target
  temperature, with NVT production in the box the replicas of a set share.
  `polyequil.grest.model` holds the pair energy and force, the paper's Table I
  densities and T_g, and the model's hooks for the shared driver; `--help`
  says what is particular to the model (the published densities are at
  P = 0.02 while the default pressure is 0; k_theta > 0 drifts on cooling)
  (WP7, #25).
- `polyequil.hsu_kremer` and the `polyequil-hsu-kremer` command: the
  attractive bead-spring model of Hsu and Kremer (J. Chem. Phys. 150, 091101,
  2019), written from the papers: pair and bending potentials as functions,
  their LAMMPS tables with a stated accuracy, and `forcefield.in`. The command
  is the shared driver of attractive models run with this model: melts are
  prepared with any of the six Kremer-Grest protocols (ordinary cosine bending
  at k_theta), the model is switched on at constant pressure and T = 1, and a
  thermal history (`--history isothermal`, `quench`, `cooling` or `stepwise`)
  takes every replica to NVT production in the set's mean volume. k_theta = 0
  (no bending potential, our choice) and the published 0.5, 1.0, 1.5, 2.0
  only; `--help` and the package docstring say which settings are the papers'
  and which are ours, with one example command per history (WP7, #26).
- `examples/check_equilibration.py` adds a g(r) panel (first versus last frame,
  showing that local packing has relaxed before chain conformations) and
  draws the figure in the `polyequil.plotting` house style (WP11).
- `polyequil.plotting`: a house figure style. `use()` applies a matplotlib
  style sheet, a palette built only from the blue_orange gradient (a four-color
  line cycle that stays distinguishable for colour-blind readers, one-hue blue
  and orange ramps, a diverging map), and TeX Gyre Heros, a bundled free
  Helvetica clone; matplotlib as the optional extra `polyequil[plot]` (WP13, #19).
- `examples/check_equilibration.py`: loads the reference replicas, evaluates
  R_g^2 over time and <R^2(n)>/n over early, middle and late windows with
  error bars across replicas, and saves a figure; `examples/README.md`
  explains the result, and `tests/test_examples.py` runs it in CI
  (matplotlib joins the `dev` group) (WP11).
- `polyequil.io.atomistic`: all-atom DCD + PDB and LAMMPS `full` data + dump
  trajectories mapped to one bead per monomer (mass-weighted centre of the atoms
  chosen by atom-map numbers in a repeat-unit SMILES); end groups identified,
  recorded, and excluded; RDKit as the optional extra `polyequil[atomistic]`
  (WP12, #12).
- A `units` attribute on frames, windows, and files (`"lj"`, the default, or
  `"real"`); results are labelled in the frame's units and `TrajectoryEnsemble`
  refuses replicas in different units (WP12, #12).

- The public observables are importable from `polyequil.observables`
  (e.g. `from polyequil.observables import structure_factor`); the submodule
  paths still work (WP11, #9).
- `msid`, the mean-squared internal distance <R^2(n)> at each bond separation,
  averaged with equal weight per same-chain pair (WP4, #11).
- `normalized_msid` and `wlc_normalized_msid` in `polyequil.indices`: the MSID
  as x = n l / l_K and y = <R^2(n)> / (n l l_K), and the worm-like-chain
  reference y = 1 - (1 - exp(-2x)) / (2x), as plotted by Metcalfe et al.
  (2026, Figs. 8-10); numerically stable for every x >= 0 (WP4, #13).
- Full NumPy-style docstrings, with runnable examples, for `Box.from_bounds`,
  `Box.wrap` and `Box.minimum_image`; CI now publishes the built HTML site to
  GitHub Pages from `main` and uploads it as the `polyequil-docs-html` artifact
  on every run (WP11).
- `pair_correlation`, the monomer-monomer pair correlation function g(r) of one
  frame (all pairs of distinct monomers, minimum image, normalized by the
  frame's own volume and bead count), with MDAnalysis as a dev-only test oracle
  (WP4, #16).
- Full NumPy-style docstrings (parameters, returns, raises, and a runnable
  example) for the remaining user-facing entry points:
  `TrajectoryEnsemble.evaluate` and `evaluate_windows`, `TimeResolvedResult`,
  `ExecutionPolicy`, `Estimate`, `estimate_from`, `orientational_index`,
  `convert_lammps`, `MonomerMapping`, `Trajectory` and `Trajectory.window`; a
  test keeps every function the README and examples call fully documented
  (WP11).
- `polyequil.kg` and the `polyequil-kg` command: build and run ensembles of
  Kremer-Grest melts with LAMMPS. Starting cells are freely jointed or
  Kuhn-length random walks (`build_melt`), optionally pre-packed by the method
  of Auhl et al. 2003 or by our own take on the idea of the GAMERS code's
  pre-packing (`prepack`); the preparation protocol is a fast push-off,
  energy minimization alone, the 21-step compression scheme of Larsen et al.
  2011 in Kremer-Grest units, the force-capped protocols of Svaneborg et al.
  2016 and of GAMERS (Metcalfe, Szukalo and Webb 2026, implemented from the
  paper's description), or the slow push-off of Auhl et al. 2003, followed by
  one shared production stage
  with checkpoints, from which an interrupted run continues. NumPy, SciPy and
  Numba are now runtime dependencies (WP7, #20).
- `polyequil.kg.build_melt --alignment S`: cells whose bonds start aligned
  along z with bond orientational order S (biased growth for 0 < S < 1,
  straight chains for S = 1), in an orthorhombic box long enough along z that
  no chain meets its own image, and `--max-beads`. Boxes are three lengths
  throughout `polyequil.kg` (`seeds.json` gains `box_lengths`), and
  `21step.in` returns to the density of the cell it is given without
  changing the box shape.
  `polyequil-kg --alignment S` builds such sets, named `..._align<S>...`
  (WP7, #20).
- `polyequil.attractive`: the layer shared by attractive bead-spring models
  (WP7, #24). A model's command (`polyequil.attractive.driver.main` with the
  model's `Model`, which carries its folder, citation, hooks and optional
  `notes` for `--help`) prepares an ensemble with the unchanged Kremer-Grest
  pipeline and then:
  - switches the model's interactions on at constant pressure and T = 1
    (`production.in`, reached at the end of any Kremer-Grest protocol), with a
    Langevin seed of its own (`switchseed`) and damping times under names no
    protocol defines (`switchtdamp`, `switchpdamp`, `switchthermo`);
  - takes every replica through a thermal history: isothermal, quench,
    continuous cooling or stepwise cooling, each a sequence of
    constant-pressure stages (`stage.in`: `fix nph` with a Langevin
    thermostat whose target ramps and holds; the barostat starts each stage
    at the stage's temperature);
  - runs NVT production after each stage (`nvt.in`) in one box per set: the
    mean of the replicas' time-averaged volumes in the shape of the set's
    cell (`box_edges`), computed once and passed as `boxx`, `boxy`, `boxz`,
    so the replicas' boxes are equal bit for bit and S(k) averages across
    them mode by mode.
  One `--timestep` (default 0.005 tau) serves the switch-on, the stages and
  the productions. Each stage writes its mean volume over the second half of
  its hold with the means of the two halves of that window and the variance
  (`volume.txt`, `read_volume`, `read_volume_halves`); volumes.json records
  them with `half_mean_drift` and `replica_spread`, and the driver warns when
  the volume was still drifting by more than the replicas differ. Stages and
  productions checkpoint every `--checkpoint-steps` steps and continue after
  an interruption (`stage_resume.in`, `resume.in`) with a new recorded seed;
  no checkpoint is written or accepted inside the averaging window, so the
  volume is always the mean over all of it. The switch-on and the stages
  stop when the density falls below a floor (`rhomin`): a state point
  without a liquid. A set keeps its replicas and its box: other options,
  other replicas, replica directories beyond `--replicas`, and an unreadable
  or inconsistent volumes.json are refused. set.json, volumes.json and each
  replica's seeds.json record the options, timestep, seeds, damping times,
  volumes, box and provenance. The commands' `--help` is a user's guide: the
  two passes, the histories (a jump is a jump of the thermostat's target),
  the constant-pressure trajectory of a quench and its per-replica box,
  failures and re-running. `polyequil.attractive.history` (`schedule`,
  `Stage`, `time_steps`, `step_temperatures`) and
  `polyequil.attractive.volume` (`mean_volume`, `linear_strain`,
  `half_mean_drift`, `replica_spread`) are in the API reference.
- `polyequil.melts.runset`: reads a finished run set back. `productions`
  lists the finished NVT productions of a set (one per replica, at one of the
  set's temperatures) with the model, temperature, timestep and thermostat
  damping time each was run with, `temperatures` the temperatures of its
  thermal history, and `forcefield_variables` the LAMMPS variables its
  `forcefield.in` needs. A replica whose `seeds.json` names no model is a
  Kremer-Grest one (T = 1, timestep 0.01, damping time 2), which covers the
  sets made before the models shared a driver. The rules the response
  commands share are there once: `kappa` (the set's recorded bending
  stiffness, and when a given one is accepted), `timestep`,
  `output_directory`, `lammps_path` (a path LAMMPS can take unquoted) and
  `unfinished_note`. The reader refuses what it cannot read: a path that is
  not a directory, a directory named `rep<anything but digits>`, two
  replica directories with one number, a `seeds.json` that exists and is not
  a JSON object, a stage whose temperature or timestep is not positive and
  finite, model variables that are not a mapping or that carry a name of
  the command's own (WP7, #31).
- `polyequil._run`: `response_seed` (the Langevin seed of a response run,
  with the stage's index appended to the key for a thermal history),
  `temperature_check` and `temperature_warning` (the runs' mean kinetic
  temperature against the production's, one record and one message for both
  response commands) and `temperature_offset` (WP7, #31).
- `polyequil.isothermal_compressibility.estimate.kappa_T_from_response`:
  kappa_T from the run means (density and pressure) of every parent, age and
  strain, fitted per parent and age and pooled across parents, the
  counterpart of `chi_from_response`. `polyequil-kappa-t` now goes through
  it, and `PooledCompressibility.per_parent` holds the value of each parent
  at each age (WP7, #33).
- `polyequil.observables.density`: the number density of a frame, or with
  `axis` and `n_bins` its profile in equal slabs along one box axis; and
  `polyequil.observables.bond_angle_distribution`: the probability density of
  the topology's bond angles, as the angle between bonds (`angle="bond"`, 0
  for a straight chain) or at the vertex as LAMMPS measures it
  (`angle="vertex"`), binned in cos or in the angle (`variable`), with the
  mean cosine for C_inf. Both conventions are defined in `conventions.py`
  (WP4, #34).
- `polyequil.observables.block_average`: the standard error of the mean of
  one trajectory's time series by a Flyvbjerg-Petersen block scan. The
  plateau is the first level with at least 64 blocks that the next two
  levels do not exceed by more than 1.5 of their error bars, and the error
  is the largest over those three levels; without a plateau it raises,
  unless `allow_unconverged=True`. `block_standard_error` gives the estimate
  for a given number of blocks, and `replica_consistency` tests the block
  errors of independent replicas against the spread of their means (chi2),
  which catches a slow mode one trajectory cannot show. The rules are in
  `conventions.py`, chosen by a sweep over AR(1) and two-time-scale series;
  check T7 is a test (WP5, #36).
- `polyequil._run.finite_or_null`: a statistic that can be infinite is
  written to a strict JSON record as null with a status that keeps its sign
  and reason (`"+inf: ..."`); used by polyequil-chi and polyequil-kappa-t
  (WP7, #43).
- `polyequil.observables.autocorrelation_time`: the integrated
  autocorrelation time tau_int of each component of a diagnostic, from
  samples of M replicas (`TimeResolvedResult.samples` or an (n, M, ...)
  array). The autocovariance is averaged over replicas centred on their
  pooled mean and summed up to Sokal's self-consistent window (c = 5); the
  error is the delete-one-replica jackknife (M - 1 degrees of freedom). A
  window that does not close, a series shorter than 20 (tau_int + 2 s.e.),
  or, below 8 replicas, one in which no replica's block scan finds a plateau
  (D-115) raises unless `allow_unresolved=True`; an oscillating
  autocorrelation (`window_sensitive`) and a time below one sampling
  interval are reported as unresolved. The block scan of `block_average` is
  reported beside it as a cross-check with a `consistent` flag, and a paired
  t of the two halves as a drift check. Conventions `AUTOCORRELATION_TIME`,
  `AUTOCORRELATION_WINDOW`, `AUTOCORRELATION_MIN_LENGTH`,
  `AUTOCORRELATION_LENGTH_MARGIN`, `AUTOCORRELATION_PLATEAU_REPLICAS`
  (WP9, #48).
- `polyequil.power_analysis.estimate`: the power of the paired artifact
  test at z = `DETECTION_Z` from the noncentral t with M - 1 degrees of
  freedom (`critical_value`, `detection_power`), the smallest detectable
  effect, and the replicas or window an effect needs
  (`detectable_effect`, `required_replicas`, `required_window`; default
  power `DETECTION_POWER` = 0.5), with the window variance and the paired
  s.d. of two branches of one parent frame for an exponentially correlated
  diagnostic (`window_variance`, `paired_window_sd`; a lower bound on the
  paired s.d. for a multi-mode diagnostic in a window shorter than tau_int,
  where the measured control s.d. must be used). Conventions
  `POWER_ANALYSIS`, `WINDOW_VARIANCE`, `DETECTION_POWER`. Not yet built: the
  replica-means estimate of tau_int (n Var(means) / sigma^2) and a
  model-free window variance from the block curve; `indices` still computes
  the t critical value itself instead of calling `critical_value`
  (WP9, #48).
- `polyequil-power-analyse` (`polyequil.power_analysis.analysis`: `analyse`,
  `diagnostic_power`, `production_grid`, `check_options`, `main`,
  `print_report`): reads the dense continuations of
  `polyequil-power-analysis` and writes `power.json` (strict JSON, schema 1,
  with the SHA-256 of the manifest read) beside their manifest. Per
  diagnostic (S(k_min), S0 with `--k-fit`, the centred S_Q(0), q_aa, the
  MSID at each separation, R_g^2, the pressure of the logs): tau_int with
  its status, the single-frame s.d. across replicas, and, only from a
  `resolved` tau_int, the Ornstein-Uhlenbeck sigma_d per `--window` summed
  over the frames the WP8 test averages (D-170), the detectable effect per
  `--replicas` M and, for an `--effect`, the parents and the window that
  detect it, labelled approximate (`model_accuracy`, D-171); the centred
  S_Q(0) carries sqrt((M - 1) / (M - 2)) at each M (D-173). `below_spacing`
  gives a bracket of sigma_d, `window_sensitive` an upper bound on tau_int;
  any other status writes null, never an extrapolation. `--detection` takes
  the measured sigma_d of a WP8 control (zero1 - zero0) of the same model,
  temperature, N and options (D-172), which is then preferred; a malformed
  file is refused (D-166, D-167). Options go to `power_options.json`
  before any work, with the output directory locked; a rerun of
  `polyequil-power-analysis` removes `power.json` (D-168). The manifest's
  sizes are checked against the files before use (D-174). Conventions
  `POWER_ANALYSIS_SPREAD`, `POWER_ANALYSIS_MEASURED`,
  `POWER_ANALYSIS_WINDOW`; `WINDOW_VARIANCE` now states the frame sums and
  that the model is approximate for several modes. `estimate` gains
  `frame_window_variance`, `frame_paired_sd`, `ou_time` and
  `required_window(..., spacing=)`; `polyequil._run` gains `check_finite`
  and `non_finite`. Chain-scale tau_int (R_g^2, MSID at N - 1) from the
  parents' productions is not built (D-165); worker processes outlive a
  SIGTERM of `--jobs` (D-169, open) (WP9, #51).

- `polyequil-power-analyse --parents-from DIR --parent-window T_EQ T1`
  (`analyse(..., parents_from=, parent_window=)`) and
  `polyequil.power_analysis.parents` (`open_parents`,
  `parent_window_times`, `check_parent_window`, `Parents`): R_g^2, the
  MSID at N - 1, q_aa and the centred S_Q(0) whose tau_int the 500 tau
  continuation does not resolve take tau_int, sigma and the model from the
  parent productions of the set over [t_eq, t1]; a resolved tau_int of the
  continuation is kept (D-250). Each parent's production is matched by
  root_seed, the SHA-256 of its final.restart, its timestep and its
  chains; its text dump is converted into a temporary directory under
  $TMPDIR, never into the set, and removed on SIGTERM too (D-252); the
  window's frames must be uniformly spaced (the slow part of the two-rate
  grid; a mixed window is refused, naming where the uniform part starts);
  t_eq is never assumed. A parents' model is computed only for windows
  from one parents' spacing on (D-250). power.json is schema 2: `parents`
  (window, grid, dumps, restart SHA-256s), each diagnostic's `tau_source`
  with the other source under `dense` or `parents`, `model.window_status`
  and `window_reason`, and `drift_warning_z`. A drift of |drift_z| >= 2
  (`conventions.POWER_ANALYSIS_DRIFT_Z`) is now warned of (D-251).
  `check_parent_window` refuses bytes and reads an array, and
  `print_report` reads an older power.json (D-253).
  `conventions.POWER_ANALYSIS_PARENTS`, `melts.runset.DUMP`,
  `_run.file_sha256`. D-165 is partially fixed: on the current 20000 tau
  N = 50 sets the parents' R_g^2 and MSID are still too short to resolve.
  D-254 (the jackknife error of `autocorrelation_time` undercovers) is
  logged, open (WP9, #60).

### Changed

- Docs sync after #75: `docs/design.md` §6 lists the 15 merged pull requests
  its status table lacked and adds WP14 (threads, #68) and WP15 (science
  tests, #71) to both tables; §5 describes the command `polyequil`, logging,
  the run stop, the CD and `nox` tooling, the four exported types missing
  from §5.2, and where a device backend may run; §7.1 lists the exact-system
  tests, and T9 goes to B_4 there and in `docs/dev/testing.md`; §2 states
  lambda* as the code computes it; pressure is described as read from the
  thermo log; §8 and §9 gain the risks and departures found since they were
  written (WP0, #77).
- `polyequil._validation` holds the package's argument checks: `is_int` and
  `is_real` (a bool is neither; `numpy=` keeps each caller's rule on NumPy
  scalars), `check_int`, `positive_real`, `real_array`, and `check_threads`
  and `check_bin_count`, moved from `polyequil.observables._validation`,
  which is removed. Nine copies are deleted (`_real` three times and
  `indices._numeric`, one `_positive`, `_replicas`, `_replica_count`,
  `_is_real`, `_is_number`), and about 70 inline int-not-bool and
  real-not-bool checks in 35 modules call the helpers instead; every error
  type and message is unchanged outside the fixes below (WP0, #76).
- Tests on exactly solvable systems (WP15, Stage 2 science review): S(k),
  g(r) and the small-k fit of Gaussian clusters, an Einstein crystal and
  ideal Gaussian chains (the Debye sum); hard spheres by Monte Carlo against
  Percus-Yevick and Carnahan-Starling, so the density index is checked on an
  interacting fluid without LAMMPS; exact Rouse trajectories through `msd`
  and `end_to_end_autocorrelation`; rotors in a cubic crystal field for the
  2/5, 3/5 weights of chi; freely rotating chains for S_Q(0) with correlated
  segments and the 1/M law of `fit_chain_length`; the noise model of the
  shells and of S_Q(0); test levels under few-mode noise. The Jensen bias of
  the pooled kappa_T is documented in `kappa_T_from_response`, and
  `docs/design.md` section 7.4 lists the known limitations the review left
  open (WP15, #71).
- The sdist ships only `src/polyequil`, `tests`, `docs`, `examples`,
  `README.md`, `CHANGELOG.md`, `LICENSE` and `pyproject.toml`: 1.2 MB instead
  of 20.7 MB, without `trajectories/ex`, `uv.lock`, `DEFECTS.md` or the agent
  and CI files. The wheel is unchanged. From an unpacked sdist the tests
  find the reference set through `POLYEQUIL_REFERENCE` (or the cache) and
  skip with that reason without it; in a checkout they still require
  `trajectories/ex`. The README quick start, `docs/index.md` and
  `examples/check_equilibration.py` load the set with `polyequil.reference`
  instead of a relative `trajectories/ex` (WP11, #63).
- `kappa_T.json` is schema 3 (keys added only); `estimate.run_average` takes
  `until=`, the exclusive end of its window, and `driver.analyse` takes
  `glassy_window=` (WP7, #59).
- `window_mean` (and so every window evaluation) returns in `auxiliary` only
  the entries equal in every frame of the window, plus the new key
  `frame_dependent`, the sorted names of the entries it dropped; it used to
  return the first frame's auxiliary as the window's (D-010, see Fixed)
  (WP4, #61).
- `pair_correlation` counts pairs over a periodic cell list compiled with
  numba, so its cost follows the pairs within `r_max` instead of all
  N(N - 1)/2 (at 20 000 beads and `r_max = 3`, see the PR for timings), and
  it uses `threads` (a `prange` loop, at most `NUMBA_NUM_THREADS`, counts
  identical for every value). `polyequil.observables.pair.PAIR_BLOCK` is
  removed (WP14, #68).
- The API reference documents `polyequil.isothermal_compressibility` and
  `polyequil.orientational_susceptibility` (estimate, driver and field
  modules): `kappa_T_from_response` and `chi_from_response` were not on the
  docs site because `docs/api.md` lists modules by hand (WP11).
- `conventions.ARTIFACT_CONTROL` and `docs/design.md` section 4: every WP8
  branch has its own seeds, so the two lambda = 0 branches are independent
  from the branch point (zero0 the paired reference, zero1 the control), and
  t = 0, the end of the relaxation, is dumped and excluded from scoring; it
  is no longer where the two controls are identical (WP8, #41).
- README rewritten for users: what the package diagnoses, install (uv or pip), a
  doctested quick start, examples, own trajectories, a section on running
  simulations with LAMMPS (the five commands and `build_melt --dry-run`),
  testing/CI, contributing, team and license. The density-index snippet
  takes kappa_T from `polyequil-kappa-t`'s `kappa_T.json` instead of a
  placeholder value (WP11).
- The melt-building code is one package, `polyequil.melts`, in place of
  `polyequil.kg`, `polyequil.attractive`, `polyequil.grest` and
  `polyequil.hsu_kremer`: `cell/` (`build_melt`, `prepack`, `affine`,
  `make_protocol`), `protocols/` and `stages/` (the LAMMPS files), and
  `models/grest` and `models/hsu_kremer`. The helpers that the melt drivers
  and the response protocols share (`MAX_SEED`, `default_jobs`,
  `lammps_info`, `read_json`, `write_json`) are in `polyequil._run`. The old
  import paths are gone; the commands `polyequil-kg`, `polyequil-grest` and
  `polyequil-hsu-kremer`, their options, the run sets they write and the
  physics are unchanged. In the records, the file hashes of `seeds.json`
  differ and one is added (`_run.py`, the shared helpers), and two texts of
  the Hsu-Kremer model name the package differently (the header comment of
  its pair table and one entry of `our_choices`).
  Older entries below name the modules as they were (WP7, #28).
- One driver, `polyequil.melts.driver.main(model)`, runs every model:
  Kremer-Grest is the model `polyequil.melts.models.kg` (no switch-on, no
  thermal history; `Model` gains `switch_on` and `set_prefix`), and
  `polyequil-kg` is that driver with it, as `polyequil-grest` and
  `polyequil-hsu-kremer` are with theirs; as a module it is
  `python -m polyequil.melts.models.kg` (it was `polyequil.kg.driver`). Run
  sets keep their names and layout and the trajectories are unchanged byte
  for byte. What changes for a user (WP7, #29):
  - The Kremer-Grest force field is written once, in
    `models/kg/forcefield.in`. Five protocols, `handover.in` and a continued
    production include it; `auhl2003.in` reaches it through `handover.in`.
  - A LAMMPS file run by hand takes other variables. In place of `-var kg`,
    a protocol needs `-var wca` (the directory `models/kg`), `-var nextfile`
    (the file it ends with: `stages/production.in`, or `stages/switch_on.in`,
    the former `stages/production.in` of the attractive models) and, for
    `gamers.in`, `svaneborg2016.in` and `auhl2003.in`, `-var protocols` (the
    directory `protocols/`, for `handover.in`). The Kremer-Grest production
    is `stages/production.in`; `stages/resume.in` continues it with
    `-var nextfile` and `-var wca`.
  - A continued `polyequil-kg` production writes the reading of the restart
    file and the force field into `log.production.lammps`;
    `log.resume.lammps` is still made, and holds only the few lines that
    lead there.
  - `polyequil-kg` goes back through every older checkpoint when one cannot
    be continued, and runs the protocol again if none can (D-036).
  - Values of `--kappa` given twice make one set, 0 and -0.0 included; they
    were queued twice, and the second was skipped as locked.
  - `seeds.json`: the provenance names every file by its path from
    `polyequil/melts/` (`../_run.py` for the shared helpers) and records the
    model. A replica continued with other files keeps its first provenance
    and lists the new one under `later_provenance`, for `polyequil-kg` too,
    which replaced the record before; its entry says "continued production"
    or "protocol and production". Because the names changed, every replica
    made before, of any model, gains one such entry when it is next run.
  - `polyequil-kg --help` starts with the model and its citation, says
    "the driver" and `protocols/<protocol>.in` where it said "this module"
    and "in this directory", describes `later_provenance`, no longer ends
    with the author and date, and names the command `polyequil-kg` in its
    usage line however it is run.
- `polyequil-kappa-t` measures sets of `polyequil-grest` and
  `polyequil-hsu-kremer` as well as Kremer-Grest ones: `response.in` includes
  the `forcefield.in` of the set's model and runs at the temperature,
  timestep and thermostat damping time the set records, read through
  `polyequil.melts.runset`. `--temperature` names which temperature of a set
  with several (a stepwise history) is measured; without it such a set is
  refused with the list. Output goes to `<set>/kappa_T/T<temperature>/` for
  those models and stays `<set>/kappa_T/` for Kremer-Grest. For a set with a
  thermal history an age is the time since the start of the production at
  that temperature, not since the preparation (`ages_since` in the JSON
  file). The relaxed and glassy responses below the glass transition are not
  separated yet, and the defaults of `--strains`, `--discard` and
  `--run-time` are still those of the Kremer-Grest pilot. For Kremer-Grest
  sets the runs are unchanged (the same LAMMPS commands, seeds and thermo
  output for a complete set), but the command and its files are not:
  - `--dt` defaults to the set's timestep (it was 0.01) and another value is
    refused; `--ktheta` must be the `kappa` the set's `seeds.json` records
    and is needed only where none is recorded (any value was accepted, and
    the runs then had another stiffness than their production, D-047); a
    `--ktheta` that is not finite is a usage error.
  - A replica is a parent once its production is finished (`final.restart`;
    it was: `initial.data` and `traj.lammpstrj` exist). A set whose finished
    replica lacks one of those two files is refused; the replica was skipped
    before. Replicas that are not finished are named in a "not measured"
    line (D-051).
  - A set is refused if it holds a directory named `rep...` that is not
    `rep<digits>` (such a directory was counted as one more parent), if a
    `seeds.json` cannot be read, or if the path of its data file or dump
    contains white space, which fails inside LAMMPS (D-049).
  - `kappa_T.json` gains `model`, `temperature`, `ages_since`,
    `temperature_check` (mean, min and max of the runs' kinetic
    temperatures, the production's, their relative offset, the tolerance of
    2 %, `conventions.RESPONSE_TEMPERATURE_TOLERANCE`, and whether it is
    met) and `temperature_offset` in every entry of `checks`; its
    `quantity` and `seed_scheme` strings are reworded (the temperature; the
    stage's index in the seed key of a thermal history). The numbers that
    were there are the same; the file is not identical.
  - A line starting with `WARNING` is printed if the mean kinetic
    temperature is off by more than the tolerance; no number is changed.
  - `response.in`, for those who run it by hand: the variable `parent` is
    replaced by `datafile` (the replica's `initial.data`) and `dumpfile`
    (the production's `traj.lammpstrj`), and `model` (the folder of the
    model's `forcefield.in`), `temp` and `tdamp` are required.
  - Python names: `driver.PRODUCTION_DT` is removed (the timestep is the
    set's, `polyequil.melts.runset`); `langevin_seed` takes the replica
    number and an optional `stage`; `driver.AGES_SINCE` and
    `driver.RECORDED_STATE` are added.
  (WP7, #31).
- `polyequil-chi` measures sets of `polyequil-grest` and
  `polyequil-hsu-kremer` as well as Kremer-Grest ones: `response.in` includes
  the `forcefield.in` of the set's model and continues each finished
  production at the temperature, timestep and thermostat damping time the
  set records (`polyequil.melts.runset`). `--temperature` names which
  temperature of a set with several is measured; without it such a set is
  not measured and its temperatures are listed. The default strengths are
  `(0.05, 0.1, 0.2) x T` in epsilon, and the cap on `--strengths` is on
  `h / T` (`conventions.CHI_DEFAULT_FIELD_OVER_T`, `CHI_MAX_FIELD_OVER_T`);
  a strength is kept to 12 significant digits
  (`conventions.CHI_STRENGTH_DIGITS`, `driver.round_strength`). Output goes
  to `<set>/chi/T<temperature>/` for those models and stays `<set>/chi/` for
  Kremer-Grest. The default `--discard` is still that of Kremer-Grest chains
  of N = 50 at T = 1. For Kremer-Grest sets the runs are unchanged (the same
  LAMMPS commands, seeds and thermo output), but the command and its files
  are not:
  - `--dt` defaults to the set's timestep and another value is refused;
    `--ktheta` must be the `kappa` the set's `seeds.json` records and is
    needed only where none is recorded (any value was accepted, D-047); a
    `--ktheta` that is not finite is a usage error.
  - A `--strengths` beyond the cap is refused per set, with exit status 1
    and no usage text (it was a usage error, status 2, before any set was
    read), because the cap now depends on the set's temperature.
  - A set is refused if a `seeds.json` cannot be read or if the path of a
    `final.restart` contains white space, which fails inside LAMMPS (D-049);
    a directory named `rep...` that is not `rep<digits>` is refused by the
    reader whether or not it holds a `final.restart` (it was refused only
    if it did). Replicas that are not finished are named in
    a "not measured" line (D-051).
  - `options.json` and `chi.json` options gain `model` and `temperature`
    (an output made before is read as Kremer-Grest at 1.0); the timestep is
    `dt`, as before. `chi.json` `temperature` gains `production`, `offset`,
    `tolerance` and `within_tolerance` (the same record as
    `temperature_check` of `kappa_T.json`), and `conventions` gains
    `strengths`; the `conventions` strings `field`, `chi` and `seed_scheme`
    are reworded (the production's temperature; the stage's index in the
    seed key of a thermal history). The numbers that were there are the
    same; the files are not identical.
  - A line starting with `WARNING` is printed if the mean kinetic
    temperature is off by more than 2 %; no number is changed.
  - `response.in`, for those who run it by hand: the variable `parent` is
    replaced by `restart` (the production's `final.restart`), and `model`
    (the folder of the model's `forcefield.in`), `temp` and `tdamp` are
    required.
  - Python names removed from `driver`: `DEFAULT_STRENGTHS` (now
    `default_strengths(temperature)`), `MAX_STRENGTH` (now
    `conventions.CHI_MAX_FIELD_OVER_T` times the temperature),
    `PRODUCTION_DT` (the set's timestep) and `replica_number` (the number
    is `polyequil.melts.runset.Production.number`); `langevin_seed` takes
    an optional `stage`; `round_strength` is added.
  (WP7, #32).
- The melt driver takes the names it shares with the reader of a set from
  `polyequil.melts.runset` (`MODELS`, `KG`, `TABLES`, `TDAMP`, the model's
  recorded variables), and the provenance of a replica of a model with a
  switch-on hashes `runset.py` too (WP7, #31).
- `chi.json` and `kappa_T.json` are strict JSON and record `"schema": 2`. An
  infinite `isotropy_z` (chi) or entry of `per_age.t_against_last_age`
  (kappa_T) is written as null, with `isotropy_z_status` or the list
  `per_age.t_against_last_age_status` beside it (`"+inf: ..."`, `"-inf:
  ..."`; null for a finite value); every other key, including `pooled`, is
  unchanged. A null value is never agreement (a null `isotropy_z` is the
  largest disagreement of the two directions): read its status. A file of
  before (no `schema`) may hold the token Infinity.
  polyequil-kappa-t records its options in `OUT/options.json` before the
  first run, as polyequil-chi does; an output directory made before that is
  re-run with the options of its `kappa_T.json`. Both commands lock their
  output directory (`OUT/.lock`); polyequil-kappa-t reports a set whose
  directory is in use on stderr, goes on to the next set and exits 1, while
  a refusal of its options (and of the set) still exits 2 and stops, as
  before. Both remove the `chi.json` or `kappa_T.json` of before when they
  take a set up. polyequil-kappa-t prints failed runs on stderr.
  `polyequil.isothermal_compressibility.driver.main` takes `argv` like the
  other commands (WP7, #43).
- Docs sync: `docs/design.md` has a table of what each work package has
  built on `main`, with its pull requests, and what is not built; the API
  reference documents `polyequil.artifact_response` and its driver
  (`polyequil-artifacts --help`); `docs/dev/style.md` §6 lists the
  dependencies, groups, coverage and docs job as they are, and §7 states
  the console-script contract (`main(argv)`; `--help` exits 0, a usage
  error 2), which a test checks for every command (D-126) (WP11, #50).

### Fixed

- D-365–D-369: the argument checks refuse complex NumPy scalars (which
  `np.number` admitted, dropping the imaginary part), treat an int beyond
  the float range as not finite rather than raising a bare OverflowError,
  refuse booleans, strings and ragged lists in `compare_with_response`,
  `paired_detection`, `max_abs_t` and `sign_flip_critical` with
  ValidationError, refuse an axis of 1.0, and require an int
  `TimeResolvedResult.replica_count` (WP0, #76).
- D-370 (one of twelve sites), D-373: `ReferenceSet` refuses a positive
  field beyond the float range with ValidationError, and `ScalingExponent`
  refuses `degrees_of_freedom=1.0` (WP0, #76).
- D-370, D-371, D-372, D-374, D-376: the other eleven positive or finite
  checks (level names and seed keys, `align_stretch`, a branch's amplitude,
  the kappa_T temperature, run-set numbers, MSD lags, g(r)'s `r_max`,
  `k_max`, `round_strength`, study cells, the expected scaling exponent)
  and `cap_per_step` raise ValidationError on an int beyond the float range
  instead of a bare OverflowError or TypeError, and `max_bond` takes it as
  infinite; an int beyond int64 but within the float range is a finite
  number; `np.timedelta64` is no longer a count or a real number; and
  `max_bond`, `retained_amplitude`, `cap_per_step`, `long_bonds`, the power
  analysis' power and the manifest's first frame time and timestep refuse
  `True` (WP0, #78).
- D-346, D-347, D-362, D-363, D-364: the melt commands (`polyequil-kg`,
  `polyequil-grest`, `polyequil-hsu-kremer`) share the stop of the commands
  that run LAMMPS (`polyequil._run`: `start_run`, `wait_run`, `stop_runs`,
  `map_runs`, `stop_on_sigterm` with the handler to install). Each child
  process starts in a session of its own and a stop signal reaches its whole
  process group, so the LAMMPS of a `--lammps` wrapper that does not `exec`
  stops with the command; a child still alive 10 s after the signal is
  killed (SIGKILL), also when the signal comes after a replica raised
  (D-364); the main thread waits with bounded waits, so the signal is
  handled within 0.1 s whichever thread the kernel gives it to. The handler
  still returns, so the replicas wind down and the `.lock` files are
  removed, and it no longer takes the lock their removal holds, which could
  deadlock the command on a signal during that removal. Behaviour changes:
  SIGHUP and SIGQUIT now stop the melt commands too (exit 129 and 131); as
  the children are in sessions of their own, Ctrl-Z no longer suspends them
  and SIGKILL of the command leaves them running; and a stop signal ignored
  when the command starts stays ignored, as in the other commands: a melt
  started with `&` from a script ignores SIGINT and SIGQUIT, so send it
  SIGTERM (D-346). An Exception raised by a signal handler while a pooled
  evaluation waits propagates unchanged, no longer reported as
  "task i failed", and so does an Exception other than `BrokenProcessPool`
  from the pool's `submit()` (D-347). A stop handler's message to stderr no
  longer raises out of the handler in place of the stop, when the signal
  comes inside the main thread's own write to stderr (RuntimeError, D-362)
  or stderr is dead, as after a hangup (OSError, ValueError, D-363); the
  message is dropped then (WP4, #75).
- D-240, D-241, D-106, D-107, D-125: the four commands that run LAMMPS for a
  set (`polyequil-chi`, `polyequil-kappa-t`, `polyequil-power-analysis`,
  `polyequil-artifacts`) judge a run by one rule (`polyequil._run.finished_run`):
  the log ends with LAMMPS's closing line, the last files are written, and
  exit status 0 is recorded (in each run's new `status.json` for chi and
  kappa-t, in `seeds.json` for the other two; null while LAMMPS runs, so a
  run whose end was not seen is redone). Chi and kappa-t no longer analyse
  a run that LAMMPS reported as failed, and artifacts no longer take one as
  finished on the next invocation; kappa-t no longer stops on a log that is not UTF-8.
  A relative `--lammps ./lmp` is made absolute in every command, and
  kappa-t refuses a LAMMPS that is not found before writing anything. On
  SIGTERM (SLURM's warning before a time limit) each command terminates the
  LAMMPS runs it started and exits with 143. `tests.conftest.make_set` makes
  a Kremer-Grest set (D-105). Review fixes: a `status.json` that cannot be
  read is not finished (D-243); `--lammps` keeps a symlinked program's own
  path (D-244), makes `mpirun -np 4 ./lmp` absolute and refuses an
  unbalanced quote (D-246); a wrapper must `exec` LAMMPS for SIGTERM to
  reach it (D-245, open) (WP4, #70).
- D-245, D-345, D-348, D-349, D-361: the four commands that run LAMMPS for
  a set start each run in a process group of its own and pass SIGTERM, SIGINT, SIGHUP
  and SIGQUIT to the whole group, so a `--lammps` wrapper that does not
  `exec` stops with the command (`mpirun` passes the signal on to its
  ranks); the handler starts no thread (D-349); a group still alive 10 s
  later is killed, and the command exits (128 + the signal) only once every
  group is gone. A signal ignored before (SIGHUP under `nohup`) stays
  ignored. A stop signal the kernel gives to a thread other than the main
  one (macOS may) is handled within 0.1 s, in pooled evaluations
  (`execution.execute`, D-345: the flaky pooled-SIGINT test on macOS) and in
  the commands' threads (`polyequil._run.map_runs`, D-348), instead of after
  the running task or LAMMPS run. Logged open: the melt driver's own stop
  (D-346) and a signal handler's exception reported as a task's failure
  (D-347). The handler no longer starts a thread, which could hang the
  command on Python 3.11 and 3.12 (D-349). Pool workers die of SIGTERM
  again even with an inherited Python handler (coverage's in CI), whose
  idle worker hung a broken pool's join on macOS; pytest dumps every
  thread's traceback for a test still running after 300 s
  (`faulthandler_timeout`) (D-361) (WP4, #74).
- D-261: `collective_amplitudes` returns the empty (0, c) sum for no modes
  instead of raising NumPy's ValueError (WP6, #67).
- D-331: `reciprocal_shells` counts the modes of a `k_max` in floats, so a
  huge `k_max` (about 1e6 and up) is refused with the documented
  ValidationError instead of overflowing the int64 count and allocating the
  mode grid, which got CI killed (WP11, #69).
- D-169: SIGTERM or SIGINT of a pooled evaluation (`ExecutionPolicy("outer")`,
  e.g. `polyequil-power-analyse --jobs`) ends its worker processes before the
  signal acts as before, and workers exit by themselves when their parent
  dies, so SIGKILL no longer leaves them behind holding the caller's output
  open. A program that handles SIGTERM or SIGINT itself and returns from
  its handler now gets an `EnsembleError` naming the signal, where the run
  used to go on (D-237); guards closed out of order or from another thread
  restore the handlers cleanly (D-239) (WP4, #61).
- D-176: the docstrings of `polyequil.melts.cell` (build_melt, prepack,
  affine, make_protocol), which are also their `--help` texts, are valid
  reStructuredText, and the package and its modules are in the API
  reference; `sphinx-build -W` stays clean (WP4, #61).
- D-008: the GAMERS reference in `docs/design.md` gives pages 441–455 (it
  gave the issue number, 1, as the page) and the DOI, checked against the
  Crossref record (WP4, #61).
- D-004, D-235: `ChainTopology`, `ChainTopology.make_whole`,
  `TrajectoryEnsemble`, `AutocorrelationTime` and `TimeResolvedResult`
  document the errors they raise in a `Raises` section; `make_whole` raises `ValidationError` for a
  non-finite position instead of tripping an assert (WP4, #61).
- D-010: `window_mean` no longer passes off the first frame's auxiliary data
  as the window's: an entry that differs between frames (the pair counts of
  `pair_correlation`) is dropped and named in the new
  `auxiliary["frame_dependent"]`; entries equal in every frame (shell
  counts, msid pair counts) are kept (WP4, #61).
- D-233, D-236: `msd` and `end_to_end_autocorrelation` refuse a lag whose
  tolerance reaches the pairs of another lag, instead of counting a pair of
  one lag at its neighbour (frames 0, 5 and 11 dt apart near t = 1e7), and
  name times rounded more coarsely than the tolerance; each lag must select
  one whole group of pair time differences (`conventions.LAG_SAME_FRACTION`)
  (WP4, #61).
- D-102: the LAMMPS readers (`read_data`, `iter_dump`, `dump_images_source`,
  `read_log`, and `io.atomistic`, which shares them) raise `FormatError`
  naming the file for a position that is not finite, an image flag, atom
  type, bond or angle atom or log step that is not an integer (cast silently
  before: an image flag of 0.5 was read as 0), Atoms rows of a width the
  style does not have, and bytes that are not UTF-8 (WP4, #61).
- D-098, D-234: `chain_statistics` (for chains of three beads or more) and
  `bond_order_tensor` of `polyequil.melts.cell.build_melt` raise
  `ValidationError` naming a zero-length bond, instead of returning a NaN
  bond cosine or order tensor; so do their callers `affine.cell_measurements`
  (which returned NaN) and `artifact_response.amplitude_measure` (now on the
  chain scale too) (WP4, #61).
- D-097: `Box.wrap` no longer returns a coordinate equal to the upper face
  `lo + L` when a point a hair below `lo` rounds onto it; such a coordinate
  is returned one ulp below `lo + L`. A NaN coordinate stays NaN, and the
  docstring no longer claims bit-exact idempotency (D-238) (WP4, #61).
- D-341: `centred_orientational_fluctuation` reported a standard error low by
  sqrt((M - 2) / (M - 1)) (29 % at M = 3, 18 % at M = 4), because its M
  contributions share the slice mean, and a zero error at M = 2. Its
  `standard_deviation` and `standard_error` now carry the factor
  sqrt((M - 1) / (M - 2)) (`conventions.S_Q_CENTRED_ERROR`), and M = 2
  raises `ValidationError`. The paired scoring of the artifact analysis and
  the power analysis already corrected their own errors and still apply the
  factor once (WP15, #71).
- D-342: the two normalizations of the order tensor, `<u u> - I/3`
  (`order_tensor`) and the Saupe `<(3 u u - I) / 2>` (`bond_order_tensor`),
  are defined once in `conventions` (`ORDER_TENSOR`, `ORDER_TENSOR_SAUPE`,
  `ORDER_TENSOR_P2_SCALE`); both results are unchanged bit for bit (WP15, #71).
- D-343: the README says that zero indices are necessary, not sufficient,
  for equilibrium, that "zero" means within the error at a given M, and that
  the M = 3 example shows the calls, not a test (WP15, #71).
- D-344: two formulas of design §7.4 held a tab and carriage returns where
  `\to` and `\rm`, `\rangle` were meant; a test now refuses control
  characters other than the newline in `docs/**/*.md` (WP15, #71).
- D-270: `power_analysis.estimate.frame_window_variance` and
  `frame_paired_sd` sum their lagged terms with compensation; the plain
  running sum drifted by 2e-11 relative at 2e6 frames and 7e-10 at 4.6e7
  (WP7, #66).
- `pair_correlation` bins a pair on a bin edge as a brute-force double loop
  does: the squared distance is summed as dx dx + dy dy + dz dz, not by
  `einsum`, whose order differed in the last bit (D-280) (WP14, #68).
- D-281: in `inner` mode and in hybrid workers, numba's OpenMP runtime,
  loaded by the first threaded `pair_correlation` after the native-pool
  limit, came up with every core; numba's pool is now started before the
  limit, so it holds at one thread (WP14, #68).
- D-282: `import polyequil.observables` failed with "cannot cache function"
  where no numba cache directory was writable; the g(r) kernels then compile
  in memory (WP14, #68).
- D-210, D-212: Grest's `pair_energy` and `pair_force`, `make_protocol.wca`
  and `dwca`, and the Hsu-Kremer pair built on them return +inf, not NaN
  or a ZeroDivisionError, for beads closer than about 1e-26 sigma (WP7, #57).
- D-200: `small_k_limit` and `fit_small_k` accept a `k_fit` of a NumPy
  integer or float32 type, which they refused as not positive and finite
  (WP5, #52).
- D-201: `reciprocal_shells` accepts a NumPy integer or float32 `k_max` and
  refuses a bool, which it took as 1 (WP5, #52).
- D-202: `reciprocal_shells` keeps every mode of the shell that `k_max` names
  when `k_max = n 2 pi / L` rounds one ulp low; the axis modes of that shell
  were lost, so the last shell was partial (WP5, #52).
- D-060: the WP8 artifact levels are no longer compared with an unpaired
  score, which counted a response measured once (kappa_T, chi) twice and made
  the test conservative; `paired_detection` scores them by paired per-parent
  differences, where it cancels. `conventions.DETECTION_SCORE` and the note
  of `detection_threshold` say when an unpaired score is valid (WP8, #42).
- The WP8 analysis (`artifact_response.analysis`): the paired error of the
  centred S_Q(0) is corrected by sqrt((M - 1)/(M - 2)) for the shared <q>,
  whose omission made its control fire at 1.8 times nominal at M = 4
  (D-085); two parents, or one diagnostic without spread, no longer abort the
  whole analysis (D-086); manifest paths must lie under `<branch>/<parent>/`
  of the set, which pairs the logs (D-087); a failed analysis leaves no stale
  detection.json (D-088); a trajectory needs its root_seed (D-089); a
  missing or corrupt run file is refused by name and
  polyequil-artifacts-analyse exits 1 on any package error (D-090); refusals
  name the bad value (D-091) (WP8, #42).
- polyequil-artifacts: the analysis options are no longer part of a run
  set's identity, so a set can be re-run to analyse it with other windows
  (D-092); every analysis option the set would refuse (a window without a
  frame, sharing one, holding t = 0 or after the production, a separation or
  segment too long, k_fit below two shells) is refused before any run, with
  the analysis's own t = 0 tolerance (D-093); an analysis failure in an
  observable names the set and exits 1 instead of a traceback (D-094); a
  re-run deletes the detection.json of an earlier analysis with the manifest
  (D-088) (WP8, #42).
- `Estimate` compares by value (NaN equal to NaN) and comes back read-only from
  a pickle (D-061), and refuses booleans, strings and complex numbers with a
  `ValidationError` instead of coercing them or raising a bare error (D-068)
  (WP8, #40).

- D-007: `density_index`, `orientational_index`, and `normalized_msid` raise
  `ValidationError` (not a bare `ValueError`/`TypeError`) for a length or
  temperature that is not a real number (WP4, #13).
- D-009: `msid` labels its values in the frame's units (`angstrom^2` for `real`
  frames), not always `sigma^2` (WP4, #16).
- D-012: `polyequil.kg.prepack` records the structure factor of a cell that
  is not cubic in groups of one |q|, split into wavevectors along and across
  z (`q_axial`, `q_transverse`, `n_modes`), and prints the longest wavelength
  across z; the record of a cubic cell is unchanged (WP7, #20).
- D-014: `prepack --method gamers_style` uses probes a sixth of the shortest
  box edge wide, not half of it, for chains longer than the box is wide
  (`build_melt --alignment`); probes of half the width left the density
  fluctuations across the box in place (WP7, #21).
- D-021: `production.in` cuts a `fastuntil` beyond `nprod` back to `nprod`;
  by hand, a production shorter than the default 10000 dense steps stopped
  with "Invalid math function" (WP7, #29).
- D-030: `polyequil-kg` stopping on a signal no longer records a resume, cuts
  the trajectory and prints "resuming" for replicas whose continuation never
  starts (WP7, #29).
- D-035: a command stopping on a signal no longer adds its files to the
  provenance of replicas for which LAMMPS was never started (WP7, #29).
- D-036: `polyequil-kg` no longer reports a production FAILED once two
  checkpoints cannot be continued; see "Changed" (WP7, #29).
- D-037: `polyequil-kg` ends with exit status 1, and says which replica on
  stderr, when it skipped a replica held by another invocation (a `.lock`
  file); it ended with 0, as if the set were complete. `polyequil-grest` and
  `polyequil-hsu-kremer` already did (WP7, #30).
- D-038: `polyequil-kappa-t` derives a run's Langevin seed from the parent's
  replica number (and, for a thermal history, the stage's index), not from
  its place among the replicas that happen to be finished; a complete set
  keeps the seeds it had (WP7, #31).
- D-050, D-052: `polyequil-kappa-t` names a `kappa_T.json` it cannot read
  instead of ending with a traceback, and reads one made before the model
  and temperature were recorded as a Kremer-Grest file at T = 1, so that it
  is refused for a set of another model reached with `--out` (WP7, #31).
- D-011, D-024: the pair-correlation tests compare pair counts through a
  bracket at each bin edge (exact wherever no pair lies within 1e-12 of an
  edge), so a bond of 0.97 on an edge at r_max = 0.97 no longer fails them
  at random and then persistently from the local Hypothesis database;
  `pair_correlation` is unchanged (WP4, #44).
- D-055: `melts.volume.linear_strain` has the sign of the volume change to
  the last bit on every platform, and exactly 0.0 for equal volumes; a ratio
  that overflows, or is so small that the strain rounds to -1, raises
  ValidationError instead of returning inf or -1.0 (D-095) (WP7, #44).
- D-067, D-096: the test helpers `frame_from_unwrapped` and
  `point_configuration` store positions in [lo, hi), as D-065 does for the
  artifact operators (WP4, #44).
- D-069: `SeparableAxes`, `PointSet`, `ObservableResult` and
  `TimeResolvedResult` compare by value (every field exactly, NaN matching
  NaN) and are not hashable; `==` raised or compared identity (WP3, #44).
- D-071: `melts.cell.build_melt.chain_statistics` (and `cell_measurements`)
  raise ValidationError naming `<R^2> = 0` for chains that all close on
  themselves, not a bare ZeroDivisionError (WP7, #44).
- D-072, D-099: `io.lammps.iter_dump` raises FormatError naming the frame
  when a timestep, atom count, box bound or atom row is not numeric, and
  `read_data` names the section of a row that is not numeric; both raised a
  bare ValueError. The all-atom readers of `io.atomistic` share these
  parsers and gain the same errors (WP7, #44).
- D-100, D-101: `iter_dump` raises FormatError naming the frame for box
  bounds that are not finite or have hi <= lo, a missing `id` column, or
  column names that do not match the rows; `read_data` (and the all-atom
  reader) for a missing or malformed `xlo xhi` line. They raised
  ValidationError without the file, KeyError, ValueError or IndexError
  (WP7, #44).
- D-084: `chi.json` and `kappa_T.json` no longer write the token Infinity, which
  strict JSON readers refuse, for a statistic with zero error; see "Changed"
  (WP7, #43).
- D-039: `polyequil-kappa-t` records its options before the first run, so the
  runs an interrupted invocation left are no longer reused and recorded under
  another `--root-seed`, `--discard` or `--run-time` (WP7, #43).
- D-040: `polyequil-chi` and `polyequil-kappa-t` refuse a second invocation on
  an output directory in use, which used to start every run twice (WP7, #43).
- D-145: `polyequil-kappa-t` reports an analysis that refuses a set's logs (a
  modulus that is not positive, an unreadable log) on stderr naming the set,
  goes on to the next set and exits 1, instead of ending with a traceback
  (WP7, #43).
- D-146: `polyequil-kappa-t` reports a log without a column the fit reads,
  and a two-point bulk modulus of 0, naming the set, instead of ending with
  a KeyError or ZeroDivisionError traceback (WP7, #43).
- D-147: a set whose `polyequil-kappa-t` output directory is in use no
  longer stops the command before the sets after it (WP7, #43).
- D-148: `polyequil-kappa-t` refuses an output directory holding runs that
  neither `options.json` nor `kappa_T.json` describes, instead of recording
  the present options as theirs (WP7, #43).
- D-149: a re-run of `polyequil-chi` or `polyequil-kappa-t` that fails no
  longer leaves the `chi.json` or `kappa_T.json` of before (WP7, #43).
- D-150: `polyequil-chi` reports any package error or OSError of a set,
  naming it, and goes on, instead of ending with a traceback (WP7, #43).
- D-175: the module docstring of `polyequil.artifact_response.driver` is
  valid reStructuredText (one command per usage line), so the Sphinx build
  passes with the module in the API reference (WP11, #50).
- D-177: the same for `polyequil.orientational_susceptibility.driver`
  (`polyequil-chi`), so its module can join the API reference (WP11, #50).

## [0.1.0] - 2026-11-25

First tagged version: the data layer, the structure-factor diagnostics and the
equilibrium indices, with documentation and CI.

### Added

- Trajectory storage and loading (WP0–WP3, #1): orthorhombic `Box`,
  `ChainTopology` and `ChainConfiguration`, an HDF5 store (schema
  `polyequil-1`) with a streaming writer, LAMMPS data/dump/log readers and
  `convert_lammps`, a lazy `Trajectory` with `FrameRef` and `TrajectoryWindow`.
- `TrajectoryEnsemble`, which reduces each time slice across independent
  replicas only, with serial and process-pool execution that give bit-identical
  results (#1).
- `radius_of_gyration`, the first observable (#1).
- Density and orientational structure factors, the small-k extrapolation of
  S(k→0), `window_mean`, and the density and orientational equilibrium indices
  with first-order error propagation (WP5 core, #2).
- Sphinx documentation site with an API reference generated from the
  docstrings, built in CI with warnings as errors (WP11, #3).
- Coverage report in CI (fails below 85% branch coverage); README examples run
  as doctests (#4).
- Runnable `Examples` sections in 19 public docstrings, executed as doctests in
  the default suite and in CI, and a test that fails if a public docstring with
  `Parameters`/`Returns`/`Raises` sections has no example (WP11, #6).
- Pull request and issue templates, and this changelog.

### Changed

- Stricter pytest configuration: `-ra`, `--strict-config`, `--strict-markers`,
  `xfail_strict` and warnings as errors (#4).
- Docstring standard: multi-section docstrings need an `Examples` section, and
  `Raises` lists every error a caller can trigger, including errors from
  callees (#6).

### Fixed

- D-001: serial execution now caps native BLAS threads, so serial and parallel
  results agree bit for bit (#2).
- D-002: a property test drew subnormal relative errors and failed spuriously
  (#4).
- D-003: the WP5 observables' docstrings now list every error they raise (#6).

[Unreleased]: https://github.com/sdawley1/polyequil/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/sdawley1/polyequil/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/sdawley1/polyequil/releases/tag/v0.1.0
