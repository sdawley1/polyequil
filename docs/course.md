# Course map

`polyequil` was written as the project of APC 524,
[Software Engineering for Scientific Computing](https://se-for-sci.github.io/)
(Princeton). This page maps each week of the course to where the package
uses that week's material: the feature, the files, a command to try it, and
the tests that check it. Where a week is covered only in part, the section
says so.

`tests/test_docs_course_map.py` checks that every path and `polyequil` name
cited here exists, so the page cannot go stale silently.

| Week | Topic | Status |
|---|---|---|
| 0 | Introduction and good practice | covered |
| 1 | Version control | covered; releases v0.1.0 and v0.2.0 |
| 2 | Agentic AI | covered |
| 3 | Testing, logging and debugging | covered |
| 4 | Packaging and quality control | covered |
| 5 | CI, CD and documentation | covered; nothing is published to an index |
| 6 | Compiled languages | covered; no Rust |
| 7 | Parallel computing | covered; no MPI inside the analysis |
| 8 | GPU programming | partial: not yet run on a GPU |
| 9 | Mixing languages | covered (ctypes) |
| 10 | Object-oriented design | covered |
| 11 | Design patterns and functional programming | covered |
| 12 | Static typing | covered |
| Bonus | WebAssembly | not attempted |

## Week 0: Introduction and good practice

**Topics:** environment setup with uv, decorators and context managers,
`lru_cache`, PEP 8, DRY, guard clauses, no global state, vectorisation.

**In polyequil:** the project is managed by uv with a committed lock file.
The coding rules (naming, the NASA power-of-10 rules, no global state, at
most 60 lines per function) are written down and enforced in review. Public
functions validate their inputs with guard clauses and raise
`polyequil.errors.ValidationError`. Trajectory headers are cached with
`functools.lru_cache`, and run directories are managed by context managers.

- Files: `pyproject.toml`, `uv.lock`, `docs/dev/style.md`,
  `src/polyequil/trajectory.py`, `src/polyequil/_run.py`,
  `src/polyequil/errors.py`
- Tests: `tests/test_trajectory.py`, `tests/test_run.py`

```bash
uv sync && uv run pytest -q tests/test_trajectory.py
```

## Week 1: Version control

**Topics:** commits, branches, merges, rebases, tags, remotes, GitHub.

**In polyequil:** one branch per work package (`wp<N>-slug`), merged by pull
request with CI green. Pull requests and issues follow templates, and the
changelog follows Keep a Changelog. The CD workflow (week 5) checks that a
pushed `v*` tag names the version in `pyproject.toml`, and a test checks
that the changelog has a dated section for that version. Releases are
annotated tags with a GitHub release each: `v0.1.0` (#5) and `v0.2.0` (#79).

- Files: `.github/pull_request_template.md`, `.github/ISSUE_TEMPLATE/`,
  `CHANGELOG.md`, `.gitattributes`, `.gitignore`

```bash
git log --oneline --merges | head
git tag -n
```

## Week 2: Agentic AI

**Topics:** an agent harness and `AGENTS.md`, reviewing agent work,
regression tests first, writing tests and features from a plan, disclosure
trailers.

**In polyequil:** `AGENTS.md` holds the binding rules for every coding agent
(`CLAUDE.md` loads it). The design document's work packages were written to
be handed to agents. Every defect found goes into the defect log with a
regression test that was seen to fail first. Commits written by an agent
carry a `Co-Authored-By` trailer; the course suggests `Assisted-by`, and the
project keeps its own convention.

- Files: `AGENTS.md`, `CLAUDE.md`, `DEFECTS.md`, `docs/design.md`

```bash
grep -c "^## D-" DEFECTS.md
```

## Week 3: Testing, logging and debugging

**Topics:** unit, integration, property and regression tests; pytest
fixtures, `parametrize`, `monkeypatch`, markers and strict configuration;
TDD; the `logging` module; pdb.

**In polyequil:** about 1900 test functions, many of them Hypothesis property
tests, each numerical function checked against an analytic or brute-force
reference (T1-T9 in the testing guide). Interacting systems with exact
answers drive the observables end to end: Gaussian clusters and an Einstein
crystal for $S(k)$ and $g(r)$, hard spheres against Percus-Yevick and
Carnahan-Starling, exact Rouse trajectories for the dynamics, and rotors and
freely rotating chains for $S_Q(0) = T\chi$. Every docstring example is a
doctest. pytest runs with `--strict-markers`, `--strict-config`,
`xfail_strict` and warnings as errors; `slow`, `gpu` and `lammps` tests are
opt-in markers.

The library modules that log (`polyequil.ensemble`, `polyequil.reference`,
`polyequil.io.lammps`) each ask for `logging.getLogger(__name__)`, and
importing the package adds only a `NullHandler`. Library code never prints;
only the command modules do, and
`tests/test_logging.py::test_only_command_modules_print` enforces that. The
console commands print their results to stdout and take `-v`/`-vv` for log
records on stderr (`polyequil._run.add_verbose_argument`,
`polyequil._run.configure_logging`). The debugging guide covers
`pytest --pdb`, `breakpoint()`, log capture and Hypothesis repros.

- Files: `docs/dev/testing.md`, `docs/dev/debugging.md`, `tests/conftest.py`,
  `tests/strategies.py`, `src/polyequil/ensemble.py`, `src/polyequil/_run.py`
- Tests: `tests/test_logging.py`, `tests/test_docstrings.py`,
  `tests/test_structure_exact.py`, `tests/test_structure_hard_spheres.py`,
  `tests/test_dynamics_rouse.py`,
  `tests/test_orientational_susceptibility_rotors.py`,
  `tests/test_structure_chain_orientation.py`

```bash
uv run pytest -q tests/test_logging.py
uv run pytest -x --pdb -k msid   # opens the debugger only if a test fails
```

## Week 4: Packaging and quality control

**Topics:** sdist and wheel, extras and dependency groups, editable
installs, pre-commit, ruff, mypy, task runners (nox).

**In polyequil:** a hatchling build with the `src/` layout, extras `plot`
and `atomistic`, dependency groups `dev` and `docs`, console scripts, and a
shipped `py.typed`. The umbrella command `polyequil`
(`src/polyequil/cli.py`, `polyequil.cli.main`) gives a user with
trajectories a `--version`, `info`, `convert` and `diagnose` without
LAMMPS. pre-commit hooks run through prek. ruff and mypy are configured in
`pyproject.toml`. `noxfile.py` mirrors every CI job as a nox session; nox
is run with `uvx`, so it is not a dependency, and a test keeps the sessions
and the CI workflow in step.

- Files: `pyproject.toml`, `.pre-commit-config.yaml`,
  `src/polyequil/py.typed`, `noxfile.py`, `docs/dev/tasks.md`
- Tests: `tests/test_noxfile.py`, `tests/test_cli.py`,
  `tests/test_console_scripts.py`, `tests/test_packaging.py`

```bash
uv build                                # sdist and wheel
uv run polyequil info trajectories/ex/*.h5   # the umbrella command
uvx prek run --all-files                # the pre-commit hooks
uvx nox -s lint mypy-3.13 tests-3.13    # the CI checks, on one Python
```

## Week 5: CI, CD and documentation

**Topics:** GitHub Actions (matrix, concurrency, Dependabot), continuous
delivery (build on release, publish), Sphinx with MyST, autodoc and
napoleon, deployment to GitHub Pages.

**In polyequil:** the CI workflow tests Python 3.11-3.13 on Ubuntu and
3.13 on macOS, runs ruff, mypy, prek and the docs build with warnings as
errors, and deploys these pages from `main`. The CD workflow builds the
sdist and wheel on every pull request and pushed tag, runs `twine check`, compares
the archives with the tracked files and smoke-tests the wheel.
**Partial:** nothing is published to (Test)PyPI yet; the steps to add
trusted publishing are in the workflow's header. Dependabot keeps the
actions up to date.

- Files: `.github/workflows/ci.yml`, `.github/workflows/cd.yml`,
  `.github/dependabot.yml`, `docs/conf.py`, `docs/index.md`
- Tests: `tests/test_packaging.py`, `tests/test_docs_course_map.py`

```bash
uv run --group docs sphinx-build -W docs docs/_build/html
```

## Week 6: Compiled languages

**Topics:** numba (`jit`, `prange`), compilers, shared libraries, CMake,
Rust, debuggers, profiling, cache and vectorisation.

**In polyequil:** the chain pre-packing Monte Carlo is compiled with numba
(`njit`). $g(r)$ runs on a cell list in a numba kernel threaded with
`prange` (`src/polyequil/observables/_pair_kernels.py`); its integer
counts equal a brute-force double loop exactly, for every thread count.
The LAMMPS fix that applies the aligning field is C++17, built as a shared
library by CMake. The benchmark harness (`benchmarks/bench_kernels.py`)
times every kernel on melts built in code,
best of N after a warm-up, and records the machine and its load; with
`--profile` it adds a `cProfile` of one `polyequil diagnose`. Its tables,
among them $g(r)$ before and after the numba kernel (5 to 600 times
faster), and how to profile are in `docs/benchmarks.md`. **Partial:** no
Rust: the compiled code is C++ and numba.

- Files: `src/polyequil/melts/cell/prepack.py`,
  `src/polyequil/observables/_pair_kernels.py`,
  `src/polyequil/orientational_susceptibility/fix_orient_field/CMakeLists.txt`,
  `src/polyequil/orientational_susceptibility/fix_orient_field/fix_orient_field.cpp`,
  `benchmarks/bench_kernels.py`, `docs/benchmarks.md`
- Tests:
  `tests/test_pair.py::test_counts_equal_a_brute_force_double_loop_for_every_thread_count`,
  `tests/test_benchmarks.py::test_quick_profile_is_a_cprofile_of_diagnose`,
  `tests/test_melts_kg.py::test_auhl_prepack_moves_rigid_chains_and_lowers_the_merit`

```bash
uv run pytest -q tests/test_pair.py
uv run python benchmarks/bench_kernels.py --quick --max-load inf --profile
```

## Week 7: Parallel computing

**Topics:** Amdahl and Gustafson, threads versus processes and the GIL,
`concurrent.futures`, start methods, locks, OpenMP, MPI, Slurm.

**In polyequil:** `polyequil.execution.ExecutionPolicy` chooses how an
ensemble is evaluated. `outer` runs trajectories in a
`ProcessPoolExecutor` with an explicit `forkserver` or `spawn` start
method; native BLAS and OpenMP pools are pinned to one thread with
threadpoolctl; the CPU budget follows the Slurm allocation; and results are
bit-identical to serial. The `inner` mode gives one task many numba threads,
and `outer` with `threads_per_worker` above 1 is the two-level (processes ×
threads) hybrid. LAMMPS runs are fanned out with a `ThreadPoolExecutor`
and launched under MPI through `--lammps "mpirun -np 4 lmp"`. The study
driver writes one Slurm job per run, chained with `--dependency=afterok`
(`src/polyequil/study/driver.py`). The benchmark harness measures the strong
scaling of $g(r)$ over threads and fits Amdahl's law to it
(`docs/benchmarks.md`: serial fraction 0.02 to 0.07), and times an ensemble
in every execution mode. **Partial:** the analysis itself does not use MPI.

- Files: `src/polyequil/execution.py`, `src/polyequil/ensemble.py`,
  `src/polyequil/study/templates/job.slurm`, `src/polyequil/study/matrix.py`
- Tests: `tests/test_execution.py`,
  `tests/test_execution.py::test_hybrid_mode_splits_the_budget_into_workers_times_threads`,
  `tests/test_pair.py::test_serial_inner_and_hybrid_execution_agree_bit_for_bit`,
  `tests/test_benchmarks.py::test_amdahl_fit_recovers_the_serial_fraction`

```bash
uv run pytest -q tests/test_execution.py
uv run python benchmarks/bench_kernels.py --threads 1,2,4,8   # strong scaling
```

## Week 8: GPU programming

**Topics:** CUDA kernels, host and device copies, synchronisation, GPU jobs
on Slurm; CuPy, JAX and numba as alternatives.

**In polyequil:** `polyequil.backends` is an array-namespace switch,
`numpy` or `cupy`. $S(k)$, $S_Q(k)$ and the order tensor take
`backend="cupy"`: inputs cross to the device once and only the amplitudes
come back. CuPy is imported lazily, and a missing CuPy or device raises
`polyequil.errors.BackendUnavailableError`; it never falls back to the
CPU. In CI a NumPy stand-in installed as `cupy` drives the device code
path. **Partial:** the `gpu`-marked tests that compare CuPy with NumPy
have **not yet been run on a GPU**, so the tolerance
`polyequil.conventions.GPU_ATOL_PER_TERM` is proposed, not measured
(D-260), and the GPU column of the benchmark table reads "not run: no
CuPy". Slurm templates for the tests and the benchmark are in the testing
guide and `docs/benchmarks.md`.

- Files: `src/polyequil/backends.py`, `src/polyequil/reciprocal.py`,
  `src/polyequil/observables/structure.py`, `tests/fake_cupy.py`
- Tests: `tests/test_backends.py`,
  `tests/test_backends.py::test_gpu_matches_cpu_to_the_documented_tolerance`

```bash
uv run pytest -q tests/test_backends.py                # stand-in, any machine
uv run --with cupy-cuda12x pytest -m gpu tests/test_backends.py   # on a GPU node
```

## Week 9: Mixing languages

**Topics:** ctypes and CFFI, the CPython C API, pybind11,
scikit-build-core, PyO3.

**In polyequil:** the arithmetic of the aligning field is one C++ kernel
with a C ABI, called both by the LAMMPS fix and from
Python. `polyequil.orientational_susceptibility.native` compiles it with the
system compiler on demand and binds it with `ctypes`, passing NumPy arrays
through `numpy.ctypeslib.ndpointer`. A missing compiler raises; it never
falls back. CI sets `POLYEQUIL_REQUIRE_CXX=1`, so the C++ check can never
be skipped there. The benchmark harness times the aligning field in Python
and in C++ through ctypes (`docs/benchmarks.md`). The proposal planned
Cython; numba, C++ and ctypes
replaced it (design §9).

- Files:
  `src/polyequil/orientational_susceptibility/fix_orient_field/orient_kernel.h`,
  `src/polyequil/orientational_susceptibility/fix_orient_field/orient_kernel.cpp`,
  `src/polyequil/orientational_susceptibility/native.py`
- Tests: `tests/test_orient_kernel.py::test_kernel_matches_the_python_field`

```bash
uv run pytest -q tests/test_orient_kernel.py
```

## Week 10: Object-oriented design

**Topics:** classes, abstract base classes, dunder methods, frozen and
slotted dataclasses, composition, encapsulation, properties.

**In polyequil:** the data types are frozen, slotted dataclasses that
validate in `__post_init__` and define `__eq__` and `__reduce__`
(`polyequil.box.Box`, `polyequil.topology.ChainTopology`,
`polyequil.results.ObservableResult`). `polyequil.results.Coordinates` and
`polyequil.accumulators.Accumulator` are abstract base classes;
`polyequil.accumulators.SampleStore` wraps another accumulator. A
configuration is composed of a box and a topology.

- Files: `src/polyequil/box.py`, `src/polyequil/topology.py`,
  `src/polyequil/results.py`, `src/polyequil/accumulators.py`,
  `src/polyequil/configuration.py`
- Tests: `tests/test_box.py`, `tests/test_accumulators.py`,
  `tests/test_results.py`

```bash
uv run pytest -q tests/test_box.py tests/test_accumulators.py
```

## Week 11: Design patterns and functional programming

**Topics:** immutability, pure functions, `functools.partial`, generators,
registries, factories, strategies, callbacks.

**In polyequil:** observables are pure functions of an immutable frame,
returning an `ObservableResult`; the ensemble receives one as a strategy and
does the aggregation once (design §5). `polyequil.execution.execute` is a
generator that yields results in index order. Reference sets live in a
registry (`polyequil.reference.REFERENCE_SETS`); melt models are one
subpackage each under `src/polyequil/melts/models/`.
`polyequil.topology.linear_chains` is a factory, and `functools.partial`
binds arguments for the Slurm submission in `src/polyequil/study/driver.py`.

- Files: `src/polyequil/observables/`, `src/polyequil/ensemble.py`,
  `src/polyequil/reference.py`, `src/polyequil/melts/model.py`
- Tests: `tests/test_ensemble.py`, `tests/test_reference.py`

```bash
uv run pytest -q tests/test_ensemble.py
```

## Week 12: Static typing

**Topics:** mypy strict, annotations, overloads, generics, `Protocol`,
`Literal`, `py.typed`.

**In polyequil:** `mypy --strict` passes over `src`, `tests` and `examples`
on Python 3.11 and 3.13; `py.typed` is shipped. Arrays are typed as
`NDArray[np.float64]`. `@overload` and `TypeVar` are used where a return
type depends on the input. The GPU backend's
`polyequil.backends.ArrayNamespace` is a `typing.Protocol` listing the only
array functions a kernel may call. `Literal` and `Final`
are not used: string modes are checked at run time.

- Files: `pyproject.toml`, `src/polyequil/py.typed`,
  `src/polyequil/melts/models/grest/model.py`, `src/polyequil/io/lammps.py`

```bash
uv run mypy
```

## Bonus: WebAssembly

Not attempted. Pyodide ships h5py, but not numba or llvmlite, and the
package depends on numba, so a JupyterLite build would need the numba
kernels rewritten.
