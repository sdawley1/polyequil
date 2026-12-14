# Benchmarks and profiling

This page holds the benchmark table of work package 6 (`design.md` §6) and
shows how to time and profile `polyequil`. The numbers are text, produced by
a script in the repository: no figure and no data file is committed.

## How to run

```bash
uv run python benchmarks/bench_kernels.py --out bench.md            # the table below
uv run python benchmarks/bench_kernels.py --threads 1,2,4,8         # thread scaling of g(r)
uv run python benchmarks/bench_kernels.py --profile                 # + cProfile of polyequil diagnose
uv run python benchmarks/bench_kernels.py --quick --max-load inf    # smoke run, tiny size
```

The script prints a Markdown report (machine block, timing table, and the
scaling table and profile when asked) on stdout, and with `--out` writes the
same report to a file. Progress lines go to stderr. `--help` lists every
option. `tests/test_benchmarks.py` runs `--quick` and checks that the report
is well formed. It asserts no time: at that size the times are noise.

## Method

- **Inputs.** Random-walk chains of 20 beads (bond 0.97 σ) at the number
  density 0.85 σ⁻³ of the g(r) benchmark of PR #68, wrapped into a cubic box
  with exact image flags, for N = 2000 (L = 13.30 σ) and N = 20000
  (L = 28.66 σ). They are built in code from a fixed seed, so every run times
  the same frames. The ensemble rows write 4 independent replicas of 10 such
  frames to a temporary directory.
- **Timing.** Each case is called once as a warm-up, reported as
  *first call*. That call holds numba compilation or the loading of numba's
  cache; building the C++ library is outside it. The case is then called
  `--repeats` times (5) with `time.perf_counter` and the garbage collector
  off, and the *best* call is reported, the usual estimate of the cost
  without interference. A case whose first call took more than 1 s is timed
  best of 3.
- **S(k) modes.** The S(k) rows choose `k_max` as the smallest radius that
  holds N_q = 100, 1000 or 10000 half-space modes in that box, so the cost
  can be read against N and N_q, the two axes of the WP6 acceptance.
- **The aligning field.** The Python row is `field_forces`, which also adds
  each segment's forces onto its beads. The C++ row is the `orient_segments`
  kernel through ctypes (`OrientKernel.segment_forces`) on the
  minimum-imaged bond vectors, which it gets from `Box.minimum_image` inside
  the timed call. It returns the per-segment forces without the scatter.
- **The machine and its load.** The report starts with the CPU, cores, OS,
  Python, NumPy, numba, the `polyequil` version and commit, and the 1-minute
  load average at start and at end. If the load at start is above
  `--max-load` (cores / 4 by default), the script refuses to record and
  exits 3. With `--allow-loaded` it records the run under a loud warning.
  Other work on the machine inflates the times and hides thread scaling.

## Results

### main before PR #68 (NumPy all-pairs g(r))

Run under the shared test lock of the build machine, so no test suite ran at the same time; the load average was 2.4 at start and 2.7 at end, below the limit of 3. Command: `uv run python benchmarks/bench_kernels.py --profile`.

| machine | value |
|---|---|
| date (UTC) | 2026-12-14 03:36 |
| CPU | Apple M2 Max |
| cores | 12 logical (8 performance + 4 efficiency) |
| OS | Darwin 25.6.0 arm64 |
| Python | 3.13.5 |
| NumPy | 2.5.4 |
| numba | 0.68.1 (NUMBA_NUM_THREADS = 12) |
| polyequil | 0.1.0 (ec3d3bb) |
| load average at start | 2.40 |
| load average at end | 2.73 |

| benchmark | N | parameters | execution | first call (ms) | best (ms) | calls |
|---|---:|---|---|---:|---:|---:|
| g(r) | 2000 | r_max = 3.00, 150 bins | 1 thread | 67.18 | 65.90 | 5 |
| g(r) | 2000 | r_max = L/2 = 6.65, 200 bins | 1 thread | 76.82 | 74.69 | 5 |
| S(k) | 2000 | k_max = 1.703, N_q = 100 | 1 thread | 2.09 | 1.88 | 5 |
| S(k) | 2000 | k_max = 3.690, N_q = 1000 | 1 thread | 18.13 | 12.47 | 5 |
| S(k) | 2000 | k_max = 7.947, N_q = 10000 | 1 thread | 114.57 | 113.26 | 5 |
| S_Q(k) | 2000 | k_max = 3.690, N_q = 1000 | 1 thread | 13.14 | 12.85 | 5 |
| order tensor | 2000 | bond segments | 1 thread | 0.29 | 0.17 | 5 |
| R_g^2 | 2000 | chains of 20 | 1 thread | 0.14 | 0.10 | 5 |
| MSID | 2000 | n = 1..19 | 1 thread | 0.38 | 0.28 | 5 |
| P(q) | 2000 | 50 q in [0.1, 5] | 1 thread | 8.01 | 8.01 | 5 |
| orient field, Python | 2000 | 1900 bonds, h = 0.2 | 1 thread | 0.33 | 0.31 | 5 |
| orient field, C++ (ctypes) | 2000 | 1900 bonds, h = 0.2 | 1 thread | 0.17 | 0.10 | 5 |
| g(r) | 20000 | r_max = 3.00, 150 bins | 1 thread | 5303.28 | 5222.28 | 3 |
| g(r) | 20000 | r_max = L/2 = 14.33, 200 bins | 1 thread | 6112.20 | 6201.81 | 3 |
| S(k) | 20000 | k_max = 0.791, N_q = 100 | 1 thread | 21.06 | 20.61 | 5 |
| S(k) | 20000 | k_max = 1.713, N_q = 1000 | 1 thread | 133.01 | 132.39 | 5 |
| S(k) | 20000 | k_max = 3.689, N_q = 10000 | 1 thread | 1194.21 | 1173.36 | 3 |
| S_Q(k) | 20000 | k_max = 1.713, N_q = 1000 | 1 thread | 142.41 | 135.50 | 5 |
| order tensor | 20000 | bond segments | 1 thread | 1.35 | 1.26 | 5 |
| R_g^2 | 20000 | chains of 20 | 1 thread | 1.00 | 0.87 | 5 |
| MSID | 20000 | n = 1..19 | 1 thread | 2.25 | 2.07 | 5 |
| P(q) | 20000 | 50 q in [0.1, 5] | 1 thread | 85.72 | 85.09 | 5 |
| orient field, Python | 20000 | 19000 bonds, h = 0.2 | 1 thread | 2.25 | 2.07 | 5 |
| orient field, C++ (ctypes) | 20000 | 19000 bonds, h = 0.2 | 1 thread | 0.87 | 0.60 | 5 |
| ensemble g(r) | 2000 | 4 replicas x 10 frames, r_max = 3.00 | serial | 2776.64 | 2786.13 | 3 |
| ensemble R_g^2 | 2000 | 4 replicas x 10 frames | serial | 34.68 | 33.77 | 5 |
| ensemble g(r) | 2000 | 4 replicas x 10 frames, r_max = 3.00 | outer, 8 workers | 1887.71 | 1441.41 | 3 |
| ensemble R_g^2 | 2000 | 4 replicas x 10 frames | outer, 8 workers | 942.18 | 925.02 | 5 |


What the table shows:

- **g(r) is the hot spot, and before #68 its cost did not depend on
  `r_max`.** 66 ms at r_max = 3 against 75 ms at L/2 for N = 2000, and 5.2 s
  against 6.2 s for N = 20000: ten times the beads cost 79 times as much,
  the N² of an all-pairs loop.
- **S(k) and S_Q(k) cost about N × N_q.** 113 ms for 2000 beads × 10⁴ modes
  and 1.17 s for 20000 × 10⁴, about 6 ns per bead and mode. The indices need
  small k (N_q of order 100), where one frame takes 2 to 20 ms; only scans to
  large k would gain from a GPU.
- **The chain observables are cheap:** R_g², MSID and the order tensor take
  0.1 to 2 ms a frame, P(q) with 50 wavenumbers 8 to 85 ms.
- **The C++ kernel of the aligning field** is 3 to 3.5 times faster than the
  Python `field_forces`, partly because it skips the scatter onto beads.
  Both cost under a millisecond per 2000 bonds and serve to cross-check the
  LAMMPS `fix`, not to run inside the analysis.
- **`outer` mode has a fixed start-up of about 0.9 s** (`spawn` on macOS).
  It halves the ensemble g(r) (2.8 s to 1.4 s with 8 workers for 40 frames)
  but makes the ensemble R_g² 27 times slower than serial (34 ms to 925 ms).
  Use it for expensive observables or many frames.

## Profiling

The course's week 6 tools are in the standard library: `time.perf_counter`
for timing and `cProfile` with `pstats` for where the time goes. Neither
needs a dependency.

To profile a command, run it under `cProfile` and sort by the time spent in
each function itself (`tottime`):

```bash
uv run python -m cProfile -s tottime -m polyequil diagnose trajectories/ex --k-fit 1.5 | head -30
```

On the three replicas of `trajectories/ex` this takes 1.3 s, and most of it
is the start of the process, not the diagnosis: loading the compiled
extensions (`_imp.create_dynamic`, 0.21 s) and SciPy parsing its own
docstrings at import (`_docscrape`). The S(k) mode sum of the S0 fit
(`_block_amplitudes`, 0.12 s over 78 frames) and the HDF5 reads (0.09 s) are
the diagnosis proper.

To profile a call in a script or notebook:

```python
import cProfile, pstats
with cProfile.Profile() as profiler:
    ensemble.evaluate(pair_correlation, r_max=3.0, n_bins=150)
pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(15)
```

`benchmarks/bench_kernels.py --profile` does the second for one serial
`polyequil diagnose --k-fit 1.5` of the 4 synthetic replicas (N = 2000; the
default window, the later half of the run, holds 5 frames). From the run
above:

```text
polyequil diagnose of 4 replicas, --k-fit 1.5
         184069 function calls (181893 primitive calls) in 0.128 seconds
   Ordered by: internal time
   List reduced from 744 to 15 due to restriction <15>
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       40    0.030    0.001    0.032    0.001 reciprocal.py:295(_block_amplitudes)
      126    0.020    0.000    0.022    0.000 dataset.py:853(__getitem__)
    12875    0.004    0.000    0.006    0.000 threadpoolctl.py:1616(_check_prefix)
      189    0.003    0.000    0.005    0.000 group.py:409(_get)
     2575    0.002    0.000    0.011    0.000 threadpoolctl.py:1560(_make_controller_from_path)
    26502    0.002    0.000    0.004    0.000 {built-in method builtins.isinstance}
    36391    0.002    0.000    0.002    0.000 {method 'startswith' of 'str' objects}
      168    0.002    0.000    0.003    0.000 attrs.py:51(__getitem__)
        5    0.002    0.000    0.014    0.003 threadpoolctl.py:1257(_find_libraries_with_dyld)
       11    0.002    0.000    0.002    0.000 {method 'read' of '_io.TextIOWrapper' objects}
      768    0.002    0.000    0.004    0.000 _arrays.py:27(frozen_array)
       20    0.002    0.000    0.003    0.000 structure.py:231(segments)
       20    0.001    0.000    0.002    0.000 chain.py:377(per_chain_rg2)
       20    0.001    0.000    0.036    0.002 structure.py:61(structure_factor)
       21    0.001    0.000    0.038    0.002 hdf5.py:186(read_frames)
```

The whole diagnosis takes 0.13 s. The largest single cost is the S(k) mode
sum for the S0 fit (`_block_amplitudes`, 30 ms over 20 frames), then reading
the HDF5 datasets (about 20 ms). About 14 ms go to `threadpoolctl` finding
the loaded native libraries, once for each of the five evaluations, when the
serial mode limits the BLAS threads. That fixed cost matters only for inputs
this small.

## GPU

The array backend of WP6 (PR #67) is not on `main` yet, so this page has no
GPU row.
