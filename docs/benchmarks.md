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

Both runs were taken on the same machine under the shared test lock of the
build machine, so no test suite ran at the same time. Other work (two
production simulations, other builds) was not stopped; the load averages
are in each machine block. The later rows of the second run were taken
while the load rose to 8, so its ensemble rows are upper bounds.

The tables are the reports of two commits of this branch: 7af0074 (main
with #68 merged) and ec3d3bb (main before #68, with #69 merged). The same
commands run today print more rows than they show. Both runs now add the
GPU rows (`not run: no CuPy` here). The run before #68 had no inner or
hybrid ensemble rows, because those modes came with #68. The S(k) labels
now give the real mode count (101, 1003 and 10002 rather than the targets
100, 1000 and 10000, because of degenerate shells). The frames now come
from `polyequil.melts.cell.build_melt.random_walks`, the same walks drawn
in another order, so their statistics are the same but the draws differ.

### g(r) before and after PR #68

PR #68 replaced the NumPy all-pairs g(r) by a numba cell-list kernel that
takes `threads`. Best times, in ms:

| N | r_max | main before #68 | #68, 1 thread | #68, 8 threads | speedup, 1 thread | speedup, 8 threads |
|---:|---|---:|---:|---:|---:|---:|
| 2000 | 3.00 | 65.90 | 5.08 | 0.91 | 13 | 72 |
| 2000 | L/2 = 6.65 | 74.69 | 16.07 | 3.13 | 4.6 | 24 |
| 20000 | 3.00 | 5222.28 | 46.13 | 8.70 | 113 | 600 |
| 20000 | L/2 = 14.33 | 6201.81 | 1170.29 | 165.64 | 5.3 | 37 |

Strong scaling of the #68 kernel (`--threads 1,2,4,8`). Speedup is
t(1)/t(k), efficiency speedup/k, and the serial fraction f is the least-squares
fit of Amdahl's law, 1/S = f + (1 − f)/k:

| benchmark | N | parameters | threads | speedup | efficiency | Amdahl serial fraction |
|---|---:|---|---|---|---|---:|
| g(r) | 2000 | r_max = 3.00, 150 bins | 1, 2, 4, 8 | 1.00, 1.94, 3.17, 5.56 | 1.00, 0.97, 0.79, 0.70 | 0.066 |
| g(r) | 2000 | r_max = L/2 = 6.65, 200 bins | 1, 2, 4, 8 | 1.00, 1.94, 3.77, 5.13 (\*) | 1.00, 0.97, 0.94, 0.64 (\*) | 0.051 (\*) |
| g(r) | 20000 | r_max = 3.00, 150 bins | 1, 2, 4, 8 | 1.00, 1.90, 3.36, 5.30 | 1.00, 0.95, 0.84, 0.66 | 0.067 |
| g(r) | 20000 | r_max = L/2 = 14.33, 200 bins | 1, 2, 4, 8 | 1.00, 1.99, 3.65, 7.07 | 1.00, 1.00, 0.91, 0.88 | 0.021 |

(\*) The 8-thread point of this row is noise. Its best of 5 calls was
3.13 ms, but its own first call took 2.37 ms, which would give efficiency
0.85 and f = 0.025. Five calls of a 3 ms case sample only 15 ms of a machine
at load 2.4, so one scheduler slice can decide the best. A repeat count set
by a minimum total time, as `timeit` sets it, is a planned follow-up.

What the tables show:

- **g(r) was the hot spot, and before #68 its cost did not depend on
  `r_max`:** 66 ms at r_max = 3 against 75 ms at L/2 for N = 2000, and 5.2 s
  against 6.2 s for N = 20000. Ten times the beads cost 79 times as much,
  the N² of an all-pairs loop. With the cell list, a melt cutoff costs
  O(N): 5 ms to 46 ms for ten times the beads. At L/2 the grid collapses to
  one cell and the kernel is still N², about 5 times faster than NumPy.
- **The kernel scales to the 8 performance cores** with a serial fraction of
  2 to 7 %. The largest problem scales best (efficiency 0.88 at 8 threads).
  The cases of a few milliseconds reach 0.66 to 0.70. The fixed cost of
  starting the threads and summing the per-thread histograms may explain
  this, but at that size the timing noise is as large as the effect: see
  the flagged row.
- **The first call of the numba kernel** loads it from numba's cache (165 ms
  here). Without a writable cache it compiles, which takes seconds. Neither
  is in the best times.
- **S(k) and S_Q(k) cost about N × N_q:** 113 to 120 ms for 2000 beads ×
  10⁴ modes and 1.2 s for 20000 × 10⁴, about 6 ns per bead and mode. The
  indices need small k (N_q of order 100), where one frame takes 2 to 22 ms.
  Only scans to large k would gain from a GPU.
- **The chain observables are cheap:** R_g², MSID and the order tensor take
  0.1 to 2 ms a frame, and P(q) with 50 wavenumbers 8 to 87 ms.
- **The C++ kernel of the aligning field** is 2.6 to 3.5 times faster than the
  Python `field_forces`, partly because it skips the scatter onto beads.
  Both cost under a millisecond per 2000 bonds. They serve to cross-check
  the LAMMPS `fix`, not to run inside the analysis.
- **The ensemble modes.** `outer` has a fixed start-up of about 0.9 s
  (`spawn` on macOS). Before #68 it halved the ensemble g(r) (2.8 s to 1.4 s
  with 8 workers for 40 frames). With the fast kernel the whole serial
  evaluation takes 0.23 s, so `outer` (1.2 s) and the hybrid (1.1 s) are
  slower than serial, and `inner` with 8 threads is fastest (0.10 s).
  For R_g², which costs 0.1 ms a frame, both process pools are 25 to 28
  times slower than serial. Use processes when each task costs much more
  than the start-up: many large frames, or an expensive observable.

### Full table: main with PR #68

Command: `uv run python benchmarks/bench_kernels.py --threads 1,2,4,8 --profile`.

| machine | value |
|---|---|
| date (UTC) | 2026-12-14 04:29 |
| CPU | Apple M2 Max |
| cores | 12 logical (8 performance + 4 efficiency) |
| OS | Darwin 25.6.0 arm64 |
| Python | 3.13.5 |
| NumPy | 2.5.4 |
| numba | 0.68.1 (NUMBA_NUM_THREADS = 12) |
| polyequil | 0.1.0 (7af0074) |
| load average at start | 2.43 |
| load average at end | 8.06 |

| benchmark | N | parameters | execution | first call (ms) | best (ms) | calls |
|---|---:|---|---|---:|---:|---:|
| g(r) | 2000 | r_max = 3.00, 150 bins | 1 thread | 164.61 | 5.08 | 5 |
| g(r) | 2000 | r_max = 3.00, 150 bins | 2 threads | 19.58 | 2.61 | 5 |
| g(r) | 2000 | r_max = 3.00, 150 bins | 4 threads | 1.57 | 1.60 | 5 |
| g(r) | 2000 | r_max = 3.00, 150 bins | 8 threads | 1.67 | 0.91 | 5 |
| g(r) | 2000 | r_max = L/2 = 6.65, 200 bins | 1 thread | 16.08 | 16.07 | 5 |
| g(r) | 2000 | r_max = L/2 = 6.65, 200 bins | 2 threads | 8.43 | 8.28 | 5 |
| g(r) | 2000 | r_max = L/2 = 6.65, 200 bins | 4 threads | 4.45 | 4.27 | 5 |
| g(r) | 2000 | r_max = L/2 = 6.65, 200 bins | 8 threads | 2.37 | 3.13 | 5 |
| S(k) | 2000 | k_max = 1.703, N_q = 100 | 1 thread | 3.19 | 2.64 | 5 |
| S(k) | 2000 | k_max = 3.690, N_q = 1000 | 1 thread | 21.44 | 16.12 | 5 |
| S(k) | 2000 | k_max = 7.947, N_q = 10000 | 1 thread | 127.88 | 120.26 | 5 |
| S_Q(k) | 2000 | k_max = 3.690, N_q = 1000 | 1 thread | 13.51 | 13.05 | 5 |
| order tensor | 2000 | bond segments | 1 thread | 0.26 | 0.15 | 5 |
| R_g^2 | 2000 | chains of 20 | 1 thread | 0.15 | 0.10 | 5 |
| MSID | 2000 | n = 1..19 | 1 thread | 1.71 | 0.31 | 5 |
| P(q) | 2000 | 50 q in [0.1, 5] | 1 thread | 8.25 | 7.73 | 5 |
| orient field, Python | 2000 | 1900 bonds, h = 0.2 | 1 thread | 0.32 | 0.26 | 5 |
| orient field, C++ (ctypes) | 2000 | 1900 bonds, h = 0.2 | 1 thread | 0.17 | 0.10 | 5 |
| g(r) | 20000 | r_max = 3.00, 150 bins | 1 thread | 45.84 | 46.13 | 5 |
| g(r) | 20000 | r_max = 3.00, 150 bins | 2 threads | 25.20 | 24.31 | 5 |
| g(r) | 20000 | r_max = 3.00, 150 bins | 4 threads | 14.19 | 13.74 | 5 |
| g(r) | 20000 | r_max = 3.00, 150 bins | 8 threads | 8.95 | 8.70 | 5 |
| g(r) | 20000 | r_max = L/2 = 14.33, 200 bins | 1 thread | 1181.46 | 1170.29 | 3 |
| g(r) | 20000 | r_max = L/2 = 14.33, 200 bins | 2 threads | 591.51 | 587.23 | 5 |
| g(r) | 20000 | r_max = L/2 = 14.33, 200 bins | 4 threads | 317.40 | 320.53 | 5 |
| g(r) | 20000 | r_max = L/2 = 14.33, 200 bins | 8 threads | 170.92 | 165.64 | 5 |
| S(k) | 20000 | k_max = 0.791, N_q = 100 | 1 thread | 22.71 | 21.94 | 5 |
| S(k) | 20000 | k_max = 1.713, N_q = 1000 | 1 thread | 147.44 | 144.28 | 5 |
| S(k) | 20000 | k_max = 3.689, N_q = 10000 | 1 thread | 1237.17 | 1239.83 | 3 |
| S_Q(k) | 20000 | k_max = 1.713, N_q = 1000 | 1 thread | 161.96 | 137.75 | 5 |
| order tensor | 20000 | bond segments | 1 thread | 1.45 | 1.41 | 5 |
| R_g^2 | 20000 | chains of 20 | 1 thread | 0.99 | 0.87 | 5 |
| MSID | 20000 | n = 1..19 | 1 thread | 2.07 | 2.11 | 5 |
| P(q) | 20000 | 50 q in [0.1, 5] | 1 thread | 88.27 | 86.69 | 5 |
| orient field, Python | 20000 | 19000 bonds, h = 0.2 | 1 thread | 2.58 | 2.05 | 5 |
| orient field, C++ (ctypes) | 20000 | 19000 bonds, h = 0.2 | 1 thread | 0.81 | 0.62 | 5 |
| ensemble g(r) | 2000 | 4 replicas x 10 frames, r_max = 3.00 | serial | 250.74 | 226.69 | 5 |
| ensemble R_g^2 | 2000 | 4 replicas x 10 frames | serial | 33.58 | 38.09 | 5 |
| ensemble g(r) | 2000 | 4 replicas x 10 frames, r_max = 3.00 | inner, 8 threads | 122.76 | 100.52 | 5 |
| ensemble R_g^2 | 2000 | 4 replicas x 10 frames | inner, 8 threads | 41.23 | 36.36 | 5 |
| ensemble g(r) | 2000 | 4 replicas x 10 frames, r_max = 3.00 | outer, 8 workers | 1568.71 | 1170.81 | 3 |
| ensemble R_g^2 | 2000 | 4 replicas x 10 frames | outer, 8 workers | 947.88 | 950.57 | 5 |
| ensemble g(r) | 2000 | 4 replicas x 10 frames, r_max = 3.00 | outer, 4 workers x 2 threads | 1074.57 | 1069.03 | 3 |
| ensemble R_g^2 | 2000 | 4 replicas x 10 frames | outer, 4 workers x 2 threads | 1043.53 | 1048.36 | 3 |

### Full table: main before PR #68

Command: `uv run python benchmarks/bench_kernels.py --profile`.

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
with #68 above:

```text
polyequil diagnose of 4 replicas, --k-fit 1.5
         183720 function calls (181536 primitive calls) in 0.136 seconds
   Ordered by: internal time
   List reduced from 759 to 15 due to restriction <15>
   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       40    0.034    0.001    0.036    0.001 reciprocal.py:295(_block_amplitudes)
      126    0.021    0.000    0.024    0.000 dataset.py:853(__getitem__)
    13000    0.004    0.000    0.006    0.000 threadpoolctl.py:1616(_check_prefix)
      189    0.003    0.000    0.006    0.000 group.py:409(_get)
     2600    0.003    0.000    0.012    0.000 threadpoolctl.py:1560(_make_controller_from_path)
      168    0.003    0.000    0.004    0.000 attrs.py:51(__getitem__)
    26484    0.002    0.000    0.004    0.000 {built-in method builtins.isinstance}
    36709    0.002    0.000    0.002    0.000 {method 'startswith' of 'str' objects}
       21    0.002    0.000    0.042    0.002 hdf5.py:186(read_frames)
        5    0.002    0.000    0.015    0.003 threadpoolctl.py:1257(_find_libraries_with_dyld)
      768    0.002    0.000    0.004    0.000 _arrays.py:27(frozen_array)
       20    0.002    0.000    0.002    0.000 chain.py:377(per_chain_rg2)
       40    0.002    0.000    0.038    0.001 reciprocal.py:183(collective_amplitudes)
       20    0.001    0.000    0.003    0.000 structure.py:231(segments)
       21    0.001    0.000    0.002    0.000 files.py:212(make_fid)
```

The whole diagnosis takes 0.14 s. The largest single cost is the S(k) mode
sum for the S0 fit (`_block_amplitudes`, 34 ms over 20 frames), then reading
the HDF5 datasets (about 20 ms). About 14 ms go to `threadpoolctl` finding
the loaded native libraries, once for each of the five evaluations, when the
serial mode limits the BLAS threads. That fixed cost matters only for inputs
this small.

## GPU

PR #67 added the CuPy backend of `structure_factor`,
`orientational_structure_factor` and `order_tensor` (`backend="cupy"`). The
harness times those three on every GPU backend named by `--gpu` (default
`cupy`) next to their NumPy rows. A backend that cannot run is reported, per
row, as `not run: no CuPy` (CuPy cannot be imported) or
`not run: no CUDA device`; nothing falls back to the CPU. The results come
back to the host before the timer stops, so a GPU time includes the kernel,
its synchronisation and the copy of the result.

| benchmark | N | execution |
|---|---:|---|
| S(k), N_q = 10², 10³, 10⁴ | 2000, 20000 | not run: no CuPy |
| S_Q(k), N_q = 10³ | 2000, 20000 | not run: no CuPy |
| order tensor | 2000, 20000 | not run: no CuPy |

The build machine is an Apple M2 Max, which has no CUDA device, and CuPy
does not install without CUDA, so the run reports these rows as
`not run: no CuPy`. To fill them, run the harness on a Della
GPU node, from the repository root (set the account, time and the CuPy
wheel for the cluster's CUDA version, `cupy-cuda12x` or `cupy-cuda13x`, as
in the `gpu` test template of `docs/dev/testing.md`):

```bash
#!/bin/bash
#SBATCH --job-name=polyequil-bench-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=bench-gpu-%j.log
set -euo pipefail
nvidia-smi                       # record the device and the driver's CUDA version
uv run --with cupy-cuda12x python benchmarks/bench_kernels.py \
    --threads 1,2,4,8 --out bench-gpu.md
```

On a node shared with other jobs the load guard may refuse the run (exit
status 3); then raise `--max-load`, or pass `--allow-loaded` to record it
flagged. Paste `bench-gpu.md` into this
page with the date and the device from `nvidia-smi`.
