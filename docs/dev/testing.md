# Testing

Every change ships with tests that were run and pass. This guide says which
tests are required, how to write property tests, which exact references to
check against, and how defects are logged.

## 1. Required coverage

| Code under test | Required tests |
|---|---|
| New or changed numerical function or data type | ≥ 1 Hypothesis `@given` property test **and** ≥ 1 example test against an exact or independent reference |
| Defect fix | `test_regression_D###_<slug>`, seen failing before the fix, **plus** a property test generalizing it with the repro pinned by `@example(...)` |
| GPU kernel | CPU/GPU agreement test (`@pytest.mark.gpu`) on the same inputs, with a stated tolerance |
| I/O, LAMMPS input generation, SLURM glue | Example tests (round trips, golden snippets) |

GPU kernels (`polyequil.backends`) are tested twice.

- **In CI**, the NumPy stand-in `tests/fake_cupy.py` is installed as `cupy`
  and drives the device code path. It refuses NumPy functions and host
  arrays as CuPy does, and it records every namespace call and every host
  copy (`get`). Each public function runs on its own fresh stand-in and must
  record the device calls it is expected to make, with exactly one host
  copy, and must equal the NumPy backend bit for bit. A function that
  quietly computed on the host would fail. One test shrinks
  `reciprocal.PARTICLE_BLOCK` and `PHASE_ENTRIES_PER_CHUNK` so that the
  multi-block and multi-chunk loops run.
- **On a machine with CUDA**, the `gpu`-marked tests compare CuPy with NumPy
  to `polyequil.conventions.GPU_TOLERANCE`. A spy on every host copy checks
  that each call really copied a CuPy array. Run them by hand with
  `uv run --with cupy-cuda12x pytest -m gpu`, picking the wheel for the CUDA
  version.

On Della, a job like this one runs them. It is a template: set the time,
account, and CUDA module or wheel for the cluster, and submit it from the
repository root.

```bash
#!/bin/bash
#SBATCH --job-name=polyequil-gpu-tests
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=gpu-tests-%j.log
set -euo pipefail
nvidia-smi                       # record the device and the driver's CUDA version
uv run --with cupy-cuda12x pytest -m gpu tests/test_backends.py -v
```

Record the largest CPU/GPU deviation of a run in D-260. When timing a
kernel, call `cupy.cuda.Stream.null.synchronize()` before reading the
clock, at the start and at the end. CuPy launches kernels asynchronously, so
without it the timer measures only the launch. `to_numpy` synchronises
implicitly, because the host copy waits for the device.

Tests mirror the source layout: `src/polyequil/topology.py` →
`tests/test_topology.py`. Behaviours ported from heteromorph's test suites
(accumulators, execution, ensemble) are pinned in the corresponding
`tests/test_*.py` files; keep them passing.

## 2. Workflow

1. Write the test and run it: it must fail, for the reason you expect.
2. Write the minimum code that makes it pass.
3. Run the whole default suite, `ruff`, and `mypy`; all clean.
4. Report the commands and their output. Never report a test as passing
   without running it.

Every wait in a test has a deadline: a `join`, `wait`, `result` or
`communicate` takes a timeout, and a test that starts processes ends them
in a `finally`. As a backstop, pytest's `faulthandler_timeout` (300 s, in
`pyproject.toml`) dumps every thread's traceback when a test runs longer, so
a hang in CI shows where it waits (D-361).

Never weaken a tolerance, add `skip`/`xfail`, or delete a test to get a green
run. A test that is itself wrong is a defect: log it (§6) and fix it in its
own commit.

## 3. Exact references

Prefer these over "looks right". Shared builders for each live in
`tests/conftest.py` and `tests/strategies.py` (§5); reuse them.

| ID | System | Exact result |
|---|---|---|
| T1 | Ideal gas (uniform random points) | $g(r)=1$, $S(q)=1$ within sampling error |
| T2 | Perfect lattice | Bragg peaks at reciprocal-lattice vectors, zero elsewhere |
| T3 | Ideal Gaussian chains | MSID $\langle R^2(n)\rangle = n b^2$; Debye form factor |
| T4 | Freely rotating chains | Closed-form MSID in $\langle\cos\theta\rangle$; correct $C_\infty$ |
| T5 | Independent isotropic unit vectors | $\langle\mathsf Q{:}\mathsf Q\rangle/N_b = 2/3$; $\langle P_2^2\rangle = 1/5$; $\langle\mathsf Q\rangle = 0$ |
| T6 | Synthetic $S(q)=S_0+aq^2$ with exponential noise | Extrapolation recovers $S_0$ within its reported interval at nominal coverage |
| T7 | AR(1) time series | Block averaging recovers the known standard error |
| T8 | Non-interacting rods in the aligning field | $\langle P_2\rangle = a/5 + a^2/35 - a^3/175 + O(a^4)$, $a=\beta h$, so the orientational index is 0 |
| T9 | Dilute WCA fluid, LAMMPS (prototype; `tests/test_virial.py`, `lammps` and `slow`) | $P$, $\kappa_T$ and $S(0)$ from the virial series to $B_3$, so the density index is 0 |

Other independent references: a brute-force double loop for anything
vectorized, heteromorph's routines for $S(q)$ and $g(r)$ (run as an
external oracle, never imported by the package), and
the CPU backend for any GPU kernel. Statistical tests (T1, T5, T6, T7) use a
fixed seed and a tolerance of several standard errors computed from the
sample size, never a hand-tuned constant.

## 4. Property tests with Hypothesis

A property test states a rule that holds for **every** valid input;
Hypothesis generates many inputs and shrinks failures to a minimal
counterexample. Pick every property that applies:

| Property | Example in this package |
|---|---|
| Oracle | vectorized pair histogram == double loop; GPU == CPU |
| Invariance | $S(q)$, $g(r)$, MSID, $R_g$ unchanged by translation, periodic image shifts, rigid rotation (scalar outputs), relabelling of chains |
| Conservation | bead count, bond count, density preserved by wrapping, unwrapping, artifact operators at $\lambda = 0$ |
| Bounds | $0 \le g(r)$; $S(q) \ge 0$; $-1/2 \le P_2 \le 1$; $R_g^2 \le$ max squared intra-chain distance |
| Round trip | wrap → unwrap; write → read (bit-exact); fractional → Cartesian → fractional |
| Idempotence | wrapping; making chains whole |
| Error contract | invalid input raises the documented exception |

Assert the property itself, never a value recomputed with the code under
test.

Rules:

- Constrain inputs with strategy arguments (`min_value`, `max_side`,
  `st.integers(2, 64)`), not `assume()` or `.filter()`.
- Bound magnitudes to the physical range and disable NaN, infinity, and
  subnormals in tests of the mathematics; test extreme and invalid inputs in
  separate error-contract tests.
- Compare floats with a scale-aware tolerance:
  `np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9 * scale)`.
- No hidden randomness inside a `@given` test: draw everything from
  strategies so failures replay. No `np.random.*` without a drawn seed.
- Do not commit `@reproduce_failure`; convert the shrunk input into an
  `@example(...)`.
- A `Flaky` error means the code is nondeterministic for a fixed input:
  that is a defect.
- For JIT or GPU code, set `@settings(deadline=None)`.

Profiles are registered once in `tests/conftest.py`:

```python
from hypothesis import HealthCheck, settings

settings.register_profile("dev", max_examples=100)
settings.register_profile("ci", max_examples=300, derandomize=True, print_blob=True)
settings.register_profile(
    "thorough",
    max_examples=5000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("dev")
```

## 5. Shared strategies and fixtures

`tests/strategies.py` owns the reusable Hypothesis strategies (periodic
cells, bead positions, chain topologies of random lengths, unit vectors,
chain conformations); `tests/conftest.py` owns fixtures and the analytic
builders T1–T8. Add to these rather than defining a strategy inside a test
file. Example:

```python
import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from polyequil.box import Box
from polyequil.observables import msid
from tests.strategies import frames_with_separations

BIG_BOX = Box(lo=np.zeros(3), lengths=np.full(3, 20.0))


@given(frames_with_separations(BIG_BOX), st.integers(-3, 3))
def test_msid_is_invariant_under_periodic_image_shifts(case, shift):
    frame, ns = case
    top = frame.topology
    moved = type(frame)(BIG_BOX, frame.positions, frame.images + shift, top, 0, 0.0)
    np.testing.assert_allclose(
        msid(moved, separations=ns).values,
        msid(frame, separations=ns).values,
        rtol=1e-9,
    )
```

## 6. Defect log

A defect is any behaviour that contradicts a docstring, a comment, the design
doc, the stated intent, or the physics: wrong results, crashes, silent NaN,
off-by-one errors, unit or convention mismatches, unchecked edge cases.

Log it in `DEFECTS.md` **when you find it**, before fixing it or continuing
your task, including defects outside your task that you will leave alone.
IDs are sequential and never reused; entries are updated, never deleted.

```markdown
## D-004 — msid double-counts pairs across the periodic boundary
- **Found:** YYYY-MM-DD, while working on <task / WP>
- **Status:** open | fixed | wontfix
- **Where:** src/polyequil/observables/chain.py:57 (`msid`)
- **Symptom:** <what is wrong, quantitatively>
- **Repro:** <smallest call and its wrong vs expected output>
- **Impact:** <which results or functions are affected>
- **Regression test:** tests/test_chain.py::test_regression_D004_boundary_pairs
- **Fix:** <commit hash or one-line description>
```

Regression tests assert on the exact repro input and at least one nearby
edge of the same failure, compare to an independent reference with an
explicit tolerance, and cite the defect ID in the docstring. When the defect
sits in code ported from heteromorph, note in the entry whether heteromorph
has the same defect, so the maintainer can fix it there too.

List every defect ID you logged, with its status, under **Defects logged** in
your final report.
