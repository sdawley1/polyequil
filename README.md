# polyequil

[![CI](https://github.com/sdawley1/polyequil/actions/workflows/ci.yml/badge.svg)](https://github.com/sdawley1/polyequil/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://sdawley1.github.io/polyequil/)

Equilibration diagnostics for simulated polymer melts. `polyequil` checks a
necessary condition for a Kremer–Grest melt (or an all-atom melt mapped to
beads) to have reached equilibrium, with error bars across independent
replicas.

| Diagnostic | Tests | Function |
|---|---|---|
| $R_g$, MSID $\langle R^2(n)\rangle$, bond angles, form factor $P(q)$ | chain conformations have relaxed | `radius_of_gyration`, `msid`, `bond_angle_distribution`, `chain_form_factor` |
| density, $g(r)$, $S(k)$ | local packing, density fluctuations | `density`, `pair_correlation`, `structure_factor` |
| $X_\rho = S(0)/(\rho T \kappa_T) - 1$ | density fluctuation–response relation | `density_index` |
| $X_Q = S_Q(0)/(T\chi) - 1$ | orientational fluctuation–response relation | `orientational_index` |

Observables are in `polyequil.observables`, indices in `polyequil.indices`.

Both indices are zero in equilibrium. The converse does not hold: zero
indices are a necessary condition for equilibrium, not a sufficient one. "Zero"
means within the error at a given number of independent replicas M, so a
null result says only that no violation larger than that resolution was
seen; state it with its M.

- **Documentation** (user guide and API reference): <https://sdawley1.github.io/polyequil/>
- **Examples**: [`examples/`](examples/README.md); a guided tour in
  [`examples/tutorial.ipynb`](examples/tutorial.ipynb) ([how to run it](docs/tutorial.md))
- **Science and design**: [`docs/design.md`](docs/design.md)
- **Course map**: where the package covers each week of APC 524 ([`docs/course.md`](docs/course.md))

## Install

Requires Python 3.11+.

```bash
git clone https://github.com/sdawley1/polyequil.git
cd polyequil
uv sync                           # with uv (recommended)
pip install -e . --group dev      # or with pip >= 25.1
```

Optional extras: `plot` (matplotlib) and `atomistic` (RDKit), e.g.
`uv sync --extra plot`.

## Quick start

Three reference replicas, the set `kg_N20_k0`, come with a clone in
`trajectories/ex/`; elsewhere, point `POLYEQUIL_REFERENCE` at a copy or call
`reference_paths(download=True)` (`polyequil.reference`). From the shell:

```bash
uv run polyequil info trajectories/ex/kg_N20_k0_rep000.h5   # frames, chains, box, units
uv run polyequil diagnose trajectories/ex --window 4000 5000 --k-fit 1.5
```

`diagnose` treats each file as one independent replica and prints, per
window, $R_g^2$, the end-to-end MSID, the density, $S_Q(0)$ and (with
`--k-fit`) $S_0$, averaged across replicas with standard errors. Given the
measured response (`--kappa-t VALUE ERROR`, `--chi VALUE ERROR`) it adds
$X_\rho$ and $X_Q$; `--json OUT` writes the same as strict JSON. One file
gives values without error bars, because its frames are not independent. An index
of zero is necessary for equilibrium, not sufficient.
The three reference replicas show the calls, not a test: at M = 3 the
error of an index is itself uncertain by about 50 %, so a real check needs
more replicas.
`polyequil --help` lists every command; `python -m polyequil` is the same.

In Python, $R_g^2$ at every time, averaged across replicas:

```python
>>> from polyequil import ExecutionPolicy
>>> from polyequil.observables.chain import radius_of_gyration
>>> from polyequil.reference import reference_ensemble
>>> ensemble = reference_ensemble("kg_N20_k0")
>>> result = ensemble.evaluate(radius_of_gyration, execution=ExecutionPolicy("outer"))
>>> result.mean.shape == result.standard_error.shape == result.times.shape  # one row per time slice
True

```

$S(k \to 0)$ over a late window, the fluctuation side of $X_\rho$:

```python
>>> from polyequil.indices import estimate_from
>>> from polyequil.observables.extrapolation import small_k_limit
>>> from polyequil.observables.structure import structure_factor
>>> s0 = ensemble.evaluate_windows(
...     small_k_limit, windows=[(4000.0, 5000.0)],
...     frame_observable=structure_factor, k_fit=1.5,
... )
>>> s0_estimate = estimate_from(s0, (0,))

```

The response side, $\kappa_T$, comes from a simulation of the same melt:
`polyequil-kappa-t` (below) writes it to `kappa_T.json`. Read its
`relaxation_status` first: `pooled` is the late-window value, and below
$T_g$ `glassy.pooled` (the early window) is the other candidate; name the one
you use (`docs/api/indices.md`). For a run set of your own, with `s0_estimate`
computed as above from that set's trajectories:

```python
import json
from pathlib import Path
from polyequil.indices import Estimate, density_index

pooled = json.loads(Path("kg_runs/N50_k0.0_fjc/kappa_T/kappa_T.json").read_text())["pooled"]
x_rho = density_index(s0_estimate, density=0.85, temperature=1.0,
                      kappa_t=Estimate(pooled["kappa_t"], pooled["standard_error"]))
```

From your own response data, use
`polyequil.isothermal_compressibility.estimate.kappa_T_from_response`.
$X_Q$ works the same way: `orientational_structure_factor`, $\chi$ from
`polyequil-chi` or `chi_from_response`, then `orientational_index`.

A full script with a figure: `uv run python examples/check_equilibration.py`.

## Your own trajectories

- **LAMMPS**: `polyequil convert DATA DUMP OUT.h5 --log LOG` (or
  `polyequil.io.lammps.convert_lammps(data, dump, out, log=log)`) writes the
  package's HDF5 format.
- **All-atom** (OpenMM DCD + PDB, or LAMMPS `full`): `polyequil.io.atomistic`
  maps atoms to one bead per monomer from a repeat-unit SMILES (needs the
  `atomistic` extra):

```python
from polyequil.io.atomistic import MonomerMapping, convert_dcd

backbone = MonomerMapping("*[CH2:1][CH:1](*)c1ccccc1", end_groups=("[H]*",))  # polystyrene backbone
convert_dcd("sys.pdb", "npt.dcd", "ps_backbone.h5", backbone)
```

## Running your own simulations (LAMMPS)

These commands run LAMMPS (`--lammps`, default `lmp`), except
`polyequil-artifacts-analyse` and `polyequil-chi-extrapolate`, which only
read their output. Each
command's `--help` is its full guide.

| Command | Does |
|---|---|
| `polyequil-kg` | Build and run Kremer–Grest melts (six preparation protocols, `--protocol`) |
| `polyequil-grest` | Grest's attractive model (2016), with a thermal history (`--history`) |
| `polyequil-hsu-kremer` | Hsu–Kremer attractive model (2019), same options |
| `polyequil-study` | The study matrix as SLURM jobs (Princeton clusters as placeholders): `example`, `plan`, `write`, `submit` (idempotent, dependencies by job id), `status` |
| `polyequil-kappa-t` | $\kappa_T$ of finished run sets → `kappa_T.json` |
| `polyequil-chi` | $\chi$ of finished run sets → `chi.json` |
| `polyequil-chi-extrapolate` | $\chi(N)$ extrapolated from the `chi.json` of run sets of several chain lengths (prototype) → the `--out` record |
| `polyequil-power-analysis` | Continue finished run sets densely (frames every 0.5 τ, no velocities) for the power analysis → `rep*/power_analysis/*_power_analysis.h5`, `power_analysis.json` |
| `polyequil-artifacts` | Branch finished run sets with artifacts (WP8), relax and produce → `artifacts.json` (and `detection.json` with `--window` and `--k-fit`) |
| `polyequil-artifacts-analyse` | Score a branched artifact set: paired scores and $\lambda^*$ per diagnostic → `detection.json` |
| `polyequil-power-analyse` | Decorrelation times and detectable effects of the dense continuations, per diagnostic; with `--parents-from SET --parent-window T_EQ T1`, the chain-scale ones the continuation cannot resolve from the parent productions after their equilibration time → `power.json` |

```bash
uv run python -m polyequil.melts.cell.build_melt --n-beads 50 --dry-run   # system size, no LAMMPS needed
uv run polyequil-kg --replicas 8 --kappa 0.0              # -> kg_runs/N50_k0.0_fjc/rep000, ...
uv run polyequil-kappa-t kg_runs/N50_k0.0_fjc --jobs 8    # -> .../kappa_T/kappa_T.json
uv run polyequil-chi kg_runs/N50_k0.0_fjc                 # -> .../chi/chi.json
uv run polyequil-power-analysis kg_runs/N50_k0.0_fjc      # -> .../power_analysis/power_analysis.json
uv run polyequil-artifacts kg_runs/N50_k0.0_fjc --jobs 8  # -> .../artifacts/artifacts.json
uv run polyequil-artifacts-analyse kg_runs/N50_k0.0_fjc/artifacts --window 100 1000 --k-fit 1.5  # -> .../detection.json
uv run polyequil-power-analyse kg_runs/N50_k0.0_fjc --k-fit 1.5  # -> .../power_analysis/power.json
uv run polyequil-power-analyse kg_runs/N50_k0.0_fjc --parents-from kg_runs/N50_k0.0_fjc \
    --parent-window 6000 20000                                  # chain-scale tau_int from the productions
uv run polyequil-grest --history isothermal --temperature 0.5 --switch-time 500
```

Re-running a command picks up where it stopped. The code is in
`polyequil.melts`; see the [API reference](https://sdawley1.github.io/polyequil/api.html).

## Testing and CI

```bash
uv run pytest                              # unit, property (Hypothesis), doctest and example tests
uv run pytest -m "slow or gpu or lammps"   # extended suite, where available
uv run --with cupy-cuda12x pytest -m gpu   # CPU/GPU agreement, on a CUDA machine
uv run ruff format . && uv run ruff check . && uv run mypy
```

The same checks run through [nox](https://nox.thea.codes/) with
`uvx nox` (no install needed), with CI's exact commands:
`uvx nox -s lint mypy-3.13 tests-3.13` for everyday use, `uvx nox` for every
CI job on Python 3.11–3.13 (`tests`, `lint`, `mypy`, `docs`, `prek`; about
an hour), and `uvx nox -s extended` for the marked tests. See
[`docs/dev/tasks.md`](docs/dev/tasks.md).

The reciprocal-space observables take `backend="cupy"` to run on a GPU
(`polyequil.backends`); a missing GPU raises, it never falls back to the CPU.

The README's `>>>` examples are tests too. [CI](.github/workflows/ci.yml)
runs lint, `mypy --strict` and the tests with coverage on Ubuntu
(Python 3.11–3.13) and macOS, and builds the docs (warnings as errors) on
every pull request; merges to `main` publish the docs.

## Contributing

See [`AGENTS.md`](AGENTS.md): one branch per work package (`wp<N>-<slug>`),
tests first, a pull request with green CI, and a line in
[`CHANGELOG.md`](CHANGELOG.md). Log defects in [`DEFECTS.md`](DEFECTS.md).
Run `uvx prek install` once to check formatting and lint on every commit
(`.pre-commit-config.yaml`).

## Team and license

Andrea Aude, Sam Dawley, Hong-Ye Wang.
Released under the [MIT License](LICENSE).
