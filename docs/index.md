# polyequil

```{rst-class} pe-tagline
```

Equilibration diagnostics for simulated polymer melts. `polyequil` computes
local diagnostics (density, pressure, $g(r)$, MSID, $R_g$) and two global
indices that test the equilibrium fluctuation–response relation, evaluated
over ensembles of independent trajectories with honest error bars.

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Install and quick start
:link: installation
:link-type: ref
:class-card: pe-card

Clone, `uv sync`, and evaluate $R_g$ over the reference melt in five lines.
:::

:::{grid-item-card} Tutorial
:link: tutorial
:link-type: doc
:class-card: pe-card

Is this melt equilibrated? A guided, executed notebook on the reference set.
:::

:::{grid-item-card} API reference
:link: api
:link-type: doc
:class-card: pe-card

Data types, ensembles, observables, indices, I/O, melts and response runs.
:::

:::{grid-item-card} Design
:link: design
:link-type: doc
:class-card: pe-card

The science, the two-layer architecture and the work packages.
:::

:::{grid-item-card} Development
:link: dev/style
:link-type: doc
:class-card: pe-card

Style, testing, task runner and debugging guides for contributors.
:::

:::{grid-item-card} Changelog
:link: changelog
:link-type: doc
:class-card: pe-card

What changed in each release, and what is not released yet.
:::
::::

## How it works

Every diagnostic is a function of the time $t$ since preparation, evaluated
over $M$ independent replicas; error bars come from the spread across
replicas, never from frames of one trajectory treated as independent.

```{mermaid}
flowchart TD
    drivers["LAMMPS drivers: build and prepare melts, controlled artifacts"]
    traj["Trajectories of M independent replicas (LAMMPS or all-atom)"]
    store["HDF5 store: validated data types, lazy frames"]
    ens["TrajectoryEnsemble: reduces each t across replicas only"]
    obs["Observables: pure functions of one realization"]
    resp["Response runs: κ_T and χ"]
    diag["Diagnostics vs. t: mean ± s.e., indices X_ρ and X_Q"]
    drivers --> traj --> store --> ens --> diag
    obs --> ens
    resp --> diag
```

(installation)=
## Installation

`polyequil` needs Python 3.11 or newer and is managed with
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/sdawley1/polyequil.git
cd polyequil
uv sync                 # create the environment
uv run pytest           # run the fast test suite
```

## Quick start

```python
from polyequil import ExecutionPolicy
from polyequil.observables.chain import radius_of_gyration
from polyequil.reference import reference_ensemble

ensemble = reference_ensemble("kg_N20_k0")  # trajectories/ex of a clone, verified
result = ensemble.evaluate(radius_of_gyration, execution=ExecutionPolicy("outer"))
result.times, result.mean, result.standard_error   # one row per time slice
```

## Building these docs

```bash
uv sync --group docs
uv run sphinx-build -W docs docs/_build/html
```

```{toctree}
:hidden:
:caption: Getting started

tutorial
```

```{toctree}
:hidden:
:caption: Reference

api
```

```{toctree}
:hidden:
:caption: Development

Design <design>
dev/style
dev/testing
dev/tasks
dev/debugging
```

```{toctree}
:hidden:
:caption: Project

course
benchmarks
changelog
```
