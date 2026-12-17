# API reference

Generated from the docstrings. The names re-exported by the top-level
package are documented in the module that defines them.

The package has two layers. Data types own storage and validation;
observables are pure functions of one realization. Aggregation over
replicas, error bars and parallel execution are done once, by the
ensembles, never inside an observable ({doc}`design document <design>`, section 5).

```{mermaid}
flowchart LR
    subgraph data["Data types"]
        box["Box, ChainTopology,<br/>ChainConfiguration"]
        traj["Trajectory<br/>(HDF5, lazy frames)"]
    end
    subgraph agg["Ensembles"]
        ens["TrajectoryEnsemble<br/>M replicas, each t"]
    end
    subgraph pure["Observables"]
        obs["pure functions<br/>→ ObservableResult"]
    end
    box --> traj --> ens
    obs --> ens
    ens --> res["mean ± s.e. per t<br/>indices X_ρ, X_Q"]
```

## Logging

The library logs through the standard `logging` module and never configures
it. The loggers are `polyequil.ensemble` (DEBUG: the tasks of an evaluation
and each reduced slice), `polyequil.reference` (INFO: the folder a set was
verified in, each download) and `polyequil.io.lammps` (INFO: the frames
converted). Every `polyequil-*` command takes `-v`/`--verbose` (INFO, then
DEBUG, on stderr). Details are in {doc}`dev/debugging`.

```{toctree}
:maxdepth: 1
:caption: Modules

api/core
api/ensembles
api/observables
api/indices
api/io
api/melts
api/artifacts
api/studies
api/cli
```
