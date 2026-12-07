# polyequil
Polymer equilibration

Equilibration diagnostics for simulated polymer melts. See `docs/design.md`
for the science and architecture, and `AGENTS.md` for contributor rules.

```bash
uv sync && uv run pytest        # set up and run the test suite
```

```python
>>> from pathlib import Path
>>> from polyequil import ExecutionPolicy, TrajectoryEnsemble
>>> from polyequil.observables.chain import radius_of_gyration
>>> ensemble = TrajectoryEnsemble(sorted(Path("trajectories/ex").glob("*.h5")))
>>> result = ensemble.evaluate(radius_of_gyration, execution=ExecutionPolicy("outer"))
>>> result.mean.shape == result.standard_error.shape == result.times.shape  # one row per time slice
True

```

Structure factors and the equilibrium indices (κ_T and χ come from response
runs):

```python
>>> from polyequil.indices import Estimate, density_index, estimate_from
>>> from polyequil.observables.extrapolation import small_k_limit
>>> from polyequil.observables.structure import structure_factor
>>> s0 = ensemble.evaluate_windows(
...     small_k_limit, windows=[(4000.0, 5000.0)],
...     frame_observable=structure_factor, k_fit=1.5,
... )
>>> kappa, kappa_error = 0.06, 0.005  # placeholder: measure κ_T in a response run
>>> x_rho = density_index(estimate_from(s0, (0,)), density=0.85, temperature=1.0,
...                       kappa_t=Estimate(kappa, kappa_error))

```

The examples above are run as doctests by `uv run pytest`, so they stay in
sync with the code.

For a complete, runnable example with a figure, see
[`examples/`](examples/README.md):

```bash
uv run python examples/check_equilibration.py
```

LAMMPS output converts with
`polyequil.io.lammps.convert_lammps(data, dump, out, log=log)`.

All-atom trajectories (DCD + PDB from OpenMM/GAMERS, or LAMMPS `full` data +
dump) convert to one bead per monomer with `polyequil.io.atomistic`. The
repeat unit is a SMILES with two `*` attachment points; atom-map numbers pick
the bead atoms (here the polystyrene backbone, ring left out), and end groups
are recorded and excluded. Results are in `real` units (angstrom, fs). The
mapping needs RDKit, an optional extra: `pip install "polyequil[atomistic]"`
(or `uv sync --extra atomistic`).

```python
from polyequil.io.atomistic import MonomerMapping, convert_dcd

backbone = MonomerMapping("*[CH2:1][CH:1](*)c1ccccc1", end_groups=("[H]*",))
convert_dcd("sys.pdb", "npt.dcd", "ps_backbone.h5", backbone)
```
