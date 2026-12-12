# Tutorial

A guided tour of the package on the reference set `kg_N20_k0`: three
independent replicas of a flexible Kremer–Grest melt (100 chains of N = 20)
that ship with the repository in `trajectories/ex/`. The notebook is
[`examples/tutorial.ipynb`](https://github.com/sdawley1/polyequil/blob/main/examples/tutorial.ipynb).
It needs no LAMMPS and runs in about ten seconds.

## Run it from a fresh clone

```bash
git clone https://github.com/sdawley1/polyequil.git
cd polyequil
uv sync --extra plot
uv run --with jupyterlab jupyter lab examples/tutorial.ipynb
```

`uv run --with` fetches Jupyter for this one command, so it is not a
dependency of the project. The notebook is committed without outputs: run
the cells in order. Do not commit it after running (the test suite refuses a
notebook with outputs).

## What it shows

Every number it prints carries a standard error and the number of replicas M
it came from; errors come from the spread of independent replicas, never from
frames of one trajectory treated as independent.

1. **Load** the set with `polyequil.reference.reference_ensemble`, which
   checks every file's SHA-256 against the registry. With M = 3, a z = 3 test
   on 2 degrees of freedom needs |t| > 19.2: the set shows the method, it
   cannot detect subtle effects.
2. **Local diagnostics against time:** density and pressure from the stored
   thermo data, R_g² at every frame, ⟨R²(n)⟩/n in an early and the late
   window (`window_mean` with `msid`), and g(r) in the last frame.
3. **The error of a time average inside one replica:** `block_average`
   refuses R_g² (41 frames are too few) and blocks the potential energy
   (4001 readings); the naive std/√n is about 1.4 times too small.
   `replica_consistency` checks the block errors against the replica spread.
4. **S(k) and S0:** `small_k_limit` over the late window for two values of
   k_fit.
5. **X_ρ needs κ_T,** a LAMMPS response measurement (`polyequil-kappa-t`).
   None exists for this set, so the notebook prints only S0/(ρT), the κ_T
   that equilibrium would require, and compares it in words with the N = 50
   value, labelled as borrowed from another chain length.
6. **S_Q(0) and ⟨Q⟩:** `orientational_structure_factor` at k = 0 and the five
   components of the mean order tensor; X_Q needs χ from `polyequil-chi`.

## Other reference sets

`polyequil.reference.REFERENCE_SETS` also registers two N = 50 sets
(k_θ = 0 and 1.5, four replicas each). They are not distributed yet: with a
local copy, point `POLYEQUIL_REFERENCE` at its folder (or pass `root=`) and
`reference_ensemble("kg_N50_k0")` verifies and loads it.
