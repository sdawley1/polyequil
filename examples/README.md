# Examples

Scripts that run right after installing the project. They read the
reference set `kg_N20_k0` through `polyequil.reference`: `trajectories/ex/`
of a clone, else a copy named by `POLYEQUIL_REFERENCE` (it is not part of the
installed package or the sdist).

```bash
git clone https://github.com/sdawley1/polyequil.git
cd polyequil
uv sync                                          # installs polyequil + matplotlib
uv run python examples/check_equilibration.py    # about 4 s
```

## `check_equilibration.py`: has the melt relaxed?

The three replicas in `trajectories/ex/` are independent runs of the same
Kremer–Grest melt (100 chains of N = 20 beads). Each starts from a crudely
prepared configuration at t = 0 and runs to t = 5000 τ. The script asks
whether the chains have relaxed, using the package's main entry points:

| Step | Call |
|---|---|
| Load the replicas | `TrajectoryEnsemble(paths)` |
| R_g² at every frame | `ensemble.evaluate(radius_of_gyration)` |
| ⟨R²(n)⟩ averaged over each time window | `ensemble.evaluate_windows(window_mean, windows=..., frame_observable=msid, separations=...)` |
| g(r) in the first and last frame | `ensemble.evaluate_windows(window_mean, windows=..., frame_observable=pair_correlation, r_max=..., n_bins=...)` |
| House figure style | `polyequil.plotting.use()`, `highlight`, `refline` |

Each value is averaged across replicas only; the error bars are standard
errors over the three independent replicas.

It writes `equilibration.png` (left: R_g² against time, with the three windows
shaded; middle: ⟨R²(n)⟩/n against bond separation n, one curve per window;
right: g(r) in the first and the last frame) and prints:

```text
<R^2(19)>/19 per window (mean ± standard error over replicas):
  t in [0, 95] tau: 1.637 ± 0.061
  t in [100, 900] tau: 1.589 ± 0.031
  t in [1000, 5000] tau: 1.557 ± 0.014
```

**Reading it.** Early on the chains are stretched at large n: ⟨R²(n)⟩/n
overshoots, as is typical of crude preparation. It falls towards a plateau as
the melt relaxes, and t ≥ 1000 τ is taken as equilibrated for N = 20
(`trajectories/ex/README.md`). With only three replicas the early-versus-late
difference is about 1.3 standard errors; more replicas shrink the error bars
as 1/√M.

Local packing tells a different story: g(r) at t = 0 and at t = 5000 τ lie on
top of each other (first peak at the bond length, 0.97 σ). The push-off that
prepared the melt already fixed the bead-scale structure; what still relaxes
is the chain conformation at large n. A local check alone would call this
melt equilibrated from the first frame, which is why the package looks at
several length scales. g(r) uses one-frame windows because each frame costs
about 0.1 s (all two million bead pairs).

Options: `--out PATH` names the figure; `--data DIR` points at another folder
of replica `.h5` files (at least two, e.g. from
`polyequil.io.lammps.convert_lammps`); `--window T0 T1`, repeated, replaces the
three default windows; and `--parallel` evaluates with one worker process per
CPU (`ExecutionPolicy("outer")`), which gives the same numbers. The bond
separations follow the shortest chain in the data, so no setting depends on
N = 20.

`tests/test_examples.py` runs this script on every `uv run pytest` and in CI.

## `tutorial.ipynb`: a guided tour

A notebook that walks through the package on the same three replicas,
loaded with `polyequil.reference.reference_ensemble`: local diagnostics
against time, block averaging inside one replica and the replica
consistency check, S(k) and its small-k limit, and the orientational
fluctuation S_Q(0) with the mean order tensor. It explains why the two
indices need a response simulation (κ_T, χ) that the notebook cannot run.

```bash
uv sync --extra plot
uv run --with jupyterlab jupyter lab examples/tutorial.ipynb   # about 10 s to run
```

It is committed without outputs; `tests/test_tutorial.py` checks that and
runs its code cells on every `uv run pytest`. See `docs/tutorial.md`.
