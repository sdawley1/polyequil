# API reference

Generated from the docstrings. The names re-exported by the top-level
package are documented in the module that defines them.

```{eval-rst}
.. automodule:: polyequil
   :no-members:

.. automodule:: polyequil.box

.. automodule:: polyequil.configuration

.. automodule:: polyequil.topology

.. automodule:: polyequil.trajectory

.. automodule:: polyequil.ensemble

.. automodule:: polyequil.execution

.. automodule:: polyequil.accumulators

.. automodule:: polyequil.results

.. automodule:: polyequil.reciprocal

.. automodule:: polyequil.indices

.. automodule:: polyequil.conventions

.. automodule:: polyequil.errors

.. automodule:: polyequil.observables.chain

.. automodule:: polyequil.observables.pair

.. automodule:: polyequil.observables.structure

.. automodule:: polyequil.observables.extrapolation

.. automodule:: polyequil.observables.window

.. automodule:: polyequil.io.hdf5

.. automodule:: polyequil.io.lammps

.. automodule:: polyequil.io.atomistic

.. automodule:: polyequil.plotting

.. automodule:: polyequil.attractive
   :no-members:

.. automodule:: polyequil.attractive.driver

.. automodule:: polyequil.attractive.history

.. automodule:: polyequil.attractive.volume

.. automodule:: polyequil.attractive.model
```

## Attractive melts: `polyequil.grest`

The command `polyequil-grest` builds and runs ensembles of melts of Grest's
attractive Kremer-Grest model (G. S. Grest, J. Chem. Phys. 145, 141101, 2016:
the Lennard-Jones cutoff at 2.5 sigma, truncated and shifted). Each melt is
prepared as a standard Kremer-Grest melt (WCA, $T = 1$, $\rho = 0.85$) by one
of the preparation protocols; then the attraction is switched on at constant
pressure and $T = 1$, the melt is taken to the target temperature by a thermal
history, and NVT production runs in the box all replicas of a set share.
`polyequil-grest --help` (or `python -m polyequil.grest --help`) lists every option and describes the run sets and
their files.

What to know before running it:

- **Pressure.** Grest's published densities are at $P = 0.02$; the default
  `--pressure` is 0. Pass `--pressure 0.02` to compare with them: 0.889 at
  $T = 1$ ($N = 500$, $k_\theta = 0$), 0.885 ($N = 200$, $k_\theta = 1.5$), and
  Table I, which `polyequil.grest.model.published_density` interpolates.
- **Stiffness.** `--kappa` is $k_\theta$ in $\epsilon$; any finite value is
  accepted, and the default is two sets, 0.0 and 1.5. With $k_\theta > 0$ the
  chain dimensions drift on cooling ($\langle R^2\rangle = 532$ at $T = 1$ and
  734 at $T = 0.6$ in Table I), so a melt prepared at $T = 1$ is out of
  equilibrium at another temperature until its chains have relaxed. The command
  prints a warning.
- **Glass transition.** $T_g \approx 0.43$ for $k_\theta = 0$ and 0.48 for
  $k_\theta = 1.5$. Below it expect the result to depend on the history (our remark, not the
  paper's).
- **Box.** Every edge must stay above 5.8 sigma (twice the cutoff plus the
  neighbour skin).
- **Ours, not the paper's.** The Langevin friction (the shared driver's,
  $\Gamma = 0.5/\tau$ for every system; Grest used $0.01/\tau$ for $N = 200$
  and $0.5/\tau$ for $N = 500$), the barostat (the paper names none) and the
  timestep (`--timestep`, default 0.005, one value for the switch-on, the
  constant-pressure stages and the production; Grest used $0.01\,\tau$); bonded
  neighbours keep FENE's own WCA. Each replica's `seeds.json` lists the
  model's choices under `"model"`.
- **Switch-on.** It starts where the melt was prepared, at $\rho = 0.85$ and
  $T = 1$, which for $r_c = 2.5\sigma$ the paper places in the two-phase
  regime: the melt is under tension until the barostat has compressed it (to
  about 0.89 within a few $\tau$ in our short runs). A switch-on or stage whose
  density falls below 0.3 is stopped with an error; that did not happen in any
  Grest run here.
- **Times.** `--switch-time`, `--hold-time`, `--cooling-rate`,
  `--temperature-step` and `--step-time` have no defaults.

One command per thermal history, for Grest's flexible melt (500 chains of
$N = 500$). The times follow what the paper reports (1e4 tau of equilibration
at $T = 1$ with the attraction on; cooling at 1e-6 and 1e-7
$\epsilon / (k_B \tau)$). They are starting points, not validated settings:
nothing in this package has been run at this scale.

```bash
# isothermal: jump from T = 1 to 0.6 (above T_g), hold, production.
# 1e4 tau at T = 1 as in the paper; the same again at the target (our guess).
polyequil-grest --kappa 0 --n-beads 500 --n-chains 500 --replicas 4 \
    --pressure 0.02 --history isothermal --temperature 0.6 \
    --switch-time 10000 --hold-time 10000

# quench: the same run to T = 0.3, below T_g; the stage's trajectory
# (T0.3/traj.stage.lammpstrj) has dense frames for the first 100 tau.
polyequil-grest --kappa 0 --n-beads 500 --n-chains 500 --replicas 4 \
    --pressure 0.02 --history quench --temperature 0.3 \
    --switch-time 10000 --hold-time 10000

# cooling: T = 1 to 0.2, the paper's range, at 1e-6, the faster of its two
# rates: 8e5 tau, 1.6e8 steps of 0.005. 1e-7 takes ten times as long.
polyequil-grest --kappa 0 --n-beads 500 --n-chains 500 --replicas 4 \
    --pressure 0.02 --history cooling --temperature 0.2 --cooling-rate 1e-6 \
    --switch-time 10000 --hold-time 1000

# stepwise: down to 0.4 in steps of 0.05 with 5e4 tau at each temperature (a
# mean rate of 1e-6) and 2500 tau of production (500000 steps of 0.005) at
# each of the 12.
polyequil-grest --kappa 0 --n-beads 500 --n-chains 500 --replicas 4 \
    --pressure 0.02 --history stepwise --temperature 0.4 \
    --temperature-step 0.05 --step-time 50000 --switch-time 10000 \
    --production-steps 500000
```

The paper built its melts following Auhl et al. (2003); add
`--start-kuhn-length --protocol auhl2003` for that preparation (the default is
`fast_pushoff`). A production trajectory converts with
`polyequil.io.lammps.convert_lammps` from the files of its stage directory:
`T<temperature>/final.data`, `traj.lammpstrj` and `log.production.lammps`.

```{eval-rst}
.. automodule:: polyequil.grest

.. automodule:: polyequil.grest.model
```
