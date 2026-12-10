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

## Attractive melts: `polyequil.hsu_kremer`

The command `polyequil-hsu-kremer` (or `python -m polyequil.hsu_kremer`)
builds and runs ensembles of melts of the attractive bead-spring model of Hsu
and Kremer (H.-P. Hsu and K. Kremer, J. Chem. Phys. 150, 091101, 2019: a short
cosine well added to WCA between non-bonded beads, and a bending potential
$-a_\theta \sin^2(b_\theta \theta)$ in place of the Kremer-Grest one). Each
melt is prepared as a standard Kremer-Grest melt (WCA, $T = 1$,
$\rho = 0.85$) by one of the preparation protocols; then the model is
switched on at constant pressure and $T = 1$, the melt is taken to the target
temperature by a thermal history, and NVT production runs in the box all
replicas of a set share. `polyequil-hsu-kremer --help` lists every option,
describes the run sets and their files, and shows the notes below in full.

What to know before running it:

- **Stiffness.** `--kappa` is $k_\theta$ in $\epsilon$: 0.5, 1.0, 1.5 or 2.0,
  the published parameter sets, or 0, which is our choice (no bending
  potential; the command prints a warning). Any other value is refused before
  anything is built. The default is two sets, 0.0 and 1.5.
- **Two bending potentials.** The melt is prepared with the Kremer-Grest
  bending energy $k_\theta (1 - \cos\theta)$ ($\theta$ between successive
  bonds; the same potential as LAMMPS's `cosine` style, $k_\theta (1 +
  \cos\theta)$ with the angle at the middle bead). The Hsu-Kremer bending
  potential replaces it at the switch-on.
- **The switch-on is a strong transient.** In our run (5000 beads, $N = 50$,
  $k_\theta = 1.5$) the temperature rose to 1.36 within 0.4 tau, the pressure
  peaked near 1.8, and the density dipped to 0.807 before returning to 0.845
  by 20 tau. Give `--switch-time` at least 50 tau.
- **Conformations.** The papers report that the published $b_\theta$
  reproduce the Kremer-Grest conformations at $T = 1$ and nearly keep them on
  cooling. Our short checks found chains slightly smaller than in the
  Kremer-Grest melt ($\langle\cos\theta\rangle = 0.460$ against 0.490;
  $\langle R^2(s)\rangle / s$ lower by 2 to 5 percent at $s = 3$ to 5; one
  5000-bead melt, 150 to 300 tau after the switch-on). This must be validated
  at pilot scale.
- **Pressure and density.** The model is built for $P = 0$ at $\rho = 0.85$,
  $T = 1$; the default `--pressure` is 0.
- **Glass transition.** $T_g \approx 0.64$ for $N = 50$ and 0.67 for long
  chains ($k_\theta = 1.5$). Below it the result depends on the history.
- **Box.** Every edge must stay above 4.2 sigma (twice the cutoff 1.59 plus
  the neighbour skin).
- **Times.** `--switch-time`, `--hold-time`, `--cooling-rate`,
  `--temperature-step` and `--step-time` have no defaults. The papers state
  no timestep, friction or barostat parameters for this model at constant
  pressure; the ones used are ours.
- **A LAMMPS warning to ignore.** "1 of 28001 force values in table
  HSU_KREMER_PAIR are inconsistent with -dE/dr" is the node at $r = 2^{1/6}$,
  where the force is zero and its slope has a kink.

One command per thermal history, with the system's defaults (4 replicas of at
least 50000 beads, $N = 50$). They are starting points, not validated
settings: no time here has been checked for equilibration.

```bash
# isothermal: jump from T = 1 to 0.8 (above T_g), hold, production.
polyequil-hsu-kremer --kappa 1.5 --history isothermal --temperature 0.8 \
    --switch-time 500 --hold-time 5000

# quench: the same run to T = 0.5, below T_g; the stage's trajectory
# (T0.5/traj.stage.lammpstrj) has dense frames for the first 100 tau.
polyequil-hsu-kremer --kappa 1.5 --history quench --temperature 0.5 \
    --switch-time 500 --hold-time 5000

# cooling: T = 1 to 0.5 at 8.3e-7, the mean rate of the papers' stepwise
# schedules, as a continuous ramp: 6e5 tau.
polyequil-hsu-kremer --kappa 1.5 --history cooling --temperature 0.5 \
    --cooling-rate 8.3e-7 --switch-time 500 --hold-time 5000

# stepwise: the 2019 paper's schedule, steps of 0.05 with 60000 tau at each
# temperature, and a production at each of the 10. (Singh, Hsu and Kremer,
# Macromolecules 53, 7312, 2020, and the 2023 paper: 0.025 every 30000 tau.)
polyequil-hsu-kremer --kappa 1.5 --history stepwise --temperature 0.5 \
    --temperature-step 0.05 --step-time 60000 --switch-time 500
```

```{eval-rst}
.. automodule:: polyequil.hsu_kremer

.. automodule:: polyequil.hsu_kremer.potentials
```
