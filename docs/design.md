# Global Structural Correlations for Diagnosing Equilibration of Simulated Polymer Melts

*APC 524 Final Project — revised proposal*
Andrea Aude, Sam Dawley, Hong-Ye Wang — Fall 2026

Items marked **[PILOT]** are numbers the first simulations must fix. Settled decisions are recorded in Section 7.3. Section 9 lists what changed relative to `proposal.md` and why.

---

## 1. Core idea

Equilibration of a polymer melt is normally declared when thermodynamic observables ($T$, $P$, $\rho$) are stationary and single-chain statistics (MSID, $R_g$) and $g(r)$ have converged. These are *stationarity* tests of mostly *local* quantities. They cannot distinguish an equilibrium state from a long-lived nonequilibrium one.

Equilibrium imposes a stronger, falsifiable condition: the **static fluctuation–response relation**. For an observable $A$ with conjugate field $h$,

$$\langle \delta A^2 \rangle_{h=0} = k_B T \,\frac{\partial \langle A \rangle}{\partial h}\Big|_{h=0}.$$

The two sides are measured independently (one from spontaneous fluctuations, one from a weak applied perturbation). A system for which they disagree is out of equilibrium; agreement is necessary but not sufficient. We apply this to two collective variables:

| Channel | Fluctuation side | Response side | Index |
|---|---|---|---|
| Density | $S(q\to0)$, monomer structure factor | $\kappa_T = \rho^{-1}(\partial\rho/\partial P)_T$ | $X_\rho = S(0)/(\rho k_B T \kappa_T) - 1$ |
| Bond orientation | $S_Q(0) = \langle (\sum_b P_2(\hat u_b\cdot\hat n))^2\rangle / N_b$ | $\chi = \partial\langle P_2\rangle/\partial h$ under $H' = -h\sum_b P_2(\hat u_b\cdot\hat n)$ | $X_Q = S_Q(0)/(k_B T\chi) - 1$ |

$X_\rho$ is the nonequilibrium index of Hopkins, Stillinger, and Torquato (2012). $X_Q$ is its orientational analogue and is, to our knowledge, new as an equilibration diagnostic for melts. Both vanish in equilibrium.

**Deliverable.** A tested, documented Python package (working name `polyequil`) that computes local diagnostics (MSID, $R_g$, $g(r)$, $P$, $\rho$) and the two global indices on single trajectories and on ensembles of independent trajectories, with chain-aware topology and CPU/GPU kernels; plus a small reference dataset and a study answering the hypotheses below.

## 2. Hypotheses

- **H1 (ordering of convergence).** After preparation, diagnostics converge in the order $\rho, P \to g(r) \to X_\rho \to$ short-$n$ MSID $\to X_Q \to$ long-$n$ MSID. In particular, "cheap" diagnostics are satisfied while chain-scale structure is not.
- **H2 (stiffness).** The sensitivity of $X_Q$ to a preparation artifact of fixed amplitude increases with chain stiffness; that of $X_\rho$ does not.
- **H3 (density channel is nearly blind in the melt).** Well above $T_g$, long-wavelength density relaxes far faster than chain conformations, so $X_\rho \approx 0$ within error almost immediately. $X_\rho$ becomes informative only near $T_g$.

- **H4 (the density channel has its own clock near $T_g$).** After a temperature jump from $T=1$ to a temperature above but close to $T_g$, at constant pressure, $X_\rho(t)$ relaxes to zero on the structural ($\alpha$) relaxation time, later than $\rho$ and $P$ become stationary. This is H1's ordering in the regime where H3 says the density channel is informative, and unlike a glass below $T_g$ it has a reachable equilibrium reference: the same melt at long times.

H3 may well hold. That is a reportable result, not a failure, and is why the orientational channel carries the project. H3 is tested on melts cooled to temperatures above and below $T_g$; H4 on the quench. Below $T_g$ a positive $X_\rho$ is expected for a simple reason (the structure, hence $S(0)$, is frozen while $T\kappa_T$ keeps falling; Marcotte et al. 2013, Ikeda and Berthier 2015), so the result there is the size and cooling-rate dependence of $X_\rho$, not its sign.

**Sensitivity** is defined operationally: the minimum artifact amplitude $\lambda^*$ at which a diagnostic differs from its $\lambda=0$ branch (the same parent frames, unperturbed; §4) by more than $z=3$ standard errors, as a function of the number of replicas $M$ and the time $t$ since preparation. A second $\lambda=0$ branch fixes the false-positive rate.

## 3. Definitions and estimators

These are the points the draft left undefined; each is a place an implementation could silently go wrong.

1. **$S(q\to0)$ cannot be read off at $q=0$.** At fixed $N$, $S(0)\equiv0$. Compute $S(\mathbf q)$ on reciprocal-lattice vectors, then extrapolate with $S(q)=S_0+a q^2$ over $q<q_{\max}$ **[PILOT]**. Report $S_0$ with the fit uncertainty and the sensitivity to $q_{\max}$. *Implemented (WP5):* `small_k_scan` fits several k_fit from one evaluation and `small_k_sensitivity` reports, per k_fit, S0 with its across-replica error and the paired shift from the smallest k_fit, flagged where it exceeds the t_(M−1) quantile at `DETECTION_Z` times its paired error; an unflagged k_fit is not shown to be unbiased, so the smallest detectable shift is reported too.
2. **Statistical cost.** A single mode's $|\rho_{\mathbf q}|^2/N$ has relative standard deviation $\approx 1$. The lowest shell has 3 independent modes, so one frame from $M=16$ replicas gives $\sim 14\%$ at $q_{\min}$. Time-resolved $X_\rho(t)$ therefore needs a window average; the window length versus time resolution trade-off must be reported, not hidden.
3. **$\kappa_T$ is measured as a response**: finite difference of $P(\rho)$ from short runs at $\rho(1\pm\epsilon)$ at fixed $T$. NPT volume fluctuations, $\kappa_T=\langle\delta V^2\rangle/(k_BT\langle V\rangle)$, are a cross-check only (they are themselves a fluctuation estimate). Thermostat and barostat must sample the correct ensemble (Nosé–Hoover/MTK or Langevin; never Berendsen).
   Above $T_g$, $\kappa_T$ is the *relaxed* response: the runs at $\rho(1\pm\epsilon)$ are long enough for the pressure to relax. Below $T_g$ that is not reachable, and the short-time (glassy) response is a different, smaller number; both are reported there, each labelled, because $X_\rho$ depends on which is used. *Implemented (WP7, `polyequil.isothermal_compressibility`, command `polyequil-kappa-t`):* runs at $\rho_0(1+\epsilon)$, $\epsilon = 0, \pm1\,\%, \pm2\,\%$, branched off frames of the finished productions of a run set of any of the three melt models (Kremer-Grest, Grest, Hsu-Kremer), with the force field, temperature, timestep and thermostat the set records for that production; $1/\kappa_T$ is the slope of a quadratic fit of $P$ against $\ln(\rho/\rho_0)$. *Prototype (WP7), with [PILOT] defaults:* the same fit over two windows of the same logs gives the glassy value ([10, 50) τ after the density step, `--glassy-window`; from the Kremer-Grest pilot at $T=1$, to be re-piloted near and below $T_g$ for each model) and the late-window value ($t \ge$ the discard, reported as before). A paired $t$ over parents at the level of the age test compares the two windows and the late window's halves (`relaxation_status`, `conventions.KAPPA_T_RELAXATION_TEST`): `no_relaxation_detected`, with the relative difference the test could detect, is not evidence of relaxation, since a glass on its plateau reads the same; `relaxation_detected` names the test that fired; below four parents, or for windows that overlap, nothing is tested. A relaxation slower than the run is not detected. Both values are reported, each labelled; the code does not choose which enters $X_\rho$. The opt-in NPT cross-check (`--npt-time`, `npt.in`: `fix nph` with the production's Langevin thermostat, at each parent's own unstrained pressure, at the last age) gives $\langle\delta V^2\rangle/(k_BT\langle V\rangle)$ with the finite-run bias of the variance corrected and a block standard error, compared with both response values by a paired $t$ over parents and their ratio with its error (validation, Kremer-Grest at $T=1$, two parents of 800 beads: $1.00 \pm 0.06$ of the late-window value); it never changes a reported $\kappa_T$.
4. **Orientation is not conserved**, so $S_Q$ is evaluated directly at $q=0$ with no extrapolation. In the isotropic phase all five independent components of $\mathsf Q=\sum_b(\hat u_b\hat u_b-\mathsf I/3)$ are equivalent and $\langle(\sum_b P_2)^2\rangle = \tfrac{3}{10}\langle\mathsf Q{:}\mathsf Q\rangle$; use the full contraction for a fivefold gain in statistics. A nonzero mean $\langle\mathsf Q\rangle$ or unequal components is itself a (cheaper) anisotropy diagnostic and is always reported alongside $X_Q$. *Implemented (WP5):* $S_Q(k)$ is computed on the same reciprocal-lattice shells as $S(k)$, including $k=0$; the direct $S_Q(0)$ is the estimator, and the $S_0+ak^2$ extrapolation of $S_Q(k>0)$ is reported as a cross-check (on `trajectories/ex`, M = 3, they differ by 1.8 to 3 standard errors; see §7.4). *Implemented (WP8):* `centred_orientational_fluctuation` takes $S_Q(0)$ about the ensemble mean $\langle\mathsf Q\rangle$ of each time slice, unbiased with $M-1$ (`conventions.S_Q_CENTRED`); its standard error is corrected for the shared mean by $\sqrt{(M-1)/(M-2)}$ and needs $M\ge3$ (`conventions.S_Q_CENTRED_ERROR`, D-341).
5. **Segment scale.** $\hat u_b$ is the unit vector spanning $n_s$ consecutive bonds; $n_s=1$ and $n_s\approx$ one Kuhn length are both computed. *Implemented (WP7):* the aligning field takes the same segments, `polyequil-chi --segment-bonds` $n_s$ (default 1), so $\chi$ and $S_Q(0)$ are compared at one $n_s$.
6. **The draft's orientational relation is inconsistent** (one version carries a factor $\rho$, the struck-out version does not). With per-bond normalization, as above, there is no $\rho$.
7. **$\chi$ must be in the linear regime**: at least three field strengths, with the fitted slope and a nonlinearity check. *Implemented (WP7, `polyequil.orientational_susceptibility`, command `polyequil-chi`):* three strengths with both signs plus $h=0$; each replica's $\langle P_2\rangle(h)$ is fitted by $p_0+\chi h+c_2h^2$, because $P_2$ is not odd in the field (test T8) and a one-sided slope is biased by $\beta h/7$; a cubic fit and the weakest $\pm h$ pair are the nonlinearity checks. In a cubic periodic box a field along a box axis and one along a body diagonal probe two symmetry classes of $\mathsf Q$ (two and three of its five components) that need not respond equally at finite size, while $S_Q(0)$ averages all five; half the replicas therefore get each direction and $\chi=(2\chi_{\rm axis}+3\chi_{\rm diagonal})/5$. The response is kept only after a few Rouse times: the slowest chain mode carries part of the static response, and $\chi$ from the two halves of the kept time is compared. The runs continue the finished productions of a run set of any of the three melt models with the force field, temperature, timestep and thermostat the set records; the default strengths are $h = (0.05, 0.1, 0.2)\,k_BT$, since the response depends on $\beta h$.
8. **$\chi$ by response is only measurable where the response can equilibrate.** Orientational relaxation of an entangled chain is as slow as the equilibration we are trying to diagnose. So $\chi$ is measured by response for brute-force-equilibrated chain lengths only; for entangled melts the comparison is against $S_Q(0)$ of the reference melt and against $\chi(N)$ extrapolated from the short-chain series. *Implemented (prototype, `orientational_susceptibility.chain_length`, command `polyequil-chi-extrapolate`):* $\chi=\chi_\infty+a/M$ by default, $M=N-n_s$ segments per chain (the chain-end correction of a per-segment $\chi$ is of order $1/M$), a weighted least-squares fit (weights $1/\mathrm{se}^2$, or one pooled relative error) over run sets that share model, temperature, $k_\theta$, segment length and, for Kremer-Grest, density; the errors are multiplied by $\max(1,\sqrt{\chi^2/\mathrm{dof}})$. The forms $1/N+1/N^2$, $1/\sqrt N$ and a constant are always fitted too. The status claims only what the data test: `inconsistent` for $p<0.01$, `unchecked` for as many parameters as points, `form-limited` when a form the data do not reject differs by more than two errors, else `consistent` (the $\chi^2$ test on three or four lengths has little power against $1/\sqrt N$, so `consistent` is not a check of the form). The spread over the forms not rejected is reported beside the error, and can be added to it (`chi(systematic=True)`); the constant form's $p$ says whether any $N$ dependence is resolved. Each set's parents, plateau, isotropy and nonlinearity checks are copied into the record and warned on; with two parents per direction the 0.01 level is really 0.06 to 0.10. Interpolation is refused. Every one of these choices is provisional (`conventions.CHI_CHAIN_LENGTH`). Not yet run on data: only $N=50$ has a `chi.json` so far. With three or four chain lengths the form, not the statistics, limits the accuracy of $\chi$ for entangled melts unless the ladder reaches close to the target.
9. **Stay in the isotropic phase.** Stiff bead–spring chains at melt density order nematically, where $\chi$ diverges and the isotropic relation fails. The largest stiffness studied must sit below that threshold **[PILOT]**.
10. **Unwrapped coordinates.** MSID and $R_g$ need chains made whole. Store wrapped positions plus integer image flags; where flags are missing, rebuild along bonds by minimum image (valid when every bond is shorter than $L/2$).

## 4. Study design

**Model.** Kremer–Grest bead–spring melt (FENE + WCA) with a bending potential $U=k_\theta(1+\cos\theta)$ in LJ units, at the standard state point $\rho=0.85$, $T=1$. Additional state points near $T_g$, with attractive interactions, test H3 and H4 **[PILOT]**.

**Attractive models.** The purely repulsive melt has no glass transition at accessible pressure, so the near-$T_g$ state points use two published attractive variants of the same bead–spring chain, each in its own subpackage under `polyequil.melts.models`:

| Model | Change from Kremer–Grest | Reported $T_g$ | Use |
|---|---|---|---|
| Grest (2016) | LJ cutoff $2.5\,\sigma$ instead of $2^{1/6}\sigma$, truncated and shifted | $\approx0.43$ ($k_\theta=0$), $\approx0.48$ ($k_\theta=1.5$) | Minimal change; flexible chains. With $k_\theta>0$ the chains stretch on cooling ($\langle R^2\rangle$ grows by 38% from $T=1$ to $0.6$ at $k_\theta=1.5$; Grest 2016, Table I) |
| Hsu and Kremer (2019) | Short cosine well added to WCA between non-bonded beads; bending potential replaced by one that keeps conformations temperature-independent | $\approx0.64$ ($N=50$), $\approx0.67$ (long chains) | Stiff chains; $P=0$ at $\rho=0.85$, $T=1$ with the Kremer–Grest conformations |

- *Constant pressure, not constant density.* With attraction, $\rho=0.85$ at $T=1$ lies in the two-phase region (Grest 2016) and cavitates on cooling (Bennemann et al. 1998), which would corrupt $S(q\to0)$. Every attractive state point is reached at constant pressure ($P=0$ by default; Grest used $P=0.02$) and then run in NVT at the mean volume of its set of replicas, so the replicas share one box and one set of wavevectors.
- *Preparation.* Chains are prepared exactly as for the repulsive melt (any protocol of the table above, WCA, $T=1$, $\rho=0.85$); only then is the attraction switched on. Both papers report unchanged conformations at $T=1$.
- *Thermal histories.* (i) isothermal: jump to $T$, hold, production: the equilibrium reference above $T_g$; (ii) continuous cooling at a fixed rate through $T_g$ (H3); (iii) quench: the same jump with the relaxation itself recorded from $t=0$ (H4); (iv) stepwise cooling with a production segment at each temperature (Hsu and Kremer's schedule).

Temperatures, cooling rates, hold times and chain length are **[PILOT]**.

| Factor | Levels (defaults) |
|---|---|
| Stiffness $k_\theta$ | 3 values from flexible to the stiffest isotropic melt **[PILOT]** |
| Chain length $N$ | short (brute-force, a few Kuhn lengths), intermediate (still brute-force; anchors the $\chi(N)$ extrapolation), entangled ($N\gg N_e$) |
| System size | $L\gtrsim3R_g$ of the longest chain; $\sim5\times10^4$ beads **[PILOT]** |
| Replicas $M$ | 16 independent preparations per cell |
| Preparation | (a) brute-force MD (short chains); (b) GAMERS (Metcalfe et al.); (c) 21-step compression/decompression (Abbott et al.); (d) deliberately poor fast push-off as a known-bad control (Auhl et al.) |
| Artifact amplitude $\lambda$ | 0 (control) plus 3–4 levels |

**Artifact operators** (applied to frames of finished, equilibrated productions, followed by a short local relaxation to remove overlaps; `polyequil.artifacts`):

- *Alignment:* volume-preserving uniaxial affine deformation of chain conformations by Hencky strain $\lambda$ at fixed density (`align`; the cell and its box deform together, so fractional coordinates are kept).
- *Stiffness mismatch:* every bond angle is mapped so that the freely rotating estimate of $C_\infty$ changes by $e^\lambda$, keeping bond lengths and torsions; each chain is rebuilt whole and fitted rigidly (least squares) onto where it was, so its centre of mass stays (`stiffen`). Its beads still move by about the change in its size (rms $0.4\sigma$ at $\lambda=0.1$ and $1.5\sigma$ at $0.4$ for $N=50$), and that is why the mismatch lasts: in a pilot on the $N=50$ Kremer–Grest melts $R^2(49)$ was still 35 % high 200 τ after $\lambda=0.4$, whereas stiffening blocks of a few bonds, each fitted back, relaxed within 0.2 τ. Softening ($\lambda<0$) opens angles into the excluded-volume core of beads two apart; the study uses $\lambda>0$. This replaces "regenerate chains with a biased bond-angle distribution", which could neither start from the reference nor leave it unchanged at $\lambda=0$. It is the starting-stiffness error that Auhl et al. varied (−4 % to +12 %), not the short-scale MSID distortion of a fast push-off.

$\lambda=0$ returns the frame bit for bit. Every amplitude branches from the same parent frames, and each diagnostic is scored as per-replica differences from the $\lambda=0$ branch on the fluctuation side ($S_0$, $S_Q(0)$), so a response measured once (κ_T, χ) cancels. Every branch, $\lambda=0$ included, draws its own velocity and Langevin seeds, so the two $\lambda=0$ branches are independent from the branch point: the first (`zero0`) is the reference every level is paired against, the second (`zero1`) the false-positive control (`conventions.ARTIFACT_CONTROL`). *Implemented (WP8):* `polyequil-artifacts` (`polyequil.artifact_response`) branches the last frame of every finished production, one parent per independent replica, and sends every branch, $\lambda=0$ included, through the same steps: fresh velocities, 2 τ of capped steps (`fix nve/limit`, a speed cap of 2 σ/τ, i.e. 0.02 σ per step at $\Delta t=0.01$) and 18 τ free under the production's thermostat, then the production (`conventions.ARTIFACT_RELAXATION`; FENE warnings are allowed in the capped stage only). A cap below the thermal rms speed ($\sqrt{3T}=1.73$) quenches every branch, $\lambda=0$ included, before the free stage brings it back: in a pilot on the $N=50$ melts ($k_\theta=0$ and 1.5, 8 parents, 100 τ of production) the lowest $T$ was 0.17, 0.47 and 0.79 at caps of 1, 2 and 3 σ/τ; 2 σ/τ is the least-quenching cap that kept the free stage and production free of FENE warnings (peak $T=1.25$; 3 σ/τ heated stiffened melts to $T=2.6$), and the lowest and highest $T$ are recorded per branch. Every stiffening from 0.125 to 0.2, at every cap, locked 2–9 bonds at 1.32–1.38 σ through the production in 1–3 of 8 parents, below the FENE warning (1.425 σ) and far above any thermal bond (at most 1.235 σ in 15 251 frames of clean runs), so a run whose longest bond at $t=0$ or at the end exceeds 1.25 σ refuses the set (`conventions.ARTIFACT_BOND_BOUND`). The default levels (`conventions.ARTIFACT_DEFAULT_AMPLITUDES`) are therefore align up to 0.2 and stiffen 0.025–0.1, the levels clean of locked bonds; these stiffen levels keep little ($\lambda_{\rm eff}$ at $t=0$ within 0.02 of 0 on the angle scale, at most 0.05 on the chain scale), so $\lambda^*$ of stiffen is likely to be undetected at this relaxation **[PILOT]**. zero0's $T$ and $P$ at the end of its relaxation are compared with its parent production's means, in window standard deviations of that production (`conventions.ARTIFACT_END_CHECK`); the pilot stayed within 2.2. The amplitude left after the relaxation, $\lambda_{\rm eff}$, is measured per level as a paired difference from `zero0` (`conventions.RETAINED_AMPLITUDE`) and reported beside the nominal $\lambda$, in which $\lambda^*$ is read. Time $t$ counts from the end of the relaxation; $t=0$ is dumped, because $\lambda_{\rm eff}$ is measured on it, and excluded from scoring. Under alignment $S_Q(0)$ is taken about the ensemble mean $\langle\mathsf Q\rangle$, which is reported separately (§3 item 4); the five components are then no longer equivalent, so the centred $S_Q(0)$ is a detection statistic rather than exactly $T\chi$. Aligned cells are orthorhombic, so each amplitude has its own reciprocal lattice; the analysis fits $S(\mathbf k)$ of each cell against its own lattice, up to the same $k_{\rm fit}$ (`small_k_limit`), not against the undeformed wavevectors $F^{\mathsf T}\mathbf k$.

**Reference data.** The entangled reference trajectories do not exist yet; Sam will generate them later. Nothing before WP10 may depend on them: development and testing use synthetic fixtures (Section 7.1) and short brute-force melts produced by WP7. The literature provides MSID and $R_g$ targets but **no** published $X_Q$; the equilibrium baseline for $X_Q$ is generated in this work.

**Out of scope.** Chemically specific DVOCB($n$) systems are excluded. Viscoelastic/Green–Kubo properties and concurrent CPU-simulation/GPU-analysis scheduling are stretch goals (Section 8).

## 5. Software architecture

### 5.1 What `heteromorph.Ensemble` provides and where it falls short

Audited at `heteromorph` v0.9.0 (commit `3abe3ca`).

| Property of `Ensemble` | Consequence here |
|---|---|
| Holds `Microstructure` realizations; the only abstract member is `domain` | A polymer frame type is admissible with no change to `Ensemble` |
| `evaluate(observable, execution=..., retain_samples=..., random_seed=...)` returns mean, sample standard deviation, and standard error; checks per-realization compatibility; records provenance | Reuse as is |
| Uncertainty assumes **independent realizations** | Correct across replicas, **wrong across frames of one trajectory**. An `Ensemble` must never be built from frames of the same run |
| No time axis | Need a trajectory type and a time-resolved evaluation |
| Every realization held in memory; no lazy source | $16\times10^3$ frames $\times5\times10^4$ beads $\approx 19$ GB in float64. Need lazy, picklable frame handles |
| Observable contract `f(realization, *, threads, **params) -> ObservableResult` | Fits single-frame observables; window observables (fluctuations, MSD) need a window realization |
| `ExecutionPolicy`: only `serial` and `outer` (process pool) are implemented | Fine for CPU. GPU observables must run `serial` to avoid device contention |
| `PointConfiguration(cell, positions, radii, species)`; no topology, images, or velocities | Subclass it |
| `structure_factor`, `pair_correlation` exist for `PointConfiguration` | Monomer $S(q)$ built on code ported from heteromorph (`reciprocal.py`); $g(r)$ written fresh instead (see below). Both can double as CPU oracles for GPU kernels |
| No license selected upstream | Sam maintains both repositories; this repo is MIT-licensed |

**Rewrite (decided, implemented in WP0–WP3).** `heteromorph` is neither a dependency nor vendored. The needed logic was rewritten into first-class `polyequil` modules, each naming its heteromorph source in its module docstring:

| `polyequil` module | heteromorph source | Change |
|---|---|---|
| `errors` | `errors` | `EnsembleError.task_indices` (a task is a (replica, slice) pair) |
| `_metadata` | `_metadata` | as is, minus `passthrough_types` |
| `results` | `observables` | `ObservableResult`, `SeparableAxes`, `PointSet`; `AffineGrid` dropped until S(q) grids need it |
| `accumulators` | `accumulators` | as is |
| `execution` | `execution` | `serial`/`outer`, then `inner` and the hybrid `outer` with threads per worker (WP14); threadpoolctl required |
| `_randomness` | `ensemble` helpers | per-task streams keyed `spawn_key = (replica, slice)` |
| `box` | `cell`, `domain` | orthorhombic only; closed-form minimum image with the same `+L/2 -> -L/2` tie rule |
| `ensemble` | `ensemble` | `TrajectoryEnsemble` / `TimeResolvedResult` replace `Ensemble` / `EnsembleResult` |

`pair_correlation` is written fresh for orthorhombic boxes (`observables/pair.py`), not ported: a minimum-image pair histogram (since WP14 over a numba cell list, `observables/_pair_kernels.py`) needs nothing beyond `Box` and numba, and a fresh version could be checked against independent references (a brute-force loop, SciPy, MDAnalysis).

### 5.2 Types (object-oriented layer, as implemented)

```
Box                      orthorhombic periodic box: wrap, minimum_image, image_flags
ChainTopology            linear chains: bonds, angles, chain_id, bead_type (canonical, frozen)
                         pairs_at_separation(n), make_whole(positions, box) -> images
ChainConfiguration       one frame: box, positions (as stored), images, topology, step, time,
                         velocities?; unwrapped()
FrameRef                 picklable (path, index) handle; .load() -> ChainConfiguration
TrajectoryWindow         picklable (path, start, stop) handle; .load() -> WindowData
WindowData               stacked (F, n, 3) arrays of one window + images_source
Trajectory               lazy view of one file (header only); frame(i), ref(i), window(t0, t1)
TrajectoryEnsemble       M independent replicas (distinct files, equal topology, distinct seeds)
    .evaluate(obs, times=None, execution=..., retain_samples=..., random_seed=...)
    .evaluate_windows(obs, windows=[(t0, t1), ...], ...)        -> TimeResolvedResult
TimeResolvedResult       mean / std / s.e. with a leading time (or window) axis
```

Parallelism: one task per (replica, frame) or (replica, window), executed in slice-major order and reduced per slice across replicas only, so `serial` and `outer` results are bit-identical. Two levels: `outer` runs worker processes, and `threads_per_worker` threads reach each observable as its `threads` argument (`inner`: one task at a time with the whole budget; `outer` with k > 1 threads: the hybrid split), within `workers × threads ≤ total_cpus`. `pair_correlation` uses them in a numba `prange` loop over a cell list, with counts identical for every thread count; native BLAS/OpenMP pools stay at one thread. Storage is the HDF5 schema `polyequil-1` (`polyequil.io.hdf5`; `kg_template-1` files read unchanged); `polyequil.io.lammps` reads data/dump/log files and converts them.

### 5.3 Observables (functional layer)

Pure functions with the heteromorph contract, returning `ObservableResult` with a `convention` that records normalization and estimator.

- Frame: `density` (implemented, `observables/number_density.py`; scalar, or a profile along one axis), `pair_correlation` (implemented, `observables/pair.py`), `structure_factor`, `orientational_structure_factor`, `order_tensor` (implemented, `observables/structure.py`), `msid`, `radius_of_gyration`, `bond_angle_distribution` (implemented, `observables/chain.py`; the angle between bonds or at the vertex, binned in cos or in the angle), `chain_form_factor` (implemented, `observables/chain.py`; the orientationally averaged single-chain $P(q)$ with $P(0)=1$, chains of one length only; test T3 against the exact discrete Debye sums).
- Frame or window: `small_k_limit` (implemented; S0 + a k² fit per replica, weights = shell mode counts, so the across-replica s.e. is honest), `window_mean` (implemented; time average within one replica), `block_average` (implemented, `observables/blocking.py`; Flyvbjerg–Petersen scan with an automatic plateau that raises when there is none, `block_standard_error` for a given number of blocks, and `replica_consistency`, which tests the block errors of independent replicas against their spread), `autocorrelation_time` (implemented, `observables/autocorrelation.py`; integrated autocorrelation time from the replica-averaged autocovariance about the pooled mean, Sokal's window and a delete-one-replica jackknife, with a status that refuses runs too short for their correlation and flags oscillating ones, and the block scan as a cross-check), `msd`, `end_to_end_autocorrelation` (implemented, `observables/dynamics.py`; g1, g2 or g3 of Kremer and Grest and the end-to-end vector autocorrelation at lags on the window's frame grid, uniform or not, averaged over every time origin in one replica, so the error bar comes from replicas; unwrapped with dumped image flags, and windows whose flags were rebuilt from bonds are refused; `msd` also refuses a box that changes between frames, D-155, so NPT windows need a different unwrap, not built), `small_k_scan` (implemented, `observables/extrapolation.py`; S0 and a at several k_fit from one evaluation of the shells at the largest, each row the single fit at its k_fit).
- Derived (act on results, not frames): `density_index`, `orientational_index`, `estimate_from` (implemented, `indices.py`; κ_T and χ are inputs), `normalized_msid`, `wlc_normalized_msid` (implemented, `indices.py`; the normalized MSID and worm-like-chain reference of Metcalfe et al. 2026, Figs. 8–10), `kappa_T_from_response` (implemented, `isothermal_compressibility/estimate.py`), `chi_from_response` (implemented, `orientational_susceptibility/estimate.py`), `paired_estimate`, `centred_orientational_fluctuation` (implemented, `indices.py`; per-parent differences between branches of the same parents, and $S_Q(0)$ about the ensemble mean), `detection_threshold` (implemented, `indices.py`; each level against the reference by a Welch t test at the normal tail beyond z, λ* read off the tested amplitudes as the start of the detected tail, NaN where the λ = 0 control fires; unpaired, so an error the two sides share, such as one measured response in indices, would be counted twice, D-060), `paired_detection` (implemented, `artifact_response/analysis.py`; the paired form for branches of the same parents: the second λ = 0 branch and every level by `paired_estimate` against the first, with an exact zero reference, so a parent's shared conformation and a shared response cancel and D-060 does not arise), `paired_vector_detection` (prototype, `artifact_response/analysis.py` and `artifact_response/vector.py`; a vector diagnostic such as $g(r)$ scored by the largest paired |t| over its bins at a family-wise level equal to the scalar α, by Bonferroni (default) or exact sign-flip enumeration over parents for $10 \le M \le 20$ at z = 3, which attains the level $\lfloor \alpha n \rfloor / n$ and, on synthetic data, gains power only when many bins move together; λ* by `onset_amplitude`, "any bin detected"; the defaults are provisional), `detectable_effect`, `required_replicas`, `required_window` (implemented, `power_analysis/estimate.py`; the power of that paired test from the noncentral t with M − 1 degrees of freedom at z = `DETECTION_Z`, and the Ornstein–Uhlenbeck window variance and branched-pair σ_d that move a measured σ_d to another window), `small_k_sensitivity` (implemented, `observables/extrapolation.py`; the paired per-replica shift of S0 from the smallest k_fit, flagged at `DETECTION_Z`), `crossing_time` (implemented, `observables/relaxation.py`; per-replica level crossing interpolated inside its bracket, never extrapolated, with a status and a bound when a curve does not cross), `chain_relaxation_time` and `end_to_end_relaxation_time` (implemented, `observables/relaxation.py`; τ\* where g3 reaches ⟨R_g²⟩ and τ_ee where C_ee falls to 1/e, read from `evaluate_windows` results), `relaxation_time_scaling` (implemented, `observables/relaxation.py`; ν of τ ∝ N^ν against the Rouse 2), `rouse_end_to_end_autocorrelation` (implemented, `observables/relaxation.py`; the exact C_ee of a discrete Rouse chain).
- Analysis of the branched runs: `analyse` (implemented, `artifact_response/analysis.py`; reads the run driver's `artifacts.json`, refuses files out of parent order or outside `<branch>/<parent>/`, differing frame grids, and options the set cannot take (`check_analysis_options`, which `polyequil-artifacts` also runs on its planned frame grid before any run: a window without a frame, containing $t=0$, sharing a frame or after the production, a separation too long, $k_{\rm fit}$ below two shells), and writes `detection.json`: per operator, window and diagnostic ($S_0$, centred $S_Q(0)$, the signed order $q_{aa}$ along the align axis, MSID at a short $n$ and at $N-1$, $R_g^2$, pressure where logs exist) the paired differences, scores and λ* with a status, or the status `not_scored` with a reason; the centred $S_Q(0)$ has its paired error corrected for the shared $\langle\mathsf Q\rangle$ and needs $M\ge3$, and $q_{aa}$ is scored for `align` only; $|\langle\mathsf q\rangle|^2$ is reported with a jackknife error; $X_\rho$ and $X_Q$ are aliases of $S_0$ and $S_Q(0)$, density is constant by construction; $g(r)$ is scored on request by the max-|t| rule (`paired_vector_detection`; prototype, opt-in `--g-r R_MAX N_BINS`, bins with fewer than `ARTIFACT_G_R_MIN_PAIRS` pairs per frame in `zero0` excluded, `r_max` checked against the most aligned cell; below about $M=10$ the critical $|t|$ is so large that an undetected $g(r)$ cannot test H1, and `detection.json` reports the smallest detectable per-bin difference)).
- Artifact operators (act on frames and return frames, not `ObservableResult`): `align`, `stiffen` (implemented, `artifacts.py`; §4).

### 5.4 Backends, I/O, simulation

- **Backends.** One array-namespace switch (`numpy` | `cupy`) for three kernels: direct $S(\mathbf q)$ sum, pair histogram, $\mathsf Q$ accumulation. GPU results must match CPU to a stated tolerance. GitHub Actions has no GPU: GPU tests carry a marker and run on Della by a documented manual command. (Implemented in `polyequil.backends` for the $S(\mathbf q)$ sum and $\mathsf Q$, with CuPy imported lazily and a NumPy stand-in that drives the device path in CI; the pair histogram is a follow-up so that it lands after the inner-thread work on `pair.py`. Tolerance: `conventions.GPU_TOLERANCE`, proposed and not yet measured, D-260.)
- **I/O.** Readers for LAMMPS data files (topology) and dump files (frames); canonical on-disk store is chunked HDF5, one file per trajectory, with frame-level random access.
- **Simulation.** LAMMPS input generators for the Section 4 matrix and SLURM submission for Della. *Implemented (WP10, `polyequil.study`, command `polyequil-study`):* a study file (TOML) names the cells; each run set gets a melt job and one job per later stage and temperature, depending on it by job id; resubmission skips what is done or queued; the Princeton example's cluster facts are placeholders. The commands that run LAMMPS share their seeds, command lines, option records and output lock (`polyequil._run`); the response commands (`polyequil-kappa-t`, `polyequil-chi`), the artifact branches (`polyequil-artifacts`) and the dense continuations of the power analysis (`polyequil-power-analysis`, read by `polyequil-power-analyse`) start from finished run sets (`polyequil.melts.runset`); `polyequil-artifacts-analyse` scores a branched set (`detection.json`), which `polyequil-artifacts --window --k-fit` also does once its manifest is written. The aligning field has no stock LAMMPS equivalent: a small C++ `fix` (implemented, `orientational_susceptibility/fix_orient_field`; the project's compiled-language component), prototyped and cross-checked against the same field in Python (`fix python/invoke`, which runs from a stock LAMMPS executable; `orientational_susceptibility/field.py`). The fix's per-segment arithmetic is a LAMMPS-free C++ kernel with a C ABI (`fix_orient_field/orient_kernel.cpp`), which `orientational_susceptibility/native.py` compiles on demand and calls through `ctypes`, so CI checks the C++ against `field.py` without LAMMPS; the wheel stays pure Python.
- **Tooling.** `uv`, `src/` layout, Python $\geq3.11$, NumPy $\geq2$, h5py, threadpoolctl, SciPy, numba (the runtime dependencies and groups as built: `docs/dev/style.md` §6); `ruff`, `mypy --strict`, `pytest` + Hypothesis; Sphinx (MyST, autodoc, furo); GitHub Actions for lint, types, CPU tests, docs build.

## 6. Work packages

Written to be dispatched to agents. Each lists dependencies and an acceptance test. WP0 fixes the interfaces all others code against, so it lands first and alone.

| WP | Scope | Depends on | Acceptance |
|---|---|---|---|
| **0 Scaffold + interfaces** | Repo, `uv` project, CI, heteromorph logic rewritten into `polyequil` (§5.1) | — | CI green (ruff, mypy --strict, pytest); **done** together with WP1–WP3 |
| **1 Topology + configuration** | `ChainTopology`, `ChainConfiguration`, unwrapping | 0 | Property tests: unwrap∘wrap identity; `pairs_at_separation` count $=\sum_c (N_c-n)$; chains whole across boundaries |
| **2 I/O + storage** | LAMMPS readers, HDF5 store, `FrameRef`, `Trajectory` | 1 | Round-trip is bit-exact; a 10 GB trajectory is opened and one frame read in bounded memory |
| **3 Trajectory ensemble** | `TrajectoryWindow`, `TrajectoryEnsemble`, `TimeResolvedResult` | 1, 2 | Matches a hand-rolled NumPy mean/SE on synthetic data; refuses mismatched time grids; refuses same-run frames in one ensemble |
| **4 Local observables** | MSID, $R_g$, $g(r)$, density, angle distribution | 1 | Analytic tests T1–T4 (Section 7.1) |
| **5 Global observables** | $S(q)$ + extrapolation, $\mathsf Q$ fluctuation, indices, block averaging | 1, 3 | Analytic tests T5–T8 |
| **6 GPU backend** | CuPy kernels behind the namespace switch | 4, 5 | CPU/GPU agreement to tolerance; benchmark table (speedup versus $N$, $N_q$) |
| **7 Simulation layer** | LAMMPS generators, C++ aligning-field `fix`, SLURM templates (implemented: `polyequil.study`, `polyequil-study`), $\kappa_T$ and $\chi$ protocols | 0 | Test T8 end-to-end in LAMMPS; C++ fix matches Python callback forces to round-off; energy conserved in NVE with field on |
| **8 Artifacts + detection** | Artifact operators (implemented: `align`, `stiffen`), $\lambda^*$ estimator, centred $S_Q(0)$ and paired estimates, the run-set command that branches, relaxes and produces (implemented: `polyequil-artifacts`), and the analysis of the branched runs (`artifact_response.analysis`: paired scores and λ* per window, `detection.json`) | 1, 5, 7 | $\lambda=0$ leaves configuration unchanged; density preserved to round-off; false-positive rate at $\lambda=0$ consistent with $z$ (second $\lambda=0$ branch) |
| **9 Pilot** | Fix all **[PILOT]** values; measure decorrelation times; power analysis for $M$ and window length (implemented: the dense continuation, `polyequil-power-analysis`, and its report, `polyequil-power-analyse`: τ_int, σ and the detectable effect per diagnostic in `power.json`, from a measured σ_d of `detection.json` where given; chain-scale τ_int, σ and the model from the parents' productions over a recorded window [t_eq, t1] with `--parents-from DIR --parent-window T_EQ T1` where the continuation does not resolve it, modelled only for windows on the parents' frame grid; the 20000 τ N = 50 productions are still too short to resolve it, D-165 partially fixed) | 4, 5, 7 | Short report with chosen parameters and predicted error bars |
| **10 Production + analysis** | Run the matrix (the study file and job scripts: `polyequil-study`); evaluate H1–H4 | 9, 8, reference trajectories | Figures: diagnostics versus $t$; $\lambda^*$ versus stiffness; packaged reference dataset |
| **11 Docs + release** | Sphinx site, tutorial notebook (implemented: `examples/tutorial.ipynb`, run by `tests/test_tutorial.py`), reference-data loader (implemented: `polyequil.reference`; the N = 50 sets are registered but not distributed yet) | all | Fresh-clone install and tutorial run from the docs alone |
| **12 Atomistic mapping** | `polyequil.io.atomistic`: DCD + PDB and LAMMPS `full` data/dump readers; atoms mapped to monomer beads by a repeat-unit SMILES (`*` attachment points, atom-map numbers select bead atoms; RDKit optional extra `polyequil[atomistic]`); end groups identified, recorded, and excluded; `real` units on files and results | 1, 2 | Hand-built PS/PBD chains map to exact mass-weighted monomer centres; GAMERS output converts and `TrajectoryEnsemble` evaluates it; unmatched atoms raise |
| **13 Plotting style** | `polyequil.plotting`: one house style for every figure: a palette built only from the blue_orange gradient, a matplotlib style sheet, and a bundled free Helvetica clone (TeX Gyre Heros); matplotlib as the optional extra `polyequil[plot]` | 0 | Line colors stay distinguishable under simulated colour blindness (OKLab ΔE checked in tests); figures render to PNG, PDF and SVG without missing glyphs; importing the module changes no matplotlib settings |

WPs 1–2, 4, and 7 can start in parallel once WP0 merges; 3 and 5 follow; 6 and 8 follow those. Suggested ownership: Sam — 0, 3, 5, 8, reference trajectories; Andrea — 7, 9, 10; Hong-Ye — 2, 6, CI/docs; 1 and 4 shared. WPs 0–9, 11, and 12 do not need the reference trajectories. WP12 (Andrea) lets atomistic trajectories, such as GAMERS output, be compared at the monomer level.

**Status on `main`** (12/2026; pull request numbers in brackets). This table is the record of what is built; the "(implemented ...)" notes elsewhere in this document give the detail. Code is listed only once it is merged. Built means merged with its tests, not accepted: the `lammps`-marked tests (the WP7 acceptance tests among them) run only where LAMMPS is installed, not in CI, and no row has been run on production data (WP9, WP10).

| WP | Built on `main` | Not built |
|---|---|---|
| 0 | `uv` project, CI (lint, types, tests with coverage, docs build), heteromorph logic rewritten (#1, #3, #4) | — |
| 1 | `ChainTopology`, `ChainConfiguration`, unwrapping (#1) | — |
| 2 | `polyequil.io.hdf5`, `polyequil.io.lammps`, `FrameRef`, `Trajectory` (#1) | — |
| 3 | `TrajectoryWindow`, `TrajectoryEnsemble`, `TimeResolvedResult` (#1); value equality of the result types (#44) | — |
| 4 | `radius_of_gyration` (#1), `msid` (#11), `normalized_msid` and `wlc_normalized_msid` (#13, #14), `pair_correlation` (#16), `density` and `bond_angle_distribution` (#34), `chain_form_factor` (#62) | — |
| 5 | `structure_factor`, `orientational_structure_factor` (every shell, $k=0$ included), `order_tensor`, `small_k_limit`, the indices (#2); `block_average`, `block_standard_error`, `replica_consistency` (#36); `msd` and `end_to_end_autocorrelation` (#47); `small_k_scan`, `small_k_sensitivity`, `crossing_time`, `chain_relaxation_time`, `end_to_end_relaxation_time`, `relaxation_time_scaling`, `rouse_end_to_end_autocorrelation` (#52) | — |
| 6 | `polyequil.backends` (`array_namespace`, `to_numpy`, `BackendUnavailableError`) and `backend=` on `structure_factor`, `orientational_structure_factor`, `order_tensor` and `collective_amplitudes`: the direct $S(\mathbf q)$ sum and the $\mathsf Q$ accumulation; the device path is tested in CI with a NumPy stand-in (#67); the benchmark harness, `benchmarks/bench_kernels.py`, and the CPU benchmark table versus $N$ and $N_q$, g(r) before and after #68 with its thread scaling, and a profile of `polyequil diagnose`, `docs/benchmarks.md` (#73) | **pending device run**: the `gpu` tests have not run on a device, so the CPU/GPU tolerance is unmeasured (D-260) and the GPU column of the benchmark table is empty (not run: no CUDA device here; the Della command is in `docs/benchmarks.md`); the pair-histogram kernel; no `cuda` extra (D-262) |
| 7 | the melt driver and its three models, `polyequil-kg`, `polyequil-grest`, `polyequil-hsu-kremer` (#20, #21, #24–#26, #28–#30); $\kappa_T$ as a response, `polyequil-kappa-t` and `kappa_T_from_response` (#22, #31, #33); $\chi$ as a response with the C++ aligning-field `fix` and its Python counterpart, `polyequil-chi` (#23, #32); strict JSON records and output locks (#43); the dense continuation of finished run sets, `polyequil-power-analysis` (#46); SLURM job scripts with dependencies, `polyequil-study` (#49); separate glassy and late-window $\kappa_T$ below $T_g$ and the NPT volume-fluctuation cross-check (§3 item 3; prototype, #59) | pilots of the [PILOT] defaults: the glassy window near and below $T_g$ for each model, the minimum of four parents for a verdict, and the NPT defaults (blocks, bias threshold, barostat damping, timestep) |
| 8 | `detection_threshold` (#37), `align` and `stiffen` (#38), `paired_estimate` and `centred_orientational_fluctuation` (#40), `polyequil-artifacts` (#41), `paired_detection`, `analyse` and `polyequil-artifacts-analyse` (#42); $g(r)$ in the analysis of the branched runs by the max-|t| vector rule, `paired_vector_detection` (prototype, #58) | the science decisions behind the vector rule's provisional defaults (rule, multiplicity correction, bin mask, which pairs $g(r)$ counts) |
| 9 | the dense continuation, `polyequil-power-analysis` (#46); `autocorrelation_time` and the power helpers `detectable_effect`, `required_replicas`, `required_window` (#48); the report of the decorrelation times and detectable effects on the dense continuations, `polyequil-power-analyse` (#51), with the chain-scale τ_int from the parent productions, `--parents-from` (#60) | the **[PILOT]** values, the measured decorrelation times, $M$ and window length chosen, the report |
| 10 | the study matrix as SLURM jobs, `polyequil-study` (#49) | running the production matrix, the evaluation of H1–H4 and its figures, the packaged reference dataset |
| 11 | Sphinx site published to GitHub Pages (#3, #15), docstrings with doctests (#6, #17), examples (#18, #27), README (#35), `polyequil.reference` and the tutorial notebook (#45) | distribution of the $N=50$ reference sets (registered, `url=None`, $t_{\rm eq}$ provisional) |
| 12 | `polyequil.io.atomistic` (#12) | — |
| 13 | `polyequil.plotting` (#19) | — |

Outside the work packages: the dilute WCA fluid against its virial equation of state (§7.1, T9) is built in WP7, as a prototype. Of the stretch goals (§8), (1) on-the-fly evaluation is not built; (2) is built: `msd` and `end_to_end_autocorrelation` (#47), τ\* and τ_ee by `crossing_time` with a status when the curve does not cross, and the Rouse check as the N² scaling of the times and the exact discrete Rouse C_ee (#52); a test of g1 ∝ t^{1/2} is not built because the exact Rouse chain itself shows a local slope of 0.53–0.57 at N = 50; (3) $S_Q(q)$ at $q>0$ is built: `orientational_structure_factor` returns every shell (#2).

## 7. Validation

### 7.1 Analytic tests

| ID | System | Exact result |
|---|---|---|
| T1 | Ideal gas (Poisson points) | $g(r)=1$, $S(q)=1$ |
| T2 | Perfect lattice | Bragg peaks at reciprocal-lattice vectors, zero elsewhere |
| T3 | Ideal Gaussian chains | MSID $\langle R^2(n)\rangle = n b^2$; Debye form factor |
| T4 | Freely rotating chains | Closed-form MSID in $\langle\cos\theta\rangle$; correct $C_\infty$ |
| T5 | Independent isotropic unit vectors | $\langle\mathsf Q{:}\mathsf Q\rangle/N_b = 2/3$; $\langle P_2^2\rangle = 1/5$; $\langle\mathsf Q\rangle=0$ |
| T6 | Synthetic $S(q)=S_0+aq^2$ data with exponential noise | Extrapolation recovers $S_0$ within the reported interval at nominal coverage |
| T7 | Correlated AR(1) series | Block averaging recovers the known standard error |
| T8 | Non-interacting rods in the aligning field | $\langle P_2\rangle = a/5 + a^2/35 - a^3/175 + O(a^4)$, $a=\beta h$, hence $X_Q=0$ |
| T9 | Dilute WCA fluid (prototype) | $P$, $\kappa_T$ and $S(0)$ from the virial series to $B_3$; hence $X_\rho=0$ |

T8 is the end-to-end proof that the fluctuation and response pipelines agree before either is trusted on a melt. T9 is the analogous density check, a dilute WCA fluid against its virial equation of state. *Implemented as a prototype (WP7, `polyequil.isothermal_compressibility.virial` and `wca_fluid.in`, run by the `lammps`- and `slow`-marked test `test_T9_…` of `tests/test_virial.py`):* $B_2$ and $B_3$ of the WCA Mayer function by Gauss–Legendre quadrature, validated for $10^{-3}\le T\le10^6$ ($B_2=2.2047\,\sigma^3$, $B_3=3.01146\,\sigma^6$ at $T=1$; hard spheres, the square well, adaptive quadrature and the Fourier route check them), $B_4=2.968\pm0.004\,\sigma^9$ at $T=1$ from a Monte Carlo of its three diagrams (the same code gives the exact hard-sphere $B_4$), and $P=\rho T(1+B_2\rho+B_3\rho^2+B_4\rho^3)$, $\rho T\kappa_T=S(0)=1/(1+2B_2\rho+3B_3\rho^2+4B_4\rho^3)$. The LAMMPS pressure counts $3N-3$ kinetic degrees of freedom, so it is compared with the virial $P$ minus $\rho T/N$ (`lammps_pressure`, `conventions.VIRIAL_CHECK_PRESSURE`). The defaults are provisional: $\rho_0=0.05$, $T=1$ (relative to the ideal gas $B_2$ moves $P$ by 11 % and $\kappa_T$ by 20 %; of $P$, the $B_3$ term is 0.67 % and the $B_4$ term 0.033 %); 1000 atoms; strains $0,\pm5\,\%,\pm10\,\%$; 8 independent replicas per density (40 runs, three minutes), 20 $\tau$ of equilibration and 500 $\tau$ kept ($dt=0.005$, Langevin damping 1); $k_{\rm fit}=1$; acceptance within 4 standard errors across replicas. Each run's pressure is compared with the reference at its own logged temperature, which takes the kinetic noise out of the residual: per density, and pooled over the 40 runs, which resolves 0.01 % of $P$; $K=1/\kappa_T$ is tested as the slope of each replica's residuals, so the 0.24 % bias of the quadratic fit of `KAPPA_T_RESPONSE` at these strains cancels. The fixed numbers at $T=1$: $\kappa_T=16.089$ to $B_3$, 16.070 to $B_4$, 16.045 expected from the quadratic fit of the logged pressures (ideal gas: 20); $S(0)=0.8045$ to $B_3$, 0.8035 to $B_4$. What T9 cannot see: $X_\rho$ is resolved to about $\pm0.013$, so a disagreement of the two pipelines below about 5 % at 4 standard errors; the $B_3$ term of $S(0)$ (1.8 %) is 1.5 standard errors of the $S$ channel; $X_\rho$ uses the measured $\kappa_T$, 0.24 % low from the fit, a bias of $+0.0024$ (0.2 standard errors); and at fixed $N$ the pair term counts $N(N-1)/2$ pairs, $B_2\to B_2(1-1/N)$, 0.01 % of $P$, below the resolution. On the laptop (40 runs, about three minutes; the seeds are fixed, so a rerun repeats them): the pressure residuals are within 0.8 standard errors at every density and $-0.4$ pooled, 570 to 720 from the ideal gas; the residual slope of $K$ is $(0.4\pm4.2)\times10^{-5}$, an error of 0.07 % of $K$; $\kappa_T=16.08\pm0.03$ (133 standard errors from the ideal gas); $S(0)=0.818\pm0.010$ against 0.8035 (+1.4 standard errors, 17.6 from the ideal gas); $X_\rho=0.017\pm0.013$. On the same runs the check rejects the reference without the $3N-3$ term (pooled $-12.6$), with $B_2$ 1 % high ($-13.7$) or without $B_4$ ($+4.1$).

### 7.2 Process

Every defect is logged in `DEFECTS.md` when found, and every fix lands with a regression test that failed first. Observables carry Hypothesis property tests for the invariances they must respect (translation, periodic image shifts, bead relabelling within the topology, rotation for scalar outputs).

### 7.3 Decisions

| # | Decision | Status |
|---|---|---|
| D1 | How to consume heteromorph | **Settled:** rewrite into `polyequil` (§5.1), no dependency, no vendored copy; Sam maintains both repositories |
| D2 | DVOCB($n$) systems | **Settled:** out of scope |
| D3 | Reference trajectories | **Settled:** do not exist yet; Sam generates them later; only WP10 depends on them |
| D4 | Schedule | **Settled:** work packages are ordered by dependency, not dated |
| D5 | Package and repo name | **Settled:** `polyequil` |
| D6 | Trajectory store | Default HDF5 (`h5py`) |
| D7 | License for this repo | **Settled:** MIT (`LICENSE`) |

### 7.4 Known limitations

Open questions from the Stage 2 science review (December 2026), left to the maintainer. None is a wrong formula; each bounds how far a printed number or its error bar can be trusted.

- **Error bars at small M.** `Estimate` carries no degrees of freedom, so ±1 standard error is read as a normal interval even at M = 3, where the replica standard error itself scatters by about 50 % ($1/\sqrt{2(M-1)}$). There is no minimum M for an absolute index, and `replica_consistency` tests only the upper tail, so an error bar that is too small passes. On `trajectories/ex` the replica error of $S_Q(0)$ is 2 to 4 times smaller than the error from its uncorrelated frames. Even the corrected error of the centred $S_Q(0)$ (D-341) leaves a 95 % $t$ interval covering 0.91–0.93 at M = 3–16, because the estimate is a scaled $\chi^2$. Carrying degrees of freedom and using $t$ quantiles, a minimum M, and a cross-check against the within-replica block error are the candidate remedies.
- **One-sample test with few modes.** With the noise of three Fourier modes in one frame, the one-sample test of $X=0$ fires at 0.6–0.9 % for M = 4–16 (0.44 % at M = 3) against a nominal 0.27 %; the paired and Welch tests keep their level (`tests/test_indices.py`). A minimum window for an absolute index is not set.
- **Which $S_Q(0)$ enters $X_Q$.** The direct $k=0$ value and the $k\to0$ extrapolation of $S_Q(k>0)$ differ on `trajectories/ex` (0.165–0.167 against 0.180–0.186) by 1.8 to 3 standard errors, depending on which error is used. The review argues for the direct value, because $\chi$ is measured in a uniform field at constant box shape.
- **Centred or uncentred $S_Q$.** Out of equilibrium the uncentred $S_Q(0)$ grows with system size as $N_{\rm seg}|\langle\mathsf q\rangle|^2$; the centred one (`centred_orientational_fluctuation`) does not. Which is the default for $X_Q$ is open.
- **Nominal or measured temperature.** Both indices use the thermostat's target $T$. The measured kinetic $T$ is 1.0004 on the reference set, and the configurational $T$ of a Langevin melt differs from the target at order $dt^2$; a short scan in $dt$ would size the effect.
- **$\chi$ field strengths and parents.** The default field strengths were tuned for independent rods; on stiff chains the pilot's response curvature is 0.16–0.40 against $\chi = 0.32$, and the pilot had 2 parents per direction with a response still drifting by about 10 %. No minimum parent count per direction is enforced.
- **λ\*.** In the detection the response cancels, so λ\* measures a change in the fluctuation side, not a violation of the fluctuation–response relation; and there is no family-wise correction across diagnostics and windows.

## 8. Risks and stretch goals

| Risk | Mitigation |
|---|---|
| $X_\rho$ is null everywhere in the melt (H3) | Stated as a hypothesis; near-$T_g$ state point included; $X_Q$ is the primary channel |
| Low-$q$ noise swamps $X_\rho(t)$ | Power analysis in WP9 sets $M$ and window before production |
| $\chi$ unobtainable for entangled chains | Short-chain series + extrapolation; reference-melt $S_Q(0)$ as baseline (§3 item 8) |
| Stiff melts order nematically | Stiffness ceiling fixed in the pilot |
| Rewritten code diverges from heteromorph fixes | Each module names its heteromorph source; port relevant upstream fixes by hand |
| Reference trajectories arrive late | Only WP10 depends on them; everything else runs on synthetic and short brute-force data |
| Scope | Out-of-scope list in §4; WP6 and the stiffness operator (`stiffen`) are the first to cut |

**Stretch goals**, in priority order: (1) on-the-fly evaluation by driving LAMMPS in chunks from Python and analysing each chunk as it lands; (2) MSD and time-correlation observables (implemented, §5.3: MSD and the end-to-end autocorrelation; the relaxation times read from them, g3(τ*) = ⟨R_g²⟩ and C_ee(τ_ee) = 1/e, by `crossing_time` with a status when the curve does not cross; the Rouse check as the N² scaling of the times and the exact discrete Rouse C_ee; a test of g1 ∝ t^{1/2} is not built because the exact Rouse chain itself shows a slope of 0.53–0.57 at N = 50); (3) spatially resolved $S_Q(q)$ at $q>0$ (implemented: `orientational_structure_factor` returns every shell, §3 item 4).

## 9. Changes from the draft

| Draft | Problem | Revision |
|---|---|---|
| "Understand the temporal evolution of diagnostics" | No falsifiable claim; the actual questions were struck out | H1–H3 and an operational sensitivity $\lambda^*$ (§2) |
| $S(q\to0)=\rho k_BT\kappa_T$ stated bare | $S(0)\equiv0$ at fixed $N$; no extrapolation, error model, or independent $\kappa_T$ | §3 items 1–3 |
| $S_\chi(q\to0)=\rho k_BT\chi$ | Order parameter, field, and normalization undefined; two inconsistent forms | §1 table, §3 items 4–7 |
| Response measurement assumed available | Not for entangled chains; not in a nematic phase | §3 items 8–9 |
| "Compare our results to the literature" | No literature values exist for the orientational index | Reference baseline generated here (§4) |
| Artifacts "of controlled amplitude" | Operators and control undefined | §4 |
| No system sizes, state points, replica counts | Cannot cost or schedule | §4 defaults + pilot WP9 |
| "21-step [...]" | Missing citation | Abbott et al. (already in the reference list) |
| "Nonequilibrium index" used, Hopkins et al. struck | Uncited central concept | Reference restored |
| Content items 3–4 (viscoelasticity; CPU/GPU concurrency) | Scope creep; item 4 self-described as too hard; duplicate numbering; empty "P:" placeholders | Stretch goals |
| DVOCB($n$) systems | Undefined; atomistic scope | Excluded |
| Use `Ensemble` from heteromorph | No time axis, in-memory only, independence assumption, no topology | Rewritten and adapted into `polyequil` (§5.1–5.2) |
| "Interchangeable CPU and GPU backends" | No kernels named; CI cannot test GPU | §5.4 |
| Embedded-Python LAMMPS; C/C++ "if needed" | Aligning field has no stock implementation | C++ `fix` in WP7 |
| Cython for compiled kernels | A compiled extension needs a compiled build backend and platform wheels | numba for the Python kernels; C++ for the LAMMPS fix, whose per-segment kernel Python calls through `ctypes` (WP7) |
| "Develop a unit testing framework" | Reinvents `pytest` | `pytest` + Hypothesis; analytic tests T1–T8 |
| No milestones or ownership | Not dispatchable | §6 |
| "repetition time scales as N3" | Typo | Reptation time $\sim N^{3}$ (experimentally $\approx N^{3.4}$) |

## References

Carried over from the draft:

- R. Auhl, R. Everaers, G. S. Grest, K. Kremer, and S. J. Plimpton, J. Chem. Phys. **119**, 12718 (2003) (the draft gave only the issue number, 24; page number from memory — verify).
- L. J. Abbott, K. E. Hart, and C. M. Colina, Theor. Chem. Acc. **132**, 1334 (2013).
- A. B. Hopkins, F. H. Stillinger, and S. Torquato, Phys. Rev. E **86**, 021505 (2012).
- J. K. Metcalfe, R. J. Szukalo, and M. A. Webb, J. Chem. Theory Comput. **22**, 441–455 (2026), doi:[10.1021/acs.jctc.5c01332](https://doi.org/10.1021/acs.jctc.5c01332); <https://github.com/webbtheosim/GAMERS>.
- M. J. Abraham *et al.*, SoftwareX **1–2**, 19 (2015).
- D. Chandler, *Introduction to Modern Statistical Mechanics* (Oxford, 1987).
- R. Zwanzig, *Nonequilibrium Statistical Mechanics* (Oxford, 2001).

Added for the attractive models and the near-$T_g$ tests:

- G. S. Grest, J. Chem. Phys. **145**, 141101 (2016) — Kremer–Grest with attractive LJ ($r_c=2.5\,\sigma$).
- H.-P. Hsu and K. Kremer, J. Chem. Phys. **150**, 091101 (2019) — bead–spring model for the glass transition.
- C. Bennemann, W. Paul, K. Binder, and B. Dünweg, Phys. Rev. E **57**, 843 (1998) — attractive bead–spring glass former; cavitation at fixed density.
- É. Marcotte, F. H. Stillinger, and S. Torquato, J. Chem. Phys. **138**, 12A508 (2013) — $X$ on cooling through the glass transition.
- A. Ikeda and L. Berthier, Phys. Rev. E **92**, 012309 (2015) — frozen and thermal parts of $S(k)$ in a solid.

Added here from memory — **verify each before submission**:

- K. Kremer and G. S. Grest, J. Chem. Phys. **92**, 5057 (1990) — the model.
- R. Everaers *et al.*, Macromolecules **53**, 1901 (2020) — Kuhn-scale mapping of Kremer–Grest stiffness to commodity polymers.
- P. G. de Gennes and J. Prost, *The Physics of Liquid Crystals* (Oxford, 1993) — orientational susceptibility.
- A reference for the isotropic–nematic transition of semiflexible bead–spring melts (e.g. Faller, Kolb, and Müller-Plathe, 1999) — to be located.
