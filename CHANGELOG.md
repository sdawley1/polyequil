# Changelog

All notable changes to `polyequil` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Every pull request
adds a line under **Unreleased**; a release renames that section to the new
version and date.

## [Unreleased]

### Added

- `polyequil.isothermal_compressibility` and the `polyequil-kappa-t` command:
  kappa_T of finished Kremer-Grest run sets, measured as a response. Short NVT
  runs at rho0 (1 + eps), eps = 0, ±1 % and ±2 %, branch off each replica's
  frames at three ages by default (first, logarithmic middle, last; `--ages`
  takes any times); kappa_T = 1 / K from a quadratic fit of P against
  ln(rho / rho0), with the error bar from the spread across replicas, reported
  per age and pooled over the ages together with a paired t test of whether
  the ages agree. The pooled `Estimate` is the `kappa_t` input of
  `density_index` (WP7, #22).
- `polyequil.plotting`: a house figure style. `use()` applies a matplotlib
  style sheet, a palette built only from the blue_orange gradient (a four-color
  line cycle that stays distinguishable for colour-blind readers, one-hue blue
  and orange ramps, a diverging map), and TeX Gyre Heros, a bundled free
  Helvetica clone; matplotlib as the optional extra `polyequil[plot]` (WP13, #19).
- `examples/check_equilibration.py`: loads the reference replicas, evaluates
  R_g^2 over time and <R^2(n)>/n over early, middle and late windows with
  error bars across replicas, and saves a figure; `examples/README.md`
  explains the result, and `tests/test_examples.py` runs it in CI
  (matplotlib joins the `dev` group) (WP11).
- `polyequil.io.atomistic`: all-atom DCD + PDB and LAMMPS `full` data + dump
  trajectories mapped to one bead per monomer (mass-weighted centre of the atoms
  chosen by atom-map numbers in a repeat-unit SMILES); end groups identified,
  recorded, and excluded; RDKit as the optional extra `polyequil[atomistic]`
  (WP12, #12).
- A `units` attribute on frames, windows, and files (`"lj"`, the default, or
  `"real"`); results are labelled in the frame's units and `TrajectoryEnsemble`
  refuses replicas in different units (WP12, #12).

- The public observables are importable from `polyequil.observables`
  (e.g. `from polyequil.observables import structure_factor`); the submodule
  paths still work (WP11, #9).
- `msid`, the mean-squared internal distance <R^2(n)> at each bond separation,
  averaged with equal weight per same-chain pair (WP4, #11).
- `normalized_msid` and `wlc_normalized_msid` in `polyequil.indices`: the MSID
  as x = n l / l_K and y = <R^2(n)> / (n l l_K), and the worm-like-chain
  reference y = 1 - (1 - exp(-2x)) / (2x), as plotted by Metcalfe et al.
  (2026, Figs. 8-10); numerically stable for every x >= 0 (WP4, #13).
- Full NumPy-style docstrings, with runnable examples, for `Box.from_bounds`,
  `Box.wrap` and `Box.minimum_image`; CI now publishes the built HTML site to
  GitHub Pages from `main` and uploads it as the `polyequil-docs-html` artifact
  on every run (WP11).
- `pair_correlation`, the monomer-monomer pair correlation function g(r) of one
  frame (all pairs of distinct monomers, minimum image, normalized by the
  frame's own volume and bead count), with MDAnalysis as a dev-only test oracle
  (WP4, #16).
- Full NumPy-style docstrings (parameters, returns, raises, and a runnable
  example) for the remaining user-facing entry points:
  `TrajectoryEnsemble.evaluate` and `evaluate_windows`, `TimeResolvedResult`,
  `ExecutionPolicy`, `Estimate`, `estimate_from`, `orientational_index`,
  `convert_lammps`, `MonomerMapping`, `Trajectory` and `Trajectory.window`; a
  test keeps every function the README and examples call fully documented
  (WP11).
- `polyequil.kg` and the `polyequil-kg` command: build and run ensembles of
  Kremer-Grest melts with LAMMPS. Starting cells are freely jointed or
  Kuhn-length random walks (`build_melt`), optionally pre-packed by the method
  of Auhl et al. 2003 or by our own take on the idea of the GAMERS code's
  pre-packing (`prepack`); the preparation protocol is a fast push-off,
  energy minimization alone, the 21-step compression scheme of Larsen et al.
  2011 in Kremer-Grest units, the force-capped protocols of Svaneborg et al.
  2016 and of GAMERS (Metcalfe, Szukalo and Webb 2026, implemented from the
  paper's description), or the slow push-off of Auhl et al. 2003, followed by
  one shared production stage
  with checkpoints, from which an interrupted run continues. NumPy, SciPy and
  Numba are now runtime dependencies (WP7, #20).
- `polyequil.kg.build_melt --alignment S`: cells whose bonds start aligned
  along z with bond orientational order S (biased growth for 0 < S < 1,
  straight chains for S = 1), in an orthorhombic box long enough along z that
  no chain meets its own image, and `--max-beads`. Boxes are three lengths
  throughout `polyequil.kg` (`seeds.json` gains `box_lengths`), and
  `21step.in` returns to the density of the cell it is given without
  changing the box shape.
  `polyequil-kg --alignment S` builds such sets, named `..._align<S>...`
  (WP7, #20).
- `polyequil.attractive`: the layer shared by attractive bead-spring models.
  Its driver prepares an ensemble with the unchanged Kremer-Grest pipeline,
  switches the model's interactions on at constant pressure, takes every
  replica through a thermal history (isothermal, quench, continuous cooling
  or stepwise cooling) and runs NVT production at the mean volume of the set,
  so its replicas share one box; stages are resumable and seeds, volumes and
  provenance are recorded. LAMMPS stages: `production.in` (switch-on after any
  Kremer-Grest protocol), `stage.in` (`fix nph` with a Langevin temperature
  ramp and hold, mean volume over the end of the hold), `nvt.in` and
  `resume.in` (production with checkpoints) (WP7). Constant-pressure stages
  are resumable too: `stage.in` writes `stage.checkpoint.<step>.restart`
  every `--checkpoint-steps` steps (new variables `checkpointevery`,
  `resume`, `targetevery`) and the new `stage_resume.in` continues from one
  with the step counter kept, so a cooling ramp goes on at the temperature it
  had reached, with a new Langevin seed recorded under `stage_resumes` in
  seeds.json. No checkpoint is written or accepted inside the averaging
  window, so `volume.txt` is always the mean over all its steps. The
  switch-on has a Langevin seed of its own (`switchseed` in `production.in`,
  `switch_on_langevin_seed` in seeds.json, `switch_on_seed`) instead of the
  preparation protocol's. The module is in the API reference, and the
  commands' `--help` explains the two passes, the histories, failures and the
  constant-pressure trajectory of a quench.
  The production box is computed once per set (`box_edges`, `box_lengths` in
  volumes.json) and passed to `nvt.in` as `boxx`, `boxy`, `boxz`, so the
  replicas' boxes are equal bit for bit and S(k) averages across them
  (D-017). The switch-on reads its damping times as `switchtdamp` and
  `switchpdamp` (and `switchthermo`), which no Kremer-Grest protocol can
  shadow: after `--protocol 21step` its thermostat had damping time 1 (D-016);
  the driver passes and records the damping times (`damping_times` in
  seeds.json). `Model` takes optional `notes`, shown in the command's
  `--help`.

### Fixed

- D-007: `density_index`, `orientational_index`, and `normalized_msid` raise
  `ValidationError` (not a bare `ValueError`/`TypeError`) for a length or
  temperature that is not a real number (WP4, #13).
- D-009: `msid` labels its values in the frame's units (`angstrom^2` for `real`
  frames), not always `sigma^2` (WP4, #16).
- D-012: `polyequil.kg.prepack` records the structure factor of a cell that
  is not cubic in groups of one |q|, split into wavevectors along and across
  z (`q_axial`, `q_transverse`, `n_modes`), and prints the longest wavelength
  across z; the record of a cubic cell is unchanged (WP7, #20).
- D-014: `prepack --method gamers_style` uses probes a sixth of the shortest
  box edge wide, not half of it, for chains longer than the box is wide
  (`build_melt --alignment`); probes of half the width left the density
  fluctuations across the box in place (WP7, #21).

## [0.1.0] - 2026-11-25

First tagged version: the data layer, the structure-factor diagnostics and the
equilibrium indices, with documentation and CI.

### Added

- Trajectory storage and loading (WP0–WP3, #1): orthorhombic `Box`,
  `ChainTopology` and `ChainConfiguration`, an HDF5 store (schema
  `polyequil-1`) with a streaming writer, LAMMPS data/dump/log readers and
  `convert_lammps`, a lazy `Trajectory` with `FrameRef` and `TrajectoryWindow`.
- `TrajectoryEnsemble`, which reduces each time slice across independent
  replicas only, with serial and process-pool execution that give bit-identical
  results (#1).
- `radius_of_gyration`, the first observable (#1).
- Density and orientational structure factors, the small-k extrapolation of
  S(k→0), `window_mean`, and the density and orientational equilibrium indices
  with first-order error propagation (WP5 core, #2).
- Sphinx documentation site with an API reference generated from the
  docstrings, built in CI with warnings as errors (WP11, #3).
- Coverage report in CI (fails below 85% branch coverage); README examples run
  as doctests (#4).
- Runnable `Examples` sections in 19 public docstrings, executed as doctests in
  the default suite and in CI, and a test that fails if a public docstring with
  `Parameters`/`Returns`/`Raises` sections has no example (WP11, #6).
- Pull request and issue templates, and this changelog.

### Changed

- Stricter pytest configuration: `-ra`, `--strict-config`, `--strict-markers`,
  `xfail_strict` and warnings as errors (#4).
- Docstring standard: multi-section docstrings need an `Examples` section, and
  `Raises` lists every error a caller can trigger, including errors from
  callees (#6).

### Fixed

- D-001: serial execution now caps native BLAS threads, so serial and parallel
  results agree bit for bit (#2).
- D-002: a property test drew subnormal relative errors and failed spuriously
  (#4).
- D-003: the WP5 observables' docstrings now list every error they raise (#6).

[Unreleased]: https://github.com/sdawley1/polyequil/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/sdawley1/polyequil/releases/tag/v0.1.0
