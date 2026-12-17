# Defect log

Entry format and rules: `docs/dev/testing.md` §6. IDs are sequential (D-001, D-002, ...) and never reused; entries are updated, never deleted.

On 2026-12-12 the parallel work packages were given blocks of IDs in advance (D-095 to D-184 in blocks of ten, and D-185 to D-199 for defects found in review), so the log has gaps that are not deleted entries. Reserved and unused: D-103–D-104, D-113–D-114, D-136–D-144, D-151–D-154, D-158–D-164, D-178–D-184 and D-188–D-199; the power-analysis command used all of D-165–D-174, none unused. Unused IDs are not back-filled (test names carry the IDs). D-200–D-209 were reserved for the relaxation times and the S0 sensitivity (WP5); unused: D-208–D-209.

D-210–D-214 were reserved for the virial check of the dilute WCA fluid (WP7, test T9); all five are used.

D-215–D-219 were reserved for the χ(N) extrapolation (WP7, P11-B); all five are used.

The vector rule and g(r) in the branched-run analysis (P11-C) were given D-220–D-224 and used all five, for defects found in review.

The glassy and late-window kappa_T and the NPT cross-check (WP7, P11-D) were given D-225 to D-229 in advance; its review needed D-230 to D-232. D-227 to D-232 were all used.

D-230–D-239 were reserved for the open-defect fixes in core, io, docs and execution (WP4, E1); D-230–D-232 went to the glassy κ_T package (P11-D) instead, and E1 used D-233–D-239, all of them.

D-240–D-249 were reserved for the open driver defects (WP4, E2, `wp4-driver-defects`: D-105, D-106, D-107, D-125 and the finished-run rule); used: D-240 to D-246.

D-250–D-254 were reserved for chain-scale tau_int from the parent productions (WP9, D-165); all five are used.

D-260–D-269 were reserved for the array backend (WP6, `wp6-array-backend`); used: D-260–D-262 and D-264–D-268, unused: D-263 and D-269. D-263 was written for the 70-line `analyse` and withdrawn before merge as a duplicate of D-290 (#65).

D-270–D-279 were reserved for the C++ orient kernel and its ctypes binding (WP7, gap build D2); D-274–D-279 are unused.

D-280–D-289 were reserved for the threaded cell-list g(r) and the inner and hybrid execution modes (WP14, D3); D-280–D-282 are used, D-283–D-289 unused.

D-290–D-299 were reserved for logging and debugging (WP11, `wp11-logging`); used: D-290–D-292.

D-300 to D-309 were reserved for the task runner (`noxfile.py`, WP11, D5); D-300 and D-301 were used.

D-310–D-319 were reserved for the release workflow and the sdist contents (WP11, D6); used: D-310 and D-311.

D-320–D-329 were reserved for the single-chain form factor (WP4, `chain_form_factor`, test T3); D-320 and D-321 are used, D-322–D-329 unused.

D-330–D-339 were reserved for the umbrella command `polyequil` (WP11, `wp11-cli`); used: D-331 (D-330 unused).

D-340–D-349 are reserved for fixes the coordinator assigns while PRs are in final review. D-345 (the flaky pooled-SIGINT test) went to the process-group stop (`wp4-process-group-stop`), which also used D-346–D-349 for the defects found while fixing D-245 and D-345 and in the review of #74; all ten are used.

Of these, D-341–D-344 went to the Stage 2 science tests and fixes (WP15, `wp15-science-tests`).

D-350–D-359 were reserved for the course map (WP11, `wp11-course-map`, `docs/course.md`); none are used.

D-360–D-369 were reserved for the benchmark harness and the WP6 benchmark table (`wp6-benchmarks`, gap build D7); used: D-360; D-361 went to the hang of the pool tests on macOS CI (#74). D-362–D-369 went to the melt driver's shared stop (WP4, `wp4-melt-driver-stop`, the fixes of D-346 and D-347), which used D-362–D-364; D-365–D-369 then went to the validation helpers (next paragraph).

D-365–D-369 went to the shared validation helpers (`wp0-validation-helpers`, gap build D12); all five are used. Its review (#76) extended the block to D-370–D-379; used: D-370–D-373, and D-374–D-378 by its follow-up (`wp0-validation-followups`).

D-380–D-389 were reserved for the chain-shape and static end-to-end observables (WP4, `wp4-chain-shape`); used: D-380–D-383.

D-390–D-399 are reserved for the single-chain scattering additions (WP4, `wp4-form-factor`: the Debye references, the vector form factor and the Guinier fit); used: D-390.

Entries written before `polyequil.kg`, `polyequil.attractive`, `polyequil.grest` and `polyequil.hsu_kremer` became `polyequil.melts` name the files and tests as they were (`src/polyequil/kg/...`, `tests/test_kg.py`, `tests/test_attractive_*.py`, ...). The open ones are updated to the new paths. Two LAMMPS files changed their names after that: what such an entry calls production.in of `polyequil.attractive` (the switch-on; D-022, for one) is now `src/polyequil/melts/stages/switch_on.in`, and `stages/production.in` is the Kremer-Grest NVT production, which was `kg/production.in`; `kg/resume.in` is part of it (its `resume == 1` branch).

## D-001 — serial execution does not limit native threads, so serial and outer results can differ
- **Found:** 2026-10-24, while working on WP5 (structure factors)
- **Status:** fixed
- **Where:** src/polyequil/execution.py (`_execute_serially`)
- **Symptom:** `ExecutionPolicy` resolves `threads_per_worker = 1` in both modes, but only pooled workers apply it (threadpoolctl initializer). Serial mode runs observables with the parent's full BLAS pool (64 OpenBLAS threads on a Della login node), so any observable that calls BLAS (e.g. a complex matrix product) sums in a different order: `orientational_structure_factor` means differ by 5.6e-17 between serial and outer, breaking the documented bit-identity. It also oversubscribes the CPU budget the policy claims to enforce.
- **Repro:** `TrajectoryEnsemble(trajectories/ex/*.h5).evaluate(orientational_structure_factor, times=[0, 5000], k_max=1.5)` in serial vs `ExecutionPolicy("outer", total_cpus=2)`: `np.array_equal(a.mean, b.mean)` is False (expected True).
- **Impact:** every serial evaluation of a BLAS-using observable; reproducibility claims of WP3. Results are correct to rounding; no physics affected. heteromorph has the same gap (its `_execute_serially` also applies no thread limit).
- **Regression test:** tests/test_execution.py::test_regression_D001_serial_mode_limits_native_threads
- **Fix:** run the serial loop inside `threadpool_limits(policy.threads_per_worker)`.

## D-002 — density-index property test draws subnormal relative errors
- **Found:** 2026-11-16, while working on CI/test hardening (strict pytest config, coverage)
- **Status:** fixed
- **Where:** tests/test_indices.py (`test_density_index_round_trips_and_propagates_errors`)
- **Symptom:** the relative-error strategy `st.floats(0, 1)` allows subnormals, contrary to `docs/dev/testing.md` §4. At subnormal magnitudes the propagated error loses precision, so the `rtol=1e-12` check fails with a relative difference of 4.6e-12 (absolute difference 5e-324).
- **Repro:** `density_index(Estimate(1.0, 2.225073858507e-311), density=1.0, temperature=1.0, kappa_t=Estimate(29.0, 29.0 * 2.225073858507e-311))`: error 1.085079e-312 vs expected 1.085079e-312 to rtol 1e-12 (fails by 4.6e-12 relative).
- **Impact:** test only; flaky CI failure whenever Hypothesis reaches the subnormal range. `density_index` is correct; no physics affected.
- **Regression test:** tests/test_indices.py::test_density_index_round_trips_and_propagates_errors (strategy fixed; nearest in-domain edge pinned with `@example`)
- **Fix:** relative errors drawn from `{0} ∪ [1e-100, 1]`, which keeps every intermediate product normal.

## D-003 — WP5 observable docstrings omit errors their callers can trigger
- **Found:** 2026-11-23, while adding Examples sections to docstrings (WP11)
- **Status:** fixed
- **Where:** src/polyequil/observables/extrapolation.py (`small_k_limit`, `fit_small_k`), src/polyequil/observables/structure.py (`structure_factor`, `orientational_structure_factor`), src/polyequil/observables/window.py (`window_mean`), src/polyequil/observables/chain.py (`radius_of_gyration`), src/polyequil/reciprocal.py (`collective_amplitudes`), src/polyequil/indices.py (`density_index`)
- **Symptom:** `docs/dev/style.md` §4 requires a `Raises` section in every multi-section docstring. These functions raise `ValidationError` (directly or through `reciprocal_shells`, `segments`, `_check_threads`, `_ratio_index`, `frozen_array`) but have no `Raises` section, or one that omits a condition (`fit_small_k`: non-positive shell counts; `window_mean`: a `window` that is not `WindowData`).
- **Repro:** `structure_factor(config, k_max=-1.0)` raises `ValidationError`, yet `structure_factor.__doc__` has no `Raises` section.
- **Impact:** documentation only; behaviour is correct. Readers of the API reference cannot tell which inputs are rejected.
- **Regression test:** tests/test_docstrings.py::test_regression_D003_wp5_docstrings_document_raises; tests/test_structure.py::test_structure_factor_rejects_every_non_positive_or_non_finite_k_max (property, repro pinned by `@example`); each documented condition is exercised by the `test_documented_errors_are_raised` tests in test_structure.py, test_extrapolation.py, test_window.py, and test_reciprocal.py
- **Fix:** `Raises` sections added or completed, listing every condition a caller can trigger, including those raised by callees.

## D-004 — other multi-section docstrings omit a Raises section
- **Found:** 2026-11-23, while adding Examples sections to docstrings (WP11)
- **Status:** fixed
- **Where:** src/polyequil/topology.py (`ChainTopology.make_whole`), src/polyequil/io/lammps.py (`iter_dump`), src/polyequil/ensemble.py (`TrajectoryEnsemble`), src/polyequil/io/hdf5.py (`TrajectoryWriter`); found later by the same scan: `ChainTopology`, `AutocorrelationTime`, `TimeResolvedResult`
- **Symptom:** same as D-003, outside the WP5 observable modules: `make_whole` raises `ValidationError` for misshapen positions (via `frozen_array`), `iter_dump` raises `FormatError` for `dt <= 0` or a malformed frame, and the two class constructors raise `ValidationError`; none of these docstrings has a `Raises` section.
- **Repro:** `iter_dump(path, topology, dt=0.0)` raises `FormatError` on first iteration; `iter_dump.__doc__` has no `Raises` section.
- **Impact:** documentation only; behaviour is correct.
- **Regression test:** tests/test_docstrings.py::test_regression_D004_core_docstrings_document_raises (parametrized over `ChainTopology`, `ChainTopology.make_whole`, `iter_dump`, `TrajectoryEnsemble`, `TrajectoryWriter`, `AutocorrelationTime` and `TimeResolvedResult`, each checked for the error types it raises); the behaviour of the make_whole entry is the property test `test_make_whole_refuses_any_non_finite_coordinate` in tests/test_topology.py (pinned by `@example`, see D-235); the `iter_dump` repro (dt = 0) is exercised by tests/test_lammps.py
- **Fix:** `Raises` sections added to `ChainTopology` (its constructor checks), `ChainTopology.make_whole` (shape, and finite since D-235), `TrajectoryEnsemble` (ValidationError for the replica checks; FileNotFoundError and FormatError from `Trajectory`) `AutocorrelationTime` and `TimeResolvedResult` (found by the same scan, the latter by the E1 review: their `__post_init__` validates every field; `TimeResolvedResult` also gained the Examples section a full docstring needs). `iter_dump` and `TrajectoryWriter` had gained theirs in D-100 and earlier. The other full docstrings without a Raises section (result containers without validation such as `BlockAverage`, `ResponseFit`, `Stage`, and the closed-form `melts.cell` helpers) raise nothing a caller triggers with documented input, so they were left as they are.

## D-005 — collective_amplitudes validates `modes` with an assert
- **Found:** 2026-11-23, while documenting the errors of `collective_amplitudes` (WP11)
- **Status:** fixed
- **Where:** src/polyequil/reciprocal.py (`collective_amplitudes`, the `assert mode_array.ndim == 2 ...` line)
- **Symptom:** a public input is checked with `assert`, contrary to AGENTS.md §3 rule 5. A misshapen `modes` raises a bare `AssertionError` instead of `ValidationError`; under `python -O` the check disappears and the call fails later with an unrelated error.
- **Repro:** `collective_amplitudes(np.zeros((2, 3)), None, Box(np.zeros(3), np.full(3, 5.0)), np.array([[1, 0]]))` → `AssertionError` (with `-O`: `IndexError: list index out of range`); expected `ValidationError` naming the shape.
- **Impact:** error reporting only; well-formed calls (every call inside the package passes `ReciprocalShells.modes`) are unaffected.
- **Regression test:** tests/test_reciprocal.py::test_regression_D005_misshapen_modes_raise_validation_error; tests/test_reciprocal.py::test_modes_of_any_shape_but_m_by_3_raise_validation_error (property, repro pinned by `@example`)
- **Fix:** `modes` is validated with `frozen_array` (integer values, shape (M, 3)) instead of the `assert`.

## D-006 — radius_of_gyration accepts non-integer `threads`
- **Found:** 2026-11-23, while documenting the errors of `radius_of_gyration` (WP11)
- **Status:** fixed
- **Where:** src/polyequil/observables/chain.py (`radius_of_gyration`)
- **Symptom:** `threads` is checked with `threads < 1` only, unlike the structure observables' `_check_threads`: `threads=1.5` and `threads=True` are accepted, and `threads="2"` raises a bare `TypeError` instead of `ValidationError`.
- **Repro:** `radius_of_gyration(config, threads=1.5)` returns a result; `radius_of_gyration(config, threads="2")` → `TypeError: '<' not supported between instances of 'str' and 'int'`. Expected `ValidationError` in all three cases.
- **Impact:** error reporting only; the value of `threads` does not affect the result (single-threaded).
- **Regression test:** tests/test_chain_observables.py::test_regression_D006_non_integer_threads_raise_validation_error; tests/test_chain_observables.py::test_threads_that_are_not_a_positive_int_raise_validation_error (property, repros pinned by `@example`)
- **Fix:** the structure observables' `_check_threads` moved to `polyequil.observables._validation.check_threads`, and `radius_of_gyration` now calls it.

## D-007 — non-numeric lengths and temperatures leak raw ValueError/TypeError from indices
- **Found:** 2026-12-03, while working on WP4 (normalized MSID)
- **Status:** fixed
- **Where:** src/polyequil/indices.py (`_positive`, used by `density_index`, `orientational_index`, and `normalized_msid`)
- **Symptom:** `_positive` calls `float(np.asarray(value))` unguarded, so a string, `None`, complex, or array argument raises a bare `ValueError` or `TypeError`, while the callers' `Raises` sections promise `ValidationError` (AGENTS.md hard rule 5).
- **Repro:** `density_index(Estimate(1.0, 0.0), density=1.0, temperature="abc", kappa_t=Estimate(1.0, 0.0))` raises `ValueError: could not convert string to float: 'abc'` (expected `ValidationError` naming `temperature`).
- **Impact:** error contract only; valid inputs and every result are unaffected.
- **Regression test:** tests/test_indices.py::test_regression_D007_non_numeric_inputs_raise_validation_error
- **Fix:** `_positive` accepts only a real number (int or float, not bool) and raises `ValidationError` naming the argument otherwise.

## D-008 — the GAMERS reference in the design doc gives the issue number as the page
- **Found:** 2026-12-03, while working on WP4 (normalized MSID)
- **Status:** fixed
- **Where:** docs/design.md:242 (References)
- **Symptom:** "J. Chem. Theory Comput. **22**, 1 (2026)": 1 is the issue; the article is pages 441–455 (Metcalfe, Szukalo, and Webb, J. Chem. Theory Comput. 2026, 22, 441–455).
- **Repro:** compare with the article's "Cite This" line.
- **Impact:** documentation only.
- **Regression test:** tests/test_docstrings.py::test_regression_D008_gamers_reference_gives_the_pages (seen failing on the old line); no property test: the citation is fixed text with no input domain to generalize over
- **Fix:** verified against the publisher-deposited Crossref record of doi:10.1021/acs.jctc.5c01332 (api.crossref.org/works/10.1021/acs.jctc.5c01332: "General Equilibration of Macromolecular Systems by Kuhn-Scale Mapping and Dynamic Backmapping", Metcalfe, Szukalo, Webb, J. Chem. Theory Comput., volume 22, issue 1, pages 441-455, print 2026-01-13, online 2025-12-17). The reference now reads **22**, 441–455 (2026) with the DOI. No GAMERS code was read or copied.

## D-009 — msid labels its values `sigma^2` for frames in `real` units
- **Found:** 2026-12-03, while working on WP4 (`pair_correlation`)
- **Status:** fixed
- **Where:** src/polyequil/observables/chain.py (`msid`, the `convention` and the `Returns` docstring)
- **Symptom:** the convention's `units` is the literal `"sigma^2"`, whatever the frame's unit system; `radius_of_gyration` in the same module labels from `conventions.UNIT_SYSTEMS`, and the changelog entry for the `units` attribute (#12) says results are labelled in the frame's units.
- **Repro:** for a three-bead frame built with `units="real"`, `msid(config, separations=[1]).convention["units"]` is `"sigma^2"` (expected `"angstrom^2"`); `radius_of_gyration(config).convention["units"]` is `"angstrom^2"`.
- **Impact:** the label only; values are unaffected. MSID of an atomistic (`real`) trajectory is reported as if in LJ units.
- **Regression test:** tests/test_chain_observables.py::test_regression_D009_msid_is_labelled_in_the_frame_units
- **Fix:** `msid` labels its units from `conventions.UNIT_SYSTEMS[configuration.units]`, as `radius_of_gyration` does.

## D-010 — window_mean keeps the first frame's auxiliary data, which is wrong for per-frame counts
- **Found:** 2026-12-03, while reviewing WP4 (`pair_correlation`)
- **Status:** fixed
- **Where:** src/polyequil/observables/window.py (`window_mean`, `auxiliary={**reference.auxiliary, ...}`)
- **Symptom:** the averaged result carries the auxiliary data of the window's first frame. That is harmless when the auxiliary data are fixed by topology or geometry (`msid` pair counts, `structure_factor` shell counts) but not for `pair_correlation`, whose `pair_counts` change from frame to frame.
- **Repro:** for a 3-frame window of a KG run (19800–20000 τ, `kg_N50_k0_rep000.h5`), `window_mean(window, frame_observable=pair_correlation, r_max=9.0, n_bins=450).auxiliary["pair_counts"]` equals frame 0's counts, while the three frames' counts differ.
- **Impact:** auxiliary data only; the averaged g(r) values are correct. A caller reading `pair_counts` from a window result gets one frame's counts, not the window's.
- **Regression test:** tests/test_window.py::test_regression_D010_frame_dependent_auxiliary_data_are_not_one_frames (pair_correlation over a two-frame window of trajectories/ex, whose frames' pair counts differ; nearby edge: structure_factor keeps its shell counts) and the property test `test_window_keeps_auxiliary_data_only_where_every_frame_agrees` (any sequence of per-frame tags; frame 0 differing from the rest pinned by `@example(tags=[5, 7, 7])`)
- **Fix:** `window_mean` keeps an auxiliary entry only when it is equal (`metadata_equal`) in every frame, drops the others (and any entry some frame lacks), and names the dropped ones in a new `auxiliary["frame_dependent"]`, a sorted tuple (empty when nothing is dropped). Dropping rather than summing, because the auxiliary data are documented as never averaged and not every per-frame entry is a count (`bond_angle_distribution`'s `mean_cos` is a mean). No signature changes; the result's auxiliary contents change (a windowed `pair_correlation` no longer has `pair_counts`, every window result gains `frame_dependent`), so flagged for maintainer sign-off. The `pair_correlation` docstring says so.

## D-011 — pair_correlation invariance test assumes distances are bit-identical under an axis permutation
- **Found:** 2026-12-08, while working on WP7 (`polyequil.kg`); unrelated to it
- **Status:** fixed
- **Where:** tests/test_pair.py (`test_invariant_under_axis_permutation_reversal_and_images`)
- **Symptom:** the test requires equal `pair_counts` after permuting the box axes. Permuting the axes changes the order in which the squared components are summed, so a distance can differ in its last bit. The test frames have bonds of exactly 0.97 and the `binnings` strategy can draw `r_max = 0.97`, which puts every bonded pair on the last bin edge: one pair then falls inside for one axis order and outside for another.
- **Repro:** Hypothesis found it in the default `dev` profile: 7 beads in chains of 2, 2 and 3, `binning=(0.97, 1)`, `axes=[0, 2, 1]`, `image_shift=0` gives `pair_counts` `[3]` against `[2]`. Once found, the example is replayed from the local `.hypothesis` database on every run.
- **Also seen (2026-12-08):** the same knife edge in a second test of that file, `test_histogram_matches_a_brute_force_double_loop` (and, in later runs the same day, in `test_counts_do_not_depend_on_the_block_size` and `test_invariant_under_translation_and_lattice_shifts`, again with `r_max = 0.97`): with `binning=(0.97, 1)` (9 beads in chains of 2, 5 and 2) the histogram and the test's double loop disagree by one bonded pair that sits on the bin edge, because the two compute the distance in a different order of operations. Found by Hypothesis during a full-suite run and replayed from the local database since.
- **Also seen (2026-12-11):** `test_invariant_under_translation_and_lattice_shifts` again in a full-suite run of the `dev` profile, with `binning=(0.97, 1)`, two beads in one chain, box lo = (-1, 0, 2), lengths (6, 7, 8), `shift=[0, 0, 0]`, `seed=0`: g(r) 87.889 against 0 (the one bonded pair inside for one frame and outside for the translated one).
- **Impact:** a test that fails intermittently (and then persistently on that machine). `pair_correlation` itself counts each pair consistently within one call; only the cross-orientation comparison at a knife-edge distance is affected.
- **Regression test:** tests/test_pair.py::test_regression_D011_bonds_on_the_last_bin_edge, and the four tests above with the recorded repros pinned by `@example` (frames from `random_walk_frame` with chains 2, 2, 3 / seed 5, chains 2, 5, 2 / seed 7, and one chain of 2 / seed 1, all with `binning=(0.97, 1)`)
- **Fix:** the test claimed more than holds: a pair whose distance equals a bin edge to rounding may fall on either side, depending on the order of the arithmetic. The pair-count comparisons in tests/test_pair.py now go through a bracket: below each edge e, the counted pairs lie between the reference count below e (1 - 1e-12) and below e (1 + 1e-12), which is equality wherever no pair lies within 1e-12 of an edge; g(r) values are compared in the bins whose counts agree. The strategy still draws `r_max = 0.97`, so the tie stays exercised. `pair_correlation` is unchanged.

## D-012 — prepack's shell structure factor averaged wavevectors of different length in a box that is not cubic
- **Found:** 2026-12-08, physics review of `polyequil.kg` (WP7)
- **Status:** fixed
- **Where:** src/polyequil/kg/prepack.py (`shell_structure_factor`, and the "lowest-shell S(q)" line `main` prints)
- **Symptom:** the diagnostic grouped the 26 lowest wavevectors by |n|^2. In a cubic box that is a shell of one |q|; in the orthorhombic box of `build_melt --alignment` one |n|^2 holds wavevectors of different length and of different direction relative to the alignment axis, and "q" was recorded as their mean. The printed "lowest-shell" number was therefore an average of S along z and S across z, which differ by construction in an aligned cell.
- **Repro:** box (23.09, 23.09, 194.15), the cell of 200 straight chains of 200 beads: the |n|^2 = 1 "shell" averaged q = 0.032 (along z) with q = 0.272 (across z) and reported q = 0.192, a wavevector at which nothing was measured.
- **Impact:** diagnostic only (seeds.json `structure_factor_before` / `structure_factor_after` and one printed line); no positions or moves depend on it. Cubic cells were never affected, and their record is unchanged. Records of aligned cells written before the fix are by |n|^2 and have no `q_axial` key.
- **Regression test:** `test_regression_D012_shell_groups_hold_wavevectors_of_one_length` and, generalizing it with the repro pinned, `test_shell_structure_factor_matches_a_brute_force_double_loop` (tests/test_kg_structure_factor.py); `test_a_cubic_box_gives_the_previous_shells_and_values` holds the cubic record fixed.
- **Fix:** groups of equal |q| from `polyequil.reciprocal.reciprocal_shells`, split by |n_z| in a box that is not cubic (5 groups if L_x = L_y, 7 otherwise), each with `q_axial`, `q_transverse` and `n_modes`; the printed number is the longest wavelength across z.

## D-013 — polyequil-kg --stretch with --protocol auhl2003 can fail with "Bad FENE bond" at the protocol's default timestep
- **Found:** 2026-12-08, running the stretched cells of WP7 (`polyequil-kg --stretch`) through every protocol in LAMMPS
- **Status:** fixed
- **Where:** src/polyequil/kg/auhl2003.in with cells deformed by src/polyequil/kg/affine.py (driver option `--stretch`)
- **Symptom:** auhl2003.in integrates FENE bonds with dt = 0.012 from its first step, with no minimisation before. In a cell deformed by an affine stretch the longest bonds start well above 0.97 sigma (1.12 at lambda = 0.15, 1.30 at 0.3, for 0.965 before), and with the kicks of the capped pair forces some pass R0 = 1.5 within the first 20 to 40 steps: LAMMPS stops with `Bad FENE bond` and the replica is reported FAILED. `affine` accepted the stretch, because every bond was below 1.5 when it wrote the cell.
- **Repro:** `polyequil-kg --kappa 1.5 --replicas 1 --n-chains 40 --n-beads 20 --production-steps 200 --start-kuhn-length --protocol auhl2003 --pushoff-time 12 --n-stages 4 --stretch 0.3` fails; so does `--stretch 0.15`, while 0.1, 0.2 and 0.25 ran, so it is not a clean threshold in lambda. With `--dt 0.006` (or 0.003) 0.15, 0.3 and 0.4 all run. The other five protocols ran at `--stretch 0.3` unchanged.
- **Impact:** a failed replica with a clear LAMMPS error, never a wrong result. Only the tiny test system and its short push-off (12 tau, 4 stages) were tried; whether a production-size run with the default 5000 tau and 50 stages is affected is not known.
- **Regression test:** `test_regression_D013_auhl2003_gets_a_smaller_dt_for_stretched_cells` (the timestep the driver passes on) and, in LAMMPS, `test_a_stretched_cell_runs_end_to_end[auhl2003]` at stretch 0.3 (tests/test_kg.py).
- **Fix:** with `--stretch`, the driver's default `--dt` for auhl2003 is 0.006 (`AUHL_STRETCH_DT`), recorded in set.json; an explicit `--dt` is kept, and `--stretch 0` gets it too so that the control runs like its series. The protocol file and `make_protocol`'s own default (0.012) are unchanged, so `python -m polyequil.kg.make_protocol` on a cell stretched by hand still needs `--dt`. The value rests on the small test system only (0.15, 0.3 and 0.4 ran at 0.006 and 0.003).

## D-014 — prepack gamers_style barely evens the density across z when its default probe radius is capped at half the box width
- **Found:** 2026-12-09, investigating why `--prepack gamers_style` lowered the transverse S(q) of long straight chains so little (WP7)
- **Status:** fixed
- **Where:** src/polyequil/kg/prepack.py (`_run_gamers_style`: default radius `min(R_g, shortest edge / 2)`)
- **Symptom:** for chains longer than the box is wide (`build_melt --alignment`), the default probe radius is the cap, half the shortest edge. The probe lattice then has two spheres across the box, each covering most of its cross-section. A sphere that wide hardly responds to a density wave of wavelength L_x (response about 0.18 of the full amplitude for a disk of radius L_x / 2), and two probes per wavelength see only one phase of it. The variance of the probe counts still falls to almost 0, so the record looks like a successful pre-packing.
- **Repro:** 400 straight rods of 50 beads along z, random centres, box (21.99, 21.99, 48.65), 30 attempts per chain, mean over 6 seeds of S at the transverse wavevectors 2 pi (n_x, n_y, 0) / L_x. Start: 45 (|n|^2 = 1), 94 (2), 41 (4), 36 (5); 50 is expected for rods placed at random. Radius L_x / 2 = 11.0 (the default): 18, 65, 50, 42. Radius L_x / 3: 0.8, 4.6, 34, 47. Radius L_x / 4: 1.2, 1.5, 38, 35. Radius L_x / 6: 0.4, 1.2, 1.5, 2.2. The merit falls to between 5 and 19 from between 1000 and 18600 in every case.
- **Impact:** aligned cells pre-packed with the default radius keep most of their long-wavelength density fluctuations across z; nothing is wrong in the positions, and `--probe-radius` avoids it. Cubic cells are affected only if the box is narrower than about 3 R_g, which `build_melt` warns about. The earlier single observation (107.2 -> 95.2) was one cell and two modes, where S of each mode scatters by its own size.
- **Regression test:** `test_regression_D014_default_probes_even_the_density_across_long_rods` and, generalizing the choice of radius with the repro pinned, `test_default_probe_radius_is_rg_or_a_sixth_of_the_shortest_edge` (tests/test_kg.py).
- **Fix:** `default_probe_radius`: when the chains' radius of gyration exceeds half the shortest edge, the default radius is a sixth of that edge (`PROBE_EDGE_FRACTION`), which gives six probes across the box. Otherwise it is the radius of gyration as before, so cells whose chains fit half the box are pre-packed exactly as they were. The default therefore jumps from just under half the edge to a sixth of it where the radius of gyration passes half the edge. Aligned cells pre-packed before the fix used half the edge (recorded as `probe_radius` in seeds.json).

## D-015 — polyequil-chi forgets on a re-run that a plugin was built for another LAMMPS version
- **Found:** 2026-12-09, standards review of WP7's `polyequil.orientational_susceptibility` (D-014 is taken by pull request #21)
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/driver.py (`_finished`, `_commands`, `_run`)
- **Symptom:** the check for LAMMPS's "compiled for LAMMPS version" line ran only right after a run was launched. `_finished` looked only for "Total wall time", so a second, identical invocation skipped the mismatched runs as finished and analysed them.
- **Repro:** with a LAMMPS whose log carries the mismatch line, `polyequil-chi SET` exits 1; the same command again printed `0 runs to do`, exited 0 and wrote chi.json.
- **Impact:** a chi computed by a fix that may read the wrong memory, with no warning, after one retry.
- **Regression test:** tests/test_orientational_susceptibility.py::test_regression_D015_a_mismatched_plugin_is_refused_again_on_a_rerun
- **Fix:** `_finished` is False for a log with the mismatch line, so such runs are never analysed and are run again.

## D-016 — polyequil-chi records a set's options only after every run and the analysis succeeded
- **Found:** 2026-12-09, standards review of WP7's `polyequil.orientational_susceptibility`
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/driver.py (`_plan`, `main`)
- **Symptom:** the options were compared with those in chi.json, which is written last. After a failed or interrupted first invocation there was nothing to compare with, and finished runs were reused under other options.
- **Repro:** an invocation with `--ktheta 0` that is stopped part-way, then `polyequil-chi SET --ktheta 3 --root-seed 5`: `0 runs to do` for the finished runs, exit 0, chi.json recording ktheta 3 for logs made at ktheta 0.
- **Impact:** a chi labelled with a stiffness, seed, discard or strengths other than those its runs were made with.
- **Regression test:** tests/test_orientational_susceptibility.py::test_regression_D016_options_are_recorded_before_the_first_run
- **Fix:** `_plan` writes OUT/options.json before any run starts and compares every later invocation with it; an unreadable file is refused by name.

## D-017 — polyequil-chi chose a parent's field direction and seeds by its place in the list of finished replicas
- **Found:** 2026-12-09, physics review of WP7's `polyequil.orientational_susceptibility`
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/driver.py (`analyse`, `_commands`; the module docstring said "replica number")
- **Symptom:** direction and Langevin seed came from `enumerate` over the replicas that had a final.restart. A replica that finished later shifted every parent after it to the other direction, while their existing logs were kept.
- **Repro:** rep000 to rep005 with rep003 unfinished at the first call; after rep003 finishes, the same call relabelled rep004 from diagonal to axis and projected its [111] runs on [001]: with a response of 0.2 (axis) and 0.3 (diagonal), `chi = 0.173 +/- 0.066` instead of 0.26, exit 0.
- **Impact:** a wrong chi with no error, whenever the set of finished replicas grows between invocations.
- **Regression test:** tests/test_orientational_susceptibility.py::test_regression_D017_direction_follows_the_replica_number, generalized by test_direction_and_seed_depend_only_on_the_replica_number
- **Fix:** direction and seed are functions of the number in the directory name `repNNN` (`replica_number`).

## D-018 — the "undriven order" check of polyequil-chi cannot see a response in the wrong direction
- **Found:** 2026-12-09, physics review of WP7's `polyequil.orientational_susceptibility`
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/driver.py (`analyse`, `_direction_report`)
- **Symptom:** the part of the order tensor not along the field was averaged over all fields of a parent. The fields are symmetric in +-h, so anything linear in h cancelled: exactly what a wrong field direction or swapped components produce.
- **Repro:** the relabelled runs of D-017 left an "undriven order" of 1e-4, from the h^2 term only.
- **Impact:** a check that was reported as passed for the errors it was meant to expose.
- **Regression test:** tests/test_orientational_susceptibility.py::test_regression_D018_a_response_off_the_field_axis_is_reported
- **Fix:** chi.json also holds "undriven_response", the slope against h of each undriven component (mean and standard error across parents), and the command prints the largest.

## D-019 — the test of the C++ aligning field cannot see a missing 1/r
- **Found:** 2026-12-09, physics review of WP7's `polyequil.orientational_susceptibility` (the shipped fix is correct: it matched `field_forces` to 6e-16 on bonds of length 0.6 to 1.4)
- **Status:** fixed
- **Where:** tests/test_orientational_susceptibility.py (`write_rods`, `test_cpp_fix_matches_the_python_field_to_round_off`, `test_lammps_applies_the_reference_forces`)
- **Symptom:** every test bond had length exactly 1, so a force without its 1/r factor passed both force comparisons (verified by mutating the fix).
- **Repro:** build the fix with `pre = 3.0 * strength * c`; the plugin tests pass.
- **Impact:** tests only; a wrong dependence on bond length in either implementation would not have been caught.
- **Regression test:** the two tests named above now use bonds of length 0.6 to 1.4.
- **Fix:** `write_rods(..., lengths=(0.6, 1.4))` in the force comparisons.

## D-020 — a doctest of `Susceptibility` prints an index of zero with the sign of its round-off
- **Found:** 2026-12-10, CI of PR #23 (job ubuntu-latest, py3.11; the py3.12 and py3.13 jobs passed)
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/estimate.py (docstring of `Susceptibility`)
- **Symptom:** the example has `S_Q(0) = T chi` exactly, so `X_Q` is zero up to round-off, and it was printed with `:.3f`. Where the round-off is negative the output is `-0.000 +/- 0.041`, not the expected `0.000 +/- 0.041`.
- **Repro:** `uv run pytest --hypothesis-profile=ci` on Python 3.11 on Linux (CI run 48592695573): 1 failed, 882 passed.
- **Impact:** tests only; CI fails on one Python version for a value that is correct.
- **Regression test:** the doctest itself, which now checks `abs(X_Q) < 1e-12` and rounds the error.
- **Fix:** compare the magnitude of the index with a tolerance instead of printing a formatted zero.

## D-021 — kg's production.in stops with "Invalid math function" when nprod is below the default fastuntil
- **Found:** 2026-12-09, while working on WP7 (Grest model, LAMMPS smoke tests in tests/test_grest.py)
- **Status:** fixed
- **Where:** src/polyequil/melts/stages/production.in (before the fix: `variable dumpnext equal stride2(0,${nprod},${slowevery},0,${fastuntil},${dumpevery})`)
- **Symptom:** the header lists nprod as the only required variable and gives the others defaults, but with nprod < fastuntil (default 10000) the inner range of `stride2` ends after the outer one and LAMMPS stops at the first production step with `ERROR on proc 0: Invalid math function in variable formula (src/variable.cpp:4144)`. The constraint fastuntil <= nprod is written nowhere in the file.
- **Repro:** in a directory with a build_melt `initial.data`: `lmp -in src/polyequil/melts/protocols/fast_pushoff.in -var kg src/polyequil/melts/protocols -var vseed 11 -var lseed 12 -var ktheta 0.0 -var nprod 5000` failed as above after the push-off; adding `-var fastuntil 5000` ran (LAMMPS 22 Jul 2025). Since the fix the protocol is told its files with `-var wca src/polyequil/melts/models/kg -var nextfile src/polyequil/melts/stages/production.in` in place of `-var kg ...`.
- **Impact:** only runs that include the .in files by hand with a short production: `polyequil-kg` always passes `fastuntil = min(10000, production steps)` (src/polyequil/melts/driver.py, `_simulate`). A loud stop, never a wrong result. The stages of the models with a switch-on (src/polyequil/melts/stages/) use the same dump grid but do not have the constraint: stage.in and nvt.in cut a `fastuntil` beyond the end of the run back to it.
- **Regression test:** `test_regression_D021_a_dense_part_beyond_the_run_is_cut_back` (tests/test_melts_kg.py, `lammps`; seen failing with "Invalid math function" before the fix): the repro (nprod 5000 with the default fastuntil), an nprod below one dump interval, a fastuntil given beyond nprod, and the edge fastuntil = nprod, each compared byte for byte with the trajectory of the same run with fastuntil = nprod passed. Property test `test_lammps_accepts_the_dump_grid_whatever_the_dense_part` (same file, `lammps`, the repro pinned): LAMMPS evaluates the two lines that define the dump grid, taken from production.in, nvt.in and stage.in, for any fastuntil and run length, without an error and with the dense part ending at the smaller of the two; on production.in before the fix it fails. `test_the_dump_grid_is_written_with_the_clamped_end` runs without LAMMPS, so in CI: it pins the text of the two lines and checks the arithmetic of that formula in Python. It proves that the files still contain the fix, not that LAMMPS accepts it; the two `lammps` tests prove that, and CI does not run them.
- **Fix:** src/polyequil/melts/stages/production.in clamps as nvt.in and stage.in do: `variable fastend equal` min(fastuntil, nprod), used in `stride2`; its header says so. The driver still passes `fastuntil = min(10000, production steps)`, so its runs are unchanged.

## D-022 — after --protocol 21step the switch-on thermostat has damping time 1, not 2
- **Found:** 2026-12-10, by the Grest branch (WP7), which logged it under this ID; the defect is in the shared layer and is fixed here
- **Status:** fixed
- **Where:** src/polyequil/attractive/production.in (`variable tdamp index 2.0`, `variable pdamp index 10.0`, `variable thermoevery index 100`), included at the end of a Kremer-Grest protocol's LAMMPS session
- **Symptom:** kg's 21step.in leaves `variable tdamp equal 1.0` and `variable pdamp equal 10.0` defined. LAMMPS ignores an `index` definition of a name that exists, so production.in's defaults did not apply: the switch-on ran with `fix thermostat all langevin 1.0 1.0 1 <seed>` instead of damping time 2.0. The value used was recorded nowhere.
- **Repro:** any model command with `--protocol 21step --steps-per-ps 1 --start-kuhn-length --history isothermal ...`; `grep "fix  *thermostat" <replica>/log.switchon.lammps` showed `langevin 1.0 1.0 1 <seed>`.
- **Impact:** the switch-on only (later stages are new LAMMPS sessions), and after 21step only: pdamp there has the value of production.in's default, and thermoevery (defined by fast_pushoff.in, bruteforce.in and 21step.in) the same default of 100. Checked against every variable the six protocol files, kg's handover.in and make_protocol's protocol_vars.in define: tdamp, pdamp and thermoevery were the only names production.in read with a default that one of them defines; press, dtnpt and switchseed are defined by none. Replicas switched on after 21step before the fix had the thermostat at damping time 1 for the switch-on (a transient at T = 1 that no analysis uses); they have no "damping_times" in seeds.json.
- **Regression test:** `test_regression_D022_no_kg_file_defines_a_default_of_the_switch_on` (no LAMMPS: fails if a KG file, kg's handover.in or protocol_vars.in defines a name production.in reads with a default), generalized by `test_a_default_is_shadowed_exactly_by_a_kg_definition` with tdamp, pdamp and thermoevery pinned; in LAMMPS `test_regression_D022_the_switch_on_after_21step_has_its_own_damping` (tests/test_attractive_stages.py); for the driver `test_regression_D022_damping_times_are_passed_and_recorded` (tests/test_attractive_driver.py).
- **Fix:** production.in reads its damping times and thermo interval under names of its own, `switchtdamp` (2.0), `switchpdamp` (10.0) and `switchthermo` (100); it no longer reads `tdamp`, `pdamp` or `thermoevery`, which cannot be told apart from a protocol's leftovers (passing them by hand to a protocol that ends in this file has no effect on the switch-on any more; stage.in and nvt.in keep those names). The driver passes the damping times to every run explicitly (`TDAMP`, `PDAMP`) and records them in seeds.json under "damping_times" when it runs the switch-on.

## D-023 — replicas of an attractive set do not get the bit-identical production box, so their S(k) cannot be averaged
- **Found:** 2026-12-10, by the Hsu-Kremer branch running `polyequil-hsu-kremer` end to end in LAMMPS (WP7), which logged it under this ID, and independently by the Grest branch; the defect is in the shared layer and is fixed here
- **Status:** fixed
- **Where:** src/polyequil/attractive/nvt.in (`variable scale equal (${volume}/vol)^(1.0/3.0)`, then `change_box ... final 0.0 ${lxnew} ...`), as driven by `_produce` in src/polyequil/attractive/driver.py
- **Symptom:** every replica is given the set's mean volume, but the new box edge was computed inside LAMMPS as (mean volume / the replica's own volume)^(1/3) times the replica's own edge. The replicas' own volumes differ, so the rounding does, and the production boxes agreed only to about 1e-14 relative, not bit for bit. `TrajectoryEnsemble.evaluate(structure_factor, ...)` over the converted replicas of one set raised `EnsembleError: ... coordinate axis 'k' values differ from the reference`: averaging S(k) mode by mode across the replicas is the stated reason for the shared box.
- **Repro:** four replicas of one isothermal set (40 chains of 20 beads): the `ITEM: BOX BOUNDS` of the four `T0.8/traj.lammpstrj` had xhi = 9.8860217942788609, ...8502, ...9106, ...8307 (mean volume 966.1947885305983). With two replicas the boxes sometimes come out equal by chance.
- **Impact:** every set made by the attractive driver before the fix (any model): quantities that need equal wavevectors cannot be evaluated across its replicas. No number is wrong; the box volume equals the recorded mean to 1e-13 relative. Such a set (volumes.json without `box_lengths`) is not continued: the driver refuses it as recorded with other volumes, and another set is made.
- **Regression test:** `test_regression_D023_every_replica_is_given_the_same_box`, `test_regression_D023_each_temperature_and_an_elongated_cell` and, in LAMMPS with four replicas, two temperatures, `convert_lammps` and `TrajectoryEnsemble(...).evaluate(structure_factor, k_max=3.0)`, `test_regression_D023_the_replicas_of_a_set_have_one_box_in_lammps` (tests/test_attractive_driver.py; seen failing with the old scaling); `test_regression_D023_nvt_gives_two_states_the_same_box_bit_for_bit` (tests/test_attractive_stages.py, also after a resume); property test `test_box_edges_have_the_volume_and_the_shape` with the repro's volume pinned (tests/test_attractive_volume.py).
- **Fix:** the driver computes the production box once per set (`polyequil.attractive.volume.box_edges`: the mean volume in the shape of the cell the replicas were built with, `box_lengths` of seeds.json, which must be the same in every replica or no volume is fixed), records it in volumes.json (`box_lengths` per stage) and in each replica's seeds.json (`set_box_lengths`), and passes the three edges to nvt.in as `boxx`, `boxy`, `boxz` in repr form, the same text for every replica. nvt.in gives the box those edges when all three are passed and scales to `volume` otherwise (hand use, unchanged).

## D-024 — the brute-force reference of the pair_correlation test rounds a pair at exactly r_max to the other side
- **Found:** 2026-12-10, running the default suite while working on WP7 (Grest model); not caused by that work (no file of `polyequil.observables` or tests/test_pair.py is changed on the branch). The cause was found in review the same day.
- **Status:** fixed
- **Where:** tests/test_pair.py (`test_histogram_matches_a_brute_force_double_loop` with `brute_force_counts`, and the `binnings` strategy with the chains of tests/strategies.py)
- **Symptom:** the test requires `pair_counts` to equal a double loop that keeps a pair if `r < r_max`. The chains of tests/strategies.py have bonds of exactly 0.97 and `binnings` can draw `r_max = 0.97`, so every bonded pair sits on the last bin edge to within 1e-15. `pair_correlation` and the double loop compute the distance by different arithmetic, and one such pair can fall inside for one and outside for the other: in the frame Hypothesis found (31 beads, box lo = (-1, 0, 2), lengths = (6, 7, 8), binning (0.97, 1)) the counts were [31] against [32]. The same knife edge as D-011, in a second comparison.
- **Repro:** two unbonded beads 0.97 apart, `r_max = 0.97`, `n_bins = 1`, 2000 random orientations and positions; the count of `pair_correlation` differs from `r < r_max` in 59 of them (the same loop through the test's own `brute_force_counts` and wrapped positions: 55 of 2000):
  ```python
  import numpy as np
  from polyequil.box import Box
  from polyequil.configuration import ChainConfiguration
  from polyequil.observables.pair import pair_correlation
  from polyequil.topology import linear_chains

  box = Box(lo=np.array([-1.0, 0.0, 2.0]), lengths=np.array([6.0, 7.0, 8.0]))
  rng, different = np.random.default_rng(0), 0
  for _ in range(2000):
      u = rng.normal(size=3)
      u /= np.linalg.norm(u)
      a = box.lo + rng.uniform(size=3) * box.lengths
      x = np.array([a, a + 0.97 * u])
      images = np.zeros((2, 3), dtype=np.int64)
      frame = ChainConfiguration(box, x, images, linear_chains([1, 1]), 0, 0.0)
      result = pair_correlation(frame, r_max=0.97, n_bins=1)
      d = x[1] - x[0]
      r = np.linalg.norm(d - box.lengths * np.round(d / box.lengths))
      different += int(result.auxiliary["pair_counts"][0]) != int(r < 0.97)
  print(different)  # 59
  ```
- **Impact:** a test that fails at random (Hypothesis must draw `r_max = 0.97`; it does not reproduce from a clean example database) and then on every run on the machine that found it, where the example is replayed. Not a wrong g(r): a pair whose distance equals a bin edge to rounding belongs to either side, and `pair_correlation` counts each pair once.
- **Regression test:** tests/test_pair.py::test_regression_D024_a_pair_at_r_max_is_counted_on_either_side (the repro above, 500 orientations), and `test_histogram_matches_a_brute_force_double_loop` / `test_counts_do_not_depend_on_the_block_size` with the chains 2, 5, 2 / seed 7 frame pinned by `@example`
- **Fix:** with D-011: the brute-force comparison checks that the counts of `pair_correlation` lie in the bracket of the reference distances at each bin edge (relative tie width 1e-12), instead of requiring equality with `r < r_max` at a tie.

## D-025 — stage.in's `ptemp ${tstop}` is ignored: every stage keeps the barostat reference temperature of the switch-on
- **Found:** 2026-12-10, by the physics review of the shared attractive layer (WP7); confirmed here
- **Status:** fixed
- **Where:** src/polyequil/attractive/stage.in (`fix barostat all nph ... ptemp ${tstop}` after `read_restart`)
- **Symptom:** fix nph stores its reference temperature t0 in the restart file, and LAMMPS gives the stored state back to a fix of the same ID and style; ptemp is applied only when t0 is still 0. production.in and every stage use the ID `barostat`, so every stage ran with t0 = 1 from the switch-on, whatever tstop. The header's statement that ptemp = tstop holds during the hold was false.
- **Repro:** stage.in from switchon.restart with tstop = 0.5: kT of the barostat's chain, f_barostat[12]/f_barostat[4], is 1 exactly; expected 0.5.
- **Impact:** t0 sets the barostat's mass and the kT of its chain thermostat. Measured by the reviewer: the mean volume is not biased, the volume fluctuations are inflated when t0 > T (variance 684 against 379 for t0 = 4 against 1 at T = 1). Every constant-pressure stage below T = 1 run before the fix.
- **Regression test:** `test_regression_D025_ptemp_is_the_stage_s_own_temperature` (tests/test_attractive_stages.py, in LAMMPS: kT of the barostat's chain equals tstop in a first stage, in a stage that follows a stage, at the end of a ramp, and after a resume of the same stage from a checkpoint; seen failing with kT = 1); `test_a_stage_continues_from_a_stage` now asserts that the second stage's log has no "fix info was re-assigned" line. Example tests only: the rule has no numerical parameter to draw.
- **Fix:** a stage that starts (resume = 0) writes the state it read to stage.scrub.restart before any fix is defined, clears, reads that file and deletes it: a restart file written without fixes carries no fix state, so `fix barostat ... ptemp ${tstop}` is a new barostat with t0 = tstop. A resume of the same stage (stage_resume.in) reads the checkpoint directly and keeps its barostat, t0 included. The header of stage.in says so. The barostat's own velocity is not carried from one stage to the next any more (the box and the beads' velocities are).

## D-026 — (withdrawn, not a defect) the time column of a thermo log after a resume from a checkpoint
- **Found:** 2026-12-09, while adding checkpoints to the constant-pressure stages of polyequil.attractive (WP7)
- **Status:** wontfix: not a defect. Logged from a prototype input before checking the package's files; the check showed they are right. The ID stays used.
- **Where:** suspected in src/polyequil/attractive/nvt.in with `resume = 1` and src/polyequil/kg/resume.in + production.in; neither is affected
- **Symptom:** none in the package. In LAMMPS (22 Jul 2025) the thermo keyword `time` counts from 0 at the checkpoint's step after a bare `read_restart`; a `timestep` command issued after it makes `time` step * dt again. nvt.in, stage.in and kg's production.in all issue `timestep` after reading the checkpoint, so their resumed logs have the right time.
- **Repro:** an input with `read_restart` of a checkpoint at step 400 and no `timestep` command prints `400 0`; with `timestep 0.005` after it, `400 2`. nvt.in resumed from checkpoint.500.restart prints `500 5` (dt = 0.01), as it should.
- **Impact:** none. A stage or production file that stopped issuing `timestep` after `read_restart` would shift the time column of resumed runs.
- **Regression test:** none needed; `test_the_time_column_continues_after_a_resume` (tests/test_attractive_stages.py, needs LAMMPS) holds the right behaviour of nvt.in, and `test_a_ramp_interrupted_in_the_middle_continues_on_schedule` that of stage.in.
- **Fix:** none.

## D-027 — with volumes.json missing or unreadable, an attractive set takes a second mean volume and ends with productions in two boxes
- **Found:** 2026-12-10, by the code review of the shared attractive layer (WP7); reproduced here
- **Status:** fixed
- **Where:** src/polyequil/attractive/driver.py: `_check_replicas` and `_fix_volume` (kg's `_read_json` returns None for a missing and for an unreadable file alike)
- **Symptom:** the only record that a set's volume was fixed is volumes.json. Without it (deleted, or truncated by a crash) `_check_replicas` accepted any --replicas, `_fix_volume` averaged the volumes of the replicas now asked for and wrote a new volumes.json, and the replicas not yet produced ran in that box while the finished ones kept theirs. The set completed with exit status 0.
- **Repro:** `--replicas 2` to completion; delete `<set>/volumes.json`; the same command with `--replicas 3`: rep002 gets a production in the box of the mean over three, rep000 and rep001 keep the box of the mean over two, "set complete". The same with `'{"repl'` written into volumes.json.
- **Impact:** a set whose replicas do not share a box, without any message: S(k) and the fluctuations cannot be averaged over its replicas, and V is not one number. Only after volumes.json was lost or damaged.
- **Regression test:** `test_regression_D027_a_missing_volumes_json_does_not_give_a_second_box` and `test_regression_D027_an_unreadable_volumes_json_is_an_error` (tests/test_attractive_driver.py; seen failing). Example tests only.
- **Fix:** a volumes.json that exists and cannot be read stops the invocation before anything runs (the message names the file). `_fix_volume` compares the entry it is about to record with the box every replica was already given for a production (`set_volume` and `set_box_lengths` in the stage's record of its seeds.json, written by `_produce` before LAMMPS starts) and refuses with NO MEAN VOLUME, writing nothing, if a replica has another one. A missing volumes.json is therefore written again only as it was.

## D-028 — a replica that failed can be dropped from an attractive set by lowering --replicas
- **Found:** 2026-12-10, by the code review of the shared attractive layer (WP7); reproduced here
- **Status:** fixed
- **Where:** src/polyequil/attractive/driver.py: `_check_replicas`
- **Symptom:** before the first volume of a set is fixed nothing recorded its replicas, so after a replica failed its stage, the same command with a smaller --replicas averaged the others and completed the set. The documentation says a replica is never dropped.
- **Repro:** `--replicas 3` with rep002 failing its stage (exit 1, NO MEAN VOLUME); then `--replicas 2`: "set complete".
- **Impact:** the set's mean volume and ensemble exclude a replica chosen by its failure (a selection that can bias both). No message.
- **Regression test:** `test_regression_D028_a_failed_replica_cannot_be_dropped`; property test `test_replica_directories_beyond_the_count_are_refused` with the repro (3 made, 2 asked) pinned (tests/test_attractive_driver.py; seen failing).
- **Fix:** `_check_replicas` refuses a set that has rep* directories beyond the ones --replicas asks for, naming them. Asking for more replicas before the volume is fixed is still accepted.

## D-029 — on a signal, attractive replicas still queued get a resume record, a cut trajectory and a "resuming" line although LAMMPS never starts
- **Found:** 2026-12-10, by the code review of the shared attractive layer (WP7); reproduced here
- **Status:** fixed
- **Where:** src/polyequil/attractive/driver.py: `_resume` and `_resume_stage` (now `_continue`), `_run_stage`, `_produce`
- **Symptom:** after Ctrl-C or SIGTERM the thread pool still calls the queued replicas' tasks. `_Session.call` starts nothing once the stop flag is set, but the resume helpers had by then appended to "resumes" / "stage_resumes" in seeds.json, cut the trajectory back to the checkpoint and printed "resuming ... from step N".
- **Repro:** three replicas interrupted in a stage (or production) with checkpoints; run again and signal during the first continuation: rep001 and rep002 each gain a resume entry with a seed that was never used, and frames after the checkpoint are deleted from their trajectories.
- **Impact:** seeds.json lists continuations that did not happen (the next real one takes yet another seed: nothing is reused, the record is wrong), and frames of the interrupted attempt are lost earlier than needed. No result is changed.
- **Regression test:** `test_regression_D029_a_signal_leaves_no_record_of_continuations_not_started` (a stage and a production; tests/test_attractive_driver.py; seen failing). Example tests only.
- **Fix:** `_continue` checks the stop flag before every continuation and returns before recording, cutting or printing anything once it is set. What remains is the instant between that check and `_Session.call` taking its lock: a signal arriving exactly there leaves one record of a continuation that was not started.

## D-030 — polyequil-kg records and announces a resume that never starts when it is stopping on a signal
- **Found:** 2026-12-10, while fixing D-029 (the attractive driver's helper was written after this one)
- **Status:** fixed
- **Where:** src/polyequil/melts/driver.py: `_continue` (called from `_simulate`, from `_replica`); when found, `_resume` of the Kremer-Grest driver, a separate module then
- **Symptom:** as D-029: `_resume` appends to "resumes" in seeds.json, calls `truncate_dump` and prints "resuming <replica> from step N" before `_lammps`, which starts nothing when the session is stopping; the queued replicas of an interrupted invocation go through it.
- **Repro:** by reading the code (not run here): several replicas with production checkpoints, `--jobs 1`, signal during the first continuation.
- **Impact:** as D-029: a wrong record and frames cut early, no changed result.
- **Regression test:** `test_regression_D030_a_signal_leaves_no_record_of_resumes_not_started` (three replicas with production checkpoints, the signal with the first continuation; and one replica alone); property test `test_a_signal_leaves_no_record_of_continuations_not_started` (any number of replicas, the signal with any of their continuations) with the repro pinned (tests/test_melts_kg.py; the repro was run against kg's driver before the fix and failed: three "resuming" lines and three resume records for one LAMMPS call).
- **Fix:** kg's `_resume` is gone: polyequil-kg is `polyequil.melts.driver.main` with the Kremer-Grest model, and its production is continued by `_continue`, the function that carries the fix of D-029 (the stop flag is checked before anything is recorded, cut or printed). The same instant remains as there: a signal between that check and `_Session.call` taking its lock leaves one record of a continuation that was not started. The provenance was still written for replicas that never ran: D-035.

## D-031 — attractive productions ran at dt = 0.01 in a box fixed at dt = 0.005
- **Found:** 2026-12-10, by the physics review of the shared attractive layer (WP7); confirmed here
- **Status:** fixed
- **Where:** src/polyequil/attractive/driver.py: `_produce` did not pass `dt` to nvt.in, whose default is kg's 0.01; the stages and the switch-on were passed `dtnpt = DT_NPT = 0.005`
- **Symptom:** the volume of a set is fixed by constant-pressure stages at timestep 0.005, and the NVT production in that box ran at 0.01. The pressure of a Langevin melt depends on the timestep (discretisation error of the integrator), so the production was not at --pressure. --production-steps was documented in kg's terms (dt = 0.01).
- **Repro:** any model command: `-var dt` is absent from the nvt.in command line, and log.production.lammps has `timestep 0.01` while log.stage.lammps has `timestep 0.005`.
- **Impact:** every production of the attractive driver before the fix: a pressure offset between the stage and its production, of the size of the timestep dependence of the virial pressure (not measured here), and with it a small inconsistency in the density-index comparison, which assumes the production samples the state point the volume was fixed at.
- **Regression test:** `test_regression_D031_one_timestep_for_stages_switch_on_and_production`; `test_bad_times_and_steps_name_the_flag` for the option's validation (tests/test_attractive_driver.py; seen failing). Example tests only.
- **Fix:** one option, `--timestep` (default 0.005 tau), is passed to the switch-on and the stages as `dtnpt` and to the production as `dt`; times become steps of it. It is recorded in set.json (`timestep`, and `timestep_npt` as before) and seeds.json (`timestep`), and a set made with another one is refused. The LAMMPS files keep their variables and defaults; nvt.in's header says to pass `dt` by hand.

## D-032 — a failed stage continuation that had written a new checkpoint is followed by one from an older checkpoint when a checkpoint inside the averaging window exists
- **Found:** 2026-12-10, by the code review of the shared attractive layer (WP7); reproduced here
- **Status:** fixed
- **Where:** src/polyequil/attractive/driver.py: `_resume_stage` (now `_continue`): `newest > found[0][0]`
- **Symptom:** whether a failed continuation had made progress was decided by comparing the newest checkpoint after it with the newest file found before, including checkpoints inside the averaging window, which are never used. With such a file present the comparison was always false: the driver said the checkpoint "could not be continued", went back to an older one and ran the same steps again, recording a resume for each.
- **Repro:** checkpoints at 200, 400 and 1500 with the window starting after step 1000; the continuation from 400 writes 800 and fails: a second continuation from 200 follows in the same invocation.
- **Impact:** wasted run time and misleading messages and resume records; the trajectory was cut back further than needed. Needs a checkpoint inside the window, which stage.in does not write (a file left by hand or by an older version).
- **Regression test:** `test_regression_D032_a_failed_resume_after_a_new_checkpoint_does_not_go_back`; property test `test_the_newest_usable_checkpoint_ignores_the_window` with the repro pinned (tests/test_attractive_driver.py; seen failing).
- **Fix:** progress is "the newest usable checkpoint (not after the last step before the window) is newer after the attempt than before it" (`_newest`), for stages and productions alike.

## D-033 — a Hsu-Kremer test requires the pair functions to agree bit for bit between an array and its elements
- **Found:** 2026-12-10, in CI of #26 on ubuntu-latest (py3.11 and py3.13); the test passed on macOS (WP7)
- **Status:** fixed
- **Where:** tests/test_hsu_kremer.py (`test_pair_functions_take_arrays_and_refuse_bad_distances`)
- **Symptom:** the test compared `pair_energy(r).tolist()` with `[pair_energy(float(x)) for x in r]` by `==`. On Linux, NumPy evaluates the powers of an array and of a scalar by different routines, and the two differed in the last bits: 6.607118953252915 against 6.607118953252911 at r = 0.9 (relative difference 6e-16).
- **Repro:** `uv run pytest tests/test_hsu_kremer.py::test_pair_functions_take_arrays_and_refuse_bad_distances` on ubuntu-latest with the NumPy of CI; not reproduced on macOS.
- **Impact:** a test that fails on one platform; the potentials are not wrong, and nothing in the package relies on bit-identical array and scalar values.
- **Regression test:** the test itself, which now compares to a relative tolerance of 1e-12; CI on Linux is where it is seen.
- **Fix:** `pytest.approx(..., rel=1e-12)` for the energies and the forces in that test.

## D-034 — the provenance of a replica does not hash polyequil/_run.py
- **Found:** 2026-12-10, in the review of the step that made one driver of the two (WP7); introduced by the move to `polyequil.melts`, never merged
- **Status:** fixed
- **Where:** src/polyequil/melts/driver.py (`_hashed_files`); when found, `_provenance` and `_source` of the Kremer-Grest driver, a separate module then, from which the driver of the attractive models took its provenance
- **Symptom:** `write_json`, `MAX_SEED`, `lammps_info`, `default_jobs` and `read_json` were code of the drivers and of `_data.py`, files whose sha256 is in `seeds.json["provenance"]`. The move put them in src/polyequil/_run.py, which no record names: a change to how seeds are bounded or records are written no longer showed in the provenance of the replicas made with it.
- **Repro:** `polyequil-kg --runs R --kappa 1.5 --replicas 1 --n-chains 40 --n-beads 20 --lammps false`, then `seeds.json["provenance"]["sha256"]` of `rep000`: no key for `_run.py` (expected: one, with the file's hash).
- **Impact:** a gap in the record only; no result changes. A later invocation with another `_run.py` was not seen as a new provenance (`later_provenance` of the attractive models).
- **Regression test:** `test_regression_D034_the_provenance_hashes_the_shared_run_helpers` (tests/test_melts_kg.py) and `test_regression_D034_a_model_s_provenance_hashes_the_shared_run_helpers` (tests/test_melts_driver.py), both seen failing with `KeyError: '_run.py'` before the fix (the key is `../_run.py` now); property test `test_the_provenance_names_the_helpers_its_modules_import` (tests/test_melts_kg.py: for any model, protocol, prepack and stretch, a hashed module that imports `polyequil._run` comes with `_run.py` and the file's hash), with the repro pinned.
- **Fix:** the provenance lists the file always (the driver itself imports it). Since the records name files by their path from src/polyequil/melts/, its key is `../_run.py` (`_run.py` in the commit that fixed it, before the two drivers became one). Other modules of the package that the hashed ones import (`polyequil.errors`, `polyequil.io.lammps`, `polyequil.box`, `polyequil.reciprocal`) are not hashed, as before the move.

## D-035 — a stopping invocation adds its provenance to replicas for which LAMMPS never starts
- **Found:** 2026-12-10, in the review of the step that made one driver of the two (WP7); the same order of calls was in the driver of the attractive models before
- **Status:** fixed
- **Where:** src/polyequil/melts/driver.py: `_record_provenance`, called from `_simulate`, `_switch_on`, `_run_stage` and `_produce` before the stop flag was looked at
- **Symptom:** a replica whose files or versions differ from its recorded provenance got a `later_provenance` entry as soon as an invocation reached it, also when the invocation was stopping on a signal and started nothing for it. For `polyequil-kg` the entry also said `first_used_for: "production"` when no checkpoint existed and the whole protocol was run again with the new files.
- **Repro:** three `polyequil-kg` replicas with production checkpoints and a provenance of other files, `--jobs 1`, SIGTERM during the first continuation: exit status 143, one LAMMPS call, `resumes` of 1, 0 and 0 entries, but `later_provenance` of 1, 1 and 1 (expected 1, 0, 0).
- **Impact:** a wrong record only: seeds.json named files that produced nothing in that replica. No trajectory changes.
- **Regression test:** `test_regression_D035_a_signal_adds_no_provenance_for_replicas_not_run` (the repro; seen failing with one entry in each queued replica); property test `test_a_signal_leaves_no_record_of_continuations_not_started` (any number of replicas, the signal with any of their continuations; the repro pinned), which now also counts the `later_provenance` entries; `test_a_set_made_before_is_continued_and_keeps_its_first_provenance` pins the label of a replica run from its protocol (all in tests/test_melts_kg.py). Only the Kremer-Grest path has a test with a signal; the stages and productions of the other models go through the same function (`_start`), and their labels are pinned in tests/test_melts_driver.py.
- **Fix:** the provenance is recorded by `_start`, the one function that starts LAMMPS for a replica, after it has seen that the invocation is not stopping. The label is chosen where the run is started: "continued production" from a checkpoint, "protocol and production" otherwise ("<T> stage", "<T> production" and "switch-on" for the other models, as before). It says what the files were first used for: if every continuation fails and the protocol is then run again in the same invocation, the entry keeps "continued production", and the `resumes` list shows the attempts. The same instant remains as in D-029: a signal between the check and the start of the process leaves one entry for a run that did not start.

## D-036 — polyequil-kg gives up on a production once two checkpoints cannot be continued
- **Found:** 2026-12-10, in the review of the step that made one driver of the two (WP7), by comparing interrupted runs with `main`
- **Status:** fixed
- **Where:** `_resume` of the Kremer-Grest driver, a separate module until the two drivers became one (src/polyequil/kg/driver.py on `main`); its work is done by `_continue` of src/polyequil/melts/driver.py
- **Symptom:** after a continuation failed, `_resume` went on to the next older checkpoint only if no checkpoint newer than the one just tried existed (`_checkpoints(replica)[0][0] > step`). The failed newest checkpoint is still there on the second attempt, so the test was always true then: the replica was reported FAILED after two attempts, with exit status 1, and again on every later invocation, whatever older checkpoints it had. With every checkpoint unreadable the protocol was not run again either, although the user's guide says that a replica without a usable checkpoint starts again.
- **Repro:** one prepared replica with checkpoint.200, .400 and .600 of which the two newest cannot be read, `polyequil-kg` with the set's options: "resuming ... from step 600", "... from step 400", "FAILED", exit status 1 (expected: a third continuation from step 200, and exit status 0). Run against the driver before the merge with a stand-in for LAMMPS (two calls, exit 1) and by the reviewer with LAMMPS on `main` and three checkpoints overwritten.
- **Impact:** a production that could have continued needed its damaged checkpoints deleted by hand; no wrong result. With only the newest checkpoint unreadable the behaviour was and is the same.
- **Regression test:** `test_regression_D036_every_older_checkpoint_is_tried_then_the_protocol` (two of three unreadable; all three unreadable; one unreadable, which always worked); property test `test_a_production_continues_from_the_newest_checkpoint_that_can_be_read` (any subset of up to four checkpoints unreadable) with the repro pinned (tests/test_melts_kg.py). The function they would fail on no longer exists: the repro was run against `_kg_driver.py` of the commit before the merge and gave two calls and exit status 1.
- **Fix:** by the merge of the drivers: `_continue` asks whether the failed attempt left a newer usable checkpoint than there was before it (`_newest`, the fix of D-032), not whether a newer file exists. Every older checkpoint is tried, newest first, and a production of which none can be continued deletes them and starts again from the protocol. `resumes` in seeds.json keeps one entry per attempt.

## D-037 — polyequil-kg exits with status 0 when it skipped a replica that holds a .lock
- **Found:** 2026-12-10, in the review of the step that made one driver of the two (WP7); the Kremer-Grest driver did this from the start, and the driver of the other models did not
- **Status:** fixed
- **Where:** src/polyequil/melts/driver.py (`_replica`)
- **Symptom:** a replica whose directory holds a .lock was skipped and counted as finished: `_replica` returned True, the set stayed open, and the command ended with exit status 0 although that replica had not been run by it, and never would be if the .lock was left by a crash. `polyequil-grest` and `polyequil-hsu-kremer` (`_stage`, `_produce`) count the same replica as not finished and end with status 1, so one driver had two meanings of its exit status.
- **Repro:** `runs/N20_k1.5_fjc/rep001/.lock` exists; `polyequil-kg --runs runs --kappa 1.5 --replicas 3 --n-chains 40 --n-beads 20` with a LAMMPS that succeeds: "skip (locked by another run): .../rep001", nothing on stderr, exit status 0 (expected: status 1 and the reason on stderr).
- **Impact:** a job script that tests the exit status took an incomplete set for a complete one. No trajectory or record is wrong.
- **Regression test:** `test_regression_D037_a_replica_held_by_another_run_is_not_a_success` (the repro; seen failing with status 0); property test `test_the_exit_status_says_whether_every_replica_was_run` (any number of replicas, any of them held; the repro pinned), both in tests/test_melts_kg.py. They replace `test_a_locked_replica_is_skipped`, which asserted the status 0 and was wrong in that; what else it checked (the skip is printed, the held replica is not built) is asserted by the regression test.
- **Fix:** `_replica` returns False for a held replica and names it on stderr ("NOT RUN: ... holds a .lock"). The other replicas of the set are still run in the same invocation. A second invocation started on purpose while the first is working therefore ends with status 1 too: its status says that it did not see the set completed, which is true.

## D-038 — polyequil-kappa-t takes the seeds of a parent from its place among the finished replicas
- **Found:** 2026-12-10, while making the response commands read Grest and Hsu-Kremer sets (WP7); polyequil-chi had the same defect as D-017
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`_commands`: `langevin_seed(options["root_seed"], r, step, s)` with `r` from `enumerate(plan["parents"])`)
- **Symptom:** the spawn key of a run's Langevin seed held the parent's index in the sorted list of replicas found with their files, not its number. A replica that was added, or finished later, between two invocations moved every replica after it to another index: the runs still to be made for those then took the seeds of their neighbours' runs, and one parent's runs at different strains or ages could be made under two numberings.
- **Repro:** a set with rep000, rep002 and rep003 finished and rep001 not: the runs of rep002 have `langevin_seed(root, 1, step, strain)` (for the default root seed and step 0, strain index 0: 25689440; by number it is 369244620). After rep001 finishes they would be given the seeds by index 2.
- **Impact:** reproducibility of the response runs of a set that was measured before all its replicas existed; with `--jobs` and a rerun, runs of one parent from two numberings in one fit. The seeds were always valid and distinct within one invocation, so no single result is wrong. A complete set (rep000 to repN, all present at the first invocation) is not affected and keeps its seeds.
- **Regression test:** `test_regression_D038_seeds_follow_the_replica_number` (the repro, and the complete set as the nearby edge; seen failing with 25689440 against 369244620) and the property test `test_a_seed_depends_on_the_replica_s_number_and_stage_alone` (any replica numbers, each model; the repro pinned), both in tests/test_isothermal_compressibility.py.
- **Fix:** the key is (replica number, step, strain index), the number being the NNN of rep<NNN> (`polyequil.melts.runset.Production.number`); for a production of a thermal history the stage's index is appended. Output directories made from an incomplete set before the fix hold runs whose seeds are not the ones the scheme now names; their logs remain valid runs.

## D-039 — polyequil-kappa-t records its options only after every run, so a rerun with other options can mix runs
- **Found:** 2026-12-10, while making the response commands read Grest and Hsu-Kremer sets (WP7); D-016 is the same defect in polyequil-chi, fixed there
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`_check_recorded` reads kappa_T.json, which `_report` writes after all runs of the set finished)
- **Symptom:** the options that change the result (`RECORDED_OPTIONS`, and now the model and the temperature) are compared with kappa_T.json only. An invocation that failed or was stopped leaves finished runs and no kappa_T.json; a second invocation with another `--root-seed`, `--ktheta`, `--discard` or `--run-time` is then accepted, skips the runs that are finished (`_finished` looks for "Loop time of" alone) and fits them together with new runs made under the other options. The options then written to kappa_T.json are those of the last invocation, which can be false for every run in the directory, even when no new run was made.
- **Repro:** with a stand-in for LAMMPS that writes its variables next to each log: `polyequil-kappa-t SET --discard 1 --run-time 2` on a Kremer-Grest set with kappa 1.5 (60 runs, status 0); delete `SET/kappa_T/kappa_T.json`, which is what an interrupted invocation leaves (runs, no record); then the same command with `--root-seed 99`. Actual: status 0, 0 of 60 runs remade, and kappa_T.json records `"root_seed": 99` although every run was made with the seeds of root 20261209 (rep000/age0/eps+0 ran with 860739078; root 99 gives 638971722); a third invocation with the original options is then refused ("was made with other options"). Expected: the second invocation is refused. In review the second invocation also gave `--ktheta 3.0`, and the file then recorded `"ktheta": 3.0` for runs made at 1.5; since D-047 a stiffness other than the set's is refused, so that option can no longer be recorded falsely for a set whose seeds.json holds kappa, while `--root-seed`, `--discard` and `--run-time` still can.
- **Impact:** a kappa_T from runs of two parameter sets, with nothing in kappa_T.json saying so. Only after an invocation that did not finish, and only if the options are then changed. `--strains` and `--ages` choose other run directories and are not affected; a shorter `--run-time` or `--discard` changes the number of steps of the new runs only.
- **Regression test:** `test_regression_D039_options_are_recorded_before_the_first_run` (the repro, with `--discard` and `--run-time` as the nearby edges), `test_an_old_kappa_t_folder_is_still_accepted`, and the property test `test_recorded_options_refuse_any_change` (any change of a recorded option, the model or the temperature is refused naming options.json; the repro's root seed 20261209 -> 99 pinned), tests/test_isothermal_compressibility.py
- **Fix:** as for D-016: `_record_options` writes OUT/options.json (the options with the model and the temperature) with `_run.record_options` before the first run and compares with it. A directory made before options.json existed takes it from its kappa_T.json (`_legacy_options`, with the defaults of D-052 and the unreadable-file message of D-050), so that its runs are kept under their own options. A directory an old invocation left with runs and no kappa_T.json was at first recorded under the present options; it is refused since D-148.

## D-040 — polyequil-kappa-t and polyequil-chi take no lock, so two invocations can run in the same directories
- **Found:** 2026-12-10, while making the response commands read Grest and Hsu-Kremer sets (WP7)
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py and src/polyequil/orientational_susceptibility/driver.py (`_commands`, `_run`)
- **Symptom:** the melt driver holds a `.lock` in a replica while it works there; the response commands hold none. Two invocations on the same set and output directory at the same time (two batch jobs, say) both find a run unfinished and both start LAMMPS in its directory: the two processes write the same log.lammps, and `_finished` then reads a file with interleaved or truncated thermo rows. Nor do they look at the melt driver's `.lock`: a replica whose production is being continued is not yet finished (no final.restart), so it is left out rather than read half-written (that this happened without a message is D-051).
- **Repro:** with a stand-in for LAMMPS that appends its process ID to `starts.txt` in the run directory and sleeps 0.3 s: two `polyequil-kappa-t SET --discard 1 --run-time 2 --jobs 4` started together on a Kremer-Grest set of four replicas. Actual: both exit 0 and all 60 run directories hold two process IDs (each run was started twice); the same with `polyequil-chi SET`, 28 of 28. Expected: the second invocation stops with a message that the output directory is in use.
- **Also seen (2026-12-11):** the outcome depends on the timing. In a second run of the same repro one of the two `polyequil-kappa-t` invocations exited 1 and the other 0, and likewise for `polyequil-chi` (28 of 28 run directories started twice): an invocation that reads a log while the other is rewriting it finds the run unfinished and reports it as failed.
- **Impact:** corrupted logs of the runs both invocations made, which the analysis may read without an error (a log whose last block is whole passes `_finished`); wasted run time. A single invocation, the documented use, is not affected.
- **Regression test:** `test_regression_D040_a_kappa_t_folder_in_use_is_refused` (status 1 since D-147), tests/test_isothermal_compressibility.py, and `test_regression_D040_a_chi_folder_in_use_is_refused`, tests/test_orientational_susceptibility.py (the test holds the lock as a first invocation would; the nearby edge: the lock is released at the end); the property tests of `output_lock` are in tests/test_run.py
- **Fix:** both commands hold `_run.output_lock(OUT)` (flock on OUT/.lock, released by the operating system however the process ends) from before the options are recorded until the result is written; a second invocation is refused with "is in use by another invocation" and changes nothing. As for polyequil-artifacts, the lock is only as good as the filesystem's flock across hosts.

## D-041 — the run-set reader does not check the temperature and timestep of a stage, and leaks StopIteration
- **Found:** 2026-12-11, in review of the run-set reader (WP7)
- **Status:** fixed
- **Where:** src/polyequil/melts/runset.py (`_stages`, `_production`)
- **Symptom:** `_stages` checked that a stage's `t_stop` and `timestep` are numbers, not that they are positive and finite. Python's json reads `NaN` and `Infinity`, so a seeds.json with `"t_stop": NaN` made `temperatures` return `[nan]`, and `productions` then raised the builtin `StopIteration` from a `next(...)` without a default (NaN equals no stage's temperature). Both response commands catch `ValidationError`, `FormatError` and `OSError` only, and ended with a traceback and status 1.
- **Repro:** a Grest set whose seeds.json holds `"stages": {"T0.5": {"index": 0, "t_stop": NaN, "timestep": 0.005}}`: `runset.temperatures(set)` returned `[nan]` (also `[inf]`, `[-0.5]`, `[0]` for those values) and `runset.productions(set)` raised `StopIteration`; expected a `ValidationError` naming the seeds.json and the value.
- **Impact:** a damaged or hand-edited record gave a traceback instead of a message, or (for a negative or infinite temperature named with --temperature) a refusal by `Production` that did not name the file. No result was computed from such a record.
- **Regression test:** `test_regression_D041_a_stage_needs_a_positive_finite_temperature_and_timestep` and the property test `test_a_stage_record_with_a_bad_number_is_refused` (repro pinned), tests/test_melts_runset.py
- **Fix:** `_stages` requires an index of at least 0 and a positive, finite `t_stop` and `timestep`, and names the file and the record; `_production` has no `next` without a default.

## D-042 — the run-set reader reads an unreadable seeds.json as a Kremer-Grest record
- **Found:** 2026-12-11, in review of the run-set reader (WP7)
- **Status:** fixed
- **Where:** src/polyequil/melts/runset.py (`_replicas`, `forcefield_variables`: `read_json(...) or {}`)
- **Symptom:** a seeds.json that exists and is not a JSON object (truncated, or a list) was treated like a missing one, which legitimately means "a Kremer-Grest replica made before the model was recorded".
- **Repro:** a Grest set of four finished replicas with every seeds.json replaced by `{oops`: `temperatures` returned `[1.0]` and `productions` `[]`, so the commands said "0 finished replica(s)". With one of the four damaged: "the replicas differ in model: grest, kg". A Kremer-Grest set with one damaged record was accepted. Expected each time: a `ValidationError` naming the file.
- **Impact:** a wrong statement of the cause, and for a set of a model with a switch-on whose records are all damaged, a reading as Kremer-Grest at T = 1 (it then finds no final.restart in the replica directories, so nothing was run with the wrong force field).
- **Regression test:** `test_regression_D042_an_unreadable_record_is_not_a_kremer_grest_record` and the property test `test_a_seeds_file_that_is_no_json_object_is_refused` (repro pinned), tests/test_melts_runset.py
- **Fix:** only a missing seeds.json is an empty record (`_seeds`); one that exists and does not parse to an object raises `ValidationError` with its path.

## D-043 — model_variables and forcefield_variables of the run-set reader do not validate
- **Found:** 2026-12-11, in review of the run-set reader (WP7)
- **Status:** fixed
- **Where:** src/polyequil/melts/runset.py (`model_variables`, `forcefield_variables`)
- **Symptom:** `model_variables({"model": "x"})` raised `AttributeError`; a `variables` that is not a mapping was returned as it was and raised `TypeError` in `forcefield_variables`; `forcefield_variables(production, ktheta=float("nan"))` returned NaN as the stiffness and `ktheta="x"` raised a builtin `ValueError`; a non-numeric or non-finite `kappa` in seeds.json was read with `float()`.
- **Repro:** the four calls above; expected `ValidationError` each time. Through the commands: `polyequil-kappa-t SET --ktheta nan` ran LAMMPS with `-var ktheta nan` and recorded it (status 0).
- **Impact:** builtin exceptions outside the documented ones, and a NaN stiffness passed to LAMMPS. The `--ktheta nan` case predates the reader.
- **Regression test:** `test_regression_D043_the_variables_of_a_force_field_are_validated` and the property test `test_a_model_record_without_a_mapping_of_variables_is_refused` (repro pinned), tests/test_melts_runset.py; `test_regression_D043_a_stiffness_that_is_not_finite_is_a_usage_error`, tests/test_isothermal_compressibility.py
- **Fix:** `model_variables` requires a mapping of names to strings or finite numbers; `forcefield_variables` and `kappa` require finite numbers; all raise `ValidationError`, listed under Raises. Both commands refuse a `--ktheta` that is not finite as a usage error.

## D-044 — a directory named like a replica but not rep<digits> is left out of a set without a message
- **Found:** 2026-12-11, in review of the run-set reader (WP7)
- **Status:** fixed
- **Where:** src/polyequil/melts/runset.py (`_replicas`)
- **Symptom:** the reader listed the directories named exactly `rep<digits>` and ignored any other `rep*` directory. Before the reader, `polyequil-chi` refused such a set ("not a replica directory name (repNNN): 'rep000.bak'") and `polyequil-kappa-t` counted the directory as one more independent parent.
- **Repro:** a Kremer-Grest set with a copy `rep000.bak/` next to `rep000/` ... `rep003/`: `runset.productions(set)` returned four productions and no message; expected a `ValidationError` naming `rep000.bak`. Nearby: `rep1/` next to `rep001/` gave two productions with the number 1, hence the same seeds.
- **Impact:** a copy or backup inside a set was silently skipped (it was double-counted as a parent by kappa_T before, which broke the independence of the parents); two directories with one number would have shared their Langevin seeds.
- **Regression test:** `test_regression_D044_a_directory_that_is_not_rep_digits_is_refused` (tests/test_melts_runset.py, and through polyequil-chi in tests/test_orientational_susceptibility.py) and the property test `test_any_rep_directory_without_a_number_is_refused` (repro pinned), tests/test_melts_runset.py
- **Fix:** `_replicas` raises `ValidationError` for a directory whose name starts with `rep` and is not `rep<digits>`, and for two directories with the same number.

## D-045 — the run-set reader returns no production for a directory that does not exist
- **Found:** 2026-12-11, in review of the run-set reader (WP7)
- **Status:** fixed
- **Where:** src/polyequil/melts/runset.py (`temperatures`, `productions`)
- **Symptom:** `productions(Path("nope"))` and `temperatures(Path("nope"))` returned `[]`, as for a directory without replicas: a placeholder for an undefined result (AGENTS.md section 3.5).
- **Repro:** the two calls; expected a `ValidationError` naming the path. Through the commands a mistyped set gave "0 finished replica(s) ... error bars need at least 2".
- **Impact:** a misleading message for a mistyped path; no result.
- **Regression test:** `test_regression_D045_a_set_that_does_not_exist_is_refused`, tests/test_melts_runset.py
- **Fix:** `_replicas` raises `ValidationError` unless the set is a directory. A directory that holds no replica still gives `[]`, which is documented.

## D-046 — runset.Production does not validate its number, stage, model or the types of its numbers
- **Found:** 2026-12-11, in review of the run-set reader (WP7)
- **Status:** fixed
- **Where:** src/polyequil/melts/runset.py (`Production.__post_init__`)
- **Symptom:** `Production(replica, -3, replica, "", 1.0, 0.01, 2.0, stage=-1)` was accepted, and `temperature="1"` raised the builtin `TypeError` from `math.isfinite`.
- **Repro:** the two calls; expected `ValidationError` naming the field and the value.
- **Impact:** none through the reader, which builds productions from checked records; a caller constructing one by hand got a negative number into the seed key (NumPy then raised `ValueError`).
- **Regression test:** `test_regression_D046_a_production_validates_every_field` and the property test `test_a_production_refuses_what_is_not_a_positive_number` (repro pinned), tests/test_melts_runset.py
- **Fix:** `__post_init__` requires a replica number and stage index of at least 0 (integers, not bool), a non-empty model name, and real, positive, finite temperature, timestep and damping time.

## D-047 — polyequil-kappa-t and polyequil-chi accept a --ktheta other than the stiffness the set was produced with
- **Found:** 2026-12-11, in the physics review of the response commands on Grest and Hsu-Kremer sets (WP7); the option has behaved so since the commands were added
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py and src/polyequil/orientational_susceptibility/driver.py (`_ktheta`)
- **Symptom:** `--ktheta` replaced `kappa` of seeds.json without a check, so the response runs could have another bending stiffness than the production they continue, against the stated protocol ("the force field of production"). For Hsu-Kremer, whose forcefield.in takes its bending from a table and never reads `${ktheta}`, the option changed nothing and was still recorded as `options.ktheta`.
- **Repro:** on a Grest set with `kappa` 1.5: `polyequil-kappa-t SET --temperature 0.7 --ktheta 0 --ages last` planned and ran 20 runs at k_theta = 0 with no refusal; expected a refusal, as for a `--dt` other than the set's. On a Hsu-Kremer set the same command recorded `"ktheta": 0.0` for runs made with the kappa = 1.5 tables.
- **Impact:** a kappa_T or chi of another model than the set's, labelled as the set's, when the option was given a differing value; for Hsu-Kremer a record that is false. The default (no `--ktheta`) was always right.
- **Regression test:** `test_regression_D047_a_stiffness_other_than_the_sets_is_refused` (the reader and both commands) and the property test `test_the_stiffness_of_a_set_is_its_recorded_kappa` (repro pinned), tests/test_melts_runset.py, tests/test_isothermal_compressibility.py and tests/test_orientational_susceptibility.py
- **Fix:** `runset.kappa(productions, ktheta)` is the one rule: the set's recorded `kappa` (the replicas must agree); a `ktheta` that differs from it is refused; `ktheta` is used only for replicas whose seeds.json records no kappa. Both commands use it and their own `_ktheta` are gone.

## D-048 — a model's recorded LAMMPS variables can replace those of a response command
- **Found:** 2026-12-11, in review of the response commands (WP7)
- **Status:** fixed
- **Where:** src/polyequil/melts/runset.py (`forcefield_variables`), src/polyequil/isothermal_compressibility/driver.py and src/polyequil/orientational_susceptibility/driver.py (`_commands`: `values | forcefield`)
- **Symptom:** the variables a model recorded in seeds.json (`model.variables`) were merged over the command's own without a check. The melt driver refuses a model variable that shadows one of its own names, but its list does not hold the response files' names (`step`, `eps`, `h`, `datafile`, ...).
- **Repro:** a Grest set whose seeds.json holds `"model": {"name": "grest", "variables": {"temp": 9.9, "dt": 1.0}}`: `polyequil-kappa-t SET` passed `-var temp 9.9 -var dt 1.0` to LAMMPS with no message; expected a refusal naming the variables.
- **Impact:** none for the models that exist (`hkpairpoints`, `hkanglepoints`, `hkbend` clash with nothing); a future model, or an edited record, could silently replace the temperature, the timestep, the frame or the field strength of a response run.
- **Regression test:** `test_regression_D048_a_model_variable_may_not_replace_the_commands` and the property test `test_any_reserved_name_among_the_model_variables_is_refused` (repro pinned), tests/test_melts_runset.py; the commands in tests/test_isothermal_compressibility.py and tests/test_orientational_susceptibility.py
- **Fix:** `forcefield_variables(production, ktheta, reserved)` raises `ValidationError` if a model variable is named `model`, `ktheta`, `tables` or one of `reserved`; both commands pass their `LAMMPS_VARIABLES`.

## D-049 — a response run of a set under a path with a space fails inside LAMMPS
- **Found:** 2026-12-11, in review of the response commands (WP7); present since the commands were added
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/response.in (`read_data ${datafile}`, `read_dump ${dumpfile}`), src/polyequil/orientational_susceptibility/response.in (`read_restart ${restart}`), src/polyequil/melts/runset.py (`forcefield_variables`)
- **Symptom:** LAMMPS splits a substituted variable at spaces, so a set under a directory with a space in its name was accepted and every run failed. The reader checked one such path only, `tables`, and that for every model with a switch-on: a Grest set, whose forcefield.in never reads `${tables}`, was refused needlessly.
- **Repro:** `polyequil-kappa-t "with space/kg/N20_k0.0_fjc" --ages last --run-time 20 --discard 5` (LAMMPS 22 Jul 2025): "20 run(s) FAILED", each log ending `ERROR: Unknown read_data keyword space/kg/N20_k0.0_fjc/rep001/initial.data (src/read_data.cpp:340)`. Expected: a refusal before any run, naming the path.
- **Impact:** wasted starts and an error message from inside LAMMPS; no wrong result.
- **Regression test:** `test_regression_D049_a_path_with_a_space_is_refused_before_lammps` and the property test `test_a_path_with_white_space_is_no_lammps_path` (repro pinned), tests/test_melts_runset.py, tests/test_isothermal_compressibility.py and tests/test_orientational_susceptibility.py
- **Fix:** `runset.lammps_path` is the one check; `polyequil-kappa-t` passes its data file and dump through it, `polyequil-chi` its restart file, and `forcefield_variables` the tables folder only when it holds a file.

## D-050 — a kappa_T.json that cannot be read gives a traceback
- **Found:** 2026-12-11, in review of the response commands (WP7)
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`_check_recorded`: `json.loads(path.read_text())`)
- **Symptom:** a truncated kappa_T.json in the output directory raised `json.decoder.JSONDecodeError`, which `main` does not catch.
- **Repro:** a finished `polyequil-kappa-t SET`, then `SET/kappa_T/kappa_T.json` overwritten with `{oops`, then the command again: a traceback and status 1; expected a usage error naming the file, as `polyequil-chi` gives for its options.json.
- **Impact:** a traceback instead of a message.
- **Regression test:** `test_regression_D050_a_result_file_that_cannot_be_read_is_named`, tests/test_isothermal_compressibility.py
- **Fix:** `_check_recorded` reads with `read_json` and raises `ValidationError` naming the file.

## D-051 — the response commands leave unfinished replicas out of a set without saying so
- **Found:** 2026-12-11, in review of the response commands (WP7); first noted under D-040
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py and src/polyequil/orientational_susceptibility/driver.py (`_productions`, `main`)
- **Symptom:** a replica whose production is not finished (no final.restart, for example while polyequil-kg continues it) is not measured, and nothing printed says which replicas were left out or why.
- **Repro:** a Kremer-Grest set with rep000 and rep001 finished and rep002, rep003 not: `polyequil-kappa-t SET` exits 0 and its only trace is "2 parents" in the planning line; expected a line naming rep002 and rep003 and the reason.
- **Impact:** a result from fewer parents than the user believes the set has (the error bar is still that of the parents measured; `parents` in the JSON lists them).
- **Regression test:** `test_regression_D051_unfinished_replicas_are_named`, tests/test_melts_runset.py, tests/test_isothermal_compressibility.py and tests/test_orientational_susceptibility.py
- **Fix:** `runset.unfinished_note` gives the sentence; both commands print it.

## D-052 — polyequil-kappa-t accepts a result file without a model and temperature for a set of any model
- **Found:** 2026-12-11, in review of the response commands (WP7)
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`_check_recorded`: `if name in record`)
- **Symptom:** the model and temperature of a reused output directory were compared only if kappa_T.json held them. A file made before they were recorded (when every set was Kremer-Grest at T = 1) was therefore accepted for a Grest or Hsu-Kremer set pointed at it with `--out`, whereas `polyequil-chi` reads such a file as Kremer-Grest at T = 1 and refuses.
- **Repro:** a kappa_T.json without `model` and `temperature` in OUT, then `polyequil-kappa-t GREST_SET --out OUT` with the same options: accepted, finished runs of the Kremer-Grest set would be analysed as the Grest set's; expected "was made with other options".
- **Impact:** runs of two sets in one analysis, only with `--out` pointed at an old directory of another set.
- **Regression test:** `test_regression_D052_an_old_result_file_is_a_kremer_grest_one`, tests/test_isothermal_compressibility.py
- **Fix:** absent keys are read as `runset.KG` and `runset.KG_TEMPERATURE` (`RECORDED_STATE`).

## D-053 — the cross-check of kappa_T against volume fluctuations uses a hand-set factor
- **Found:** 2026-12-11, in the standards and physics reviews of the response commands (WP7)
- **Status:** fixed
- **Where:** tests/test_isothermal_compressibility.py (`FLUCTUATION_FACTOR = 1.5`, the two `lammps` + `slow` tests of the Grest and Hsu-Kremer sets)
- **Symptom:** the tests accepted a response kappa_T within a factor 1.5 of the fluctuation value of two replicas, a hand-tuned constant where docs/dev/testing.md section 3 asks for a tolerance from standard errors; the comment claimed the fluctuation value is good "to some 15 %".
- **Repro:** the reviewer's four-replica sets (40 x 20 beads): fluctuation kappa_T per replica 0.036, 0.036, 0.068, 0.035 for Hsu-Kremer at T = 0.8, and a ratio response / fluctuation of 1.60 for the replica pair (0, 1): outside the factor on another realisation. Runs with the wrong force field (WCA on the Grest set: ratio 0.69) or temperature (T = 1.0 on the 0.7 set: 0.79) are inside it.
- **Impact:** tests only: a band that can fail by chance on another platform and that does not detect the errors the comment suggested it guards against.
- **Regression test:** not applicable (a defect of the tests); the tests now state what they show.
- **Fix:** four replicas, and a tolerance of `STANDARD_ERRORS` combined standard errors computed from the replica scatter of both estimates; the docstring says the comparison is a consistency check and that the log-line and temperature assertions guard the force field and the temperature.

## D-054 — the default field strengths of polyequil-chi carry float noise, so the same strengths typed are refused
- **Found:** 2026-12-11, in the standards review of polyequil-chi on Grest and Hsu-Kremer sets (WP7); introduced with the strengths scaled by the temperature, never released
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/driver.py (`default_strengths`: `ratio * temperature`; `_record_options` compares the lists exactly)
- **Symptom:** the defaults are `conventions.CHI_DEFAULT_FIELD_OVER_T` times the temperature in floating point, and options.json recorded the products as they came.
- **Repro:** a Grest set at T = 0.7: `polyequil-chi SET` records `"strengths": [0.034999999999999996, 0.06999999999999999, 0.13999999999999999]`; `polyequil-chi SET --strengths 0.035 0.07 0.14` is then refused with "was made with other options", status 1. Expected: the same strengths, 0 runs to do. T = 1.0 and 0.5, the temperatures of the doctest, happen to give exact products.
- **Impact:** a rerun that names the default strengths was refused, and the recorded strengths and the `h` passed to LAMMPS were not the numbers the documentation states. chi is not affected beyond the 1e-16 relative difference in h.
- **Regression test:** `test_regression_D054_a_default_strength_equals_the_same_number_typed` and the property test `test_a_strength_survives_being_written_and_typed` (repro pinned), tests/test_orientational_susceptibility.py
- **Fix:** `conventions.CHI_STRENGTH_DIGITS` (12 significant digits) and `driver.round_strength`: defaults, typed strengths and the strengths read from options.json all go through it. Kremer-Grest strengths (T = 1) are unchanged.

## D-055 — linear_strain returns a positive strain for a box that shrinks by one ulp
- **Found:** 2026-12-11, while working on WP11 (README rewrite); unrelated to it
- **Status:** fixed
- **Where:** src/polyequil/melts/volume.py (`linear_strain`), seen in tests/test_melts_volume.py (`test_linear_strain_takes_the_volume_to_the_target`)
- **Symptom:** the docstring says the strain is positive only if the box grows, and the property test asserts that sign. `(target / volume)^(1/3) - 1` rounds up when target and volume differ in the last bit.
- **Repro:** `linear_strain(1.0000000000000002, 1.0)` returns `2.220446049250313e-16`; expected a value <= 0. Hypothesis finds it in the default `dev` profile on main 4bec367 and replays it from the local database.
- **Impact:** a strain of order 1e-16 with the wrong sign; no physical effect on any box. The full local `uv run pytest` fails on this test once Hypothesis has found the example.
- **Regression test:** tests/test_melts_volume.py::test_regression_D055_strain_has_the_sign_of_the_volume_change (the repro, its mirror and a one-ulp shrink at 1000), and the property test `test_linear_strain_takes_the_volume_to_the_target` with both pinned by `@example`
- **Fix:** `math.cbrt` is not correctly rounded and differs between libm versions: on macOS arm64 with Python 3.12 in 2026-12 the repro gives -1.1e-16 (right) but its mirror `linear_strain(1.0, 1.0000000000000002)` gives 0.0 for a growing box. The strain is now computed as `(target - volume) / volume / (c^2 + c + 1)` with `c = cbrt(target / volume)`, the identity c - 1 = (c^3 - 1) / (c^2 + c + 1): the numerator carries the exact sign of target - volume, equal volumes give exactly 0.0, and the value changes by at most a few ulp. The sign assertion of the property test is unchanged.

## D-056 — detection_threshold reads a NaN diagnostic or reference as "not detected"
- **Found:** 2026-12-11, in the software and standards reviews of detection_threshold (WP8, #37); never released
- **Status:** fixed
- **Where:** src/polyequil/indices.py (`_score`, `detection_threshold`: `scores > threshold`)
- **Symptom:** `Estimate` accepts a non-finite value, a NaN score compares False against the threshold, so the level counts as a clean non-detection.
- **Repro:** `detection_threshold([Estimate(nan, 1), Estimate(9, 1)], [0, 0.1], reference=Estimate(0, 1))` returns lambda* = 0.1 and no false positive although the control was never tested; a NaN reference returns lambda* = inf ("undetectable"). Expected: ValidationError.
- **Impact:** a failed diagnostic (e.g. a NaN slice upstream) silently turns into a sensitivity.
- **Regression test:** `test_regression_D056_a_non_finite_diagnostic_raises`, tests/test_indices.py
- **Fix:** `_detection_shape` raises ValidationError naming the amplitude (or the reference) whose value is not finite.

## D-057 — detection_threshold crashes when an error is wider than its value
- **Found:** 2026-12-11, in the software review of detection_threshold (WP8, #37); never released
- **Status:** fixed
- **Where:** src/polyequil/indices.py (`detection_threshold`: the output shape broadcasts the values only)
- **Symptom:** `Estimate` allows an error that broadcasts wider than its value; the scores then do not fit the pre-allocated array.
- **Repro:** `detection_threshold([Estimate(0.0, [1.0, 2.0]), Estimate(9.0, [1.0, 2.0])], [0, 0.1], reference=Estimate(0.0, 1.0))` raises a bare `ValueError: setting an array element with a sequence`. Expected: a result over two slices (or ValidationError for shapes that do not broadcast).
- **Impact:** a crash with an exception type the package promises not to raise; no wrong number.
- **Regression test:** `test_regression_D057_an_error_wider_than_its_value_sets_the_shape`, tests/test_indices.py
- **Fix:** the score shape broadcasts the errors as well as the values; shapes that do not broadcast raise ValidationError naming them.

## D-058 — the false-positive rate of detection_threshold is twice nominal at M = 16
- **Found:** 2026-12-11, in the scientific review of detection_threshold (WP8, #37); never released
- **Status:** fixed
- **Where:** src/polyequil/indices.py (`detection_threshold`: a normal threshold z on a score whose errors are estimated); tests/test_indices.py (the acceptance test passed the true sigma as the error, so it could not see this)
- **Symptom:** with errors estimated from M replicas the score is a Welch t, not a normal: the lambda = 0 control fires more often than the nominal erfc(3 / sqrt 2) = 0.27 %, and more so for small M or a negligible reference error.
- **Repro:** 200 000 slices, control and reference each the mean and standard error of 16 standard-normal draws: false-positive rate 0.55 % (seed 57), expected 0.27 %.
- **Impact:** in WP10 the control would fire at two to three times the stated rate, readable as residual non-equilibrium; every lambda* is biased low by the same excess.
- **Regression test:** `test_regression_D058_control_rate_is_nominal_at_sixteen_replicas`, tests/test_indices.py
- **Fix:** the score is compared with the two-sided Student t quantile at alpha = erfc(z / sqrt 2) with Welch-Satterthwaite degrees of freedom from the new required `replicas` and `reference_replicas`; the acceptance test now draws 16 replicas per slice (rates 0.25 % and 0.27 % against 0.27 %, reference of 16 and of 8 replicas).

## D-059 — Detection freezes the caller's arrays and does not survive pickling
- **Found:** 2026-12-11, in the software and standards reviews of detection_threshold (WP8, #37); never released
- **Status:** fixed
- **Where:** src/polyequil/indices.py (`Detection.__post_init__`)
- **Symptom:** the constructor calls `setflags(write=False)` on the arrays it is given instead of copying them, validates nothing (a list raises AttributeError), and has no `__eq__` or `__reduce__` (docs/dev/style.md section 4), so a pickled result comes back writable.
- **Repro:** `a = np.zeros(2); Detection(a, ...)` leaves `a.flags.writeable` False; `pickle.loads(pickle.dumps(result)).score.flags.writeable` is True.
- **Impact:** a caller's own array becomes read-only as a side effect; results passed between processes lose their immutability.
- **Regression test:** `test_regression_D059_detection_copies_its_arrays`, tests/test_indices.py
- **Fix:** `Detection` copies and checks every field with `frozen_array` and has `__eq__` and `__reduce__`, like `Box`.

## D-060 — a response measured once is counted twice in the detection score
- **Found:** 2026-12-11, in the scientific review of detection_threshold (WP8, #37)
- **Status:** fixed (WP8 PR D, #42; deferred there from the artifact-operator PR by decision of the maintainer)
- **Where:** src/polyequil/indices.py (`detection_threshold`, `_score`), when the diagnostics are indices (`density_index`, `orientational_index`) sharing one kappa_T or chi
- **Symptom:** the shared response's error cancels in d(lambda) - d_ref but enters the combined standard error of both, so the score is too small.
- **Repro:** S with 5 % error, a shared chi with 2 % error: control rate 0.12 % (5 % error: 0.004 %) instead of 0.27 % (reviewer's simulation).
- **Impact:** a conservative test and lambda* biased high, wherever indices with one shared response are compared. Comparing the fluctuation side (S0, S_Q(0)) instead avoids it. Whether the artifact replicas are disjoint from the reference ones is also open: if the operators act on the reference configurations, the lambda = 0 control is the reference itself.
- **Regression test:** `test_regression_D060_a_shared_response_does_not_enter_the_score` (200 000 slices at M = 16; the naive route, index estimates with the shared chi's error propagated and scored by unpaired Welch, fired at 0.0995 % against 0.27 %) and the property test `test_paired_detection_ignores_parent_offsets_and_a_common_response` (the repro pinned by `@example`), tests/test_artifact_response_analysis.py
- **Fix:** branches of the same parents are never scored unpaired. `polyequil.artifact_response.analysis.paired_detection` scores every level and the second lambda = 0 branch by `paired_estimate` against the first lambda = 0 branch, with an exact zero reference and M replicas on both sides (`conventions.DETECTION_PAIRED_SCORE`): a factor or offset shared by every branch of a parent, one measured response included, cancels from the paired difference, so it is not in the error either. The artifact levels branch from the same parent frames as the control (design section 4), which settles the second question. `detection_threshold` is unchanged; its note and `conventions.DETECTION_SCORE` now say when an unpaired score is valid.

## D-061 — Estimate compares by identity and comes back writable from a pickle
- **Found:** 2026-12-11, in the standards review of detection_threshold (WP8, #37); present since `Estimate` was added (WP5)
- **Status:** fixed
- **Where:** src/polyequil/indices.py (`Estimate`)
- **Symptom:** docs/dev/style.md section 4 asks data types for an explicit `__eq__` and a `__reduce__` through the constructor; `Estimate` has neither (`eq=False`).
- **Repro:** `pickle.loads(pickle.dumps(Estimate(1.0, 0.1))).value.flags.writeable` is True; `Estimate(1, 0) == Estimate(1, 0)` is False.
- **Impact:** an Estimate passed between processes can be modified; equal estimates do not compare equal. No number is wrong.
- **Regression test:** `test_regression_D061_estimate_compares_by_value_and_pickles_read_only` and the property test `test_estimate_survives_pickling_equal_and_read_only`, tests/test_indices.py
- **Fix:** `Estimate` has `__eq__` (values and errors equal, NaN matching NaN), `__hash__ = None`, and a `__reduce__` through the constructor, as `Detection` does.

## D-062 — stiffen moves the beads of long chains further than it needs to
- **Found:** 2026-12-11, in the scientific review of the artifact operators (WP8, #38); never released. IDs D-055 to D-061 were taken by #35 and #37.
- **Status:** fixed
- **Where:** src/polyequil/artifacts.py (`stiffen`: each chain rebuilt from its first bond, then rotated onto its end-to-end direction)
- **Symptom:** small changes at every bond angle add up along the chain, so the far end swings by order one, and restoring only the end-to-end direction leaves more of that than a rigid motion has to. The docstring and docs/design.md section 4 called the operator local.
- **Repro:** freely rotating chains (c = 0.3, bond 0.965), 200 per length: RMS bead displacement at lambda = 0.1 is 0.50 sigma for N = 50, 1.97 for N = 200 and 5.12 for N = 500 (R_g 3.5, 7.3, 11.9); at lambda = 0.4 it reaches 12.8 sigma for N = 500.
- **Impact:** for N >= 200 the operator destroys interchain packing, and the relaxation then acts like a push-off: the wrong artifact, and a density artifact on top.
- **Regression test:** `test_regression_D062_the_fit_moves_long_chains_less` and the property test `test_stiffen_places_each_chain_closest_to_where_it_was`, tests/test_artifacts.py
- **Fix:** `stiffen` still rebuilds whole chains: a LAMMPS pilot on the N = 50 Kremer-Grest productions (4 parents, k_theta 0 and 1.5) showed that blocks of 4 to 6 bonds, each fitted back, relax completely within 0.2 tau (only the bend angles change), while whole-chain stiffening at lambda = 0.4 still raises R^2(49) by 35 % after 200 tau. A mismatch that persists must change the large-scale shape, so displacement growing with N is inherent. The end-to-end rotation is replaced by a least-squares rigid fit (`_fit`, Kabsch), which minimises it: N = 500 at lambda = 0.1 now 3.2 sigma (was 5.1), N = 50 Kremer-Grest frames 0.37 sigma (was 0.55); the docstring and docs/design.md section 4 state the displacement instead of claiming locality.

## D-063 — a straight bond angle breaks the torsion frame of stiffen
- **Found:** 2026-12-11, in the software review of the artifact operators (WP8, #38); never released
- **Status:** fixed
- **Where:** src/polyequil/artifacts.py (`_frame`: a lab-fixed fallback perpendicular when two bonds are parallel, decided by a threshold on the input in `_internal` and on the output in `_rebuild`)
- **Symptom:** next to a straight or nearly straight angle the torsion is measured in one frame and rebuilt in another, so torsions are not kept and -lambda does not undo lambda.
- **Repro:** one chain with bond steps [1,0,0], [.3,.95,.1], [.3,.95,.1], [.2,-.5,.8], [.9,.1,-.3]: `stiffen(stiffen(f, 0.3), -0.3)` differs from f by 3.4e-3 sigma (generic chains: 1e-13); with the third bond perturbed by 5e-13 and lambda = -0.5, by 1.06 sigma.
- **Impact:** wrong torsions in any cell with a straight angle; rare in a melt, but silent.
- **Regression test:** `test_regression_D063_a_straight_angle_round_trips` and the property test `test_stiffen_and_its_inverse_return_the_frame` (repro pinned), tests/test_artifacts.py
- **Fix:** the torsion frame is carried along the chain by the smallest rotation between consecutive bonds (`_transport`, rotation-minimising), the same in `_internal` and `_rebuild`; it is continuous through straight angles, and a bond folded back onto the previous one (1 + cos < 1e-12) is refused.

## D-064 — stiffen raises bare exceptions or names the wrong cause
- **Found:** 2026-12-11, in the software and standards reviews of the artifact operators (WP8, #38); never released
- **Status:** fixed
- **Where:** src/polyequil/artifacts.py (`_angle_scale`, `stiffen`)
- **Symptom:** a cell of straight chains (c = 1) raises ZeroDivisionError and amplitude 1e3 raises OverflowError, against AGENTS.md rule 5; a zero-length bond reports "amplitude 0.1 is out of reach: ... nan".
- **Repro:** `stiffen` of one straight four-bead chain at 0.1; of any frame at 1e3; of a chain whose first two beads coincide at 0.1.
- **Impact:** wrong exception types and misleading messages; no wrong number.
- **Regression test:** `test_regression_D064_bad_cells_raise_validation_errors`, tests/test_artifacts.py
- **Fix:** `stiffen` refuses zero-length bonds, folded-back and all-straight angles, and |amplitude| > `MAX_STRETCH`, each with a ValidationError naming the cause; `_angle_scale` checks the target cosine before solving.

## D-065 — the artifact operators can store a position exactly on the upper box face
- **Found:** 2026-12-11, in the software review of the artifact operators (WP8, #38); never released
- **Status:** fixed
- **Where:** src/polyequil/artifacts.py (`_with_positions`: wraps by `x - floor((x - lo) / L) L`)
- **Symptom:** an unwrapped coordinate a hair below lo is stored as lo + L (= hi) with image -1, outside the half-open cell [lo, hi) that the docstring promises.
- **Repro:** box lo = 0, L = 3, unwrapped x = -1e-17: stored position 3.0, image -1.
- **Impact:** `unwrapped()` is still right; a file writer or cell list that assumes [lo, hi) can misplace the bead.
- **Regression test:** `test_regression_D065_positions_stay_below_the_upper_face` and the property test `test_operators_store_positions_inside_the_box`, tests/test_artifacts.py
- **Fix:** `_with_positions` clips the wrapped coordinate to [lo, the largest float below hi]; where that moves it, the unwrapped position changes by one ulp of L.

## D-066 — the artifact operators apply the Kremer-Grest bond limit in any units
- **Found:** 2026-12-11, in the software and standards reviews of the artifact operators (WP8, #38); never released
- **Status:** fixed
- **Where:** src/polyequil/artifacts.py (`align` calls `affine_stretch` with its default max_bond = 1.5 sigma)
- **Symptom:** a frame in `real` units (atomistic, WP12) is refused for bonds over 1.5 angstrom, with a message in sigma.
- **Repro:** a two-bead chain with a 1.6 angstrom bond in `real` units: `align(frame, 0.01)` raises "longest bond 1.6161 sigma ... max_bond = 1.5".
- **Impact:** the operators cannot be used on atomistic frames, and the message names the wrong unit.
- **Regression test:** `test_regression_D066_other_units_need_an_explicit_bond_limit`, tests/test_artifacts.py
- **Fix:** `align` takes `max_bond`; None means the FENE limit for frames in LJ units and raises ValidationError in any other units. `stiffen` keeps every bond length and needs no limit.

## D-067 — the test helper frame_from_unwrapped can store a position on the upper box face
- **Found:** 2026-12-11, in the software review of the artifact operators (WP8, #38), next to D-065
- **Status:** fixed
- **Where:** tests/conftest.py (`frame_from_unwrapped`: the wrapping of D-065)
- **Symptom:** an unwrapped coordinate a hair below lo is stored as hi with image -1, outside [lo, hi).
- **Repro:** as D-065, through `frame_from_unwrapped`.
- **Impact:** test inputs only; `unwrapped()` is right, so no test result changes unless it checks [lo, hi).
- **Regression test:** tests/test_configuration.py::test_regression_D067_D096_helpers_store_positions_below_the_upper_face (the D-065 repro, and box lo = 3, L = 6.5 with x = the float below 3, stored as 9.5 = hi before), and the property test `test_helpers_store_positions_in_the_half_open_box` with both pinned by `@example`
- **Fix:** a shared helper `tests.conftest.wrapped_with_images` clips the wrapped coordinate to [lo, the largest float below hi], as `artifacts._with_positions` does (D-065); `frame_from_unwrapped` and `point_configuration` (D-096) use it. Where the clip moves a coordinate, `unwrapped()` differs from the input by one ulp of hi.

## D-068 — Estimate takes True as 1.0 and raises bare errors for strings and complex numbers
- **Found:** 2026-12-12, in the review planning the WP8 paired estimates (PR B); present since `Estimate` was added (WP5)
- **Status:** fixed
- **Where:** src/polyequil/indices.py (`Estimate.__post_init__`: `np.array(value, dtype=np.float64)`)
- **Symptom:** booleans are coerced to 1.0 and 0.0; a string raises a bare ValueError and a complex number a bare TypeError, against AGENTS.md rule 5 and the class's own Raises section.
- **Repro:** `Estimate(True, 0.1).value` is 1.0; `Estimate("x", 0.1)` raises ValueError; `Estimate(1 + 2j, 0.1)` raises TypeError.
- **Impact:** a mask passed by mistake becomes an estimate; a bad input is not reported as a ValidationError naming it. No computed number is wrong.
- **Regression test:** `test_regression_D068_estimate_refuses_values_that_are_not_real_numbers` and the property test `test_estimate_refuses_anything_but_real_numbers`, tests/test_indices.py
- **Fix:** `Estimate` converts both fields through `_numeric` (the D-007 helper), which refuses booleans, complex numbers, strings and None by name.

## D-069 — result types compare by identity or raise on comparison
- **Found:** 2026-12-12, in the review planning the WP8 paired estimates (PR B)
- **Status:** fixed
- **Where:** src/polyequil/results.py (`SeparableAxes`, `ObservableResult`: default dataclass `__eq__` on array fields); src/polyequil/ensemble.py (`TimeResolvedResult`, `eq=False`)
- **Symptom:** `==` on two equal `SeparableAxes` (and so on `ObservableResult`s holding them) raises "truth value of an array ... is ambiguous"; two equal `TimeResolvedResult`s compare unequal. docs/dev/style.md section 4 asks data types for an explicit `__eq__`.
- **Repro:** `SeparableAxes((("k", np.arange(2.0)),)) == SeparableAxes((("k", np.arange(2.0)),))` raises ValueError; two `TimeResolvedResult`s built from the same arguments compare False.
- **Impact:** results cannot be compared in tests or deduplicated; no number is wrong.
- **Regression test:** tests/test_results.py::test_regression_D069_equal_coordinates_and_results_compare_equal and tests/test_ensemble.py::test_regression_D069_results_built_alike_compare_equal (the two repros, with unequal neighbours); the property tests `test_result_equality_is_an_equivalence_that_sees_every_field` (tests/test_results.py) and `test_time_resolved_equality_is_an_equivalence_that_sees_every_field` (tests/test_ensemble.py), each with its repro pinned by `@example`: reflexive, symmetric, equal after a pickle round trip, unequal after changing any one drawn field
- **Fix:** `SeparableAxes`, `PointSet`, `ObservableResult` and `TimeResolvedResult` are `eq=False` dataclasses with an explicit `__eq__` (every field exactly equal; arrays with dtype and shape, NaN matching NaN in the same place, through the existing `_coordinates_reason` and `_metadata.metadata_equal`; `NotImplemented` for other types) and `__hash__ = None`, as `indices.Estimate`. No code in src/ or tests/ hashed these objects or relied on identity equality (grep for sets, dict keys, caches and `==`/`is` on results); `results_compatible` keeps its `is` shortcut. After review: complex arrays compare real and imaginary parts apart (NumPy's `equal_nan` matched any two complex NaNs), in `_metadata._arrays_equal` and `results._equal_array`; `TimeResolvedResult.__eq__` returns a plain bool for a NumPy `replica_count`, and the property test also perturbs `replica_count`.

## D-070 — write_json writes NaN and Infinity, which are not JSON
- **Found:** 2026-12-12, while building the WP8 artifact runs (PR C); present since `_run.write_json` was added (WP7)
- **Status:** fixed
- **Where:** src/polyequil/_run.py (`write_json`: `json.dumps` with its default `allow_nan=True`)
- **Symptom:** a non-finite float is written as the bare tokens `NaN`, `Infinity` or `-Infinity`, which strict JSON readers (jq, JavaScript, many other languages) refuse; Python's own reader takes them back, so the round trip hides it.
- **Repro:** `write_json(path, {"z": float("nan")})` writes `"z": NaN`; `jq . path` fails.
- **Impact:** chi.json (e.g. `isotropy_z` when the two directions' errors are zero) and kappa_T.json may not be readable outside Python. The manifest of polyequil-artifacts is not affected: it encodes a non-finite value as null with a status and is written with non-finite numbers refused. Nor is detection.json of the WP8 analysis (`artifact_response.analysis.analyse`), which writes null with a status and refuses a manifest holding a non-finite number.
- **Regression test:** `test_regression_D070_strict_json_refuses_non_finite_numbers` and the property test `test_strict_json_is_written_exactly_when_every_number_is_finite`, tests/test_run.py
- **Fix:** `write_json(..., strict=True)` refuses a non-finite number with a ValidationError naming the file and writes nothing; the manifest of polyequil-artifacts is written with it, replacing the driver's own check (one strict writer). The default stays non-strict, conservatively: chi.json (`isotropy_z`) and kappa_T.json (`t_against_last_age`) can hold an infinity that means "exactly zero error", and making the default strict would make those commands stop after their runs. Their encoding is D-084.

## D-071 — chain_statistics raises a bare ZeroDivisionError when every chain closes on itself
- **Found:** 2026-12-12, while building the WP8 retained-amplitude estimators (PR C), which call it
- **Status:** fixed
- **Where:** src/polyequil/melts/cell/build_melt.py (`chain_statistics`: `float(...) / r2` with r2 = <R^2> = 0)
- **Symptom:** a cell whose chains all end where they start (<R^2> = 0) raises ZeroDivisionError instead of a ValidationError naming the cause (AGENTS.md rule 5); `cell_measurements` inherits it.
- **Repro:** `chain_statistics(np.array([[[0, 0, 0], [1, 0, 0], [0, 0, 0.0]]]))` raises ZeroDivisionError.
- **Impact:** degenerate cells only (no melt has <R^2> = 0); a bare exception, no wrong number. `artifact_response.estimate.amplitude_measure` catches it and raises a ValidationError.
- **Regression test:** tests/test_melts_kg.py::test_regression_D071_closed_chains_raise_a_validation_error (the repro, and one open chain among closed ones still measured) and the property test `test_chain_statistics_refuse_every_cell_whose_chains_all_close` (the repro's shape pinned by `@example`); `test_measures_refuse_what_they_cannot_measure` in tests/test_artifact_response_estimate.py still passes on the closed chain
- **Fix:** `chain_statistics` raises ValidationError naming `<R^2> = 0` before the division (listed under Raises of it and of `affine.cell_measurements`). `amplitude_measure` no longer catches ZeroDivisionError (dead after the change): it re-raises the ValidationError with its operator and scale, keeping the "not finite" message its test pins; the `r2 > 0` branch of `_measure` became an assertion.

## D-072 — iter_dump raises a bare ValueError for a frame header that is not numeric
- **Found:** 2026-12-12, while building the WP8 artifact runs (PR C): a stand-in for LAMMPS wrote box bounds as `np.float64(0.0)`
- **Status:** fixed
- **Where:** src/polyequil/io/lammps.py (`_read_dump_table`: `int(lines[3])` and `np.array(..., dtype=np.float64)` of the box bounds)
- **Symptom:** a dump whose atom count or box bounds are not numbers raises ValueError ("could not convert string to float") instead of the FormatError naming the frame that every other malformed header gets (AGENTS.md rule 5).
- **Repro:** a one-frame dump with the bound line `np.float64(0.0) 10.0`: `list(iter_dump(path, topology, dt=0.01))` raises ValueError.
- **Impact:** a malformed file is reported without its name and frame, and escapes callers that catch FormatError (`convert_lammps` and the commands that call it); no wrong number.
- **Regression test:** tests/test_lammps.py::test_regression_D072_non_numeric_frame_header_is_a_format_error (the repro, and as nearby edges a timestep `abc`, an atom count `7.0` and an atom row `1,5`) and the property test `test_any_non_numeric_header_or_row_token_is_a_format_error` (any non-numeric token in the timestep, atom-count, bounds or an atom row; the repro pinned by `@example`)
- **Fix:** `_read_dump_table` reads the timestep and atom count through `_header_int` and the bounds through `_header_bounds`, which raise `FormatError("<path> frame <i>: ... is not numeric/an integer: <text>")`; `_numeric_table` (atom rows of dumps and every section of data files) raises FormatError naming the section (D-099). `read_log` already skips rows that are not numbers. `io.atomistic` (`_read_lammps_atoms`, `_iter_atom_dump`, so `convert_lammps_atomistic`) shares `_numeric_table` and `_read_dump_table` and gets the same FormatErrors.

## D-073 — analyse trusted the manifest's chain length for the long-n MSID
- **Found:** 2026-12-12, while writing the WP8 analysis of branched artifact runs (PR D); never released
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/analysis.py (`analyse`, `_ensembles`)
- **Symptom:** the long MSID is taken at n = `chain_length` - 1 from artifacts.json; a manifest whose `chain_length` is below the chains in the files gave the MSID at a smaller n, labelled N - 1, with no error. A larger one failed inside the ensemble as an `EnsembleError`, not a `ValidationError` naming the field; `segment_bonds` 0 and a separation equal to N - 1 likewise failed late or not at all.
- **Repro:** the test set of `write_artifact_set` (chains of 6 beads) with `"chain_length": 5` in artifacts.json: `analyse` scored `msid_long` at n = 4.
- **Impact:** a wrong separation in detection.json for a manifest inconsistent with its files; no released result.
- **Regression test:** `test_regression_D073_a_chain_length_the_files_do_not_have_is_refused` and the property test `test_analyse_refuses_any_chain_length_but_the_files` (the repro pinned by `@example`), tests/test_artifact_response_analysis.py
- **Fix:** every branch's chain lengths must equal the manifest's `chain_length`; `chain_length` (at least 3), `segment_bonds` (at least 1) and `timestep` (positive) are checked with the manifest, and `short_separation` must be below N - 1, all before anything is computed.

## D-074 — a re-run reuses finished runs of another parent or set
- **Found:** 2026-12-12, in the software review of the WP8 artifact runs (PR C, S1); present since the driver was added (PR C)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/driver.py (`_start_runs`: skipped every run whose final.restart existed)
- **Symptom:** a finished run was reused without checking that it was branched from this set's parent with these seeds: after a parent's production was redone (another final.data), or with another set given the same --out, the manifest named the new set but listed trajectories branched from the old frames.
- **Repro:** run a set with --out X; rewrite rep001/final.data; run again: exit 0, and the rep001 runs keep the old parent_sha256.
- **Impact:** wrong trajectories paired with the wrong parents, silently; every score of such a set is wrong.
- **Regression test:** `test_regression_D074_a_finished_run_of_another_parent_is_not_reused` and the property test `test_a_run_is_reused_only_if_its_parent_and_seeds_match`, tests/test_artifact_response_driver.py
- **Fix:** a finished run is kept only if its seeds.json records the planned parent_sha256, velocity_seed and langevin_seed; otherwise the set is refused before anything is written, naming every such run. options.json also records the resolved set path, so another set is refused by its options.

## D-075 — output_lock lets a filesystem's lock failure escape as a traceback
- **Found:** 2026-12-12, in the software review of the WP8 artifact runs (PR C, S6); present since `output_lock` was added (PR C)
- **Status:** fixed
- **Where:** src/polyequil/_run.py (`output_lock`: only BlockingIOError is caught); src/polyequil/artifact_response/driver.py (`main` catches ValidationError and FormatError only)
- **Symptom:** on a filesystem without flock (ENOLCK on NFS, ENOSYS on Lustre), or a directory that cannot be made, `output_lock` raises a bare OSError and `polyequil-artifacts` ends with a traceback instead of naming the directory and exiting 1 (AGENTS.md rule 5).
- **Repro:** `fcntl.flock` raising `OSError(errno.ENOLCK, ...)`: `with output_lock(out): pass` raises OSError.
- **Impact:** an unhelpful crash on cluster filesystems; no wrong number.
- **Regression test:** `test_regression_D075_a_lock_the_filesystem_refuses_is_a_validation_error` and the property test `test_output_lock_raises_only_validation_errors`, tests/test_run.py; `test_main_reports_an_os_error_and_exits_1`, tests/test_artifact_response_driver.py
- **Fix:** `output_lock` converts any other OSError from making the directory, opening the lock file or locking it into a ValidationError naming the directory, and its docstring says the lock is only as good as the filesystem's flock; `driver.main` also reports an OSError of a set and exits 1.

## D-076 — a redone run keeps the outputs of an earlier attempt
- **Found:** 2026-12-12, in the software review of the WP8 artifact runs (PR C, S8); present since the driver was added (PR C)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/driver.py (`_write_start`; `_convert` skips an existing traj.h5)
- **Symptom:** a run started again (its final.restart missing) kept the traj.h5, final.data and log.lammps of the earlier attempt; `_convert` then skipped the existing traj.h5, so the manifest could list the old trajectory with the new log.
- **Repro:** finish a set; delete one run's final.restart; re-run: its old traj.h5 is kept, and a killed attempt leaves it beside half a dump.
- **Impact:** a trajectory that does not belong to the run's log and seeds; wrong scores, silently.
- **Regression test:** `test_regression_D076_a_redone_run_leaves_no_stale_outputs` (a killed run: half a dump and a log, status 1) and the property test `test_clearing_a_run_removes_its_outputs_only`, tests/test_artifact_response_driver.py
- **Fix:** `_write_start` removes every file a run writes (RUN_OUTPUTS: log.lammps, traj.lammpstrj, traj.h5, traj.h5.tmp, final.data, final.restart) before the run starts.

## D-077 — a run counts as finished with final.restart alone, whatever LAMMPS returned
- **Found:** 2026-12-12, in the software review of the WP8 artifact runs (PR C, N3); present since the driver was added (PR C)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/driver.py (`_start_runs`, `_execute`: `(run / RESTART).exists()`)
- **Symptom:** a run with a final.restart but no log.lammps (or an empty restart) was taken as finished, and the manifest then stopped with FileNotFoundError; a LAMMPS that exited with an error status was taken as finished if the restart existed.
- **Repro:** finish a set, delete one run's log.lammps, re-run: FileNotFoundError instead of redoing the run.
- **Impact:** a set that cannot be completed without deleting runs by hand; an errored run accepted.
- **Regression test:** `test_regression_D077_a_run_is_finished_only_with_its_files_and_status` and the property test `test_a_run_is_finished_exactly_with_restart_data_and_staged_log`, tests/test_artifact_response_driver.py
- **Fix:** `_finished` requires a non-empty final.restart and final.data and a log.lammps naming the three stages; `_execute` also requires LAMMPS's exit status 0 and prints it otherwise.

## D-078 — largest_admissible and apply_operator return placeholders for bad input
- **Found:** 2026-12-12, in the standards review of the WP8 artifact runs (PR C, S1); present since they were added (PR C)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/driver.py (`largest_admissible`, `apply_operator`)
- **Symptom:** `largest_admissible` returned 0.0 for an unknown operator and for NaN, and -0.3 for -0.3; `apply_operator(frame, "none", 0.3)` returned the frame unchanged (AGENTS.md rule 5: no placeholder for an undefined result).
- **Repro:** `largest_admissible(frame, "shear", 0.3)` gives 0.0; `largest_admissible(frame, "align", nan)` gives 0.0; `apply_operator(frame, "none", 0.3) is frame`.
- **Impact:** the pre-flight message could name a wrong limit for a bad call; the driver itself only passed valid levels, so no run was affected.
- **Regression test:** `test_regression_D078_bad_operator_inputs_are_refused_not_placeholders` and the property test `test_largest_admissible_is_accepted_and_the_next_step_is_not`, tests/test_artifact_response_driver.py
- **Fix:** `largest_admissible` refuses an operator outside OPERATORS and an amplitude that is not positive and finite, and raises the operator's own error if it refuses the frame at lambda = 0; `apply_operator` refuses `"none"` with an amplitude other than 0. Both have full Parameters/Returns/Raises sections.

## D-079 — the relaxation cap quenches every branch and does not scale with the timestep
- **Found:** 2026-12-12, in the science review of the WP8 artifact runs (PR C, F4); present since the driver was added (PR C)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/driver.py (`CAP = 0.01` sigma per step, `--cap`, `relaxation_summary`); conventions.ARTIFACT_RELAXATION; the driver docstring ("0.01 keeps every branch below T = 1.04")
- **Symptom:** the cap of 0.01 sigma per step is a speed of 1 sigma / tau at dt = 0.01, below the thermal rms speed (1.73 at T = 1), so every branch, lambda = 0 included, was quenched to T = 0.17 in the capped stage; nothing recorded the lowest temperature, so the peak-temperature check could not see it, and the docstring presented the cap as the one that avoids a thermal shock. At dt = 0.005 (the attractive models) the same cap halved the speed limit.
- **Repro:** the pilot logs at cap 0.01 and dt = 0.01: the capped stage's lowest T is 0.17 in every run, lambda = 0 included; the same `--cap 0.01` on a set at dt = 0.005 is a speed limit of 2 sigma / tau, twice as loose.
- **Impact:** every branch starts its free stage far from the production's temperature; near T_g (attractive models) a quench of that depth could change the structure the branches start from. The relaxation is recorded as gentler than it is.
- **Regression test:** `test_regression_D079_the_cap_is_a_speed_and_the_quench_is_recorded` and the property test `test_the_cap_per_step_is_the_speed_times_the_timestep`, tests/test_artifact_response_driver.py
- **Fix:** the cap is a speed, `--cap-speed` (sigma / tau, `conventions.ARTIFACT_CAP_SPEED`), passed to relax.in as speed x dt; the default, 2 sigma / tau, is the least-quenching cap of a re-pilot (1, 2, 3 sigma / tau) that kept the free stage and the production free of FENE warnings; `relaxation_summary` records `min_temperature` and the manifest pools it; zero0's end T and P are compared with the parent production (`ARTIFACT_END_CHECK`); `ARTIFACT_RELAXATION` is built from the constants.

## D-080 — bonds locked by the relaxation below the FENE warning go unnoticed
- **Found:** 2026-12-12, in the science review of the WP8 artifact runs (PR C, F2); present since the driver was added (PR C)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/driver.py (the only bond check was the FENE warning, at 0.95 R0 = 1.425 sigma)
- **Symptom:** stiffen 0.2 at k_theta = 1.5 left 3 bonds locked at 1.32 to 1.38 sigma through the whole production in 2 of 4 parents (thermal maximum 1.09 to 1.17 in clean runs), below the FENE warning, so the set was accepted. The re-pilot found the same at every stiffen level from 0.125 to 0.2, at every cap, in 1 to 3 of 8 parents, k_theta = 0 included.
- **Repro:** the review's pilot, stiffen+0.2000 of the k_theta = 1.5 parents rep000 and rep002 at cap 0.01: longest bond 1.37 and 1.35 sigma at t = 0, still above 1.31 at every frame of 100 tau.
- **Impact:** a second artifact (a few locked, near-broken bonds) rides along with the intended one; the stiffen levels the default list held were not the clean ones.
- **Regression test:** `test_regression_D080_a_bond_held_beyond_the_thermal_bound_refuses_the_set` and the property test `test_long_bonds_name_exactly_the_runs_beyond_the_bound`, tests/test_artifact_response_driver.py
- **Fix:** each run's longest bond at t = 0 and at the end of its production is recorded in the manifest (`relaxation[branch]["longest_bond"]`, in parent order), and a run beyond `conventions.ARTIFACT_BOND_BOUND` (1.25 sigma: above every one of 15 251 frames of the pilot's clean runs, at most 1.235, and below every frame of every locked run, at least 1.313) refuses the set, naming every such run. The default stiffen levels are now those the re-pilot found clean (0.025 to 0.1).

## D-081 — a frame grid that is not whole numbers of its intervals misses the end of the production
- **Found:** 2026-12-12, in the software review of the WP8 artifact runs (PR C, N6); present since the driver was added (PR C)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/driver.py (`_steps`)
- **Symptom:** with a production that is not a whole number of slow frame intervals (production 22, slow every 5) the last frame was at 20, not at the end, so the retained amplitude "at the end" was measured early; a dense part that is not a whole number of its intervals gave the stand-in for LAMMPS another grid than relax.in's stride2.
- **Repro:** `--production 22 --slow-every 5`: the last frame is at t = 20.
- **Impact:** lambda_eff at the end measured before the end; tests whose stand-in grid differs from the real one.
- **Regression test:** `test_regression_D081_a_frame_grid_that_misses_the_end_is_refused` and the property test `test_frame_grids_are_accepted_exactly_when_their_parts_divide`, tests/test_artifact_response_driver.py
- **Fix:** `_steps` refuses a grid unless the production and the dense part are whole numbers of the slow interval and the dense part a whole number of its own interval, before anything is written.

## D-082 — late FENE warnings refuse the set naming only the first run
- **Found:** 2026-12-12, in the software review of the WP8 artifact runs (PR C, N1); present since the driver was added (PR C)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/driver.py (`_manifest` called `relaxation_summary` run by run)
- **Symptom:** a FENE warning after the capped stage in several runs refused the set naming only the first log, so the others were found one invocation at a time.
- **Repro:** four runs of one level with a warning in the production: the message names one.
- **Impact:** slow diagnosis only; no wrong number.
- **Regression test:** `test_regression_D082_every_run_with_late_fene_warnings_is_named` and the property test `test_relaxations_name_exactly_the_runs_with_late_warnings`, tests/test_artifact_response_driver.py
- **Fix:** `_relaxations` reads every run's log and refuses the set naming every run with a late warning.

## D-083 — levels given in another order are taken for other options
- **Found:** 2026-12-12, in the software review of the WP8 artifact runs (PR C, N2); present since the driver was added (PR C)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/driver.py (`_check_values`: the levels recorded as given)
- **Symptom:** options.json recorded the levels in the order given, so a re-run with the same levels in another order was refused as other options.
- **Repro:** `--align-amplitudes 0.1 0.05`, then `--align-amplitudes 0.05 0.1`: refused.
- **Impact:** a needless refusal; no wrong number.
- **Regression test:** `test_regression_D083_levels_in_another_order_are_the_same_options` and the property test `test_recorded_amplitudes_do_not_depend_on_the_order_given`, tests/test_artifact_response_driver.py
- **Fix:** the levels are sorted before they are recorded and compared.

## D-084 — chi.json and kappa_T.json can hold Infinity, which is not JSON
- **Found:** 2026-12-12, while fixing D-070 (WP8, PR C); present since the chi and kappa_T commands were added (WP7)
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/estimate.py (`isotropy_z` = ±inf when the difference has zero error); src/polyequil/isothermal_compressibility/estimate.py (`_paired_t`: ±inf for a paired difference of zero spread), written by `_run.write_json` without `strict`
- **Symptom:** the two records write the token `Infinity` or `-Infinity` in those cases, which strict JSON readers refuse.
- **Repro:** a chi run whose two directions give a difference with zero standard error: chi.json holds `"isotropy_z": Infinity`.
- **Impact:** those records may not be readable outside Python, in edge cases only; the numbers are right.
- **Regression test:** `test_regression_D084_chi_json_is_strict_json` and the property test `test_the_isotropy_z_of_any_parents_is_strict_json` (repro pinned), tests/test_orientational_susceptibility.py; `test_regression_D084_kappa_t_json_is_strict_json` and the property test `test_the_per_age_record_is_strict_json` (repro pinned), tests/test_isothermal_compressibility.py; `test_finite_or_null_writes_strict_json_and_keeps_the_sign`, tests/test_run.py. Old records with the token are still accepted on a re-run: `test_an_old_chi_folder_with_infinity_in_chi_json_is_run_again`, `test_an_old_kappa_t_folder_is_still_accepted`
- **Fix:** the numbers in memory are unchanged; `_run.finite_or_null` writes an infinite statistic as null with a status that keeps its sign and reason (`"-inf: ..."`), in `isotropy_z_status` (chi.json) and `per_age.t_against_last_age_status` (kappa_T.json), and both records are written with `write_json(..., strict=True)` and carry `"schema": 2`. Every other key, including `pooled`, is unchanged.

## D-085 — the paired error of the centred S_Q(0) is too small
- **Found:** 2026-12-12, in the science review of the WP8 analysis (PR D, F1); never released
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/analysis.py (`_operator_report`, scoring `centred_s_q0` with the plain `paired_estimate`)
- **Symptom:** parent i's centred S_Q(0) contribution, (3/10) N_seg M/(M-1)|q_i - <q>|^2, depends on every parent through <q>, so the per-parent paired differences of two branches are correlated pairwise by 1/(M-1)^2. Their sample spread is then too small and the spread of their mean too large, by the ratio (M - 1)/(M - 2) in variance: the false-positive control fired too often.
- **Repro:** `tests.conftest.centred_contributions(np.random.default_rng(85), 100_000, 10, 4)` (three null branches, windows of ten frames, M = 4) scored by `paired_detection`: the control fires at 0.475 % against the nominal 0.27 % (1.76 times); M = 3 (seed 86): 0.487 %. The review found 1.79, 1.45 and 1.26 times nominal at M = 4, 8 and 16.
- **Impact:** lambda* of the centred S_Q(0), and of its alias X_Q, too low (too sensitive) and its control firing too often; no other diagnostic.
- **Regression test:** `test_regression_D085_the_centred_s_q0_control_fires_at_the_nominal_rate` and the property test `test_centred_s_q0_is_the_paired_t_with_its_error_corrected` (scipy's paired t as oracle, the repro pinned by `@example`), tests/test_artifact_response_analysis.py
- **Fix:** the paired standard error of `centred_s_q0` is multiplied by sqrt((M - 1)/(M - 2)) (`conventions.S_Q_CENTRED_PAIRED`); the reviewer's simulation gave 0.60 to 1.05 times nominal with it for M = 3 to 16, and the regression test is within 4 sigma of nominal at M = 3 and 4.

## D-086 — one diagnostic without spread aborts the whole analysis, always at M = 2
- **Found:** 2026-12-12, in the science and SWE reviews of the WP8 analysis (PR D, F1 and S4); never released
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/analysis.py (`analyse`, `_operator_report`)
- **Symptom:** at M = 2, both parents' centred contributions are equal (|q_1 - <q>| = |q_2 - <q>|), so every paired difference has zero spread and `detection_threshold` raised; `analyse` then wrote nothing for any diagnostic, though polyequil-artifacts accepts two parents. Any other diagnostic whose paired differences had exactly no spread did the same.
- **Repro:** `write_artifact_set(out, parents=2, levels=(("align", 0.05),))`, then `analyse(out, windows=[(0.1, 0.2), (0.3, 0.4)], k_fit=1.5)`: ValidationError "the combined standard error at amplitude 0.0 is zero".
- **Impact:** no detection.json at all for the smallest accepted set.
- **Regression test:** `test_regression_D086_two_parents_are_analysed_without_the_centred_s_q0` and the property test `test_one_diagnostic_never_aborts_the_others` (the repro, M = 2, pinned by `@example`), tests/test_artifact_response_analysis.py
- **Fix:** the centred S_Q(0) is not scored below M = 3 (`conventions.S_Q_CENTRED_MIN_PARENTS`), and a diagnostic whose paired differences have exactly zero spread in some window is reported with the status `not_scored` and a reason naming the level and the windows; the other diagnostics are scored. A set in which no diagnostic of any operator can be scored (as when zero1 is a copy of zero0) is still refused, a ValidationError, with no detection.json (`test_analyse_refuses_a_set_where_nothing_can_be_scored`). `paired_detection` itself still refuses zero spread.

## D-087 — analyse follows manifest paths out of the set and pairs logs by position only
- **Found:** 2026-12-12, in the SWE review of the WP8 analysis (PR D, S5); never released
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/analysis.py (`_read_manifest`, `_ensembles`, `_pressure`)
- **Symptom:** a trajectory was checked only by the name of its directory, and a log not at all: an absolute path, a path through '..', another branch's file in the same parent directory name, and logs listed in another parent order were all read, the last silently pairing each branch's pressure with another parent's.
- **Repro:** the set of `write_artifact_set`, with `logs["align+0.0500"][2:4]` swapped in artifacts.json: `analyse` scored the pressure with parents 2 and 3 exchanged in one branch; `trajectories["zero1"][0]` made absolute or `"zero1/rep001/../rep001/traj.h5"` was accepted.
- **Impact:** a wrongly paired score (the pressure) or files from outside the set, for a manifest not written by polyequil-artifacts; no released result.
- **Regression test:** `test_regression_D087_manifest_paths_are_confined_and_paired` and the property test `test_analyse_refuses_any_file_out_of_its_place` (the swapped logs pinned by `@example`), tests/test_artifact_response_analysis.py
- **Fix:** every trajectory and log path must be relative, free of '..', and start with the directories `<branch>/<parents[i]>`; checked with the manifest, before any file is read.

## D-088 — a failed analysis leaves the detection.json of an earlier one
- **Found:** 2026-12-12, in the SWE review of the WP8 analysis (PR D, S7); never released
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/analysis.py (`analyse`)
- **Symptom:** `analyse` wrote detection.json only on success and never removed an old one, so after a failed re-analysis (or a redone set) the directory held a detection.json that no longer described its manifest. polyequil-artifacts deleted the manifest before re-running a set but kept detection.json, so a re-run that failed, or ran without --window, left the old scores beside no manifest or a new one.
- **Repro:** analyse a set, then set `"chain_length": 5` in artifacts.json and analyse again: ValidationError, and the first detection.json is still there.
- **Impact:** a stale result read as current; no wrong number in a fresh one.
- **Regression test:** `test_regression_D088_a_failed_analysis_leaves_no_detection_json` (the repro and a window with no frame) and the property test `test_no_failure_after_the_manifest_leaves_detection_json` (the repro pinned by `@example`), tests/test_artifact_response_analysis.py
- **Fix:** `analyse` deletes detection.json as soon as the manifest is read, before anything that can fail on the set's files; polyequil-artifacts deletes it with the manifest, before any run, so a re-run that fails or does not analyse leaves none either (`test_regression_D088_a_rerun_of_the_set_leaves_no_stale_detection_json` and the property test `test_detection_json_exists_exactly_after_a_rerun_that_analysed`, tests/test_artifact_response_driver.py).

## D-089 — trajectories without root_seed pass the parent check
- **Found:** 2026-12-12, in the SWE review of the WP8 analysis (PR D, N8); never released
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/analysis.py (`_ensembles`: `attrs.get("root_seed")` compared across branches)
- **Symptom:** files with no `root_seed` attribute compared equal (None == None), so nothing tied a run to its parent, and `TrajectoryEnsemble` could not refuse two branches of one parent in one ensemble.
- **Repro:** delete `root_seed` from `zero0/rep000/traj.h5`, `zero1/rep000/traj.h5` and `align+0.0500/rep000/traj.h5` of the test set: `analyse` scored the set.
- **Impact:** a mispaired set from files not written by `convert_lammps` would be scored; no released result.
- **Regression test:** `test_regression_D089_a_trajectory_without_root_seed_is_refused` and the property test `test_analyse_refuses_any_file_without_root_seed` (the repro pinned by `@example`), tests/test_artifact_response_analysis.py
- **Fix:** every trajectory must carry `root_seed`; its absence is a ValidationError naming the file.

## D-090 — a missing or corrupt run file ends analyse in a bare OSError
- **Found:** 2026-12-12, in the standards and SWE reviews of the WP8 analysis (PR D, standards S8, SWE S6); never released
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/analysis.py (`_ensembles`, `_pressure`, `main_analyse`)
- **Symptom:** a listed traj.h5 that is missing raised FileNotFoundError, a corrupt one h5py's OSError ("file signature not found"), a missing log FileNotFoundError, and an `EnsembleError` from an observable escaped too: `main_analyse` (polyequil-artifacts-analyse) ended in a traceback instead of the documented message and exit code 1 (AGENTS.md rule 5).
- **Repro:** delete `zero1/rep001/traj.h5` of the test set, or overwrite it with `b"not an HDF5 file"`: `analyse` raises OSError; `main_analyse([out, "--window", "0.1", "0.2", "--k-fit", "1.5"])` prints a traceback.
- **Impact:** an unhelpful failure; no wrong number.
- **Regression test:** `test_regression_D090_a_missing_or_corrupt_file_is_refused_by_name` (also a missing log) and the property test `test_analyse_names_any_unreadable_trajectory` (the repro pinned by `@example`), plus `test_main_analyse_exits_one_when_the_ensemble_fails`, tests/test_artifact_response_analysis.py
- **Fix:** a missing trajectory or log is a ValidationError and an unreadable trajectory a FormatError, each naming the file; `main_analyse` turns any package error and any OSError into its message and exit code 1.

## D-091 — some refusals of the WP8 analysis do not name the bad value
- **Found:** 2026-12-12, in the standards review of the WP8 analysis (PR D, N2); never released
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/analysis.py (`_real`, `_read_manifest`, `_check_grid`, `_write_strict`, `_ensembles`)
- **Symptom:** "base must be finite", "a paired score needs at least 2 parents", "the time grid must start at t = 0", "would hold a non-finite number" and "has another root_seed" said what was wrong but not the value or where, against AGENTS.md rule 5.
- **Repro:** `paired_detection(np.ones((1, 2, 3)), base, np.ones((2, 3)), [0.1])` with `base[1, 2] = nan` raises "base must be finite".
- **Impact:** harder diagnosis of a bad input; no wrong number.
- **Regression test:** `test_regression_D091_errors_name_the_bad_value` (NaN and, the nearby edge, -inf; also the grid start and the report) and the property test `test_a_non_finite_input_is_named_with_its_index` (the repro pinned by `@example`), plus `test_too_few_parents_are_named`, tests/test_artifact_response_analysis.py
- **Fix:** each message names the value and its index or JSON path (one walker, `_non_finite`, serves the manifest check and the report), the number of parents, the first time of the grid and both root seeds. The grid's time tolerance is now TIME_TOLERANCE_IN_STEPS times the manifest's timestep, the tolerance the pressure windows use, instead of a bare 1e-9.

## D-092 — the analysis options are part of a run set's identity, so a bad window cannot be corrected
- **Found:** 2026-12-12, in the SWE review of the WP8 analysis (PR D, S2); never released
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/driver.py (`_plan` recorded `analysis` among the options of options.json; `_run_set`)
- **Symptom:** polyequil-artifacts recorded --window, --k-fit, --short-separation and --z with the run options and refused any other value on a re-run. A set run without them could not be analysed by a re-run with them, and a set run with a bad window could not be re-run with a good one, though the analysis changes no run.
- **Repro:** run a set without --window; run it again with `--window 0.5 1 --window 2 3 --k-fit 1.5`: exit 1, "was made with other options ... {'analysis': (None, {...})}".
- **Impact:** a needless refusal; the only way out was another --out (every run done again) or polyequil-artifacts-analyse, which the message did not name. No wrong number.
- **Regression test:** `test_regression_D092_analysis_options_are_not_part_of_the_run_identity` and the property test `test_the_recorded_options_do_not_depend_on_the_analysis_options` (the repro pinned by `@example`), tests/test_artifact_response_driver.py. `test_analysis_options_are_recorded_before_the_first_run` asserted the refusal, the defect itself, and is replaced by the regression test.
- **Fix:** options.json no longer holds the analysis options (a record of an earlier version that holds them is still read: only the present options are compared); detection.json records them (`windows` and `options`). A refusal of other run options names polyequil-artifacts-analyse, which analyses a finished set with any options.

## D-093 — polyequil-artifacts accepts analysis options that the analysis refuses only after every run
- **Found:** 2026-12-12, in the SWE review of the WP8 analysis (PR D, S3); never released
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/driver.py (`_check_analysis`: only the shape of the options and `t_start <= 0.0`); src/polyequil/artifact_response/analysis.py (`analyse`, `_window_frames`: t = 0 within 1e-6 timesteps)
- **Symptom:** with --window and --k-fit, the driver checked only what needs no set, so a window with no frame of the planned grid, two windows sharing a frame, a window ending after the production, --short-separation of N - 1 or more, --segment-bonds of N or more and a --k-fit below the smallest wavevector 2 pi / L of the box (or below the second shell, which the S0 fit also needs) were refused by the analysis only after every LAMMPS run, and the two places used different t = 0 tolerances: the driver refused `t_start <= 0`, the analysis a frame within 1e-6 timesteps of an end, so `--window 1e-9 1` passed the one and failed the other.
- **Repro:** the fake-LAMMPS set of tests/test_artifact_response_driver.py with `--window 1e-9 1 --k-fit 1.5`: all 16 runs, then exit 1, "window [1e-09, 1] contains t = 0".
- **Impact:** hours of runs before a refusal that needed none of them; no wrong number.
- **Regression test:** `test_regression_D093_analysis_options_the_set_refuses_are_refused_before_any_run` (the repro and, as nearby edges, each other refusal) and `test_a_k_fit_below_two_shells_is_refused_before_any_run`, tests/test_artifact_response_driver.py; the property test `test_the_analysis_options_are_accepted_exactly_as_a_brute_force_check_says` (a frame-by-frame oracle, the repro pinned by `@example`), tests/test_artifact_response_analysis.py
- **Fix:** one public check, `analysis.check_analysis_options`, given the set (`AnalysedSet`: the frame grid, timestep, chain length, segment and box) refuses all of these, k_fit below two shells of the box included, with the tolerance of `Trajectory.window` (TIME_TOLERANCE_IN_STEPS timesteps); the driver runs it on the planned frame grid (relax.in's) and the parents before anything is written, and `analyse` on the files. The driver's own `t_start <= 0` check is gone, so `--window 0 1` is now refused by the set check (exit 1, nothing written) rather than as a usage error (exit 2).

## D-094 — polyequil-artifacts ends in a traceback when the analysis fails in an observable
- **Found:** 2026-12-12, while adding the pre-run checks of the analysis options to polyequil-artifacts (D-093, PR D); present since the command ran the analysis (PR D)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/driver.py (`main` catches ValidationError, FormatError and OSError only)
- **Symptom:** `analyse` documents an EnsembleError when an observable fails on a frame (e.g. `small_k_limit` finding fewer than two shells below k_fit in an aligned cell); polyequil-artifacts, which runs it after the manifest, did not catch it, so the command ended in a traceback instead of naming the set and exiting 1 (AGENTS.md rule 5), and the sets after it were not run.
- **Repro:** before D-093, `--window 0.5 1 --k-fit 0.3141592653589793` (2 pi / L of the test set's box: one shell) on the fake-LAMMPS set: a traceback ending in "fewer than two shells with 0 < k <= 0.314...; raise k_fit".
- **Impact:** an unhelpful failure, and the other sets of one invocation skipped; no wrong number.
- **Regression test:** `test_regression_D094_an_analysis_failure_names_the_set_and_exits_1` and the property test `test_main_turns_every_package_error_into_exit_1` (the repro's EnsembleError pinned by `@example`), tests/test_artifact_response_driver.py
- **Fix:** `main` reports any package error (PolyequilError) of a set, as `main_analyse` does, and goes on to the next set.

## D-095 — linear_strain returns inf, or exactly -1, when the volume ratio leaves the float range
- **Found:** 2026-12-12, while fixing D-055 (WP4 open defects, P1); the -1 side in the science review of that fix
- **Status:** fixed
- **Where:** src/polyequil/melts/volume.py (`linear_strain`)
- **Symptom:** both volumes pass the positive-and-finite check, but `target / volume` overflows and the strain is returned as inf; on the other side a ratio below about 1e-48 gives exactly -1.0, an edge scale factor `1 + strain` of zero. Both are non-physical results from validated inputs (AGENTS.md rule 5).
- **Repro:** `linear_strain(1e-300, 1e300)` returns `inf`, and `linear_strain(1.0, 1e-50)` returns `-1.0`; expected a ValidationError for both.
- **Impact:** none in practice (no melt has such volumes); a silent non-finite or degenerate result.
- **Regression test:** tests/test_melts_volume.py::test_regression_D095_ratio_beyond_a_strain_raises (both repros, 1.7e308 / 1e-10 and 1e-300 / 1e300) and the property test `test_a_ratio_beyond_the_float_range_raises_either_way` (the first repro pinned by `@example`); `test_linear_strain_references_and_validation` checks that 1e-100 to 1e200 and 1e30 to 1 still give their strains
- **Fix:** `linear_strain` raises ValidationError naming both volumes when the cube root of their ratio is not finite, or when the strain is <= -1.

## D-096 — the test helper point_configuration can store a position on the upper box face
- **Found:** 2026-12-12, while fixing D-067 (WP4 open defects, P1): the same wrapping, copied
- **Status:** fixed
- **Where:** tests/conftest.py (`point_configuration`: `positions - floor((x - lo) / L) L`)
- **Symptom:** as D-067: a coordinate a hair below lo is stored as hi with image -1, outside [lo, hi).
- **Repro:** box lo = 3, L = 6.5, a point with x = 2.9999999999999996 (the float below lo): stored x = 9.5 = hi.
- **Impact:** test inputs only (the pair-correlation and structure-factor tests use it); `unwrapped()` is right.
- **Regression test:** tests/test_configuration.py::test_regression_D067_D096_helpers_store_positions_below_the_upper_face (parametrized over both helpers) and `test_helpers_store_positions_in_the_half_open_box`
- **Fix:** `point_configuration` stores through `wrapped_with_images`, the one clipped wrap of both helpers.

## D-097 — Box.wrap can return a coordinate equal to the upper face
- **Found:** 2026-12-12, while fixing D-067 (WP4 open defects, P1); not fixed there (public behaviour, outside the package's scope)
- **Status:** fixed
- **Where:** src/polyequil/box.py (`Box.wrap`: `lo + (f - floor(f)) L`)
- **Symptom:** the docstring promises every finite coordinate in [lo, lo + L). The guard sets a fractional part of exactly 1.0 to 0, but a fractional part just below 1 can still round to hi in `lo + f L`.
- **Repro:** `Box(lo=[3.0] * 3, lengths=[6.5] * 3).wrap([[2.9999999999999996, 3.0, 3.0]])` returns x = 9.5 = hi; expected a value < 9.5. A random search over boxes with integer lo and half-integer L finds such cases readily.
- **Impact:** a stored or wrapped position on hi; a cell list or file writer that assumes [lo, hi) can misplace one bead. `io.lammps` uses `Box.wrap` when it stores frames read from a dump; `observables.number_density` already guards against it (it clamps the slab index).
- **Regression test:** tests/test_box.py::test_regression_D097_wrap_stays_below_the_upper_face, the property test `test_wrap_of_a_coordinate_just_below_lo_is_inside_the_half_open_box` (the repro pinned by `@example(lo=3, half_lengths=13, ulps_below=1)`) and the strict `test_wrap_lands_in_the_half_open_box`
- **Fix:** `Box.wrap` takes the minimum of `lo + f L` and the largest float below hi, the rule of D-065: a coordinate that rounds onto hi is returned one ulp below it. NaN passes through; the docstring says so.

## D-098 — chain_statistics returns a NaN bond cosine for a zero-length bond
- **Found:** 2026-12-12, while fixing D-071 (WP4 open defects, P1); not fixed there
- **Status:** fixed
- **Where:** src/polyequil/melts/cell/build_melt.py (`chain_statistics`: `bonds / np.linalg.norm(bonds, ...)`)
- **Symptom:** two coincident successive beads give a 0/0 bond direction: a RuntimeWarning and `"mean_bond_cosine": nan`, with no error naming the bond (AGENTS.md rule 5). The docstring does not say NaN can be returned.
- **Repro:** `chain_statistics(np.array([[[0, 0, 0], [0, 0, 0], [0, 0, 1.0]]]))` returns `mean_bond_cosine` nan after "invalid value encountered in divide"; expected a ValidationError naming the zero-length bond, or a documented NaN.
- **Impact:** degenerate cells only (a built cell has bonds near 0.97). `amplitude_measure` turns the NaN into a "not finite" ValidationError on the angle scale; on the chain scale the cosine is unused, so raising inside `chain_statistics` would change that function's behaviour, which is why it was left for a decision.
- **Regression test:** tests/test_melts_kg.py::test_regression_D098_zero_length_bond_raises_a_validation_error and the property test `test_zero_length_bonds_are_named` (any chain and bond of a random cell; the repro, chain 0 bond 0 of one three-bead chain, pinned by `@example`)
- **Fix:** the bond directions are computed by a new private helper, `build_melt._bond_directions`, which raises `ValidationError` naming the first zero-length bond, its chain and where its beads coincide. `chain_statistics` calls it only for chains of three beads or more, where the mean cosine is measured; a two-bead chain with a zero-length bond is measured as before (cosine None). Behaviour change (decision taken, recorded here): `amplitude_measure` on the chain scale, which does not use the cosine, now also refuses a cell with coincident successive beads (through its existing ValidationError wrapper); no caller measures such cells on purpose (a built cell or a KG frame has bonds near 0.97).

## D-099 — read_data raises a bare ValueError for a section row that is not numeric
- **Found:** 2026-12-12, while fixing D-072 (WP4 open defects, P1): the same unguarded conversion in `_numeric_table`, shared by data files and dump atom rows
- **Status:** fixed
- **Where:** src/polyequil/io/lammps.py (`_numeric_table`: `np.array(..., dtype=np.float64)`)
- **Symptom:** an Atoms, Bonds or Angles row with a token that is not a number raised ValueError ("could not convert string to float") without the file or section, instead of a FormatError (AGENTS.md rule 5); the same for a dump atom row.
- **Repro:** a data file whose atom 7 row reads `7 8 one ...`: `read_data(path)` raises ValueError.
- **Impact:** a malformed file reported without its name, escaping callers that catch FormatError; no wrong number.
- **Regression test:** tests/test_lammps.py::test_regression_D099_non_numeric_data_row_is_a_format_error and the property test `test_any_non_numeric_token_in_a_data_atoms_row_is_a_format_error` (the repro pinned by `@example`), and the atom-row cases of `test_any_non_numeric_header_or_row_token_is_a_format_error`
- **Fix:** `_numeric_table` raises `FormatError("<where>: a row is not numeric (...)")`, naming the file and section (or frame).

## D-100 — iter_dump lets bad box bounds and column lines escape as unnamed errors
- **Found:** 2026-12-12, in the standards and software reviews of the P1 open-defect fixes (WP4 open defects, P1)
- **Status:** fixed
- **Where:** src/polyequil/io/lammps.py (`_read_dump_table`: `Box.from_bounds` of the bounds, `columns.index("id")`, the column lookup of `_frame_coordinates`)
- **Symptom:** a bound line `nan 10`, `0 inf` or one with hi <= lo raised ValidationError from `Box` without the file or frame; an `ITEM: ATOMS` line without an `id` column raised a bare `ValueError: 'id' is not in list`; more column names than numbers per row raised IndexError. The `iter_dump` Raises section promises a FormatError naming the frame (AGENTS.md rule 5).
- **Repro:** a one-frame dump with the bound line `nan 10.0`: `list(iter_dump(path, topology, dt=0.01))` raises "ValidationError: box lo must contain only finite values"; with `ITEM: ATOMS x y z ix iy iz vx vy vz idx type`, ValueError.
- **Impact:** a malformed file reported without its name and frame, escaping callers that catch FormatError only (`melts/driver.py`); `io.atomistic._iter_atom_dump` shares the reader. No wrong number.
- **Regression test:** tests/test_lammps.py::test_regression_D100_malformed_bounds_and_columns_are_format_errors (the repro, inf, lo == hi, hi < lo, no id column, a column name too many) and the property test `test_any_bound_pair_that_is_no_box_is_a_format_error` (the repro and lo == hi pinned by `@example`)
- **Fix:** `_bounds_box` turns (3, 2) bounds into a Box and raises `FormatError("<where>: box bounds must be finite with hi > lo, ...")`; `_read_dump_table` raises FormatError for a missing `id` column and for column names that do not match the rows.

## D-101 — read_data raises KeyError or IndexError for a missing or malformed bound line
- **Found:** 2026-12-12, in the standards and software reviews of the P1 open-defect fixes (WP4 open defects, P1)
- **Status:** fixed
- **Where:** src/polyequil/io/lammps.py (`read_data`: `header[f"{a}lo {a}hi"][0]`); the same copy in src/polyequil/io/atomistic.py (`_read_lammps_atoms`)
- **Symptom:** a data file without an `xlo xhi` line, or whose line reads `abc 10 xlo xhi` (the D-072 repro moved to a data file), raised `KeyError: 'xlo xhi'`; `0.0 xlo xhi` raised IndexError; non-finite bounds or hi <= lo raised ValidationError without the path.
- **Repro:** the data file of tests/test_lammps.py with its x bound line deleted: `read_data(path)` raises KeyError.
- **Impact:** a malformed data file reported as a bare exception, escaping callers that catch FormatError; no wrong number.
- **Regression test:** tests/test_lammps.py::test_regression_D101_data_file_bounds_line_missing_or_malformed (missing, `abc 10.0`, one number, three numbers, nan, lo == hi) and the property test `test_any_data_bounds_line_that_is_no_box_is_a_format_error` (the missing line pinned by `@example`)
- **Fix:** `_data_bounds` requires exactly two numbers before each `alo ahi` keyword and raises FormatError naming the file; the box goes through `_bounds_box` (D-100). `io.atomistic` uses the same two helpers.

## D-102 — the LAMMPS readers still let other malformed inputs through as bare errors or silent casts
- **Found:** 2026-12-12, in the software review of the P1 open-defect fixes (WP4 open defects, P1); not fixed there
- **Status:** fixed
- **Where:** src/polyequil/io/lammps.py (`_frame_coordinates`, `read_data`, `_index_rows`, `read_log`), and `io.atomistic`, which shares them
- **Symptom:** none of these give a FormatError naming the file (AGENTS.md rule 5):
  - a position `nan` (dump or data file without images): `AssertionError: image reconstruction stayed finite` from `make_whole`, an assert tripped by user input; `inf` gives a RuntimeWarning, then the same;
  - an image column `0.5`, `nan` or `1e30`, a bond index `nan`, a log step `nan`: cast to int silently (a RuntimeWarning only);
  - Atoms rows with 2 columns: IndexError; with 5 columns: ValidationError without the path;
  - non-UTF-8 bytes in a dump, data or log file: UnicodeDecodeError.
- **Repro:** `read_data` of a data file without image flags whose first atom row has x = `nan` raises AssertionError; an image column `0.5` in a dump is read as image 0.
- **Impact:** malformed files only; a silently truncated image flag would put a bead one box away in `unwrapped()` (a wrong number); the rest are unnamed failures.
- **Regression test:** tests/test_lammps.py::test_regression_D102_malformed_data_files_are_format_errors (nan and inf positions with and without images, image flags 0.5, nan and 1e30, an atom type 1.5, a bond atom nan, an angle atom 2.5, Atoms rows of 2, 5 and 8 columns), `test_regression_D102_malformed_dump_rows_are_format_errors` (nan and -inf positions, an unwrapped 1e30 whose image is beyond int32, image flags 0.5, nan and 1e30), `test_regression_D102_log_step_that_is_no_integer_is_a_format_error`, `test_regression_D102_non_utf8_bytes_are_format_errors` (data, dump, log, `dump_images_source`); the property tests `test_any_image_flag_that_is_no_int32_is_a_format_error` (the repro, image 0.5, pinned by `@example`) and `test_any_non_finite_position_in_a_data_file_is_a_format_error` (the repro, x = nan without images, pinned by `@example`); tests/test_atomistic.py::test_regression_D102_malformed_atomistic_lammps_files_are_format_errors (the shared readers through `convert_lammps_atomistic`)
- **Fix:** new helpers in io/lammps.py, shared with io.atomistic: `_read_text` and `_readline` open text as UTF-8 and turn UnicodeDecodeError into FormatError naming the file (and the frame; the decoder reads ahead, so the bad bytes may lie in a later frame); `_first_atoms_columns` is the one scan for the first `ITEM: ATOMS` line (dump_images_source and its atomistic copy); `_finite_positions` names the first atom whose position is not finite; `_integers` casts image flags (int32, stored or implied by an unwrapped position), atom types, bond and angle atoms, Masses types and log steps (int64) only when every value is a finite integer in range, else names the value and row; `_atom_columns` accepts only the style's width with or without three image flags. Valid files read as before.

## D-105 — tests.conftest.make_set cannot make a Kremer-Grest set
- **Found:** 2026-12-12, while writing the `@lammps` test of polyequil-power-analysis (WP7, P2)
- **Status:** fixed
- **Where:** tests/conftest.py (`make_set`, `SMALL_MELT`)
- **Symptom:** `make_set` says it runs "a model's command" on SMALL_MELT, but SMALL_MELT holds `--switch-time 20`, which only the models with a switch-on take; `make_set("kg", ...)` ends in `polyequil-kg: error: unrecognized arguments: --switch-time 20` (exit 2, CalledProcessError).
- **Repro:** `make_set("kg", tmp_path, "--replicas", "2", "--kappa", "1.5")` with `lmp` on PATH.
- **Impact:** no `@lammps` test could make a Kremer-Grest set with the shared helper; none did until now (they all use grest or hsu_kremer). No package code affected.
- **Regression test:** tests/test_melts_kg.py::test_regression_D105_make_set_passes_options_the_model_takes (a property test over the three models, the repro pinned by `@example(module="kg")`; it parses the command line make_set builds with the model's own parser, LAMMPS not run)
- **Fix:** `make_set` drops `--switch-time` for `module == "kg"` (WP4, E2); the power-analysis `@lammps` test uses it, and its own `small_kg_set` is gone.

## D-106 — the run-and-check helpers of the LAMMPS commands are copied between drivers
- **Found:** 2026-12-12, standards review of polyequil-power-analysis (WP7, P2, S1)
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/driver.py (`_finished`, `_reuse_mismatch`, `_execute`, `_convert`/`_write_trajectory`, the clear loop of `_start_runs`); src/polyequil/artifact_response/driver.py (`_finished`, `_reuse_mismatch`, `_execute`, `_convert`, `_clear_outputs`); src/polyequil/orientational_susceptibility/driver.py (`_finished`, `_run`, `LOG_TAIL`); src/polyequil/isothermal_compressibility/driver.py (`_finished`); and the velocity-free dump text built by the stand-ins of tests/test_power_analysis_driver.py and tests/test_artifact_response_driver.py
- **Symptom:** `_reuse_mismatch` exists twice, the finished-run check four times with four criteria (log tail; final files and stages; exit status), the convert-to-.tmp-then-replace sequence twice, and the dump text of the test stand-ins twice (AGENTS.md §5, "the second copy is the signal").
- **Repro:** compare the bodies of `_reuse_mismatch` in the power-analysis and artifact drivers: the same.
- **Impact:** a fix to one copy (D-015, D-077, D-109, D-112) does not reach the others; no wrong number today.
- **Regression test:** tests/test_run.py::test_regression_D106_every_command_judges_a_run_by_the_one_rule (a property test over the four commands and three statuses, the kappa-t "Loop time of" case pinned by `@example`); the shared pieces are tested in tests/test_run.py
- **Fix:** (WP4, E2) one copy each in `polyequil._run`: `finished_run` (one rule, D-240; each command adds only what is its own: final.restart, final.data and the stage marks, the plugin message), `run_lammps` (start, exit status recorded, failures reported), `reuse_mismatch`, `absolute_command` (D-107) and `replace_atomically` (the .tmp-then-replace of both converters; the artifacts' copy no longer leaves a .tmp behind on a failed conversion). The stand-ins' dump text is `FAKE_DUMP_FRAME` in tests/conftest.py. The clear loops (two `unlink` lines over different file lists) are left as they are: not logic worth a function. `melts.driver._Session` (`call`, `on_signal`) still tracks its children and terminates them on a signal by itself: it also handles SIGINT, removes lock files and stops between stages, so it is left as is, a candidate for the D12 follow-up rather than this change.

## D-107 — a relative --lammps with a directory part passes the check, then every run fails
- **Found:** 2026-12-12, SWE review of polyequil-power-analysis (WP7, P2, #4)
- **Status:** fixed (polyequil-power-analysis first; polyequil-chi, polyequil-kappa-t and polyequil-artifacts in WP4, E2)
- **Where:** src/polyequil/power_analysis/driver.py (`_check_values`: `shutil.which` relative to the caller's directory; `_execute` runs in the run directory)
- **Symptom:** `--lammps ./lmp` or `build/lmp` is found by the check, then every run, started in its own directory, fails with "cannot start LAMMPS: No such file or directory", after options.json and the run directories were written.
- **Repro:** `polyequil-power-analysis SET --lammps ./fake_lammps` from the directory holding fake_lammps: "1 runs failed", exit 1.
- **Impact:** a failed invocation; no wrong number.
- **Regression test:** `test_regression_D107_a_relative_lammps_path_is_made_absolute` in tests/test_power_analysis_driver.py, tests/test_orientational_susceptibility.py, tests/test_isothermal_compressibility.py and tests/test_artifact_response_driver.py; the property test `test_a_lammps_command_with_a_directory_becomes_absolute` (the repro pinned by `@example`), now in tests/test_run.py
- **Fix:** `polyequil._run.absolute_command` (was the power-analysis driver's `_absolute_command`) refuses a program that is not found and replaces one with a directory part by its resolved absolute path; a bare name is left to PATH. All four commands call it in `_check_values`. polyequil-kappa-t did not check its LAMMPS at all: a missing one now is a usage error before anything is written, as in the other three.

## D-108 — polyequil-power-analysis reuses a run made on another time grid
- **Found:** 2026-12-12, SWE review of polyequil-power-analysis (WP7, P2, #1); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/driver.py (`_start_runs`: a finished run was compared only on the parent's SHA-256 and the seed)
- **Symptom:** after options.json was removed (the only way the refusal of other options could be met), a run made with --dump-every 0.5 was reused for --dump-every 0.25: "0 runs to do", and the manifest recorded frames every 0.25 tau over files holding frames every 0.5 tau; with other counts the set was stuck on "N frames, planned M". The refusal said "use another --out", an option this command does not have. A time typed off the step grid within the tolerance (500.0000001) was recorded as typed and then refused against 500.
- **Repro:** run with `--run-time 2 --dump-every 0.5`; remove `<set>/power_analysis`; run with `--dump-every 0.25`: exit 0, no run made.
- **Impact:** decorrelation times read from such a manifest are wrong by the ratio of the two grids, silently.
- **Regression test:** `test_regression_D108_a_run_on_another_time_grid_is_not_reused` and the property test `test_reuse_compares_every_expected_field` (the repro pinned by `@example`), tests/test_power_analysis_driver.py; `test_other_options_name_what_to_remove`, `test_times_are_recorded_as_whole_steps`
- **Fix:** each run's seeds.json records dt, nsteps, dumpevery and thermoevery, and reuse compares them; the refusals name the run directories, and options.json with the runs, to remove; the recorded times are the whole steps times dt.

## D-109 — a run redone keeps the HDF5 of the run before it
- **Found:** 2026-12-12, SWE review of polyequil-power-analysis (WP7, P2, #2); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/driver.py (`RUN_OUTPUTS` lacked the HDF5 and its .tmp; `_convert` trusted any file of that name)
- **Symptom:** a run redone after its parent changed (or after its final.restart was lost) kept the earlier HDF5, continued from the old production; the manifest recorded the new parent.
- **Repro:** run; rewrite `rep000/final.restart`; remove the run's final.restart, seeds.json and log.lammps; run again: the HDF5's `power_analysis_parent_step` is the old one.
- **Impact:** a trajectory of another parent under this parent's name.
- **Regression test:** `test_regression_D109_a_redone_run_does_not_keep_the_old_trajectory` and the property test `test_a_trajectory_differs_in_exactly_the_attributes_that_differ` (pinned by `@example`), plus `test_a_trajectory_from_another_run_is_refused`, tests/test_power_analysis_driver.py
- **Fix:** the HDF5 and its .tmp are removed before a run starts; an HDF5 that is reused must record this run's seed, parent SHA-256 (new attribute `power_analysis_restart_sha256`) and timestep, or the set is refused, naming the run to remove.

## D-110 — a log without a Temp column ends polyequil-power-analysis in a traceback
- **Found:** 2026-12-12, SWE review of polyequil-power-analysis (WP7, P2, #3); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/driver.py (`_manifest`: `read_log(log)["temp"]`)
- **Symptom:** a KeyError traceback, and the sets after it in one invocation were never run (AGENTS.md rule 5).
- **Repro:** two sets, the first with a log whose Temp column is renamed: `KeyError: 'temp'`, no manifest for the second.
- **Impact:** an unhelpful failure and skipped sets; no wrong number.
- **Regression test:** `test_regression_D110_a_log_without_temp_names_it_and_other_sets_run` and the property test `test_every_column_a_run_is_checked_on_is_required` (the repro pinned by `@example`), tests/test_power_analysis_driver.py
- **Fix:** `run_thermo` reads every column it needs and raises FormatError naming the log and the missing columns.

## D-111 — a wrong --ktheta continues another model, unnoticed
- **Found:** 2026-12-12, science review of polyequil-power-analysis (WP7, P2, #1); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/driver.py (`_plan`: `runset.kappa` can only confirm a recorded kappa; nothing compared the continuation with its parent)
- **Symptom:** on a set whose seeds.json records no kappa (both existing N = 50 Kremer-Grest sets), `--ktheta 0.0` on the k_theta = 1.5 set ran and wrote the manifest; at step 0 E_angle was 0 against the parent's 0.73832, PotEng 20.767538 against 21.505859, Pxx 4.6844291 against 4.687048 (Press, E_bond, Temp unchanged).
- **Repro:** `polyequil-power-analysis <copy of N50_k1.5_fjc> --ktheta 0.0 --run-time 2`: exit 0.
- **Impact:** a stiff melt relaxing towards flexible statistics; decorrelation times of another model.
- **Regression test:** `test_regression_D111_a_continuation_off_its_parents_state_is_refused` and the property test `test_the_parent_state_differs_where_a_value_moves_beyond_the_tolerance` (the review's numbers pinned by `@example`), tests/test_power_analysis_driver.py
- **Fix:** step 0 of each continuation is compared with the last line of the parent's log.production.lammps (step; PotEng, E_bond, E_angle, Pxx, Pyy, Pzz to STATE_TOLERANCE); a mismatch refuses the set, naming the runs and the remedy; the comparison is in the manifest, and a parent without that log is recorded and printed as not checked.

## D-112 — a run that exited non-zero is taken as finished by the next invocation
- **Found:** 2026-12-12, SWE review of polyequil-power-analysis (WP7, P2, #8); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/driver.py (`_finished` read only the files; the exit status was not kept)
- **Symptom:** a run that wrote every file and then exited 3 failed the invocation, and the next one said "0 runs to do" and wrote the manifest, though the docstring requires exit status 0.
- **Repro:** the stand-in with `FAKE_EXIT=3`, then without.
- **Impact:** a run LAMMPS reported as failed used as data.
- **Regression test:** `test_regression_D112_a_run_that_exited_non_zero_is_run_again` and the property test `test_a_run_is_finished_only_with_exit_status_0` (pinned by `@example`), tests/test_power_analysis_driver.py
- **Fix:** `_execute` records the exit status in the run's seeds.json; a run is finished only with status 0.

## D-115 — autocorrelation_time resolves a decorrelation time from a run shorter than it
- **Found:** 2026-12-12, while adding the refusal of windows shorter than tau_int (P3, `wp9-decorrelation-power`, after the P2 science review found R_g^2 still correlated ~0.45 at 500 tau)
- **Status:** fixed
- **Where:** src/polyequil/observables/autocorrelation.py (`autocorrelation_time`, the status rule)
- **Symptom:** for one replica (rarely two) of a series whose exponential correlation time equals the run or exceeds it, the autocovariance centred on the series' own mean falls through zero early, Sokal's window closes on that false decay and n >= 20 tau_hat holds, so the status is "resolved" with tau_int about 20 samples where the truth is hundreds. Measured on n = 512, tau = 0.5n..5n: 16-20 % of single replicas, 0-0.5 % of pairs, none of 4 or 16 replicas; in every case the block scan of the same replicas found no plateau.
- **Repro:** `autocorrelation_time(ar1_ensemble(exp(-1/512), 512, 1, seed=3))` returns tau = 13.6 (W = 69), status "resolved"; expected a ValidationError (the exact tau_int is ~512 samples, longer than the run). Nearby edge: two replicas, `ar1_ensemble(exp(-1/256), 512, 2, seed=57)`, tau = 25.3 "resolved".
- **Impact:** a power analysis (WP9) fed this tau_int would choose windows and replica counts an order of magnitude too small for chain-scale diagnostics; no released result used it (new code on this branch).
- **Regression test:** tests/test_autocorrelation.py::test_regression_D115_a_run_shorter_than_tau_is_not_resolved, and the property test `test_a_window_shorter_than_tau_never_resolves` (the repro pinned by `@example`)
- **Fix:** with fewer than 8 replicas (`AUTOCORRELATION_PLATEAU_REPLICAS`), a component where no replica's block scan finds a plateau is not resolved; it raises unless `allow_unresolved` (status "no_plateau" since D-119, first "too_short"). The block scan is the independent check that the run is long against the correlation. In the measurement above no replica found a plateau in any of the 1800 slow ensembles. Requiring a plateau in every replica instead was rejected: the scan misses about 1 % of plateaus, so it refused 17 % of ensembles of sixteen good AR(1) replicas (phi = 0.8, n = 2048). **Correction (review, 2026-12-12):** the cost stated here first ("2-37 % of good AR(1) series of 100-450 tau_int refused" for one replica) holds only near n = 2^k. The scan needs about 64 blocks of a few tau_int, and its levels make it depend on n modulo a power of two: one good series at tau_int ~ 10 samples converges in 0 % of cases at n = 1000 or 1023, 62 % at n = 1024, 16 % at n = 2047 and 92 % at n = 2048. So the gate really sets the minimum length at 100-400 tau_int, and with every M it refused good production-size series (D-119). It is now applied only below 8 replicas, where it is needed.

## D-116 — one anticorrelated replica gives a negative error and an opaque failure
- **Found:** 2026-12-12, in the science and SWE reviews of P3 (`wp9-decorrelation-power`)
- **Status:** fixed
- **Where:** src/polyequil/observables/autocorrelation.py (`autocorrelation_time`, the Madras-Sokal error of one replica)
- **Symptom:** for one replica the error is `tau sqrt(2 (2W + 1) / n)`, negative when tau(W) < 0, so `Estimate` raised "an error must be finite and non-negative" even with `allow_unresolved=True`. A single replica of an anticorrelated diagnostic (pressure is the obvious one) could not be analysed at all.
- **Repro:** `autocorrelation_time(np.tile([1.0, -1.0], 50), allow_unresolved=True)`, and a single AR(1) replica at phi = -0.9, n = 2048: ValidationError "an error must be finite and non-negative".
- **Impact:** a refusal with a misleading message; no wrong number.
- **Regression test:** tests/test_autocorrelation.py::test_regression_D116_one_anticorrelated_replica_has_a_non_negative_error, and the property test `test_one_replica_of_any_ar1_returns_an_error_bar` (phi = -0.9 pinned by `@example`)
- **Fix:** the error uses |tau|. The docstring and `conventions.AUTOCORRELATION_TIME` now say that under "below_spacing" only tau_int < spacing is supported; the value itself may be negative and is not an estimate.

## D-117 — detection_power returns NaN for a large noncentrality
- **Found:** 2026-12-12, in the SWE review of P3
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/estimate.py (`_power`, reached from `detection_power`)
- **Symptom:** scipy's `nct.sf` returns NaN from nu ~ 1e10 (scipy 1.13 to 1.18), so `detection_power` returned NaN where its docstring promises a value in [alpha, 1). A near-zero `paired_sd` (two control branches that barely differ) reaches it with an ordinary effect.
- **Repro:** `detection_power(1e12, 1.0, 16)` returns nan; expected 1.0.
- **Impact:** a silent NaN from a public function (AGENTS.md rule 5).
- **Regression test:** tests/test_power_analysis_estimate.py::test_regression_D117_a_huge_noncentrality_has_power_one, and the property test `test_detection_power_is_always_a_probability` (the repro pinned by `@example`)
- **Fix:** beyond nu = `NU_SATURATION` (1e6) times t_c the power is 1 to rounding for every dof >= 1 and is returned as 1.0; a non-finite value short of that raises ValidationError (D-124).

## D-118 — an oscillating autocorrelation is reported "resolved" with an error bar that excludes its bias
- **Found:** 2026-12-12, in the science review of P3
- **Status:** fixed
- **Where:** src/polyequil/observables/autocorrelation.py (`autocorrelation_time`, the status rule; the `consistent` docstring)
- **Symptom:** for Re z of a complex AR(1) (rho_j = r^j cos j theta, the sound mode of the plan's reference table) Sokal's window closes where tau(W) is still swinging. At r = 0.9, theta = 0.2 (exact tau_int 2.07; n = 8192, M = 16), tau came out 2.69 +- 0.05, "resolved", 13 standard errors high, and `consistent` was True in up to half the ensembles. The docstring said the block value is then "the better one", but it is further from the truth (2.91).
- **Repro:** `autocorrelation_time(complex_ar1_ensemble(0.9, 0.2, 8192, 16, seed=0))` returns status "resolved".
- **Impact:** an overestimate of tau (conservative: n_eff too small by up to 10-20 times for S(k_min) or P) labelled as trustworthy.
- **Regression test:** tests/test_autocorrelation.py::test_regression_D118_an_oscillating_autocorrelation_is_not_resolved, and the property test `test_oscillating_autocorrelations_are_never_resolved` (the repro pinned by `@example`); the complex AR(1) reference is `conftest.complex_ar1_ensemble`.
- **Fix:** a window-sensitivity check, max |tau(W') - tau(W)| over W' in [W, 2W] in jackknife errors (median 20-400 for the oscillating cases, about 1 for a monotone decay; above 3 in 1-4 % of good AR(1) ensembles). Above `DETECTION_Z` the status is "window_sensitive" (reported, not refused) and `consistent` is False. The docstring now says that for an oscillating rho neither value is tau_int and both overestimate it.

## D-119 — the D-115 plateau gate refuses good production-size series
- **Found:** 2026-12-12, in the science and SWE reviews of P3
- **Status:** fixed
- **Where:** src/polyequil/observables/autocorrelation.py (`_status`); `conventions.AUTOCORRELATION_TIME`
- **Symptom:** the gate of D-115 asked for a block plateau in some replica at every M. That needs n of 100-400 tau_int, depending on n modulo a power of two, not the documented 20 tau_int. With 16 replicas of 1000 frames, AR(1) at phi = 0.9 (tau 9.5, n = 105 tau) was refused in 386 of 400 components, though its estimate was good (mean 9.50 over 40 seeds). The plan's own R_g^2 case (n = 100, tau = 3.5 frames, M = 16) resolved in 0 of 300 ensembles. The refusal was labelled "too_short", indistinguishable from a genuine D-115 case.
- **Repro:** `autocorrelation_time(ar1_ensemble(0.9, 1000, 16, seed=0))` raises "too short ... 20 tau_int = 214.8" next to "1000 samples".
- **Impact:** the function refused almost every chain-scale series it was written for; it failed closed, so no wrong number.
- **Regression test:** tests/test_autocorrelation.py::test_regression_D119_production_size_series_resolve, and the property test `test_many_replicas_of_a_long_enough_series_are_never_refused` (the repro pinned by `@example`); `test_chain_scale_series_on_the_100_tau_grid` records the plan's case.
- **Fix:** the science reviewer's measured rule. The plateau gate applies only below `AUTOCORRELATION_PLATEAU_REPLICAS` = 8 replicas, with its own status "no_plateau" and message; for every M the length rule is n >= 20 (tau + 2 se) (`AUTOCORRELATION_LENGTH_MARGIN`), which passes nothing at tau >= n / 8 for M = 8-16 and removes most of the selection of a low tau at the boundary. At n = 100, M = 16: tau = 3.5 frames resolves in 63 % of ensembles (median tau_hat / tau 0.90), tau = 6 frames is refused in 99 %.

## D-120 — the window helpers raise bare errors or return NaN at extreme scales
- **Found:** 2026-12-12, in the SWE review of P3
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/estimate.py (`window_variance`, `paired_window_sd`, `required_window`)
- **Symptom:** finite positive inputs gave ZeroDivisionError (`window_variance(1.0, 1e200, 1.0)`, `required_window(1e-200, 1.0, 1.0, 16)`), OverflowError (`window_variance(1e200, 1.0, 1.0)`, `required_window(1e-150, 1.0, 1.0, 16)`), or NaN (`window_variance(1.0, 1e-200, 1e200)`, `paired_window_sd(1.0, 1e-300, 0.0, 1e300)`). The first is even a representable answer (sigma^2).
- **Repro:** as listed.
- **Impact:** bare Python errors and a silent NaN from public functions.
- **Regression test:** tests/test_power_analysis_estimate.py::test_regression_D120_extreme_window_arguments_never_raise_bare_errors, and the property test `test_window_helpers_return_a_finite_number_or_raise` (two repros pinned by `@example`)
- **Fix:** the window integrals are divided by x^order before they are summed (finite for any small x), squares are products, and a ratio or result outside the floating-point range raises ValidationError naming it. `required_window(1e-150, ...)` now returns its fast-limit value.

## D-121 — autocorrelation_time raises bare errors on some inputs and fails at extreme scales
- **Found:** 2026-12-12, in the SWE review of P3
- **Status:** fixed
- **Where:** src/polyequil/observables/autocorrelation.py (`_samples`, `autocorrelation_time`, `_input`)
- **Symptom:** samples of shape (10, 0) raised ValueError from a reshape; `window="a"` or `None` raised TypeError; samples times 1e200 overflowed the autocovariance ("an error must be finite and non-negative") and times 1e-170 underflowed it ("a component has zero variance", next to a comment saying that cannot happen); `spacing=True` was accepted as 1.0 and `allow_unresolved="no"` as True.
- **Repro:** as listed.
- **Impact:** bare errors and misleading messages; arguments silently misread.
- **Regression test:** tests/test_autocorrelation.py::test_regression_D121_bad_arguments_raise_validation_errors, and the property test `test_tau_is_invariant_under_extreme_scales` (the 1e200 repro pinned by `@example`)
- **Fix:** empty samples are refused before the reshape; the window, spacing and `allow_unresolved` are type-checked; samples are centred on the pooled mean and scaled to unit range before the FFT (every estimate is affine-invariant), and an overflow in that average raises ValidationError.

## D-122 — AutocorrelationTime compares a float window equal to an int one and constructs from junk
- **Found:** 2026-12-12, in the SWE review of P3
- **Status:** fixed
- **Where:** src/polyequil/observables/autocorrelation.py (`AutocorrelationTime.__post_init__`, `__eq__`)
- **Symptom:** `__post_init__` only froze the arrays, so `window="junk"`, `spacing=-1.0` or `replica_count=0` constructed, and `__eq__` used `np.array_equal`, so a float `window` compared equal to an int one, unlike the dtype-exact equality of the other result types (D-069).
- **Repro:** `AutocorrelationTime(**{**fields, "spacing": -1.0})` constructs.
- **Impact:** an invalid result could exist; equality looser than the package's convention.
- **Regression test:** tests/test_autocorrelation.py::test_regression_D122_result_fields_are_coerced_and_validated, and the property test `test_equality_requires_matching_dtypes_after_coercion` (`window` pinned by `@example`)
- **Fix:** every array field is coerced to its dtype and shape (`frozen_array`), the status to one of `STATUSES`, the scalars are validated, and `__eq__` also compares dtypes.

## D-123 — the declared scipy floor warns on the default path of the power helper
- **Found:** 2026-12-12, in the SWE review of P3
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/estimate.py (`_power`)
- **Symptom:** on scipy 1.13.0 (the floor in pyproject.toml), `detectable_effect(1.0, 4)` emits "RuntimeWarning: divide by zero encountered in _nct_sf", which `filterwarnings = error` turns into five test failures. The values agree with later scipy to 3e-12; CI's lock (1.17.1, 1.18.1) is silent.
- **Repro:** scipy 1.13.0: `detectable_effect(1.0, 4)` warns. Simulated in the test by an `nct.sf` that divides by zero.
- **Impact:** test failures on the oldest supported scipy; no wrong number.
- **Regression test:** tests/test_power_analysis_estimate.py::test_regression_D123_scipy_division_warnings_are_silenced; property test: `test_detection_power_is_always_a_probability` runs the same path for any effect (`@example` pinned)
- **Fix:** `nct.sf` runs under `np.errstate(divide="ignore")`.

## D-124 — a large z for few replicas gives an untrustworthy number or an internal error
- **Found:** 2026-12-12, in the SWE review of P3
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/estimate.py (`_power`, `_noncentrality`)
- **Symptom:** `detectable_effect(1.0, 2, z=5.0)` took 1.9 s and emitted 228 RuntimeWarnings from scipy's Boost series ("Error in function cdf(non_central_t_distribution)"), then returned a number; `z=8, M=2` raised "no noncentrality reaches power 0.5" from a branch marked `# pragma: no cover` as impossible.
- **Repro:** as listed.
- **Impact:** a number computed from series that did not converge; a misleading message.
- **Regression test:** tests/test_power_analysis_estimate.py::test_regression_D124_a_large_z_for_few_replicas_raises_cleanly, and the `slow` property test `test_detectable_effect_has_its_power_or_raises_for_any_z` (z = 5 and 8 at M = 2 pinned by `@example`); `test_a_bracket_that_never_reaches_the_power_raises` covers the bracket's failure branch.
- **Fix:** a convergence warning, or a NaN short of saturation (D-117), raises ValidationError naming t_c and the degrees of freedom; the bracket failure raises a ValidationError naming t_c, and the pragma is gone.

## D-125 — the response commands leave their LAMMPS runs behind on SIGTERM
- **Found:** 2026-12-12, while writing the SLURM job template (WP10, polyequil-study); not a regression
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py:831, src/polyequil/orientational_susceptibility/driver.py:480, src/polyequil/power_analysis/driver.py:503, src/polyequil/artifact_response/driver.py:747 (`main`: no SIGTERM handler; the melt driver has one, src/polyequil/melts/driver.py:555 `_Session.on_signal`)
- **Symptom:** SIGTERM (what `sbatch --signal=B:TERM@120` and the job script's trap send before a time limit) ends the Python process at once with the default action; the LAMMPS subprocesses it started keep running, unwatched, until SLURM kills the job at the limit. The flock of `output_lock` is released by the kernel, so no stale lock is left, and an unfinished run is run again by the next invocation (a run is finished only with final.restart and exit status 0).
- **Repro:** `polyequil-kappa-t <set> --lammps <lmp> &`, then `kill -TERM %1` while a run is going: the `lmp` processes are still in `ps`.
- **Impact:** wasted core time between the signal and the job's end (at most the 120 s of the template), and LAMMPS still writing files of a run the next invocation starts again; no wrong number found. Outside SLURM, Ctrl-C reaches the whole process group and stops the runs.
- **Regression test:** tests/test_run.py::test_regression_D125_sigterm_stops_the_running_lammps_and_exits_143 (in-process: the running LAMMPS is terminated, the queued one never starts, its status is recorded) and `test_every_command_stops_its_lammps_runs_on_sigterm`, over the four commands as subprocesses (exit 143, no LAMMPS left)
- **Fix:** `polyequil._run.stop_on_sigterm` around each command's loop over sets: SIGTERM terminates every LAMMPS process `run_lammps` started, keeps any other from starting, and raises SystemExit(128 + 15) in the main thread; the worker threads record each run's exit status (-15), so the next invocation runs them again. As in `melts.driver._Session`, but SIGINT is left to its default (Ctrl-C reaches the whole process group). Only the started process is signalled: `mpirun` and `srun` pass SIGTERM on, and a wrapper script must `exec` LAMMPS (D-245, open, for a process-group stop). Since D-245's fix (2026-12-14) each run has its own process group, which SIGTERM, SIGINT and SIGHUP reach as a whole, with SIGKILL after a grace period.

## D-126 — polyequil-kappa-t's main takes no argument list
- **Found:** 2026-12-12, while checking the commands' parsers for the study driver (WP10); not a regression
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`main()` read `sys.argv` only)
- **Symptom:** every other command's entry point is `main(argv: Sequence[str] | None = None)`; `polyequil-kappa-t`'s cannot be called in-process with an argument list, so tests and drivers must patch `sys.argv` or use the private `_parser`.
- **Repro:** `from polyequil.isothermal_compressibility.driver import main; main(["--help"])`: TypeError.
- **Impact:** an inconsistent public contract; no wrong result.
- **Regression test:** `test_regression_D126_kappa_t_main_takes_an_argument_list` (`main(["--help"])` exits 0, `main([])` exits 2) and the property test `test_every_command_parses_the_argument_list_it_is_given` over every command of `[project.scripts]` (the repro's command pinned by `@example`), tests/test_console_scripts.py; both fail on the code before #43 (added in the docs sync, WP11, #50)
- **Fix:** `main(argv: Sequence[str] | None = None)` parses its argument, as the other commands do (0833a06, #43).

## D-127 — the study accepts chi's and the artifacts' piloted defaults for stiffer chains
- **Found:** 2026-12-12, science review of polyequil-study (WP10, P4, S1); never released
- **Status:** fixed
- **Where:** src/polyequil/study/matrix.py:120 (`PILOT_CELL` was (kg, 50) at any stiffness), :882 (`_check_cell`)
- **Symptom:** a Kremer-Grest cell of N = 50 with `kappa = [2.5]` was accepted without `--discard` for chi or `--production` for the artifacts, although chi's 9000 tau is three Rouse times at k_theta = 1.5 ("too short for longer or stiffer chains") and the relaxation was piloted at k_theta = 0 and 1.5 only.
- **Repro:** the example study with `kappa = [2.5]`: 10 jobs, no error.
- **Impact:** chi measured after about 2 instead of 3 Rouse times at k_theta = 2.5, by a default the study claims not to invent.
- **Regression test:** `test_regression_D127_pilot_defaults_are_refused_above_kappa_1_5` and the property test `test_the_pilot_defaults_hold_up_to_kappa_1_5_only` (pinned by `@example(kappa=2.5)`), tests/test_study_matrix.py
- **Fix:** the piloted cell is (kg, N = 50) with every stiffness at most `PILOT_KAPPA` = 1.5; any other cell must give both options.

## D-128 — chi is accepted with a multi-rank launcher or Kokkos/GPU suffixes it cannot run
- **Found:** 2026-12-12, science review of polyequil-study (WP10, P4, S4); never released
- **Status:** fixed
- **Where:** src/polyequil/study/matrix.py:129 (`ACCELERATORS`), :837 (`_check_study`)
- **Symptom:** `launcher = "srun --exact -n 4"` without the plugin was accepted, but the Python field raises "runs on one MPI process only" (orientational_susceptibility/field.py), so every chi run dies after the melts; `-sf kk/host`, `-suffix kk/device`, `-sf hybrid gpu omp`, `-sf hybrid kk omp` and `-pk gpu` passed the accelerator check.
- **Repro:** the default study with `launcher = "srun --exact -n 4"`, `cores_per_run = 4`, `plugin = ""`: accepted.
- **Impact:** a day of queue lost per chi job; no wrong number (LAMMPS stops).
- **Regression test:** `test_regression_D128_chi_refuses_a_launcher_without_the_plugin` and the property test `test_chi_needs_the_plugin_exactly_for_ranks_and_accelerators` (pinned by `@example(("-sf kk/host", ""), False)`), tests/test_study_matrix.py
- **Fix:** chi without the plugin is refused with any launcher; the accelerator pattern takes `hybrid`, `kk/...`, `.../gpu` suffixes and `-pk gpu|kokkos`.

## D-129 — a cell's temperatures are not checked against its thermal history
- **Found:** 2026-12-12, science review of polyequil-study (WP10, P4, S5); never released
- **Status:** fixed
- **Where:** src/polyequil/study/matrix.py:882 (`_check_cell` checked only that temperatures were given; now :987 `_history_steps`)
- **Symptom:** Grest with `--history isothermal --temperature 0.6` and `temperatures = [0.5]` gave five jobs; the branches would fail on the cluster (`runset.productions` refuses a temperature the set lacks), after the melt.
- **Repro:** `GREST_CELL` of tests/test_study_matrix.py with `temperatures = [0.5]`: accepted.
- **Impact:** failed jobs after a long melt; nothing read at a wrong temperature.
- **Regression test:** `test_regression_D129_temperatures_must_be_productions_of_the_history` and the property test `test_temperatures_are_accepted_iff_the_history_produces_them` (pinned by `@example([0.4])`), tests/test_study_matrix.py
- **Fix:** the melt's history is scheduled with `melts.history.schedule` while the study is expanded; every cell temperature must be a stage's `t_stop` (to `history.TOLERANCE`).

## D-130 — the wall-time estimate ignores the options, the timestep, the history and chi's Python field
- **Found:** 2026-12-12, science review of polyequil-study (WP10, P4, S2 and S3); never released
- **Status:** fixed
- **Where:** src/polyequil/study/matrix.py:1017 (`_steps`, which replaced `STEPS_PER_PARENT`, fixed N = 50 Kremer-Grest numbers; the parsed options were discarded)
- **Symptom:** a Grest chi job with `--discard 20000` at dt = 0.005 was estimated as Kremer-Grest's 3.1 h instead of 9.9 h (and three times that with the Python field); the switch-on and history of a melt were not counted; kappa-t's run time `max(1e7 / beads, 200)` was taken as 2000 tau for any system (8 times too high at 1000 chains); the example's 324 core-hours were about 730.
- **Repro:** the example's commented Grest cell, `polyequil-study plan`.
- **Impact:** time limits chosen from the estimate too short (jobs resubmitted) or too long (queue priority); no physics affected.
- **Regression test:** `test_regression_D130_the_estimate_follows_options_timestep_and_field` and the property test `test_the_branch_estimates_are_the_commands_step_counts` (pinned by `@example(n_chains=1000, ...)`), tests/test_study_matrix.py
- **Fix:** steps per parent from each command's parsed options and defaults (`_steps`) and the set's timestep; a melt with a history counts its switch-on, stages and one production per stage; chi without the plugin counts `PYTHON_FIELD_COST` = 3 (the chi driver's docstring); `plan` notes that models other than Kremer-Grest are costed at Kremer-Grest's measured rate.

## D-131 — submit resubmits a job that finishes while squeue is being asked
- **Found:** 2026-12-12, SWE review of polyequil-study (WP10, P4, S1); never released
- **Status:** fixed
- **Where:** src/polyequil/study/driver.py:343 (`_submit` checked the disk, then asked squeue)
- **Symptom:** a job that ended between the two looked neither done (checked before) nor queued (gone from squeue) and was submitted again.
- **Repro:** after a full submit, an squeue stand-in that finishes both melts when it is asked and lists only the four children: `N50_k0.0_fjc-melt: submitted (job 1006)`.
- **Impact:** a duplicate job (the command then finds nothing to do, or, for a set still being extended, two invocations on one set: the second exits 1 on the locks).
- **Regression test:** `test_regression_D131_a_job_that_ends_while_squeue_is_asked_is_not_resubmitted` and the property test `test_nothing_done_or_queued_at_the_snapshot_is_submitted` (pinned by `@example(finished={0, 3})`), tests/test_study_driver.py
- **Fix:** squeue is asked first; a job missing from that snapshot has left the queue, so its disk state is final when it is checked next.

## D-132 — a queued child keeps its dependency on a parent that ended and is submitted again
- **Found:** 2026-12-12, SWE review of polyequil-study (WP10, P4, S2); never released
- **Status:** fixed
- **Where:** src/polyequil/study/driver.py:343 (`_submit` kept every queued job as it was; now :391 `_kept`, :407 `_cancel`)
- **Symptom:** after a melt ended without its output while its children were pending on its id, `submit` resubmitted the melt and reported the children as PENDING; they waited on the dead id, and `--kill-on-invalid-dep` then removed them, so a third `submit` was needed.
- **Repro:** squeue lists only `1001 PENDING; 1002 PENDING` (the melt 1000 has ended): melt resubmitted as 1006, children left on 1000.
- **Impact:** a lost round of the queue, reported as success.
- **Regression test:** `test_regression_D132_a_queued_child_of_a_resubmitted_parent_is_resubmitted` and the property test `test_every_queued_job_waits_on_ids_that_are_queued` (pinned by `@example(queued={1, 2})`), tests/test_study_driver.py
- **Fix:** a queued job one of whose parents is submitted in the same pass is cancelled (`slurm.scancel`) and submitted again with the parent's new id; `submit` prints both.

## D-133 — an unreadable or misshapen jobs.json ends submit and status in a traceback
- **Found:** 2026-12-12, SWE review of polyequil-study (WP10, P4, S3); never released
- **Status:** fixed
- **Where:** src/polyequil/study/driver.py:295 (`_record` raised outside any handler, and read any JSON object), :93 (`main`)
- **Symptom:** a truncated `jobs.json` gave an uncaught `ValidationError`, and `{"jobs": {"name": "1000"}}` an `AttributeError`, after `submit` had rewritten every script.
- **Repro:** write either text to `<out>/jobs.json`, then `polyequil-study submit study.toml --out <out>`.
- **Impact:** a traceback instead of the documented exit status 2; no job submitted wrongly.
- **Regression test:** `test_regression_D133_a_bad_jobs_json_is_a_usage_error` and the property test `test_any_jobs_json_is_used_or_refused_with_status_2` (pinned by `@example`), tests/test_study_driver.py
- **Fix:** `_record` checks the shape (jobs by name, each a table with a numeric string id) and names the file; `submit` reads it before writing anything; `main` turns any `ValidationError`, `FormatError` or `OSError` of write, submit and status into a usage error.

## D-134 — the job script can differ from what the template and the study say
- **Found:** 2026-12-12, SWE review of polyequil-study (WP10, P4, S4, S5 and S6); never released
- **Status:** fixed
- **Where:** src/polyequil/study/slurm.py:81 (`JobTemplate.pattern` took `[a-z_]+` only), :92 (`render` removed `@{key}\n` anywhere), src/polyequil/study/matrix.py:725 (`_site`)
- **Symptom:** `@{Account}`, `@{cpus-per-task}` and `@{name1}` in a user's template were left in the script, contrary to the docstring; with an empty value, `X=@{setup}\nnext` became `X=next` and `@@{modules}\nnext` became `@next`; `account = "acct\ntouch /tmp/x"` wrote a command into the `#SBATCH` block, after which sbatch ignores the remaining directives; `modules = ["a; echo hi"]` ran `echo`.
- **Repro:** `slurm.render(job, study, out, template="A @{Account} @{name}")` returned `"A @{Account} <name>"`.
- **Impact:** a misspelt option or a dropped directive in a job, unnoticed until it ran.
- **Regression test:** `test_regression_D134_misspelt_placeholders_and_line_joins_are_refused` and the property tests `test_a_template_renders_with_no_placeholder_left_or_is_refused` and `test_a_site_string_with_a_line_break_is_refused` (pinned by `@example`), tests/test_study_slurm.py
- **Fix:** any `@{...}` is a placeholder (an unknown one is refused); a line is removed only when it consists of an empty placeholder; a newline or carriage return in `account`, `partition`, `mem_per_cpu`, `sbatch` or `modules` is refused, and module names are quoted.

## D-135 — reference_paths(download=True) raises a raw OSError when the cache folder cannot be made
- **Found:** 2026-12-12, in the standards review of WP11 (reference-data loader, P5)
- **Status:** fixed
- **Where:** src/polyequil/reference.py (`_download`: `cache.mkdir` outside the guarded block)
- **Symptom:** the docstring of `reference_paths` promises ValidationError when a download fails, but a cache folder that cannot be created (XDG_CACHE_HOME is a file, or a read-only home) raised a bare NotADirectoryError or PermissionError before any URL was opened. A read-only existing cache gave a ValidationError that blamed the URL ("could not fetch ...") for a local write failure.
- **Repro:** `XDG_CACHE_HOME=/dev/null/x`, a set with a URL found nowhere: `reference_paths(name, download=True)` raises `NotADirectoryError: [Errno 20] Not a directory: '/dev/null/x/polyequil/<name>'` (expected ValidationError naming the cache folder and XDG_CACHE_HOME).
- **Impact:** an unhelpful error type and message on first download; no wrong data.
- **Regression test:** tests/test_reference.py::test_regression_D135_unwritable_cache_raises_validation_error; property test `test_any_unwritable_cache_level_raises_validation_error` (a file at each level of the cache path, the repro pinned by `@example`)
- **Fix:** the folder is made, and each download's temporary file opened, inside one guard that raises ValidationError naming the cache folder and XDG_CACHE_HOME; fetch failures (URLError, HTTPException, OSError while reading) keep their own "could not fetch" message.

## D-145 — polyequil-kappa-t ends with a traceback when the analysis refuses a set's logs
- **Found:** 2026-12-12, while fixing D-039 and D-040 (WP7)
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`main` called `_report` outside any `try`)
- **Symptom:** after every run of a set finished, a ValidationError or FormatError from the analysis (a bulk modulus that is not positive, a log without a thermo block, and since D-084 a record that is not strict JSON) ended the command with a traceback, and the sets named after it were not measured. polyequil-chi reports the same errors on stderr, naming the set, and goes on.
- **Repro:** a Kremer-Grest set and a stand-in for LAMMPS whose pressure falls with the density (P = 5 - 20 ln(rho / rho0)): `polyequil-kappa-t SET --discard 1 --run-time 2` printed `Traceback ... polyequil.errors.ValidationError: parent 0, age 0: bulk modulus -20.000000000000046 is not positive`, status 1.
- **Impact:** a traceback instead of a message, and the later sets of the invocation left unmeasured; no wrong number was written.
- **Regression test:** `test_regression_D145_an_analysis_that_fails_is_reported_without_a_traceback`, tests/test_isothermal_compressibility.py (the nearby edge: a good set named after the bad one is measured)
- **Fix:** `_run_set` catches ValidationError, FormatError and OSError from the analysis, prints them naming the set, and the command goes on to the next set and exits 1. Two errors that were not package errors escaped it; they are D-146.

## D-146 — polyequil-kappa-t ends with a KeyError or ZeroDivisionError traceback for logs the fit cannot use
- **Found:** 2026-12-12, in the SWE review of the response records (WP7, S2); D-145 was incomplete
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`_fit_runs`: `thermo["press"]` and the other columns read without a check; `1.0 / bulk_modulus(...)` for the two-point value)
- **Symptom:** a response log without one of the columns the fit reads (Time, Temp, Press, Density) raised KeyError (or IndexError for an empty column), and runs whose pressure does not change with the density gave a two-point modulus of exactly 0 and a ZeroDivisionError. Neither is a package error, so the catch of D-145 let them through: a traceback, and the later sets not measured.
- **Repro:** the stand-in for LAMMPS of the tests with `FAKE_MODULUS=0`: `polyequil-kappa-t SET --discard 1 --run-time 2` ends with `ZeroDivisionError: float division by zero`; with the header's Press renamed Pzz, `KeyError: 'press'`.
- **Impact:** a traceback instead of a message, for logs no LAMMPS run of response.in writes (a modulus of exactly 0 needs equal mean pressures to the last bit); no wrong number was written.
- **Regression test:** `test_regression_D146_logs_the_fit_cannot_use_are_reported` (either refusal of equal pressures: their fit is 0 or, after rounding on Linux, about -3e-14), `test_regression_D146_an_exact_zero_two_point_modulus_is_refused` (the fit made to return exactly 0), and the property tests `test_a_log_missing_a_column_is_a_format_error` (any missing columns; the repro's Press pinned) and `test_the_two_point_kappa_t_is_one_over_the_modulus_or_refused` (any integer modulus; the repro's 0 pinned), tests/test_isothermal_compressibility.py
- **Fix:** `_fit_runs` checks the columns (`THERMO_COLUMNS`) as polyequil-chi's `run_summary` does, raising a FormatError naming the log and the columns, and raises a ValidationError naming the runs for a two-point modulus of 0.

## D-147 — a polyequil-kappa-t folder in use stops the command before the other sets
- **Found:** 2026-12-12, in the SWE review of the response records (WP7, S1)
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`main`: the lock was taken in the `try` whose errors go to `ap.error`)
- **Symptom:** a set whose output directory was held by another invocation (D-040) ended the command with an argparse error, status 2: the sets named after it were not measured, and an earlier set's failure (status 1) was reported as a usage error.
- **Repro:** two sets, the first one's `kappa_T` locked by another process: `polyequil-kappa-t BUSY FREE --discard 1 --run-time 2` exits 2 with "is in use by another invocation" and FREE has no kappa_T.json.
- **Impact:** the sets after a busy one left unmeasured in a batch invocation; no wrong number.
- **Regression test:** `test_regression_D147_a_folder_in_use_does_not_stop_the_other_sets` and the property test `test_every_free_set_is_measured_whichever_are_in_use` (any pattern of busy folders; the repro's busy first set pinned), tests/test_isothermal_compressibility.py; `test_regression_D040_a_kappa_t_folder_in_use_is_refused` now expects status 1
- **Fix:** the lock is taken in its own `try`: a refusal is printed naming the set, the command goes on and exits 1, as polyequil-chi does. A refusal of the options or of the set itself still exits 2 and stops: it is an error of the command line, which the next set would repeat.

## D-148 — polyequil-kappa-t records any options for runs whose options are unknown
- **Found:** 2026-12-12, in the SWE review of the response records (WP7, S3); the hole D-039's fix left open
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`_record_options`)
- **Symptom:** an output directory with runs (rep*/) but neither options.json nor kappa_T.json, which an invocation of before D-039 that was interrupted leaves, was accepted under any options, which were then written to options.json as the runs' own: the mixing D-039 describes, once more.
- **Repro:** run a set, delete OUT/options.json and OUT/kappa_T.json, then `polyequil-kappa-t SET --discard 1 --run-time 2 --root-seed 99`: status 0, the finished runs reused and options.json records root seed 99.
- **Impact:** a kappa_T from runs of other options, only for a directory an old invocation left unfinished; nothing says so in the record.
- **Regression test:** `test_regression_D148_runs_of_unknown_options_are_refused` (the repro, the original options as well; the nearby edge: an empty directory is accepted) and the property test `test_options_are_recorded_only_where_no_runs_are_unaccounted_for` (any rep* directories, with and without the lock file; the repro pinned), tests/test_isothermal_compressibility.py
- **Fix:** `_record_options` refuses such a directory, naming its rep* directories: "runs ... of unknown options; use another --out, or remove them". A directory with options.json or kappa_T.json is unchanged.

## D-149 — a failed re-run of polyequil-chi or polyequil-kappa-t leaves the record of before
- **Found:** 2026-12-12, in the SWE review of the response records (WP7, N1)
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`_run_set`), src/polyequil/orientational_susceptibility/driver.py (`_run_set`)
- **Symptom:** a re-run whose runs or analysis failed exited 1 but left the kappa_T.json or chi.json of the earlier invocation, which need not describe the runs now in the directory (a replica added since, say). polyequil-artifacts removes its result in that case (D-088).
- **Repro:** run a set, delete one run's log.lammps, then re-run with `--lammps false` (kappa-t) or a stand-in that does not finish (chi): status 1, and the old kappa_T.json or chi.json is still there.
- **Impact:** a result file that can be read as the outcome of the last invocation when it is not; its numbers were right for the runs it was made from.
- **Regression test:** `test_regression_D149_a_failed_re_run_leaves_no_kappa_t_json` and the property test `test_kappa_t_json_exists_exactly_after_a_set_that_succeeded` (runs and analysis failing or not; the repro pinned), tests/test_isothermal_compressibility.py; `test_regression_D149_a_failed_re_run_leaves_no_chi_json`, tests/test_orientational_susceptibility.py
- **Fix:** under the lock and after the options are recorded (a legacy kappa_T.json is read for them first), the record of before is removed; a set that succeeds writes it again.

## D-150 — polyequil-chi ends with a traceback for an OSError or another package error of a set
- **Found:** 2026-12-12, in the SWE review of the response records (WP7, N3)
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/driver.py (`main` caught ValidationError and FormatError only)
- **Symptom:** `run_summary` documents an OSError for a log that cannot be opened, and writing chi.json can raise one; `main` did not catch it, so the command ended with a traceback and the sets after it were not run (the same as D-094 for polyequil-artifacts).
- **Repro:** `_run_set` of the first of two sets raising `PermissionError(13, "Permission denied", ".../chi.json")`: the PermissionError propagates out of `main`, and the second set is not run.
- **Impact:** a traceback instead of a message, and the later sets skipped; no wrong number.
- **Regression test:** `test_regression_D150_an_os_error_of_a_set_is_reported` and the property test `test_main_turns_every_set_error_into_status_1` (ValidationError, FormatError, EnsembleError, OSError; the repro's OSError pinned), tests/test_orientational_susceptibility.py
- **Fix:** `main` catches `(PolyequilError, OSError)` per set, as polyequil-artifacts does.

## D-155 — msd returns a spurious displacement when the box changes between frames
- **Found:** 2026-12-12, in the science review of `msd` (P7, WP5)
- **Status:** fixed
- **Where:** src/polyequil/observables/dynamics.py (`msd`, through `WindowData.unwrapped`: x + n L(t))
- **Symptom:** in a box whose lengths change (NPT, a ramp, a compression), the unwrapped displacement between frames a and b contains n (L_b - L_a), which is not motion; it grows with the image count, not the lag, and msd returned it silently. g2 and C_ee are unaffected (intra-chain image differences scale like real separations).
- **Repro:** beads frozen in fractional coordinates with image flag 1 in a box of 18 that grows by 3 % and shrinks back: g1 = g3 of order 0.3 sigma^2 at lag 1 with no bead moving (0.80 sigma^2 for a 3 % ramp in the review's 100 x 50 probe); expected: refuse.
- **Impact:** any MSD of a varying-box window; the study's productions are NVT in a fixed box, so no number so far.
- **Regression test:** tests/test_dynamics.py::test_regression_D155_msd_refuses_a_box_that_changes; property `test_msd_runs_only_on_a_constant_box` (repro pinned by `@example`)
- **Fix:** `msd` raises ValidationError naming the box lengths of frame 0 and of the first frame that differs; the constant-box condition is in `conventions.MSD` and the docstring. `end_to_end_autocorrelation` keeps accepting such windows. A correct NPT unwrap (accumulating x_b - x_a + (n_b - n_a) L_b frame to frame) is left for later.

## D-156 — msd and end_to_end_autocorrelation match a lag to the wrong pairs of frames when times are large against their spacing
- **Found:** 2026-12-12, in the SWE review of `msd` (P7, WP5)
- **Status:** fixed
- **Where:** src/polyequil/observables/dynamics.py (`_checked_window_and_pairs`; tolerance `LAG_RELATIVE_TOLERANCE` x max |t|)
- **Symptom:** the lag tolerance is relative to the largest time, not to the frame spacing; once max |t| / spacing reaches about 1e9 a lag matched neighbouring pairs, including pairs with a negative time difference. A non-finite time made the tolerance infinite and matched every pair.
- **Repro:** three frames at t = 1e7 + [0, 0.005, 0.01]: `msd(window, lags=[0.005])` gave origin_counts 7 (true 2) and `lags=[0.0]` gave MSD(0) = 11.7 instead of 0; times [0, 1, inf] with `lags=[1.0]` returned a number from 8 pairs.
- **Impact:** a silently wrong MSD or C_ee on such grids (about 1e9 steps of per-step frames); none on the study's data (max t 2e4, spacing 5).
- **Regression test:** tests/test_dynamics.py::test_regression_D156_lag_tolerance_wider_than_half_the_spacing and `test_refuses_a_non_window_and_bad_times`; property `test_lags_match_exactly_the_pairs_of_frames_that_far_apart` (an integer-step oracle, repro pinned by `@example`)
- **Fix:** times must be finite; a window whose tolerance is not below half its smallest frame spacing is refused, naming both; only pairs with the end at or after the origin are matched; two lags that select the same pairs are refused.

## D-157 — msd and end_to_end_autocorrelation let bad input escape as TypeError, ValueError or AssertionError
- **Found:** 2026-12-12, in the SWE review of `msd` (P7, WP5)
- **Status:** fixed
- **Where:** src/polyequil/observables/dynamics.py (`_checked_lags`, the `kind` check, `_checked_window_and_pairs`, the asserts after the means)
- **Symptom:** a 0-d `lags` array raised `TypeError: len() of unsized object`; `kind=["g1"]` raised `TypeError: unhashable type`; a window with no frames raised a bare ValueError from `np.max`; a NaN position fired the internal asserts (`AssertionError`), which name no value (AGENTS.md rule 5).
- **Repro:** `msd(window, lags=np.array(1.0))`, `msd(window, lags=[1.0], kind=["g1"])`, a WindowData of zero frames, a window with positions[1, 2, 0] = nan.
- **Impact:** unhelpful errors; no wrong number.
- **Regression test:** tests/test_dynamics.py::test_regression_D157_bad_input_raises_validation_error, ::test_regression_D157_kind_that_is_not_a_string; property `test_a_non_finite_position_is_refused_by_name` (repro pinned by `@example`)
- **Fix:** lags must be one-dimensional, `kind` a str, the window non-empty, positions and box bounds finite (the first bad frame and bead named), all checked before any arithmetic.

## D-165 — polyequil-power-analyse cannot take a chain-scale tau_int from the parent productions
- **Found:** 2026-12-12, while building polyequil-power-analyse (WP9, P8)
- **Status:** partially fixed: the path is built and tested, but on the current N = 50 sets of 20000 tau R_g^2 and the MSID at N - 1 are still `too_short` or `window_open` on the parents (the E3 science review: the Rouse time is about 1700 tau at k_theta = 0 and 3500 tau at 1.5, not the 1e3 tau below, and tau_int of R_g^2 about 820 +- 160 and 1650 +- 500 tau; the length rule passes reliably from about 33 tau_int of equilibrated window, so productions of about 33000 and 65000 tau). Fully fixed when such productions exist or the maintainer changes how an unresolved tau_int is used.
- **Where:** src/polyequil/power_analysis/analysis.py (`analyse`, `CHAIN_NOTE`, which now states N and the continuation's run time); src/polyequil/power_analysis/parents.py
- **Symptom:** R_g^2 and the MSID at N - 1 decorrelate over the Rouse time, about 1e3 tau at N = 50, and the order tensor (q_aa, the centred S_Q(0)) may have a slow part too (how slow is not established here), but the command reads only the 500 tau dense continuations. Their tau_int is then `window_open`, `too_short` or `no_plateau`, and power.json writes null for it and for its whole Ornstein-Uhlenbeck model (with the note that it must come from the parents). It does not report a wrong number, but it gives no model for these diagnostics.
- **Repro:** `polyequil-power-analyse` on an N = 50 set after `polyequil-power-analysis` with the defaults: `diagnostics.rg2.tau.status` is not `resolved` and `diagnostics.rg2.model.sigma_d` is null.
- **Impact:** for chain-scale diagnostics the window and M can be planned only from a measured sigma_d (`--detection`, the zero1 - zero0 control of WP8), not from the model. Building it needs: HDF5 of the parent productions (the melt commands leave a text dump, traj.lammpstrj, which is not converted), their equilibrated window (t_eq, a per-set choice), the slow, uniform part of the production's two-rate frame grid (autocorrelation_time refuses a non-uniform grid), and a check that each production's root_seed is its continuation's parent's. An option such as `--parents-from DIR --parent-window T0 T1` would then measure these diagnostics there.
- **Regression test:** `tests/test_power_analysis_parents.py::test_regression_D165_chain_scale_tau_int_comes_from_the_parent_productions` (a continuation whose R_g^2 is `window_open`, parents with a planted tau_int of 150 tau on a two-rate grid: resolved within 3 s.e.); the property test `test_the_window_is_its_frames_exactly_when_they_are_uniform` (the KG production grid pinned by `@example`); `test_a_planted_parent_tau_is_measured_on_the_slow_grid` (slow; four fixed seeds, 4 s.e., D-254); the error contract in `test_parents_that_do_not_match_the_set_are_refused_before_any_write`; `test_chain_scale_diagnostics_say_where_tau_must_come_from` (tests/test_power_analysis_analysis.py) still pins the note without parents.
- **Fix:** `--parents-from DIR --parent-window T_EQ T1` (`analyse(parents_from=, parent_window=)`, src/polyequil/power_analysis/parents.py, `conventions.POWER_ANALYSIS_PARENTS`): each parent of the manifest is matched to a finished production of DIR by replica, root_seed, the SHA-256 of final.restart (the manifest's restart_sha256), timestep and chains; its traj.lammpstrj is converted into a temporary directory; the frames in [T_EQ, T1] must be uniformly spaced (a window holding both rates of the grid is refused, naming where the uniform part starts); tau_int, sigma and the model of the chain-scale diagnostics come from that series (`tau_source` "parents", the continuation's under `dense`), and power.json records the window, the grid and the productions under `parents`. T_EQ has no default.

## D-166 — a non-finite number in detection.json is reported as one in the manifest
- **Found:** 2026-12-12, standards review of polyequil-power-analyse (WP9, P8, S2); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/analysis.py (`_read_detection`), which called `_check_finite` of src/polyequil/artifact_response/analysis.py, a private helper whose message always says "the manifest"
- **Symptom:** a NaN anywhere in a detection.json given to `--detection` was refused with "the manifest holds nan at /...", naming neither the file nor the option.
- **Repro:** replace `"alpha": ` with `"alpha": NaN, "x": ` in a detection.json and pass it: the message says "manifest".
- **Impact:** a misleading message (the power_analysis.json was looked for, not detection.json); no wrong number.
- **Regression test:** `test_regression_D166_a_non_finite_detection_number_names_the_detection_file` (tests/test_power_analysis_analysis.py); the doctest of `polyequil._run.check_finite`
- **Fix:** `polyequil._run.check_finite(document, where)` (with `non_finite`), moved from the WP8 analysis, names the document; both analyses and the manifest read call it.

## D-167 — a malformed control entry of detection.json ends in a traceback
- **Found:** 2026-12-12, SWE review of polyequil-power-analyse (WP9, P8, item 1); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/analysis.py (`_control_errors`, `_read_detection`)
- **Symptom:** a scored control entry without `difference`, with a null, a string, an empty list or a number in place of its errors, or an operator whose `diagnostics` is not an object raised KeyError, IndexError, TypeError, ValueError or AttributeError; `main` let them through as a traceback (exit 1 without the reason).
- **Repro:** `record["operators"]["align"]["diagnostics"]["rg2"]["difference"]["error"][0][0] = None`, then `polyequil-power-analyse SET --detection detection.json`: `TypeError: float() argument must be ... not 'NoneType'`.
- **Impact:** a hand-edited or truncated detection.json gave a traceback instead of a refusal; no wrong number.
- **Regression test:** `test_regression_D167_a_malformed_detection_file_is_refused_not_a_traceback` (null, missing, wrong type, empty, a string) and `test_regression_D167_an_operator_whose_diagnostics_are_not_an_object`; the property test `test_any_control_entry_is_read_or_refused` (any JSON value as the errors, pinned by `@example(value=None)` and `@example(value=[[None, 1.0]])`), tests/test_power_analysis_analysis.py
- **Fix:** the operators and their diagnostics are checked to be objects when the file is read, and a scored entry's errors are read inside one check that raises `ValidationError` naming the file and the diagnostic.

## D-168 — a rerun of polyequil-power-analysis leaves power.json of the earlier continuations
- **Found:** 2026-12-12, SWE review of polyequil-power-analyse (WP9, P8, item 2); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/driver.py (`_run_set`), src/polyequil/power_analysis/analysis.py (module docstring, `_read_manifest`, `analyse`)
- **Symptom:** the stage driver removed power_analysis.json before a rerun but not the power.json written beside it, so a report of the old continuations sat beside a new manifest; nothing in power.json tied it to the manifest it read, and the module docstring claimed that a failure always left no report.
- **Repro:** run the stage, write power.json, run the stage again (with other options): power.json is still there.
- **Impact:** a stale report could be read as the new set's.
- **Regression test:** `test_regression_D168_a_rerun_of_the_stage_removes_the_report` and `test_regression_D168_the_report_records_its_manifest` (tests/test_power_analysis_analysis.py)
- **Fix:** `driver.POWER` names the report; `_run_set` unlinks it with the manifest. power.json records `manifest_sha256`, the SHA-256 of the manifest bytes it parsed, and the docstring says both.

## D-169 — SIGTERM or SIGKILL of a pooled evaluation leaves its worker processes behind
- **Found:** 2026-12-12, SWE review of polyequil-power-analyse (WP9, P8, S4); existing behaviour, newly reachable through `polyequil-power-analyse --jobs`
- **Status:** fixed
- **Where:** src/polyequil/execution.py (`_execute_pooled`); reachable through `polyequil-power-analyse --jobs J` and `polyequil-artifacts-analyse --jobs J`
- **Symptom:** after `kill -TERM` (exit 143) or `kill -KILL` (exit 137) of a `--jobs 4` run, the 4 workers and the multiprocessing resource tracker stay alive, reparented to pid 1 and idle (seen 20 s and 4.5 min later). They keep the parent's stdout and stderr open, so a caller that captures output (`subprocess.run(capture_output=True)`, a pipe into `tee`) blocks until they are killed.
- **Repro:** `polyequil-power-analyse SET --jobs 4` on a production-size set; `kill -TERM <pid>` after 7 s; `pgrep -f multiprocessing` lists the workers.
- **Impact:** leaked processes and a hung caller on a cluster node; no wrong number (the output directory holds power_options.json and no power.json, and a rerun succeeds).
- **Regression test:** tests/test_execution.py::test_regression_D169_a_signalled_pooled_run_ends_its_workers (a real child runs a two-worker spawn pool and gets SIGTERM, then SIGKILL: its workers must be gone, its captured output closed within 15 s and its return code -15 / -9; the SIGTERM case was seen failing), `test_sigint_of_a_pooled_run_raises_keyboard_interrupt` (rc -2, KeyboardInterrupt), the in-process tests of `_EndWorkersOnSignal` with a stub pool (workers ended and the previous handler called; a default action re-raised; an ignored signal left ignored; nothing installed off the main thread; handlers restored), and the slow property test `test_no_worker_outlives_a_signalled_parent` over SIGTERM, SIGINT and SIGKILL with spawn and forkserver (SIGTERM with spawn and SIGKILL with forkserver pinned by `@example`)
- **Fix:** in execution.py. (1) While a pool exists in the main thread, `_EndWorkersOnSignal` handles SIGTERM and SIGINT: it terminates the pool's workers, then hands the signal on as before (the previous handler is called, so SIGINT still raises KeyboardInterrupt; the default disposition is restored and the signal re-raised, so SIGTERM still ends the process with 143; an ignored signal is left ignored). The previous handlers are restored when the pool closes. It reads the executor's private `_processes` (no public way to stop running workers before Python 3.14). (2) The worker initializer starts a daemon thread that waits on `multiprocessing.parent_process()`'s sentinel and calls `os._exit(1)` when the parent dies, which also covers SIGKILL (no handler can run). The parent id cannot be used: under forkserver a worker's parent is the fork server, which lives as long as any worker does (seen: forkserver workers survived a SIGKILL with a ppid check). Not covered: signals set up from a thread other than the main one (Python allows handlers only there), and a worker stuck in native code holding the GIL, which exits when that call returns. The resource tracker exits by itself once the parent and workers are gone.

## D-170 — the model's sigma_d is a continuous-window integral, not the sum over the frames the test averages
- **Found:** 2026-12-12, science review of polyequil-power-analyse (WP9, P8, B1); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/analysis.py (`_model`, `diagnostic_power`); src/polyequil/power_analysis/estimate.py (new `frame_window_variance`, `frame_paired_sd`, `ou_time`, `required_window(..., spacing=)`)
- **Symptom:** sigma_d was `paired_window_sd(sd, tau_int, t0, t1)`, the continuous average of an OU variable of time tau_int over [t0, t1]. The WP8 paired test averages the production's frames (every 1 tau to 100 tau, then every 10 tau), which for tau of order the spacing are nearly independent: the reviewer's Monte Carlo of OU branch pairs on that grid gave MC / model = 3.14 and 3.17 for tau = 0.5 in [100, 1000] and [1000, 3000] (2.2 at tau = 1, 1.6 at tau = 2, 1.1 at tau = 5). tau_int, a sum over sampled lags, was also used as the exponential time without conversion, and the required window was continuous.
- **Repro:** `ar1_ensemble(0.8, 2000, 16, seed=3)` at spacing 0.5, window [100, 1000]: the model sigma_d was 1.5x smaller than the frame sum.
- **Impact:** the detectable effect and the replicas needed were too optimistic, by up to ~3x in sigma_d (~10x in replicas) for fast diagnostics in the late windows.
- **Regression test:** `test_regression_D170_the_model_sums_over_the_frames_of_the_production` and the property test `test_the_model_sigma_d_is_the_frame_sum_of_every_window` (pinned by `@example(phi=0.8, seed=3)`), tests/test_power_analysis_analysis.py; in tests/test_power_analysis_estimate.py the double-loop, Monte Carlo (the reviewer's grid, within 4 s.e.), continuous-limit and independent-frame references and the properties of the frame sums, `ou_time` and the grid `required_window` (pinned by `@example`)
- **Fix:** sigma_d = `frame_paired_sd(sd, ou_time(tau_int, spacing), frames)` over the frames of `production_grid()` in each window (the thermo rows for the pressure), summed in O(n) without cancellation; the required window is the fewest frames at the production's final spacing; power.json records the grid (`production_grid`) and the frames per window. On the reviewer's grid the frame sum matches the Monte Carlo to within 2 % (its s.e. ~1.1 %) for tau = 0.5 to 25.

## D-171 — power.json calls the model's power an upper bound, which it is not
- **Found:** 2026-12-12, science review of polyequil-power-analyse (WP9, P8, S1); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/analysis.py (`POWER_BOUND`, now `MODEL_ACCURACY`); src/polyequil/conventions.py (`WINDOW_VARIANCE`); src/polyequil/power_analysis/estimate.py (docstrings)
- **Symptom:** every diagnostic carried `power_bound: "upper: ... sigma_d is a lower bound for an observable with several modes in a window shorter than tau_int"`, and `WINDOW_VARIANCE` said the same. For a sum of two OU modes the single-tau sigma_d falls on either side of the true one: equal modes of 1 and 20 tau in [1, 10] give a model 1.3x too large, equal modes of 10 and 1000 tau one 3.6x too small.
- **Repro:** `frame_paired_sd(1, tau_int, t) / two_mode_paired_sd((0.5, 0.5), (1, 20), t)` > 1.2 for t in [1, 10] (every 0.01).
- **Impact:** the report claimed a guaranteed direction that does not hold, so a reader could take a model power as a safe upper bound.
- **Regression test:** `test_regression_D171_the_model_is_approximate_not_a_bound` and the property test `test_the_model_is_close_long_after_the_branch_in_a_long_window` (pinned by `@example(0.5, 1.0, 20.0)`), tests/test_power_analysis_analysis.py
- **Fix:** `model_accuracy` says "approximate", with the direction by regime (too small when a fast mode decorrelates in a window much shorter than tau_int, too large in a window comparable with tau_int, close long after the branch in a long window); `WINDOW_VARIANCE` and the estimate docstrings say the same.

## D-172 — a detection.json of other options or another set is accepted
- **Found:** 2026-12-12, science review of polyequil-power-analyse (WP9, P8, S2); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/analysis.py (`_measured`, new `_check_detection`)
- **Symptom:** only N (through the long separation) was compared. A detection.json of another model or temperature, or scored with another k_fit, segment_bonds or axis, was accepted and its sigma_d preferred to the model (a different axis silently dropped `axial_order`).
- **Repro:** `analyse(SET, detection=..., k_fit=3.0)` with a detection.json scored at k_fit = 2: accepted.
- **Impact:** the measured sigma_d of other diagnostics reported as this set's, and preferred.
- **Regression test:** `test_regression_D172_a_detection_file_of_another_analysis_is_refused` (k_fit, segment_bonds, axis, model, temperature) and the property test `test_a_detection_file_is_used_only_with_its_own_options` (pinned by `@example(key="k_fit", shift=1)`), tests/test_power_analysis_analysis.py
- **Fix:** model, temperature, N, segment_bonds and axis must match the manifest and options, and k_fit too when this analysis fits S0; a mismatch is a `ValidationError` naming both values.

## D-173 — the centred S_Q(0) table leaves out its finite-M factor
- **Found:** 2026-12-12, science review of polyequil-power-analyse (WP9, P8, S3); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/analysis.py (`diagnostic_power`, `_effects`, `_measured`)
- **Symptom:** WP8 multiplies the centred S_Q(0)'s paired standard error by sqrt((M - 1) / (M - 2)) because the contributions share <q> (`conventions.S_Q_CENTRED_PAIRED`). The table used one sigma_d at every M (1.41x too small at M = 3, 1.03x at M = 16), gave a value at M = 2 where WP8 does not score, and the measured sigma_d carried the factor of the detection's M into every other M.
- **Repro:** `diagnostic_power(x, spacing=0.5, replicas=(3, 4, 16))` of the centred S_Q(0): `detectable_effect["3"]` was `detectable_effect(sigma_d, 3)`.
- **Impact:** a too optimistic detectable effect and too few replicas for the centred S_Q(0) at small M.
- **Regression test:** `test_regression_D173_the_centred_s_q0_carries_its_finite_m_factor`, `test_a_centred_table_below_three_replicas_is_null`, the property test `test_centred_replicas_needed_detect_with_the_factor` (pinned by `@example(4, 0.5)`), and the measured check in `test_a_detection_file_gives_the_measured_sigma_d`, tests/test_power_analysis_analysis.py
- **Fix:** `diagnostic_power(..., centred=True)` applies the factor at each table M (null below M = 3) in the detectable effect, the replicas needed and the required window; the measured sigma_d is first divided by the factor at the detection's M (`conventions.POWER_ANALYSIS_MEASURED`).

## D-174 — absurd manifest sizes run out of memory, and logs are not tied to their replicas
- **Found:** 2026-12-12, SWE review of polyequil-power-analyse (WP9, P8, N1, N2); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/analysis.py (`_ensemble`, `_pressure`, `_read_manifest`)
- **Symptom:** `np.arange(frames["count"])` and `floor(last / thermo_every) + 1` rows were built from the manifest before any comparison with the files: `count = 1e13` or `thermo_every = 1e-12` ended in MemoryError or the process killed. The logs were matched to the trajectories by position only, so reversed or repeated logs were read as other replicas' pressures.
- **Repro:** `m["options"]["thermo_every"] = 1e-12` in power_analysis.json, then `analyse(SET)`: `_ArrayMemoryError: Unable to allocate 582. TiB`.
- **Impact:** a corrupted manifest crashed the process instead of being refused; a misordered one paired the pressure with the wrong replica.
- **Regression test:** `test_regression_D174_absurd_sizes_and_misplaced_logs_are_refused` (count, thermo_every, reversed, repeated) and the property test `test_any_frame_count_but_the_files_is_refused` (pinned by `@example(count=10**13)`), tests/test_power_analysis_analysis.py
- **Fix:** each file's frame count and each log's row count are compared with the manifest before a grid of that size is built; each log must be in its trajectory's run directory.
## D-175 — the module docstring of polyequil.artifact_response.driver breaks the Sphinx build
- **Found:** 2026-12-12, while adding the `polyequil-artifacts` driver to the API reference (WP11, docs sync); present since the command was added (WP8, #41)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/driver.py:117 (module docstring, `Usage:` block)
- **Symptom:** two usage lines continued on a deeper-indented second line are invalid reStructuredText: with the module in `docs/api.md`, `sphinx-build -W` stops with "Unexpected indentation" (line 119 of the docstring), so the module was left out of the API reference and the command's user's guide (its `--help` text) was missing from the docs site.
- **Repro:** add `.. automodule:: polyequil.artifact_response.driver` to docs/api.md on main e7036b6 and run `uv run --group docs sphinx-build -W --keep-going docs <out>`: "ERROR: Unexpected indentation", then two warnings.
- **Impact:** documentation only; no run or number affected.
- **Regression test:** `test_regression_D175_artifacts_usage_is_one_command_per_line` and its generalization over every module of the API reference, `test_documented_usage_blocks_hold_one_command_per_line`, tests/test_docstrings.py; the CI docs job builds the docstring.
- **Fix:** one command per usage line (the two long examples take a glob over the sets, as `polyequil-kappa-t`'s do; `--jobs 8 --delete-dump` is its own example); the module and the package are in `docs/api.md`.

## D-176 — the docstrings of polyequil.melts.cell are not valid reStructuredText
- **Found:** 2026-12-12, while checking that every public module is in the API reference (WP11, docs sync)
- **Status:** fixed
- **Where:** src/polyequil/melts/cell/build_melt.py, prepack.py, affine.py, make_protocol.py (module docstrings, which are the `--help` texts, and the docstrings of `kuhn_length`, `bare_kuhn_ratio`, `random_walks`, `sample_bond_cosines`, `shell_structure_factor`, `stretch_factors`, `isotropic_bond_order`)
- **Symptom:** with the package `polyequil.melts.cell` and its four modules in `docs/api.md`, `sphinx-build -W --keep-going` reports 36 errors and warnings: absolute values written `|q|`, `|n|^2`, `|kappa|`, `|stretch|` are read as undefined substitutions; continued lines indented deeper than their paragraph give "Unexpected indentation"; `msid_matching_` is read as a link target. The modules are therefore not in the API reference, although the README runs `python -m polyequil.melts.cell.build_melt --dry-run`.
- **Repro:** add `.. automodule:: polyequil.melts.cell.build_melt` (and `.prepack`, `.affine`, `.make_protocol`) to docs/api.md on main e7036b6 and run `uv run --group docs sphinx-build -W --keep-going docs <out>`.
- **Impact:** documentation only: the preparation steps' functions and guides are missing from the docs site; their `--help` is unaffected.
- **Regression test:** tests/test_docstrings.py::test_regression_D176_melts_cell_modules_are_in_the_api_reference and the property test `test_melts_cell_docstrings_hold_no_bare_absolute_value` over every module and public function docstring of polyequil.melts.cell (the repros `bare_kuhn_ratio` and `prepack` pinned by `@example`; it finds bare absolute values in 8 docstrings of the old modules). The full check is `sphinx-build -W` in the docs CI job (Sphinx is not in the dev group), clean with the modules in docs/api.md. The NOT_RST_YET exclusion of the D-175 usage test is gone.
- **Fix:** absolute values are inline literals (``|q|``, ``|n|^2``, ``|kappa|``, ``|stretch|``, ...); bullet lists and indented blocks get the blank lines around them that reStructuredText needs; the formula blocks of `kuhn_length` and the affine module, and the Usage blocks of build_melt and make_protocol, are literal blocks (`::`, the `Usage::` form of the study and power-analysis drivers), which keeps their backslash continuations; `"msid_matching_..."` reads `"msid_matching_<...>"` (no link target). The package and its four modules are in docs/api.md after `polyequil.melts.runset`. The --help texts change only by these markers and blank lines.

## D-177 — the module docstring of polyequil.orientational_susceptibility.driver breaks the Sphinx build
- **Found:** 2026-12-12, in the standards review of the docs sync (WP11, P9): the D-175 defect again; present since the example was added to the docstring
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/driver.py:114 (module docstring, `Usage:` block)
- **Symptom:** the usage line `polyequil-chi kg_runs/grest_N50_k1.5_fjc_stepwise_T0.6_P0 --temperature 0.8` was continued by `--discard 30000` on a deeper-indented line, which reStructuredText refuses: with the module in `docs/api.md`, `sphinx-build -W` stops with "Unexpected indentation" (docstring line 117). The D-175 tests did not see it because they read only the modules `docs/api.md` lists, and this one is not listed.
- **Repro:** add `.. automodule:: polyequil.orientational_susceptibility.driver` to docs/api.md on main e7036b6 and run `uv run --group docs sphinx-build -W --keep-going docs <out>`.
- **Impact:** documentation only: `polyequil-chi`'s guide cannot be in the API reference; no run or number affected.
- **Regression test:** `test_regression_D177_chi_usage_is_one_command_per_line` and `test_usage_blocks_hold_one_command_per_line`, now over every public module with a `Usage:` block (melts.cell excluded by name until D-176 is fixed), tests/test_docstrings.py
- **Fix:** the example is one line, `polyequil-chi kg_runs/grest_N50_*_T0.6_P0 --temperature 0.8 --discard 30000`, the same line as open PR #39 (which logs this fix as its D-095), so #39 merges without a conflict in the driver and its automodule entries build.

## D-185 — unbalanced quotes in the LAMMPS flags or launcher end plan in a traceback
- **Found:** 2026-12-12, standards review of polyequil-study (WP10, P4, S1); never released
- **Status:** fixed
- **Where:** src/polyequil/study/matrix.py:172 (`Lammps.command` split `flags` and `launcher` with `shlex.split`, unchecked)
- **Symptom:** `flags = "-sf 'opt"` or `launcher = "srun '"` raised a bare `ValueError: No closing quotation` from `study_from_table`, which `main` does not turn into a usage error.
- **Repro:** the example study with `flags = "-sf 'opt"`, then `polyequil-study plan`.
- **Impact:** a traceback instead of a message naming the key; nothing submitted.
- **Regression test:** `test_regression_D185_unbalanced_quotes_in_lammps_strings_are_refused` and the property test `test_any_lammps_string_is_used_or_refused_naming_its_key` (pinned by `@example(text="-sf 'opt")`), tests/test_study_matrix.py
- **Fix:** `Lammps.__post_init__` splits both and raises `ValidationError` naming `lammps.flags` or `lammps.launcher`.

## D-186 — the study's types and functions accept bad input or raise bare KeyErrors
- **Found:** 2026-12-12, standards review of polyequil-study (WP10, P4, S5); never released
- **Status:** fixed
- **Where:** src/polyequil/study/matrix.py:172 (`Lammps`), :215 (`Resources`), :518 (`output_file`); src/polyequil/study/slurm.py:165 (`submission_script`)
- **Symptom:** `Resources("25 hours", 0, 0, 0, "")` was accepted (`cores == 0`) and rendered as `#SBATCH --time=25 hours`; `Lammps("", ...)` was accepted; `output_file` of an unknown stage and `submission_script` of a job whose parent is not before it raised `KeyError`.
- **Repro:** `slurm.submission_script(jobs[1:], out)` of the default study: `KeyError: 'N50_k0.0_fjc-melt'`.
- **Impact:** only for callers of the Python API (the command builds these through `study_from_table`); a wrong script or a traceback, no wrong number.
- **Regression test:** `test_regression_D186_the_studys_types_and_functions_refuse_bad_input` (tests/test_study_matrix.py) and `test_regression_D186_submit_sh_refuses_a_parent_outside_the_jobs` (tests/test_study_slurm.py); the property tests `test_resources_are_valid_or_refused` (pinned by `@example(time="25 hours", counts=(0, 0, 0))`) and `test_submit_sh_is_written_iff_every_parent_comes_first` (pinned by `@example(order=[1, 0, 2, 3, 4, 5])`)
- **Fix:** `Lammps` and `Resources` check their values in `__post_init__`; `output_file` and `submission_script` raise `ValidationError` naming the stage or the parent.

## D-187 — a misspelt key of a preparation table is ignored
- **Found:** 2026-12-12, standards review of polyequil-study (WP10, P4, N2); never released
- **Status:** fixed
- **Where:** src/polyequil/study/matrix.py:789 (`_preparation`; the tables were read with `_get` only)
- **Symptom:** a key beside `options`, such as `protocol = "auhl2003"` written as if it were a melt option, was accepted and ignored (every other table of the study file refuses unknown keys).
- **Repro:** the default study table with `preparation.crude.x = 1`: accepted.
- **Impact:** a run set prepared without what that key was meant to say, unnoticed.
- **Regression test:** `test_regression_D187_an_unknown_key_of_a_preparation_is_refused` and the property test `test_a_preparation_takes_only_its_options` (pinned by `@example(key="x")`), tests/test_study_matrix.py
- **Fix:** a preparation table may hold only `options`; any other key is refused, named.

## D-200 — `small_k_limit` and `fit_small_k` refuse a NumPy integer or float32 `k_fit`
- **Found:** 2026-12-12, while planning the S0 sensitivity to k_fit (WP5, P10)
- **Status:** fixed
- **Where:** src/polyequil/observables/extrapolation.py:222 (`_fit_mask`, the `isinstance(k_fit, (int, float))` test), and `small_k_limit`, which passed `k_fit` on to the observable as `k_max` unchanged
- **Symptom:** a valid `k_fit` of a NumPy integer or float32 type was refused with a message saying it is not positive and finite; `np.float64` passed only because it subclasses `float`.
- **Repro:** `small_k_limit(chain_frame(0, box_length=20.0), frame_observable=structure_factor, k_fit=np.int64(2))` → `ValidationError: k_fit must be positive and finite, got np.int64(2)`; the same for `np.float32(1.5)`.
- **Impact:** refused, never a wrong number; any caller taking k_fit from an integer or float32 array (a scan over `np.arange(...)`). heteromorph: not ported code, no counterpart.
- **Regression test:** tests/test_extrapolation.py::test_regression_D200_numpy_scalar_k_fit_is_accepted and the property test `test_k_fit_of_any_real_scalar_type_gives_the_float_result` (pinned by `@example(np.int64, 2)`)
- **Fix:** `_fit_mask` accepts `np.integer` and `np.floating` and refuses `np.bool_` as well as `bool`; `small_k_limit` passes `float(k_fit)` to the observable, so `reciprocal_shells` (D-201) sees a float.

## D-201 — `reciprocal_shells` refuses a NumPy integer `k_max` and accepts `True`
- **Found:** 2026-12-12, while fixing D-200 (WP5, P10): the regression test through `structure_factor` still failed after `_fit_mask` was fixed
- **Status:** fixed
- **Where:** src/polyequil/reciprocal.py:139 (`reciprocal_shells`, the `isinstance(k_max, (int, float))` test)
- **Symptom:** `k_max = np.int64(1)` (or `np.float32`) was refused with "k_max must be positive and finite"; `k_max = True` was accepted as 1 (bool subclasses int), against the package rule that a bool is not a number.
- **Repro:** `reciprocal_shells(chain_frame(0, box_length=20.0).box, np.int64(1), include_zero=False)` → `ValidationError: k_max must be positive and finite, got np.int64(1)`; with `True` it returns the 9 shells up to k = 1.
- **Impact:** refused, never a wrong number, for NumPy scalars; every observable on shells (`structure_factor`, `orientational_structure_factor`) and callers taking k_max from an array. `True` gave the k_max = 1 result silently. heteromorph: not checked; the shell enumeration is a port of its `point_patterns.py` (`_validated_mode_limits`), whose source is not on this machine, so whether it has the same `isinstance(k_max, (int, float))` test is open for the maintainer.
- **Regression test:** tests/test_reciprocal.py::test_regression_D201_numpy_scalar_k_max_is_accepted_and_bool_refused and the property test `test_k_max_of_any_real_scalar_type_gives_the_float_shells` (pinned by `@example(np.int64, 2)`)
- **Fix:** accept `np.integer` and `np.floating`, refuse `bool` and `np.bool_`, and work with `float(k_max)`.

## D-202 — `reciprocal_shells` loses the axis modes of a shell when `k_max` names that shell
- **Found:** 2026-12-12, SWE review of the S0 scan (WP5, P10, S2); the root cause was already on main
- **Status:** fixed
- **Where:** src/polyequil/reciprocal.py:146 (`reciprocal_shells`: `n_max = floor(k_max L / 2 pi)` had no slack, while the mode filter at line 155 and `extrapolation._fit_mask` allow `1 + 1e-12`)
- **Symptom:** when `k_max = n 2 pi / L` rounds one ulp low, `n_max` is n - 1 along that axis, so the `(n, 0, 0)` modes are never generated, but the rest of the shell passes the filter: the last shell is partial (12 of its 15 modes in the repro). `small_k_limit` then fits a partial shell, and a `small_k_scan` row at the same k_fit (evaluated at a larger k_max) does not equal it, against the scan's stated contract.
- **Repro:** `chain_frame(0, box_length=36.84)`, `k_fit = 5 * (2 * np.pi / 36.84)`: `small_k_limit(..., frame_observable=structure_factor, k_fit=k_fit)` gives `[13.5206, -1.6626]`; `small_k_scan(..., k_fits=[k_fit, 1.3 * k_fit])` row 0 gives `[13.5686, -1.8165]` (the full shell). 37 of 385 natural spellings of `n 2 pi / L` (7 box lengths, n = 1..11) lost modes.
- **Impact:** every shell observable (`structure_factor`, `orientational_structure_factor`) and `small_k_limit` at a `k_max` written as a multiple of 2 pi / L: the last shell averaged over part of its modes, a slightly wrong number with no error. heteromorph: not checked; its source (`point_patterns.py`, `_validated_mode_limits`) is not on this machine, so whether it has the same floor is open.
- **Regression test:** tests/test_reciprocal.py::test_regression_D202_k_max_on_an_axis_shell_keeps_the_whole_shell and tests/test_extrapolation.py::test_regression_D202_scan_row_on_a_shell_is_the_single_fit; the property test `test_a_k_max_spelled_as_an_axis_shell_keeps_every_mode_of_it` (pinned by `@example(36.84, 5, "n * (2 pi / L)")`)
- **Fix:** one slack, `reciprocal.K_MAX_RELATIVE_SLACK = 1e-12`, applied to `n_max` and to the filter alike; `extrapolation.K_FIT_RELATIVE_SLACK` is that constant.

## D-203 — `rouse_end_to_end_autocorrelation` overflows on a narrow NumPy integer `n_beads`
- **Found:** 2026-12-12, SWE review of the relaxation times (WP5, P10, S1); never released
- **Status:** fixed
- **Where:** src/polyequil/observables/relaxation.py (`rouse_end_to_end_autocorrelation`: `n_beads` accepted as `np.integer` and then used in `n_beads * (n_beads - 1)` and `2 * n_beads`, which keep the scalar's width)
- **Symptom:** `np.int16(200)`, `np.int32(50000)` and `np.uint8(20)` raised `AssertionError: weights`; under `python -O` (assert stripped) `np.int8(100)` gave a wrong curve, `[1, 0.50842]` at lags `[0, 0.5]` instead of `[1, 0.49753]`.
- **Repro:** `rouse_end_to_end_autocorrelation([0.0, 0.5], tau_rouse=1.0, n_beads=np.int16(200))` → `AssertionError: weights`.
- **Impact:** a chain length read from an int32 topology array or an HDF5 attribute: a crash, or a silently wrong reference curve under `-O`. Not ported code; no heteromorph counterpart.
- **Regression test:** tests/test_relaxation.py::test_regression_D203_narrow_numpy_n_beads_gives_the_int_result and the property test `test_rouse_curve_of_any_integer_type_is_the_int_result` (pinned by `@example(np.int8, 100)`)
- **Fix:** `n_beads = int(n_beads)` after the type check.

## D-204 — the Rouse scaling check rejects an exact Rouse chain when the times are tau_ee
- **Found:** 2026-12-12, science review of the relaxation times (WP5, P10, S1); never released
- **Status:** fixed
- **Where:** src/polyequil/observables/relaxation.py (`relaxation_time_scaling`, whose only reference was `conventions.ROUSE_TIME_EXPONENT` = 2) and `conventions.RELAXATION_TIME_SCALING`
- **Symptom:** tau_ee / tau_R of the exact discrete Rouse chain falls with N (0.8373 at N = 20, 0.8097 at N = 50), so tau_ee scales as N^1.9615 between N = 20 and 50 (1.9824 between 50 and 100), not N^2. With 1 % errors, z against 2 was -2.49 for N = 20 and 50 (-3.36 for 20 and 100): a perfect Rouse melt read as non-Rouse. tau* is safe (2.002).
- **Repro:** the exact Rouse tau_ee at N = 20 and 50 with 1 % errors: `relaxation_time_scaling([20, 50], times).z` = -2.49.
- **Impact:** the Rouse check on tau_ee at the study's chain lengths (the N = 20 and N = 50 sets), a false rejection near the DETECTION_Z threshold. Not ported code; no heteromorph counterpart.
- **Regression test:** tests/test_relaxation.py::test_regression_D204_exact_rouse_tau_ee_is_not_rejected and the property test `test_exact_rouse_tau_ee_matches_its_finite_n_reference` (pinned by `@example([20, 50])`)
- **Fix:** `expected="rouse_ee"` (`relaxation.ROUSE_END_TO_END`) compares with the same weighted fit of the exact discrete Rouse tau_ee at the given N (`conventions.ROUSE_END_TO_END_EXPONENT`); 2 stays the default, the reference for tau*. The convention and docstring say which reference goes with which time, and that a real melt deviates below the entanglement length too when the friction depends on N.

## D-205 — extreme inputs to the scaling fit and the Rouse curve raise AssertionError or OverflowError
- **Found:** 2026-12-12, SWE review of the relaxation times (WP5, P10, N1 and N4); never released
- **Status:** fixed
- **Where:** src/polyequil/observables/relaxation.py (`relaxation_time_scaling`: weights `(tau / se)^2` and the `assert spread > 0`; `_checked_lengths`; `rouse_end_to_end_autocorrelation`: `math.isfinite(tau_rouse)`)
- **Symptom:** errors of 1e-200 or 1e200 (weights over- or underflow), or lengths `10**15` and `10**15 + 1` (equal in ln N), ended in `AssertionError: distinct chain lengths` (and NumPy overflow warnings); lengths `[10, 2**70]` and `tau_rouse=10**400` raised `OverflowError`. Under `python -O` the assertion is gone and the fit returned NaN.
- **Repro:** `relaxation_time_scaling([10, 20], Estimate([1.0, 4.0], 1e-200))` → `AssertionError: distinct chain lengths`; `rouse_end_to_end_autocorrelation([1.0], tau_rouse=10**400, n_beads=8)` → `OverflowError`.
- **Impact:** unrealistic inputs only; a bare exception (or NaN under -O) instead of a `ValidationError` naming the value. Not ported code; no heteromorph counterpart.
- **Regression test:** tests/test_relaxation.py::test_regression_D205_extreme_inputs_raise_validation_errors and the property test `test_scaling_gives_a_finite_result_or_a_validation_error` (pinned by `@example(-200, 20)`)
- **Fix:** the fit runs under `np.errstate` and refuses a spread, slope or chi2 that is not finite and positive with a `ValidationError` naming the weights; lengths that do not fit int64 and a `tau_rouse` beyond the float range are refused by name; t / tau_R overflowing to inf gives C_ee = 0 without a warning.

## D-206 — `crossing_time` reads a masked array as plain data and raises a bare ValueError on ragged curves
- **Found:** 2026-12-12, SWE review of the relaxation times (WP5, P10, N2 and N3); never released
- **Status:** fixed
- **Where:** src/polyequil/observables/relaxation.py (`_real_array`, called for lags, curves and level, and the error messages of `_checked_curves`)
- **Symptom:** a `np.ma.MaskedArray` was accepted and its masked values were used as data; ragged `curves` (`[[0, 10], [1]]`) raised NumPy's `ValueError`, not `ValidationError`. The messages printed whole arrays (50 kB for 50 replicas of 200 lags).
- **Repro:** `crossing_time([0, 1], np.ma.masked_array([[0, 10]], mask=[[False, True]]), 5.0, direction="rising")` returned a crossing at the masked point; `crossing_time([0, 1], [[0, 10], [1]], 5.0, direction="rising")` → `ValueError: setting an array element with a sequence`.
- **Impact:** a curve with masked (invalid) lags crossed at a point the caller had excluded, with no warning. Not ported code; no heteromorph counterpart.
- **Regression test:** tests/test_relaxation.py::test_regression_D206_ragged_and_masked_curves_are_refused and the property test `test_a_masked_input_is_refused` (pinned by an `@example` of the H1 curves)
- **Fix:** masked arrays and ragged inputs are refused by name; the messages give the count and the first offending index and value instead of the whole array.

## D-207 — `rouse_end_to_end_autocorrelation` is not exactly 1 at zero lag and can exceed 1
- **Found:** 2026-12-12, CI of PR #52 (ubuntu py3.11 and py3.12); never released
- **Status:** fixed
- **Where:** src/polyequil/observables/relaxation.py (`rouse_end_to_end_autocorrelation`)
- **Symptom:** the curve is a matrix product of the decays with the mode weights divided by their sum, and the two sums round differently. So C_ee(0) came out as 1 − 3e-16 for 130 of the chain lengths 2–200, and as 1 + 2e-16 at a lag of 1e-67 (N = 132). On some BLAS builds equal lags in one call gave different values (1.0 and 0.9999999999999997).
- **Repro:** `rouse_end_to_end_autocorrelation([0.0, 0.0, 0.0], tau_rouse=1.0, n_beads=69)` → three values of 0.9999999999999997 on macOS; on ubuntu CI one of them was exactly 1.0.
- **Impact:** round-off only (3e-16). But a reference curve whose C_ee(0) is not 1 and that is not monotone in its last bit breaks exact comparisons. The property test `test_rouse_curve_is_a_decreasing_fraction` had no slack between equal lags and failed on CI. Not ported code; no heteromorph counterpart.
- **Regression test:** tests/test_relaxation.py::test_regression_D207_rouse_curve_is_exactly_one_at_zero_lag, with the property test `test_rouse_curve_is_a_decreasing_fraction` pinned by `@example(69, 0.0, 0.0)` and `@example(132, 1.086972351315089e-67, 0.0)`.
- **Fix:** a zero lag returns exactly 1 and the curve is capped at 1. The property test now allows a relative 1e-12 between consecutive lags, the same slack it already allowed at t = 0, because a sum of decaying exponentials rounded in its last bit need not be monotone at that level.

## D-210 — Grest's pair_energy and pair_force return NaN for beads closer than about 1e-51 sigma
- **Found:** 2026-12-12, while building the virial check of the dilute WCA fluid (WP7, test T9), which evaluates the WCA energy through `pair_energy`
- **Status:** fixed
- **Where:** src/polyequil/melts/models/grest/model.py (`pair_energy`, `pair_force`)
- **Symptom:** the docstrings accept any positive, finite distance, but `4 (r^-12 - r^-6)` overflows both powers below about 1e-51 sigma and returns `inf - inf = NaN` (and `24 (2 r^-13 - r^-7)` likewise below about 1e-44), with overflow warnings from about 1e-26 sigma on. The limit is `+inf`.
- **Repro:** `pair_energy(1e-60)` and `pair_force(1e-60)` return `nan` with a RuntimeWarning (expected `inf`).
- **Impact:** none on the simulations (LAMMPS evaluates the pair style itself, and no table is made from these functions); a silent NaN for a caller that integrates the energy down to r = 0, such as a Mayer function, which must give exactly -1 there.
- **Regression test:** `test_regression_D210_tiny_distances_give_infinite_repulsion_not_nan` and the property test `test_the_repulsion_grows_without_nan_as_beads_approach` (pinned by `@example(1e-60, 2.5)` and `@example(1e-30, 2.5)`), tests/test_melts_grest.py
- **Fix:** both are written in `r^-6` alone, `4 r^-6 (r^-6 - 1)` and `24 r^-6 (2 r^-6 - 1) / r`, with overflow to `+inf` expected, so the result is `+inf` and never NaN.

## D-211 — the API reference has no entry for the kappa_T and chi packages
- **Found:** 2026-12-12, while adding the virial check of the dilute WCA fluid to `docs/api.md` (WP7, test T9)
- **Status:** fixed (by #39, open when this was logged and merged since)
- **Where:** docs/api.md
- **Symptom:** `docs/design.md` §5 lists `kappa_T_from_response` and `chi_from_response` as implemented public functions, but `docs/api.md` had no `automodule` for `polyequil.isothermal_compressibility` or `polyequil.orientational_susceptibility`, so neither package, its estimators nor its commands appeared in the Sphinx site.
- **Repro:** `grep -n "isothermal_compressibility\|orientational_susceptibility" docs/api.md` on origin/main at e0a95c1: no match.
- **Impact:** documentation only; the two response measurements behind the two indices were invisible in the API reference.
- **Regression test:** (none; the Sphinx build cannot tell a missing page. A test that every public module has an `automodule` would; it belongs with the API page.)
- **Fix:** #39 adds the section "Response measurements" with both packages, their estimators and drivers; WP7 adds `polyequil.isothermal_compressibility.virial` to it.

## D-212 — the WCA of make_protocol, and the Hsu-Kremer pair built on it, return NaN or raise as beads meet
- **Found:** 2026-12-12, software-engineering review of the virial check of the dilute WCA fluid (WP7, test T9): the sibling copies of the formula D-210 fixed in Grest's model; never released in a form that a run reaches
- **Status:** fixed
- **Where:** src/polyequil/melts/cell/make_protocol.py (`wca`, `dwca`); through them src/polyequil/melts/models/hsu_kremer/potentials.py (`pair_energy`, `pair_force`)
- **Symptom:** the Hsu-Kremer docstrings accept any positive, finite distance, but `4 (1 / r^12 - 1 / r^6 + 1 / 4)` divides by an underflowed power below about 1e-26 sigma: for a float `wca` raises `ZeroDivisionError`, for an array it returns `inf - inf = NaN` with divide and invalid warnings. The limit is +inf (and -inf for the derivative).
- **Repro:** `hsu_kremer.potentials.pair_energy(1e-60)` and `pair_force(1e-60)` return `nan` with RuntimeWarnings; `make_protocol.wca(1e-60)` raises `ZeroDivisionError` (expected `inf`, `inf`, `inf`).
- **Impact:** none on the simulations (the Hsu-Kremer pair table starts at r_cut / 2 and the capped tables at 1e-4 sigma); a silent NaN, or a crash, for any other caller near r = 0.
- **Regression test:** `test_regression_D212_tiny_distances_give_infinite_repulsion_not_nan` and the property test `test_the_core_repulsion_grows_without_nan_as_beads_approach` (pinned by `@example(1e-60)` and `@example(1e-30)`), tests/test_melts_hsu_kremer.py
- **Fix:** `wca` and `dwca` are written in `r^-6` alone, as Grest's pair is since D-210, with overflow to +inf expected; values at physical distances change by at most a few ulp.

## D-213 — T9's pressure and kappa_T checks use an unpaired error and pass without the 3N - 3 term
- **Found:** 2026-12-12, science review of the virial check of the dilute WCA fluid (WP7, test T9); never released
- **Status:** fixed
- **Where:** tests/test_virial.py (`t9_numbers`, `test_T9_...`)
- **Symptom:** the reference pressure of each density was evaluated at that density's mean logged temperature, which removes the kinetic noise from the difference, but the difference was tested against the replica spread of the raw pressure, 80 % of which is that kinetic noise: the "4 standard errors" were 6 to 14 true standard errors. The same holds for kappa_T, whose reference was the quadratic fit of pressures at five noisy mean temperatures. On the 40 runs of 2026-12-12 the check passes with the 3N - 3 kinetic term left out (z from -1.1 to -2.5; paired, -2.0 to -5.1 per density and -7.9 pooled) and with B2 1 % too high.
- **Repro:** `reviews_p11a/sci_logs.py` on the builder's runs: "no 3N-3 correction" gives builder z `-1.4, -1.1, -2.1, -2.5, -1.1`, all inside 4.
- **Impact:** T9 could not see the very effect it corrects for; the "within 4 SE" in docs/design.md overstated the test.
- **Regression test:** `test_regression_D213_t9_sees_a_missing_kinetic_term_and_a_wrong_b2` (synthetic runs whose temperatures scatter as the LAMMPS runs' do: the unpaired statistic accepts both wrong references, the paired one rejects them) and the property test `test_paired_residuals_cancel_the_temperature_of_each_run` (pinned by `@example(213, 0.0011)`), tests/test_virial.py
- **Fix:** every run is compared with the reference at its own logged temperature, `P_i - P_ref(rho, T_i)`; the mean residual at each density is tested against its own replica error, and the 40 relative residuals pooled; K is tested as the slope of each replica's residuals against zero. At that precision B3 is visibly truncated (pooled z = +4.1), so the reference carries B4 = 2.968. On the 40 runs: every density within 0.8 standard errors and pooled -0.4; without the 3N - 3 term pooled -12.6, with B2 1 % high -13.7, without B4 +4.1, all rejected.

## D-214 — the virial functions accept inputs they cannot handle
- **Found:** 2026-12-12, software-engineering review of the virial check (WP7, test T9); never released
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/virial.py (`wca_virial_coefficients`, `virial_state`, `wca_potential`, `mayer_function`, `_mayer_values`)
- **Symptom:** (a) `wca_virial_coefficients` accepts any positive, finite T, but its fixed grid on [0, rc] cannot resolve the core at high T: B3 is 14 % wrong at T = 1e30 and B2 100 % wrong at 1e100, silently. (b) `virial_state(1e200, 1.0, 1.0)` raises `OverflowError`, `(1e-200, 1e-200, 0.0)` raises `ZeroDivisionError`, `(1e-320, 1.0, 0.0)` returns `kappa_t = inf`. (c) `wca_potential("1.0")` and `wca_potential(True)` are coerced, a complex distance raises `TypeError`. (d) `mayer_function` warns on overflow (an error under the test configuration) instead of returning +inf, and a non-finite Mayer value is reported as "of shape (400,), got shape (400,)".
- **Repro:** the calls above.
- **Impact:** no effect on T9 (T = 1, rho = 0.05); a wrong or unhelpful answer for any other caller.
- **Regression test:** `test_regression_D214_inputs_the_functions_cannot_handle_are_refused`, and the property tests `test_virial_state_is_finite_or_refused` (pinned by `@example(1e200, 1.0, 1.0, 0.0)`, `@example(1e-200, 1e-200, 0.0, 0.0)`, `@example(1e-320, 1.0, 0.0, 0.0)` and `@example(0.1, 1.0, 1e308, 0.0)`) and `test_wca_b2_is_exact_over_the_validated_temperatures` (pinned at both ends), tests/test_virial.py
- **Fix:** `wca_virial_coefficients` raises outside `VALIDATED_TEMPERATURES` = (1e-3, 1e6); `virial_state` computes in NumPy floats and raises unless every field is finite and positive; `wca_potential` checks for real numbers first; `mayer_function` returns +inf on overflow, documented, and the quadratures name a non-finite Mayer value as such (and pass the callable a read-only view of the nodes).

## D-215 — malformed chi.json records and inputs end in a traceback, not a refusal
- **Found:** 2026-12-12, standards/SWE review of polyequil-chi-extrapolate (WP7, P11-B, SWE1); never released
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/chain_length.py (`_read_set`, `_recorded_chi`; `_series`, `_powers`, `_check_target`)
- **Symptom:** `"options": [1, 2]` raised `TypeError` (dict union), a chi of `1` followed by 400 zeros raised `OverflowError`, a non-UTF-8 `initial.data` raised `UnicodeDecodeError`, none naming the set. In the Python API `fit_chain_length(10, ...)`, `form=["1/N"]` and `target_n=10**400` raised `TypeError` or `OverflowError`.
- **Repro:** three sets measured by polyequil-chi, one chi.json edited to `"options": [1, 2]`, then `polyequil-chi-extrapolate ... --target-n inf --out x.json`.
- **Impact:** a traceback without the set's name instead of one line; nothing wrong written.
- **Regression test:** tests/test_chi_chain_length.py::test_regression_D215_malformed_inputs_are_refused_not_raised and `test_command_refuses_malformed_input_in_one_line`; the property test `test_any_recorded_value_is_taken_or_refused` (pinned by `@example(entry={"value": 10**400, "error": 1})` and `@example(entry=[1, 2])`)
- **Fix:** recorded numbers are read through one checked reader and options must be a JSON object; `_read_set` turns `OSError` and `ValueError` into a `ValidationError` prefixed with the set; the API checks the type of the lengths, the form and the target.

## D-216 — a chi.json whose model is not its production's is accepted
- **Found:** 2026-12-12, standards/SWE review (P11-B, SWE2); never released
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/chain_length.py (`_read_set`)
- **Symptom:** the record's temperature was compared with the production's, its model was not: three Kremer-Grest sets whose chi.json say `"model": "grest"` gave exit 0 and a record with `options.model = "grest"`.
- **Repro:** as above, with `"model": "grest"` in every record.
- **Impact:** a series labelled with the wrong model.
- **Regression test:** `test_regression_D216_the_records_model_is_the_productions` and the property test `test_a_record_is_taken_only_at_its_productions_model_and_temperature` (pinned by `@example(model="grest", temperature=1.0)`)
- **Fix:** `_check_production` refuses a record whose model or temperature is not the production's.

## D-217 — --out may replace one of the chi.json records it reads
- **Found:** 2026-12-12, standards/SWE review (P11-B, SWE3); never released
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/chain_length.py (`main`)
- **Symptom:** `--out runs/N10/chi/chi.json` exited 0 and replaced that set's measurement with the extrapolation; any existing file was overwritten silently.
- **Repro:** `polyequil-chi-extrapolate runs/N10 runs/N20 runs/N40 --target-n inf --out runs/N10/chi/chi.json`.
- **Impact:** a measured chi lost.
- **Regression test:** `test_regression_D217_out_never_replaces_an_input` and the property test `test_out_is_new_or_forced_and_never_inside_a_set` (pinned by `@example(where="inside", force=True)`)
- **Fix:** an `--out` inside a set, or a directory, is refused; an existing file is refused unless `--force` is given (exit 2).

## D-218 — "checked" claimed for a fit that did not test its form; the spread came from a rejected form
- **Found:** 2026-12-12, science review (P11-B, S1, S2); never released
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/chain_length.py (`_status`, `chi_extrapolation`)
- **Symptom:** for chi = 0.3 + 0.3/sqrt(N) on N = 10, 20, 40 at 1 %, the 1/N fit is 7 errors from the truth, yet the status was `checked` with no warning (the chi2 test at 1 dof has 5 % power against that form). `form_spread` was set by the constant form in every series, though the data reject it, so it was the size of the finite-N correction whatever the truth.
- **Repro:** `chi_extrapolation([10, 20, 40], Estimate(chi, 0.01 * chi), target_n=math.inf)` with that chi.
- **Impact:** a statement of more confidence than the data give; the result itself was the 1/N fit as documented.
- **Regression test:** `test_regression_D218_a_fit_that_did_not_test_its_form_is_not_checked` and the property test `test_the_spread_and_the_status_come_from_forms_the_data_do_not_reject` (pinned by `@example` with that series)
- **Fix:** statuses `consistent: p = ...`, `form-limited: ...` (an alternative not rejected, dof > 0, that differs by more than `CHI_EXTRAPOLATION_FORM_ERRORS` errors), `unchecked` and `inconsistent`, with warnings; the spread is taken over the alternatives not rejected and records its form; the constant form's p is reported as the test of an N dependence.

## D-219 — null ktheta, a future chi.json schema and chain lengths given as text are accepted
- **Found:** 2026-12-12, standards/SWE review (P11-B, SWE4, ST6); never released
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/chain_length.py (`_read_set`, `_series`)
- **Symptom:** records with `"ktheta": null` all matched one another; `"schema": 99` was read as today's layout; `fit_chain_length(["10", "20", "40"], ...)` fitted, while `Estimate` refuses text (D-068).
- **Repro:** `fit_chain_length(["10", "20", "40"], Estimate([0.2, 0.25, 0.27], 0.01))`.
- **Impact:** a series of unknown stiffness, or read from a layout it does not know.
- **Regression test:** `test_regression_D219_null_ktheta_future_schema_and_text_lengths_are_refused` and the property test `test_chain_lengths_are_numbers_or_refused` (pinned by `@example(lengths=["10", "20", "40"])`)
- **Fix:** ktheta must be a finite number, a schema above `driver.CHI_SCHEMA` is refused, and chain lengths must be real numbers.

## D-220 — sign-flip ties other than the identity are decided by rounding
- **Found:** 2026-12-12, in review of the vector rule (P11-C, science S1, SWE S1 and S7)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/vector.py (`sign_flip_critical`)
- **Symptom:** only the identity's null value was set to the observed score. A pattern that ties with it mathematically, such as the flip of a parent whose difference vector is zero, is computed by another formula and lands a few ulp above or below; when below, it is not counted as reaching the score and the test fires. The null values also move by ulp with the chunk size, so a tie could resolve differently across BLAS builds.
- **Repro:** M = 10, B = 4, z = 3 (k = 1), one all-zero parent, the others shifted by 3: the exact rule never detects (two patterns reach T), but `max_abs_t(d)[0] > sign_flip_critical(d, alpha)` held in 153 of 300 sets.
- **Impact:** a false positive above the stated level on data with exact ties (a parent copied between branches, quantised values); continuous data unaffected (200 random sets bit for bit). No result had been produced with the rule.
- **Regression test:** tests/test_artifact_response_vector.py::test_regression_D220_a_parent_that_did_not_move_never_fires_at_k_1; property test tests/test_artifact_response_vector.py::test_sign_flip_counts_every_tie_with_the_observed_score (a zero parent pinned by `@example`); tests/test_artifact_response_vector.py::test_an_observed_score_at_rank_k_plus_1_is_not_detected (fails when the tie handling is removed)
- **Fix:** every null value within `SIGN_FLIP_TIE_RTOL` = 1e-12 (relative) of the observed score, the identity's among them, is set to it before the partition, so ties count as reaching it (the conservative side).

## D-221 — polyequil-artifacts-analyse truncates a fractional --g-r N_BINS and crashes on inf or nan
- **Found:** 2026-12-12, in review of the vector rule (P11-C, standards S4, SWE S2)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/analysis.py (`main_analyse`)
- **Symptom:** `main_analyse` passed `(a.g_r[0], int(a.g_r[1]))`, so `int()` ran before `check_analysis_options` could refuse the value: 10.7 became 10 bins silently (hard rule 5), and inf or nan raised a bare OverflowError or ValueError. `polyequil-artifacts` passed the pair unchanged and refused the same input.
- **Repro:** `polyequil-artifacts-analyse OUT --window 0.1 0.2 --k-fit 1.5 --g-r 2.5 10.7` exits 0 with `options.g_r.n_bins = 10`; `--g-r 2.5 inf` ends in a traceback.
- **Impact:** a g(r) scored on other bins than asked, recorded as such; or a traceback instead of a message. No result had been produced with the option.
- **Regression test:** tests/test_artifact_response_analysis.py::test_regression_D221_analyse_cli_refuses_a_fractional_n_bins; property test tests/test_artifact_response_analysis.py::test_analyse_cli_refuses_every_non_integral_n_bins (10.7 pinned by `@example`)
- **Fix:** pass `tuple(a.g_r)` as given, as the driver does; `_check_g_r` refuses what is not an int.

## D-222 — sign-flip memory grows with the number of bins without bound
- **Found:** 2026-12-12, in review of the vector rule (P11-C, SWE S3)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/vector.py (`_null_scores`); src/polyequil/artifact_response/analysis.py (`_check_g_r`)
- **Symptom:** the enumeration ran in chunks of 2^14 sign patterns whatever B, each chunk building about six (2^14, B) float64 temporaries, and `n_bins` had no upper bound: at M = 20 the peak was 258 MB at B = 30, 842 MB at B = 1000, and `--g-r 5 20000` asked for about 2.6 GB per temporary. The default Bonferroni rule pays it too, because sign-flip is reported beside it.
- **Repro:** `sign_flip_critical(rng.standard_normal((1, 14, 2000)), 0.05)` under `tracemalloc`: about six temporaries of 8192 x 2000 floats (131 MB each).
- **Impact:** memory use, not numbers: a large `n_bins` could exhaust a node's memory.
- **Regression test:** tests/test_artifact_response_vector.py::test_regression_D222_sign_flip_memory_is_bounded_by_elements_not_rows; property test tests/test_artifact_response_vector.py::test_sign_flip_critical_does_not_depend_on_the_chunk_size (a partial last chunk pinned by `@example`); tests/test_artifact_response_analysis.py::test_analyse_refuses_bad_g_r_options_before_any_file (n_bins above the cap)
- **Fix:** a chunk holds `SIGN_FLIP_CHUNK_ELEMENTS // B` patterns (2^21 floats, 16 MB, at least one pattern), computed in two reused buffers with `out=`; `n_bins` is refused above `G_R_MAX_BINS` = 10 000.

## D-223 — a very large z overflows the sign-flip parent count after every run
- **Found:** 2026-12-12, in review of the vector rule (P11-C, SWE N1)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/vector.py (`sign_flip_min_parents`); src/polyequil/artifact_response/analysis.py (`_check_g_r`, `paired_vector_detection`)
- **Symptom:** `sign_flip_min_parents` computed `log2(1 / alpha)`, which overflows for alpha below about 5.6e-309: `--g-r 2.5 10 --z 38` ran the whole analysis, then raised OverflowError (with detection.json already deleted). `paired_vector_detection` also lacked the "no false-positive probability" check of `detection_threshold`.
- **Repro:** `sign_flip_min_parents(1e-315)` raises OverflowError: cannot convert float infinity to integer.
- **Impact:** a traceback after a long analysis for a z no study uses; no wrong number.
- **Regression test:** tests/test_artifact_response_vector.py::test_regression_D223_a_tiny_alpha_has_a_minimum_parent_count, tests/test_artifact_response_analysis.py::test_regression_D223_a_z_too_large_for_g_r_is_refused_first; property test tests/test_artifact_response_vector.py::test_sign_flip_min_parents_is_the_least_m_reaching_alpha (1e-315, 5e-324, 2^-9 and the float below it pinned by `@example`, checked with exact fractions)
- **Fix:** `-log2(alpha)` and `ldexp` instead of `1 / alpha` and `2.0 ** m`; with g(r), `check_analysis_options` refuses a z whose per-bin level `alpha / (2 n_bins)` is below the smallest normal float before anything is read; `paired_vector_detection` refuses alpha = 0.

## D-224 — the g(r) options refuse NumPy numbers and raise TypeError for a non-number
- **Found:** 2026-12-12, in review of the vector rule (P11-C, SWE N3 and N5)
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/analysis.py (`_check_g_r`, `AnalysedSet`, `paired_vector_detection`)
- **Symptom:** `g_r=(np.float64(2.5), np.int64(10))` was refused as "n_bins must be an int", and `np.float32` r_max or z as not a number, although `pair_correlation` accepts them; `AnalysedSet(..., align_stretch="x")` raised a bare TypeError from `math.isfinite`; `g_r="ab"` was reported as a bad r_max rather than as not a pair.
- **Repro:** `check_analysis_options([(0.1, 0.2)], 1.5, 2, 3.0, g_r=(np.float64(2.5), np.int64(10)))` raises ValidationError.
- **Impact:** a valid request refused from Python, and one error outside the package's types (hard rule 5); no wrong number.
- **Regression test:** tests/test_artifact_response_analysis.py::test_regression_D224_numpy_numbers_and_non_numbers_are_validated; property test tests/test_artifact_response_analysis.py::test_g_r_options_are_judged_by_value_not_by_numeric_type (NumPy types pinned by `@example`)
- **Fix:** one `_is_real` check (Python and NumPy reals, not bools) for r_max, z and align_stretch; n_bins may be a NumPy integer; g_r must be a tuple or list of two.

## D-225 — the NPT cross-check's finite-run-bias flag can almost never fire
- **Found:** 2026-12-12, while building the NPT volume-fluctuation cross-check (WP7, P11-D); never released
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/fluctuation.py (`NPT_MAX_CORRECTION`, `kappa_T_from_volume`)
- **Symptom:** the planned rule flags a run as unresolved when the finite-run correction se^2 / s2 exceeds 0.1, se the standard error of the mean volume from 10 blocks. But se^2 = var(block means, ddof=1) / B and s2 is at least the variance of the block means, so se^2 / s2 <= 1 / (B - 1) = 0.111 whatever the correlation, and the block estimate is low as it nears that ceiling: the flag fired for 1 of 20 AR(1) series whose tau_int is a third of the run (true Var(mean) / s2 about 0.8).
- **Repro:** `kappa_T_from_volume(x, 1.0)` over `ar1_series(0.995, 600, 20, seed=12) + 100` (tests/conftest.py): with the threshold at 0.1, 19 of 20 are reported resolved.
- **Impact:** a run far too short for the volume's correlation time would have been reported as resolved, its kappa_T biased low by up to some 80 %.
- **Regression test:** `test_regression_D225_a_run_shorter_than_its_correlation_is_flagged` and the property test `test_the_correction_is_at_most_one_over_blocks_minus_one` (pinned by `@example([0.0] * 10 + [1.0] * 10, 10)`, where the bound is reached), tests/test_isothermal_compressibility_fluctuation.py
- **Fix:** the threshold is 0.05, well below the ceiling (reached at tau_int about n / 30, where some 3 % of the variance is still missing; [PILOT]), and s2, the mean and se are taken over the same samples, so the bound holds exactly. In review the flag was renamed from `resolved` to `bias_small`: it measures the bias of the variance, not the precision of kappa_T, which is now reported separately (`kappa_t_standard_error`, from block means of (V - <V>)^2): under MTK the volume oscillates, so a small correction does not mean a precise value.

## D-226 — the NPT analysis read a volume column that LAMMPS does not write
- **Found:** 2026-12-12, in the first LAMMPS validation run of the NPT cross-check (WP7, P11-D); never released
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`NPT_THERMO_COLUMNS`, `_npt_parent`); tests/test_isothermal_compressibility.py (`FAKE_LAMMPS`)
- **Symptom:** the NPT analysis read the column `vol`, the thermo keyword; LAMMPS heads it `Volume`, which `read_log` reads as `volume`. The stand-in for LAMMPS wrote a column `Vol`, so every test without LAMMPS passed, and a real run gave `npt.status = "failed"` with "no thermo column vol".
- **Repro:** `polyequil-kappa-t <small Kremer-Grest set> --ages first last --run-time 300 --npt-time 1000`: the NPT runs finish and the record says the check failed.
- **Impact:** the cross-check could never be measured on real runs (kappa_T itself was unaffected: the check never changes it).
- **Regression test:** `test_regression_D226_the_columns_read_are_the_ones_lammps_writes` (both input files; seen failing for npt.in before the fix) and the property test `test_the_driver_reads_an_npt_log_only_under_the_headers_lammps_writes` (pinned by `@example("vol")`; it reads a log through `driver._thermo`, and was seen failing with the column read set back to `vol`), tests/test_isothermal_compressibility.py; the `lammps` test `test_npt_cross_check_of_a_small_melt_agrees_with_the_response` runs it on real logs
- **Fix:** the column read is `volume`, and the stand-in writes the headers LAMMPS writes; the test compares the columns the driver reads with LAMMPS' headers of the keywords the inputs log.

## D-227 — `kappa_T_from_volume` took True as a temperature and refused NumPy integer blocks
- **Found:** 2026-12-12, in the standards review of WP7, P11-D (S6); never released
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/fluctuation.py (`kappa_T_from_volume`, `_check_arguments`)
- **Symptom:** `temperature=True` was taken as 1; `temperature="1"` raised a bare `TypeError`; `n_blocks=np.int64(10)` was refused as not an integer, and `n_blocks=True` accepted as 1.
- **Repro:** `kappa_T_from_volume(1000 + np.tile([-5.0, 5.0], 50), True)` returns a value.
- **Impact:** a wrong call gave a number or an exception of the wrong type (AGENTS.md §3 rule 5), and a block count read from NumPy was refused.
- **Regression test:** `test_regression_D227_kappa_t_from_volume_checks_its_arguments` and the property test `test_any_integer_type_of_n_blocks_is_its_value` (pinned by `@example(np.int64, 10)`), tests/test_isothermal_compressibility_fluctuation.py
- **Fix:** booleans and non-numbers raise `ValidationError` naming the argument; any `int` or `np.integer` of at least 2 is a block count.

## D-228 — a nan temperature in an NPT log lost the whole set's kappa_T.json
- **Found:** 2026-12-12, in the software review of WP7, P11-D (S1); never released
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`_npt_parent`)
- **Symptom:** the NPT run's temperature was `np.mean` of the logged values, unchecked; a nan reached the record, the strict JSON writer refused it ("a number is not finite"), and the set ended with no kappa_T.json, although the cross-check must never change a reported kappa_T.
- **Repro:** a finished NPT log whose last `Temp` is nan.
- **Impact:** a broken cross-check run removed the set's kappa_T.
- **Regression test:** `test_regression_D228_a_nan_temperature_in_an_npt_log_keeps_kappa_t` and the property test `test_a_nan_temperature_anywhere_in_an_npt_log_is_refused` (pinned by `@example(30)`), tests/test_isothermal_compressibility.py; `test_an_npt_log_that_cannot_be_read_fails_the_check_not_kappa_t[FAKE_NPT_NAN_TEMP-finite]` runs the command
- **Fix:** the temperature is averaged by `run_average`, which refuses a value that is not finite with a `ValidationError`; the record then holds `npt.status = "failed"` with the reason, and kappa_T.json is written.

## D-229 — other NPT options could only be run by redoing every response run
- **Found:** 2026-12-12, in the software review of WP7, P11-D (S3); never released
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`npt_directory`, `_plan`, `_record_options`)
- **Symptom:** the first `--npt-time` and `--npt-damping` were recorded in options.json and other values refused ("use another --out"), so an NPT run found too short could only be redone in a new folder with every response run. `--npt-time 0.2` was accepted and made four runs whose analysis then failed (3 volumes for 10 blocks).
- **Repro:** `polyequil-kappa-t SET --npt-time 2`, then `--npt-time 3`: refused.
- **Impact:** hours of response runs repeated to change a cross-check option; NPT runs wasted on a time too short to analyse.
- **Regression test:** `test_regression_D229_npt_options_may_change_without_redoing_the_response` and `test_an_npt_time_too_short_for_the_blocks_is_refused_before_any_run`, with the property test `test_npt_folders_of_other_options_are_other_folders` (pinned by `@example(2.0, 0.1)`), tests/test_isothermal_compressibility.py
- **Fix:** the NPT options are no longer in options.json; each parent's NPT run lives in `age<step>/npt_t<time>_p<damping>`, named by its options, so other values run new NPT runs beside the old ones and no response run. An `--npt-time` that keeps fewer logged rows than `NPT_BLOCKS` is a usage error before anything runs. The pressure a run was started at is written beside it (`target_pressure.txt`) and recorded as `target_pressure`, with the present response pressure as `response_pressure`.

## D-230 — two parents could call a 20 % glassy/late gap "relaxed"
- **Found:** 2026-12-12, in the science review of WP7, P11-D (1, 4); never released
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/estimate.py (`kappa_T_windows`, `_relaxation_status`, `MIN_VERDICT_PARENTS`); src/polyequil/isothermal_compressibility/fluctuation.py (`compare_with_response`)
- **Symptom:** the late window was called `relaxed` whenever the paired t tests did not reject; with M = 2 the 0.01 quantile of t with one degree of freedom is 63.7, so a 20 % glassy/late gap was called relaxed three times in four, and an NPT value 50 % off was `consistent` nine times in ten. The validation run itself (M = 2) printed "late window: relaxed".
- **Repro:** `kappa_T_windows` on two parents whose glassy modulus is 20 % above the late one, with parent scatter as in the pilot.
- **Impact:** a failure to detect was reported as a positive finding; below T_g a glass on its plateau would read as relaxed.
- **Regression test:** `test_regression_D230_few_parents_give_no_verdict` (tests/test_isothermal_compressibility.py) and `test_regression_D230_two_parents_are_inconclusive` (tests/test_isothermal_compressibility_fluctuation.py), with the property tests `test_a_status_never_claims_relaxation_and_names_its_resolution` (pinned by `@example(2, 0.2, 0)`) and `test_identical_values_are_consistent_with_t_zero` (pinned by `@example([0.05, 0.05])`)
- **Fix:** the accepting status is `no_relaxation_detected`, recorded with `detectable_relative_difference` (critical t times the paired standard error over the mean late kappa_T), and the other `relaxation_detected: ...`; below `MIN_VERDICT_PARENTS` = 4 ([PILOT]) the status is `not_tested: too few parents` and the NPT verdict `inconclusive: too few parents`. The NPT check reports its ratio with a standard error and the detectable difference.

## D-231 — overlapping glassy and late windows were tested against each other
- **Found:** 2026-12-12, in the science (2) and software (S5) reviews of WP7, P11-D; never released
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`_check_window_and_npt`, `_window_error`, `_windows_overlap`, `_glassy_record`)
- **Symptom:** `--discard 0 --glassy-window 0.5 2.5` was accepted and reported the late window as relaxed: the early window was then part of the late one, so `window_t` compared a window with itself in part.
- **Repro:** `polyequil-kappa-t SET --discard 0 --glassy-window 0.5 2.5`.
- **Impact:** a nearly vacuous test reported as a positive finding.
- **Regression test:** `test_regression_D231_windows_that_overlap_give_no_verdict` and the property test `test_the_windows_are_disjoint_or_the_status_says_they_overlap` (pinned by `@example(0.5, 2.0)`), tests/test_isothermal_compressibility.py
- **Fix:** the glassy window is [T0, T1) (`run_average(until=)` is exclusive, so the defaults [10, 50) and t >= 50 are disjoint); a window that ends after the discard gives `not_tested: the windows overlap` (its value is still reported), and a given window that starts at or after the discard is a usage error. The default window is not refused, so that a short --discard still runs; it then overlaps or is not measured.

## D-232 — `polyequil-study` left the NPT runs out of the kappa-t wall time
- **Found:** 2026-12-12, in the software review of WP7, P11-D (S4); never released
- **Status:** fixed
- **Where:** src/polyequil/study/matrix.py (`_steps`, `_npt_steps`)
- **Symptom:** a kappa-t stage with `--npt-time` was estimated from the response runs alone.
- **Repro:** a study cell with `kappa-t = ["--npt-time", "1000"]` on 10000 beads: estimate 2677.5 s, expected 2856 s.
- **Impact:** the SLURM wall time of the kappa-t job was too short by the NPT runs, which could be killed before the analysis.
- **Regression test:** `test_regression_D232_the_kappa_t_estimate_counts_the_npt_runs` and the property test `test_the_kappa_t_estimate_is_its_response_and_npt_step_counts` (pinned by `@example(npt_time=1000.0, damping=None, discard=50.0)`), tests/test_study_matrix.py
- **Fix:** `_steps` adds (max(discard, NPT_DISCARD_DAMPINGS x damping) + npt_time) / dt per parent when `--npt-time` is given, as the driver's plan does.

## D-233 — msd and end_to_end_autocorrelation match a lag to the pairs of another lag when pair time differences are closer than the tolerance
- **Found:** 2026-12-12, by Hypothesis on main (`test_lags_match_exactly_the_pairs_of_frames_that_far_apart`), reported to WP4 open defects, E1
- **Status:** fixed
- **Where:** src/polyequil/observables/dynamics.py (`_checked_times`: the D-156 guard; `_checked_window_and_pairs`); src/polyequil/conventions.py (`LAG_SAME_FRACTION`)
- **Symptom:** the D-156 guard refused a grid only when the tolerance (1e-9 of the largest |t|) reached half the smallest *frame* spacing. On a non-uniform grid the time differences of pairs of frames can be much closer than any spacing: frames 0, 5 and 11 dt apart have pair differences 5, 6 and 11 dt, 1 dt apart, while the spacings are 5 and 6 dt. Near |t| = 1e7 the tolerance is of order dt, so a lag's window of +- tolerance also took a pair of the neighbouring lag.
- **Repro:** frames at start + (0, 5, 11) dt, lags (0, 5, 6, 11) dt: with start = 9999999, dt = 0.01, `msd(...).auxiliary["origin_counts"]` is [3, 2, 1, 1] (expected [3, 1, 1, 1]: the 6 dt pair was also counted at 5 dt); with start = 5e6, dt = 0.005, `msd` raises "lags 0.025 and 0.03 select the same pairs of frames".
- **Impact:** a wrong MSD or C_ee value at a lag (an extra pair of another lag averaged in) for windows at large |t| on non-uniform grids (the production grids are log-spaced, then uniform); a uniform grid is unaffected, since its pair differences are multiples of the spacing. The code was wrong; the test was right in its expected counts, but its refusal predicate copied the code's incomplete D-156 rule.
- **Regression test:** tests/test_dynamics.py::test_regression_D233_lags_closer_than_the_tolerance_are_refused (both repros, and the same grid at t = 1e4, counted exactly) and the property test `test_lags_match_exactly_the_pairs_of_frames_that_far_apart` (both repros pinned by `@example`). Since D-236 the property test's refusal predicate is an independent oracle: tolerance matching, by brute force over the pairs, must pick exactly the pairs k steps apart for every lag k dt
- **Fix:** first (this branch, unreleased) a grid-wide refusal of pair differences closer than twice the tolerance, with a band of 1e-3 of the tolerance for "the same lag"; that refused windows whose times were moved to a new origin in floating point, which main counted correctly, and its message's advice (move the origin) led there (D-236). Now: the sorted pair time differences are grouped by lag (`conventions.LAG_SAME_FRACTION`, 1e-3 of the smallest frame spacing), and each lag's +- tolerance must select exactly one whole group (`_check_one_whole_group`); two groups is the D-156/D-233 ambiguity, part of one group means times rounded more coarsely than the tolerance, and each gets its own message with advice that works (times built as (step - step0) * dt). Only the requested lags are checked, so a grid is no longer refused for lags nobody asked for. The tolerance itself is unchanged.

## D-234 — bond_order_tensor returns NaN for a cell with a zero-length bond
- **Found:** 2026-12-12, while fixing D-098 (WP4 open defects, E1): the same unguarded normalization, in the function next to `chain_statistics`
- **Status:** fixed
- **Where:** src/polyequil/melts/cell/build_melt.py (`bond_order_tensor`: `bonds / np.linalg.norm(bonds, ...)`)
- **Symptom:** two coincident successive beads give a 0/0 bond direction: a RuntimeWarning and a Q full of NaN, with no error naming the bond (AGENTS.md rule 5); the docstring does not say NaN can be returned.
- **Repro:** `bond_order_tensor(np.array([[[0, 0, 0], [0, 0, 1.0], [0, 0, 1.0]]]))` returns NaN after "invalid value encountered in divide".
- **Impact:** degenerate cells only. `affine.cell_measurements` and `amplitude_measure` (align, bond scale) call it; the latter turned the NaN into a "not finite" ValidationError, the former reported NaN.
- **Regression test:** tests/test_melts_kg.py::test_regression_D234_bond_order_tensor_refuses_a_zero_length_bond; property test tests/test_melts_kg.py::test_zero_length_bonds_are_named, parametrized over `chain_statistics` and `bond_order_tensor`, with this repro pinned by `@example` (chain 0, bond 1)
- **Fix:** `bond_order_tensor` takes its unit vectors from the private `_bond_directions` (D-098), which raises `ValidationError` naming the bond.

## D-235 — ChainTopology.make_whole trips an assert on a non-finite position
- **Found:** 2026-12-12, while fixing D-004 (WP4 open defects, E1): D-102 names the assert, but only fixed the readers that reach it
- **Status:** fixed
- **Where:** src/polyequil/topology.py (`ChainTopology.make_whole`: `assert np.all(np.isfinite(images)), "image reconstruction stayed finite"`)
- **Symptom:** a public method validates its input with an assert (AGENTS.md rule 5): a NaN or infinite position raises a bare `AssertionError` (and passes silently under `python -O`, casting NaN to an int32 image).
- **Repro:** `linear_chains([3]).make_whole(np.array([[np.nan, 0, 0], [0.5, 0, 0], [1.5, 0, 0]]), Box(lo=np.zeros(3), lengths=np.full(3, 10.0)))` raises AssertionError.
- **Impact:** error reporting only for direct callers; the LAMMPS readers check positions first since D-102.
- **Regression test:** tests/test_topology.py::test_regression_D235_make_whole_refuses_non_finite_positions and the property test `test_make_whole_refuses_any_non_finite_coordinate` (any bead, axis and non-finite value; the repro pinned by `@example`)
- **Fix:** the positions go through `frozen_array(..., finite=True)`, which raises `ValidationError` naming them; the assert now holds by construction.

## D-236 — the D-233 rule refuses windows whose times were moved to a new origin in floating point
- **Found:** 2026-12-13, in the science review of the E1 fixes (WP4 open defects, E1, S1); never released
- **Status:** fixed
- **Where:** src/polyequil/observables/dynamics.py (`_check_lag_resolution`, removed; the error message)
- **Symptom:** the first D-233 fix took time differences within 1e-3 of the tolerance (1e-12 of the largest |t|) as one lag. That holds while times are `step * dt`; after `times - t0` the rounding stays at ulp(t0) while the largest |t| shrinks, so rounding noise fell between "one lag" and "two lags the tolerance cannot separate", and a uniform window was refused. The message advised moving the time origin, which leads to this case.
- **Repro:** 201 frames every 0.005 from t = 2e4, `times - times[0]`, lags (0, 1, 2, 10) dt: ValidationError "... not below half the smallest spacing 3.63798e-12 ..."; main gives origin counts [201, 200, 199, 191]. The same at t = 1e5 (dt 0.005) and t = 2e4 (dt 0.01).
- **Impact:** an API regression for hand-built or re-origined windows (the package's own windows carry absolute `step * dt`, so no pipeline was affected); never released.
- **Regression test:** tests/test_dynamics.py::test_regression_D236_windows_shifted_to_their_start_are_counted (t0 = 5e3, 2e4 and 1e5; dt 0.005 and 0.01), `test_regression_D236_times_rounded_beyond_the_tolerance_are_named` (the D-233 repro moved to 0: refused with the `(step - step0) * dt` advice), and the property test `test_lags_match_exactly_the_pairs_of_frames_that_far_apart`, now also over shifted origins and with an independent oracle (both D-236 cases pinned by `@example`)
- **Fix:** per-lag matching of whole groups of pair differences, the band scaled by the smallest frame spacing (`conventions.LAG_SAME_FRACTION`); see D-233.

## D-237 — a SIGTERM handler that returns makes a pooled run stop with an error that blames the tasks
- **Found:** 2026-12-13, in the SWE review of the E1 fixes (WP4 open defects, E1, S2); never released (a consequence of the D-169 fix)
- **Status:** fixed
- **Where:** src/polyequil/execution.py (`_EndWorkersOnSignal._handle`, `_pool_failure`)
- **Symptom:** a program with its own SIGTERM handler that only records the signal (a graceful-shutdown flag) used to let a pooled evaluation finish. Since D-169 the workers are ended first, the handler returns, and `execute` raised "a worker process terminated before returning; ... No task completed first, which usually means the pool failed to start: check that the calling script guards its entry point with if __name__ == "__main__"".
- **Repro:** `signal.signal(signal.SIGTERM, lambda s, f: None)`, then a pooled `execute`, then `kill -TERM`: the error above.
- **Impact:** a misleading error message for programs that handle SIGTERM themselves; the run stopping is intended (D-169) and is now documented as a behaviour change.
- **Regression test:** tests/test_execution.py::test_regression_D237_a_returning_handler_gets_an_error_naming_the_signal (a real child with such a handler), and `test_the_guard_ends_workers_then_calls_the_previous_handler` (the guard records the signal)
- **Fix:** the guard records the signal it acted on (`received`), and `_pool_failure` then raises an EnsembleError that names it ("the workers were ended on SIGTERM and the handler installed for it returned, so the run stops").

## D-238 — Box.wrap promises bit-exact idempotency it does not have
- **Found:** 2026-12-13, in the science review of the E1 fixes (WP4 open defects, E1, N9); present before E1
- **Status:** fixed
- **Where:** src/polyequil/box.py (`Box.wrap` docstring: "wrapping is idempotent and leaves positions already inside the box unchanged")
- **Symptom:** the round trip `lo + ((x - lo) / L) L` can move a point already inside the box by one ulp, so wrapping twice can differ from wrapping once in the last bit (the reviewer's probe: 109 of 20000 random boxes not bit-idempotent; 3624 on main before the D-097 clamp).
- **Repro:** `probe_d097.py` of the review: random lo and L, points inside the box; `box.wrap(box.wrap(x)) != box.wrap(x)` for some.
- **Impact:** documentation only; the error is one ulp and every result stays in [lo, lo + L).
- **Regression test:** none (a docstring claim); the property test `test_wrap_lands_in_the_box_and_is_idempotent` checks idempotency to rounding, which is what holds
- **Fix:** the docstring says that wrapping is idempotent and leaves positions inside the box unchanged to within an ulp of the box (the round trip through fractional coordinates).

## D-239 — the D-169 signal guard leaks or raises when pooled runs close out of order or from another thread
- **Found:** 2026-12-13, in the SWE review of the E1 fixes (WP4 open defects, E1, N1, N2); never released
- **Status:** fixed
- **Where:** src/polyequil/execution.py (`_EndWorkersOnSignal.__exit__`)
- **Symptom:** two `execute` generators open at once in the main thread and closed in the order they opened left the first one's handler installed for good, pinning its pool; a generator opened in the main thread and closed from another thread raised `ValueError: signal only works in main thread of the main interpreter` out of the guard and left its handler installed.
- **Repro:** the review's `d169/probe.py interleaved` and `crossthread`.
- **Impact:** a stale handler (the signal still acted as before) and, across threads, an unexpected ValueError when a pooled evaluation is closed.
- **Regression test:** tests/test_execution.py::test_regression_D239_guards_closed_out_of_order_leave_the_first_handler and `test_regression_D239_a_guard_closed_from_another_thread_raises_nothing`
- **Fix:** on exit the guard drops its pool (from then on its handler only passes the signal on), restores the previous handler when it is the current one and this is the main thread, and otherwise unlinks itself from the chain of guards (the later guard's previous handler becomes its own previous one); off the main thread it never calls `signal.signal`.

## D-240 — polyequil-chi, polyequil-kappa-t and polyequil-artifacts take a run LAMMPS reported as failed as finished
- **Found:** 2026-12-13, checking the Stage 1 review's note that `_finished` differs across the response drivers (WP4, E2)
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`_finished`: "Loop time of" anywhere in the log; `_run` ignores the exit status), src/polyequil/orientational_susceptibility/driver.py (`_finished`: the log's head and tail; `_run` ignores the exit status), src/polyequil/artifact_response/driver.py (`_finished`: the files and the stage marks; the exit status is not kept)
- **Symptom:** four commands, four rules for "finished"; only polyequil-power-analysis requires exit status 0 (D-112). A run that wrote its whole log and then exited non-zero is analysed by polyequil-kappa-t and polyequil-chi in the same invocation, with no message, and is taken as finished by polyequil-artifacts on the next invocation. A run whose LAMMPS outlived a killed driver (D-125) and finished is likewise kept with no recorded outcome. The review's stronger claim, that kappa-t accepts a run killed between two `run` commands, does not hold today: response.in and npt.in have one `run` each, and "Loop time of" is printed only after it. It would hold for any input given a second `run`.
- **Repro:** the kappa-t stand-in for LAMMPS of tests/test_isothermal_compressibility.py, ending with `sys.exit(3)`: `polyequil-kappa-t SET --lammps fake` exits 0 and writes kappa_T.json.
- **Impact:** a run that LAMMPS (or its MPI launcher) reported as failed used as data; no wrong number known.
- **Regression test:** `test_regression_D240_a_response_run_that_exited_non_zero_is_not_analysed` (tests/test_isothermal_compressibility.py), `test_regression_D240_a_chi_run_that_exited_non_zero_is_not_analysed` (tests/test_orientational_susceptibility.py), `test_regression_D240_a_run_that_exited_non_zero_is_run_again` (tests/test_artifact_response_driver.py); the property test tests/test_run.py::test_a_run_is_finished_exactly_by_the_one_rule (status 3 with a complete log pinned by `@example`)
- **Fix:** one rule, `polyequil._run.finished_run`, for the four commands: the log ends with "Total wall time" (its last 500 bytes), the command's last files are written, and the run's record holds exit status 0. `run_lammps` writes the status (None just before LAMMPS starts, then its exit status) to seeds.json (power-analysis, artifacts) or status.json (chi, kappa-t, which kept no record). A run with no status recorded was made before this change; it is kept by chi, kappa-t and artifacts (their runs on disk would otherwise all be redone), and refused by power-analysis, whose runs always recorded it (D-112). A started run whose end was not seen (status None) is never finished.

## D-241 — polyequil-kappa-t stops with a traceback on a log that is not UTF-8
- **Found:** 2026-12-13, with D-240
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/driver.py (`_finished`: `log.read_text()` of the whole log)
- **Symptom:** a log with one byte that is not UTF-8 (a run killed while writing, a corrupted file) raises UnicodeDecodeError out of `_commands`, which `main` does not catch: a traceback, and the other sets are not measured. Every check also reads every log whole, twice per invocation.
- **Repro:** `_finished(run)` where run/log.lammps is `b"Loop time of 1\n\xff\n"`: UnicodeDecodeError.
- **Impact:** a failed invocation; no wrong number.
- **Regression test:** tests/test_isothermal_compressibility.py::test_regression_D241_a_log_that_is_not_utf8_is_judged_not_raised, and the property test tests/test_run.py::test_a_run_is_finished_exactly_by_the_one_rule over arbitrary bytes before the closing line (2000 bytes of 0xff pinned by `@example`)
- **Fix:** the shared rule reads the last 500 bytes of the log as bytes (D-240). A log that is not UTF-8 may still stop the analysis that reads it (D-102).

## D-242 — the finished-run property test judged a log by its flag, not its bytes
- **Found:** 2026-12-13, review of PR #70 (S1); a test defect, never released
- **Status:** fixed
- **Where:** tests/test_run.py (`test_a_run_is_finished_exactly_by_the_one_rule`)
- **Symptom:** the oracle expected "not finished" whenever the closing line was not appended (`closed=False`), but Hypothesis can draw the closing line itself as the arbitrary prefix (it feeds constants of the package source into `st.binary`); `finished_run` then rightly says finished and the test fails, in about 1 of 25 local runs under the `dev` profile (the derandomized `ci` profile passes).
- **Repro:** `prefix=b"Total wall time", closed=False, output=True, status="absent", required=False`.
- **Impact:** a flaky local test; no package code affected.
- **Regression test:** the repro pinned by `@example` in tests/test_run.py::test_a_run_is_finished_exactly_by_the_one_rule (it failed with the old oracle)
- **Fix:** the expectation reads the bytes written: the closing line in the last `LOG_TAIL` bytes of the log.

## D-243 — a run record that cannot be read was taken for a run made before the status was kept
- **Found:** 2026-12-13, review of PR #70 (S2)
- **Status:** fixed
- **Where:** src/polyequil/_run.py (`finished_run`: `read_json(run / record) or {}`)
- **Symptom:** with a complete log, a status.json that is truncated, empty, not a JSON object, or unreadable (mode 000, EIO on a network filesystem) is read as None, the same as a missing file, so the run counts as a legacy run and is finished; a status of `false` or `0.0` counts as 0.
- **Repro:** `finished_run(run)` with a complete log and status.json `{"exit_sta`: True (expected False); likewise for a mode-000 `{"exit_status": 3}`.
- **Impact:** a run LAMMPS reported as failed analysed by polyequil-chi or polyequil-kappa-t whenever its record cannot be read; power-analysis requires the status and is safe.
- **Regression test:** `test_regression_D243_a_record_that_cannot_be_read_is_not_finished` (truncated, empty, not an object, a status of false, 0.0 or "0"; the nearby edge: the file missing) and `test_regression_D243_a_record_that_cannot_be_opened_is_not_finished` (mode 000); the property test `test_a_recorded_status_is_finished_exactly_when_it_is_the_integer_0` (`@example(value=False)`, `@example(value=0.0)`), tests/test_run.py
- **Fix:** a run made before the status was kept is one whose record is missing, or is a readable JSON object without `exit_status` (the artifacts' and power-analysis' seeds.json always exists); a record that exists but cannot be read as an object, or whose status is not an integer, is not finished, and a warning names the file.

## D-244 — absolute_command followed symlinks, so another program ran
- **Found:** 2026-12-13, review of PR #70 (S3)
- **Status:** fixed
- **Where:** src/polyequil/_run.py (`absolute_command`: `Path(found).resolve()`)
- **Symptom:** a program given with a directory part is replaced by its resolved target: `<venv>/bin/python` becomes `/opt/anaconda3/bin/python3.13`, which runs outside the venv; `./lmp -> lmp_real` runs `lmp_real` under another name. A program that depends on its own path (a venv interpreter, a multi-call binary) silently runs as something else.
- **Repro:** `absolute_command("./lmp")` where ./lmp is a symlink to ./real: `<dir>/real` (expected `<dir>/lmp`).
- **Impact:** chi, kappa-t, power-analysis and artifacts with such a --lammps.
- **Regression test:** tests/test_run.py::test_regression_D244_a_symlinked_program_keeps_its_own_path; the property test `test_a_lammps_command_with_a_directory_becomes_absolute`
- **Fix:** `os.path.abspath` in place of `Path.resolve`: absolute, links not followed.

## D-245 — SIGTERM terminates only the process a command started, not a wrapper's LAMMPS
- **Found:** 2026-12-13, review of PR #70 (S4)
- **Status:** fixed
- **Where:** src/polyequil/_run.py (`_on_sigterm`, `run_lammps`)
- **Symptom:** `stop_on_sigterm` sends SIGTERM to the direct child only. With `--lammps "sh wrap.sh"` whose script starts LAMMPS without `exec` (`module load ...; lmp`), the command exits 143 and records -15, but LAMMPS keeps running. `mpirun` and `srun` forward SIGTERM, so they are not affected.
- **Repro:** a wrapper script that runs `sleep 60` without `exec`: after SIGTERM to the command, the sleep is still in `ps`.
- **Impact:** D-125's symptom for wrapped commands; outside SLURM a next invocation can start a second LAMMPS in a run directory an orphan still writes.
- **Regression test:** `test_regression_D245_a_wrappers_lammps_is_stopped_with_it` (a fake LAMMPS, a Python wrapper that starts a sleeping grandchild without `exec`: the grandchild is gone when `stop_on_sigterm` exits, which fails on the code before the fix) and the property test `test_every_stop_signal_ends_the_whole_group_in_bounded_time` over SIGTERM, SIGINT, SIGHUP and SIGQUIT, the delay after the grandchild started, and a wrapper that ignores the signal (killed after the grace period, status -9), with the repro and the escalation pinned by `@example`; `test_an_ignored_stop_signal_stays_ignored` (nohup) and `test_the_grace_period_must_be_positive_and_finite`, tests/test_run.py
- **Fix:** `run_lammps` starts each run in a session of its own (`start_new_session=True`, so its own process group). The handler (`_on_stop`, was `_on_sigterm`) passes SIGTERM, SIGINT, SIGHUP or SIGQUIT to every running group with `os.killpg`, starts no more runs and raises SystemExit(128 + signal). The first signal records the groups; a later one is only passed on, to the same groups, a group whose leader has ended included (review of #74, S1: `test_a_later_signal_reaches_a_group_whose_leader_has_ended`). The main thread, in `map_runs` before its pool waits for the threads and again in `stop_on_sigterm`, waits for the groups, kills (SIGKILL) those still alive after `grace` (`STOP_GRACE` = 10 s) and waits up to `KILL_WAIT` = 5 s for them to be gone, logging an error for any that is not, so the command exits only once every group is gone; the first version did this in a thread the handler started, D-349. SIGINT, SIGHUP and SIGQUIT are handled because a run in its own session no longer gets Ctrl-C, the terminal's hangup or Ctrl-\ (Ctrl-Z no longer suspends the runs, and SIGKILL of the command leaves them running, as docs/api.md says); a signal ignored before the block (SIGHUP under `nohup`) stays ignored. POSIX only, stated in the module docstring: the module imports fcntl, so the import fails elsewhere, never a silent fallback. Not covered: a process that moves itself to another process group. The melt driver's own copy of the stop had the same gap (D-346, fixed in #75).

## D-246 — absolute_command made only the first word absolute and let a bad quote escape as ValueError
- **Found:** 2026-12-13, review of PR #70 (N6, N7)
- **Status:** fixed
- **Where:** src/polyequil/_run.py (`absolute_command`)
- **Symptom:** `--lammps "mpirun -np 4 ./lmp"` (or `env ./lmp`) passed the check, as mpirun is on PATH, and every run, started in its own directory, could not find ./lmp (D-107 for a launcher). An unbalanced quote (`--lammps "lmp 'x"`) raised ValueError from `shlex.split`: a traceback, not a usage error.
- **Repro:** `absolute_command("mpirun -np 4 ./lmp")` keeps `./lmp`; `absolute_command("lmp 'x")`: ValueError.
- **Impact:** a failed invocation; no wrong number.
- **Regression test:** `test_regression_D246_a_launched_program_is_made_absolute` (a property test over no launcher, `mpirun -np 4`, `env` and `srun -n 2`, `@example` the mpirun repro) and `test_regression_D246_a_bad_quote_is_a_validation_error`, tests/test_run.py
- **Fix:** every word with a directory part that names an executable is made absolute (options and bare names are kept); a command that cannot be split raises ValidationError, which the commands turn into a usage error (`checked_lammps`, now the one copy of that step in the four commands).

## D-250 — a parents' tau_int replaced a resolved one and was extrapolated below the parents' spacing
- **Found:** 2026-12-13, science review of `--parents-from` (WP9, E3, B1 and S1); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/analysis.py (`_diagnostics`, `_model` through `_entry` for a parents' series)
- **Symptom:** (1) A chain-scale entry always took the parents' tau_int, measured at lags of 100 tau and more, and the single-exponential model of it was summed over the WP8 windows [1, 10] and [10, 100] tau, where nothing was measured. For the exact discrete Rouse chain (N = 50, tau_1 = 1700 and 3500 tau) the true sigma_d of the MSID at N - 1 is 1.97x and 2.22x the model's in [1, 10] and 1.19x and 1.40x in [10, 100]; written with status `computed` and `preferred: "model"`, the detectable effect was 2x and the required parents 4 to 5x too small. (2) A tau_int the continuation resolved (10 tau at 0.5 tau frames) was replaced by the parents' `window_sensitive` or `below_spacing` one, its model by null or a bracket.
- **Repro:** (1) `reviews_e3/rouse.py` (the table now in `ROUSE_TABLE`); (2) `reviews_e3/precedence.py`: `tau_source` "parents", model `not_computed`, `preferred` null.
- **Impact:** latent on the current sets (nothing resolves on the parents there), wrong planning numbers once productions are long enough.
- **Regression test:** `test_regression_D250_a_parents_model_skips_windows_below_their_spacing` and `test_the_continuations_resolved_tau_is_kept_over_the_parents`; the property test `test_a_parents_window_is_modelled_exactly_when_it_starts_on_their_grid` (`@example(spacing=100.0, starts=[1.0, 10.0, 100.0, 1000.0])`); the exact reference `test_the_rouse_chain_shows_why_only_windows_on_the_parents_grid_are_modelled` (tests/test_power_analysis_parents.py)
- **Fix:** per diagnostic, the continuation's entry is kept when its tau_int is resolved, else the parents' is used (`tau_source`; the other kept under `parents` or `dense`), with a warning when both resolve and differ beyond z combined errors; a parents' model is computed only for windows with t0 >= the parents' spacing (`model.window_status`, `window_reason`), the others `not_computed`.

## D-251 — the stationarity warning missed a transient in the parents' window
- **Found:** 2026-12-13, science review of `--parents-from` (WP9, E3, S2); the warning predates E3
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/analysis.py (`_diagnostics`, now `_drift_warning`)
- **Symptom:** a drift between the halves of a series was warned of only beyond `critical_value(M, z = 3)`, 3.59 at M = 16. R_g^2 of the real N50_k1.5_fjc set over [4000, 20000] tau has drift_z = 2.75 and was not warned of, though its replica mean is still 1.33 (6.5 %) below the plateau at t = 4000 (relaxation time about 2460 tau).
- **Repro:** the k1.5 set with `--parent-window 4000 20000`: no warning.
- **Impact:** a user-supplied t_eq that is too early passed silently; sd and tau_int are little affected (tau + 3 %).
- **Regression test:** `test_regression_D251_a_drift_of_the_real_k15_set_is_warned_of`; the property test `test_a_drift_is_warned_of_exactly_at_the_threshold` (`@example(2.75)`, `@example(-2.0)`); `test_a_drifting_parent_window_is_named_in_the_warning`
- **Fix:** warn at |drift_z| >= `conventions.POWER_ANALYSIS_DRIFT_Z` = 2 (the two-sided 5 % level), for the continuation and the parents alike; power.json records the threshold (`drift_warning_z`); drift_z is in every tau entry, as before.

## D-252 — a SIGTERM leaves the parents' converted HDF5 in $TMPDIR
- **Found:** 2026-12-13, standards and SWE review of `--parents-from` (WP9, E3, S5); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/analysis.py (`main`, `analyse`'s TemporaryDirectory)
- **Symptom:** Python runs no `finally` on the default SIGTERM action, so `scancel` or a time limit after a conversion left `polyequil-parents-*/rep000_0.h5`: about 0.76 GB for 16 productions of the real sets (47 MB each), RAM where /tmp is tmpfs.
- **Repro:** `reviews_e3/probe_sigterm.py`: exit -15 and the file stays.
- **Impact:** disk or RAM on clusters, per invocation; no wrong number. Same family as D-169 (worker processes outlive a SIGTERM of `--jobs`, open), which this does not fix.
- **Regression test:** `test_regression_D252_sigterm_during_the_conversion_leaves_no_scratch`. No property test: the input is one signal at one point.
- **Fix:** `main` turns SIGTERM into `SystemExit(143)` while it runs (`_terminate`), so the context managers remove the scratch; the module docstring (`--help`) and parents.py state that the scratch is under $TMPDIR and needs about 0.4 times the dumps' size.

## D-253 — check_parent_window reads bytes as numbers and refuses an array; print_report fails on an older power.json
- **Found:** 2026-12-13, standards and SWE review of `--parents-from` (WP9, E3, S6 and S8); never released
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/parents.py (`check_parent_window`); src/polyequil/power_analysis/analysis.py (`print_report`)
- **Symptom:** `check_parent_window(b"ab")` returned (97.0, 98.0); `np.array([4000., 20000.])` was refused as "not two numbers"; `print_report` raised `KeyError: 'tau_source'` on a power.json written before the parents' option.
- **Repro:** the three calls above (`reviews_e3/probe_edges.py`, cases 1 and 8).
- **Impact:** a wrong or misleading refusal through `analyse(parent_window=...)`, and a traceback reading back an older report.
- **Regression test:** `test_regression_D253_bytes_are_refused_and_an_array_is_a_window`, `test_regression_D253_print_report_reads_a_report_written_before_e3`; the property test `test_any_parent_window_is_read_or_refused` (`@example(b"ab")`, `@example(np.array([4000.0, 20000.0]))`)
- **Fix:** strings, bytes and bytearrays are refused, a 1-d array is read as its numbers; `print_report` reads `tau_source` with `.get`; power.json is schema 2.

## D-254 — the jackknife error of autocorrelation_time undercovers: misses are all low, down to -6.2 s.e.
- **Found:** 2026-12-13, standards and SWE review of `--parents-from` (WP9, E3, blocker); in `autocorrelation_time` (WP9, #48), not in E3
- **Status:** open
- **Where:** src/polyequil/observables/autocorrelation.py (`autocorrelation_time`: the delete-one-replica jackknife error, Sokal's window)
- **Symptom:** on 8 replicas of 191 frames of a planted AR(1) R_g^2 (rho_j = phi2^j per 100 tau), the resolved tau_int misses the exact value by 3 s.e. or more in 2 of 24 resolved seeds at phi2 = 0.5 (z = -3.77, -3.71) and 2 of 24 at phi2 = 0.6 (z = -6.2, -3.77), seeds 300-324; every large miss is negative. A 3 s.e. band should miss about 0.3 %. Either a low bias (truncation of the window) or an underestimated error.
- **Repro:** `reviews_e3/probe_flaky.py 300 325` (output in `reviews_e3/flaky.log`).
- **Impact:** a resolved tau_int can be low beyond its stated error, so sigma_d and the required parents of the model are too small; the E3 science review finds the same low selection at the margin of the length rule (S4). The planted test uses fixed seeds and 4 s.e. until this is resolved.
- **Regression test:** none yet
- **Fix:** —

## D-260 — the CPU/GPU tolerance is proposed, not measured on a device
- **Found:** 2026-12-13, while working on WP6 (array backend)
- **Status:** open
- **Where:** src/polyequil/conventions.py (`GPU_ATOL_PER_TERM`, `GPU_TOLERANCE`); tests/test_backends.py (the `gpu`-marked tests)
- **Symptom:** AGENTS.md rule 4 asks for GPU results that match the CPU "to a documented tolerance, tested". The tolerance is a proposal: no machine with CUDA was available, so the `gpu`-marked agreement tests have never run. Its form (after review of #67): amplitudes within `GPU_ATOL_PER_TERM` = 1e-13 per unit of summed weight, `|dA_c| <= 1e-13 sum_j |w_jc|`; the intensity bounds derived from it (`|dS| <= 2 eps sqrt(N S) + eps^2 N`); Q / N_seg within 1e-13. 1e-13 is about 50 times the coherent worst case estimated for N = 5e4 (one ulp per table entry times N); the first proposal, 1e-10 relative plus 1e-10 per summed term on every value, was about five orders looser than that and was not scaled by the weights. In CI the device path is driven by a NumPy stand-in (`tests/fake_cupy.py`), which proves the code path but not CuPy's rounding.
- **Repro:** `uv run --with cupy-cuda12x pytest -m gpu tests/test_backends.py` on a GPU node; not yet run.
- **Impact:** the `cupy` backend is unvalidated on real hardware; WP6 in design.md stays "not accepted" until it is.
- **Regression test:** tests/test_backends.py::test_gpu_matches_cpu_to_the_documented_tolerance (`gpu`, runs by hand)
- **Fix:** —. Run the `gpu` tests on Della (Slurm template in docs/dev/testing.md §1), record the largest observed deviation, and tighten or confirm the constant.

## D-261 — collective_amplitudes raises NumPy's ValueError for an empty mode list
- **Found:** 2026-12-13, while working on WP6 (array backend)
- **Status:** fixed
- **Where:** src/polyequil/reciprocal.py (`collective_amplitudes`, `_block_amplitudes`)
- **Symptom:** `_block_amplitudes` took `np.abs(modes).max(axis=0)` of each particle block, so `modes` of shape (0, 3) with at least one particle raised `ValueError: zero-size array to reduction operation maximum which has no identity` instead of returning the empty (0, c) sum. It is a bare NumPy error (hard rule 5); with no particles the same call returned (0, c).
- **Repro:** `collective_amplitudes(np.zeros((2, 3)), None, Box(np.zeros(3), np.full(3, 5.0)), np.zeros((0, 3), dtype=np.int64))` raises ValueError; expected an empty (0, 1) complex array.
- **Impact:** only a direct caller passing no modes; `reciprocal_shells` never returns an empty set, so no observable was affected. heteromorph's `point_patterns.py` was not available to check whether it shares the defect.
- **Regression test:** tests/test_reciprocal.py::test_regression_D261_no_modes_give_an_empty_sum; property test tests/test_reciprocal.py::test_amplitudes_of_any_mode_count_match_the_naive_sum (the repro pinned by `@example`)
- **Fix:** `collective_amplitudes` returns the empty (0, c) sum before building any phase table when there are no modes; the table extent `n_max` is computed once per call and passed to the kernel, so the mode columns cross to the device once.

## D-262 — style.md promises a cuda extra that the GPU backend does not add
- **Found:** 2026-12-13, while working on WP6 (array backend)
- **Status:** open
- **Where:** docs/dev/style.md §6 (tooling contract); pyproject.toml (`[project.optional-dependencies]`)
- **Symptom:** style.md said a `cuda` extra (CuPy) "is added when first used". The first use, `polyequil.backends`, imports CuPy lazily and adds no extra, because an extra changes `uv.lock` and the right wheel (`cupy-cuda12x` or `cupy-cuda13x`) depends on the cluster's CUDA version, which is not known.
- **Repro:** `uv sync --extra cuda` fails: no such extra.
- **Impact:** installation only. `backend="cupy"` without CuPy raises `BackendUnavailableError` with an install hint; nothing falls back.
- **Regression test:** — (documentation and packaging)
- **Fix:** —. style.md now states the lazy import and points here; add the extra in a one-line PR once the CUDA version on Della is confirmed (maintainer decision).

## D-264 — the stand-in tests could not tell a device run from a silent host run
- **Found:** 2026-12-13, in review of #67 (WP6, B2)
- **Status:** fixed
- **Where:** tests/test_backends.py (`test_device_path_equals_numpy_path_bit_for_bit`, `test_gpu_matches_cpu_to_the_documented_tolerance`); tests/fake_cupy.py (`get` not recorded)
- **Symptom:** the stand-in's call record was pooled over all four functions, so the direct `collective_amplitudes` call satisfied it alone. A `structure_factor` or `orientational_structure_factor` that dropped `backend=`, or an `order_tensor` that multiplied on the host, returned a NumPy result labelled `cupy` and passed every test: the silent CPU fallback AGENTS.md rule 4 forbids. The `gpu` test could not catch it either, since a host computation agrees with the host.
- **Repro:** mutants M8 (`structure_factor` does not pass `backend=` on, observables/structure.py), M9 (the same in `orientational_structure_factor`) and M10 (`order_tensor` computes `u.T @ u` on the host): all 45 tests passed.
- **Impact:** tests only; the code was correct, but a future fallback would have gone unseen.
- **Regression test:** tests/test_backends.py::test_regression_D264_each_public_function_computes_on_the_device (seen failing against M8, M9 and M10); property test tests/test_backends.py::test_each_function_on_its_own_device_equals_numpy_bit_for_bit (the order_tensor repro pinned by `@example`); the `gpu` test now spies on every host copy (`to_numpy`) and requires a CuPy array, checked in a dry run with the stand-in installed as `cupy` (M8, M9 and M10 fail it)
- **Fix:** each function runs on a fresh stand-in and must record exactly its own device calls and one `get`; the stand-in records `get`.

## D-265 — the serial-only check missed functools.partial and refused unrelated backend parameters
- **Found:** 2026-12-13, in review of #67 (WP6, S1)
- **Status:** fixed
- **Where:** src/polyequil/ensemble.py (`_check_device_policy`)
- **Symptom:** the check read only `parameters["backend"]`. `evaluate(functools.partial(structure_factor, backend="cupy"), ..., execution=ExecutionPolicy("outer"))`, and the same partial as `frame_observable` of `window_mean`, passed it and reached the workers, which on a GPU node would share one device. In the other direction, an observable with an unrelated parameter `backend="h5py"` was refused with a message about device contention.
- **Repro:** `TrajectoryEnsemble(paths).evaluate(functools.partial(structure_factor, backend="cupy"), k_max=2.0, execution=ExecutionPolicy("outer", total_cpus=2))` raised no `ValidationError`.
- **Impact:** device contention under outer execution through a partial; a valid observable refused.
- **Regression test:** tests/test_backends.py::test_regression_D265_a_partial_device_observable_is_refused_under_outer, ::test_regression_D265_an_unrelated_backend_parameter_runs_under_outer (both seen failing); property test ::test_device_backends_are_refused_outside_serial_however_they_are_passed (both repros pinned by `@example`)
- **Fix:** the check also reads the `backend` keyword of a `functools.partial` observable or callable parameter, and refuses only values in `backends.BACKENDS` other than `"numpy"`. An opaque wrapper (lambda, closure) cannot be inspected; the docstring says so.

## D-266 — recording the backend in the convention made CPU and GPU results unaverageable
- **Found:** 2026-12-13, in review of #67 (WP6, S4)
- **Status:** fixed
- **Where:** src/polyequil/observables/structure.py (`structure_factor`, `orientational_structure_factor`, `order_tensor`, `_shell_result`)
- **Symptom:** `convention["backend"]` put the backend among the fields that must match for averaging (src/polyequil/results.py, `ObservableResult`), so a CPU and a GPU result of the same frame were refused as incompatible, although rule 4 makes them the same estimator to a tolerance; and every NumPy result's convention differed from main's.
- **Repro:** `structure_factor(frame, k_max=1.5).convention == structure_factor(frame, k_max=1.5, backend="cupy").convention` was False (with the stand-in).
- **Impact:** results of the two backends could not be combined; convention dicts of existing callers changed. Never released.
- **Regression test:** tests/test_backends.py::test_regression_D266_cpu_and_device_results_share_one_convention (seen failing); property test ::test_each_function_on_its_own_device_equals_numpy_bit_for_bit (pinned by `@example` on `structure_factor`)
- **Fix:** the backend is recorded as `provenance["backend"]`, which is task-specific and never compared; the conventions are those of main.

## D-267 — the multi-block and multi-chunk loops of the amplitude sum were never run by a test
- **Found:** 2026-12-13, in review of #67 (WP6, S3)
- **Status:** fixed
- **Where:** tests/test_backends.py; src/polyequil/reciprocal.py (`_amplitude_sum`, `_block_amplitudes`)
- **Symptom:** every test frame had fewer than `PARTICLE_BLOCK` = 4096 beads and fitted one phase chunk, and the stand-in did not record host copies. Mutant M11 (a host round trip per particle block) and mutant M12 (`stop = n`, which double counts for N > 4096) passed every test on both backends. The gap is older than WP6; #67 rewrote the loop.
- **Repro:** M11 or M12 applied to src/polyequil/reciprocal.py: all tests passed.
- **Impact:** tests only; the loops are correct (a 9000-bead probe matches the naive sum to 1.3e-12).
- **Regression test:** tests/test_backends.py::test_regression_D267_many_blocks_and_chunks_copy_to_the_host_once (block 3, chunk 7 entries; seen failing against M11 and M12); property test ::test_any_block_and_chunk_size_gives_the_naive_sum_on_both_backends (the repro pinned by `@example`)
- **Fix:** the test shrinks both sizes, compares both backends with the naive sum, and requires one host copy per call.

## D-268 — a device failure after the availability check escaped as CuPy's own exception
- **Found:** 2026-12-13, in review of #67 (WP6, N2)
- **Status:** fixed
- **Where:** src/polyequil/reciprocal.py (`collective_amplitudes`); src/polyequil/observables/structure.py (`order_tensor`); src/polyequil/backends.py (`device_errors`)
- **Symptom:** `array_namespace` checks only that CuPy imports and sees a device. A later failure, such as out of memory or an NVRTC or cuBLAS library that cannot load, left the public functions as a bare CuPy exception, not one of the package's types (hard rule 5). It still raised, so nothing fell back.
- **Repro:** a stand-in whose `asarray` raises an out-of-memory error: `structure_factor(frame, k_max=1.5, backend="cupy")` raised that error unwrapped.
- **Impact:** callers catching `PolyequilError` missed device failures.
- **Regression test:** tests/test_backends.py::test_regression_D268_a_device_failure_is_a_package_error (all four functions; seen failing); property test ::test_any_failing_device_call_is_wrapped_with_its_cause (the order_tensor repro pinned by `@example`)
- **Fix:** the device part runs inside `backends.device_errors(backend)`, which re-raises any non-package error on a device backend as `BackendUnavailableError` with the original as its cause; NumPy errors pass unchanged.

## D-270 — `frame_window_variance` and `frame_paired_sd` drift on long windows (plain running sum)
- **Found:** 2026-12-13, while working on the C++ orient kernel (WP7, gap build D2): the full suite drew a failing case of `test_required_window_on_a_grid_is_the_shortest_that_detects` at random (dev profile); the cause was located in PR #66's review
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/estimate.py (`frame_window_variance`, `frame_paired_sd`: the O(n) recursion over the lagged terms)
- **Symptom:** `total += 2.0 * lagged` over millions of nearly equal non-negative terms rounds with a systematic bias: `frame_window_variance` is off by -1.4e-11 relative at 1e6 frames, -2.1e-11 at 2e6 and +7.3e-10 at 4.6e7 (tau = 40.65, spacing 0.5), against the closed form. `required_window(0.3, 1.0, 40.6545840413311, 2, spacing=0.5)` is right: 45 707 066 frames (45 707 065 intervals), where the exact sum gives a detectable effect of 0.2999999999845; the drifting sum gave 0.3000000000942, so the grid property, which checks the window with `frame_window_variance`, failed.
- **Repro:** `frame_window_variance(1.0, 40.6545840413311, 0.5 * np.arange(2_000_000))` is 2.1e-11 relative below the closed form; `detectable_effect(math.sqrt(2 * frame_window_variance(1.0, 40.6545840413311, 0.5 * np.arange(45707066))), 2)` -> 0.3000000000942 (expected 0.2999999999845 <= 0.3).
- **Impact:** frame sums of the power analysis over windows of about 1e6 frames or more, at the 1e-11 to 1e-9 level; no reported result changes in practice. `required_window` itself sums by the closed form above `DIRECT_FRAMES` and was right.
- **Regression test:** tests/test_power_analysis_estimate.py::test_regression_D270_frame_sums_do_not_drift_on_long_windows (1e6 and 2e6 frames against the closed form, rel 1e-13); the property test `test_frame_sums_on_an_even_grid_equal_the_closed_form`, pinned by `@example(40.6545840413311, 0.5, 2_000_000)`; the reported repro itself (4.6e7 frames, about 8 s and 1 GB) as `test_regression_D270_the_reported_window_detects_and_one_frame_less_does_not`, marked `slow`. No tolerance was widened.
- **Fix:** both functions sum the lagged terms with one compensated (Neumaier) helper, `_lagged_sum`, which converts the frames to Python floats in bounded chunks (as fast as the old loop); the error against the closed form is 1.0e-14 at 1e6, 2e6 and 4.6e7 frames.

## D-271 — a rebuilt orient kernel at the same path was not reloaded in the same process
- **Found:** 2026-12-13, in the review of PR #66 (WP7, gap build D2); never released
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/native.py (`build_kernel`, `load_kernel`)
- **Symptom:** `build_kernel` always wrote `liborient_kernel.{so,dylib}`. After the source changed, a second `build_kernel` into the same directory and `load_kernel` returned the old code: `dlopen` hands back the image it already loaded for that path. A changed source flipping the force sign gave `[-0.15, 0, 0.15]` both times.
- **Repro:** build and load; change `3.0` to `-3.0` in the force prefactor of a copy of the source; build into the same directory and load again: the forces are unchanged (expected the opposite sign).
- **Impact:** a stale kernel tested in place of the current source, silently, in any process that rebuilds (an interactive session, a test run that edits the source); no released result.
- **Regression test:** tests/test_orient_kernel.py::test_regression_D271_a_changed_source_loads_new_code_in_the_same_process; property test `test_the_loaded_kernel_always_runs_the_current_source` (pinned by `@example(-3.0)`); `test_a_built_kernel_is_reused_without_compiling`
- **Fix:** the library is named `liborient_kernel-<hash>`, by SHA-256 over the source, the header, the compiler (resolved on PATH) and the flags; a library of that name is reused without compiling, and a new one is compiled to a temporary file and moved into place with `os.replace`, so concurrent builds never see a partial file.

## D-272 — a span too long to square gave a silent wrong result
- **Found:** 2026-12-13, in the review of PR #66 (WP7, gap build D2); never released
- **Status:** fixed (Python side); the C kernel and the LAMMPS fix are unchanged
- **Where:** src/polyequil/orientational_susceptibility/native.py (`OrientKernel.segment_forces`); the same arithmetic in `orient_kernel.cpp`, `fix_orient_field.cpp` and `field.py`
- **Symptom:** a finite span whose squared length overflows (|span| above about 1.3e154) makes r infinite: zero force, energy h/2 and all `u u` products 0 (trace 0, not 1), with no error (hard rule 5).
- **Repro:** `kernel.segment_forces([[1e200, 0, 1e200]], [0, 0, 1], 1.0)` -> `([[0, 0, 0]], [0.5], [[0, 0, 0, 0, 0, 0]])`; expected a ValidationError.
- **Impact:** only inputs far outside any simulation box; LAMMPS cannot produce such a span, so the fix was left as it is (this package does not change its behaviour). `field.field_forces` has the same blind spot and is also left as it is.
- **Regression test:** tests/test_orient_kernel.py::test_regression_D272_an_overflowing_span_is_refused; property test `test_spans_too_long_to_square_are_refused_and_named` (pinned by `@example(np.array([[1.0, 0.0, 1.0]]), 1e200, 0)`)
- **Fix:** `segment_forces` forms the kernel's sum of squares and raises ValidationError naming the first segment whose squared length is not finite, before calling C.

## D-273 — without a C++ compiler the kernel doctests failed, and CI could have skipped the kernel silently
- **Found:** 2026-12-13, in the review of PR #66 (WP7, gap build D2); never released
- **Status:** fixed
- **Where:** src/polyequil/orientational_susceptibility/native.py (doctests); tests/test_orient_kernel.py (fixture); tests/conftest.py; .github/workflows/ci.yml
- **Symptom:** with no compiler, `uv run pytest` failed the four doctests of `native.py` (PolyequilError: no C++ compiler) while the 21 kernel tests skipped; and on a CI runner that lost its compiler, only those doctests would have shown that the C++ check no longer ran.
- **Repro:** `env -u CXX PATH=/nonexistent python -m pytest --noconftest src/polyequil/orientational_susceptibility/native.py` -> 4 failed.
- **Impact:** a red default suite on a machine without a compiler; a possible silent loss of the C++ check in CI.
- **Regression test:** tests/test_orient_kernel.py::test_regression_D273_no_compiler_skips_and_ci_fails; `test_the_kernel_doctests_follow_the_same_policy`
- **Fix:** one policy, `need_cxx` in tests/conftest.py: skip without a compiler, fail instead under `POLYEQUIL_REQUIRE_CXX=1`, which ci.yml sets on the test step; a `pytest_collection_modifyitems` hook gives the `native.py` doctests the same skip (and leaves them to fail under the variable). Running the `native.py` doctests without `tests/` collected bypasses the hook.

## D-280 — g(r) bins an edge pair by an einsum sum, not as the double loop it is checked against
- **Found:** 2026-12-13, while working on WP14 (threaded cell-list g(r), D3)
- **Status:** fixed
- **Where:** src/polyequil/observables/pair.py (`_pair_counts`, now `observables/_pair_kernels.py`)
- **Symptom:** the squared distance was summed with `np.einsum("ijk,ijk->ij", d, d)`, whose order of addition is not `dx dx + dy dy + dz dz` (on macOS arm64, NumPy 2, 11 of the 36 pairs of the D-024 frame differ in the last bit). A pair whose distance ties a bin edge was then counted where a double loop over the same minimum-image separations does not count it, and the order depends on NumPy's SIMD code, so it can differ between machines. This is why the D-011 tests compare counts through a bracket instead of exactly.
- **Repro:** the D-024 frame (`random_walk_frame` of chains 2, 5, 2, seed 7, in the 6 x 7 x 8 test box) with `r_max = 0.97, n_bins = 1`: `pair_counts` `[4]` on main 2b6086d, against `[3]` from the double loop; the D-011 permuted frame (chains 2, 2, 3, seed 5): `[3]` against `[2]`.
- **Impact:** only pairs within rounding of a bin edge, so g(r) itself is unaffected beyond one pair in a bin; the exact-equality oracle of the threaded kernel could not be stated against the old code.
- **Regression test:** tests/test_pair.py::test_regression_D280_edge_pairs_are_binned_as_a_double_loop_bins_them; property tests tests/test_pair.py::test_counts_equal_a_brute_force_double_loop_for_every_thread_count (both frames pinned by `@example`) and test_counts_equal_a_brute_force_double_loop_in_any_box, both with exact equality.
- **Fix:** the cell-list kernel sums the three squares in the fixed order of the double loop, compiled without `fastmath` (no fused multiply-add in the generated code, checked on arm64); the docstring of `pair_correlation` states the order.

## D-281 — numba's OpenMP runtime escapes the one-thread native-pool limit in inner and hybrid modes
- **Found:** 2026-12-13, in review of WP14 (PR #68, S1); never released
- **Status:** fixed
- **Where:** src/polyequil/execution.py (`execute`, the pool initializer `_initialize_worker`)
- **Symptom:** `ExecutionPolicy` documents native pools at one thread in every mode, and `execute` applies `threadpool_limits(limits=1)` in the parent and in each worker. numba's omp threading layer loads its OpenMP runtime at the first parallel launch, after that limit, and that runtime comes up with every core: `threadpool_info()` read inside the task after `pair_histogram(..., threads=2)` gave `openmp` with 12 threads (this Mac), in a fresh `inner` process and in every hybrid worker, spawn and forkserver alike.
- **Repro:** in a fresh interpreter, `execute(ExecutionPolicy("inner", total_cpus=2), fx.pools_after_threaded_g_r, [2, 2])` gives `[12, 12]` (expected `[1, 1]`).
- **Impact:** a native library sharing that OpenMP runtime (an OpenMP build of OpenBLAS, common on conda-forge and clusters) would run on every core in each worker after the first g(r): oversubscription, and D-001's bit-identity could break. Not seen with Accelerate or pthreads OpenBLAS. The kernel itself still gets its threads.
- **Regression test:** tests/test_execution.py::test_regression_D281_native_pools_stay_single_after_a_threaded_g_r (inner in a subprocess, hybrid through the pool)
- **Fix:** `_pair_kernels.start_threads()` launches a trivial parallel kernel; `execute` calls it before the limit in `inner` mode, and the initializer before its limit when tasks are threaded.

## D-282 — `import polyequil.observables` fails where no numba cache directory is writable
- **Found:** 2026-12-13, in review of WP14 (PR #68, S2); never released
- **Status:** fixed
- **Where:** src/polyequil/observables/_pair_kernels.py (`_jit`, `_jit_parallel`)
- **Symptom:** `njit(cache=True)` looks for a cache location when the function is decorated; with the package in a read-only directory, a read-only home and no writable `NUMBA_CACHE_DIR`, it raises `RuntimeError: cannot cache function '_tally': no locator available for file ...`, so every import of `polyequil.observables` fails, not only g(r).
- **Repro:** a module in a read-only directory decorating a function with `_jit`, run with `HOME` and `NUMBA_CACHE_DIR` read-only: RuntimeError at import (expected: it runs).
- **Impact:** read-only containers and batch nodes without a writable home could not import the observables.
- **Regression test:** tests/test_pair.py::test_regression_D282_kernels_compile_where_no_cache_is_writable
- **Fix:** `_compiled` falls back to `njit` without a cache when caching raises RuntimeError; the `pair_correlation` notes name `NUMBA_CACHE_DIR`.

## D-290 — `analyse` is 70 lines by one count of the 60-line rule and 59 by another: which does style.md mean?
- **Found:** 2026-12-13, while working on WP11 (logging), by the function-length check of the stage-1 review run on the new main
- **Status:** open (a question for the maintainer)
- **Where:** src/polyequil/artifact_response/analysis.py (`analyse`); docs/dev/style.md §5.4
- **Symptom:** counted from `def` to the end, without the docstring, blank and comment-only lines, `analyse` is 70 lines; the 11-line signature is in that count. Its body alone is 59 such lines (60 with its one comment line). `docs/dev/style.md` §5.4 ("at most 60 lines per function, excluding the docstring and blank lines") does not say whether the signature or comments count. The stage-1 review found no function over 60 by body lines. By the whole-function count, `analyse` was 70 already on e927efc.
- **Repro:** with `ast`, count the non-blank, non-comment lines of `analyse` outside its docstring, once from `node.lineno` and once from the first statement of the body: 70 and 59.
- **Impact:** style only; no behaviour or number is affected. The answer also decides other functions at the edge: `isothermal_compressibility/driver.py:_parser` is 59 by body lines and 60 by the whole-function count (with this package's `-v` line).
- **Regression test:** none (no repository-wide length test exists).
- **Fix:** none until the maintainer says which measure the rule means. If body lines are meant, close as not a defect; if the whole function, split the g(r) part of `analyse` into a helper.

## D-291 — the brute-force reference of `frame_paired_sd` cancels at times much shorter than tau
- **Found:** 2026-12-13, while working on WP11 (logging): the full suite failed on a Hypothesis example in a module this package does not touch
- **Status:** fixed
- **Where:** tests/test_power_analysis_estimate.py (`brute_force_grid`, used by `test_frame_sums_match_the_double_loop_on_any_grid`)
- **Symptom:** the reference computed sigma_d as `sqrt(2 (var - cov))`, with `var` and `cov` both near sd^2. When every frame time is much shorter than tau, the difference loses about seven digits, so the reference missed the `rel=1e-7` tolerance while the library is right. Under the default `dev` profile it failed for about 15 % of seeds; the derandomized `ci` profile did not reach it.
- **Repro:** `t = np.array([2.0**-23])` (the Hypothesis draw): `frame_paired_sd(1.0, 552.0, t)` and the exact value (60-digit `decimal`) are both 2.939107741034e-05, equal to rounding; the old `brute_force_grid(1.0, 552.0, t)` gave 2.939107390983e-05, relative error 1.2e-7.
- **Impact:** a local test flake only; `frame_paired_sd` itself is accurate (its O(n) sum avoids the cancellation, D-170). No number in the package was affected.
- **Regression test:** tests/test_power_analysis_estimate.py::test_regression_D291_the_reference_does_not_cancel_far_below_tau; property test tests/test_power_analysis_estimate.py::test_frame_sums_match_the_double_loop_on_any_grid (repro pinned by `@example`, tolerance tightened from 1e-7 to 1e-12, and grids of at most 6 frames checked against the 60-digit reference)
- **Fix:** the reference sums the non-negative terms `exp(-|ti - tj| / tau) (1 - exp(-2 min(ti, tj) / tau))` with `expm1` and `math.fsum`, still an O(n^2) double loop independent of the library's recursion; `exact_paired_sd` keeps the original subtraction but does it in 60-digit `decimal`.

## D-292 — a command run in a test hid the library's log records from every later test
- **Found:** 2026-12-13, in review of WP11 (logging), PR #65
- **Status:** fixed
- **Where:** tests/conftest.py; src/polyequil/_run.py (`configure_logging`, which is global by design)
- **Symptom:** every command's `main` calls `configure_logging`, which sets the `polyequil` logger to an explicit level (WARNING without -v) and gives it a stderr handler. Tests run commands in-process, and nothing restored the logger, so in the rest of the session a DEBUG or INFO record of the library was dropped: `pytest --log-cli-level=DEBUG` and the captured-log report of a failure showed none, and tests became order-dependent (see 3277c9d).
- **Repro:** in one pytest session, a test that calls `_run.configure_logging(0)`, then a test that sets only the root level (`caplog.set_level(logging.DEBUG)`, as `--log-cli-level` does) and evaluates an ensemble: no `polyequil.ensemble` record is captured.
- **Impact:** tests and debugging only; no number is affected, and a real command runs in its own process.
- **Regression test:** tests/test_logging.py::test_regression_D292_a_command_does_not_hide_later_tests_records (runs the two halves of the repro, in order, in a fresh pytest session with `--log-cli-level=DEBUG`)
- **Fix:** an autouse fixture in tests/conftest.py saves the level, handlers and propagate flag of the `polyequil` logger before every test and restores them after; the manual restores in the logging tests are gone.

## D-300 — AGENTS.md says CI runs its commands exactly, but CI's flags differ
- **Found:** 2026-12-13, while writing `noxfile.py` (WP11, task runner)
- **Status:** open (AGENTS.md is edited by the maintainer only)
- **Where:** AGENTS.md §2 ("CI (`.github/workflows/ci.yml`) runs exactly these commands"); .github/workflows/ci.yml
- **Symptom:** the commands listed in AGENTS.md §2 are not the ones CI runs. CI runs `uv sync --locked` (AGENTS.md: `uv sync`), `ruff format --check .` (AGENTS.md: `ruff format .`, which rewrites files instead of failing), `pytest --hypothesis-profile=ci --cov ...` (AGENTS.md: plain `pytest`, the `dev` profile, no coverage gate) and `sphinx-build -W --keep-going` (AGENTS.md: without `--keep-going`). The extended-suite command is not run by CI at all.
- **Repro:** compare AGENTS.md lines 39-43 with the `run:` steps of the `check` and `docs` jobs.
- **Impact:** documentation only. A contributor who runs the AGENTS.md commands can pass locally and fail CI on coverage (`fail_under`) or on a Hypothesis example the `ci` profile draws. `noxfile.py` follows the workflow, and `tests/test_noxfile.py` pins it to the workflow, not to AGENTS.md (except the extended-suite command, which matches).
- **Regression test:** none yet (needs the AGENTS.md wording decided first).
- **Fix:** proposed for the maintainer: change the AGENTS.md sentence to "CI runs these checks; `uvx nox` runs CI's exact commands (`docs/dev/tasks.md`)", or list CI's flags.

## D-301 — the noxfile sync test misreads a CI step that starts with `env:`
- **Found:** 2026-12-13, when #66 gave the pytest step of `ci.yml` `env: POLYEQUIL_REQUIRE_CXX: "1"` and #64's CI failed after merging main (head 3017b42)
- **Status:** fixed
- **Where:** tests/test_noxfile.py (`run_steps`), noxfile.py (`tests`)
- **Symptom:** the step parser found `run:` by its own line and took the block below it to be indented two more than `- run:`. In a step written `- env:` / `run: >-` the `run:` line is two columns deeper, so the folded command came out empty and `test_check_job_runs_the_noxfile_commands_in_order` raised "not enough values to unpack". The test also refused any `env:` at all, so the noxfile could not mirror the new step.
- **Repro:** `run_steps("check")[4]` on `ci.yml` after #66: the pytest argv is empty.
- **Impact:** test only: CI went red on a real drift (the noxfile lacked the variable) but for a parser reason. No library code affected.
- **Regression test:** tests/test_noxfile.py::test_regression_D301_a_step_that_starts_with_env_is_read_with_its_env; property test tests/test_noxfile.py::test_step_parser_reads_run_and_env_in_any_order (the D-301 shape pinned by `@example`)
- **Fix:** parse each `steps:` item into its keys (`run`, `env`, ...) whatever their order or the item's first key, return each command with its step's env, and require the noxfile to pass the same env (`TESTS_ENV` in the `tests` session, whose body is pinned); a job-level env or one on a non-run step still fails.

## D-310 — tests, doctests and examples that read trajectories/ex fail in an unpacked sdist
- **Found:** 2026-12-13, while working on WP11 (release workflow, sdist contents); never released
- **Status:** fixed
- **Where:** tests/conftest.py (`EX_FILES`, `ex_files`), tests/test_reference.py, tests/test_tutorial.py, README.md (quick start), docs/index.md, src/polyequil/reference.py (doctests of `reference_paths`, `reference_ensemble`), examples/check_equilibration.py (`DATA`)
- **Symptom:** the sdist ships `tests/`, `examples/` and the README but not `trajectories/ex` (19 MB of HDF5). From the unpacked sdist the files that read the set gave 9 failures and 24 errors, 457 passed (measured in review): every user of the `ex_files` fixture or `EX_FILES` (AssertionError, `len(EX_FILES) == 3`), `test_tutorial.py::test_notebook_runs_and_prints_the_documented_numbers`, the README doctest (it globbed `trajectories/ex`), the doctests of `reference_paths` and `reference_ensemble`, and the checkout-only tests of test_reference.py. `examples/check_equilibration.py` hard-coded `trajectories/ex`, and the README said the replicas "ship in `trajectories/ex/`".
- **Repro:** `uv build`, unpack `polyequil-0.1.0.tar.gz`, install it with pytest and hypothesis, run `pytest tests/test_reference.py README.md src/polyequil/reference.py` in it: `test_registry_checksums_equal_the_committed_files`, the README doctest and the two doctests fail (expected: the set is found through `POLYEQUIL_REFERENCE`, or the tests skip with a reason that names it).
- **Impact:** a packager who runs the tests from the sdist; no package result. A checkout and CI were not affected. Created by this PR's include list; never in a released sdist.
- **Regression test:** tests/test_packaging.py::test_regression_D310_an_sdist_finds_the_set_through_the_reference_search; property test tests/test_packaging.py::test_only_an_sdist_may_skip_and_a_checkout_must_hold_the_set (the sdist-without-set case pinned by `@example`); `cd.yml` runs the reference-set tests from the unpacked sdist.
- **Fix:** conftest detects an unpacked sdist by its `PKG-INFO` and resolves the set through `reference_paths` (`POLYEQUIL_REFERENCE`, then the cache; never a download); only an sdist without the set skips, with a reason naming `POLYEQUIL_REFERENCE`, and every tree without `PKG-INFO` still asserts three files. A collection hook skips the three doctests that load the set in that case; the checkout-only tests are marked `checkout_only`; the tutorial test passes the found folder as `POLYEQUIL_REFERENCE`. The README, `docs/index.md` and the example load the set with `polyequil.reference`.

## D-311 — a tests/ file given after README.md on the pytest command line loses the shared fixtures
- **Found:** 2026-12-13, while working on WP11 (running the D-310 tests); also on main
- **Status:** open
- **Where:** tests/conftest.py and the doctest paths in `[tool.pytest.ini_options] testpaths` (README.md); how pytest attaches conftest fixtures when the arguments mix them
- **Symptom:** `pytest tests/test_box.py README.md tests/test_trajectory.py` reports 6 passed and 4 errors, "fixture 'ex_files' not found" (also 'synthetic' for other files): a tests/ file given after README.md does not see tests/conftest.py. With README.md last, or alone with tests/ files after it, every test passes.
- **Repro:** the command above on origin/main (6 passed, 4 errors; expected 10 passed).
- **Impact:** hand-written pytest command lines only; the default run (`uv run pytest`, testpaths) and CI are not affected. No result is wrong.
- **Regression test:** none yet
- **Fix:** none yet. Workaround: put README.md and src/ paths after the tests/ files.

## D-320 — `chain_form_factor` raised TypeError for an int wavenumber beyond float range
- **Found:** 2026-12-13, in review of PR #62 (WP4, `chain_form_factor`)
- **Status:** fixed
- **Where:** src/polyequil/observables/chain.py (`_checked_wavenumbers`)
- **Symptom:** a Python int too large for a float reached `np.isfinite`, which raised `TypeError: ufunc 'isfinite' not supported for the input types` instead of the documented `ValidationError` (hard rule 5).
- **Repro:** `chain_form_factor(rod, q=[10**400])` raises TypeError (expected ValidationError naming the value).
- **Impact:** the error contract of `chain_form_factor` only; no value was ever computed.
- **Regression test:** tests/test_chain_observables.py::test_regression_D320_an_int_beyond_float_range_raises_validation_error, and the property test `test_any_non_negative_q_gives_a_bounded_p_or_validation_error` (repro pinned)
- **Fix:** each wavenumber is converted with `float()` inside `try/except OverflowError` before the finiteness check, so an out-of-range int raises `ValidationError` ("finite and >= 0").

## D-321 — `chain_form_factor` returned NaN when q r overflowed
- **Found:** 2026-12-13, in review of PR #62 (WP4, `chain_form_factor`)
- **Status:** fixed
- **Where:** src/polyequil/observables/chain.py (`_pair_sinc_sums`)
- **Symptom:** a finite but huge q made q r_ij overflow to inf, so sin(inf) gave NaN and P(q) was returned as NaN with only NumPy RuntimeWarnings, although the docstring promises 0 <= P <= 1 and allows no NaN (hard rule 5).
- **Repro:** `chain_form_factor(rod3, q=[1e308])` returns `[nan]` (expected ValidationError).
- **Impact:** only unphysical q (q r beyond 1.8e308); the error contract of `chain_form_factor`.
- **Regression test:** tests/test_chain_observables.py::test_regression_D321_q_r_beyond_float_range_raises_validation_error, and the property test `test_any_non_negative_q_gives_a_bounded_p_or_validation_error` (repro pinned)
- **Fix:** `_pair_sinc_sums` refuses a block where max(q) max(r) is not finite, with a `ValidationError` naming the largest q ("overflow").

## D-331 — `reciprocal_shells` allocated the mode grid for a huge `k_max`: its mode count overflowed int64
- **Found:** 2026-12-13, while working on WP11 (`wp11-cli`): CI on PR #69 was killed inside `tests/test_cli.py` (ubuntu: "the runner has received a shutdown signal"; macOS: exit 137, SIGKILL)
- **Status:** fixed
- **Where:** src/polyequil/reciprocal.py (`reciprocal_shells`, the `MAX_DIRECT_MODES` guard)
- **Symptom:** the guard estimated the mode count as the int64 product `prod(2 n_max + 1)`, which wraps negative once it passes 2^63 (k_max of about 1e6 in a box of side 6 to 8), so the guard passed and `_half_space_modes` built the grid. On macOS NumPy refused the meshgrid after about 3.3 GB of aranges ("broadcast dimensions too large", a ValueError rather than the documented ValidationError); on the Linux runners, which overcommit memory, the process was killed by the OOM killer. `polyequil diagnose --k-fit 1e9` (the CLI test of a failure after the options, `test_regression_runtime_failures_exit_1_without_the_usage`) reached it through `small_k_limit` and `structure_factor`.
- **Repro:** `reciprocal_shells(Box(np.zeros(3), np.array([6.0, 7.0, 8.0])), 1e6, include_zero=True)`: ValueError after allocating (expected ValidationError "needs ~... modes"); `np.prod` of the extents is -7.6e18.
- **Impact:** any caller of `reciprocal_shells` (`structure_factor`, `orientational_structure_factor`, `small_k_limit`) with a k_max far beyond any physical use; no result was wrong, but the process could be killed instead of getting the documented error. It took down the whole CI job, not just the one test.
- **Regression test:** tests/test_reciprocal.py::test_regression_D331_a_huge_k_max_is_refused_before_allocating, and the property test test_every_k_max_beyond_the_mode_limit_is_refused (k_max from 1e3 to 1e300, `@example` k_max = 1e6 and 1e9)
- **Fix:** count the modes in floats, which saturate at inf, with overflow warnings silenced for that count, and convert the extents to int64 only after the guard.

## D-340 — the D-102 image-flag property test draws -2^31, a valid int32, as a bad flag
- **Found:** 2026-12-13, by CI on PR #61 (all four test jobs), reported by the coordinator
- **Status:** fixed
- **Where:** tests/test_lammps.py (`test_any_image_flag_that_is_no_int32_is_a_format_error`, its out-of-range strategy)
- **Symptom:** the strategy built out-of-range flags as `sign * v` with `v >= 2^31`; on the negative side `v = 2^31` gives -2^31, the int32 minimum, which `iter_dump` rightly accepts, so the test failed with "DID NOT RAISE FormatError". The int32 range is asymmetric and the strategy treated it as symmetric.
- **Repro:** Hypothesis counterexample `row=0, column=3, value=-2147483648.0`.
- **Impact:** test only: a flaky red CI on PR #61; the reader was correct.
- **Regression test:** tests/test_lammps.py::test_regression_D340_the_int32_minimum_is_a_valid_image_flag (property over every int32 flag, with -2^31 and 2^31 - 1 pinned by `@example`; it also checks the strategy's helper never returns an int32), seen failing against the old `sign * (2^31 + excess)`
- **Fix:** the out-of-range values come from `_beyond_int32`: at least 2^31 above, at most -2^31 - 1 below; the non-finite and fractional cases are unchanged.

## D-341 — the standard error of the centred S_Q(0) is low by sqrt((M - 2) / (M - 1)), and zero at M = 2
- **Found:** 2026-12-13, Stage 2 science review (C1), confirmed while working on WP15
- **Status:** fixed
- **Where:** src/polyequil/indices.py (`centred_orientational_fluctuation`)
- **Symptom:** the M per-replica contributions share the slice mean <q>, so they are negatively correlated and their sample spread understates the error of their mean. The returned `standard_error` (spread / sqrt(M)), which `estimate_from` hands to `orientational_index`, was low by sqrt((M - 2) / (M - 1)): 29 % at M = 3, 18 % at M = 4, 3.5 % at M = 16. The docstring said "a few percent low for M near 16". At M = 2 both contributions are equal, so the error was about 1e-17 and an absolute X_Q got a zero error bar (hard rule 5). The paired path (`artifact_response/analysis.py`, `power_analysis/analysis.py`) already corrected its own error (D-085) from the contributions alone and was not affected.
- **Repro:** Gaussian order tensors, 100 000 slices of M = 4 replicas: rms of `standard_error` / std of `mean` over slices = 0.816 (expected 1).
- **Impact:** every absolute X_Q from `centred_orientational_fluctuation` -> `estimate_from` -> `orientational_index`: error bars too small, coverage of a nominal 95 % t interval 0.87–0.93 at M = 3–16; a zero error at M = 2. Paired detection unaffected. The fix makes the squared error unbiased (exactly, for Gaussian q), not the interval nominal: with it the same interval covers 0.918, 0.913, 0.923, 0.933 at M = 3, 4, 8, 16, because the estimate is a scaled chi-squared (design §7.4).
- **Regression test:** tests/test_indices.py::test_regression_D341_centred_sq_error_is_unbiased_at_small_m (M = 3, 4, 8, 16) and ::test_regression_D341_centred_fluctuation_refuses_two_replicas; property test ::test_centred_fluctuation_error_is_the_spread_of_its_mean (`@example(3, 3)`); the paired path's error against a Monte Carlo of its own spread, tests/test_artifact_response_analysis.py::test_the_paired_centred_s_q0_error_is_corrected_exactly_once
- **Fix:** `standard_deviation` and `standard_error` are multiplied by sqrt((M - 1) / (M - 2)) (`conventions.S_Q_CENTRED_ERROR`), and M = 2 raises `ValidationError`. The contributions are computed by `indices._centred_contributions`, which the two paired paths now call directly, so the factor is applied once on each path (`indices._centred_error_factor`, shared by all three).

## D-342 — the order tensor is normalized two ways, neither taken from conventions.py
- **Found:** 2026-12-13, Stage 2 science review (C5), confirmed while working on WP15
- **Status:** fixed
- **Where:** src/polyequil/observables/structure.py (`order_tensor`: `<u u> - I/3`); src/polyequil/melts/cell/build_melt.py (`bond_order_tensor`: `<(3 u u - I) / 2>`)
- **Symptom:** one quantity, the order tensor of unit segment vectors, in two normalizations (q and the Saupe tensor S = (3/2) q), each written inline. The factor 3/2 is applied where they meet (`conventions.AXIAL_ORDER`, `field.mean_p2`), so no number is wrong, but hard rule 3 asks for one definition per convention. They are one convention, not two quantities: S is q scaled to give <P2(u.n)> along n.
- **Repro:** read the two functions.
- **Impact:** none on results; a reader could mix the two (a factor 3/2).
- **Regression test:** tests/test_structure.py::test_regression_D342_order_tensors_are_one_convention_bit_for_bit (Hypothesis over chain frames: both tensors equal their former formulas bit for bit, S = 1.5 q, and `order_tensor` names its convention)
- **Fix:** `conventions.ORDER_TENSOR`, `ORDER_TENSOR_SAUPE` and `ORDER_TENSOR_P2_SCALE`; `bond_order_tensor` takes its scale from them with the same arithmetic, `order_tensor` records its normalization. `orientational_susceptibility/field.py` keeps a literal 1.5 because it runs inside LAMMPS without polyequil (noted at the convention).

## D-343 — the README overstates what zero indices show
- **Found:** 2026-12-13, Stage 2 science review (C6)
- **Status:** fixed
- **Where:** README.md (introduction and the example)
- **Symptom:** "tests whether a melt has reached equilibrium" and "both indices are zero in equilibrium" omit that zero indices are necessary, not sufficient, and that "zero" means within the error at a given number of replicas M; the example uses M = 3 without saying how coarse that error is.
- **Repro:** read README.md.
- **Impact:** documentation; a reader could take a null result at M = 3 as proof of equilibrium.
- **Regression test:** none (wording); the README doctests still run.
- **Fix:** the README says necessary-not-sufficient, states the resolution at a given M, and marks the example's M = 3 as a demonstration, not a test.

## D-344 — design §7.4 stored a tab and two line breaks inside its formulas
- **Found:** 2026-12-13, in review of WP15 (PR #71)
- **Status:** fixed
- **Where:** docs/design.md §7.4 (written by WP15); tests/test_docs.py (new guard)
- **Symptom:** the section was written through a Python string in which the LaTeX escapes `\t` and `\r` were interpreted: `$k\to0$` became `$k<TAB>o0$`, and `$N_{\rm seg}|\langle\mathsf q\rangle|^2$` was split over three lines at the two carriage returns (which prek's line-ending hook then made newlines). Sphinx `-W` does not catch either.
- **Repro:** `sed -n '249,252p' docs/design.md | cat -v` on 3bcaaf4.
- **Impact:** documentation only: two formulas rendered wrong in the design document.
- **Regression test:** tests/test_docs.py::test_regression_D344_docs_have_no_control_characters (every docs/**/*.md, read as bytes so a carriage return is seen; failed on the tab at design.md line 249 before the fix)
- **Fix:** both formulas restored; the test refuses any C0 control character or DEL other than the newline in the Markdown docs.

## D-345 — a pool's stop signal taken by another thread waits for the next result (the pooled-SIGINT test is flaky on macOS)
- **Found:** 2026-12-14, by CI on PR #70 (head e16dacc, macOS py3.13, CI attempt 1; passed on rerun), reported by the coordinator
- **Status:** fixed
- **Where:** src/polyequil/execution.py (`_execute_pooled`: `pending.pop(index).result()`), seen through tests/test_execution.py::test_sigint_of_a_pooled_run_raises_keyboard_interrupt
- **Symptom:** `assert run["gone"] and run["closed"]` failed (line 290, spawn): 15 s after SIGINT the pool's workers were alive or the child's output was still open. A Python signal handler runs in the main thread, and only when that thread runs Python again; the C handler in whichever thread the kernel picked only marks it pending. Linux delivers a signal sent to a process to its main thread if that thread does not block it; macOS may deliver it to any thread (here the executor's manager thread or the queue's feeder thread). The main thread was blocked in an untimed `Future.result()`, which a signal to another thread does not wake, so `_EndWorkersOnSignal` ran only when a task ended: after 120 s in the test, after a whole task in a real run. Not a fixed sleep in the test, which already polled with bounded deadlines: the code under test did not handle the signal.
- **Repro:** deterministic with `signal.pthread_kill` to a thread other than the main one while `execute` waits on two 20 s tasks: KeyboardInterrupt after 19.7 s, expected well under a second. The same in a bare `threading.Condition().wait(timeout=5)`: 0.31 s with the signal sent to the process (main thread on macOS here), 5.01 s with it sent to another thread. The CI failure did not recur in 15 local runs of the test (all 1.35 s, delivered to the main thread).
- **Impact:** on macOS, SIGINT or SIGTERM of a pooled evaluation could be handled only after the running task; the flaky red CI on PR #70. Linux (Della) is not affected. No wrong number.
- **Regression test:** `test_regression_D345_sigint_taken_by_another_thread_stops_the_pool_at_once` (SIGINT with the default handler to a non-main thread: handled within 5 s and no worker left; 19.7 s before the fix) and the property test `test_a_stop_signal_reaches_the_pool_whichever_thread_takes_it` over SIGINT and SIGTERM and the main or another thread (`@example(signum=SIGINT, receiver="other")`), tests/test_execution.py
- **Fix:** `_result` waits for a task's future at most `SIGNAL_POLL` = 0.1 s at a time (`concurrent.futures.wait` with a timeout), so the main thread runs a pending handler within 0.1 s whichever thread took the signal; the untimed wait it replaces was no better bounded. The test itself is unchanged: its bounded deadlines now hold.
- **Later (D-361, 2026-12-14):** the same mechanism on the workers' side also explains a worker alive after 15 s: in CI every worker carries coverage's SIGTERM handler (`sigterm = true`), which runs only in the worker's main thread. Reproduced under load with `--cov`: `test_regression_D237_a_returning_handler_gets_an_error_naming_the_signal` failed in 2 of 2 runs before D-361's fix. That fix (workers die of SIGTERM) covers it.

## D-346 — the melt driver stops only the processes it started, not their process groups
- **Found:** 2026-12-14, while fixing D-245 (the melt driver has its own copy of the stop); not a regression
- **Status:** fixed
- **Where:** src/polyequil/melts/driver.py (`_Session.call`, `_Session.on_signal`)
- **Symptom:** D-245's gap in `polyequil-kg` and the other melt commands: `_Session.call` starts each step (LAMMPS, the converters) in the command's process group, and `on_signal` terminates the direct child only. Ctrl-C reaches the whole terminal group, but SIGTERM passed on by a job script reaches the command alone, so the LAMMPS of a `--lammps` wrapper that does not `exec` keeps running; a child that ignores SIGTERM is never killed. Its main thread also waits in an untimed `Executor.map`, as in D-348.
- **Repro:** as D-245's, with `polyequil-kg --lammps "sh wrap.sh"` and a wrapper that runs `sleep 60` without `exec`: after SIGTERM to the command the sleep is still in `ps`.
- **Impact:** an orphaned LAMMPS that may still write a replica the next invocation resumes; SLURM's cgroup ends it at the job's end.
- **Regression test:** `test_regression_D346_a_wrappers_lammps_stops_with_the_melt_command` (the toy model's command as a process, its LAMMPS a Python wrapper that starts a sleeping grandchild without `exec`; after SIGTERM to the command the grandchild was alive, which fails on the code before the fix) and the property test `test_every_stop_signal_ends_the_melt_commands_runs` over `STOP_SIGNALS` and a wrapper that ignores them (killed after a 0.5 s grace), with the repro and the escalation pinned by `@example`; for the deadlock, `test_regression_D346_a_stop_while_the_locks_are_removed_does_not_hang` (the command raises the signal inside `unlock` with the guard held; it hung for the 30 s timeout before the fix) and the property test `test_every_stop_signal_in_unlock_exits` (`@example(signum=SIGTERM)`), tests/test_melts_driver.py
- **Fix:** the melt driver shares `polyequil._run`'s stop rather than copying it. `_run` factors it into `start_run` (a child in a session of its own, listed under the RLock guard unless a stop came), `wait_run` and `stop_runs` (the first signal records the running children, every signal goes to their process groups with `os.killpg`), which `run_lammps` and `_on_stop` now use too. `stop_on_sigterm` takes the handler to install (`_on_stop` by default), and `map_runs` reaps the stopped groups (wait, SIGKILL after `STOP_GRACE` = 10 s) while it waits for its results when the handler returned. `_Session.call` starts its children through `start_run`; `_Session.on_signal` records the signal, sets the session's stop flag (only on the first signal, so a later one that interrupts `Event.set` does not wait for the event's lock), passes the signal on with `stop_runs` and returns, as before, so the threads wind down and main removes the lock files; it takes no lock the main thread may hold. `main` runs under `stop_on_sigterm(handler=session.on_signal)` with the lock files removed inside it, and the two pools run through `map_runs` (bounded waits, D-345). Behaviour changes, in docs/api.md and the driver's guide: SIGHUP and SIGQUIT now stop the melt commands too (exit 129, 131), a child still alive 10 s after the signal is killed, and a stop signal ignored when the command starts stays ignored (before, SIGINT and SIGTERM were handled even then).
- **Also (review of #74, S3, 2026-12-14):** `_Session.on_signal` takes `_Session.guard`, a `threading.Lock` (src/polyequil/melts/driver.py:519-520, 561), and `main`'s `finally` calls `session.unlock()` (line 841), which takes the same lock in the main thread while the handlers are still installed: a SIGTERM or SIGINT in that window deadlocks the command on itself. Not introduced by #74; the shared stop (an RLock, a handler that takes no lock the main thread may hold) removes it.

## D-347 — an Exception raised by a signal handler while a pooled run waits is reported as the task's failure
- **Found:** 2026-12-14, while writing the D-345 property test; not a regression
- **Status:** fixed
- **Where:** src/polyequil/execution.py (`_execute_pooled`: `except Exception` around the wait for a result)
- **Symptom:** a handler that raises an `Exception` subclass (the usual SIGALRM timeout idiom, `raise TimeoutError`) while the main thread waits for task i comes out as `EnsembleError("task i failed: ...", task_indices=(i,))`, blaming a task that did not fail. SystemExit and KeyboardInterrupt are not caught, so the package's commands and Ctrl-C are not affected.
- **Repro:** a SIGTERM handler that raises `RuntimeError("stop")`, then `execute(ExecutionPolicy("outer", total_cpus=2), time.sleep, [20.0, 20.0])` and SIGTERM: `EnsembleError: task 0 failed: stop`.
- **Impact:** a misleading error message and task index; no wrong number.
- **Regression test:** `test_regression_D347_a_handlers_exception_is_not_reported_as_a_task_failure` (the repro: RuntimeError("stop") from a SIGTERM handler while two 20 s tasks run; EnsembleError before the fix) and the property test `test_any_exception_from_a_stop_handler_propagates_unchanged` over the handler's exception (RuntimeError, TimeoutError, ValueError, an Exception subclass), SIGINT and SIGTERM, and the main or another thread (`@example(error=RuntimeError, signum=SIGTERM, receiver="main")`), tests/test_execution.py
- **Fix:** as proposed: `_execute_pooled` waits for the future (`_wait_done`, D-345's bounded loop, factored out of `_result`) outside the `try` that turns a task's exception into `_task_failure`, and takes only `future.result()` inside it; a broken pool raised by `submit()` or `result()` is still reported as before. Fixed in `wp4-melt-driver-stop` (#75).
- **Later (review of #75):** two consequences. An Exception other than `BrokenProcessPool` from `pool.submit()` used to be wrapped as "task i failed" and now propagates unchanged; it was never the task's failure (N5). A residual window is left: a handler's Exception raised inside `future.result()` itself, a few bytecodes after the wait, is still reported as the task's failure (N4); not worth code.

## D-348 — a command's stop signal taken by a thread that runs LAMMPS waits for a run to end
- **Found:** 2026-12-14, while analysing D-345; not a regression
- **Status:** fixed
- **Where:** src/polyequil/{orientational_susceptibility,isothermal_compressibility,power_analysis,artifact_response}/driver.py (`list(pool.map(...))` in the main thread)
- **Symptom:** D-345's mechanism in the four commands that run LAMMPS: the main thread waits in `Executor.map`'s untimed `Future.result()`, so a SIGTERM the kernel delivered to a worker thread (macOS may) was handled, and the runs stopped, only when a LAMMPS run ended, hours later. `test_every_command_stops_its_lammps_runs_on_sigterm` could have flaked as D-345's test did.
- **Repro:** `Executor.map` over items that block, `signal.pthread_kill(worker, SIGTERM)` from a worker: the handler runs only when the item ends (20 s in the test), expected well under a second.
- **Impact:** on macOS the stop of D-125 and D-245 could wait for the end of a run; Linux is not affected.
- **Regression test:** `test_regression_D348_a_sigterm_a_worker_thread_took_stops_the_command` and the property test `test_a_stop_reaches_the_main_thread_and_cancels_what_is_queued` over the receiving thread, the number of threads and of queued items (`@example(receiver="worker", jobs=1, queued=1)`), tests/test_run.py
- **Fix:** `polyequil._run.map_runs`, now the one copy of the four commands' thread pool: it submits every item, waits for each result with `polyequil.execution._result` (D-345's bounded wait) and cancels the items not started when the main thread raises, as `Executor.map` does.

## D-349 — the stop handler started a thread, which can hang the command on Python 3.11 and 3.12
- **Found:** 2026-12-14, review of PR #74 (R1), reproduced by the reviewer with `probe_shutdown_lock.py`
- **Status:** fixed
- **Where:** src/polyequil/_run.py (`_on_stop`, as first written in #74: `threading.Thread(...).start()` inside the signal handler)
- **Symptom:** on 3.11 and 3.12 a new thread's bootstrap takes `threading._shutdown_locks_lock`, and `Thread.start()` waits for it. The main thread holds that plain lock for a few bytecodes in `Thread._stop()`, which every `join()` of an ended thread calls (the end of each `map_runs`, a process pool's shutdown). A stop signal handled in that window hung the command for good, before any SIGKILL escalation. 3.13 is not affected.
- **Repro:** under 3.11, hold `threading._shutdown_locks_lock` inside `stop_on_sigterm()` and send SIGTERM: the main thread waits in `Thread.start()` forever (expected: exit 143).
- **Impact:** a command that never exits, its runs stopped but not reaped, on two of the three supported Python versions; the window is microseconds per join, so rare.
- **Regression test:** `test_regression_D349_a_stop_inside_a_threads_join_does_not_hang` (a child process holds the lock and signals itself; it must exit 143 within 20 s; seen hanging under the py3.11 venv before the fix) and the property test `test_every_stop_signal_exits_while_a_join_holds_the_shutdown_lock` over `STOP_SIGNALS` (`@example(signum=SIGTERM)`), tests/test_run.py
- **Fix:** the handler starts no thread: it records the stopped runs and raises. The wait for their groups and the SIGKILL after the grace period run inline in the main thread (`_reap_stopped`), from the `finally` of `map_runs` (before its pool waits for the threads) and of `stop_on_sigterm`, once per stop.

## D-360 — the benchmark smoke test left the package logger configured, hiding later tests' records
- **Found:** 2026-12-14, CI of PR #73 (ubuntu py3.12 and py3.13)
- **Status:** fixed
- **Where:** benchmarks/bench_kernels.py (`profile_diagnose`); tests/conftest.py (`_restore_package_logger`, D-292) does not cover module-scoped fixtures
- **Symptom:** `tests/test_logging.py::test_library_records_reach_the_log_capture` failed: no `polyequil.ensemble` record reached `caplog`. `--profile` runs `polyequil diagnose` in process through `cli.main`, which calls `configure_logging(0)` and sets the `polyequil` logger to WARNING with a stderr handler. The smoke test runs `--profile` in a module-scoped fixture, which is set up before the function-scoped D-292 fixture takes its snapshot, so that fixture restored the configured state rather than the original one. Every later test lost the library's DEBUG and INFO records.
- **Repro:** `pytest benchmarks tests/test_benchmarks.py tests/test_logging.py` (the CI order): 1 failed, 113 passed.
- **Impact:** tests and debugging only; no number is affected. A user who calls `main(["--profile"])` from Python also had the package logger reconfigured.
- **Regression test:** tests/test_benchmarks.py::test_regression_D360_profile_leaves_the_package_logger_as_it_was, plus the property test test_profile_restores_any_package_logger_state (level and propagate drawn, `@example` the default state)
- **Fix:** `profile_diagnose` saves the level, handlers and propagate flag of the `polyequil` logger and restores them after the command, so the harness leaves its caller's logging as it found it. The repro order now gives 116 passed.

## D-361 — a pool worker with a SIGTERM handler in Python outlives terminate(), and the pool's join hangs
- **Found:** 2026-12-14, CI on PR #74 (head 60c7455, macOS py3.13): the job printed nothing after `tests/test_examples.py` for 80 min, until it was cancelled; cleanup ended three orphan Python processes. Reported by the coordinator.
- **Status:** fixed
- **Where:** src/polyequil/execution.py (`_initialize_worker`); seen through tests/test_execution.py (`test_worker_death_names_candidate_tasks`, the D-237 and D-345 signal tests) and tests/test_ensemble.py (`fx.exits_at_step`)
- **Symptom:** the pool and its guard end workers with SIGTERM (`Process.terminate`): a broken pool, when a worker dies, terminates the others and joins them; `_EndWorkersOnSignal` terminates them on a stop signal. CI runs the tests with coverage's `sigterm = true` and `patch = ["subprocess"]`, so every spawned worker has coverage's SIGTERM handler, a Python handler. A Python handler runs only when the main thread runs Python. macOS may deliver the signal to the worker's parent-watch thread, and then a worker whose main thread waits in C (idle on the call queue) never runs the handler and never dies. The executor's manager thread then joins it forever, and so does the main thread in `shutdown(wait=True)`. A busy worker lived until its task ended, so the D-237 test saw it alive after 15 s.
- **Repro:** deterministic. Install a Python SIGTERM handler through `sitecustomize`, as coverage's start-up does. A task blocks SIGTERM in the worker's main thread (`pthread_sigmask`), as if the kernel had picked another thread, and the last task `os._exit`s. The broken pool hung for more than 60 s (expected: EnsembleError within seconds). Under load with `--hypothesis-profile=ci --cov`, on the efficiency cores with 8 `yes` loops, `tests/test_examples.py tests/test_execution.py` failed the D-237 test in 2 of 2 runs before the fix.
- **Impact:** a CI job that never ends, and flaky signal tests on macOS. A command whose pool runs a worker with an inherited Python SIGTERM handler could hang on a broken pool or a stop signal. Without such a handler, SIGTERM's default action ends the worker whatever thread gets the signal.
- **Regression test:** `test_regression_D361_a_broken_pool_ends_a_worker_whose_main_thread_blocks_sigterm` (a child process bounded by a 60 s timeout, killed with its process group). It hung before the fix and passes after it. The property test `test_no_broken_pool_waits_for_a_worker_that_handles_sigterm_in_python` runs over spawn and forkserver and the task that kills its worker (`@example(start_method="spawn", last=7)`). Both are in tests/test_execution.py.
- **Fix:** `_initialize_worker` gives SIGTERM its default action back, so a worker dies of it whatever thread the kernel picks. A worker ended by SIGTERM no longer saves its coverage data; one that exits normally still does. New guarantee: pytest's `faulthandler_timeout = 300` (pyproject.toml, docs/dev/testing.md §2) dumps every thread's traceback for a test that runs past 300 s, so a future hang shows where it waits.

## D-362 — a stop handler's message to stderr raises RuntimeError into the main thread when that thread was writing to stderr
- **Found:** 2026-12-14, while fixing D-346 (wp4-melt-driver-stop); not a regression
- **Status:** fixed
- **Where:** src/polyequil/melts/driver.py (`_Session.on_signal`: `print(..., file=sys.stderr)`), src/polyequil/_run.py (`_on_stop`: `_LOG.warning`)
- **Symptom:** a Python signal handler runs in the main thread between two bytecodes, also inside a write the main thread is making to `sys.stderr` (a logged warning, a progress line). The handler's own write then re-enters the stream's `BufferedWriter`, which refuses it with `RuntimeError: reentrant call inside <_io.BufferedWriter name='<stderr>'>`. The print raises it at once; logging catches it in `emit`, but `Handler.handleError` writes to the same stream and catches only OSError, so it escapes there. The RuntimeError leaves the handler and replaces the stop: `_on_stop` never raises SystemExit(128 + signal), and the command ends with a traceback and status 1 (the runs have already been signalled, and the reap in `map_runs` and `stop_on_sigterm` still runs).
- **Repro:** a probe in which the main thread writes 5 kB lines to stderr while another thread sends SIGUSR1, whose handler prints to stderr: 325 RuntimeErrors in 2000 signals; the same with `logging.getLogger().warning` in the handler: 326. Deterministic: a raw stream under `sys.stderr` whose `write` raises the stop signal, inside `stop_on_sigterm`.
- **Impact:** a stop signal that lands while the main thread writes to stderr exits 1 with a traceback instead of 128 + signal; for the melt driver, an exception at an arbitrary point of the main thread. Rare (the main thread mostly waits); no wrong number.
- **Regression test:** `test_regression_D362_a_stop_inside_a_write_to_stderr_still_exits` for `_on_stop` (logging configured as in every command) and for the melt driver's handler (a script whose raw stream under `sys.stderr` raises SIGTERM inside the main thread's write: exit 1 before the fix, 143 after) and the property test `test_every_stop_signal_inside_a_write_to_stderr_exits` over `STOP_SIGNALS` and both handlers (`@example(signum=SIGTERM, which="melt")`), tests/test_run.py
- **Fix:** `polyequil._run.stop_message`, through which both handlers write their message: a RuntimeError from the write is suppressed with the message, so the stop goes on and the exit status stays 128 + signal. It drops any RuntimeError `say` raises, not only the reentrant write (review of #75, N3); `say` does nothing but the write, so nothing else is swallowed today. D-363 widened it to OSError and ValueError. Fixed in `wp4-melt-driver-stop` (#75).

## D-363 — the melt handler's message raises OSError into the main thread when stderr is dead (SIGHUP of a closed terminal)
- **Found:** 2026-12-14, review of PR #75 (R1), reproduced by the reviewer (`drive_oserror.py`, py3.13 and py3.11)
- **Status:** fixed
- **Where:** src/polyequil/_run.py (`stop_message`: `contextlib.suppress(RuntimeError)`), used by src/polyequil/melts/driver.py (`_Session.on_signal`: `print(..., file=sys.stderr, flush=True)`)
- **Symptom:** D-362's fix drops only RuntimeError. A write to a terminal whose master is closed gives EIO, one to a pipe whose reader is gone EPIPE (BrokenPipeError), and one to a closed file object ValueError; each leaves the handler at an arbitrary point of the main thread. #75 makes the melt commands handle SIGHUP, and a hangup is exactly when stderr is a dead terminal. The stop itself happens (`stop_runs` runs before the message, and `map_runs` reaps), but the command ends with a traceback instead of 128 + signal, and an exception inside `unlock()`'s loop leaves the remaining `.lock` files behind. The commands' handler (`_on_stop`) is not affected: logging swallows OSError.
- **Repro:** a melt-like main under `stop_on_sigterm(handler=session.on_signal)` in `map_runs`, stderr a pty whose master is closed, then SIGHUP: `OSError(5, 'Input/output error')` in the main thread; stderr a pipe whose reader is closed, then SIGTERM: `BrokenPipeError(32)`.
- **Impact:** a hung-up melt command exits with a traceback, and may leave `.lock` files that make the next invocation skip those replicas.
- **Regression test:** `test_regression_D363_a_hangup_with_a_dead_terminal_is_only_a_stop` (a raw stream under `sys.stderr` whose `write` raises OSError(EIO), the melt handler, SIGHUP: `OSError(5, 'Input/output error')` came out of the block before the fix) and the property test `test_every_stop_signal_with_a_dead_stderr_is_only_a_stop` over `STOP_SIGNALS` and EIO, EPIPE and a closed file (`@example(signum=SIGHUP, kind="eio")`), tests/test_run.py. They assert on what comes out of the block, not on the exit status: Python may exit 120 when it cannot flush a dead stderr.
- **Fix:** `stop_message` suppresses `(RuntimeError, OSError, ValueError)`, and its docstring says so. Fixed in `wp4-melt-driver-stop` (#75).

## D-364 — no SIGKILL escalation when a stop whose handler returns comes after a worker of map_runs raised
- **Found:** 2026-12-14, review of PR #75 (S1), reproduced by the reviewer (`probe_gap.py`, py3.13 and py3.11)
- **Status:** fixed
- **Where:** src/polyequil/_run.py (`map_runs`: the `finally`, then the pool's exit)
- **Symptom:** with a returning handler (the melt driver's) the escalation lives in `_wait_done(future, _reap_stopped)`. When `work` raises, the main thread leaves that loop, the `finally`'s `_reap_stopped()` finds no stop yet, and the `ThreadPoolExecutor` exit waits in an untimed join. A stop signal handled there is passed on, but a group that ignores it is not killed until it ends by itself; on macOS the signal may even wait for that (D-345's latency).
- **Repro:** item 0 raises ValueError after 0.5 s, item 1 runs a child that ignores SIGTERM for 25 s, grace 0.5 s, SIGTERM 1.5 s after the raise: the block was left 23.0 s after the signal, expected about 0.5 s.
- **Impact:** needs two faults (a replica raising, e.g. a full disk, and a child that ignores the signal); the command then outlives its stop by the child's own run time. New with the returning handler: with `_on_stop` the SystemExit leaves the join and `stop_on_sigterm` reaps.
- **Regression test:** `test_regression_D364_a_stop_after_a_workers_exception_still_kills` (the reviewer's probe in a child process: item 0 raises, item 1 runs a child that ignores the stop signals for 25 s, grace 0.5 s; the block was left 24 s after the signal before the fix) and the property test `test_every_stop_after_a_workers_exception_is_bounded` over `STOP_SIGNALS` and both handlers (`@example(signum=SIGTERM, which="melt")`), tests/test_run.py. A first version of the fix failed it for `_on_stop`: its SystemExit left the new wait before the reap, and the pool's exit then joined for 24 s; the reap now sits in an inner `finally`.
- **Fix:** after the `cancel()` loop, `map_runs`' `finally` waits for the futures with `_wait_done(future, _reap_stopped)`, as the pool's exit would wait for the threads, and then reaps in a `finally` of its own, so a stop signal that comes now is reaped whether its handler returns or raises. Fixed in `wp4-melt-driver-stop` (#75).

## D-365 — complex NumPy scalars pass the real-number checks that test `np.number`
- **Found:** 2026-12-14, while consolidating the validation helpers (D12, `wp0-validation-helpers`)
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/analysis.py (`_positive`), src/polyequil/power_analysis/estimate.py (`_number`), src/polyequil/power_analysis/parents.py (`check_parent_window`), src/polyequil/observables/autocorrelation.py (`_input`, `_window_factor`, `_check_scalars`)
- **Symptom:** these checks accept `isinstance(value, int | float | np.number)`, and `np.number` includes `np.complexfloating`. `float()` then drops the imaginary part with only a ComplexWarning, or a later `> 0` raises a bare TypeError.
- **Repro:** `check_parent_window((np.complex128(2+5j), 20000))` returns `(2.0, 20000.0)`; `estimate.window_variance(1.0, np.complex128(2+5j), 2.0)` uses tau = 2; `autocorrelation_time(x, window=np.complex128(5+1j))` uses W = 5; `autocorrelation_time(x, spacing=np.complex128(2+5j))` raises TypeError. Expected: ValidationError naming the value.
- **Impact:** inputs only; a complex number from a NumPy computation would be used as its real part without an error. No stored result is affected.
- **Regression test:** tests/test_validation.py::test_regression_D365_complex_numpy_scalars_are_not_real_numbers, plus the property test test_no_complex_numpy_scalar_passes_a_real_number_check (`@example(np.complex128(2 + 5j))`)
- **Fix:** `polyequil._validation.is_real` accepts NumPy integer and floating scalars only, not `np.number`; the five checks call it (directly or through `positive_real`), so a complex scalar gets the check's own ValidationError.

## D-366 — an int beyond the float range raises a bare OverflowError or TypeError in the positive-number checks
- **Found:** 2026-12-14, while consolidating the validation helpers (D12)
- **Status:** fixed
- **Where:** src/polyequil/power_analysis/analysis.py (`_positive`), src/polyequil/power_analysis/estimate.py (`_number`), src/polyequil/observables/autocorrelation.py (`_input`, `_window_factor`, `_check_scalars`), src/polyequil/observables/extrapolation.py (k_fit), src/polyequil/artifact_response/analysis.py (`z`, `r_max`, `k_fit`), src/polyequil/artifact_response/driver.py (amplitude)
- **Symptom:** `float(10**400)` raises OverflowError and `np.isfinite(10**400)` raises TypeError, so these checks end in a bare exception rather than ValidationError (the D-205 rule: an int beyond the float range is not finite). `0 < 10**400 < math.inf` is True, so the artifact z and amplitude checks pass it and fail later.
- **Repro:** `estimate.window_variance(1.0, 10**400, 2.0)` and `analysis.production_grid(production=10**400)` raise OverflowError; `autocorrelation_time(x, spacing=10**400)` raises TypeError. Expected: ValidationError saying the value must be finite.
- **Impact:** error type only; no number is affected.
- **Regression test:** tests/test_validation.py::test_regression_D366_an_int_beyond_the_float_range_is_not_finite, plus the property test test_every_int_beyond_the_float_range_is_refused_as_not_finite (`@example(10**400)`)
- **Fix:** `polyequil._validation.positive_real` treats an OverflowError from `float()` as infinity (the D-205 rule), and the remaining checks that convert themselves (`estimate._number`, `check_parent_window`) do the same; every listed site raises ValidationError.

## D-367 — three array checks let NumPy coerce or refuse the input itself
- **Found:** 2026-12-14, while consolidating the validation helpers (D12)
- **Status:** fixed
- **Where:** src/polyequil/isothermal_compressibility/fluctuation.py (`_positive`, used by `compare_with_response`); src/polyequil/artifact_response/analysis.py (`_real`, used by `paired_detection` and `paired_vector_detection`); src/polyequil/artifact_response/vector.py (`_differences`, used by `max_abs_t` and `sign_flip_critical`)
- **Symptom:** `fluctuation._positive` converts with `np.asarray(values, dtype=np.float64)`: booleans become 1.0 and are accepted, numeric strings are parsed, other strings and ragged lists raise NumPy's bare ValueError. The artifact `_real` and `_differences` call `np.asarray` without the guard the other copies of `_real` have (D-007), so a ragged branch or difference array raises a bare ValueError.
- **Repro:** `compare_with_response([True, True], [0.05, 0.06])` returns a check; `compare_with_response(["a", "b"], [0.05, 0.06])` raises ValueError; `paired_detection([[[1.0]]], [[1.0], [1.0, 2.0]], [[1.0]], [0.5])` and `max_abs_t([[[1.0], [2.0]], [[1.0]]])` raise ValueError. Expected: ValidationError ("... must be real numbers").
- **Impact:** inputs only; a list of booleans was compared as kappa values of 1. Since the fix `compare_with_response` also refuses what NumPy converted before: object-dtype input (ints of 2**64 or more, lists of `Fraction` or `Decimal`); and for a non-numeric scalar or `[None]` the message is now "... must be real numbers" rather than "must be 1-D" or "must be finite".
- **Regression test:** tests/test_isothermal_compressibility_fluctuation.py::test_regression_D367_kappa_values_must_be_real_numbers and tests/test_artifact_response_analysis.py::test_regression_D367_ragged_branches_raise_validation_error and tests/test_artifact_response_vector.py::test_regression_D367_ragged_differences_raise_validation_error, plus the property tests test_compare_with_response_refuses_what_is_not_real_numbers (`@example([True, True])`) test_ragged_amplitudes_raise_validation_error and test_ragged_differences_are_refused_by_both_entry_points (each `@example(1)`)
- **Fix:** `fluctuation._positive` converts through `polyequil._validation.real_array`; the artifact `_real` and `_differences` catch NumPy's conversion error and refuse the input as dtype object, with their own messages.

## D-368 — the axis checks accept a float equal to 0, 1 or 2
- **Found:** 2026-12-14, while consolidating the validation helpers (D12)
- **Status:** fixed
- **Where:** src/polyequil/melts/cell/affine.py (`_check_axis`), src/polyequil/power_analysis/analysis.py (`check_options`), src/polyequil/artifact_response/analysis.py (`AnalysedSet.__post_init__`, `_check_sizes`)
- **Symptom:** `isinstance(axis, bool) or axis not in (0, 1, 2)` refuses bools but lets `1.0` through, since `1.0 in (0, 1, 2)`. In affine the axis then indexes an array and NumPy raises a bare IndexError.
- **Repro:** `affine.stretch_factors(0.1, axis=1.0)` raises IndexError; `check_options(windows=[(1, 10)], replicas=[8, 16], axis=1.0)` and `AnalysedSet(..., axis=1.0)` accept it. Expected: ValidationError "axis must be 0, 1 or 2, got 1.0".
- **Impact:** inputs only.
- **Regression test:** tests/test_melts_affine.py::test_regression_D368_axis_must_be_an_int, plus the property test test_stretch_factors_refuse_an_axis_that_is_not_an_int (`@example(1.0)`)
- **Fix:** each axis check calls `is_int(axis)` before the membership test, keeping its message. Besides floats equal to 0, 1 or 2, this also refuses `np.True_` and `np.False_` (accepted before, since `np.bool_` is not a `bool`), the int arrays `np.array(1)` and `np.array([1])`, and `Fraction`, `Decimal` or complex values equal to an axis. `check_options`, `AnalysedSet` and the manifest check (`_check_sizes`) have their own regression and property tests: tests/test_power_analysis_analysis.py::test_regression_D368_check_options_axis_must_be_an_int and tests/test_artifact_response_analysis.py::test_regression_D368_an_analysed_set_and_a_manifest_need_an_int_axis, with test_check_options_refuses_an_axis_that_is_not_an_int and test_an_analysed_set_refuses_an_axis_that_is_not_an_int (strategy `non_integer_axes`).

## D-369 — `TimeResolvedResult` does not check that `replica_count` is an int
- **Found:** 2026-12-14, while consolidating the validation helpers (D12)
- **Status:** fixed
- **Where:** src/polyequil/ensemble.py (`TimeResolvedResult.__post_init__`)
- **Symptom:** the check `isinstance(self.replica_count, bool) or self.replica_count < 1` refuses bools only. A float count passes it (and reaches the later error checks), and a string or None raises a bare TypeError from `<`.
- **Repro:** `TimeResolvedResult(..., replica_count="2")` raises TypeError; `replica_count=2.0` with matching errors is accepted. Expected: ValidationError "replica_count must be a positive int".
- **Impact:** the public result type; results built by `TrajectoryEnsemble` always carry an int.
- **Regression test:** tests/test_ensemble.py::test_regression_D369_replica_count_must_be_an_int, plus the property test test_replica_count_refuses_every_non_integer (`@example(2.5)`, `@example(2.0)`)
- **Fix:** the check is `not is_int(self.replica_count) or self.replica_count < 1` (NumPy integers still accepted), keeping its message. It also refuses a 0-d int array, `np.array(2)`, which was accepted; and a float count that a later check refused before is now refused first, with "replica_count must be a positive int".

## D-370 — twelve more positive or finite checks raise a bare OverflowError or TypeError on an int beyond the float range
- **Found:** 2026-12-14, in the review of #76 (D12), by its differential probe
- **Status:** fixed
- **Where:** src/polyequil/artifact_response/_manifest.py (`branch_name`, `amplitude_key`); src/polyequil/artifact_response/analysis.py (`AnalysedSet.align_stretch`, `_amplitude`); src/polyequil/isothermal_compressibility/fluctuation.py (`_check_arguments`, temperature); src/polyequil/melts/runset.py (`_is_finite`, `_is_positive`); src/polyequil/observables/dynamics.py (`_checked_lags`); src/polyequil/observables/pair.py (`_checked_edges`, r_max); src/polyequil/reciprocal.py (`reciprocal_shells`, k_max); src/polyequil/orientational_susceptibility/driver.py (`round_strength`); src/polyequil/reference.py (`ReferenceSet`'s positive fields); src/polyequil/study/matrix.py (`_numbers`); src/polyequil/observables/relaxation.py (`_reference_exponent`)
- **Symptom:** the D-366 pattern at sites that D-366 did not touch: `math.isfinite(10**400)` and `float(10**400)` raise OverflowError, and `np.isfinite(10**400)` raises TypeError, so these checks end in a bare exception rather than ValidationError. Unchanged from main; not a regression of #76.
- **Repro:** `ReferenceSet` with `density=10**400` raised OverflowError (fixed); `reciprocal_shells(box, 10**400, include_zero=False)` raises TypeError; `round_strength(10**400)` raises OverflowError. Expected: ValidationError saying the value must be finite.
- **Impact:** error type only; no number is affected.
- **Regression test:** tests/test_reference.py::test_regression_D370_a_positive_field_beyond_the_float_range_is_not_finite, plus the property test test_every_positive_field_refuses_an_int_beyond_the_float_range (`@example(10**400, "density")`), for `ReferenceSet`; tests/test_validation.py::test_regression_D370_every_site_refuses_an_int_beyond_the_float_range (`±10**400` at the other eleven sites), plus the property test test_no_int_beyond_the_float_range_gets_past_a_finite_check (`@example(10**400)`, `@example(-(10**400))`)
- **Fix:** `ReferenceSet` calls `positive_real(value, f"{field} of {self.name}", numpy=False)`, whose message is the one it raised (#76). No helper fits the other eleven sites exactly, since their messages or rules differ, so each catches OverflowError where it converts and keeps its message (`wp0-validation-followups`). The `math.isfinite` sites treat the overflow as not finite. `amplitude_key` and `_amplitude` convert once and compare the float. The `np.isfinite` sites (lags, r_max, k_max) pass a Python int through `float()` first, which also fixes D-376. `runset._is_finite` returns False, so its callers raise their own ValidationError.

## D-371 — `is_int` and `is_real` accept `np.timedelta64`
- **Found:** 2026-12-14, in the review of #76 (D12), by its differential probe
- **Status:** fixed
- **Where:** src/polyequil/_validation.py (`is_int`, `is_real` with `numpy=True`), and with them every check that tested `np.integer` before
- **Symptom:** `np.timedelta64` subclasses `np.signedinteger`, so a timedelta passes as a NumPy integer. Every `np.integer` check on main already accepted it. Three sites that refused it before #76 accept it now, because they went from `np.number`-free checks to `is_real`: `_check_g_r` (r_max), `autocorrelation._window_factor` and `paired_vector_detection` (z).
- **Repro:** `is_int(np.timedelta64(2))` is True; `autocorrelation_time(x, window=np.timedelta64(5))` runs with W = 5. Expected: refused, since a duration with a unit is not a count or a reduced-unit number.
- **Impact:** inputs only; no caller passes a timedelta.
- **Regression test:** tests/test_validation.py::test_regression_D371_a_timedelta_is_not_a_number (`np.timedelta64(5, "s")` through `check_int`, `positive_real`, `check_bin_count` and the three public sites above), plus the property test test_no_numpy_duration_or_date_is_a_number (`@example(np.timedelta64(5, "s"))`, `@example(np.datetime64("2020-01-01"))`)
- **Fix:** `is_int` and `is_real` refuse `np.timedelta64` next to bool (`_validation._NOT_NUMBERS`), which fixes every caller at once. `np.datetime64` is not an `np.number` and was already refused; no other `np.generic` passes (`np.bool_`, `np.str_`, `np.bytes_`, `np.void` and `np.object_` are not `np.integer` or `np.floating`, and `np.longdouble` is a real float). Two checks that do not use `_validation` still accept a timedelta: D-378.

## D-372 — seven `int | float` checks have no bool exclusion
- **Found:** 2026-12-14, in the review of #76 (D12)
- **Status:** fixed
- **Where:** src/polyequil/artifacts.py:318 (max_bond); src/polyequil/power_analysis/analysis.py:904 (power) and :1212 (the frames' first time); src/polyequil/power_analysis/parents.py:422 (timestep); src/polyequil/artifact_response/estimate.py:197 (amplitude); src/polyequil/artifact_response/driver.py:667 and :701 (amplitude bounds)
- **Symptom:** `isinstance(x, int | float)` is True for `True`, so a bool passes as 1 where these checks need a real number.
- **Repro:** for example `isinstance(True, int | float) and True > 0.0` is True, so `max_bond=True` is accepted as 1.0.
- **Impact:** inputs only.
- **Regression test:** tests/test_validation.py::test_regression_D372_a_bool_is_not_a_real_number (max_bond, retained_amplitude, cap_per_step's speed and dt, long_bonds, the power, and the manifest's first time through `analyse`), plus tests/test_power_analysis_parents.py::test_regression_D372_a_bool_timestep_is_not_the_manifest_timestep, and the property test test_no_bool_passes_a_real_number_check (`@example(True)`)
- **Fix:** each check is `is_real(x, numpy=False)`, keeping its message. That is the old rule without the bool, so `np.float64` (a float subclass) is still taken and other NumPy scalars are still refused. `cap_per_step` calls `positive_real(value, name, numpy=False)` instead, since its message is exactly that one, which also fixes D-374 there. No bool reached two of the sites: the power, because True is 1 and lies outside (alpha, 1); and the parents' timestep, because `analyse` refuses a manifest timestep of True first, and `math.isclose` compares with a real production timestep. Their tests pin the refusal (the parents' test calls `_check_production` with a production at timestep 1).

## D-373 — `ScalingExponent` accepts `degrees_of_freedom=1.0`
- **Found:** 2026-12-14, in the review of #76 (D12)
- **Status:** fixed
- **Where:** src/polyequil/observables/relaxation.py (`ScalingExponent.__post_init__`)
- **Symptom:** the check `degrees_of_freedom != K - 2 or isinstance(degrees_of_freedom, bool)` refuses bools but takes a float equal to K - 2.
- **Repro:** a three-length `ScalingExponent` with `degrees_of_freedom=1.0` was built. Expected: ValidationError "degrees_of_freedom must be 1, got 1.0".
- **Impact:** the public result type; `relaxation_time_scaling` always passes an int.
- **Regression test:** tests/test_relaxation.py::test_regression_D373_degrees_of_freedom_must_be_an_int, plus the property test test_scaling_exponent_takes_only_the_int_k_minus_2 (`@example(1, True)`)
- **Fix:** the check is `not is_int(dof) or dof != K - 2`, keeping its message.

## D-374 — `max_bond` and `cap_per_step` raise a bare OverflowError on an int beyond the float range
- **Found:** 2026-12-14, while fixing D-372 (`wp0-validation-followups`), by the differential probe
- **Status:** fixed
- **Where:** src/polyequil/artifacts.py (`_bond_limit`, max_bond); src/polyequil/artifact_response/driver.py (`cap_per_step`, speed and dt)
- **Symptom:** the D-370 pattern at two D-372 sites that the D-370 list does not name. `10**400 > 0.0` and `0.0 < 10**400 < math.inf` are True for a Python int, so the check passes and the conversion after it (`float(max_bond)`, `speed * dt`) raises OverflowError.
- **Repro:** `cap_per_step(10**400, 0.005)` and `_bond_limit(frame, 10**400)` raise OverflowError. Expected: ValidationError, or for max_bond, the treatment it gives `inf`.
- **Impact:** error type only.
- **Regression test:** tests/test_validation.py::test_regression_D374_max_bond_and_the_speed_cap_beyond_the_float_range, plus the property test test_max_bond_and_speed_cap_take_an_int_beyond_floats_as_infinite (`@example(10**400)`, `@example(-(10**400))`)
- **Fix:** `cap_per_step` calls `positive_real(value, name, numpy=False)`, whose message is its own. `_bond_limit` takes an int beyond the float range as the infinity of its sign. It already accepts `inf` as no limit and refuses `-inf`.

## D-375 — `retained_amplitude` accepts an infinite amplitude or one beyond MAX_STRETCH unless the scale is the bond scale
- **Found:** 2026-12-14, while fixing D-372 (`wp0-validation-followups`)
- **Status:** open
- **Where:** src/polyequil/artifact_response/estimate.py (`retained_amplitude`)
- **Symptom:** the docstring says it raises ValidationError if `amplitude` "is not a positive finite number within `melts.cell.affine.MAX_STRETCH`", but the check is only `amplitude > 0.0`. Only the `align` bond scale reaches `isotropic_bond_order`, which refuses such a stretch.
- **Repro:** `retained_amplitude([0.21, 0.19, 0.2], [0.0, 0.0, 0.0], "stiffen", "angle", math.inf)` and `retained_amplitude(..., "align", "chain", 50.0)` return `Estimate(0.2, 0.0058)`. Expected: ValidationError, as for `("align", "bond", 50.0)`, which says "stretch must be finite with |stretch| <= 10, got 50.0".
- **Impact:** inputs only. The amplitude only scales the bond-scale result, so the other scales return the right number for an amplitude they should have refused.
- **Regression test:** none yet
- **Fix:** none yet. Fixing it narrows a public function's accepted inputs, which is outside D-372's bool-only change.

## D-376 — `np.isfinite` raises TypeError on an int beyond int64 that is still within the float range
- **Found:** 2026-12-14, while fixing D-370 (`wp0-validation-followups`)
- **Status:** fixed
- **Where:** src/polyequil/observables/dynamics.py (`_checked_lags`); src/polyequil/observables/pair.py (`_checked_edges`, r_max); src/polyequil/reciprocal.py (`reciprocal_shells`, k_max)
- **Symptom:** NumPy holds a Python int of 2**64 or more only as an object, and `np.isfinite` has no loop for objects. So `2**70`, which is finite and converts to a float exactly, raises a bare TypeError. This is the same TypeError as D-370's `10**400`, at the same three sites.
- **Repro:** `_checked_lags([1.0, 2**70])`, `_checked_edges(2**70, 4, box)` and `reciprocal_shells(box, 2**70, include_zero=False)` raise TypeError "ufunc 'isfinite' not supported". Expected: the lag is accepted as 1.18e21; r_max and k_max are refused by their range checks (more than half the box; too many modes).
- **Impact:** error type only, for absurd values.
- **Regression test:** tests/test_validation.py::test_regression_D376_an_int_beyond_int64_is_still_a_finite_number, plus the property test test_ints_beyond_int64_within_floats_pass_the_finite_checks (`@example(2**70)`)
- **Fix:** the three checks pass a Python int through `float()` before `np.isfinite` (with D-370's overflow guard), so such an int is judged like any other number. NumPy scalars, including `np.longdouble`, still go to `np.isfinite` unchanged.

## D-377 — more checks raise a bare error on an int beyond the float or index range
- **Found:** 2026-12-14, while fixing D-370 (`wp0-validation-followups`), by the differential probe
- **Status:** open
- **Where:** src/polyequil/ensemble.py (`TimeResolvedResult`, replica_count); src/polyequil/isothermal_compressibility/virial.py (`lammps_pressure` atoms, `_legendre`); src/polyequil/power_analysis/estimate.py (`critical_value`) and through it `power_analysis.analysis.check_options` (replicas); src/polyequil/topology.py (`pairs_at_separation`); src/polyequil/observables/structure.py (`segments`); src/polyequil/observables/pair.py, number_density.py and relaxation.py (`n_bins`, `n_beads`)
- **Symptom:** counts that pass an `is_int` check but are too large for what follows. `10**400` raises OverflowError ("int too large to convert to float", "cannot fit 'int' into an index-sized integer", "Python int too large to convert to C long"), TypeError ("ufunc 'stdtrit' not supported") or ValueError ("Maximum allowed size exceeded"). The D-370 list covers only positive-real and finite checks, not counts.
- **Repro:** `critical_value(10**400)` raises TypeError; `TimeResolvedResult(..., replica_count=10**400)` raises OverflowError; `density(frame, axis=0, n_bins=10**400)` raises ValueError. Expected: ValidationError naming the value.
- **Impact:** error type only, for absurd counts.
- **Regression test:** none yet
- **Fix:** none yet

## D-378 — two checks outside `_validation` still accept `np.timedelta64`
- **Found:** 2026-12-14, while fixing D-371 (`wp0-validation-followups`)
- **Status:** open
- **Where:** src/polyequil/orientational_susceptibility/field.py (`chain_segments`, segment_bonds: `isinstance(x, (int, np.integer))`); src/polyequil/orientational_susceptibility/native.py (`_checked_inputs`, strength: `numbers.Real`)
- **Symptom:** `np.timedelta64` subclasses `np.signedinteger`, which NumPy registers as `numbers.Integral`, so both checks take a duration as a number. D-371's fix is in `_validation`, which neither module uses: field.py keeps NumPy-only checks for the embedded LAMMPS interpreter, and native.py tests `numbers.Real`.
- **Repro:** `chain_segments([1, 1, 1, 2, 2], np.timedelta64(1))` returns `([0, 1, 3], [1, 2, 4])`. Expected: ValueError "segment_bonds must be an integer".
- **Impact:** inputs only; no caller passes a timedelta.
- **Regression test:** none yet
- **Fix:** none yet

## D-380 — radius_of_gyration returns inf when R_g^2 leaves the float range
- **Found:** 2026-12-15, while working on the chain-shape observables (WP4, `wp4-chain-shape`)
- **Status:** fixed
- **Where:** src/polyequil/observables/chain.py (`per_chain_rg2`, and so `radius_of_gyration`)
- **Symptom:** a chain whose squared distances from its centre overflow gets R_g^2 = inf, with only a NumPy RuntimeWarning; hard rule 5 asks for an error naming the value.
- **Repro:** a dimer with beads 9e299 apart in a box of side 1e300: `radius_of_gyration(frame).values` is `inf` (expected: ValidationError). 1e154 apart still fits (2.5e307).
- **Impact:** inputs far beyond any physical frame only; no result on real data changes. `end_to_end_gyration_ratio` uses the same helper.
- **Regression test:** tests/test_chain_observables.py::test_regression_D380_rg2_overflow_raises, with the property `test_rg2_is_finite_or_refused` (repro pinned by `@example`)
- **Fix:** `per_chain_rg2` raises ValidationError naming the first chain whose R_g^2 is not finite, under `np.errstate(over="ignore")` so the warning does not escape first; the new gyration tensor and end-to-end helpers check the same way.

## D-381 — msid returns inf when a squared internal distance leaves the float range
- **Found:** 2026-12-15, while working on the chain-shape observables (WP4, `wp4-chain-shape`)
- **Status:** open
- **Where:** src/polyequil/observables/chain.py (`msid`)
- **Symptom:** as D-380: `|x[i+n] - x[i]|^2` overflows to inf, with a RuntimeWarning, and the mean is returned as inf.
- **Repro:** the D-380 dimer: `msid(frame, separations=[1]).values` is `[inf]`. Expected: ValidationError naming the separation.
- **Impact:** inputs far beyond any physical frame only. Left open to keep this change to the new observables and the helper they share.
- **Regression test:** none yet
- **Fix:** none yet

## D-382 — gyration_tensor_shape returns kappa^2 = NaN when the eigenvalues' squares leave the float range
- **Found:** 2026-12-15, in the review of #80 (WP4, `wp4-chain-shape`); never released
- **Status:** fixed
- **Where:** src/polyequil/observables/chain.py (`gyration_tensor_shape`, kappa^2)
- **Symptom:** kappa^2 was 0.5 sum (lambda_i - lambda_j)^2 / (sum lambda)^2: the squares overflow when the tensor is finite but its entries are beyond about 1e154, and underflow to 0/0 below about 1e-160, so kappa^2 came back NaN with only RuntimeWarnings, against the documented [0, 1].
- **Repro:** the chain (0,0,0), (s,0,0), (s,s,0) in a box of side 1e300: kappa^2 is NaN at s = 1e80 and at s = 1e-90. Expected 7/16 at any s.
- **Impact:** inputs far from unit lengths only; results on physical frames are unchanged to round-off.
- **Regression test:** tests/test_chain_shape.py::test_regression_D382_kappa2_is_scale_free_far_from_unit_lengths, with the property `test_kappa2_is_the_same_at_every_scale` (both repros pinned by `@example`)
- **Fix:** kappa^2 = 0.5 sum (f_i - f_j)^2 of the scale-free eigenvalues f = lambda / sum lambda.

## D-383 — coincident beads are refused only when their centre is exact in floating point
- **Found:** 2026-12-15, in the review of #80 (WP4, `wp4-chain-shape`); never released
- **Status:** fixed
- **Where:** src/polyequil/observables/chain.py (`gyration_tensor_shape`, `end_to_end_gyration_ratio`)
- **Symptom:** the test for a chain whose beads coincide was R_g^2 == 0. For coordinates such as 0.1 the centre carries round-off, so R_g^2 is about 6e-34: `gyration_tensor_shape` returned kappa^2 = 1 (a rod) and `end_to_end_gyration_ratio` returned 0.0 instead of raising.
- **Repro:** one chain of three beads at (0.1, 0.1, 0.1): `gyration_tensor_shape` gives `[5.8e-34, 0, 0, 5.8e-34, 0, 1.0]` and the ratio 0.0. Expected: ValidationError, as at (5, 5, 5).
- **Impact:** degenerate input only; the observables now refuse it.
- **Regression test:** tests/test_chain_shape.py::test_regression_D383_coincident_beads_off_an_exact_centre_are_refused, with the property `test_coincident_beads_are_refused_wherever_they_sit` (the repro pinned by `@example`) and the (0.1, 0.1, 0.1) cases beside the (5, 5, 5) ones
- **Fix:** a chain is refused when its R_g^2 is at or below 3 ((N + 1) eps max|x|)^2, the bound on what round-off of the centre (recursive summation of N coordinates) can produce when the beads coincide; the ratio is refused when every chain is at that floor.

## D-390 — guinier_fit returns a wrong R_g^2 when 1 - P(q) is at round-off
- **Found:** 2026-12-15, in the review of #82 (WP4, `wp4-form-factor`); never released
- **Status:** fixed
- **Where:** src/polyequil/observables/form_factor.py (`guinier_fit`, `_per_replica_rg2`)
- **Symptom:** each q enters as -3 ln P / q^2 with equal weight, so a round-off error of about 1e-16 in P becomes about 3e-16 / q^2 in R_g^2. Only a negative R_g^2 was refused.
- **Repro:** chain_form_factor of 4 replicas of 100 Gaussian chains (N = 20, R_g^2 about 3.3): q = [1e-8, 0.1, 0.2, 0.3] gives R_g^2 about 2.4 (25 % low; P(1e-8) is exactly 1), and q = [1e-9, 2e-9, 3e-9] gives R_g^2 = 0 +- 0, a placeholder for an undefined result. Expected: ValidationError naming the q.
- **Impact:** fits whose q grid reaches q R_g below about 1e-4; the default grids of the tests and examples are unaffected.
- **Regression test:** tests/test_form_factor.py::test_regression_D390_q_at_round_off_is_refused, with the property `test_guinier_fit_refuses_every_q_whose_drop_is_below_the_floor` (q R_g = 1e-8 pinned by `@example`)
- **Fix:** a positive q where any replica has 1 - P below `conventions.GUINIER_MIN_DROP` (1e-8) is refused with a ValidationError naming q, 1 - P and the replica; this also covers P above 1 by round-off, which the negative-R_g^2 check caught before. The same review made `q_rg_max` refuse values at or above sqrt(3).

## D-391 — the docs build fails now and then: the tutorial's Jupyter kernel dies
- **Found:** 2026-12-17, while rendering the tutorial in the docs (WP11, `wp11-docs-polish`)
- **Status:** open
- **Where:** docs/conf.py (myst-nb executes `examples/tutorial.ipynb`, copied to docs/notebooks/, on every build); the cause is not located
- **Symptom:** one of four `sphinx-build -W --keep-going docs docs/_build/html` runs on a Della login node stopped with `nbclient.exceptions.DeadKernelError: Kernel died` while executing the notebook; the other three, and three direct `nbclient` executions of the notebook (7 to 9 s each), passed. The kernel's output was not captured, so the cell and the cause (a crash in a native library, the login node's process limits, or the kernel's TCP transport) are unknown.
- **Repro:** not deterministic: repeat the build above from a clean `docs/_build` on a login node.
- **Impact:** a docs build (and the docs CI job, which deploys the site from `main`) can fail for a reason unrelated to the change being built; the rendered pages are unaffected when it passes.
- **Regression test:** none yet
- **Fix:** none yet. If it recurs, capture the kernel's stderr (`nb_execution_show_tb = True` and the build log) to find the failing cell; a retry would hide it, not fix it. The full fast suite is also SIGKILLed part-way on the same login node (D-392), which may be the same cause.

## D-392 — the full fast suite is killed (SIGKILL) part-way through on a Della login node
- **Found:** 2026-12-17, while verifying `wp11-docs-polish` (WP11)
- **Status:** open
- **Where:** the test environment, not a test: `uv run pytest` (default markers) on della9
- **Symptom:** pytest exits with 137 (SIGKILL) before finishing, at a point that varies: three runs on `wp11-docs-polish` stopped at about 59-60% (in `tests/test_melts_kg.py::test_cells_do_not_depend_on_the_kappa_list`, after 2775 tests passed and none failed), and a run on unchanged main d9f5ffa stopped at about 51% (in `tests/test_melts_affine.py::test_isotropic_bond_order_matches_quadrature`, after 2335 passed). It is not an out-of-memory kill: the user's memory cgroup records no OOM event and peaked at 4.8 GB, and `ulimit -t` is unlimited. Each test it stopped in passes alone, and `tests/test_melts_kg.py` passes as a whole file (169 passed, 5 min). CI (GitHub runners) runs the same suite to the end.
- **Repro:** `uv run pytest -v` from a clean checkout on a Della login node; note the last test printed and the exit status.
- **Impact:** the full suite cannot be confirmed on a login node, so a local "all tests pass" there is not available; CI (or a compute-node job) is the check. D-391's dead notebook kernel may have the same cause.
- **Regression test:** none yet
- **Fix:** none yet. Running the suite in a SLURM job would tell whether the login node's process policy is the cause.
