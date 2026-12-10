# Defect log

Entry format and rules: `docs/dev/testing.md` §6. IDs are sequential (D-001, D-002, ...) and never reused; entries are updated, never deleted.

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
- **Status:** open
- **Where:** src/polyequil/topology.py (`ChainTopology.make_whole`), src/polyequil/io/lammps.py (`iter_dump`), src/polyequil/ensemble.py (`TrajectoryEnsemble`), src/polyequil/io/hdf5.py (`TrajectoryWriter`)
- **Symptom:** same as D-003, outside the WP5 observable modules: `make_whole` raises `ValidationError` for misshapen positions (via `frozen_array`), `iter_dump` raises `FormatError` for `dt <= 0` or a malformed frame, and the two class constructors raise `ValidationError`; none of these docstrings has a `Raises` section.
- **Repro:** `iter_dump(path, topology, dt=0.0)` raises `FormatError` on first iteration; `iter_dump.__doc__` has no `Raises` section.
- **Impact:** documentation only; behaviour is correct.
- **Regression test:** (none yet)
- **Fix:** (none yet; out of scope for the D-003 change)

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
- **Status:** open
- **Where:** docs/design.md:242 (References)
- **Symptom:** "J. Chem. Theory Comput. **22**, 1 (2026)": 1 is the issue; the article is pages 441–455 (Metcalfe, Szukalo, and Webb, J. Chem. Theory Comput. 2026, 22, 441–455).
- **Repro:** compare with the article's "Cite This" line.
- **Impact:** documentation only.
- **Regression test:** none (citation text).
- **Fix:** —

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
- **Status:** open
- **Where:** src/polyequil/observables/window.py (`window_mean`, `auxiliary={**reference.auxiliary, ...}`)
- **Symptom:** the averaged result carries the auxiliary data of the window's first frame. That is harmless when the auxiliary data are fixed by topology or geometry (`msid` pair counts, `structure_factor` shell counts) but not for `pair_correlation`, whose `pair_counts` change from frame to frame.
- **Repro:** for a 3-frame window of a KG run (19800–20000 τ, `kg_N50_k0_rep000.h5`), `window_mean(window, frame_observable=pair_correlation, r_max=9.0, n_bins=450).auxiliary["pair_counts"]` equals frame 0's counts, while the three frames' counts differ.
- **Impact:** auxiliary data only; the averaged g(r) values are correct. A caller reading `pair_counts` from a window result gets one frame's counts, not the window's.
- **Regression test:** none yet.
- **Fix:** — (options: sum or drop auxiliary arrays that differ between frames; changes `window_mean`, so for the maintainer)

## D-011 — pair_correlation invariance test assumes distances are bit-identical under an axis permutation
- **Found:** 2026-12-08, while working on WP7 (`polyequil.kg`); unrelated to it
- **Status:** open
- **Where:** tests/test_pair.py (`test_invariant_under_axis_permutation_reversal_and_images`)
- **Symptom:** the test requires equal `pair_counts` after permuting the box axes. Permuting the axes changes the order in which the squared components are summed, so a distance can differ in its last bit. The test frames have bonds of exactly 0.97 and the `binnings` strategy can draw `r_max = 0.97`, which puts every bonded pair on the last bin edge: one pair then falls inside for one axis order and outside for another.
- **Repro:** Hypothesis found it in the default `dev` profile: 7 beads in chains of 2, 2 and 3, `binning=(0.97, 1)`, `axes=[0, 2, 1]`, `image_shift=0` gives `pair_counts` `[3]` against `[2]`. Once found, the example is replayed from the local `.hypothesis` database on every run.
- **Also seen (2026-12-08):** the same knife edge in a second test of that file, `test_histogram_matches_a_brute_force_double_loop` (and, in later runs the same day, in `test_counts_do_not_depend_on_the_block_size` and `test_invariant_under_translation_and_lattice_shifts`, again with `r_max = 0.97`): with `binning=(0.97, 1)` (9 beads in chains of 2, 5 and 2) the histogram and the test's double loop disagree by one bonded pair that sits on the bin edge, because the two compute the distance in a different order of operations. Found by Hypothesis during a full-suite run and replayed from the local database since.
- **Impact:** a test that fails intermittently (and then persistently on that machine). `pair_correlation` itself counts each pair consistently within one call; only the cross-orientation comparison at a knife-edge distance is affected.
- **Regression test:** none yet.
- **Fix:** — (options: keep `r_max` and the bin edges off the bond length in the strategy, or compare counts only away from bin edges; changes a WP4 test, so not done here)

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
