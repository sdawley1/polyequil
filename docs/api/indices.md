# Indices and response measurements

The density index $X_\rho$ and the orientational index $X_Q$, and the LAMMPS response measurements of $\kappa_T$ and $\chi$ that they need.

```{eval-rst}
.. autosummary::

   polyequil.indices
   polyequil.isothermal_compressibility
   polyequil.isothermal_compressibility.estimate
   polyequil.isothermal_compressibility.fluctuation
   polyequil.isothermal_compressibility.driver
   polyequil.orientational_susceptibility
   polyequil.orientational_susceptibility.estimate
   polyequil.orientational_susceptibility.driver
   polyequil.orientational_susceptibility.field
   polyequil.orientational_susceptibility.native
   polyequil.isothermal_compressibility.virial
   polyequil.orientational_susceptibility.chain_length
```

## The indices

```{eval-rst}
.. automodule:: polyequil.indices
```

## Response measurements: $\kappa_T$ and $\chi$

Two commands continue finished run sets of any melt model with LAMMPS and
turn the response into the inputs of the two global indices:
`polyequil-kappa-t` measures the isothermal compressibility $\kappa_T$
(density index) and `polyequil-chi` the orientational susceptibility $\chi$
(orientational index). `--help` of each command is its user's guide; the text
is the docstring of its `driver` module below.

**Glassy and late-window $\kappa_T$, and the NPT cross-check (prototype).**
`kappa_T.json` (schema 3) also holds `glassy`, the same fit over an early
window [T0, T1) of the same runs (`--glassy-window T0 T1`, default 10 to 50 τ
after the density step, a pilot default; T0 must be below `--discard`). The
window is not recorded in `options.json`, so another window re-analyses the
same runs; `kappa_T.json` records it as `glassy.window_tau`. Read
`relaxation_status` before using `pooled`. `"no_relaxation_detected"` means
neither the late window against the glassy one nor the late window's halves
differ (paired $t$ over parents, `window_t` and `drift_t`); it is not
evidence that the melt relaxed: a glass on its plateau reads the same, and
`detectable_relative_difference` is the smallest relative difference the
test would have caught. `"relaxation_detected: ..."` says which test fired,
and `pooled` is then a late-window value, not the relaxed response.
`"not_tested: ..."` means no test was made: fewer than four parents, windows
that overlap, or no glassy value (see `glassy.reason`). A relaxation slower
than the whole run leaves both windows at the glassy value. Below $T_g$
both values are legitimate inputs of
{func}`~polyequil.indices.density_index`, and $X_\rho$ differs between them:
pass `glassy.pooled` or `pooled` as an `Estimate` and name which one you
used. `--npt-time TAU` adds one constant-pressure run per parent at the last
age (`npt.in`; `--npt-damping`, default 10 τ) and reports `npt`: the
volume-fluctuation $\kappa_T$ of each parent, pooled, and compared with the
late-window and glassy values (`against_late`, `against_glassy`: a
`verdict`, the `ratio` with its standard error, and the detectable relative
difference; `inconclusive` below four parents). It is a cross-check only and
changes no reported $\kappa_T$. Each parent's precision is
`kappa_t_standard_error`; `bias_small` (and `all_bias_small`) says only that
the finite-run bias of the variance is small, not that the value is precise.
The NPT runs live in a folder named by `--npt-time` and `--npt-damping`, so
other values run new NPT runs and redo no response run.

```{eval-rst}
.. automodule:: polyequil.isothermal_compressibility
   :no-members:

.. automodule:: polyequil.isothermal_compressibility.estimate

.. automodule:: polyequil.isothermal_compressibility.fluctuation

.. automodule:: polyequil.isothermal_compressibility.driver

.. automodule:: polyequil.orientational_susceptibility
   :no-members:

.. automodule:: polyequil.orientational_susceptibility.estimate

.. automodule:: polyequil.orientational_susceptibility.driver

.. automodule:: polyequil.orientational_susceptibility.field
```

**The C++ kernel from Python.** The per-segment arithmetic of the C++ fix is
`fix_orient_field/orient_kernel.cpp`, a C ABI with no LAMMPS header.
`polyequil.orientational_susceptibility.native` compiles it with the system
C++ compiler (`$CXX`, else `c++`, `clang++` or `g++`), loads it with
`ctypes` and calls it on NumPy arrays; the tests check it against `field.py`
in CI, with no LAMMPS executable. It raises when there is no compiler. A
built library is named by a hash of what built it and reused. Without a
compiler the kernel tests skip, unless `POLYEQUIL_REQUIRE_CXX=1` (set in CI)
makes them fail.

```{eval-rst}
.. automodule:: polyequil.orientational_susceptibility.native
```

**Virial check (test T9, prototype).** `polyequil.isothermal_compressibility.virial`
holds the exact reference of the density-channel twin of T8: B2 and B3 of
the WCA fluid by quadrature, its B4 at T = 1, and P, κ_T and S(0) of the
virial series to B4, with the pressure LAMMPS logs for N atoms
(`lammps_pressure`). The `lammps`- and `slow`-marked test of
`tests/test_virial.py` runs `wca_fluid.in` (a dilute WCA fluid) at five
densities and checks that every run's pressure, κ_T by response and S(0)
by fluctuation match it, so that X_ρ = 0. Its defaults are provisional
(design section 7.1).

```{eval-rst}
.. automodule:: polyequil.isothermal_compressibility.virial
```

### chi(N) extrapolation: `polyequil.orientational_susceptibility.chain_length`

The command `polyequil-chi-extrapolate` reads the `chi.json` that
`polyequil-chi` wrote in run sets differing only in chain length, and
extrapolates chi to a target N (a prototype; its defaults are provisional).
In Python, read the status first, then take chi as an `Estimate` for
`orientational_index`. The target is the N of the melt being diagnosed (500
here), and the error of that chi is common to every melt of that N, so it
does not count as independent between them. `chi(systematic=True)` adds the
spread over the forms the data do not reject:

```python
from polyequil.indices import Estimate, orientational_index
from polyequil.orientational_susceptibility.chain_length import chi_extrapolation

result = chi_extrapolation(lengths, Estimate(chis, errors), target_n=500, segment_bonds=1)
print(result.status, result.warnings)  # consistent, form-limited, unchecked, inconsistent
x_q = orientational_index(sq0, temperature=1.0, chi=result.chi(systematic=True))
```

```{eval-rst}
.. automodule:: polyequil.orientational_susceptibility.chain_length
```
