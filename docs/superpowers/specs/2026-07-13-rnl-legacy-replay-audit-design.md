# Solver-scaled legacy RNL replay audit

Date: 2026-07-13
Status: approved design; implementation not started

## Problem and evidence

The selected-snapshot exporter replays legacy RNL trajectories and currently
checks every sampled `streak_l2` and `wave_l2` with
`np.isclose(rtol=1e-10, atol=1e-14)`.  That check treats the ODE solver's
per-state-component absolute tolerance as an absolute tolerance for an entire
coefficient-block L2 norm, and it scales the relative tolerance by the
instantaneous norm even after a wave has strongly decayed.

The formal refined replay at `(nu, C) = (0.02, 30)` reproduced the time grid
exactly and reproduced the streak norm, but first failed at sample 28:

- stored `wave_l2`: `3.1617513075624528e-6`;
- replayed `wave_l2`: `3.161751370812077e-6`;
- absolute residual: `6.324962433209885e-14`;
- relative residual: `2.0004617118625012e-8`.

The worst wave residual over that replay was `1.2648016450764677e-12` at
sample 35, after the wave had decayed to about `3.23e-8`.  The parent and
replay used the same WSL platform, Python, NumPy, SciPy, seed, time grid, ODE
tolerances, and unchanged RNL/sheared-RNL model code.  This identifies the
audit scale, not a changed physical trajectory definition, as the defect.

## Goals

- Keep the exact configured time-grid check and the audit of all trajectory
  samples.
- Scale norm comparisons from the configured ODE tolerances, the trajectory's
  stored reference scale, and the real scalar dimension of the coefficient
  block being measured.
- Reject material trajectory corruption such as the existing one-percent
  `wave_l2` mutation test.
- Make any future failure identify the pair, sample, quantity, observed and
  stored values, tolerance, and normalized residual.
- Version and persist the replay-audit rule in every derived export.

## Non-goals

- Do not change ODE tolerances, integrators, seed data, parent scout artifacts,
  selector definitions, diagnostic grids, or selected states.
- Do not skip late-time samples or validate only selected indices.
- Do not add an empirical safety multiplier or tune a constant to the failed
  trajectory.
- Do not claim the replay audit is a rigorous a posteriori ODE error bound.

## Validation rule

For one stored trajectory and one norm quantity `X`, define

```text
R_X = max_j stored_X[j]
d_X = 2 * number_of_complex_coefficients_in_the_measured_block
T_X = ode_rtol * R_X + ode_atol * sqrt(d_X)
```

The factor two converts each complex coefficient into its two stored real
scalars.  The coefficient count is the NumPy `.size` of the full stored block,
including structurally zero or conjugate-related entries; this makes the rule
explicit and conservative rather than dependent on an internal packing basis.
The measured blocks are:

- streak: `mean[:, 0, :]`;
- wave: the complete `wave` coefficient tensor.

`T_X` is constant over the trajectory.  A sample passes exactly when

```text
abs(replayed_X[j] - stored_X[j]) <= T_X
```

and its diagnostic score is

```text
score_X[j] = abs(replayed_X[j] - stored_X[j]) / T_X.
```

The configured ODE tolerances are positive and both measured blocks are
nonempty, so `T_X` is strictly positive.  The time check remains exact during
replay; the preceding full-series audit continues to verify that the stored
times equal the configured `linspace` grid.

The rule is named and versioned as
`rnl_solver_scaled_trajectory_norm_v1`.  That identifier is written to the
materialized derived config, summary, manifest, and each selected-snapshot NPZ
archive.  The immutable source-tree hash and Git commit continue to identify
the implementation itself.

## Error handling

A time mismatch raises `ValueError` before norm validation and reports the pair,
sample index, expected time, and replay time.  A norm mismatch raises
`ValueError` before geometry selection or archive writing and reports:

- `nu`, amplitude factor, sample index, and time;
- the failing quantity (`streak_l2` or `wave_l2`);
- replayed value, stored value, absolute residual, `T_X`, and normalized score.

Nonfinite values, negative stored norms, a wrong sample count, a wrong time
grid, an unavailable exact run pair, or changed parent input hashes remain
separate hard failures.

## Data flow and compatibility

The parent `series.csv` is still parsed and semantically checked in full before
any requested trajectory is integrated.  The exporter still integrates only
the requested exact pairs.  The replay validator computes the two trajectory
tolerances from the stored rows and model shapes, checks every sampled state,
and only then runs the four dangerous-snapshot selectors.

Existing stored-snapshot loading is unchanged except that a legacy replay uses
the versioned solver-scaled rule.  The snapshot selection version is not
bumped because neither selector values nor tie-breaking semantics change.

## Test design

Implementation follows red-green-refactor:

1. Add a regression test using the observed refined wave values.  It must fail
   under the old pointwise `np.isclose` contract and pass under the formula
   above.
2. In the same test, verify that a one-percent mutation remains far outside the
   solver-scaled tolerance.
3. Verify the exact formula separately for streak and wave block dimensions,
   with no hidden multiplier.
4. Verify detailed failure diagnostics for an out-of-tolerance sample.
5. Verify that the audit-version identifier is present in config, summary,
   manifest, and both NPZ archives.
6. Run the focused replay/export/CLI tests, then the complete suite, Ruff, format
   check, and `git diff --check`.

After a reviewed code commit, rerun the same six formal trajectories on the
clean WSL checkout.  If another trajectory exceeds this formula, treat it as
new evidence and return to diagnosis; do not enlarge the tolerance ad hoc.

## Alternatives rejected

- A fixed relative tolerance such as `1e-6` is simpler but is not tied to the
  configured numerical experiment.
- Rebuilding all legacy parent scouts at tighter ODE tolerances would create a
  different source experiment and discard the intended immutable-parent replay
  chain.
- Checking only selected or early samples would weaken the full-trajectory
  identity audit.

## Acceptance criteria

- The observed refined replay residuals pass the exact formula without a safety
  multiplier.
- Existing deliberate one-percent series corruption still fails.
- All output artifacts identify `rnl_solver_scaled_trajectory_norm_v1`.
- The two legacy parent directories retain identical pre/post hashes.
- The formal run yields exactly six trajectories and 24 selected records, or
  stops with a detailed solver-scaled audit failure.
