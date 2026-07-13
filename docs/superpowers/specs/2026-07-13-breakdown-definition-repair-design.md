# Breakdown Definition Repair Design

## Status and decision

The repository's first breakdown conjecture is false under its literal
quantifiers.  Its admissible class requires only `eta_nu -> 0`; therefore the
fixed sequence `eta_nu = 0` is allowed.  At the requested early time this
forces the wave component to vanish exactly, and strong-solution uniqueness
keeps the streamwise-independent manifold invariant.  The later positive wave
condition is impossible.

To expose the suppressed dependency, the historical threshold will be written
as `r_br,1^H2(nu; a_0, delta_0, eta)`.  The zero function `eta` makes this
extended-real threshold infinite at every viscosity.  Thus a statement
universal over the written rate class is false; if no quantifier over `eta` was
intended, the old display had a free parameter and was not a closed proposition.

This change must preserve that result as a falsification of version 1 rather
than silently redefining the old statement.  A separately named version 2 will
use a fixed relative-decay condition.  Its matching upper bound remains open.

## Scope

The change will:

1. add a C4 proof audit for the version-1 counterexample;
2. mark version 1 as false (or, under a suppressed-parameter reading, not a
   closed proposition);
3. define a closed version-2 event and state its exact quantifiers;
4. carry over only the already justified lower bound;
5. update the active theorem/literature interfaces, README, and roadmap so they
   no longer use one unversioned symbol for two different events or say that
   the main literal conjecture has not been refuted.

It will not rewrite dated numerical logs, claim that the repaired conjecture
is proved, impose exact time windows, or reinterpret finite-dimensional RNL
evidence as a Navier--Stokes counterexample.

## Version-1 proof obligations

Let `q(t) = P_{!=0} u(t)` and choose the fixed sequence
`eta_nu = 0` for every viscosity.

1. **Admissibility.**  The sequence tends to zero and is not excluded by the
   stated definition.
2. **Exact vanishing.**  The early condition gives `||q(t1)||_2 <= 0`, hence
   `q(t1) = 0` in `L^2`.
3. **Forward invariance.**  At `t1` the velocity is invariant under every
   streamwise translation.  For a shift `h`, set `u_h(t,x,y,z)=u(t,x+h,y,z)`
   and `w=u_h-u`.  The difference equation and incompressibility give, on
   every compact subinterval of `[t1,T_*)`,

   ```text
   (1/2) d/dt ||w||_2^2 + nu ||grad w||_2^2
     <= (1/2)||w||_2^2
        + ||grad u||_3 ||w||_2 ||w||_6
     <= (nu/2)||grad w||_2^2
        + (1/2 + C nu^(-1)||grad u||_3^2)||w||_2^2.
   ```

   Here `y partial_x` and transport by the divergence-free translated velocity
   are skew in `L^2`; the lift-up difference is bounded by
   `|<w^2 e_1,w>| <= ||w||_2^2/2`; and `H^2` gives
   `grad u in L^3` while `H^1` gives `w in L^6`.  Since `w(t1)=0`, Grönwall
   yields `w=0`.  This holds for every shift, so `q(t)=0` for
   `t1 <= t < T_*`.
4. **Contradiction.**  No later `t2` can satisfy
   `||q(t2)||_2 >= delta_0 > 0`.
5. **Threshold value.**  The feasible set is empty for every viscosity.  With
   the explicit convention `inf(empty) = +infinity`, the threshold is
   `r_br,1^H2(nu; a_0, delta_0, eta = 0) = +infinity`, so no finite `C nu`
   upper bound is possible.  Without an
   extended-real convention the old definition is incomplete, which also
   prevents the displayed assertion from being a true closed theorem.

The dependency DAG is:

```text
eta_nu = 0 admissible
        |
        v
q(t1) = 0 ----> x-translation invariance at t1
                         |
                         v
          translation-difference L2 estimate
                         |
                         v
                     Gronwall
                         |
                         v
                 q(t2) = 0
                         |
                         v
        contradiction with delta_0 > 0
                         |
                         v
             feasible set is empty
```

This translation-difference estimate supplies the needed arbitrary-data
forward uniqueness on the interval where the `H^2` strong solution already
exists; it does not reuse Wei--Zhang's small-data proposition.  Its only
standard analytic inputs are the three-dimensional Sobolev embedding
`H^1 -> L^6`, interpolation `grad u in L^3` from `u in H^2`, the justified
strong-solution energy identity, and Grönwall.  No numerical evidence or
external instability theorem enters this proof.  C4 here means that this local
chain is audited, not proof-assistant formalization.

## Alternatives considered

### Fixed absolute power: `eta_nu = nu^p`

This closes the missing parameter but does not encode decay relative to the
initial wave.  For `p <= 1`, an `O(nu)` wave seed can satisfy the early
condition immediately; for `p > 1`, the arbitrary exponent builds a residual
depth and a logarithmic timing correction into the event.  There is no
canonical exponent.

### Arbitrary eventually-positive rates

Positivity removes the exact-zero counterexample but still does not enforce
decay.  Rates can also be so small that enhanced dissipation reaches them only
at or beyond the expected viscous time.  Universal, existential, and
rate-dependent-constant readings define inequivalent conjectures.

### Fixed relative decay

A fixed dimensionless `0 < theta < 1` directly compares the early wave with
its initial size.  To also make later regrowth literal for large-data witnesses,
the threshold is capped by `delta_0`.  This is the selected design.

## Version-2 definition

Fix, before taking `nu -> 0`,

```text
a_0 > 0,  delta_0 > 0,  and  0 < theta < 1.
```

On the fixed domain and with the fixed inhomogeneous `H^2` norm, define

```text
B_theta(nu; a_0, delta_0) = {
  divergence-free u_0 in H^2:
  q(0) != 0 and there exist 0 < t1 < t2 < T_*(u_0, nu) such that
  ||q(t1)||_2 <= theta min{||q(0)||_2, delta_0},
  ||P_0 u^1(t2)||_2 >= a_0,
  ||q(t2)||_2 >= delta_0
}.
```

Then

```text
r_br,theta^H2(nu; a_0, delta_0)
  = inf_{u_0 in B_theta(nu; a_0, delta_0)} ||u_0||_H2,
inf(empty) := +infinity.
```

Every feasible orbit has strict early decay and strict later regrowth.  Indeed,
the condition gives `||q(t1)||_2 < ||q(0)||_2` and
`||q(t1)||_2 < delta_0 <= ||q(t2)||_2`; exact vanishing at `t1` is excluded by
the same invariant-manifold argument.

The repaired conjecture is the closed assertion

```text
exists nu_0 in (0,1], exists 0 < c <= C < infinity,
for every nu in (0,nu_0):
  c nu <= r_br,theta^H2(nu; a_0, delta_0) <= C nu.
```

The constants may depend on the fixed domain, norm, `a_0`, `delta_0`, and
`theta`, but not on `nu`.  Witnesses and their two times may depend on `nu`.
No uniformity as `theta -> 0` is asserted.

## Inherited theorem and remaining gap

The Wei--Zhang stability reuse depends only on the later fixed-size output, so
it remains valid for version 2.  The existing statement gives

```text
r_br,theta^H2(nu; a_0, delta_0) >= c_exc(a_0) nu.
```

Orthogonality of the streak and wave projections also permits the stronger
total-output input

```text
||u(t2)||_2 >= sqrt(a_0^2 + delta_0^2),
```

and hence the corresponding `c_exc(sqrt(a_0^2 + delta_0^2)) nu` lower bound
when the total-output form of the existing stability estimate is invoked.

The matching `O(nu)` upper construction for version 2 is unresolved.  Existing
RNL and frozen-spectrum artifacts remain mechanism screens only.  They neither
prove nor disprove this repaired infinite-dimensional statement.

## Acceptance criteria

- The version-1 zero-sequence proof is present both as a readable research log
  and a schema-based proof-audit asset.
- The conjecture page labels version 1 false and version 2 open without using
  one symbol for both thresholds.
- `inf(empty) := +infinity` and every asymptotic quantifier/constant dependency
  are explicit.
- The active weak-threshold theorem and literature status files, README, and
  roadmap distinguish the literal disproof from the repaired open problem.
- Dated numerical logs are unchanged.
- All Markdown/YAML whitespace checks and repository tests pass.
