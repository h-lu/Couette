# Version-2 Conditional Closure Design

## Status and decision

GitHub issue [#1](https://github.com/h-lu/Couette/issues/1) tracks the
remaining version-2 question

$$
r_{\mathrm{br},\theta}^{H^2}(\nu;a_0,\delta_0)\stackrel{?}{\asymp}\nu.
$$

The literal version-1 conjecture is already false, the repaired version-2
event is closed, and its lower bound is already known.  The next analytic
milestone will therefore be a conditional nonlinear-closure theorem.  It will
separate two logically different tasks:

1. finding one exact reachable mean path whose time-dependent wave propagator
   has the required early-survival/late-amplification handoff; and
2. proving that such a linear handoff survives in the full Navier--Stokes
   dynamics.

The first pull request will keep the version-1 audit and version-2 definition
as prerequisites and record this interface plus its execution plan.  The
conditional theorem and its exact remainder equations will then be developed
in a follow-up pull request linked to the same issue.  Any estimate not closed
there will be isolated as an explicit named gate rather than hidden in an
instability hypothesis.

## Alternatives considered

### Start with a new profile search

One could first scan inflectional or near-neutral streak profiles and only
later ask whether a positive signal closes nonlinearly.  The existing Gaussian
and peak-streak screens show that this can cheaply eliminate candidates, but a
broad search does not identify which infinite-dimensional estimates a
successful candidate must satisfy.  This is not the selected order.

### Start with a universal no-go estimate

One could try immediately to bound every wave propagator along every
$O(\nu)$-reachable mean path.  Such a result would be decisive, but the class
of reachable paths and the needed derivative-loss estimates are not yet
expressed through one mathematical interface.  The no-go route remains active
after that interface is fixed.

### Prove the conditional closure interface first

This is the selected design.  The same definitions and constants support both
a constructive propagator lower bound and a universal propagator upper bound.
It also prevents a frozen eigenvalue, a restarted late-time wave, or a
finite-dimensional singular vector from being mistaken for a version-2
witness.

## Fixed mathematical setting

The domain, projections, and norms are not new parameters:

$$
\Omega=\mathbb T_x\times\mathbb R_y\times\mathbb T_z,
\qquad \mathbb T=\mathbb R/\mathbb Z,
$$

$$
P_0f=\int_{\mathbb T_x}f\,dx,
\qquad P_{\ne0}=I-P_0,
\qquad \|f\|_{H^2}=\|(I-\Delta)f\|_{L^2}.
$$

Before taking $\nu\to0$, fix $a_0>0$, $\delta_0>0$, and
$0<\theta<1$.  The first closure theorem may restrict $a_0$ and $\delta_0$
to a sufficiently small fixed range; it must not silently claim arbitrary
fixed outputs.

The constants fall into four classes:

| Class | Examples | Allowed dependence |
|---|---|---|
| Problem data | $a_0,\delta_0,\theta$ and the unit periods | fixed before $\nu\to0$ |
| Profile data | $C_{\mathrm{mean}}$ and regularity bounds for $\bar u^\nu$ | chosen exact 2D3C family, but not $\nu$ unless displayed |
| Uniform margins | $b_*,g_*,m_{\mathrm{dec}},m_{\mathrm{cap}},m_{\mathrm{str}},m_{\mathrm{wav}}$ | fixed outputs and chosen profile, never hidden functions of $\nu$ |
| Displayed scale functions | $t_{1,\nu},t_{2,\nu},K_\nu$ and propagation/smoothing bounds | may depend on $\nu$, with the dependence written explicitly |

Let $R=(V,W)$, and let $(R,S)$ be a smooth slow-time 2D3C solution of the
cross-plane two-dimensional Navier--Stokes/streak system.  Use the exact
physical base

$$
\bar u^\nu(t)=\bigl(S(\nu t),\nu V(\nu t),\nu W(\nu t)\bigr)
=P_0\bar u^\nu(t)
$$

on $[0,T_\nu]$, with

$$
\|\bar u^\nu(0)\|_{H^2}\le C_{\mathrm{mean}}\nu.
$$

Write its streak and roll as

$$
\bar S^\nu=P_0(\bar u^\nu)^1,
\qquad
\bar R^\nu=P_0((\bar u^\nu)^2,(\bar u^\nu)^3).
$$

This exact trajectory, rather than an arbitrary frozen profile, is the base
path for the wave equation.  The slow-time roll $(V,W)$ and the physical roll
$\nu(V,W)$ must remain distinct throughout the estimates; multiplying an RNL
or physical-roll snapshot by a second factor of $\nu$ would change the
problem.  The formal Laplace-eigenmode amplitude model in `lift-up.md` is only
a benchmark: on $\mathbb R_y\times\mathbb T_z$ it does not supply a localized
$L^2$ eigenfunction or an exact reachable base by itself.

## Linear handoff interface

Let $\mathcal L_\nu(t)$ be the Leray-projected Navier--Stokes linearization
about $U_C+\bar u^\nu(t)$ on the streamwise-dependent subspace, and let
$\mathcal U_\nu(t,s)$ denote its evolution family.  Choose one real
divergence-free wave seed $w_0^\nu$ with

$$
\|w_0^\nu\|_{H^2}=1,
\qquad
b_*\le\|w_0^\nu\|_{L^2}\le1
$$

for a fixed $b_*>0$.  Set

$$
w^\nu(t)=\mathcal U_\nu(t,0)w_0^\nu,
\qquad
\varepsilon_\nu=\kappa\nu,
$$

where $\kappa>0$ is independent of $\nu$.  The same $w_0^\nu$ must be
tracked for the entire interval; no wave may be inserted or reoptimized at a
later snapshot.  If the first proof uses one nonzero streamwise wavenumber,
the real field must contain the conjugate pair
$e^{2\pi ikx}\widehat w_0^\nu+e^{-2\pi ikx}\overline{\widehat w_0^\nu}$,
not an isolated complex mode treated as a physical velocity.

The positive interface asks for times $0<t_{1,\nu}<t_{2,\nu}\le T_\nu$ with

$$
c_1\nu^{-1/3}\le t_{1,\nu}\le c_2\nu^{-1/3},
\qquad
t_{2,\nu}=\tau_{2,\nu}/\nu,
\qquad
0<\tau_-\le\tau_{2,\nu}\le\tau_+,
$$

and fixed margins
$m_{\mathrm{dec}},m_{\mathrm{str}},m_{\mathrm{wav}}>0$ such that

$$
\|w^\nu(t_{1,\nu})\|_2
\le (\theta-m_{\mathrm{dec}})\|w_0^\nu\|_2,
$$

$$
\|\bar S^\nu(t_{2,\nu})\|_2\ge a_0+m_{\mathrm{str}},
\qquad
\nu\|w^\nu(t_{2,\nu})\|_2\ge g_*,
\qquad
\kappa g_*\ge\delta_0+m_{\mathrm{wav}}.
$$

The last inequality contains the required $\nu^{-1}$ net gain.  A separate
assumption must ensure that the early wave also lies below
$\theta\delta_0$ when the cap in the version-2 event is active.  This can be
written directly as

$$
\varepsilon_\nu\|w^\nu(t_{1,\nu})\|_2
\le \theta\delta_0-m_{\mathrm{cap}}
$$

with a fixed or explicitly scaled positive margin $m_{\mathrm{cap}}$.

These scales are hypotheses of the first conditional theorem, not extra
requirements in the version-2 event.  The streak-margin interval and the
late wave-gain interval must overlap at the same $t_{2,\nu}$.

## Conditional theorem target

The theorem must have an actual version-2 conclusion.  After listing the
exact base, propagation, smoothing, margin, and nonlinear-budget hypotheses,
it must prove that there are constants $\nu_0>0$ and $C<\infty$, independent
of viscosity, such that for every $0<\nu<\nu_0$ the datum

$$
u_0^\nu=\bar u^\nu(0)+\kappa\nu w_0^\nu
$$

belongs to $\mathcal B_\theta(\nu;a_0,\delta_0)$ and obeys

$$
\|u_0^\nu\|_{H^2}\le C\nu.
$$

The theorem is conditional because constructing a base/seed family satisfying
the listed propagator hypotheses is a separate positive-route problem.  It is
not permitted to replace the event conclusion by a large operator norm.

## Full solution and exact remainder

Use the full initial datum

$$
u_0^\nu=\bar u^\nu(0)+\varepsilon_\nu w_0^\nu,
$$

and decompose the corresponding strong solution, while it exists, as

$$
u^\nu(t)=\bar u^\nu(t)+\varepsilon_\nu w^\nu(t)+r^\nu(t).
$$

Set $v^\nu=u^\nu-\bar u^\nu$ and, for a first proof based on the real
$\pm k$ pair, split

$$
v^\nu=\varepsilon_\nu w^\nu+M^\nu+E^\nu+H^\nu,
$$

$$
M^\nu=P_0v^\nu,
\qquad
E^\nu=P_{\{\pm k\}}v^\nu-\varepsilon_\nu w^\nu,
\qquad
H^\nu=P_{\mathbb Z\setminus\{0,\pm k\}}v^\nu.
$$

Thus the earlier remainder is
$r^\nu=M^\nu+E^\nu+H^\nu$.  It starts from zero.  Its equation is obtained
from the exact Navier--Stokes equation after subtracting the exact base
equation and the linearized wave equation.  It must retain, rather than
discard:

- the $P_0$ Reynolds-stress correction generated by wave--wave interaction;
- the generated $\pm2k$ and higher streamwise harmonics;
- interactions of the remainder with the base and linear wave;
- the pressure/Leray projection needed to preserve incompressibility.

Let $\mathscr L_{\bar u^\nu}(t)$ be the full linearization about the base,
including its mean and every streamwise harmonic.

At the schematic level,

$$
\partial_t r^\nu
=\mathscr L_{\bar u^\nu}(t)r^\nu
-\mathbb P\bigl[(\varepsilon_\nu w^\nu+r^\nu)
\cdot\nabla(\varepsilon_\nu w^\nu+r^\nu)\bigr],
\qquad r^\nu(0)=0.
$$

The proof document must expand this identity by $P_0/P_{\ne0}$ and by
streamwise Fourier support before assigning estimates.  Equivalently, with
$\mathscr U_\nu(t,s)$ denoting the evolution family for the full linearization
about $\bar u^\nu$ (whose wave restriction is $\mathcal U_\nu$) and
$\mathcal D_\nu$ denoting the resulting full bilinear Duhamel operator,

$$
v^\nu(t)=\varepsilon_\nu w^\nu(t)
-\int_0^t\mathscr U_\nu(t,s)
\mathbb P\nabla\!\cdot(v^\nu\otimes v^\nu)(s)\,ds.
$$

Fourier selection predicts the mean and nonfundamental harmonics at quadratic
order in $\kappa$, while the correction fed back into the fundamental pair is
cubic.  Those orders are bookkeeping targets, not estimates, until the
infinite harmonic tail is controlled in the bootstrap space.

## Closure norm and nonlinear budget

The theorem will use a named bootstrap norm $X_\nu([0,T_\nu])$ strong enough
to justify the $H^2$ solution and the quadratic products, together with an
output norm $Z_\nu$ controlling

$$
\sup_{0\le t\le T_\nu}\|r^\nu(t)\|_{L^2},
\qquad
\|P_0(r^\nu)^1(t_{2,\nu})\|_2,
\qquad
\|P_{\ne0}r^\nu(t_{j,\nu})\|_2.
$$

The linear evolution and parabolic smoothing hypotheses must produce an
explicit Duhamel constant $K_\nu(T_\nu)$ for the quadratic forcing.  A typical
bootstrap inequality has the form

$$
\|r^\nu\|_{X_\nu}
\le K_\nu(T_\nu)
\left(\varepsilon_\nu^2\|w^\nu\|_{Y_\nu}^2
+\varepsilon_\nu\|w^\nu\|_{Y_\nu}\|r^\nu\|_{X_\nu}
+\|r^\nu\|_{X_\nu}^2\right).
$$

Every occurrence of $K_\nu$, $\|w^\nu\|_{Y_\nu}$, and the time horizon must
carry its actual $\nu$ dependence.  Merely assuming they are bounded would
hide the central long-time difficulty.  Closure requires a quantitative
smallness condition that forces the remainder below all four output margins:

The preferred abstract gate makes that dependence testable.  It asks for a
mode-weighted path space $\mathcal Z_\nu$, including the infinite harmonic
tail and the endpoint traces, such that

$$
\|\nu w^\nu\|_{\mathcal Z_\nu}\le M_z,
\qquad
\|\mathcal D_\nu(f,g)\|_{\mathcal Z_\nu}
\le B\|f\|_{\mathcal Z_\nu}\|g\|_{\mathcal Z_\nu},
$$

with $M_z,B$ independent of $\nu$.  If $4B\kappa M_z<1$, a contraction or
bootstrap should yield quadratic bounds for $M^\nu,H^\nu$ and a cubic bound
for $E^\nu$.  Proving this uniform bilinear estimate through
$T_\nu\asymp\nu^{-1}$ is the principal unresolved analytic gate; it must not
be restated as an assumed generic “uniform bound.”

Closure then requires quantitative endpoint estimates that force the
remainder below all four output margins:

$$
\|P_{\ne0}r^\nu(t_{1,\nu})\|_2
<\min\{m_{\mathrm{dec}}\varepsilon_\nu b_*,m_{\mathrm{cap}}\},
$$

and, more specifically,

$$
\|E^\nu(t_{1,\nu})\|_2+\|H^\nu(t_{1,\nu})\|_2
\le\nu(C_E\kappa^3+C_H\kappa^2)
\le m_{\mathrm{dec}}\kappa\nu b_*.
$$

Taking $\kappa\nu\le\delta_0$ for small viscosity makes the minimum in the
version-2 early condition equal to the initial wave norm; the separate cap
margin remains in the ledger for the general formulation.

$$
\|P_0(r^\nu)^1(t_{2,\nu})\|_2<m_{\mathrm{str}},
\qquad
\|P_{\ne0}r^\nu(t_{2,\nu})\|_2<m_{\mathrm{wav}}.
$$

At late time the usable budgets have the form

$$
C_M\kappa^2\le m_{\mathrm{str}},
\qquad
C_E^{\mathrm{late}}\kappa^3
\le\kappa g_*-\delta_0.
$$

The first protects the streak against Reynolds-stress feedback.  The second
protects the fundamental wave.  Higher harmonics add orthogonally to the total
wave norm, but their feedback into the fundamental pair belongs in the cubic
$E^\nu$ budget.

The early comparison must also account for
$q^\nu(0)=\varepsilon_\nu w_0^\nu$ exactly.  With these inequalities, the
version-2 event follows by triangle inequalities, and

$$
\|u_0^\nu\|_{H^2}
\le(C_{\mathrm{mean}}+\kappa)\nu.
$$

## Strong-solution continuation

The closure cannot assume a general three-dimensional global strong solution.
The bootstrap must be formulated on the maximal $H^2$ interval and prove a
uniform bound that invokes the local continuation criterion through
$t_{2,\nu}$.  The regularity of the exact 2D3C base and every product estimate
must be stated explicitly.  If the chosen $X_\nu$ norm does not by itself
control continuation, a separate continuation lemma is required.

The base profile and seed will initially be taken smooth in $H^m$ with
$m\ge4$; estimates that use direct high-order commutators may raise this to
$m\ge6$.  The path space must embed at least into

$$
C([0,t_{2,\nu}];H^2_\sigma)
\cap L^2(0,t_{2,\nu};H^3_\sigma).
$$

This fixed-point/continuation package must itself imply
$T_*(u_0^\nu,\nu)>t_{2,\nu}$.  Alternatively, if the construction enforces
$C_{\mathrm{mean}}+\kappa$ below the Wei--Zhang stability constant, that
global theorem may supply continuation, but the required smallness restriction
must then be displayed in the conditional theorem.

## Shared positive/no-go quantity

For one reachable base path and one seed, define the complete handoff score

$$
\mathfrak H_\nu(\bar u^\nu,w_0^\nu)
=A_\nu(\bar u^\nu,w_0^\nu)
L_\nu(\bar u^\nu,w_0^\nu),
$$

where $A_\nu$ records the surviving early amplitude and its alignment with
the late growing directions, while $L_\nu$ records subsequent time-ordered
amplification.  The implementation must define these factors without changing
the seed between them.

This factorization is only diagnostic unless it also controls cancellation.
For an intermediate growing projection $\Pi_{\mathrm{grow}}$, the complement

$$
\mathcal U_\nu(t_2,t_*)
(I-\Pi_{\mathrm{grow}})\mathcal U_\nu(t_*,0)w_0^\nu
$$

can cancel the projected contribution.  The theorem must therefore use the
direct endpoint lower bound
$\nu\|\mathcal U_\nu(t_2,0)w_0^\nu\|_2\ge g_*$, or subtract a rigorous
complement/leakage bound strictly smaller than the projected contribution.

- The constructive route seeks an exact reachable path with
  $\mathfrak H_\nu\gtrsim\nu^{-1}$ and a closable nonlinear budget.
- The no-go route seeks a bound
  $\sup\mathfrak H_\nu=o(\nu^{-1})$ over the same reachable class, or a
  stronger lower bound on the nonlinear threshold.

This shared interface is the only reason to retain the current selected RNL
snapshots: they may be queried later against a theorem-derived profile, mode,
phase, or sign gate.  They do not trigger a new broad scan.

## Deliverables

1. A theory page containing the exact conditional theorem, constant table,
   and proof-status label.
2. A derivation of the mean, fundamental-wave, generated-harmonic, and
   remainder equations.
3. A Duhamel/bootstrap ledger that either closes every term or names the first
   missing uniform estimate.
4. A common propagator interface for constructive and no-go estimates.
5. A roadmap update linking the work to issue #1 without upgrading numerical
   evidence.

## Scope boundary and non-claims

The current interface pull request does not prove the conditional closure
theorem or the version-2 upper bound.  It does not establish spectral
stability, infinite-dimensional transient bounds, or nonlinear breakdown from
the selected finite-dimensional RNL snapshots.  It adds no broad parameter
scan and does not rewrite historical numerical logs.  Proof implementation is
the first follow-up pull request under issue #1.

## Acceptance criteria

- The statement uses the exact version-2 domain, nonhomogeneous $H^2$ norm,
  event, and quantifier order.
- The initial mean and wave together have $H^2$ size $O(\nu)$.
- One initial wave is followed through both times; late reinjection and
  snapshot reoptimization are excluded.
- The base mean is an exact reachable 2D3C solution.
- Early decay, the $\delta_0$ cap, late streak, and late wave conditions each
  have a named positive margin.
- Constants are classified by their dependence on fixed outputs, the chosen
  profile, and $\nu$.
- Mean feedback, generated harmonics, the quadratic remainder, and
  strong-solution continuation are present in the proof ledger.
- Any unresolved estimate is displayed with its required $\nu$ scaling.
- The result is initially limited to sufficiently small fixed outputs unless
  a separate continuation argument proves more.
- Frozen spectra and finite-dimensional propagators retain their numerical
  evidence labels.
- Documentation checks, proof-asset validation, lint, and the repository test
  suite pass before the draft pull request is promoted for review.
