# Version-2 Conditional Closure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove a rigorous abstract implication from one reachable nonautonomous wave handoff and one viscosity-uniform bilinear Duhamel bound to a full Navier--Stokes version-2 witness of $H^2$ size $O(\nu)$.

**Architecture:** Work around one exact scaled 2D3C base and one real $\pm k$ wave pair.  State the propagator and path-space hypotheses as a mathematical API, derive the full mean/fundamental/higher-harmonic Duhamel ledger, and close a small-$\kappa$ fixed point whose endpoint traces imply membership in $\mathcal B_\theta$.  Keep the concrete construction of a path satisfying the propagator hypotheses, and the proof of the long-time bilinear path-space estimate, as explicitly named gates under GitHub issue #1.

**Tech Stack:** Markdown, YAML proof assets, Leray-projected Navier--Stokes equations, streamwise Fourier projections, Banach fixed-point estimates, pytest, Ruff, Python build tooling, Git.

## Global Constraints

- Use only (\Omega=\mathbb T_x\times\mathbb R_y\times\mathbb T_z), (\mathbb T=\mathbb R/\mathbb Z), and the nonhomogeneous norm (\|f\|_{H^2}=\|(I-\Delta)f\|_2).
- Preserve the distinction between the false literal version 1 and the open repaired version 2.
- Fix (a_0,\delta_0>0) and (0<\theta<1) before (\nu\to0); the first conditional theorem covers sufficiently small but fixed outputs only.
- Use the exact physical base (b_\nu(t)=(S(\nu t),\nu V(\nu t),\nu W(\nu t))); never confuse the slow roll ((V,W)) with the physical roll (\nu(V,W)).
- Follow one real (\pm k) seed through both witness times; do not reinsert or reoptimize a late wave.
- Require (\|\phi_\nu\|_{H^2}=1) and (\|\phi_\nu\|_2\ge c_\phi>0) uniformly in viscosity.
- Use a direct full-endpoint lower bound, or a projected lower bound minus a strictly smaller complement estimate; an operator norm alone is insufficient.
- Track the mean correction, fundamental correction, all generated nonfundamental harmonics, and the infinite harmonic tail.
- Display every (\nu)-dependent time, propagation constant, smoothing constant, and trace weight.
- Treat the (T_\nu\asymp\nu^{-1}) bilinear Duhamel estimate as the concrete unresolved analytic gate until it is proved for a specified path space.
- Do not add a broad numerical scan.  Numerical work requires a theorem-derived profile, mode, phase, sign, or time-window gate.
- Do not claim that the conditional theorem proves the version-2 upper bound; it proves that a separately verified propagator/path-space package would imply that upper bound.

---

### Task 1: Publish the conditional theorem API

**Files:**
- Create: `docs/theory/v2-conditional-closure.md`
- Modify: `tests/test_repository_docs.py`

**Interfaces:**
- Consumes: `docs/problem/conjecture.md`, `docs/problem/notation.md`, `docs/theory/weak-excursion-threshold.md`, and `docs/superpowers/specs/2026-07-13-v2-conditional-closure-design.md`.
- Produces: a stable theorem name `couette_breakdown_v2.Thm.conditional_nonlinear_closure`, exact hypothesis labels `H1`--`H8`, and a conclusion stated as membership in `B_theta`.

- [ ] **Step 1: Write the failing repository contract test**

Add the theory page to `test_required_research_documents_exist` and add this test:

```python
def test_v2_conditional_closure_contract() -> None:
    path = Path("docs/theory/v2-conditional-closure.md")
    text = path.read_text(encoding="utf-8")
    for token in (
        "couette_breakdown_v2.Thm.conditional_nonlinear_closure",
        "H1",
        "H8",
        r"\mathcal B_\theta",
        r"\|u_0^\nu\|_{H^2}\le C\nu",
        "real $\\pm k$",
        "unresolved analytic gate",
    ):
        assert token in text
```

- [ ] **Step 2: Run the new test and verify the missing-page failure**

Run:

```bash
python3 -m pytest tests/test_repository_docs.py::test_v2_conditional_closure_contract -q
```

Expected: failure because `docs/theory/v2-conditional-closure.md` does not yet exist.

- [ ] **Step 3: Write the theorem statement**

Create the theory page with these exact mathematical components:

```text
# Version-2 conditional nonlinear closure

Evidence label: conditional direct consequence; it is not the v2 upper bound.
Theorem ID: couette_breakdown_v2.Thm.conditional_nonlinear_closure.

H1: fixed domain, norm, outputs, theta, and sufficiently small fixed-output range.
H2: exact base b_nu(t)=(S(nu t),nu V(nu t),nu W(nu t)),
    ||b_nu(0)||_H2 <= C_b nu.
H3: one real $\pm k$ seed phi_nu with ||phi_nu||_H2=1 and
    ||phi_nu||_2 >= c_phi.
H4: t1 in [c1 nu^(-1/3),c2 nu^(-1/3)] and
    t2=tau_2/nu with tau_2 in [tau_-,tau_+].
H5: ||U_nu(t1,0)phi_nu||_2 <= (theta-2 sigma)||phi_nu||_2.
H6: ||S(nu t2)||_2 >= a0+mu_s and
    nu||U_nu(t2,0)phi_nu||_2 >= g_*.
H7: a mode-weighted Z_nu path space embeds into
    C([0,t2];H2_sigma) intersect L2(0,t2;H3_sigma), and has constants
    M_z,B,T_early,T_mean,T_fund independent of nu:
    ||nu U_nu(.,0)phi_nu||_Z <= M_z,
    ||D_nu(f,g)||_Z <= B||f||_Z||g||_Z,
    nu^(-1)||P_ne0 f(t1)||_2 <= T_early||f||_Z,
    ||P_0 f^1(t2)||_2 <= T_mean||f||_Z,
    ||P_{+/-k}f(t2)||_2 <= T_fund||f||_Z.
H8: one fixed kappa satisfies the contraction and margin inequalities
    listed below.

Unresolved analytic gate: verify H6 and H7 for one concrete reachable path.

Conclusion: for all sufficiently small nu,
u_0^nu=b_nu(0)+kappa nu phi_nu belongs to
B_theta(nu;a0,delta0), T_*(u_0^nu,nu)>t2, and
||u_0^nu||_H2 <= (C_b+kappa)nu.
```

State the `H8` inequalities explicitly:

$$
4B\kappa M_z<1,
\qquad
C_{\mathrm{early}}\kappa^2
\le\sigma\kappa c_\phi,
$$

$$
C_M\kappa^2\le\mu_s,
\qquad
C_E^{\mathrm{late}}\kappa^3
\le\kappa g_*-\delta_0,
\qquad
\kappa g_*>\delta_0.
$$

Define the margin constants from the uniform trace maps rather than leaving
them implicit:

$$
C_{\mathrm{early}}=4BM_z^2T_{\mathrm{early}},
\qquad
C_M=4BM_z^2T_{\mathrm{mean}},
\qquad
C_E^{\mathrm{late}}=12B^2M_z^3T_{\mathrm{fund}}.
$$

Classify every constant as fixed-output dependent, profile dependent, uniform in (\nu), or explicitly viscosity dependent.  State that the direct endpoint bound in `H6` already includes all projected/complement cancellation; if it is replaced by a growing projection, require a strict leakage estimate.

- [ ] **Step 4: Run the targeted test and commit**

Run:

```bash
python3 -m pytest tests/test_repository_docs.py::test_v2_conditional_closure_contract -q
git diff --check
```

Expected: the targeted test passes and the diff check is clean.

Commit:

```bash
git add tests/test_repository_docs.py docs/theory/v2-conditional-closure.md
git commit -m "docs: state v2 conditional closure theorem"
```

---

### Task 2: Derive the exact mode and source ledger

**Files:**
- Create: `docs/theory/v2-closure-equations.md`
- Create: `docs/theory/proof-assets/v2-conditional-closure-audit.yaml`
- Modify: `tests/test_repository_docs.py`

**Interfaces:**
- Consumes: Task 1's `H1`--`H8`, the full linear evolution family `mathscr U_nu`, and its wave restriction `mathcal U_nu`.
- Produces: named components `M_nu`, `E_nu`, `H_nu`, bilinear operator `D_nu`, and proof blocks consumed by Task 3.

- [ ] **Step 1: Write failing existence and schema tests**

Add both files to the required-document list and add:

```python
def test_v2_conditional_closure_proof_asset_contract() -> None:
    import yaml

    path = Path(
        "docs/theory/proof-assets/v2-conditional-closure-audit.yaml"
    )
    asset = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert asset["theorem_id"] == (
        "couette_breakdown_v2.Thm.conditional_nonlinear_closure"
    )
    assert [block["block_id"] for block in asset["proof_blocks"]] == [
        "exact-decomposition",
        "fixed-point",
        "fourier-orders",
        "early-trace",
        "late-outputs",
        "continuation-and-size",
    ]
    assert asset["concrete_unresolved_gate"] == (
        "viscosity-uniform mode-weighted Duhamel bound through t2~nu^(-1)"
    )
```

- [ ] **Step 2: Run the schema test and verify the missing-asset failure**

Run:

```bash
python3 -m pytest tests/test_repository_docs.py::test_v2_conditional_closure_proof_asset_contract -q
```

Expected: failure because the proof asset does not yet exist.

- [ ] **Step 3: Write the exact projected equations**

Define

$$
v=u-b_\nu,
\qquad
z_\nu(t)=\mathcal U_\nu(t,0)\phi_\nu,
$$

$$
v=\kappa\nu z_\nu+M_\nu+E_\nu+H_\nu,
$$

$$
M_\nu=P_0v,
\quad
E_\nu=P_{\{\pm k\}}v-\kappa\nu z_\nu,
\quad
H_\nu=P_{\mathbb Z\setminus\{0,\pm k\}}v.
$$

Let

$$
\mathcal D_\nu(f,g)(t)
=-\int_0^t\mathscr U_\nu(t,s)
\mathbb P\nabla\!\cdot(f\otimes g)(s)\,ds.
$$

Record the full fixed-point identity

$$
v=\kappa\nu z_\nu+\mathcal D_\nu(v,v),
$$

and the Fourier selection rules

$$
P_{\{\pm k\}}\mathcal D_\nu(z_\nu,z_\nu)=0,
$$

$$
M_\nu+H_\nu
=P_{\mathbb Z\setminus\{\pm k\}}\mathcal D_\nu(v,v),
$$

$$
E_\nu=P_{\{\pm k\}}
\left[
\mathcal D_\nu(\kappa\nu z_\nu,v-\kappa\nu z_\nu)
+\mathcal D_\nu(v-\kappa\nu z_\nu,\kappa\nu z_\nu)
+\mathcal D_\nu(v-\kappa\nu z_\nu,v-\kappa\nu z_\nu)
\right],
$$

so the nonsymmetric convection slots are not silently identified.  Include a
table for the generated modes: `(+k)+(-k)->0`, `(+k)+(+k)->+2k`,
`(-k)+(-k)->-2k`, and interaction with the quadratic correction returning
to `±k` at cubic order.

- [ ] **Step 4: Create the proof-audit skeleton with explicit statuses**

The YAML must contain the six tested block IDs.  Each block must list its
inputs, output, individual steps, and whether the step is algebraic,
conditional on `H7`, or the concrete unresolved path-space gate.  Set:

```yaml
theorem_id: couette_breakdown_v2.Thm.conditional_nonlinear_closure
confidence_level: C3
concrete_unresolved_gate: viscosity-uniform mode-weighted Duhamel bound through t2~nu^(-1)
conditional_theorem_unresolved_items:
  - Complete the fixed-point and endpoint-margin proof under H1--H8.
```

Do not list profile construction or proof of `H7` as a logical gap inside the
conditional implication; list them under `external_positive_route_gates`.

- [ ] **Step 5: Run tests and commit**

Run:

```bash
python3 -m pytest tests/test_repository_docs.py -q
git diff --check
```

Expected: all repository-document tests pass.

Commit:

```bash
git add tests/test_repository_docs.py \
  docs/theory/v2-closure-equations.md \
  docs/theory/proof-assets/v2-conditional-closure-audit.yaml
git commit -m "docs: derive v2 closure source ledger"
```

---

### Task 3: Close the abstract Duhamel/bootstrap implication

**Files:**
- Modify: `docs/theory/v2-conditional-closure.md`
- Modify: `docs/theory/v2-closure-equations.md`
- Modify: `docs/theory/proof-assets/v2-conditional-closure-audit.yaml`
- Modify: `tests/test_repository_docs.py`

**Interfaces:**
- Consumes: `H1`--`H8`, `M_z`, `B`, the early trace constant, the late mean/fundamental trace constants, and the mode ledger from Task 2.
- Produces: a C4 proof of the conditional implication, with the concrete verification of `H6` and `H7` still open for the positive route.

- [ ] **Step 1: Tighten the test to require a closed conditional proof**

Extend the proof-asset test with:

```python
    assert asset["confidence_level"] == "C4"
    assert asset["conditional_theorem_unresolved_items"] == []
    assert all(
        step["status"] in {"clear", "expanded", "assumption"}
        for block in asset["proof_blocks"]
        for step in block["steps"]
    )
```

- [ ] **Step 2: Run the test and verify that the C3 skeleton fails**

Run:

```bash
python3 -m pytest tests/test_repository_docs.py::test_v2_conditional_closure_proof_asset_contract -q
```

Expected: failure because the asset is still C3 and contains one unresolved
item in the conditional implication.

- [ ] **Step 3: Prove the fixed-point estimate**

In the ball

$$
\mathbb B=\{v:\|v\|_{\mathcal Z_\nu}\le2\kappa M_z\},
$$

show that

$$
\|\kappa\nu z_\nu+\mathcal D_\nu(v,v)\|_{\mathcal Z_\nu}
\le\kappa M_z+4B\kappa^2M_z^2
\le2\kappa M_z,
$$

and that the map is a contraction because

$$
\|\mathcal D_\nu(v,v)-\mathcal D_\nu(\widetilde v,\widetilde v)\|_{\mathcal Z_\nu}
\le4B\kappa M_z\|v-\widetilde v\|_{\mathcal Z_\nu}.
$$

Conclude

$$
\|v-\kappa\nu z_\nu\|_{\mathcal Z_\nu}
\le4B\kappa^2M_z^2.
$$

Use the Fourier selection rule to improve the fundamental correction to

$$
\|E_\nu\|_{\mathcal Z_\nu}
\le 12B^2M_z^3\kappa^3
=C_E\kappa^3,
$$

where the last estimate uses (4B\kappa M_z\le1).  If the implementation
chooses a strict contraction denominator instead, display the resulting
rational constant rather than using an unspecified one.

- [ ] **Step 4: Prove the early event inequality**

Use the early trace component of `H7` and `H8` to show

$$
\|E_\nu(t_1)\|_2+\|H_\nu(t_1)\|_2
\le\sigma\kappa\nu c_\phi.
$$

Then

$$
\|q(t_1)\|_2
\le(\theta-2\sigma)\kappa\nu\|\phi_\nu\|_2
+\sigma\kappa\nu c_\phi
<\theta\|q(0)\|_2.
$$

For sufficiently small viscosity,

$$
\|q(0)\|_2=\kappa\nu\|\phi_\nu\|_2\le\delta_0,
$$

so this is exactly the minimum required in the version-2 event.  The later
positive wave output and forward invariance imply (q(t_1)\ne0).

- [ ] **Step 5: Prove the late streak and wave inequalities**

Use the late trace components of `H7` and `H8`:

$$
\|P_0v^1(t_2)\|_2\le C_M\kappa^2\le\mu_s,
$$

$$
\|E_\nu(t_2)\|_2\le C_E^{\mathrm{late}}\kappa^3
\le\kappa g_*-\delta_0.
$$

Deduce

$$
\|P_0u^1(t_2)\|_2\ge a_0,
$$

and, by the direct full-endpoint lower bound for the fundamental pair,

$$
\|q(t_2)\|_2
\ge\|P_{\{\pm k\}}q(t_2)\|_2
\ge\kappa g_*-C_E^{\mathrm{late}}\kappa^3
\ge\delta_0.
$$

Explain that nonfundamental harmonics are orthogonal additions to the late
wave norm, while their feedback into the fundamental is already contained in
(E_\nu).

- [ ] **Step 6: Close continuation and initial size**

Use the embedding in `H7` to identify the fixed point with an (H^2) strong
solution on ([0,t_2]), hence (T_*>t_2).  If this identification requires a
standard local uniqueness result, state it and verify its hypotheses from

$$
v\in C([0,t_2];H^2_\sigma)\cap L^2(0,t_2;H^3_\sigma).
$$

Finally write

$$
\|u_0^\nu\|_{H^2}
\le\|b_\nu(0)\|_{H^2}+\kappa\nu\|\phi_\nu\|_{H^2}
\le(C_b+\kappa)\nu.
$$

Update the proof asset to C4 and clear
`conditional_theorem_unresolved_items`.  Retain `H6`/`H7` verification and
profile construction under `external_positive_route_gates`.

- [ ] **Step 7: Run the proof-asset and document tests, then commit**

Run:

```bash
python3 -m pytest tests/test_repository_docs.py -q
python3 -c 'import pathlib,yaml; a=yaml.safe_load(pathlib.Path("docs/theory/proof-assets/v2-conditional-closure-audit.yaml").read_text()); assert a["confidence_level"] == "C4"; assert a["conditional_theorem_unresolved_items"] == []'
git diff --check
```

Expected: all commands exit successfully.

Commit:

```bash
git add tests/test_repository_docs.py \
  docs/theory/v2-conditional-closure.md \
  docs/theory/v2-closure-equations.md \
  docs/theory/proof-assets/v2-conditional-closure-audit.yaml
git commit -m "docs: prove conditional v2 nonlinear closure"
```

---

### Task 4: Link the completed conditional theorem and review the proof package

**Files:**
- Modify: `README.md`
- Modify: `docs/roadmap/research-stages.md`
- Modify: `tests/test_repository_docs.py`

**Interfaces:**
- Consumes: the C4 conditional theorem from Task 3 and the still-open concrete `H6`/`H7` gates.
- Produces: project status that preserves the existing analytic-first priority and links the newly completed conditional theorem, equation ledger, and proof asset.

- [ ] **Step 1: Write a failing theorem-link test**

Add:

```python
def test_active_roadmap_links_v2_closure_proof_package() -> None:
    roadmap = Path("docs/roadmap/research-stages.md").read_text(
        encoding="utf-8"
    )
    for token in (
        "../theory/v2-conditional-closure.md",
        "../theory/v2-closure-equations.md",
        "../theory/proof-assets/v2-conditional-closure-audit.yaml",
    ):
        assert token in roadmap
```

- [ ] **Step 2: Run the test and verify the new proof-package links are absent**

Run:

```bash
python3 -m pytest tests/test_repository_docs.py::test_active_roadmap_links_v2_closure_proof_package -q
```

Expected: failure because the current analytic-first roadmap links the design
and plan but not the theorem, equation ledger, or proof asset created by Tasks
1--3.

- [ ] **Step 3: Update README and roadmap without changing historical logs**

Preserve the current analytic-first priority list.  Add links from `README.md`
and the roadmap to the theorem page, equation ledger, proof asset, design,
plan, and GitHub issue #1.  State explicitly that the C4 result proves only
the conditional implication and that the concrete path-space estimate and
reachable propagator lower bound remain open.  Keep targeted use of the eight
base/refined RNL candidates behind the existing theorem-derived gate.

- [ ] **Step 4: Run full verification**

Run each command from the repository root:

```bash
python3 -m pytest tests/test_repository_docs.py -q
python3 -m pytest -q
ruff check . --no-cache
python3 -m build --no-isolation
git diff --check master...HEAD
```

Expected: all tests pass, Ruff reports no errors, both sdist and wheel build,
and the complete branch diff has no whitespace errors.

Run the status guards:

```bash
rg -n 'conditional nonlinear closure|mode-weighted Duhamel|theorem-derived targeted gate|GitHub issue #1' \
  README.md docs/roadmap/research-stages.md docs/theory/v2-conditional-closure.md
rg -n 'T[O]DO|T[B]D|F[I]XME' \
  docs/theory/v2-conditional-closure.md \
  docs/theory/v2-closure-equations.md \
  docs/superpowers/specs/2026-07-13-v2-conditional-closure-design.md \
  docs/superpowers/plans/2026-07-13-v2-conditional-closure.md
```

Expected: the first command finds all status tokens; the second command has
exit status 1 because no unfinished marker occurs.

- [ ] **Step 5: Commit and request independent review**

Commit:

```bash
git add README.md docs/roadmap/research-stages.md tests/test_repository_docs.py
git commit -m "docs: prioritize v2 analytic closure gates"
```

Request two independent reviews over `master...HEAD`:

1. a mathematical skeptic checks the fixed-point constants, Fourier selection
   rules, endpoint margin algebra, and continuation argument;
2. a specification reviewer checks issue #1 coverage, evidence labels,
   non-claims, links, and test commands.

Repair every critical or important finding in separate commits, rerun the
full verification commands, and only then mark the follow-up pull request
ready for review.  Keep issue #1 open until the concrete positive or no-go
route proves or refutes the version-2 scaling.
