# Conjecture Quantifier Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Record a C4 counterexample to the literal version-1 breakdown conjecture, then define and correctly label a separate relative-decay version-2 conjecture.

**Architecture:** Keep the falsification, machine-readable proof ledger, repaired definition, and project-status edits separate. The proof audit is the logical source of truth; the conjecture page exposes the mathematical API; README and roadmap summarize that distinction. Historical numerical logs and artifacts remain unchanged.

**Tech Stack:** Markdown, YAML, repository link conventions, Git, pytest, Ruff.

## Global Constraints

- Preserve the fixed domain `T_x x R_y x T_z` and the inhomogeneous norm `||u||_H2 = ||(I-Delta)u||_2`.
- Treat `eta_nu = 0` as a counterexample to the literal admissible class `eta_nu -> 0`.
- Derive the arbitrary-data forward-uniqueness step on the existing `H^2` strong-solution interval by an explicit translation-difference `L^2` estimate and Grönwall; do not substitute Wei--Zhang's small-data proposition or claim formal verification.
- Assign confidence C4 (`Locally Audited`) to the proof.
- Preserve version 1 as false; do not silently replace it.
- Define version 2 with fixed `a_0 > 0`, `delta_0 > 0`, `0 < theta < 1`, and `inf(empty) := +infinity`.
- State the version-2 matching upper bound as unresolved.
- Do not modify dated numerical research logs or result artifacts.

---

### Task 1: Persist the version-1 proof audit

**Files:**
- Create: `docs/theory/proof-assets/conjecture-v1-zero-sequence-audit.yaml`
- Create: `docs/research-log/2026-07-13-conjecture-quantifier-audit.md`

**Interfaces:**
- Consumes: `docs/problem/conjecture.md`, `docs/problem/notation.md`, and only the already-defined existence interval of its `H^2` strong solution.
- Produces: stable asset ID `couette_breakdown_v1.Prop.zero_sequence_counterexample` and a readable audit linked by Task 2.

- [ ] **Step 1: Confirm the literal source lines**

Run:

```bash
rg -n 'eta_\\nu|T_\*|delta_0|c,C' docs/problem/conjecture.md
rg -n 'T_x|R_y|T_z|H\^2' docs/problem/notation.md
```

Expected: only convergence of `eta_nu` is required; `delta_0` is positive; the domain is streamwise-translation invariant; and `T_*` is the interval on which the stated `H^2` strong solution already exists. No small-data local estimate is used in the invariance proof.

- [ ] **Step 2: Create the schema-based proof audit**

Base the YAML on the proof-audit template and include exactly four blocks:

```yaml
theorem_id: couette_breakdown_v1.Prop.zero_sequence_counterexample
source_location: docs/problem/conjecture.md:31-60
proof_strategy: Choose eta_nu = 0, propagate exact streamwise independence by translation invariance and forward strong-solution uniqueness, and contradict the later positive wave threshold.
proof_blocks:
  - block_id: admissible-zero-sequence
    goal: Exhibit an admissible fixed sequence.
    method: Boundary-case substitution.
    inputs: [The written requirement is eta_nu -> 0.]
    output: eta_nu = 0 is admissible.
    steps:
      - step_id: zero-converges
        claim: The constant zero sequence converges to zero.
        justification: Definition of convergence.
        depends_on: []
        status: clear
        hidden_lemma: null
  - block_id: exact-wave-vanishing
    goal: Determine the wave at t1.
    method: Nonnegativity of the L2 norm.
    inputs: ["||P_ne0 u(t1)||_2 <= 0."]
    output: P_ne0 u(t1) = 0 in L2.
    steps:
      - step_id: norm-zero
        claim: q(t1) vanishes.
        justification: A nonnegative norm bounded above by zero equals zero.
        depends_on: [admissible-zero-sequence]
        status: clear
        hidden_lemma: null
  - block_id: invariant-manifold
    goal: Propagate streamwise independence forward.
    method: Translate in x, derive an L2 energy estimate for the difference, and apply Grönwall on compact subintervals of the existing strong-solution interval.
    inputs:
      - q(t1) = 0.
      - The domain and equations are invariant under x-translation.
      - The translated and original velocities are H2 strong solutions on every compact subinterval before T_*.
    output: q(t) = 0 for t1 <= t < T_*.
    steps:
      - step_id: translated-solution
        claim: Every x-translate is a strong solution with the same datum at t1.
        justification: Translation covariance and q(t1) = 0.
        depends_on: [exact-wave-vanishing]
        status: expanded
        hidden_lemma: Pressure translation does not alter velocity uniqueness.
      - step_id: difference-energy-estimate
        claim: The translation difference w obeys d||w||_2^2/dt <= (1 + C nu^(-1)||grad u||_3^2)||w||_2^2.
        justification: The shear and divergence-free transport terms are L2-skew; the lift-up difference is bounded by ||w||_2^2/2; Hölder, H1-to-L6, and Young bound the remaining term by (nu/2)||grad w||_2^2 + C nu^(-1)||grad u||_3^2||w||_2^2.
        depends_on: [translated-solution]
        status: expanded
        hidden_lemma: The strong-solution regularity justifies the difference energy identity and gives grad u in L3 locally in time.
      - step_id: uniqueness-identification
        claim: The solution equals every x-translate after t1.
        justification: w(t1) = 0 and Grönwall applied to the explicit difference estimate.
        depends_on: [difference-energy-estimate]
        status: expanded
        hidden_lemma: null
  - block_id: empty-event-set
    goal: Evaluate the feasible set.
    method: Contradict the positive late wave threshold.
    inputs: [q(t2) = 0, delta_0 > 0.]
    output: The event is empty and its extended-real infimum is +infinity.
    steps:
      - step_id: late-wave-contradiction
        claim: No t2 can satisfy ||q(t2)||_2 >= delta_0.
        justification: Zero is strictly smaller than delta_0.
        depends_on: [invariant-manifold]
        status: clear
        hidden_lemma: null
      - step_id: upper-bound-failure
        claim: No finite C gives r_br,1^H2(nu; a_0, delta_0, eta = 0) <= C nu.
        justification: inf(empty) = +infinity.
        depends_on: [late-wave-contradiction]
        status: clear
        hidden_lemma: The empty-infimum convention must be explicit.
local_risks:
  - An intended but unstated positive rate makes version 1 an unclosed proposition, not a rescue of the written zero-sequence instance.
global_checks:
  - Negative sequences and zero subsequences are additional boundary cases.
  - The counterexample does not decide a separately specified relative-decay event.
external_dependencies:
  - Standard Sobolev embedding H1 -> L6 and interpolation grad u in L3 on T x R x T.
  - Standard Grönwall inequality.
confidence_level: C4
unresolved_items: []
```

- [ ] **Step 3: Create the readable audit log**

Use these exact sections:

```text
# 2026-07-13：breakdown 猜想量词审计与零序列反例
## 结论
## 原命题的闭合性分岔
## C4 反例命题
## 证明步骤账本
## 依赖 DAG 与隐藏假设
## 反方压力测试
## 对已有结果的影响
## 修复接口
```

The conclusion must distinguish: the universal/arbitrary-fixed reading is false; one suppressed intended positive rate is not a closed proposition; the lower bound survives; the repaired upper bound is open.
The proof ledger must display the translation-difference inequality from the
design, explain every skew term, and state why its coefficient is locally
integrable for an `H^2` strong solution of arbitrary size.

- [ ] **Step 4: Validate and commit**

Run:

```bash
python - <<'PY'
from pathlib import Path
import yaml

asset = yaml.safe_load(Path(
    "docs/theory/proof-assets/conjecture-v1-zero-sequence-audit.yaml"
).read_text(encoding="utf-8"))
assert asset["theorem_id"] == "couette_breakdown_v1.Prop.zero_sequence_counterexample"
assert asset["confidence_level"] == "C4"
assert len(asset["proof_blocks"]) == 4
assert asset["unresolved_items"] == []
PY
rg -n 'eta_\\nu.*0|\+\\infty|C4|不闭合|修复' \
  docs/research-log/2026-07-13-conjecture-quantifier-audit.md
git diff --check
git add docs/theory/proof-assets/conjecture-v1-zero-sequence-audit.yaml \
  docs/research-log/2026-07-13-conjecture-quantifier-audit.md
git commit -m "docs: falsify literal breakdown conjecture"
```

Expected: YAML assertions and text checks pass, and the proof assets form one commit.

---

### Task 2: Version and repair the mathematical statement

**Files:**
- Modify: `docs/problem/conjecture.md`
- Modify: `docs/theory/weak-excursion-threshold.md`

**Interfaces:**
- Consumes: Task 1's audit and `docs/superpowers/specs/2026-07-13-breakdown-definition-repair-design.md`.
- Produces: the explicitly parameterized historical symbol `r_br,1^H2(nu; a_0, delta_0, eta)`, the repaired symbol `r_br,theta^H2(nu; a_0, delta_0)`, and a closed event `B_theta(nu; a_0, delta_0)`.

- [ ] **Step 1: Preserve and label version 1**

Retain the old `eta_nu` event as the historical version-1 definition, rename
its threshold `r_br,1^H2(nu; a_0, delta_0, eta)` so the previously suppressed
rate dependency is visible, and link the C4 audit. State both scope readings:

```text
- if the assertion ranges over every fixed eta_nu -> 0, it is false;
- if eta_nu suppresses one intended but unstated positive rate, the text was not a closed proposition.
```

Do not leave any paragraph calling version 1 an unresolved work conjecture.

- [ ] **Step 2: Add the complete version-2 definition**

Fix `a_0 > 0`, `delta_0 > 0`, and `0 < theta < 1` independently of `nu`.
Set `q(t)=P_ne0 u(t)` and define `B_theta(nu;a_0,delta_0)` by

```text
q(0) != 0,
0 < t1 < t2 < T_*(u_0,nu),
||q(t1)||_2 <= theta min{||q(0)||_2,delta_0},
||P_0 u^1(t2)||_2 >= a_0,
||q(t2)||_2 >= delta_0.
```

Define

```text
r_br,theta^H2(nu;a_0,delta_0)
  = inf_{u_0 in B_theta(nu;a_0,delta_0)} ||u_0||_H2,
inf(empty) := +infinity.
```

Explain why every witness has strict early decay and strict later regrowth;
exact vanishing at `t1` is excluded by the invariant-manifold argument.

- [ ] **Step 3: State exact version-2 quantifiers and inherited lower bound**

Add the closed conjecture

```text
exists nu_0 in (0,1], exists 0 < c <= C < infinity,
for every nu in (0,nu_0):
  c nu <= r_br,theta^H2(nu;a_0,delta_0) <= C nu.
```

Allow constants to depend only on the fixed domain/norm and
`a_0,delta_0,theta`; allow witnesses and times to depend on viscosity. Keep the
two expected times explicitly heuristic. State that the existing lower-bound
reuse survives because it uses the late output, while the matching upper bound
is unresolved. If the orthogonal-output refinement is included, show
`||u(t2)||_2 >= sqrt(a_0^2+delta_0^2)` before invoking the total-output bound.

- [ ] **Step 4: Reclassify every numerical paragraph**

Every post-screen reference must say “repaired version-2 work conjecture.”
Finite-dimensional RNL/frozen evidence may guide the version-2 upper search but
must not be presented as evidence for the logical version-1 falsification.

In `docs/theory/weak-excursion-threshold.md`, replace the unversioned
breakdown-threshold corollary by a statement that its proof applies to every
event requiring the late streak output, and instantiate it for
`r_br,theta^H2`. Preserve the weak-excursion theorem itself. State that only the
version-2 matching upper bound is missing.

- [ ] **Step 5: Verify and commit**

Run:

```bash
rg -n '版本 1|版本 2|theta|inf.*varnothing|nu_0|C4|未解决' \
  docs/problem/conjecture.md
rg -n 'r_\{\\mathrm\{br\},1.*eta|r_\{\\mathrm\{br\},\\theta' \
  docs/problem/conjecture.md docs/theory/weak-excursion-threshold.md
git diff --check
git add docs/problem/conjecture.md docs/theory/weak-excursion-threshold.md
git commit -m "docs: define repaired breakdown conjecture"
```

Expected: both symbols, the empty-infimum convention, all asymptotic quantifiers, and the open status are explicit.

---

### Task 3: Align project-level status and verify the branch

**Files:**
- Modify: `README.md`
- Modify: `docs/roadmap/research-stages.md`
- Modify: `docs/literature/evidence-matrix.md`
- Modify: `docs/literature/2026-07-13-theory-numerics-update.md`
- Modify: `docs/literature/stage-4-rnl-optimization.md`

**Interfaces:**
- Consumes: Task 2's versioned statement.
- Produces: project summaries that distinguish the solved falsification from the open repaired problem.

- [ ] **Step 1: Update README**

Near the opening problem statement, add a concise status note with links:

```text
字面版本 1 因 eta_nu = 0 使 breakdown 事件为空而为假。当前研究目标是另行闭合量词的固定相对衰减版本 2；其下界已知，匹配上界仍开放。
```

Do not alter descriptions of existing numerical artifacts.

- [ ] **Step 2: Update roadmap**

Change stage 0 from “first version complete” to “version 1 falsified by a
quantifier boundary case; version 2 definition fixed.” Replace the claim that
the current numerical result “does not refute the main conjecture” with: it does
not decide version 2, while version 1 was independently falsified by the zero
sequence. Link the conjecture page and proof audit.

- [ ] **Step 3: Align active literature status without rewriting evidence**

In the evidence matrix and stage-4 literature interface, relabel the imported
lower bound as applying to the repaired version-2 threshold. In the dated
theory/numerics update, add a short top-of-file post-audit notice: its literature
search remains valid, its unversioned `r_br` discussion should now be read as
version 2, and version 1 is separately falsified by the linked zero-sequence
audit. Explicitly label the update's final `eta_nu` item as a version-1 issue.
Do not alter paper descriptions, source grades, or numerical conclusions.

- [ ] **Step 4: Run full verification**

Run:

```bash
pytest -q
ruff check .
python - <<'PY'
from pathlib import Path
import yaml

asset = yaml.safe_load(Path(
    "docs/theory/proof-assets/conjecture-v1-zero-sequence-audit.yaml"
).read_text(encoding="utf-8"))
assert asset["confidence_level"] == "C4"
assert asset["unresolved_items"] == []
for source in (Path("README.md"), Path("docs/roadmap/research-stages.md")):
    text = source.read_text(encoding="utf-8")
    assert "版本 1" in text and "版本 2" in text
PY
rg -n '版本 1|版本 2|量词审计|r_\{\\mathrm\{br\},\\theta' \
  docs/literature/evidence-matrix.md \
  docs/literature/2026-07-13-theory-numerics-update.md \
  docs/literature/stage-4-rnl-optimization.md
active_status_files=(
  README.md
  docs/problem/conjecture.md
  docs/theory/weak-excursion-threshold.md
  docs/roadmap/research-stages.md
  docs/literature/evidence-matrix.md
  docs/literature/2026-07-13-theory-numerics-update.md
  docs/literature/stage-4-rnl-optimization.md
)
if rg -n -F 'r_{\mathrm{br}}' "${active_status_files[@]}"; then exit 1; fi
if rg -n -F 'r_{\rm br}' "${active_status_files[@]}"; then exit 1; fi
if rg -n '未否定主猜想|不否定主猜想|没有否定.*主猜想|不改变.*主猜想' \
  "${active_status_files[@]}"; then exit 1; fi
git diff --check
git status --short
```

Expected: tests and lint pass, the proof asset validates, both summaries name both versions, and only planned files are changed. No Python file is touched, so the repository's pre-existing whole-tree formatter drift is outside this documentation batch.

- [ ] **Step 5: Commit and review**

```bash
git add README.md docs/roadmap/research-stages.md \
  docs/literature/evidence-matrix.md \
  docs/literature/2026-07-13-theory-numerics-update.md \
  docs/literature/stage-4-rnl-optimization.md
git commit -m "docs: align research status with conjecture audit"
```

After the commit, generate a base-to-HEAD review package. Dispatch an
independent mathematical skeptic and a documentation/spec reviewer, repair all
Critical or Important findings, and repeat full verification before integration.
