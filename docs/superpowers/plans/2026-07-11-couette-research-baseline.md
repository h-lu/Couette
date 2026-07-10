# Couette Research Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a documented, tested, and reproducible Python research baseline for the three-dimensional Couette $H^2$ matched streak-breakdown conjecture.

**Architecture:** Keep analytic benchmark models in a small importable `src/couette` library, with experiment runners and a CLI as thin orchestration layers. Store mathematical claims and evidence levels in `docs`, and write every numerical run into a content-addressed result directory with structured data, figures, and provenance.

**Tech Stack:** Python 3.11+, NumPy, SciPy, Matplotlib, PyYAML, pytest, Ruff, setuptools

## Global Constraints

- The primary domain is $\mathbb T_x\times\mathbb R_y\times\mathbb T_z$.
- Chinese is the primary research-document language; code identifiers and public APIs use English.
- The first release implements lift-up and enhanced-dissipation benchmarks, not a three-dimensional Navier–Stokes solver.
- Claims are labeled as proved fact, direct consequence, numerical evidence, or working conjecture.
- Generated data are content-addressed by canonical configuration; different configurations never silently overwrite one another.
- Floating-point decay calculations retain a logarithmic representation.
- The code is licensed under MIT and the repository supplies citation metadata.

## File Map

- `pyproject.toml`: package metadata, dependencies, CLI entry point, pytest and Ruff configuration.
- `src/couette/models/lift_up.py`: exact one-mode roll/streak benchmark.
- `src/couette/models/enhanced_dissipation.py`: exact shearing-wave dissipation benchmark.
- `src/couette/diagnostics/scaling.py`: log-log power-law regression.
- `src/couette/numerics/quadrature.py`: independent quadrature cross-check.
- `src/couette/io.py`: YAML loading, content-addressed run directories, CSV/JSON, and provenance.
- `src/couette/plotting/benchmarks.py`: deterministic benchmark figures.
- `src/couette/experiments/lift_up.py`: lift-up parameter scan.
- `src/couette/experiments/enhanced_dissipation.py`: enhanced-dissipation scan.
- `src/couette/cli.py`: `lift-up`, `enhanced-dissipation`, and `reproduce --all` commands.
- `configs/*.yaml`: reviewed default experiment parameters.
- `tests/`: unit, workflow, and CLI checks.
- `docs/`: problem statement, notation, theory, evidence matrix, roadmap, stage-2 interface, and research log.
- `references/references.bib`: curated bibliography corresponding to the evidence matrix.

---

### Task 1: Package skeleton and exact lift-up model

**Files:**
- Create: `pyproject.toml`
- Create: `src/couette/__init__.py`
- Create: `src/couette/models/__init__.py`
- Create: `src/couette/models/lift_up.py`
- Test: `tests/test_lift_up.py`

**Interfaces:**
- Produces: `LiftUpParameters(nu: float, laplacian_eigenvalue: float, epsilon: float)`.
- Produces: `LiftUpModel.roll(times)`, `streak(times)`, `peak_time()`, and `peak_streak()`.
- All array-valued methods accept an array-like object and return `numpy.ndarray`.

- [x] **Step 1: Write the model tests**

```python
import numpy as np
import pytest

from couette.models.lift_up import LiftUpModel, LiftUpParameters


def test_lift_up_matches_closed_form_peak() -> None:
    model = LiftUpModel(LiftUpParameters(0.02, 2.5, 0.004))
    assert model.peak_time() == pytest.approx(20.0)
    assert model.peak_streak() == pytest.approx(0.004 / (np.e * 0.02 * 2.5))
    assert model.streak(np.array([model.peak_time()]))[0] == pytest.approx(
        model.peak_streak()
    )


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"nu": 0.0, "laplacian_eigenvalue": 1.0, "epsilon": 0.1}, "nu"),
        ({"nu": 0.1, "laplacian_eigenvalue": 0.0, "epsilon": 0.1}, "laplacian_eigenvalue"),
        ({"nu": 0.1, "laplacian_eigenvalue": 1.0, "epsilon": -0.1}, "epsilon"),
    ],
)
def test_lift_up_rejects_invalid_parameters(kwargs: dict[str, float], field: str) -> None:
    with pytest.raises(ValueError, match=field):
        LiftUpParameters(**kwargs)


def test_lift_up_rejects_negative_times() -> None:
    model = LiftUpModel(LiftUpParameters(0.1, 1.0, 0.01))
    with pytest.raises(ValueError, match="times"):
        model.roll(np.array([-1.0, 0.0]))
```

- [x] **Step 2: Confirm that the tests fail before implementation**

Run: `python -m pytest tests/test_lift_up.py -q`  
Expected: collection fails because `couette.models.lift_up` does not exist.

- [x] **Step 3: Add packaging and the minimal exact model**

`pyproject.toml` defines Python `>=3.11`, runtime dependencies `numpy`, `scipy`, `matplotlib`, and `pyyaml`, the `couette = "couette.cli:main"` entry point, and development dependencies `pytest` and `ruff`.

`src/couette/models/lift_up.py` implements:

```python
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class LiftUpParameters:
    nu: float
    laplacian_eigenvalue: float
    epsilon: float

    def __post_init__(self) -> None:
        if self.nu <= 0:
            raise ValueError("nu must be positive")
        if self.laplacian_eigenvalue <= 0:
            raise ValueError("laplacian_eigenvalue must be positive")
        if self.epsilon < 0:
            raise ValueError("epsilon must be nonnegative")


class LiftUpModel:
    def __init__(self, parameters: LiftUpParameters) -> None:
        self.parameters = parameters

    @staticmethod
    def _times(values: ArrayLike) -> NDArray[np.float64]:
        times = np.asarray(values, dtype=float)
        if np.any(times < 0):
            raise ValueError("times must be nonnegative")
        return times

    def roll(self, times: ArrayLike) -> NDArray[np.float64]:
        t = self._times(times)
        p = self.parameters
        return p.epsilon * np.exp(-p.nu * p.laplacian_eigenvalue * t)

    def streak(self, times: ArrayLike) -> NDArray[np.float64]:
        t = self._times(times)
        return t * self.roll(t)

    def peak_time(self) -> float:
        p = self.parameters
        return 1.0 / (p.nu * p.laplacian_eigenvalue)

    def peak_streak(self) -> float:
        p = self.parameters
        return p.epsilon / (np.e * p.nu * p.laplacian_eigenvalue)
```

- [x] **Step 4: Run model tests and lint**

Run: `python -m pytest tests/test_lift_up.py -q && python -m ruff check src/couette/models tests/test_lift_up.py`  
Expected: all lift-up tests pass and Ruff reports no errors.

- [x] **Step 5: Commit the lift-up model**

```bash
git add pyproject.toml src/couette tests/test_lift_up.py
git commit -m "feat: add exact lift-up benchmark"
```

---

### Task 2: Enhanced dissipation, quadrature, and scaling diagnostics

**Files:**
- Create: `src/couette/models/enhanced_dissipation.py`
- Create: `src/couette/diagnostics/__init__.py`
- Create: `src/couette/diagnostics/scaling.py`
- Create: `src/couette/numerics/__init__.py`
- Create: `src/couette/numerics/quadrature.py`
- Test: `tests/test_enhanced_dissipation.py`
- Test: `tests/test_scaling.py`

**Interfaces:**
- Produces: `ShearingWaveParameters(nu: float, k: float, eta: float, ell: float)`.
- Produces: `ShearingWaveModel.integrated_wavenumber(times)`, `log_decay(times)`, `decay(times)`, and `dissipation_time(threshold)`.
- Produces: `integrated_wavenumber_quad(parameters, time)` for an independent SciPy quadrature check.
- Produces: `PowerLawFit(exponent, prefactor, r_squared)` and `fit_power_law(x, y)`.

- [x] **Step 1: Write enhanced-dissipation and scaling tests**

```python
import numpy as np
import pytest

from couette.models.enhanced_dissipation import (
    ShearingWaveModel,
    ShearingWaveParameters,
)
from couette.numerics.quadrature import integrated_wavenumber_quad


def test_closed_form_integral_matches_quadrature() -> None:
    parameters = ShearingWaveParameters(nu=1e-3, k=2.0, eta=-0.5, ell=1.5)
    model = ShearingWaveModel(parameters)
    expected = integrated_wavenumber_quad(parameters, 7.0)
    assert model.integrated_wavenumber(np.array([7.0]))[0] == pytest.approx(expected)


def test_dissipation_time_hits_requested_threshold() -> None:
    model = ShearingWaveModel(ShearingWaveParameters(1e-4, 1.0, 0.0, 0.0))
    time = model.dissipation_time(np.e ** -1)
    assert model.log_decay(np.array([time]))[0] == pytest.approx(-1.0)


def test_log_decay_remains_finite_when_decay_underflows() -> None:
    model = ShearingWaveModel(ShearingWaveParameters(1e-4, 1.0, 0.0, 0.0))
    assert np.isfinite(model.log_decay(np.array([1e6]))[0])
    assert model.decay(np.array([1e6]))[0] == 0.0
```

```python
import numpy as np
import pytest

from couette.diagnostics.scaling import fit_power_law


def test_power_law_fit_recovers_exponent() -> None:
    x = np.logspace(-6, -2, 9)
    fit = fit_power_law(x, 3.5 * x ** (-1.0 / 3.0))
    assert fit.exponent == pytest.approx(-1.0 / 3.0)
    assert fit.prefactor == pytest.approx(3.5)
    assert fit.r_squared == pytest.approx(1.0)


def test_power_law_fit_rejects_nonpositive_data() -> None:
    with pytest.raises(ValueError, match="positive"):
        fit_power_law(np.array([1.0, 2.0]), np.array([1.0, 0.0]))
```

- [x] **Step 2: Confirm that the new tests fail**

Run: `python -m pytest tests/test_enhanced_dissipation.py tests/test_scaling.py -q`  
Expected: collection fails because the enhanced-dissipation and diagnostics modules do not exist.

- [x] **Step 3: Implement the analytic model, independent quadrature, and regression**

The shearing-wave model validates `nu > 0` and `k != 0`, evaluates

```python
integral = (
    (p.k**2 + p.eta**2 + p.ell**2) * t
    - p.eta * p.k * t**2
    + (p.k**2 / 3.0) * t**3
)
```

returns `-p.nu * integral` from `log_decay`, clips that value to NumPy's representable exponential interval in `decay`, and uses `scipy.optimize.brentq` with a doubled upper bracket until `log_decay(upper) <= log(threshold)`.

`integrated_wavenumber_quad` calls:

```python
quad(
    lambda s: parameters.k**2
    + (parameters.eta - parameters.k * s) ** 2
    + parameters.ell**2,
    0.0,
    time,
)[0]
```

`fit_power_law` checks one-dimensional arrays with at least two positive finite points, performs `np.polyfit(np.log(x), np.log(y), 1)`, and returns the exponent, `exp(intercept)`, and the coefficient of determination.

- [x] **Step 4: Run focused tests and lint**

Run: `python -m pytest tests/test_enhanced_dissipation.py tests/test_scaling.py -q && python -m ruff check src/couette tests`  
Expected: all focused tests pass and Ruff reports no errors.

- [x] **Step 5: Commit the dissipation and scaling layer**

```bash
git add src/couette tests/test_enhanced_dissipation.py tests/test_scaling.py
git commit -m "feat: add enhanced dissipation diagnostics"
```

---

### Task 3: Reproducible experiments, plotting, and CLI

**Files:**
- Create: `src/couette/io.py`
- Create: `src/couette/plotting/__init__.py`
- Create: `src/couette/plotting/benchmarks.py`
- Create: `src/couette/experiments/__init__.py`
- Create: `src/couette/experiments/lift_up.py`
- Create: `src/couette/experiments/enhanced_dissipation.py`
- Create: `src/couette/cli.py`
- Create: `configs/lift_up.yaml`
- Create: `configs/enhanced_dissipation.yaml`
- Create: `Makefile`
- Test: `tests/test_io.py`
- Test: `tests/test_workflows.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: the two exact models and `fit_power_law`.
- Produces: `load_yaml`, `config_digest`, `prepare_run_directory`, `write_json`, `write_csv`, and `build_metadata`.
- Produces: `run_lift_up(config, repository_root)` and `run_enhanced_dissipation(config, repository_root)`, each returning the result directory as `pathlib.Path`.
- Produces: `couette.cli.main(argv: Sequence[str] | None = None) -> int`.

- [x] **Step 1: Write I/O, workflow, and CLI tests**

```python
def test_config_digest_is_order_independent() -> None:
    assert config_digest({"a": 1, "b": 2}) == config_digest({"b": 2, "a": 1})


def test_different_configs_receive_different_directories(tmp_path: Path) -> None:
    first = prepare_run_directory(tmp_path, "lift_up", {"nu": 0.1})
    second = prepare_run_directory(tmp_path, "lift_up", {"nu": 0.2})
    assert first != second
```

```python
def test_default_lift_up_workflow_writes_expected_artifacts(tmp_path: Path) -> None:
    config = load_yaml(Path("configs/lift_up.yaml"))
    config["output_root"] = str(tmp_path)
    result = run_lift_up(config, Path.cwd())
    expected = {
        "config.json",
        "metadata.json",
        "series.csv",
        "scaling.csv",
        "summary.json",
        "lift_up.png",
        "lift_up.pdf",
    }
    assert expected <= {path.name for path in result.iterdir()}
    summary = json.loads((result / "summary.json").read_text())
    assert summary["peak_time_scaling"]["exponent"] == pytest.approx(-1.0)
    assert abs(summary["peak_streak_scaling"]["exponent"]) < 1e-12
```

```python
def test_cli_reports_invalid_configuration(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "invalid.yaml"
    config.write_text("nus: [0]\n", encoding="utf-8")
    assert main(["lift-up", "--config", str(config)]) == 2
    assert "nu" in capsys.readouterr().err
```

- [x] **Step 2: Confirm that orchestration tests fail**

Run: `python -m pytest tests/test_io.py tests/test_workflows.py tests/test_cli.py -q`  
Expected: collection fails because the orchestration modules do not exist.

- [x] **Step 3: Implement content-addressed I/O**

Canonicalize configurations with

```python
payload = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
```

Create results under `<output_root>/<experiment>/<digest>/`, save the canonical configuration as `config.json`, and reject the run if an existing `config.json` differs. Metadata records the UTC timestamp, invocation, Python and package versions, platform, and `git rev-parse HEAD` or `unknown`.

- [x] **Step 4: Implement both workflows and deterministic figures**

The lift-up workflow scans the configured viscosities with `epsilon = epsilon_factor * nu`, saves all time series and peak diagnostics, fits peak-time and peak-streak power laws, and draws roll/streak curves plus scaling panels.

The enhanced-dissipation workflow computes each threshold time, closed-form/quadrature relative error at the threshold, log-decay series, a $t_{\rm ED}$ power-law fit, and two-panel decay/scaling figures.

Both workflows save CSV with an explicit header and JSON with sorted keys and two-space indentation. Matplotlib uses the `Agg` backend and each figure is saved as both PNG and PDF.

- [x] **Step 5: Implement the CLI and reviewed defaults**

Use `argparse` subcommands with these exact forms:

```text
couette lift-up --config configs/lift_up.yaml
couette enhanced-dissipation --config configs/enhanced_dissipation.yaml
couette reproduce --all
```

`main` catches `ValueError`, `OSError`, `KeyError`, and `RuntimeError`, writes `error: <message>` to stderr, and returns exit status 2. Successful commands print the absolute result directory and return 0.

Default configurations use viscosities `[0.01, 0.003, 0.001, 0.0003, 0.0001]`, 400 time points, `epsilon_factor: 0.2`, `laplacian_eigenvalue: 1.0`, and for the shearing wave `k: 1.0`, `eta: 0.0`, `ell: 0.0`, `threshold: 0.36787944117144233`.

- [x] **Step 6: Run orchestration tests and reproduce both baselines**

Run: `python -m pytest tests/test_io.py tests/test_workflows.py tests/test_cli.py -q`  
Expected: all orchestration tests pass.

Run: `PYTHONPATH=src python -m couette.cli reproduce --all`  
Expected: prints two absolute content-addressed result directories, each containing CSV, JSON, PNG, and PDF outputs.

- [x] **Step 7: Commit the reproducibility layer and small baseline outputs**

```bash
git add src/couette configs Makefile tests results
git commit -m "feat: add reproducible benchmark workflows"
```

---

### Task 4: Research documentation and curated references

**Files:**
- Create: `README.md`
- Create: `docs/problem/conjecture.md`
- Create: `docs/problem/notation.md`
- Create: `docs/theory/lift-up.md`
- Create: `docs/theory/enhanced-dissipation.md`
- Create: `docs/theory/weak-excursion-threshold.md`
- Create: `docs/roadmap/research-stages.md`
- Create: `docs/roadmap/stage-2-frozen-streak-interface.md`
- Create: `docs/literature/evidence-matrix.md`
- Create: `docs/research-log/README.md`
- Create: `references/references.bib`
- Create: `CITATION.cff`
- Create: `LICENSE`
- Create: `.gitignore`
- Test: `tests/test_repository_docs.py`

**Interfaces:**
- Consumes: CLI commands and output schema from Task 3.
- Produces: a navigable research map whose claims use the four evidence labels from the design.
- Produces: a stage-2 contract covering a reachable profile, frozen operator, candidate eigenpair, residual, spectral isolation, tail bound, and $\nu$-uniform estimates.

- [x] **Step 1: Write repository-document checks**

```python
from pathlib import Path


def test_required_research_documents_exist() -> None:
    paths = [
        "README.md",
        "docs/problem/conjecture.md",
        "docs/problem/notation.md",
        "docs/theory/weak-excursion-threshold.md",
        "docs/roadmap/research-stages.md",
        "docs/roadmap/stage-2-frozen-streak-interface.md",
        "docs/literature/evidence-matrix.md",
        "references/references.bib",
        "CITATION.cff",
        "LICENSE",
    ]
    assert all(Path(path).is_file() for path in paths)


def test_docs_contain_evidence_labels_and_no_unfinished_markers() -> None:
    text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in Path("docs").rglob("*.md")
    )
    for label in ("已证明事实", "可直接推论", "数值证据", "工作猜想"):
        assert label in text
    forbidden = ("T" + "ODO", "T" + "BD", "F" + "IXME")
    assert not any(marker in text for marker in forbidden)
```

- [x] **Step 2: Confirm that document checks fail**

Run: `python -m pytest tests/test_repository_docs.py -q`  
Expected: failure lists the research documents that have not yet been created.

- [x] **Step 3: Write the problem, theory, and roadmap documents**

The conjecture document fixes $r_{\rm exc}$ and $r_{\rm br}^{H^2}$, the times $t_1<t_2$, constants $a_0,\delta_0$, and the wave-regrowth condition. The weak-threshold document derives the streamwise-independent slow-time system and states exactly which lower bound is imported from the literature. The roadmap separates phases 0–9 and identifies the early enhanced-dissipation versus late instability balance as a decisive obstruction.

- [x] **Step 4: Write the evidence matrix and BibTeX database**

For every source, record domain, norm/regularity, threshold, proved output, evidence level, relevance, and limitation. Verify title, authors, year, journal or arXiv identifier, DOI, and URL against the primary publication or arXiv record before entering BibTeX.

- [x] **Step 5: Write onboarding, citation, license, and research-log guidance**

README contains the conjecture, scope, evidence legend, installation, three CLI commands, result schema, repository map, current non-results, and contribution discipline. `CITATION.cff` cites the repository rather than inventing a paper. The research-log template records date, question, assumptions, derivation or command, outcome, evidence level, and next falsification test.

- [x] **Step 6: Run document tests and link checks**

Run: `python -m pytest tests/test_repository_docs.py -q`  
Expected: all document checks pass.

Run: `rg -n 'T''BD|T''ODO|F''IXME|utm_source=chat''gpt' README.md docs references CITATION.cff || true`
Expected: no output.

- [x] **Step 7: Commit the research documentation**

```bash
git add README.md docs references CITATION.cff LICENSE .gitignore tests/test_repository_docs.py
git commit -m "docs: establish Couette research program"
```

---

### Task 5: Full repository verification and release baseline

**Files:**
- Modify: `README.md`
- Modify: `.gitignore`
- Modify: any file that fails the checks below

**Interfaces:**
- Consumes: all earlier deliverables.
- Produces: a clean, reproducible baseline with passing tests, lint, package build, CLI runs, and reviewed generated artifacts.

- [ ] **Step 1: Install the package in an isolated environment**

Run:

```bash
python -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
```

Expected: editable installation succeeds with no dependency-resolution errors.

- [ ] **Step 2: Run the complete automated suite**

Run: `.venv/bin/python -m pytest -q`  
Expected: all tests pass.

Run: `.venv/bin/python -m ruff check .`  
Expected: Ruff reports no errors.

- [ ] **Step 3: Reproduce both default experiments through the installed CLI**

Run: `.venv/bin/couette reproduce --all`  
Expected: both content-addressed result directories are printed and contain nonempty CSV, JSON, PNG, and PDF files.

- [ ] **Step 4: Inspect generated figures and numerical summaries**

Confirm visually that axes, legends, scaling reference lines, and Chinese/English text render without clipping. Confirm from `summary.json` that lift-up peak-time exponent is within $10^{-10}$ of $-1$, peak-streak exponent is within $10^{-10}$ of $0$, enhanced-dissipation exponent approaches $-1/3$, and quadrature relative errors are below $10^{-9}$.

- [ ] **Step 5: Run repository hygiene checks**

Run: `git diff --check && git status --short`  
Expected: no whitespace errors; only intentional generated or verification edits appear.

Run: `rg -n 'T''BD|T''ODO|F''IXME|utm_source=chat''gpt' README.md docs references CITATION.cff || true`
Expected: no output.

- [ ] **Step 6: Record verification commands in README and commit fixes**

```bash
git add README.md .gitignore src tests docs configs results references pyproject.toml Makefile CITATION.cff LICENSE
git commit -m "chore: verify research baseline"
```

If Step 5 reports no tracked changes, omit this final commit and retain the earlier verified commits.
