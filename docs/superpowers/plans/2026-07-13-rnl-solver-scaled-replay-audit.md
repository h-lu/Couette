# Solver-Scaled RNL Replay Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the legacy pointwise `np.isclose` replay gate with the approved solver-scaled full-trajectory norm audit, persist its version in every derived export, and produce the formal six-trajectory/twenty-four-record dangerous-snapshot artifact on the clean WSL platform.

**Architecture:** Keep the numerical trajectory, seed, solver, selector, and parent artifacts unchanged. Put the scalar audit formula and detailed replay validator in `rnl_selection.py`, keep export provenance and two-phase archive materialization in `rnl_selected_snapshot_export.py`, and exercise both through focused unit/integration tests before the formal remote replay. The formal result is a raw candidate-selection artifact only; it does not claim spectral instability, wave regrowth, or the conjectured upper bound.

**Tech Stack:** Python 3.11+, NumPy, SciPy DOP853, pytest, Ruff, JSON/CSV/NPZ artifacts, Git bundle, WSL `Ubuntu-22.04`

## Global Constraints

- The audit rule is exactly `rnl_solver_scaled_trajectory_norm_v1`.
- For one norm quantity `X`, use `R_X = max_j stored_X[j]`, `d_X = 2 * complex_coefficient_count`, and `T_X = ode_rtol * R_X + ode_atol * sqrt(d_X)` with no safety multiplier.
- The measured coefficient blocks are exactly `mean[:, 0, :]` for streak and the complete `wave` tensor for wave.
- Validate every configured sample. Do not skip late-time samples or validate only selected indices.
- The configured time grid is compared pointwise with exact floating-point equality; a mismatch is reported before norm validation.
- Read the resolved ODE tolerances from `model.parameters`, so legacy configurations that omit explicit tolerance keys retain the solver defaults used for replay.
- Do not change ODE tolerances, integrators, seeds, parent scouts, diagnostic grids, selector definitions, selected states, or `RNL_SNAPSHOT_SELECTION_VERSION`.
- Keep `RNL_SELECTED_EXPORT_SCHEMA_VERSION = "rnl_selected_snapshot_export_v1"`; the new scalar audit-version field is an intentional backward-compatible addition, independently versioned by the audit rule.
- Replay and validate both parent sources before writing either selected-snapshot NPZ archive.
- Begin implementation only from a clean isolated worktree whose HEAD already contains this reviewed plan; the plan file itself must not remain untracked during Tasks 1--3.
- Any formal WSL audit failure stops the task. Do not enlarge the tolerance or regenerate the immutable parent scouts.
- The formal run uses CPU only. The current model has no RTX 5090 execution path.

---

### Task 1: Implement the solver-scaled full-trajectory replay gate

**Files:**
- Modify: `src/couette/experiments/rnl_selection.py:33-50`
- Modify: `src/couette/experiments/rnl_selection.py:623-675`
- Modify: `src/couette/experiments/rnl_selection.py:1183-1312`
- Modify: `src/couette/experiments/rnl_selection.py:1410-1425`
- Test: `tests/test_rnl_selected_snapshot.py:296-312`
- Test: `tests/test_rnl_selected_snapshot_export.py:93-177`

**Interfaces:**
- Produces: `RNL_TRAJECTORY_NORM_AUDIT_VERSION: str`.
- Produces: `TrajectoryNormAudit(reference_scale: float, real_scalar_dimension: int, tolerance: float)`.
- Produces: `solver_scaled_trajectory_norm_audit(stored_values, *, complex_coefficient_count, relative_tolerance, absolute_tolerance) -> TrajectoryNormAudit`.
- Consumes: `RNLState`, `SingleStreamwiseModeRNL`, stored `series.csv` rows, and the already replayed sample states.
- Preserves: `replay_rnl_selected_snapshots(...) -> tuple[RNLSelectedSnapshot, ...]`.

- [ ] **Step 1: Add failing formula and observed-residual regression tests**

Add these imports and tests to `tests/test_rnl_selected_snapshot.py`:

```python
from couette.experiments.rnl_selection import (
    RNL_TRAJECTORY_NORM_AUDIT_VERSION,
    solver_scaled_trajectory_norm_audit,
)


def test_solver_scaled_replay_audit_matches_approved_formula() -> None:
    stored_wave = np.array(
        [
            0.006282743301853936,
            3.1617513075624528e-6,
            3.225371311001334e-8,
        ]
    )
    replayed_sample_28 = 3.161751370812077e-6
    audit = solver_scaled_trajectory_norm_audit(
        stored_wave,
        complex_coefficient_count=9 * 3 * 96,
        relative_tolerance=1e-9,
        absolute_tolerance=1e-14,
    )

    assert RNL_TRAJECTORY_NORM_AUDIT_VERSION == (
        "rnl_solver_scaled_trajectory_norm_v1"
    )
    assert audit.reference_scale == pytest.approx(0.006282743301853936)
    assert audit.real_scalar_dimension == 5184
    assert audit.tolerance == pytest.approx(7.002743301853937e-12)
    residual = abs(replayed_sample_28 - stored_wave[1])
    assert not np.isclose(
        replayed_sample_28,
        stored_wave[1],
        rtol=1e-10,
        atol=1e-14,
    )
    assert residual <= audit.tolerance
    assert residual / audit.tolerance == pytest.approx(0.0090321, rel=5e-5)
    assert (0.01 * stored_wave[2]) / audit.tolerance > 40.0


def test_solver_scaled_replay_audit_uses_full_complex_block_dimensions() -> None:
    streak = solver_scaled_trajectory_norm_audit(
        np.array([7.16996627423823e-6, 0.0]),
        complex_coefficient_count=9 * 96,
        relative_tolerance=1e-9,
        absolute_tolerance=1e-14,
    )
    wave = solver_scaled_trajectory_norm_audit(
        np.array([0.006282743301853936, 0.0]),
        complex_coefficient_count=9 * 3 * 96,
        relative_tolerance=1e-9,
        absolute_tolerance=1e-14,
    )

    assert streak.real_scalar_dimension == 1728
    assert wave.real_scalar_dimension == 5184
    assert streak.tolerance == pytest.approx(
        1e-9 * 7.16996627423823e-6 + 1e-14 * np.sqrt(1728)
    )
    assert wave.tolerance == pytest.approx(
        1e-9 * 0.006282743301853936 + 1e-14 * np.sqrt(5184)
    )
```

The first test encodes the observed refined replay, not a tunable synthetic safety factor. The one-percent expression proves that the approved scale still rejects material late-wave corruption.

- [ ] **Step 2: Run the formula tests and verify the new API is absent**

Run only the newly added formula tests:

```bash
pytest tests/test_rnl_selected_snapshot.py \
  -k "solver_scaled_replay_audit" -q
```

Expected: collection fails because `RNL_TRAJECTORY_NORM_AUDIT_VERSION` and
`solver_scaled_trajectory_norm_audit` do not exist.

- [ ] **Step 3: Add the exact audit metadata and formula**

Add to `rnl_selection.py` near the selector constants:

```python
RNL_TRAJECTORY_NORM_AUDIT_VERSION = "rnl_solver_scaled_trajectory_norm_v1"


@dataclass(frozen=True)
class TrajectoryNormAudit:
    """Solver-scaled tolerance metadata for one stored norm series."""

    reference_scale: float
    real_scalar_dimension: int
    tolerance: float


def solver_scaled_trajectory_norm_audit(
    stored_values: np.ndarray,
    *,
    complex_coefficient_count: int,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> TrajectoryNormAudit:
    """Return the approved trajectory-constant solver-scaled norm tolerance."""
    values = np.asarray(stored_values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("stored norm values must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("stored norm values must be finite and nonnegative")
    if (
        isinstance(complex_coefficient_count, bool)
        or not isinstance(complex_coefficient_count, (int, np.integer))
        or complex_coefficient_count <= 0
    ):
        raise ValueError("complex coefficient count must be a positive integer")
    if (
        not np.isfinite(relative_tolerance)
        or not np.isfinite(absolute_tolerance)
        or relative_tolerance <= 0.0
        or absolute_tolerance <= 0.0
    ):
        raise ValueError("ODE tolerances must be finite and positive")
    reference_scale = float(np.max(values))
    real_scalar_dimension = 2 * int(complex_coefficient_count)
    tolerance = float(
        relative_tolerance * reference_scale
        + absolute_tolerance * np.sqrt(real_scalar_dimension)
    )
    return TrajectoryNormAudit(
        reference_scale=reference_scale,
        real_scalar_dimension=real_scalar_dimension,
        tolerance=tolerance,
    )
```

Export the constant, dataclass, and helper in `__all__` so tests and future audit consumers use one implementation.

- [ ] **Step 4: Run the formula tests and make the first slice green**

Run:

```bash
pytest tests/test_rnl_selected_snapshot.py \
  -k "solver_scaled_replay_audit" -q
```

Expected: the two formula and dimension tests pass while replay behavior remains unchanged.

- [ ] **Step 5: Strengthen the one-percent corruption test and add an exact-time regression**

Change `test_legacy_replay_rejects_series_state_mismatch` to capture the exception and require all diagnostic fields:

```python
    with pytest.raises(ValueError, match="trajectory norm mismatch") as captured:
        load_rnl_selected_snapshots(result)
    message = str(captured.value)
    for field in (
        "nu=",
        "amplitude_factor=",
        "sample_index=1",
        "time=",
        "quantity=wave_l2",
        "replayed=",
        "stored=",
        "absolute_residual=",
        "tolerance=",
        "normalized_score=",
    ):
        assert field in message
```

In `tests/test_rnl_selected_snapshot_export.py`, first replace the current aliasing
swap with a copied series so `original_rows` stays pristine:

```python
    swapped_rows = [row.copy() for row in original_rows]
    unrequested_indices = [
        index
        for index, row in enumerate(swapped_rows)
        if float(row["amplitude_factor"]) == 1.0 and float(row["nu"]) == nus[0]
    ]
    first_index, second_index = unrequested_indices
    swapped_rows[first_index]["time"], swapped_rows[second_index]["time"] = (
        swapped_rows[second_index]["time"],
        swapped_rows[first_index]["time"],
    )
```

Write `swapped_rows` for the existing out-of-order preflight assertion. Then
restore from pristine `original_rows`, perturb one requested time by one ULP,
and assert that the full-series preflight rejects it before integration:

```python
    perturbed_rows = [row.copy() for row in original_rows]
    requested_index = next(
        index
        for index, row in enumerate(perturbed_rows)
        if float(row["amplitude_factor"]) == 30.0
        and float(row["nu"]) == nus[0]
        and float(row["time"]) > 0.0
    )
    original_time = float(perturbed_rows[requested_index]["time"])
    perturbed_rows[requested_index]["time"] = repr(
        float(np.nextafter(original_time, np.inf))
    )
    with series_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(perturbed_rows)

    with pytest.raises(ValueError, match="time grid mismatch") as captured:
        replay_rnl_selected_snapshots(
            parent,
            run_pairs=[(nu, 30.0) for nu in nus],
            diagnostic_quadrature_order=20,
            diagnostic_z_points=17,
        )
    assert "sample_index=" in str(captured.value)
    assert "expected_time=" in str(captured.value)
    assert "stored_time=" in str(captured.value)
    assert integrated == []
```

- [ ] **Step 6: Run the replay regressions and verify the old gate fails them**

Run:

```bash
pytest tests/test_rnl_selected_snapshot.py \
  tests/test_rnl_selected_snapshot_export.py -q
```

Expected: the exact-time test fails against the tolerant grid comparison, and
the detailed one-percent test fails against the legacy generic `np.isclose`
message. The formula tests remain green.

- [ ] **Step 7: Make the stored time-grid preflight exact and diagnostic**

Replace the tolerant `_series_by_run` grid comparison with a pointwise exact comparison:

```python
    for (nu, amplitude_factor), rows in grouped.items():
        streak_values = np.asarray([row["streak_l2"] for row in rows])
        wave_values = np.asarray([row["wave_l2"] for row in rows])
        if np.any(streak_values < 0.0) or np.any(wave_values < 0.0):
            raise ValueError("RNL series.csv L2 norm columns must be nonnegative")
        actual_times = np.asarray([row["time"] for row in rows])
        expected_times = np.linspace(0.0, _scout_final_time(config, nu), time_points)
        mismatches = np.flatnonzero(actual_times != expected_times)
        if mismatches.size:
            sample_index = int(mismatches[0])
            raise ValueError(
                "RNL series.csv time grid mismatch: "
                f"nu={nu:.17g}, amplitude_factor={amplitude_factor:.17g}, "
                f"sample_index={sample_index}, "
                f"expected_time={expected_times[sample_index]:.17g}, "
                f"stored_time={actual_times[sample_index]:.17g}"
            )
```

This preserves the preflight order: all stored series are parsed and checked before any requested trajectory is integrated.

- [ ] **Step 8: Replace pointwise `np.isclose` with the trajectory-constant audit**

Inside `_replayed_selected_snapshots`, compute the two audits once per trajectory from the full stored rows and the actual full coefficient blocks:

```python
        stored_rows = series[(nu, amplitude_factor)]
        first_state = sampled_states[0]
        audits = {
            "streak_l2": solver_scaled_trajectory_norm_audit(
                np.asarray([row["streak_l2"] for row in stored_rows]),
                complex_coefficient_count=first_state.mean[:, 0, :].size,
                relative_tolerance=model.parameters.relative_tolerance,
                absolute_tolerance=model.parameters.absolute_tolerance,
            ),
            "wave_l2": solver_scaled_trajectory_norm_audit(
                np.asarray([row["wave_l2"] for row in stored_rows]),
                complex_coefficient_count=first_state.wave.size,
                relative_tolerance=model.parameters.relative_tolerance,
                absolute_tolerance=model.parameters.absolute_tolerance,
            ),
        }
```

Then validate exact replay time before the two norm quantities:

```python
        for sample_index, (time, state, row) in enumerate(
            zip(times, sampled_states, stored_rows, strict=True)
        ):
            replay_time = float(time)
            stored_time = row["time"]
            if replay_time != stored_time:
                raise ValueError(
                    "legacy replay time mismatch: "
                    f"nu={nu:.17g}, amplitude_factor={amplitude_factor:.17g}, "
                    f"sample_index={sample_index}, expected_time={stored_time:.17g}, "
                    f"replay_time={replay_time:.17g}"
                )
            observed = {
                "streak_l2": float(np.linalg.norm(state.mean[:, 0, :])),
                "wave_l2": model.l2_breakdown(state).wave,
            }
            for quantity, replayed_value in observed.items():
                stored_value = row[quantity]
                tolerance = audits[quantity].tolerance
                residual = abs(replayed_value - stored_value)
                score = residual / tolerance
                if residual > tolerance:
                    raise ValueError(
                        "legacy replay trajectory norm mismatch: "
                        f"nu={nu:.17g}, amplitude_factor={amplitude_factor:.17g}, "
                        f"sample_index={sample_index}, time={replay_time:.17g}, "
                        f"quantity={quantity}, replayed={replayed_value:.17g}, "
                        f"stored={stored_value:.17g}, "
                        f"absolute_residual={residual:.17g}, "
                        f"tolerance={tolerance:.17g}, normalized_score={score:.17g}"
                    )
```

Do not change the following `diagnose_dangerous_snapshots` call or any selector rule.

- [ ] **Step 9: Run focused tests, format the touched files, and commit Task 1**

Run:

```bash
ruff format src/couette/experiments/rnl_selection.py \
  tests/test_rnl_selected_snapshot.py \
  tests/test_rnl_selected_snapshot_export.py
pytest tests/test_rnl_selected_snapshot.py \
  tests/test_rnl_selected_snapshot_export.py -q
ruff check src/couette/experiments/rnl_selection.py \
  tests/test_rnl_selected_snapshot.py \
  tests/test_rnl_selected_snapshot_export.py
git diff --check
```

Expected: focused tests pass, Ruff reports no errors, and the diff check is empty.

Commit:

```bash
git add src/couette/experiments/rnl_selection.py \
  tests/test_rnl_selected_snapshot.py \
  tests/test_rnl_selected_snapshot_export.py
git commit -m "fix: scale RNL replay audit to solver tolerances"
```

---

### Task 2: Persist audit provenance and prevent partial archive writes

**Files:**
- Modify: `src/couette/experiments/rnl_selected_snapshot_export.py:10-28`
- Modify: `src/couette/experiments/rnl_selected_snapshot_export.py:434-550`
- Modify: `src/couette/experiments/rnl_selected_snapshot_export.py:587-728`
- Test: `tests/test_rnl_selected_snapshot_export.py:179-410`
- Test: `tests/test_cli.py:76-102`

**Interfaces:**
- Consumes: `RNL_TRAJECTORY_NORM_AUDIT_VERSION` from Task 1.
- Produces: `trajectory_norm_audit_version` in the materialized config, summary, manifest, and each parent-native NPZ archive.
- Preserves: `RNL_SELECTED_EXPORT_SCHEMA_VERSION` and `RNL_SNAPSHOT_SELECTION_VERSION`.
- Preserves: `run_rnl_selected_snapshot_export(config, repository_root) -> Path`.

- [ ] **Step 1: Add failing provenance assertions to the existing export test**

Import `RNL_TRAJECTORY_NORM_AUDIT_VERSION` and add these assertions to `test_export_writes_two_native_archives_without_mutating_parents`:

```python
    assert stored_config["trajectory_norm_audit_version"] == (
        RNL_TRAJECTORY_NORM_AUDIT_VERSION
    )
    assert summary["trajectory_norm_audit_version"] == (
        RNL_TRAJECTORY_NORM_AUDIT_VERSION
    )
    assert manifest["trajectory_norm_audit_version"] == (
        RNL_TRAJECTORY_NORM_AUDIT_VERSION
    )
```

Inside the existing base/refined NPZ loop add:

```python
            assert str(archive["trajectory_norm_audit_version"].item()) == (
                RNL_TRAJECTORY_NORM_AUDIT_VERSION
            )
```

- [ ] **Step 2: Add failing all-sources and final-barrier regressions**

Add a focused test that creates two small parents, raises on the second replay, and checks that no NPZ archive was written:

```python
def test_export_replays_all_sources_before_writing_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nus = [0.05]
    base = run_rnl_scout(
        _scout_config(tmp_path / "parents", hermite_modes=4, nus=nus), Path.cwd()
    )
    refined = run_rnl_scout(
        _scout_config(tmp_path / "parents", hermite_modes=6, nus=nus), Path.cwd()
    )
    original = export_module.replay_rnl_selected_snapshots
    call_count = 0

    def fail_second_replay(*args: object, **kwargs: object) -> object:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise ValueError("synthetic refined audit failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(
        export_module, "replay_rnl_selected_snapshots", fail_second_replay
    )
    config = {
        "source_scouts": [
            {"label": "base", "directory": str(base)},
            {"label": "refined", "directory": str(refined)},
        ],
        "nus": nus,
        "amplitude_factor": 30.0,
        "diagnostic_quadrature_order": 20,
        "diagnostic_z_points": 17,
        "output_root": str(tmp_path / "derived"),
    }

    with pytest.raises(ValueError, match="synthetic refined audit failure"):
        run_rnl_selected_snapshot_export(config, Path.cwd())

    derived_root = tmp_path / "derived" / "rnl_selected_snapshots"
    assert not list(derived_root.rglob("*_selected_snapshots.npz"))
```

The config directory may exist because reproducible run preparation precedes replay; the invariant is that no parent-native NPZ is materialized until both audits pass.

Add a second regression that mutates the first parent while the second source is
being replayed. This catches a cross-source time-of-check/time-of-use gap that a
per-source verification alone cannot detect:

```python
def test_export_rechecks_every_parent_after_all_source_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nus = [0.05]
    base = run_rnl_scout(
        _scout_config(tmp_path / "parents", hermite_modes=4, nus=nus), Path.cwd()
    )
    refined = run_rnl_scout(
        _scout_config(tmp_path / "parents", hermite_modes=6, nus=nus), Path.cwd()
    )
    original = export_module.replay_rnl_selected_snapshots
    call_count = 0

    def mutate_base_during_second_replay(*args: object, **kwargs: object) -> object:
        nonlocal call_count
        call_count += 1
        snapshots = original(*args, **kwargs)
        if call_count == 2:
            series_path = base / "series.csv"
            series_path.write_text(
                series_path.read_text(encoding="utf-8") + "\n",
                encoding="utf-8",
            )
        return snapshots

    monkeypatch.setattr(
        export_module,
        "replay_rnl_selected_snapshots",
        mutate_base_during_second_replay,
    )
    config = {
        "source_scouts": [
            {"label": "base", "directory": str(base)},
            {"label": "refined", "directory": str(refined)},
        ],
        "nus": nus,
        "amplitude_factor": 30.0,
        "diagnostic_quadrature_order": 20,
        "diagnostic_z_points": 17,
        "output_root": str(tmp_path / "derived"),
    }

    with pytest.raises(
        RuntimeError, match="parent RNL input changed during forced replay"
    ):
        run_rnl_selected_snapshot_export(config, Path.cwd())

    derived_root = tmp_path / "derived" / "rnl_selected_snapshots"
    assert not list(derived_root.rglob("*_selected_snapshots.npz"))
```

- [ ] **Step 3: Add lightweight CLI route coverage**

Add to `tests/test_cli.py`:

```python
def test_cli_routes_rnl_selected_export_configuration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "selected_export.json"
    config.write_text('{"amplitude_factor": 30.0}\n', encoding="utf-8")
    expected = tmp_path / "selected"
    expected.mkdir()
    received: dict[str, object] = {}

    def fake_runner(configuration: dict[str, object], root: Path) -> Path:
        received["configuration"] = configuration
        received["root"] = root
        return expected

    monkeypatch.setattr(
        "couette.cli.run_rnl_selected_snapshot_export",
        fake_runner,
    )

    assert main(["rnl-selected-export", "--config", str(config)]) == 0
    assert Path(capsys.readouterr().out.strip()) == expected
    assert received == {
        "configuration": {"amplitude_factor": 30.0},
        "root": Path.cwd(),
    }
```

- [ ] **Step 4: Run the new tests and verify the provenance fields are absent**

Run:

```bash
pytest tests/test_rnl_selected_snapshot_export.py \
  tests/test_cli.py::test_cli_routes_rnl_selected_export_configuration -q
```

Expected: the CLI route test passes because the route already exists. The
provenance assertions fail because `trajectory_norm_audit_version` is absent;
the first atomicity test exposes the current first-source write, and the final
barrier test fails because the first parent is not rechecked after the second
replay.

- [ ] **Step 5: Persist the version in all four required artifact classes**

Import `RNL_TRAJECTORY_NORM_AUDIT_VERSION` in `rnl_selected_snapshot_export.py` and add:

```python
run_config["trajectory_norm_audit_version"] = (
    RNL_TRAJECTORY_NORM_AUDIT_VERSION
)
```

Add this scalar to `_archive_payload`:

```python
"trajectory_norm_audit_version": np.array(
    [RNL_TRAJECTORY_NORM_AUDIT_VERSION]
),
```

Add this key to both `summary` and `manifest`:

```python
"trajectory_norm_audit_version": RNL_TRAJECTORY_NORM_AUDIT_VERSION,
```

Do not add this scalar to `_ARCHIVE_HASHED_ARRAYS`; that tuple hashes record arrays, while the audit version is immutable scalar schema provenance.

- [ ] **Step 6: Split replay/validation from archive materialization**

Replace the single replay-and-write loop with two phases:

```python
    replayed_sources: list[
        tuple[dict[str, Any], tuple[RNLSelectedSnapshot, ...]]
    ] = []
    for source in sources:
        snapshots = replay_rnl_selected_snapshots(
            source["resolved_directory"],
            run_pairs=run_pairs,
            diagnostic_quadrature_order=diagnostic_quadrature_order,
            diagnostic_z_points=diagnostic_z_points,
        )
        _verify_parent_unchanged(source, run_pairs)
        replayed_sources.append((source, snapshots))

    # Final immutable-parent barrier: a later source replay may overlap a
    # change to an earlier parent after its per-source check.
    for source, _snapshots in replayed_sources:
        _verify_parent_unchanged(source, run_pairs)

    all_rows: list[dict[str, Any]] = []
    parent_outputs: list[dict[str, Any]] = []
    for source, snapshots in replayed_sources:
        archive_name = f"{source['label']}_selected_snapshots.npz"
        archive_path = directory / archive_name
        payload = _archive_payload(
            snapshots,
            expected_run_pairs=run_pairs,
            source=source,
            derived_config_digest=directory.name,
            derived_config_sha256=derived_config_sha256,
            replay_source_tree_sha256=str(metadata["source_tree_sha256"]),
            replay_source_git_commit=str(metadata["git_commit"]),
        )
        np.savez_compressed(archive_path, **payload)
        all_rows.extend(_selection_csv_rows(source["label"], source, snapshots))
        parent_outputs.append(
            {
                **_persistent_parent(source),
                "archive": archive_name,
                "archive_sha256": _file_sha256(archive_path),
                "trajectory_count": len(snapshots)
                // len(DANGEROUS_SNAPSHOT_CRITERIA),
                "selected_record_count": len(snapshots),
                "hermite_modes": snapshots[0].discretization.hermite_modes,
                "fourier_modes": snapshots[0].discretization.fourier_modes,
                "scale": snapshots[0].discretization.scale,
            }
        )
```

Keep source order stable so the base/refined archive and manifest ordering
remains deterministic. The second verification loop is mandatory: no archive
write may occur between the final all-parent barrier and materialization.

- [ ] **Step 7: Run focused and complete verification**

Run:

```bash
ruff format src/couette/experiments/rnl_selected_snapshot_export.py \
  tests/test_rnl_selected_snapshot_export.py tests/test_cli.py
pytest tests/test_rnl_selected_snapshot.py \
  tests/test_rnl_selected_snapshot_export.py tests/test_cli.py -q
pytest -q
ruff check .
ruff format --check src/couette/experiments/rnl_selection.py \
  src/couette/experiments/rnl_selected_snapshot_export.py \
  tests/test_rnl_selected_snapshot.py \
  tests/test_rnl_selected_snapshot_export.py tests/test_cli.py
git diff --check
```

Expected: all tests pass, Ruff lint passes, the five touched Python files are formatted, and the diff check is empty. Do not format unrelated baseline Python files.

- [ ] **Step 8: Commit Task 2**

```bash
git add src/couette/experiments/rnl_selected_snapshot_export.py \
  tests/test_rnl_selected_snapshot_export.py tests/test_cli.py
git commit -m "feat: persist RNL replay audit provenance"
```

---

### Task 3: Produce and archive the formal WSL dangerous-snapshot export

**Files:**
- Consume unchanged: `configs/rnl_selected_snapshot_export.json`
- Consume unchanged: `results/rnl_scout/04de2e8ffaa7/`
- Consume unchanged: `results/rnl_scout/634b30920a7d/`
- Create: `results/rnl_selected_snapshots/${derived_config_digest}/`, where `derived_config_digest` is the basename returned by the formal CLI run
- Create: `docs/research-log/2026-07-13-rnl-dangerous-snapshot-export.md`
- Modify: `docs/roadmap/research-stages.md`

**Interfaces:**
- Consumes: the two reviewed code commits from Tasks 1–2 and the immutable base/refined parent scouts.
- Produces: exactly six replayed trajectories and twenty-four selected records.
- Produces: two parent-native NPZ archives, `selections.csv`, `summary.json`, `metadata.json`, `manifest.json`, and the materialized `config.json`.
- Produces: a research-log handoff to the later dangerous-snapshot frozen/full-orbit screen.

- [ ] **Step 1: Verify remote connectivity and record the actual WSL resources**

Run:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=8 xqwan@192.168.1.114 \
  'wsl.exe -d Ubuntu-22.04 -u hblu -- bash -lc "whoami && nproc && free -h && /snap/bin/uv --version && git --version"'
```

Expected: user `hblu`, 32 processors, a working `uv`, and Git. Record the reported WSL-visible memory in the research log rather than assuming the host's physical-memory total.

- [ ] **Step 2: Create a clean committed WSL checkout from a Git bundle**

From the isolated local worktree, open one persistent local shell/PTY and run
Steps 2--6 in that same shell. `head_sha`, `remote_run`, `remote_repo`,
`remote_result`, and `validate_selected_export` are deliberately live shell
state. Do not execute the later blocks in independent shell cells. If the shell
is lost, stop and recover the exact `remote_run` path from the captured terminal
transcript; never guess a directory or start writing into an earlier run.

```bash
set -euo pipefail
head_sha=$(git rev-parse HEAD)
bundle="/tmp/couette-${head_sha}.bundle"
test -z "$(git status --porcelain=v1)"
remote_run=$(ssh xqwan@192.168.1.114 \
  "wsl.exe -d Ubuntu-22.04 -u hblu -- bash -lc 'mktemp -d /home/hblu/couette-${head_sha}-run.XXXXXX'" \
  | tr -d '\r')
test -n "$remote_run"
remote_bundle="${remote_run}/source.bundle"
remote_repo="${remote_run}/repo"
git bundle create "$bundle" HEAD
cat "$bundle" | ssh xqwan@192.168.1.114 \
  "wsl.exe -d Ubuntu-22.04 -u hblu -- bash -lc 'umask 077; cat > ${remote_bundle}'"
ssh xqwan@192.168.1.114 \
  "wsl.exe -d Ubuntu-22.04 -u hblu -- bash -lc 'test ! -e ${remote_repo} && git clone ${remote_bundle} ${remote_repo} && cd ${remote_repo} && git checkout ${head_sha} && test -z \"\$(git status --porcelain=v1)\"'"
```

Expected: the local clean-status assertion succeeds and the WSL checkout is
detached at the exact Task 2 commit with a clean worktree. Each attempt gets a
new `mktemp` audit directory; never delete or overwrite an earlier formal run.

- [ ] **Step 3: Create the Python 3.12 environment and run remote code gates**

Run:

```bash
ssh xqwan@192.168.1.114 \
  "wsl.exe -d Ubuntu-22.04 -u hblu -- bash -lc 'cd ${remote_repo} && /snap/bin/uv venv --python 3.12 .venv && /snap/bin/uv pip install --python .venv/bin/python -e \".[dev]\" && .venv/bin/python -m pytest tests/test_rnl_selected_snapshot.py tests/test_rnl_selected_snapshot_export.py tests/test_cli.py -q && .venv/bin/ruff check src/couette/experiments/rnl_selection.py src/couette/experiments/rnl_selected_snapshot_export.py tests/test_rnl_selected_snapshot.py tests/test_rnl_selected_snapshot_export.py tests/test_cli.py'"
```

Expected: focused tests and Ruff pass on WSL. Record Python, NumPy, and SciPy versions using the created environment.

- [ ] **Step 4: Hash immutable parents, run the six formal replays, and compare hashes**

Run one remote shell script that stops on any failure:

```bash
ssh xqwan@192.168.1.114 \
  "wsl.exe -d Ubuntu-22.04 -u hblu -- bash -lc 'set -euo pipefail; cd ${remote_repo}; parents=(results/rnl_scout/04de2e8ffaa7 results/rnl_scout/634b30920a7d); find \"\${parents[@]}\" -type f -print0 | sort -z | xargs -0 sha256sum > ${remote_run}/parents.before; result=\$(.venv/bin/couette rnl-selected-export --config configs/rnl_selected_snapshot_export.json); printf \"%s\\n\" \"\$result\" > ${remote_run}/result-path; find \"\${parents[@]}\" -type f -print0 | sort -z | xargs -0 sha256sum > ${remote_run}/parents.after; diff -u ${remote_run}/parents.before ${remote_run}/parents.after'"
```

Expected: the hash diff is empty. If the command stops on a trajectory audit, retain its detailed failure message and return to diagnosis without changing tolerances.

- [ ] **Step 5: Validate the remote artifact before transfer**

Read the exact result directory, define one stdin-fed validator locally, and
run it through SSH. The heredoc is interpreted by the local shell and becomes
SSH stdin; it is deliberately not nested inside `cmd.exe`/WSL quoting. This
form has been smoke-tested on the target WSL host.

```bash
remote_result=$(ssh xqwan@192.168.1.114 \
  "wsl.exe -d Ubuntu-22.04 -u hblu -- bash -lc 'cat ${remote_run}/result-path'" \
  | tr -d '\r')

validate_selected_export() {
  "$@" <<'PY'
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from couette.experiments.rnl_selection import (
    DANGEROUS_SNAPSHOT_CRITERIA,
    array_sha256,
)
from couette.experiments.rnl_selected_snapshot_export import (
    _ARCHIVE_HASHED_ARRAYS,
)
from couette.io import config_digest

AUDIT_VERSION = "rnl_solver_scaled_trajectory_norm_v1"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


result = Path(sys.argv[1]).resolve()
assert result.is_dir()
assert {path.name for path in result.iterdir()} == {
    "base_selected_snapshots.npz",
    "config.json",
    "manifest.json",
    "metadata.json",
    "refined_selected_snapshots.npz",
    "selections.csv",
    "summary.json",
}
assert all(path.is_file() for path in result.iterdir())
config = json.loads((result / "config.json").read_text(encoding="utf-8"))
summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
assert result.name == config_digest(config)
assert result.name == manifest["derived_config_digest"]
assert file_sha256(result / "config.json") == manifest["derived_config_sha256"]
assert set(manifest["outputs"]) == {
    "metadata.json",
    "selections.csv",
    "summary.json",
}
for document, expected_sha256 in manifest["outputs"].items():
    assert file_sha256(result / document) == expected_sha256
for document in (config, summary, manifest):
    assert document["trajectory_norm_audit_version"] == AUDIT_VERSION
assert summary["trajectory_count"] == 6
assert summary["selected_record_count"] == 24
assert tuple(summary["criteria"]) == DANGEROUS_SNAPSHOT_CRITERIA
with (result / "selections.csv").open(encoding="utf-8", newline="") as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == 24
assert Counter(row["source_label"] for row in rows) == {"base": 12, "refined": 12}
assert Counter(row["criterion"] for row in rows) == {
    criterion: 6 for criterion in DANGEROUS_SNAPSHOT_CRITERIA
}
parents = manifest["parents"]
assert [parent["label"] for parent in parents] == ["base", "refined"]
assert sum(parent["trajectory_count"] for parent in parents) == 6
assert sum(parent["selected_record_count"] for parent in parents) == 24
for parent in parents:
    archive_path = result / parent["archive"]
    assert file_sha256(archive_path) == parent["archive_sha256"]
    with np.load(archive_path, allow_pickle=False) as archive:
        assert archive["means"].shape[0] == 12
        assert archive["waves"].shape[0] == 12
        assert len(set(zip(archive["nus"], archive["trajectory_sha256s"]))) == 3
        assert Counter(str(value) for value in archive["criteria"]) == {
            criterion: 3 for criterion in DANGEROUS_SNAPSHOT_CRITERIA
        }
        assert str(archive["trajectory_norm_audit_version"].item()) == AUDIT_VERSION
        assert str(archive["derived_config_digest"].item()) == result.name
        assert str(archive["derived_config_sha256"].item()) == manifest[
            "derived_config_sha256"
        ]
        expected_hash_fields = {
            f"{name}_array_sha256" for name in _ARCHIVE_HASHED_ARRAYS
        }
        actual_hash_fields = {
            name for name in archive.files if name.endswith("_array_sha256")
        }
        assert actual_hash_fields == expected_hash_fields
        for hash_field in sorted(actual_hash_fields):
            array_name = hash_field.removesuffix("_array_sha256")
            assert str(archive[hash_field].item()) == array_sha256(
                np.asarray(archive[array_name])
            )
print(result)
PY
}

validate_selected_export ssh xqwan@192.168.1.114 \
  "wsl.exe -d Ubuntu-22.04 -u hblu -- bash -lc 'cd ${remote_repo} && .venv/bin/python - \"${remote_result}\"'"
```

Expected: the script prints the result directory and no assertion fails. This
checks the config digest/hash, every manifest output hash, both archive hashes,
all record-array hashes, mean/wave counts, three trajectories per parent, and
four selector multiplicities in addition to the 6/24/version contract.

- [ ] **Step 6: Transfer only the derived artifact and verify it locally**

Stream a compressed archive from WSL and unpack it into the isolated worktree:

```bash
remote_relative=${remote_result#${remote_repo}/}
case "$remote_relative" in
  results/rnl_selected_snapshots/*) ;;
  *) echo "unexpected remote result path: $remote_result" >&2; exit 1 ;;
esac
remote_run_name=${remote_run##*/}
result_archive="/tmp/${remote_run_name}-selected-snapshots.tar.gz"
repository_root=$(git rev-parse --show-toplevel)
local_result="${repository_root}/${remote_relative}"
test ! -e "$result_archive"
test ! -e "$local_result"
ssh xqwan@192.168.1.114 \
  "wsl.exe -d Ubuntu-22.04 -u hblu -- bash -lc 'cd ${remote_repo} && tar -czf - ${remote_relative}'" \
  > "$result_archive"
test -s "$result_archive"
tar -xzf "$result_archive" -C "$repository_root"
validate_selected_export env PYTHONPATH=src python "$local_result"
test -z "$(git status --short -- \
  results/rnl_scout/04de2e8ffaa7 results/rnl_scout/634b30920a7d)"
```

The exact same validator now checks the transferred artifact locally. The
restricted status assertion confirms that neither local parent tree changed.

- [ ] **Step 7: Write the research handoff and update the roadmap**

Create `docs/research-log/2026-07-13-rnl-dangerous-snapshot-export.md` with these concrete fields filled from the run:

- exact Task 2 commit and derived result path;
- WSL distribution, user, Python/NumPy/SciPy versions, CPU count, and WSL-visible memory;
- exact command and unchanged config path;
- parent directories and verified pre/post manifest hashes;
- the formula, streak/wave block dimensions, and `rnl_solver_scaled_trajectory_norm_v1`;
- six trajectory count, twenty-four record count, four selector names, and both archive hashes;
- explicit evidence label `raw finite-dimensional filtered RNL snapshot selection`;
- explicit non-claims: no validated spectrum, no wave regrowth, no nonlinear breakdown, and no upper bound;
- next gate: base/refined dangerous-snapshot exact `H^2 -> L^2` screen, followed by direction-matched full-orbit gain only if a material wave signal survives.

If and only if all acceptance checks pass, append one sentence to current
priority item 1 in `docs/roadmap/research-stages.md`: link the exact derived
directory and state that 24 audited candidate records are materialized but no
frozen/full-orbit instability test has yet been run. Do not alter any other
roadmap stage or record a positive instability conclusion.

- [ ] **Step 8: Run final local verification and commit the formal artifact batch**

Run:

```bash
pytest -q
ruff check .
ruff format --check src/couette/experiments/rnl_selection.py \
  src/couette/experiments/rnl_selected_snapshot_export.py \
  tests/test_rnl_selected_snapshot.py \
  tests/test_rnl_selected_snapshot_export.py tests/test_cli.py
git diff --check
git status --short
```

Expected: all tests and lint pass, touched Python files are formatted, the diff
check is empty, and only the new result directory, research log, and one exact
roadmap sentence are unstaged. The reviewed plan is already committed before
the isolated worktree was created.

Commit:

```bash
git add "$remote_relative" \
  docs/research-log/2026-07-13-rnl-dangerous-snapshot-export.md \
  docs/roadmap/research-stages.md
git commit -m "data: export audited dangerous RNL snapshots"
```

After this commit, stop. The dangerous-snapshot frozen/full-orbit analysis is the next separately designed and reviewed research step.
