import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from couette.diagnostics.streak_geometry import (
    STREAK_GEOMETRY_DEFINITION_VERSION,
    compute_streak_geometry,
)
from couette.experiments.rnl_scout import run_rnl_scout
from couette.experiments.rnl_selection import (
    DANGEROUS_SNAPSHOT_CRITERIA,
    RNL_SNAPSHOT_CRITERION_ROLES,
    RNL_SNAPSHOT_SELECTION_RULE,
    RNL_SNAPSHOT_SELECTION_VERSION,
    RNL_TRAJECTORY_NORM_AUDIT_VERSION,
    _configured_run_pairs,
    _current_source_provenance,
    array_sha256,
    diagnose_dangerous_snapshots,
    solver_scaled_trajectory_norm_audit,
)
from couette.experiments.rnl_snapshot import load_rnl_selected_snapshots
from couette.numerics.hermite import HermiteFourierDiscretization


def _small_scout(tmp_path: Path) -> Path:
    return run_rnl_scout(
        {
            "nus": [0.05],
            "amplitude_factors": [2.0],
            "streamwise_mode": 1,
            "coordinate_system": "sheared",
            "final_time_factor": 0.001,
            "time_points": 4,
            "seed_kind": "gaussian_oblique_pair",
            "seed_spanwise_mode": 1,
            "seed_width": 1.0,
            "seed_crossflow_ratio": 1.0,
            "snapshot_diagnostic_quadrature_order": 20,
            "snapshot_diagnostic_z_points": 17,
            "discretization": {
                "hermite_modes": 4,
                "fourier_modes": 3,
                "quadrature_order": 16,
                "z_points": 13,
            },
            "output_root": str(tmp_path / "results"),
        },
        Path.cwd(),
    )


def test_solver_scaled_replay_audit_matches_approved_formula() -> None:
    stored_wave = np.array(
        [0.006282743301853936, 3.1617513075624528e-6, 3.225371311001334e-8]
    )
    audit = solver_scaled_trajectory_norm_audit(
        stored_wave,
        complex_coefficient_count=9 * 3 * 96,
        relative_tolerance=1e-9,
        absolute_tolerance=1e-14,
    )
    assert RNL_TRAJECTORY_NORM_AUDIT_VERSION == "rnl_solver_scaled_trajectory_norm_v1"
    assert audit.reference_scale == pytest.approx(0.006282743301853936)
    assert audit.real_scalar_dimension == 5184
    assert audit.tolerance == pytest.approx(7.002743301853937e-12)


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


def test_dangerous_selection_uses_earliest_tie_and_declared_geometry() -> None:
    discretization = HermiteFourierDiscretization(4, 1)
    means = np.zeros((3, 3, 3, 4), dtype=complex)
    waves = np.zeros_like(means)
    for sample, amplitude in enumerate((1.0, 2.0, 2.0)):
        means[sample, 0, 0, 0] = 0.5 * amplitude
        means[sample, 2, 0, 0] = 0.5 * amplitude
    waves[0, 1, 0, 0] = 10.0
    waves[1, 1, 0, 0] = 1.0
    waves[2, 1, 0, 0] = 1.0

    diagnosed = diagnose_dangerous_snapshots(
        means,
        waves,
        discretization,
        quadrature_order=20,
        z_points=20,
    )

    assert tuple(item.criterion for item in diagnosed.selections) == (
        DANGEROUS_SNAPSHOT_CRITERIA
    )
    assert tuple(item.sample_index for item in diagnosed.selections) == (
        1,
        1,
        1,
        0,
    )
    expected = compute_streak_geometry(
        means[1, :, 0, :].T,
        discretization,
        quadrature_order=20,
        z_points=20,
    )
    assert diagnosed.selections[0].selector_value == (
        expected.streak_y_abs_max_collocation
    )
    assert diagnosed.selections[1].selector_value == (
        expected.streak_z_abs_max_collocation
    )
    assert diagnosed.selections[2].selector_value == (
        expected.inflection_strength_axis_collocation
    )
    assert diagnosed.selections[3].selector_value == pytest.approx(
        np.linalg.norm(means[0, :, 0, :]) * np.linalg.norm(waves[0])
    )

    first_hash = array_sha256(means)
    changed = means.copy()
    changed[0, 0, 0, 0] += 1.0
    assert array_sha256(means.copy()) == first_hash
    assert array_sha256(changed) != first_hash


def test_scout_exports_and_bulk_loader_audits_dangerous_snapshots(
    tmp_path: Path,
) -> None:
    result = _small_scout(tmp_path)
    archive_path = result / "selected_snapshots.npz"
    assert archive_path.is_file()
    with np.load(archive_path, allow_pickle=False) as archive:
        expected_fields = {
            "means",
            "waves",
            "nus",
            "amplitude_factors",
            "times",
            "sample_indices",
            "criteria",
            "criterion_roles",
            "selector_values",
            "trajectory_sha256s",
            "trajectory_sample_counts",
            "mean_sha256s",
            "wave_sha256s",
            "trajectory_sha256s_sha256",
            "trajectory_sample_counts_sha256",
            "mean_sha256s_sha256",
            "wave_sha256s_sha256",
            "diagnostic_quadrature_order",
            "diagnostic_z_points",
            "coordinate_system",
            "selection_rule",
            "selection_version",
            "geometry_definition_version",
            "source_config_sha256",
            "artifact_source_tree_sha256",
            "artifact_source_git_commit",
            "selected_means_sha256",
            "selected_waves_sha256",
            "peak_streak_control_artifact",
            "peak_streak_control_rule",
        }
        assert expected_fields <= set(archive.files)
        assert archive["means"].shape == (4, 7, 3, 4)
        assert archive["waves"].shape == (4, 7, 3, 4)
        assert tuple(archive["criteria"].astype(str)) == (DANGEROUS_SNAPSHOT_CRITERIA)
        assert tuple(archive["criterion_roles"].astype(str)) == tuple(
            RNL_SNAPSHOT_CRITERION_ROLES[criterion]
            for criterion in DANGEROUS_SNAPSHOT_CRITERIA
        )
        assert int(archive["diagnostic_quadrature_order"].item()) == 20
        assert int(archive["diagnostic_z_points"].item()) == 17
        assert str(archive["selection_rule"].item()) == (RNL_SNAPSHOT_SELECTION_RULE)
        assert str(archive["selection_version"].item()) == (
            RNL_SNAPSHOT_SELECTION_VERSION
        )
        assert str(archive["geometry_definition_version"].item()) == (
            STREAK_GEOMETRY_DEFINITION_VERSION
        )
        assert (
            str(archive["source_config_sha256"].item())
            == hashlib.sha256((result / "config.json").read_bytes()).hexdigest()
        )

    snapshots = load_rnl_selected_snapshots(result)
    assert len(snapshots) == 4
    assert tuple(snapshot.criterion for snapshot in snapshots) == (
        DANGEROUS_SNAPSHOT_CRITERIA
    )
    assert all(
        snapshot.criterion_role == RNL_SNAPSHOT_CRITERION_ROLES[snapshot.criterion]
        for snapshot in snapshots
    )
    assert {snapshot.source for snapshot in snapshots} == {"stored"}
    assert {snapshot.coordinate_system for snapshot in snapshots} == {"sheared"}
    assert {snapshot.diagnostic_quadrature_order for snapshot in snapshots} == {20}
    assert {snapshot.diagnostic_z_points for snapshot in snapshots} == {17}
    assert len({snapshot.trajectory_sha256 for snapshot in snapshots}) == 1
    assert all(
        snapshot.source_tree_sha256 == snapshot.artifact_source_tree_sha256
        and snapshot.source_git_commit == snapshot.artifact_source_git_commit
        for snapshot in snapshots
    )
    assert all(
        snapshot.mean_sha256 == array_sha256(snapshot.mean) for snapshot in snapshots
    )
    assert all(
        snapshot.wave_sha256 == array_sha256(snapshot.wave) for snapshot in snapshots
    )

    runs = json.loads((result / "runs.json").read_text(encoding="utf-8"))
    assert set(runs[0]["selected_snapshots"]) == set(DANGEROUS_SNAPSHOT_CRITERIA)
    with (result / "series.csv").open(encoding="utf-8", newline="") as handle:
        fieldnames = csv.DictReader(handle).fieldnames
    assert fieldnames is not None
    assert "streak_y_abs_max_collocation" in fieldnames
    assert "streak_z_abs_max_collocation" in fieldnames
    assert "inflection_strength_axis_collocation" in fieldnames
    assert "definition_version" in fieldnames


def test_bulk_loader_replays_old_format_once_without_writing_archive(
    tmp_path: Path,
) -> None:
    result = _small_scout(tmp_path)
    stored = load_rnl_selected_snapshots(result)
    selected_path = result / "selected_snapshots.npz"
    selected_path.unlink()
    files_before = {path.name for path in result.iterdir()}

    replayed = load_rnl_selected_snapshots(result)

    assert not selected_path.exists()
    assert {path.name for path in result.iterdir()} == files_before
    assert len(replayed) == len(stored) == 4
    for expected, actual in zip(stored, replayed, strict=True):
        assert actual.source == "replayed_legacy"
        assert actual.criterion == expected.criterion
        assert actual.sample_index == expected.sample_index
        assert actual.time == pytest.approx(expected.time, rel=0.0, abs=1e-14)
        assert actual.selector_value == pytest.approx(
            expected.selector_value, rel=1e-12, abs=1e-15
        )
        assert actual.trajectory_sha256 == expected.trajectory_sha256
        assert actual.artifact_source_tree_sha256 == (
            expected.artifact_source_tree_sha256
        )
        np.testing.assert_allclose(actual.mean, expected.mean, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(actual.wave, expected.wave, rtol=0.0, atol=1e-14)


def test_bulk_loader_rejects_tampered_selected_array(tmp_path: Path) -> None:
    result = _small_scout(tmp_path)
    archive_path = result / "selected_snapshots.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        contents = {name: np.asarray(archive[name]) for name in archive.files}
    contents["selector_values"] = contents["selector_values"].copy()
    contents["selector_values"][0] += 1.0
    np.savez_compressed(archive_path, **contents)

    with pytest.raises(ValueError, match="selector_values_sha256"):
        load_rnl_selected_snapshots(result)


def test_bulk_loader_hashes_trajectory_and_per_snapshot_hash_arrays(
    tmp_path: Path,
) -> None:
    result = _small_scout(tmp_path)
    archive_path = result / "selected_snapshots.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        original = {name: np.asarray(archive[name]) for name in archive.files}
    checks = (
        ("trajectory_sha256s", "trajectory_sha256s_sha256", "0" * 64),
        ("trajectory_sample_counts", "trajectory_sample_counts_sha256", None),
        ("mean_sha256s", "mean_sha256s_sha256", "0" * 64),
        ("wave_sha256s", "wave_sha256s_sha256", "0" * 64),
    )
    for field, hash_field, replacement in checks:
        tampered = {name: values.copy() for name, values in original.items()}
        if replacement is None:
            tampered[field][0] += 1
        else:
            tampered[field][0] = replacement
        np.savez_compressed(archive_path, **tampered)
        with pytest.raises(ValueError, match=hash_field):
            load_rnl_selected_snapshots(result)


def test_stored_loader_rejects_nonmaximal_sample_even_with_updated_hashes(
    tmp_path: Path,
) -> None:
    result = _small_scout(tmp_path)
    archive_path = result / "selected_snapshots.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        contents = {name: np.asarray(archive[name]) for name in archive.files}
    assert int(contents["sample_indices"][0]) != 0
    contents["sample_indices"] = contents["sample_indices"].copy()
    contents["times"] = contents["times"].copy()
    contents["sample_indices"][0] = 0
    contents["times"][0] = 0.0
    contents["sample_indices_sha256"] = np.array(
        [array_sha256(contents["sample_indices"])]
    )
    contents["times_sha256"] = np.array([array_sha256(contents["times"])])
    np.savez_compressed(archive_path, **contents)

    with pytest.raises(ValueError, match="series.csv argmax"):
        load_rnl_selected_snapshots(result)


def test_legacy_replay_rejects_series_state_mismatch(tmp_path: Path) -> None:
    result = _small_scout(tmp_path)
    (result / "selected_snapshots.npz").unlink()
    series_path = result / "series.csv"
    with series_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        rows = list(reader)
    assert fieldnames is not None
    rows[1]["wave_l2"] = str(float(rows[1]["wave_l2"]) * 1.01)
    with series_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="trajectory norm mismatch"):
        load_rnl_selected_snapshots(result)


def test_replay_separates_artifact_and_current_source_provenance(
    tmp_path: Path,
) -> None:
    result = _small_scout(tmp_path)
    (result / "selected_snapshots.npz").unlink()
    metadata_path = result / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["source_tree_sha256"] = "a" * 64
    metadata["git_commit"] = "artifact-only-commit"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    snapshots = load_rnl_selected_snapshots(result)
    current_tree, current_git = _current_source_provenance()

    assert {snapshot.artifact_source_tree_sha256 for snapshot in snapshots} == {
        "a" * 64
    }
    assert {snapshot.artifact_source_git_commit for snapshot in snapshots} == {
        "artifact-only-commit"
    }
    assert {snapshot.source_tree_sha256 for snapshot in snapshots} == {current_tree}
    assert {snapshot.source_git_commit for snapshot in snapshots} == {current_git}


def test_configured_run_pairs_distinguish_nearby_exact_floats() -> None:
    first = 0.05
    second = float(np.nextafter(first, 1.0))
    config = {"nus": [first, second], "amplitude_factors": [2.0]}
    runs = [
        {"nu": first, "amplitude_factor": 2.0},
        {"nu": second, "amplitude_factor": 2.0},
    ]

    assert _configured_run_pairs(config, runs) == (
        (first, 2.0),
        (second, 2.0),
    )
