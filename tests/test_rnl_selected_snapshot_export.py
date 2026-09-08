import csv
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import couette.experiments.rnl_selected_snapshot_export as export_module
import couette.experiments.rnl_selection as selection_module
from couette.experiments.rnl_scout import run_rnl_scout
from couette.experiments.rnl_selected_snapshot_export import (
    _ARCHIVE_HASHED_ARRAYS,
    RNL_SELECTED_EXPORT_SCHEMA_VERSION,
    _parent_input_manifest,
    _source_scouts,
    run_rnl_selected_snapshot_export,
)
from couette.experiments.rnl_selection import (
    DANGEROUS_SNAPSHOT_CRITERIA,
    RNL_SNAPSHOT_SELECTION_VERSION,
    RNL_TRAJECTORY_NORM_AUDIT_VERSION,
    array_sha256,
    replay_rnl_selected_snapshots,
)
from couette.io import config_digest


def _scout_config(
    output_root: Path,
    *,
    hermite_modes: int,
    nus: list[float],
) -> dict[str, object]:
    return {
        "nus": nus,
        "amplitude_factors": [1.0, 30.0],
        "streamwise_mode": 1,
        "coordinate_system": "sheared",
        "final_time_factor": 0.001,
        "time_points": 3,
        "seed_kind": "gaussian_oblique_pair",
        "seed_spanwise_mode": 1,
        "seed_width": 1.0,
        "seed_crossflow_ratio": 1.0,
        "snapshot_diagnostic_quadrature_order": 20,
        "snapshot_diagnostic_z_points": 17,
        "discretization": {
            "hermite_modes": hermite_modes,
            "fourier_modes": 3,
            "quadrature_order": max(16, 2 * hermite_modes),
            "z_points": 17,
        },
        "output_root": str(output_root),
    }


def _tree_hashes(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _replace_parent_source(directory: Path, tree: str, commit: str) -> None:
    path = directory / "metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["source_tree_sha256"] = tree
    metadata["git_commit"] = commit
    path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _assert_artifact_has_no_path(directory: Path, forbidden: Path) -> None:
    needle = str(forbidden)
    for path in directory.iterdir():
        if path.suffix in {".json", ".csv"}:
            assert needle not in path.read_text(encoding="utf-8")
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                for name in archive.files:
                    values = np.asarray(archive[name])
                    if values.dtype.kind in {"U", "S"}:
                        assert all(needle not in str(value) for value in values.flat)


def test_forced_replay_audits_full_series_but_integrates_only_exact_subset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nus = [0.05, 0.04]
    parent = run_rnl_scout(
        _scout_config(tmp_path / "parents", hermite_modes=4, nus=nus),
        Path.cwd(),
    )
    original_integrate = selection_module.integrate_sheared_rnl
    integrated: list[float] = []

    def counted_integrate(*args: object, **kwargs: object) -> object:
        model = args[0]
        integrated.append(float(model.parameters.nu))  # type: ignore[attr-defined]
        return original_integrate(*args, **kwargs)

    monkeypatch.setattr(selection_module, "integrate_sheared_rnl", counted_integrate)
    snapshots = replay_rnl_selected_snapshots(
        parent,
        run_pairs=[(nu, 30.0) for nu in nus],
        diagnostic_quadrature_order=20,
        diagnostic_z_points=17,
    )

    assert integrated == nus
    assert len(snapshots) == len(nus) * len(DANGEROUS_SNAPSHOT_CRITERIA)
    assert {snapshot.amplitude_factor for snapshot in snapshots} == {30.0}
    assert {snapshot.source for snapshot in snapshots} == {"replayed_forced"}
    assert {snapshot.diagnostic_quadrature_order for snapshot in snapshots} == {20}
    assert {snapshot.diagnostic_z_points for snapshot in snapshots} == {17}

    integrated.clear()
    with pytest.raises(ValueError, match="not an exact configured selector"):
        replay_rnl_selected_snapshots(
            parent,
            run_pairs=[(float(np.nextafter(nus[0], 1.0)), 30.0)],
            diagnostic_quadrature_order=20,
            diagnostic_z_points=17,
        )
    assert integrated == []

    series_path = parent / "series.csv"
    with series_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        rows = list(reader)
    assert fieldnames is not None
    original_rows = [row.copy() for row in rows]
    unrequested = next(row for row in rows if float(row["amplitude_factor"]) == 1.0)
    unrequested["wave_l2"] = "-1.0"
    with series_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="norm columns must be nonnegative"):
        replay_rnl_selected_snapshots(
            parent,
            run_pairs=[(nu, 30.0) for nu in nus],
            diagnostic_quadrature_order=20,
            diagnostic_z_points=17,
        )
    assert integrated == []

    unrequested_rows = [
        row
        for row in original_rows
        if float(row["amplitude_factor"]) == 1.0 and float(row["nu"]) == nus[0]
    ]
    unrequested_rows[0]["time"], unrequested_rows[1]["time"] = (
        unrequested_rows[1]["time"],
        unrequested_rows[0]["time"],
    )
    with series_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(original_rows)
    with pytest.raises(ValueError, match="time samples do not match config grid"):
        replay_rnl_selected_snapshots(
            parent,
            run_pairs=[(nu, 30.0) for nu in nus],
            diagnostic_quadrature_order=20,
            diagnostic_z_points=17,
        )
    assert integrated == []


def test_export_writes_two_native_archives_without_mutating_parents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nus = [0.05, 0.04, 0.03]
    fake_repository = tmp_path / "repository"
    parent_root = fake_repository / "results"
    base = run_rnl_scout(
        _scout_config(parent_root, hermite_modes=4, nus=nus), Path.cwd()
    )
    refined = run_rnl_scout(
        _scout_config(parent_root, hermite_modes=6, nus=nus), Path.cwd()
    )
    _replace_parent_source(base, "a" * 64, "parent-base-commit")
    _replace_parent_source(refined, "b" * 64, "parent-refined-commit")
    parent_hashes_before = {base: _tree_hashes(base), refined: _tree_hashes(refined)}

    original_integrate = selection_module.integrate_sheared_rnl
    integrated: list[tuple[int, float]] = []

    def counted_integrate(*args: object, **kwargs: object) -> object:
        model = args[0]
        integrated.append(
            (
                model.discretization.hermite_modes,  # type: ignore[attr-defined]
                float(model.parameters.nu),  # type: ignore[attr-defined]
            )
        )
        return original_integrate(*args, **kwargs)

    monkeypatch.setattr(selection_module, "integrate_sheared_rnl", counted_integrate)
    export_config = {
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
    result = run_rnl_selected_snapshot_export(export_config, Path.cwd())

    assert integrated == [(modes, nu) for modes in (4, 6) for nu in nus]
    assert {parent: _tree_hashes(parent) for parent in (base, refined)} == (
        parent_hashes_before
    )
    stored_config = json.loads((result / "config.json").read_text(encoding="utf-8"))
    assert result.name == config_digest(stored_config)
    assert stored_config["trajectory_norm_audit_version"] == (
        RNL_TRAJECTORY_NORM_AUDIT_VERSION
    )
    assert all(
        len(source["parent_input_manifest_sha256"]) == 64
        and len(source["parent_input_file_sha256s"]) == 5
        and source["locator"]["kind"] == "rnl_scout"
        and "directory" not in source
        for source in stored_config["source_scouts"]
    )
    resolved_from_materialized = _source_scouts(
        stored_config,
        fake_repository,
        tuple((nu, 30.0) for nu in nus),
    )
    resolved_directories = {
        Path(source["resolved_directory"]) for source in resolved_from_materialized
    }
    assert resolved_directories == {base, refined}

    metadata = json.loads((result / "metadata.json").read_text(encoding="utf-8"))
    manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert metadata["trajectory_norm_audit_version"] == (
        RNL_TRAJECTORY_NORM_AUDIT_VERSION
    )
    assert manifest["export_schema_version"] == RNL_SELECTED_EXPORT_SCHEMA_VERSION
    assert manifest["trajectory_norm_audit_version"] == (
        RNL_TRAJECTORY_NORM_AUDIT_VERSION
    )
    assert manifest["derived_config_digest"] == result.name
    assert (
        manifest["replay_provenance"]["source_tree_sha256"]
        == (metadata["source_tree_sha256"])
    )
    assert all("resolved_directory" not in parent for parent in manifest["parents"])
    signature = manifest["parent_compatibility_signature"]
    assert set(signature) == {
        "streamwise_mode",
        "coordinate_system",
        "final_time_factor",
        "time_points",
        "seed_identity",
        "ode_relative_tolerance",
        "ode_absolute_tolerance",
        "hermite_scale",
    }
    assert signature["seed_identity"] == {
        "kind": "gaussian_oblique_pair",
        "spanwise_mode": 1,
        "width": 1.0,
        "crossflow_ratio": 1.0,
    }
    assert stored_config["parent_compatibility_signature"] == signature
    assert summary["parent_compatibility_signature"] == signature
    assert summary["trajectory_norm_audit_version"] == (
        RNL_TRAJECTORY_NORM_AUDIT_VERSION
    )
    assert summary["trajectory_count"] == 6
    assert summary["selected_record_count"] == 24
    _assert_artifact_has_no_path(result, tmp_path)

    for label, modes, parent_tree, parent_commit in (
        ("base", 4, "a" * 64, "parent-base-commit"),
        ("refined", 6, "b" * 64, "parent-refined-commit"),
    ):
        archive_path = result / f"{label}_selected_snapshots.npz"
        with np.load(archive_path, allow_pickle=False) as archive:
            assert archive["means"].shape == (12, 7, 3, modes)
            assert archive["waves"].shape == (12, 7, 3, modes)
            assert np.all(archive["amplitude_factors"] == 30.0)
            assert np.all(archive["trajectory_sample_counts"] == 3)
            assert int(archive["diagnostic_quadrature_order"].item()) == 20
            assert int(archive["diagnostic_z_points"].item()) == 17
            assert str(archive["parent_source_tree_sha256"].item()) == parent_tree
            assert str(archive["parent_source_git_commit"].item()) == parent_commit
            assert (
                str(archive["replay_source_tree_sha256"].item())
                == (metadata["source_tree_sha256"])
            )
            assert (
                str(archive["replay_source_git_commit"].item())
                == (metadata["git_commit"])
            )
            assert str(archive["selection_version"].item()) == (
                RNL_SNAPSHOT_SELECTION_VERSION
            )
            assert str(archive["trajectory_norm_audit_version"].item()) == (
                RNL_TRAJECTORY_NORM_AUDIT_VERSION
            )
            assert "peak_streak_control_artifact" not in archive.files
            for name in _ARCHIVE_HASHED_ARRAYS:
                assert str(archive[f"{name}_array_sha256"].item()) == (
                    array_sha256(archive[name])
                )
        parent_entry = next(
            entry for entry in manifest["parents"] if entry["label"] == label
        )
        assert (
            parent_entry["archive_sha256"]
            == hashlib.sha256(archive_path.read_bytes()).hexdigest()
        )
        assert parent_entry["trajectory_count"] == 3
        assert parent_entry["selected_record_count"] == 12

    with (result / "selections.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 24
    assert {row["trajectory_norm_audit_version"] for row in rows} == {
        RNL_TRAJECTORY_NORM_AUDIT_VERSION
    }
    assert {row["source_label"] for row in rows} == {"base", "refined"}
    assert {float(row["amplitude_factor"]) for row in rows} == {30.0}
    assert {row["criterion"] for row in rows} == set(DANGEROUS_SNAPSHOT_CRITERIA)

    incompatible_config = json.loads(
        (refined / "config.json").read_text(encoding="utf-8")
    )
    incompatible_config["seed_width"] = 2.0
    incompatible_digest = config_digest(incompatible_config)
    incompatible = refined.parent / incompatible_digest
    shutil.copytree(refined, incompatible)
    (incompatible / "config.json").write_text(
        json.dumps(incompatible_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    incompatible_metadata_path = incompatible / "metadata.json"
    incompatible_metadata = json.loads(
        incompatible_metadata_path.read_text(encoding="utf-8")
    )
    incompatible_metadata["config_digest"] = incompatible_digest
    incompatible_metadata_path.write_text(
        json.dumps(incompatible_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    incompatible_export = {
        **export_config,
        "source_scouts": [
            {"label": "base", "directory": str(base)},
            {"label": "refined", "directory": str(incompatible)},
        ],
    }
    integrations_before_rejection = len(integrated)
    with pytest.raises(ValueError, match="incompatible dynamics signatures"):
        run_rnl_selected_snapshot_export(incompatible_export, Path.cwd())
    assert len(integrated) == integrations_before_rejection

    unavailable_export = {
        **export_config,
        "nus": [float(np.nextafter(nus[0], 1.0))],
    }
    with pytest.raises(ValueError, match="not available in every parent"):
        run_rnl_selected_snapshot_export(unavailable_export, Path.cwd())
    assert len(integrated) == integrations_before_rejection

    requested_run_pairs = tuple((nu, 30.0) for nu in nus)
    before_tamper = _parent_input_manifest(
        base,
        label="base",
        requested_run_pairs=requested_run_pairs,
    )["input_sha256"]
    original_replay = export_module.replay_rnl_selected_snapshots

    replay_calls = 0

    def replay_fail_on_second_source(*args: object, **kwargs: object) -> object:
        nonlocal replay_calls
        replay_calls += 1
        if replay_calls == 2:
            raise RuntimeError("synthetic second-source replay failure")
        return original_replay(*args, **kwargs)

    monkeypatch.setattr(
        export_module,
        "replay_rnl_selected_snapshots",
        replay_fail_on_second_source,
    )
    with pytest.raises(RuntimeError, match="second-source replay failure"):
        run_rnl_selected_snapshot_export(
            {**export_config, "output_root": str(tmp_path / "second-replay-failure")},
            Path.cwd(),
        )
    assert replay_calls == 2
    assert not any((tmp_path / "second-replay-failure").rglob("*.npz"))
    assert {parent: _tree_hashes(parent) for parent in (base, refined)} == (
        parent_hashes_before
    )
    monkeypatch.setattr(export_module, "replay_rnl_selected_snapshots", original_replay)

    def replay_with_bad_source_hash(*args: object, **kwargs: object) -> object:
        snapshots = list(original_replay(*args, **kwargs))
        snapshots[0] = replace(snapshots[0], source_config_sha256="0" * 64)
        return tuple(snapshots)

    monkeypatch.setattr(
        export_module,
        "replay_rnl_selected_snapshots",
        replay_with_bad_source_hash,
    )
    with pytest.raises(ValueError, match="parent or replay provenance"):
        run_rnl_selected_snapshot_export(
            {**export_config, "output_root": str(tmp_path / "bad-provenance")},
            Path.cwd(),
        )
    monkeypatch.setattr(export_module, "replay_rnl_selected_snapshots", original_replay)

    def replay_then_tamper(*args: object, **kwargs: object) -> object:
        snapshots = original_replay(*args, **kwargs)
        source_directory = Path(args[0])
        series_path = source_directory / "series.csv"
        series_path.write_bytes(series_path.read_bytes() + b"\n")
        return snapshots

    monkeypatch.setattr(
        export_module, "replay_rnl_selected_snapshots", replay_then_tamper
    )
    with pytest.raises(RuntimeError, match="changed during forced replay"):
        run_rnl_selected_snapshot_export(
            {**export_config, "output_root": str(tmp_path / "toctou")},
            Path.cwd(),
        )
    after_tamper = _parent_input_manifest(
        base,
        label="base",
        requested_run_pairs=requested_run_pairs,
    )["input_sha256"]
    assert before_tamper != after_tamper
