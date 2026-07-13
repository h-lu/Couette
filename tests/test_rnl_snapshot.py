import json
from pathlib import Path

import numpy as np
import pytest

from couette.experiments.rnl_scout import run_rnl_scout
from couette.experiments.rnl_snapshot import load_rnl_peak_streak_snapshot
from couette.models.frozen_streak import (
    FrozenStreakOperator,
    MeanWaveOperator,
    reproject_coefficients,
)
from couette.models.rnl import SingleStreamwiseModeRNL
from couette.numerics.hermite import HermiteFourierDiscretization
from couette.numerics.solenoidal import HermiteFourierSolenoidalSpace


def _small_sheared_scout(
    tmp_path: Path, *, explicit_coordinate_system: bool = True
) -> Path:
    config = {
        "nus": [0.05],
        "amplitude_factors": [2.0],
        "streamwise_mode": 1,
        "final_time_factor": 0.001,
        "time_points": 3,
        "seed_kind": "gaussian_oblique_pair",
        "seed_spanwise_mode": 1,
        "seed_width": 1.0,
        "seed_crossflow_ratio": 1.0,
        "discretization": {
            "hermite_modes": 4,
            "fourier_modes": 3,
            "quadrature_order": 16,
            "z_points": 13,
        },
        "output_root": str(tmp_path / "results"),
    }
    if explicit_coordinate_system:
        config["coordinate_system"] = "sheared"
    return run_rnl_scout(config, Path.cwd())


def test_scout_peak_snapshot_loads_native_physical_mean(tmp_path: Path) -> None:
    result = _small_sheared_scout(tmp_path)
    with np.load(result / "peak_streak_snapshots.npz", allow_pickle=False) as saved:
        expected_fields = {
            "means",
            "streaks",
            "roll_ys",
            "roll_zs",
            "nus",
            "amplitude_factors",
            "times",
            "z_mode_numbers",
            "hermite_modes",
            "fourier_modes",
            "scale",
            "coordinate_system",
            "peak_selection",
            "seed_artifact_sha256",
            "source_oblique_seed_sha256",
            "source_tree_sha256",
            "config_digest",
        }
        assert expected_fields <= set(saved.files)
        assert np.asarray(saved["hermite_modes"]).item() == 4
        assert np.asarray(saved["fourier_modes"]).item() == 3
        assert np.asarray(saved["scale"]).item() == pytest.approx(1.0)
    snapshot = load_rnl_peak_streak_snapshot(
        result, nu=0.05, amplitude_factor=2.0
    )
    run = json.loads((result / "runs.json").read_text(encoding="utf-8"))[0]

    assert snapshot.source == "stored"
    assert snapshot.coordinate_system == "sheared"
    assert snapshot.coordinate_system_source == "config"
    assert len(snapshot.seed_artifact_sha256) == 64
    assert len(snapshot.source_tree_sha256) == 64
    assert len(snapshot.config_digest) == 12
    assert snapshot.time == pytest.approx(run["peak_streak_time"])
    assert snapshot.reconstructed_peak_streak_l2 == pytest.approx(
        run["peak_streak_l2"], rel=1e-12
    )
    assert np.shares_memory(snapshot.streak, snapshot.mean)
    assert np.shares_memory(snapshot.roll_y, snapshot.mean)
    assert np.shares_memory(snapshot.roll_z, snapshot.mean)

    full = snapshot.frozen_operator()
    assert isinstance(full, MeanWaveOperator)
    np.testing.assert_array_equal(full.streak, snapshot.mean[:, 0, :].T)
    np.testing.assert_array_equal(full.mean_y, snapshot.mean[:, 1, :].T)
    np.testing.assert_array_equal(full.mean_z, snapshot.mean[:, 2, :].T)

    pure = snapshot.frozen_operator(include_roll=False)
    assert type(pure) is FrozenStreakOperator
    np.testing.assert_array_equal(pure.streak, snapshot.mean[:, 0, :].T)


def test_legacy_scout_snapshot_is_replayed_and_validated(tmp_path: Path) -> None:
    result = _small_sheared_scout(tmp_path)
    stored = load_rnl_peak_streak_snapshot(
        result, nu=0.05, amplitude_factor=2.0
    )
    (result / "peak_streak_snapshots.npz").unlink()

    replayed = load_rnl_peak_streak_snapshot(
        result, nu=0.05, amplitude_factor=2.0
    )

    assert replayed.source == "replayed"
    assert replayed.time == stored.time
    np.testing.assert_allclose(replayed.mean, stored.mean, rtol=1e-12, atol=1e-14)


def test_peak_snapshot_reprojects_physical_mean_without_rescaling(
    tmp_path: Path,
) -> None:
    result = _small_sheared_scout(tmp_path)
    snapshot = load_rnl_peak_streak_snapshot(
        result, nu=0.05, amplitude_factor=2.0
    )
    target = HermiteFourierDiscretization(
        hermite_modes=5,
        fourier_modes=4,
        scale=0.8,
        quadrature_order=18,
        z_points=17,
    )

    raw = reproject_coefficients(
        snapshot.mean, snapshot.discretization, target, 3
    )
    space = HermiteFourierSolenoidalSpace(target, 0.0)
    expected = SingleStreamwiseModeRNL.realify_tensor(space.project(raw))
    reprojected = snapshot.reproject_to(target)

    np.testing.assert_allclose(reprojected.mean, expected, rtol=0.0, atol=1e-14)
    assert reprojected.reprojected_from == (4, 3, 1.0)
    assert reprojected.reported_peak_streak_l2 == snapshot.reported_peak_streak_l2
    relative_divergence = np.linalg.norm(space.divergence(reprojected.mean)) / max(
        np.linalg.norm(reprojected.mean), 1e-300
    )
    assert relative_divergence < 1e-12
    np.testing.assert_allclose(
        SingleStreamwiseModeRNL.sharp_tensor(reprojected.mean),
        reprojected.mean,
        rtol=0.0,
        atol=1e-14,
    )


def test_peak_snapshot_selection_requires_an_exact_run(tmp_path: Path) -> None:
    result = _small_sheared_scout(tmp_path)
    with pytest.raises(ValueError, match="exactly one run matching"):
        load_rnl_peak_streak_snapshot(
            result, nu=0.01, amplitude_factor=2.0
        )


def test_legacy_missing_coordinate_system_defaults_to_eulerian() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    artifact = repository_root / "results" / "rnl_scout" / "9cbcf5cdf57b"

    snapshot = load_rnl_peak_streak_snapshot(
        artifact, nu=0.02, amplitude_factor=1.0
    )

    assert snapshot.source == "replayed"
    assert snapshot.coordinate_system == "eulerian"
    assert snapshot.coordinate_system_source == "legacy_default_eulerian"


def test_new_snapshot_schema_records_sheared_default(tmp_path: Path) -> None:
    result = _small_sheared_scout(
        tmp_path, explicit_coordinate_system=False
    )

    snapshot = load_rnl_peak_streak_snapshot(
        result, nu=0.05, amplitude_factor=2.0
    )

    assert snapshot.source == "stored"
    assert snapshot.coordinate_system == "sheared"
    assert snapshot.coordinate_system_source == "config"
    config = json.loads((result / "config.json").read_text(encoding="utf-8"))
    assert config["coordinate_system"] == "sheared"

    (result / "peak_streak_snapshots.npz").unlink()
    replayed = load_rnl_peak_streak_snapshot(
        result, nu=0.05, amplitude_factor=2.0
    )
    assert replayed.source == "replayed"
    assert replayed.coordinate_system == "sheared"
    assert replayed.coordinate_system_source == "config"


def test_loader_rejects_tampered_config_digest(tmp_path: Path) -> None:
    result = _small_sheared_scout(tmp_path)
    config_path = result / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["streamwise_mode"] = 2
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="config digest mismatch"):
        load_rnl_peak_streak_snapshot(
            result, nu=0.05, amplitude_factor=2.0
        )


def test_loader_rejects_non_solenoidal_stored_mean(tmp_path: Path) -> None:
    result = _small_sheared_scout(tmp_path)
    snapshot_path = result / "peak_streak_snapshots.npz"
    with np.load(snapshot_path, allow_pickle=False) as archive:
        contents = {name: np.asarray(archive[name]) for name in archive.files}
    contents["means"] = contents["means"].copy()
    contents["roll_ys"] = contents["roll_ys"].copy()
    contents["means"][0, 0, 1, 0] += 1.0
    contents["roll_ys"][0, 0, 0] += 1.0
    np.savez_compressed(snapshot_path, **contents)

    with pytest.raises(ValueError, match="not discretely divergence free"):
        load_rnl_peak_streak_snapshot(
            result, nu=0.05, amplitude_factor=2.0
        )
