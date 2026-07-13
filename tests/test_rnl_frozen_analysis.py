import csv
import json
from pathlib import Path

import numpy as np

from couette.experiments.rnl_frozen_analysis import (
    _independent_transient_scan,
    _one_mechanism_contrast,
    _scout_semantic_signature,
    run_rnl_frozen_analysis,
)
from couette.experiments.rnl_scout import run_rnl_scout


def _scout(tmp_path: Path, hermite_modes: int) -> Path:
    config = {
        "nus": [0.05],
        "amplitude_factors": [2.0],
        "streamwise_mode": 1,
        "coordinate_system": "sheared",
        "final_time_factor": 0.001,
        "time_points": 3,
        "seed_kind": "gaussian_oblique_pair",
        "seed_spanwise_mode": 1,
        "discretization": {
            "hermite_modes": hermite_modes,
            "fourier_modes": 3,
            "quadrature_order": max(2 * hermite_modes + 4, 16),
            "z_points": 13,
        },
        "output_root": str(tmp_path / "scouts"),
    }
    return run_rnl_scout(config, Path.cwd())


def test_rnl_frozen_analysis_writes_cautious_full_pure_zero_contract(
    tmp_path: Path,
) -> None:
    base_source = _scout(tmp_path, 4)
    refined_source = _scout(tmp_path, 6)
    config = {
        "base_scout_directory": str(base_source),
        "refined_scout_directory": str(refined_source),
        "nus": [0.05],
        "amplitude_factor": 2.0,
        "base_discretization": {
            "hermite_modes": 4,
            "fourier_modes": 2,
            "quadrature_order": 16,
            "z_points": 9,
        },
        "refined_discretization": {
            "hermite_modes": 6,
            "fourier_modes": 3,
            "quadrature_order": 20,
            "z_points": 13,
        },
        "transient_time_factors": [0.0, 0.01],
        "transient_time_refinement_points": 3,
        "projection_reference_quadrature_order": 24,
        "projection_reference_z_points": 17,
        "mechanism_thresholds": {
            "relative_resolution_drift": 1.0,
            "spectral_relative_materiality": 1.0,
            "transient_relative_materiality": 1.0,
        },
        "validation_thresholds": {
            "direction_overlap_defect": 1.0,
            "discrete_residual": 1e-8,
            "divergence_defect": 1e-8,
            "eigenpair_lift_relative_residual": 1.0,
            "eigenvector_tail_fraction": 1.0,
            "generator_lift_defect": 1.0,
            "h2_overflow_fraction": 1.0,
            "profile_source_relative_drift": 1.0,
            "projection_relative_drift": 1e-8,
            "spectral_abscissa_relative_drift": 1.0,
            "transfer_efficiency_defect": 1.0,
            "transient_log_peak_gain_drift": 1.0,
            "transient_peak_time_ed_drift": 1.0,
            "transient_tail_fraction": 1.0,
        },
        "output_root": str(tmp_path / "analysis"),
    }

    result = run_rnl_frozen_analysis(config, Path.cwd())

    expected = {
        "config.json",
        "discretization.json",
        "metadata.json",
        "optimal_vectors.npz",
        "profiles.json",
        "profiles.npz",
        "spectrum.csv",
        "summary.json",
        "transient.csv",
        "validation.json",
    }
    assert expected <= {path.name for path in result.iterdir()}
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert summary["strict_pde_eigenvalue_validated"] is False
    assert summary["validated_dynamic_regrowth"] is False
    entry = summary["entries"][0]
    assert entry["profile"]["base_projection_quadrature_drift"] < 1e-10
    assert entry["profile"]["refined_projection_quadrature_drift"] < 1e-10
    assert set(entry["operators"]) == {"zero", "pure", "full"}
    for kind in ("zero", "pure", "full"):
        operator = entry["operators"][kind]
        assert operator["base_h2_to_l2_peak_gain"] > 0.0
        assert operator["refined_h2_to_l2_peak_gain"] > 0.0
        assert np.isfinite(operator["base_spectral_abscissa"])
        validation = operator["validation"]
        assert validation["base_h2_input_norm_defect"] < 1e-10
        assert validation["base_primal_residual"] < 1e-10
        assert validation["base_adjoint_residual"] < 1e-10
        assert validation["refined_h2_input_norm_defect"] < 1e-10
        assert validation["refined_primal_residual"] < 1e-10
        assert validation["refined_adjoint_residual"] < 1e-10
        assert validation["base_leading_energy_rate_identity_defect"] < 1e-10
        assert validation["base_numerical_energy_rate_identity_defect"] < 1e-10
        assert validation["refined_leading_energy_rate_identity_defect"] < 1e-10
        assert validation["refined_numerical_energy_rate_identity_defect"] < 1e-10
        assert operator["discrete_screen"]["classification"] in {
            "converged_discrete_screen",
            "raw_candidate",
        }
    assert abs(
        entry["operators"]["pure"]["validation"]
        ["energy_budget_at_h2_peak_input"]["closure_defect"]
    ) < 1e-10
    full_budget = entry["operators"]["full"]["validation"][
        "energy_budget_at_h2_peak_input"
    ]
    assert full_budget["budget_closure_scope"] == "pure"
    assert full_budget["evaluated_operator_kind"] == "full"
    assert np.isclose(
        full_budget["full_mean_roll_remainder"],
        full_budget["evaluated_minus_budget_operator_rate"],
    )

    with np.load(result / "profiles.npz", allow_pickle=False) as profiles:
        assert profiles["base_means"].shape == (1, 5, 3, 4)
        assert profiles["refined_means"].shape == (1, 7, 3, 6)
    with np.load(result / "optimal_vectors.npz", allow_pickle=False) as vectors:
        assert vectors["labels"].shape == (3,)
        assert vectors["base_initial_vectors"].shape[0] == 3
        assert vectors["refined_initial_vectors"].shape[0] == 3
        assert vectors["refined_at_base_peak_initial_vectors"].shape[0] == 3
        assert vectors["base_reduced_numerical_abscissa_vectors"].shape[0] == 3
        assert vectors["refined_reduced_numerical_abscissa_vectors"].shape[0] == 3
        vector_names = set(vectors.files).difference({"labels"})
    discretization = json.loads(
        (result / "discretization.json").read_text(encoding="utf-8")
    )
    assert set(discretization["optimal_vectors_coordinate_spaces"]) == vector_names

    assert set(entry["mechanism_contrast"]["comparisons"]) == {
        "pure_relative_to_zero",
        "full_relative_to_zero",
        "full_roll_increment_relative_to_pure",
    }
    for contrast in entry["mechanism_contrast"]["comparisons"].values():
        assert contrast["classification"] in {
            "below_declared_materiality",
            "converged_material_contrast",
            "unresolved_material_contrast",
            "unresolved_participant_screen",
        }

    with (result / "transient.csv").open(encoding="utf-8", newline="") as handle:
        transient_resolutions = {
            row["resolution"] for row in csv.DictReader(handle)
        }
    assert transient_resolutions == {
        "base",
        "refined",
        "refined_at_base_peak",
    }


def test_scout_semantic_signature_distinguishes_seed_and_peak_grid(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    base = {
        "discretization": {
            "fourier_modes": 3,
            "hermite_modes": 8,
            "scale": 0.5,
        },
        "final_time_factor": 4.0,
        "seed_crossflow_ratio": 1.0,
        "seed_kind": "gaussian_oblique_pair",
        "seed_spanwise_mode": 1,
        "seed_width": 0.5,
        "time_points": 41,
    }
    (first / "config.json").write_text(json.dumps(base), encoding="utf-8")
    changed = dict(base)
    changed["seed_width"] = 0.75
    changed["time_points"] = 81
    (second / "config.json").write_text(json.dumps(changed), encoding="utf-8")

    first_signature = _scout_semantic_signature(first)
    second_signature = _scout_semantic_signature(second)

    assert first_signature != second_signature
    assert first_signature["seed"]["width"] == 0.5
    assert second_signature["time_points"] == 81


def test_independent_transient_scan_refines_without_duplicate_coarse_work() -> None:
    matrix = np.array([[-1.0, 10.0], [0.0, -2.0]], dtype=complex)
    coarse_times = np.array([0.0, 0.5, 2.0])

    points, peak = _independent_transient_scan(
        matrix, coarse_times, np.eye(2), 9
    )

    times = np.array([point.time for point in points])
    assert times.size == np.unique(times).size
    assert set(coarse_times) <= set(times)
    assert peak.point.time == 0.75
    assert peak.point.gain == max(point.gain for point in points)
    assert not peak.on_time_boundary


def test_mechanism_contrast_separates_materiality_from_relative_drift() -> None:
    thresholds = {
        "relative_resolution_drift": 0.2,
        "spectral_relative_materiality": 1e-5,
        "transient_relative_materiality": 1e-5,
    }
    common = {
        "base_spectral_reference": -1.0,
        "refined_spectral_reference": -1.0,
        "spectral_participants_converged": True,
        "time_factors": np.array([0.0, 1.0]),
        "thresholds": thresholds,
        "transient_participants_converged": True,
    }

    tiny = _one_mechanism_contrast(
        base_spectral_effect=1e-8,
        refined_spectral_effect=1e-9,
        base_gain_effects=np.array([0.0, 1e-8]),
        refined_gain_effects=np.array([0.0, 1e-9]),
        **common,
    )
    assert tiny["classification"] == "below_declared_materiality"
    assert not tiny["contrast_converged"]

    converged = _one_mechanism_contrast(
        base_spectral_effect=0.1,
        refined_spectral_effect=0.09,
        base_gain_effects=np.array([0.0, 0.1]),
        refined_gain_effects=np.array([0.0, 0.09]),
        **common,
    )
    assert converged["classification"] == "converged_material_contrast"

    unresolved = _one_mechanism_contrast(
        base_spectral_effect=0.1,
        refined_spectral_effect=0.01,
        base_gain_effects=np.array([0.0, 0.1]),
        refined_gain_effects=np.array([0.0, 0.01]),
        **common,
    )
    assert unresolved["classification"] == "unresolved_material_contrast"

    sign_flip = _one_mechanism_contrast(
        base_spectral_effect=0.1,
        refined_spectral_effect=0.09,
        base_gain_effects=np.array([0.0, 0.1]),
        refined_gain_effects=np.array([0.0, -0.1]),
        **common,
    )
    assert sign_flip["classification"] == "unresolved_material_contrast"
    assert sign_flip["transient_signed_curve_relative_drift"] == 2.0

    peak_shift = _one_mechanism_contrast(
        base_spectral_effect=0.1,
        refined_spectral_effect=0.09,
        base_gain_effects=np.array([0.0, 0.1, 0.0]),
        refined_gain_effects=np.array([0.0, 0.0, 0.1]),
        time_factors=np.array([0.0, 1.0, 2.0]),
        thresholds=thresholds,
        spectral_participants_converged=True,
        transient_participants_converged=True,
        base_spectral_reference=-1.0,
        refined_spectral_reference=-1.0,
    )
    assert peak_shift["classification"] == "unresolved_material_contrast"
    assert peak_shift["transient_peak_time_factor_drift"] == 0.5

    participant_failure = _one_mechanism_contrast(
        base_spectral_effect=1e-8,
        refined_spectral_effect=1e-9,
        base_gain_effects=np.array([0.0, 1e-8]),
        refined_gain_effects=np.array([0.0, 1e-9]),
        **{**common, "spectral_participants_converged": False},
    )
    assert participant_failure["classification"] == (
        "unresolved_participant_screen"
    )
    assert participant_failure["spectral_classification"] == (
        "unresolved_participant_screen"
    )
    assert participant_failure["transient_classification"] == (
        "below_declared_materiality"
    )
