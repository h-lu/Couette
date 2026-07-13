import json
from pathlib import Path

import numpy as np
import pytest

from couette.diagnostics.nonmodal import (
    resolvent_scan,
    transient_growth_scan,
    weighted_transient_growth_scan,
)
from couette.experiments.nonmodal_streak import run_nonmodal_streak


def test_resolvent_scan_matches_normal_diagonal_matrix() -> None:
    matrix = np.diag(np.array([-1.0 + 2.0j, -2.0 - 1.0j], dtype=complex))
    points, peak = resolvent_scan(matrix, np.array([0.5]), np.array([2.0]))
    assert points[0].resolvent_norm == pytest.approx(1.0 / 1.5)
    assert peak.on_real_shift_boundary is True
    assert peak.on_frequency_boundary is True
    assert peak.primal_residual < 1e-12
    assert peak.adjoint_residual < 1e-12


def test_transient_scan_detects_stable_jordan_growth() -> None:
    matrix = np.array([[-1.0, 10.0], [0.0, -1.0]], dtype=complex)
    points, peak = transient_growth_scan(
        matrix, np.array([0.0, 0.2, 0.5, 1.0, 2.0])
    )
    assert points[0].amplitude_gain == pytest.approx(1.0)
    assert peak.point.amplitude_gain > 1.0
    assert peak.point.nonnormal_excess > 1.0
    assert peak.on_time_boundary is False
    assert peak.primal_residual < 1e-12
    assert peak.adjoint_residual < 1e-12


def test_weighted_transient_scan_matches_diagonal_case() -> None:
    matrix = np.diag(np.array([-1.0, -2.0], dtype=complex))
    factor = np.diag(np.array([2.0, 3.0], dtype=complex))
    points, peak = weighted_transient_growth_scan(
        matrix, np.array([0.0, 1.0]), factor
    )
    assert points[0].gain == pytest.approx(0.5)
    assert points[1].gain == pytest.approx(np.exp(-1.0) / 2.0)
    assert peak.point.time == 0.0
    assert peak.on_time_boundary is True
    assert peak.input_norm_defect < 1e-12
    assert peak.primal_residual < 1e-12
    assert peak.adjoint_residual < 1e-12


def test_nonmodal_workflow_writes_cautious_contract(tmp_path: Path) -> None:
    config = {
        "slow_time": 0.01,
        "roll_mode": 1,
        "amplitude": 2.0,
        "initial_width": 1.0,
        "streamwise_mode": 1,
        "nus": [0.05],
        "base_discretization": {
            "hermite_modes": 4,
            "fourier_modes": 1,
            "quadrature_order": 16,
            "z_points": 9,
        },
        "refined_discretization": {
            "hermite_modes": 6,
            "fourier_modes": 2,
            "quadrature_order": 20,
            "z_points": 17,
        },
        "resolvent_eta_factors": [0.25, 0.5],
        "resolvent_frequency_max": 10.0,
        "resolvent_frequency_points": 9,
        "transient_time_factors": [0.0, 0.5, 1.0],
        "output_root": str(tmp_path),
    }
    result = run_nonmodal_streak(config, Path.cwd())
    expected = {
        "config.json",
        "discretization.json",
        "matrix_diagnostics.csv",
        "metadata.json",
        "optimal_vectors.npz",
        "profile.json",
        "profile.npz",
        "resolvent_scan.csv",
        "scale_validation.csv",
        "summary.json",
        "transient_gain.csv",
        "validation.json",
    }
    assert expected <= {path.name for path in result.iterdir()}
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert summary["strict_pde_resolvent_validated"] is False
    assert summary["validated_dynamic_regrowth"] is False
    assert summary["h2_to_l2_statuses"][0] in {
        "raw_h2_to_l2_candidate",
        "screened_discrete_h2_to_l2_candidate",
    }
    assert summary["entries"][0]["peak_h2_to_l2_gain"] > 0.0
    discretization = json.loads(
        (result / "discretization.json").read_text(encoding="utf-8")
    )
    assert "exact Bessel H2->L2" in discretization["norm"]
    vectors = np.load(result / "optimal_vectors.npz")
    assert "h2_transient_initial_full" in vectors
