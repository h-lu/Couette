import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from couette.diagnostics.time_ordered import (
    exponential_midpoint,
    gauss_magnus4,
    relative_propagator_difference,
)
from couette.experiments.time_ordered_streak import run_time_ordered_streak


def test_time_ordered_methods_are_exact_for_constant_generator() -> None:
    matrix = np.array([[-1.0, 2.0], [0.0, -0.5]], dtype=complex)

    def generator(_: float) -> np.ndarray:
        return matrix

    exact = expm(1.25 * matrix)
    magnus = gauss_magnus4(generator, 0.0, 1.25, 3).propagator
    midpoint = exponential_midpoint(generator, 0.0, 1.25, 5).propagator
    assert np.allclose(magnus, exact, atol=1e-12)
    assert np.allclose(midpoint, exact, atol=1e-12)
    assert relative_propagator_difference(magnus, midpoint) < 1e-12


def test_time_ordered_workflow_keeps_cautious_flags(tmp_path: Path) -> None:
    config = {
        "slow_time_start": 0.005,
        "roll_mode": 1,
        "amplitude": 2.0,
        "initial_width": 1.0,
        "streamwise_mode": 1,
        "nus": [0.05],
        "elapsed_tau_ed_factors": [0.0, 0.5],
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
        "magnus_steps_per_tau_ed": 1,
        "output_root": str(tmp_path),
    }
    result = run_time_ordered_streak(config, Path.cwd())
    expected = {
        "config.json",
        "discretization.json",
        "gain.csv",
        "metadata.json",
        "optimal_vectors.npz",
        "summary.json",
        "trajectory_endpoints.npz",
        "validation.json",
    }
    assert expected <= {path.name for path in result.iterdir()}
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert summary["validated_full_orbit_linear_regrowth"] is False
    assert summary["validated_linear_dynamic_pde_regrowth"] is False
    assert summary["validated_nonlinear_breakdown"] is False
