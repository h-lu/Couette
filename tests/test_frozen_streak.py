import json
from pathlib import Path

import numpy as np

from couette.experiments.frozen_streak import run_frozen_streak
from couette.models.frozen_streak import (
    FrozenStreakOperator,
    FrozenStreakParameters,
    MeanWaveOperator,
    ReachableOrbitWaveOperator,
    reproject_coefficients,
)
from couette.numerics.hermite import HermiteFourierDiscretization


def test_frozen_operator_projection_and_candidate_residual() -> None:
    discretization = HermiteFourierDiscretization(
        4, 1, quadrature_order=16, z_points=9
    )
    streak = np.zeros((4, 3), dtype=complex)
    operator = FrozenStreakOperator(
        FrozenStreakParameters(0.05, 1), discretization, streak
    )
    rng = np.random.default_rng(7)
    coefficients = rng.normal(size=(3, 3, 4)) + 1j * rng.normal(
        size=(3, 3, 4)
    )
    projected = operator.project(coefficients)
    assert np.linalg.norm(operator.divergence(projected)) < 1e-11
    assert np.allclose(operator.project(projected), projected, atol=1e-11)
    candidate = operator.leading_candidate()
    assert candidate.discrete_residual < 1e-10
    assert candidate.divergence_defect < 1e-10
    assert operator.null_basis().shape[1] == operator.reduced_dimension


def test_reduced_h2_factor_matches_gram() -> None:
    discretization = HermiteFourierDiscretization(
        4, 1, quadrature_order=16, z_points=9
    )
    operator = FrozenStreakOperator(
        FrozenStreakParameters(0.05, 1),
        discretization,
        np.zeros((4, 3), dtype=complex),
    )
    factor = operator.reduced_h2_factor()
    gram = operator.reduced_h2_gram()
    assert factor.shape[1] == operator.reduced_dimension
    assert np.allclose(gram, factor.conj().T @ factor)
    assert np.linalg.eigvalsh(gram)[0] > 0.0
    rng = np.random.default_rng(11)
    vector = rng.normal(size=operator.reduced_dimension) + 1j * rng.normal(
        size=operator.reduced_dimension
    )
    full = operator.null_basis() @ vector
    assert np.linalg.norm(operator.divergence(full.reshape(3, 3, 4))) < 1e-11
    assert np.isclose(
        np.vdot(vector, gram @ vector).real,
        np.linalg.norm(operator.h2_factor() @ full) ** 2,
    )


def test_pure_streak_energy_budget_closes_on_projected_random_state() -> None:
    discretization = HermiteFourierDiscretization(
        6, 2, quadrature_order=20, z_points=17
    )
    rng = np.random.default_rng(19)
    streak = rng.normal(size=(6, 5)) + 1j * rng.normal(size=(6, 5))
    streak[:, 2] = streak[:, 2].real
    streak[:, :2] = streak[:, 4:2:-1].conj()
    operator = FrozenStreakOperator(
        FrozenStreakParameters(0.03, 1), discretization, streak
    )
    coefficients = operator.project(
        rng.normal(size=(5, 3, 6)) + 1j * rng.normal(size=(5, 3, 6))
    )

    budget = operator.energy_budget(coefficients)
    scale = max(abs(budget.operator_rate), budget.viscous_dissipation, 1.0)
    assert np.linalg.norm(operator.divergence(coefficients)) < 1e-11
    assert np.isclose(
        budget.base_shear_production,
        -np.vdot(coefficients[:, 0, :], coefficients[:, 1, :]).real,
    )
    assert budget.viscous_dissipation > 0.0
    assert np.isclose(
        budget.operator_rate,
        np.vdot(coefficients, operator.apply(coefficients)).real,
    )
    assert np.isclose(budget.operator_rate, budget.reconstructed_rate)
    assert abs(budget.closure_defect) < 1e-12 * scale


def test_zero_streak_energy_budget_has_only_couette_and_viscous_terms() -> None:
    discretization = HermiteFourierDiscretization(
        5, 1, quadrature_order=16, z_points=9
    )
    operator = FrozenStreakOperator(
        FrozenStreakParameters(0.04, 1),
        discretization,
        np.zeros((5, 3), dtype=complex),
    )
    rng = np.random.default_rng(23)
    coefficients = operator.project(
        rng.normal(size=(3, 3, 5)) + 1j * rng.normal(size=(3, 3, 5))
    )

    budget = operator.energy_budget(coefficients)
    assert budget.wall_normal_streak_shear_production == 0.0
    assert budget.spanwise_push_over_production == 0.0
    assert np.isclose(
        budget.operator_rate,
        budget.base_shear_production - budget.viscous_dissipation,
    )
    assert abs(budget.closure_defect) < 1e-12 * max(
        abs(budget.operator_rate), budget.viscous_dissipation, 1.0
    )


def test_full_orbit_operator_reduces_to_frozen_operator_for_zero_roll() -> None:
    discretization = HermiteFourierDiscretization(
        4, 1, quadrature_order=16, z_points=9
    )
    parameters = FrozenStreakParameters(0.05, 1)
    streak = np.zeros((4, 3), dtype=complex)
    frozen = FrozenStreakOperator(parameters, discretization, streak)
    full = ReachableOrbitWaveOperator(
        parameters,
        discretization,
        streak,
        np.zeros_like(streak),
        np.zeros_like(streak),
    )
    assert np.allclose(full.reduced_matrix(), frozen.reduced_matrix())


def test_physical_mean_operator_matches_reachable_roll_scaling() -> None:
    discretization = HermiteFourierDiscretization(
        4, 1, quadrature_order=16, z_points=9
    )
    parameters = FrozenStreakParameters(0.02, 1)
    shape = (discretization.hermite_modes, discretization.mode_count)
    streak = np.zeros(shape, dtype=complex)
    roll_y = np.zeros(shape, dtype=complex)
    roll_z = np.zeros(shape, dtype=complex)
    roll_y[0, 0] = 0.2j
    roll_y[0, -1] = -0.2j
    roll_z[1, 0] = 0.1
    roll_z[1, -1] = 0.1

    reachable = ReachableOrbitWaveOperator(
        parameters, discretization, streak, roll_y, roll_z
    )
    physical = MeanWaveOperator(
        parameters,
        discretization,
        streak,
        parameters.nu * roll_y,
        parameters.nu * roll_z,
    )

    assert np.allclose(
        reachable.reduced_matrix(),
        physical.reduced_matrix(),
        atol=1e-12,
    )


def test_reprojection_preserves_coefficients_at_identical_scale() -> None:
    discretization = HermiteFourierDiscretization(
        4, 1, quadrature_order=16, z_points=9
    )
    coefficients = np.zeros((3, 3, 4), dtype=complex)
    coefficients[1, 0, 0] = 1.0
    coefficients[0, 2, 1] = 0.25j
    reprojected = reproject_coefficients(
        coefficients, discretization, discretization, 3
    )
    assert np.allclose(reprojected, coefficients, atol=1e-12)


def test_frozen_streak_workflow_writes_validation_contract(tmp_path: Path) -> None:
    config = {
        "slow_time": 0.02,
        "roll_mode": 1,
        "amplitude": 1.0,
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
        "output_root": str(tmp_path),
    }
    result = run_frozen_streak(config, Path.cwd())
    expected = {
        "config.json",
        "convergence.csv",
        "discretization.json",
        "eigenpair.npz",
        "metadata.json",
        "profile.json",
        "profile.npz",
        "residual.json",
        "scale_scan.csv",
        "spectral_isolation.json",
        "summary.json",
        "tail_bound.json",
        "uniformity.json",
    }
    assert expected <= {path.name for path in result.iterdir()}
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert summary["strict_pde_eigenvalue_validated"] is False
    assert summary["stage_2_status"] in {
        "raw_candidate",
        "converged_discrete_candidate",
    }
