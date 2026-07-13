import json
from pathlib import Path

import numpy as np

from couette.experiments.rnl_finite_time_optimization import (
    SecondOrderStreakTargetProblem,
    run_rnl_finite_time_optimization,
)
from couette.numerics.hermite import HermiteFourierDiscretization


def _problem() -> SecondOrderStreakTargetProblem:
    return SecondOrderStreakTargetProblem(
        nu=0.05,
        streamwise_mode=1,
        spanwise_mode=1,
        target_time=0.002,
        discretization=HermiteFourierDiscretization(
            hermite_modes=4,
            fourier_modes=3,
            quadrature_order=16,
            z_points=25,
        ),
        target_kind="roll_lift_up_streak",
        relative_tolerance=1e-10,
        absolute_tolerance=1e-12,
    )


def test_target_selector_keeps_only_doubled_streamwise_modes() -> None:
    problem = _problem()
    mean = np.zeros(problem.model.tensor_shape, dtype=complex)
    mean[problem.zero_index, 0, 0] = 3.0
    mean[problem.target_indices, 0, 1] = (1.0, 2.0)
    other = next(
        index
        for index in range(mean.shape[0])
        if index not in {*problem.target_indices, problem.zero_index}
    )
    mean[other, 0, 2] = 4.0

    selected = problem.target_streak(mean)
    breakdown = problem.streak_breakdown(mean)

    assert np.linalg.norm(selected) == np.sqrt(5.0)
    assert breakdown["beta_zero_streak_l2"] == 3.0
    assert breakdown["beta_doubled_streak_l2"] == np.sqrt(5.0)
    assert breakdown["other_streak_l2"] == 4.0


def test_log_streak_gradient_is_normalized_and_phase_invariant() -> None:
    problem = _problem()
    vector = 2.7 * problem.sphere.gaussian_vector()
    evaluated = problem.evaluate(vector, with_gradient=True)
    assert evaluated.gradient is not None
    gradient = evaluated.gradient
    direction = gradient / np.linalg.norm(gradient)
    step = 2e-5
    centered = (
        problem.evaluate(vector + step * direction, with_gradient=False)
        .log_streak_energy
        - problem.evaluate(vector - step * direction, with_gradient=False)
        .log_streak_energy
    ) / (2.0 * step)
    tangent = float(np.dot(gradient, direction))
    relative_error = abs(centered - tangent) / max(
        abs(centered), abs(tangent), 1e-12
    )
    half = vector.size // 2
    phase = np.concatenate([-vector[half:], vector[:half]])

    assert relative_error < 2e-5
    assert abs(float(np.dot(vector, gradient))) < 2e-9 * np.linalg.norm(
        gradient
    )
    assert abs(float(np.dot(phase, gradient))) < 2e-8 * (
        np.linalg.norm(phase) * np.linalg.norm(gradient)
    )
    assert evaluated.streak_l2 > 0.0


def test_total_response_is_direct_plus_roll_response() -> None:
    problem = _problem()
    vector = problem.sphere.gaussian_vector()
    metrics, states = problem.response_decomposition(vector)

    np.testing.assert_allclose(
        states["total"].mean,
        states["direct"].mean + states["roll"].mean,
        rtol=2e-9,
        atol=2e-12,
    )
    assert metrics["mean_response_additivity_defect"] < 2e-9
    assert metrics["target_total_streak_l2"] > 0.0
    assert metrics["target_roll_lift_up_streak_l2"] > 0.0
    assert metrics["target_direct_streak_l2"] > 0.0


def test_finite_time_optimizer_writes_auditable_artifacts(
    tmp_path: Path,
) -> None:
    source_problem = SecondOrderStreakTargetProblem(
        nu=0.05,
        streamwise_mode=1,
        spanwise_mode=1,
        target_time=0.001,
        discretization=HermiteFourierDiscretization(
            hermite_modes=6,
            fourier_modes=3,
            quadrature_order=16,
            z_points=25,
        ),
    )
    source_vector = source_problem.sphere.gaussian_vector()
    source_wave = source_problem.sphere.wave_from_vector(source_vector)
    source_seed = tmp_path / "source_seed.npz"
    np.savez_compressed(
        source_seed,
        positive_oblique=source_wave[source_problem.sphere.positive_index],
        streamwise_mode=np.array([1]),
        spanwise_mode=np.array([1]),
        hermite_modes=np.array([6]),
        scale=np.array([1.0]),
    )
    config = {
        "nu": 0.05,
        "streamwise_mode": 1,
        "spanwise_mode": 1,
        "target_kind": "roll_lift_up_streak",
        "target_time_factor": 0.001,
        "random_seed": 72,
        "tail_modes": 2,
        "gradient_audit_step": 1e-5,
        "initial_seed_path": str(source_seed),
        "levels": [
            {
                "hermite_modes": 4,
                "fourier_modes": 3,
                "quadrature_order": 16,
                "z_points": 25,
                "random_restarts": 0,
                "max_iterations": 1,
            }
        ],
        "transfer_discretizations": [
            {
                "hermite_modes": 6,
                "fourier_modes": 3,
                "quadrature_order": 16,
                "z_points": 25,
            }
        ],
        "ode_relative_tolerance": 1e-9,
        "ode_absolute_tolerance": 1e-12,
        "output_root": str(tmp_path),
    }
    result = run_rnl_finite_time_optimization(config, Path.cwd())

    expected = {
        "config.json",
        "finest_seed.npz",
        "levels.csv",
        "metadata.json",
        "optimizations.csv",
        "seed.npz",
        "summary.json",
        "target_states.npz",
        "transfers.csv",
    }
    assert expected <= {path.name for path in result.iterdir()}
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    level = summary["all_levels"][0]
    transfer = summary["transfers"][0]
    assert summary["target_kind"] == "roll_lift_up_streak"
    assert "local search" in summary["evidence_level"]
    assert summary["local_optimality"].startswith("only a multistart")
    assert summary["global_optimality"].startswith("not claimed")
    assert summary["final_optimized_target_streak_l2"] > 0.0
    assert summary["optimized_seed_hermite_modes"] == 4
    assert summary["finest_transferred_seed_hermite_modes"] == 6
    assert np.isclose(
        level["target_streak_l2"],
        level["target_roll_lift_up_streak_l2"],
        rtol=1e-8,
    )
    assert len(summary["initial_seed_sha256"]) == 64
    assert level["radial_gradient_defect"] < 1e-8
    assert level["phase_gradient_defect"] < 1e-8
    assert level["gradient_directional_relative_error"] < 2e-4
    assert 0.0 <= level["final_wave_coefficient_tail_fraction"] <= 1.0
    assert 0.0 <= level["final_wave_h2_overflow_fraction"] <= 1.0
    assert 0.0 <= level["target_streak_hermite_tail_fraction"] <= 1.0
    assert transfer["hermite_modes"] == 6
    assert 0.0 <= transfer["final_wave_h2_overflow_fraction"] <= 1.0
    assert (
        summary["response_decomposition"][
            "mean_response_additivity_defect"
        ]
        < 1e-8
    )
    with np.load(result / "seed.npz", allow_pickle=False) as seed:
        assert seed["positive_oblique"].shape == (3, 4)
        assert str(seed["target_kind"].item()) == "roll_lift_up_streak"
    with np.load(result / "finest_seed.npz", allow_pickle=False) as seed:
        assert seed["positive_oblique"].shape == (3, 6)
        assert int(seed["source_optimized_hermite_modes"].item()) == 4
