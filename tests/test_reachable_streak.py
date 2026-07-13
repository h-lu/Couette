import numpy as np

from couette.models.reachable_streak import (
    ReachableStreakParameters,
    generate_reachable_streak,
)
from couette.numerics.hermite import HermiteFourierDiscretization


def test_reachable_streak_is_solenoidal_and_follows_initial_tangent() -> None:
    discretization = HermiteFourierDiscretization(
        6, 2, quadrature_order=20, z_points=17
    )
    snapshot = generate_reachable_streak(
        ReachableStreakParameters(0.001, discretization)
    )
    assert snapshot.diagnostics["success"] is True
    assert snapshot.diagnostics["divergence_defect"] < 1e-10
    assert snapshot.diagnostics["profile_l2"] > 0
    assert snapshot.diagnostics["tangent_relative_error"] < 0.2
    assert snapshot.diagnostics["profile_real_symmetry_defect"] < 1e-10
    assert np.linalg.norm(snapshot.initial_roll_y) > 0
    initial_roll_y, initial_roll_z, initial_streak = snapshot.trajectory.evaluate(0.0)
    final_roll_y, final_roll_z, final_streak = snapshot.trajectory.evaluate(0.001)
    assert np.allclose(initial_roll_y, snapshot.initial_roll_y)
    assert np.allclose(initial_roll_z, snapshot.initial_roll_z)
    assert np.linalg.norm(initial_streak) < 1e-14
    assert np.allclose(final_roll_y, snapshot.roll_y)
    assert np.allclose(final_roll_z, snapshot.roll_z)
    assert np.allclose(final_streak, snapshot.streak)
