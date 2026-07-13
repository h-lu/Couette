import numpy as np

from couette.models.rnl import RNLParameters, RNLState, SingleStreamwiseModeRNL
from couette.models.sheared_rnl import (
    ShearedSingleStreamwiseModeRNL,
    integrate_sheared_rnl,
)
from couette.numerics.hermite import HermiteFourierDiscretization


def _models(
    final_time: float = 0.002,
) -> tuple[SingleStreamwiseModeRNL, ShearedSingleStreamwiseModeRNL]:
    parameters = RNLParameters(0.05, 1, final_time)
    discretization = HermiteFourierDiscretization(
        5, 1, quadrature_order=18, z_points=9
    )
    return (
        SingleStreamwiseModeRNL(parameters, discretization),
        ShearedSingleStreamwiseModeRNL(parameters, discretization),
    )


def _state(model: ShearedSingleStreamwiseModeRNL, seed: int = 31) -> RNLState:
    rng = np.random.default_rng(seed)
    raw = RNLState(
        mean=rng.normal(size=model.tensor_shape)
        + 1j * rng.normal(size=model.tensor_shape),
        wave=rng.normal(size=model.tensor_shape)
        + 1j * rng.normal(size=model.tensor_shape),
    )
    return model.project_state_at(raw, 0.0)


def test_moving_projection_and_affine_rate_are_constraint_tangent() -> None:
    _, model = _models()
    time = 0.37
    state = model.project_state_at(_state(model), time)
    unconstrained = model.unconstrained_wave_rhs(time, state.mean, state.wave)
    rate = model.affine_wave_rate(time, state.wave, unconstrained)
    constraint_rate = model.wave_constraint_time_derivative()
    tangent = np.empty_like(model.wave_divergence(rate, time))
    for index, beta in enumerate(model.wavenumbers):
        tangent[index] = (
            model.wave_divergence_matrix(float(beta), time)
            @ rate[index].ravel()
            + constraint_rate @ state.wave[index].ravel()
        )
    assert np.linalg.norm(model.wave_divergence(state.wave, time)) < 1e-11
    assert np.linalg.norm(tangent) < 1e-10
    assert abs(np.vdot(state.wave, rate - unconstrained).real) < 1e-10

    rng = np.random.default_rng(35)
    off_manifold = state.wave + 1e-4 * (
        rng.normal(size=model.tensor_shape)
        + 1j * rng.normal(size=model.tensor_shape)
    )
    off_rate = model.affine_wave_rate(time, off_manifold, unconstrained)
    for index, beta in enumerate(model.wavenumbers):
        constraint = model.wave_divergence_matrix(float(beta), time)
        defect = constraint @ off_manifold[index].ravel()
        defect_rate = (
            constraint @ off_rate[index].ravel()
            + constraint_rate @ off_manifold[index].ravel()
        )
        assert np.allclose(
            defect_rate, -model.constraint_damping * defect, atol=1e-10
        )


def test_shifted_viscosity_has_exact_positive_dissipation() -> None:
    _, model = _models()
    state = _state(model)
    time = 0.41
    viscous = np.empty(model.tensor_shape, dtype=complex)
    for component in range(3):
        viscous[:, component, :] = model.shifted_laplacian(
            state.wave[:, component, :].T, time
        ).T
    measured = -float(np.vdot(state.wave, viscous).real)
    assert np.isclose(measured, model.wave_dissipation(state.wave, time))


def test_physical_h2_at_zero_matches_eulerian_factor() -> None:
    eulerian, model = _models()
    state = _state(model)
    sheared_h2 = model.physical_h2_breakdown(state, 0.0)
    eulerian_h2 = eulerian.h2_breakdown(state)
    assert np.isclose(sheared_h2.mean, eulerian_h2.mean)
    assert np.isclose(sheared_h2.wave, eulerian_h2.wave)
    assert 0.0 <= model.wave_h2_overflow_fraction(state.wave, 0.3) <= 1.0


def test_zero_time_projected_rhs_matches_eulerian_coordinates() -> None:
    eulerian, model = _models()
    state = _state(model, seed=32)
    sheared_rate = model.wave_rhs_at(0.0, state.mean, state.wave)
    physical_rate = np.empty_like(sheared_rate)
    for component in range(3):
        field = state.wave[:, component, :].T
        physical_rate[:, component, :] = (
            sheared_rate[:, component, :].T
            - 1j * model.alpha * (model.y @ field)
        ).T
    physical_rate = eulerian.wave_space.project(physical_rate)
    expected = eulerian.wave_rhs(state.mean, state.wave)
    assert np.allclose(physical_rate, expected, atol=1e-10)


def test_full_energy_budget_and_short_integration() -> None:
    _, model = _models(final_time=0.001)
    state = _state(model, seed=33)
    time = 0.23
    state = model.project_state_at(state, time)
    rate = model.rhs_at(time, state)
    measured = float(
        np.vdot(state.mean, rate.mean).real
        + np.vdot(state.wave, rate.wave).real
    )
    streak = state.mean[:, 0, :]
    roll_y = state.mean[:, 1, :]
    wave_u = state.wave[:, 0, :]
    wave_v = state.wave[:, 1, :]
    mean_viscous = model.parameters.nu * sum(
        np.vdot(
            state.mean[:, component, :].T,
            model.laplacian(state.mean[:, component, :].T, 0.0),
        ).real
        for component in range(3)
    )
    expected = float(
        -np.vdot(streak, roll_y).real
        - np.vdot(wave_u, wave_v).real
        + mean_viscous
        - model.parameters.nu * model.wave_dissipation(state.wave, time)
    )
    assert np.isclose(measured, expected, atol=1e-9)

    initial = model.project_state_at(_state(model, seed=34), 0.0)
    trajectory = integrate_sheared_rnl(model, initial)
    final = trajectory.evaluate(model.parameters.final_time)
    assert np.linalg.norm(
        model.wave_divergence(final.wave, model.parameters.final_time)
    ) < 1e-8
    assert model.real_symmetry_defect(final.mean) < 1e-10
