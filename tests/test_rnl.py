import numpy as np
import pytest

from couette.models.frozen_streak import (
    FrozenStreakOperator,
    FrozenStreakParameters,
)
from couette.models.rnl import (
    RNLParameters,
    RNLState,
    SingleStreamwiseModeRNL,
    integrate_rnl,
)
from couette.numerics.hermite import HermiteFourierDiscretization


def _model(final_time: float = 0.01) -> SingleStreamwiseModeRNL:
    return SingleStreamwiseModeRNL(
        RNLParameters(0.05, 1, final_time),
        HermiteFourierDiscretization(
            4, 1, quadrature_order=16, z_points=9
        ),
    )


def _random_state(model: SingleStreamwiseModeRNL, seed: int = 20) -> RNLState:
    rng = np.random.default_rng(seed)
    mean = rng.normal(size=model.tensor_shape) + 1j * rng.normal(
        size=model.tensor_shape
    )
    wave = rng.normal(size=model.tensor_shape) + 1j * rng.normal(
        size=model.tensor_shape
    )
    return model.project_state(RNLState(mean=mean, wave=wave))


def test_sharp_and_realify_preserve_nontrivial_spanwise_phase() -> None:
    coefficients = np.zeros((4, 3), dtype=complex)
    coefficients[1, 0] = 1.0 + 2.0j
    coefficients[1, 2] = -0.5 + 0.25j
    realified = SingleStreamwiseModeRNL.realify_scalar(coefficients)
    assert np.allclose(
        SingleStreamwiseModeRNL.sharp_scalar(realified), realified
    )
    expected_negative = 0.5 * ((1.0 + 2.0j) + (-0.5 - 0.25j))
    assert np.isclose(realified[1, 0], expected_negative)
    assert np.isclose(realified[1, 2], expected_negative.conjugate())
    assert not np.allclose(realified, np.real(coefficients))


@pytest.mark.parametrize("mode", [0, 0.5, True])
def test_parameters_reject_invalid_streamwise_modes(mode: object) -> None:
    with pytest.raises(ValueError, match="nonzero integer"):
        RNLParameters(0.05, mode, 0.1)  # type: ignore[arg-type]


@pytest.mark.parametrize("tolerance", [0.0, np.inf, np.nan])
def test_parameters_reject_invalid_tolerances(tolerance: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        RNLParameters(0.05, 1, 0.1, relative_tolerance=tolerance)


def test_reynolds_stress_is_real_phase_invariant_and_quadratic() -> None:
    model = _model()
    state = _random_state(model)
    forcing = model.reynolds_stress_divergence(state.wave)
    phase = np.exp(0.37j)
    assert model.real_symmetry_defect(forcing) < 1e-12
    assert np.allclose(
        model.reynolds_stress_divergence(phase * state.wave),
        forcing,
        atol=1e-11,
    )
    assert np.allclose(
        model.reynolds_stress_divergence(1.7 * state.wave),
        1.7**2 * forcing,
        atol=1e-11,
    )

    real_coefficients = np.real(state.wave)
    assert np.allclose(
        model.reynolds_stress_divergence(real_coefficients),
        model.reynolds_stress_divergence(real_coefficients.astype(complex)),
    )


def test_rhs_is_solenoidal_and_wave_generates_mean() -> None:
    model = _model()
    state = _random_state(model)
    rate = model.rhs(state)
    assert np.linalg.norm(model.mean_space.divergence(rate.mean)) < 1e-10
    assert np.linalg.norm(model.wave_space.divergence(rate.wave)) < 1e-10

    wave_only = RNLState(mean=np.zeros_like(state.mean), wave=state.wave)
    mean_rate = model.mean_rhs(wave_only.mean, wave_only.wave)
    assert np.linalg.norm(mean_rate) > 1e-6


def test_streak_only_wave_rhs_matches_legacy_frozen_operator() -> None:
    model = _model()
    state = _random_state(model, seed=24)
    rng = np.random.default_rng(25)
    streak = model.realify_scalar(
        rng.normal(
            size=(model.discretization.hermite_modes, model.discretization.mode_count)
        )
        + 1j
        * rng.normal(
            size=(model.discretization.hermite_modes, model.discretization.mode_count)
        )
    )
    mean = np.zeros(model.tensor_shape, dtype=complex)
    mean[:, 0, :] = streak.T
    frozen = FrozenStreakOperator(
        FrozenStreakParameters(
            model.parameters.nu, model.parameters.streamwise_mode
        ),
        model.discretization,
        streak,
    )
    assert np.allclose(model.wave_rhs(mean, state.wave), frozen.apply(state.wave))


def test_discrete_mean_wave_energy_exchange_cancels() -> None:
    model = _model()
    state = _random_state(model, seed=21)
    mean_rate = model.mean_space.project(
        -model.reynolds_stress_divergence(state.wave)
    )
    wave_rate = model.wave_space.project(
        -model.mean_gradient_coupling(state.mean, state.wave)
    )
    mean_transfer = np.vdot(state.mean, mean_rate).real
    wave_transfer = np.vdot(state.wave, wave_rate).real
    scale = max(abs(mean_transfer), abs(wave_transfer), 1.0)
    assert abs(mean_transfer + wave_transfer) < 1e-11 * scale


def test_joint_h2_normalization_and_pythagoras() -> None:
    model = _model()
    state = _random_state(model)
    normalized = model.normalize_joint_h2(state, 0.125)
    h2 = model.h2_breakdown(normalized)
    l2 = model.l2_breakdown(normalized)
    assert np.isclose(h2.total, 0.125, rtol=1e-12)
    assert np.isclose(h2.total**2, h2.mean**2 + h2.wave**2)
    assert np.isclose(l2.total**2, l2.mean**2 + l2.wave**2)


def test_normalized_real_pair_matches_independent_x_parseval_h2() -> None:
    model = _model()
    state = _random_state(model, seed=26)
    x = np.arange(32, dtype=float) / 32.0
    phase = np.exp(1j * model.alpha * x)
    reconstructed_squared = 0.0
    factor_squared = 0.0
    factors = model.discretization.scalar_h2_factors(model.alpha)
    for index, factor in enumerate(factors):
        for component in range(3):
            transformed = factor @ state.wave[index, component]
            physical = np.sqrt(2.0) * np.real(transformed[:, None] * phase[None, :])
            reconstructed_squared += float(np.mean(np.abs(physical) ** 2, axis=1).sum())
            factor_squared += float(np.vdot(transformed, transformed).real)
    assert np.isclose(reconstructed_squared, factor_squared, rtol=1e-12)


def test_zero_trajectory_is_zero_and_wave_only_trajectory_generates_mean() -> None:
    model = _model(final_time=0.002)
    zero = RNLState(
        mean=np.zeros(model.tensor_shape, dtype=complex),
        wave=np.zeros(model.tensor_shape, dtype=complex),
    )
    zero_trajectory = integrate_rnl(model, zero)
    zero_final = zero_trajectory.evaluate(model.parameters.final_time)
    assert np.linalg.norm(zero_final.mean) == 0.0
    assert np.linalg.norm(zero_final.wave) == 0.0

    state = _random_state(model, seed=22)
    wave_only = RNLState(mean=np.zeros_like(state.mean), wave=1e-3 * state.wave)
    trajectory = integrate_rnl(model, wave_only)
    final = trajectory.evaluate(model.parameters.final_time)
    assert np.linalg.norm(final.mean) > 0.0
    assert model.real_symmetry_defect(final.mean) < 1e-10
    assert np.linalg.norm(model.mean_space.divergence(final.mean)) < 1e-10
    assert np.linalg.norm(model.wave_space.divergence(final.wave)) < 1e-10
