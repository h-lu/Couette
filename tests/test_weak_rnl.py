import numpy as np

from couette.experiments.rnl_seed_optimization import (
    ObliquePairRollForcingProblem,
)
from couette.models.rnl import RNLParameters, RNLState, SingleStreamwiseModeRNL
from couette.models.sheared_rnl import (
    ShearedSingleStreamwiseModeRNL,
    integrate_sheared_rnl,
)
from couette.models.weak_rnl import (
    SecondOrderShearedRNL,
    integrate_second_order_target,
)
from couette.numerics.hermite import HermiteFourierDiscretization


def _models() -> tuple[
    ObliquePairRollForcingProblem, SecondOrderShearedRNL
]:
    discretization = HermiteFourierDiscretization(
        hermite_modes=4,
        fourier_modes=3,
        quadrature_order=16,
        z_points=25,
    )
    parameters = RNLParameters(
        nu=0.05,
        streamwise_mode=1,
        final_time=0.002,
        relative_tolerance=1e-10,
        absolute_tolerance=1e-12,
    )
    eulerian = SingleStreamwiseModeRNL(parameters, discretization)
    sheared = ShearedSingleStreamwiseModeRNL(parameters, discretization)
    return ObliquePairRollForcingProblem(eulerian, 1), SecondOrderShearedRNL(
        sheared
    )


def _directional_wave(
    problem: ObliquePairRollForcingProblem,
    vector: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    unit = problem.normalize_real_vector(vector)
    tangent = direction - unit * float(np.dot(unit, direction))
    norm = float(np.linalg.norm(tangent))
    return norm * problem.wave_from_vector(tangent)


def test_reynolds_stress_tangent_matches_centered_difference() -> None:
    problem, _ = _models()
    rng = np.random.default_rng(61)
    vector = problem.normalize_real_vector(
        rng.normal(size=problem.real_dimension)
    )
    direction = problem.normalize_real_vector(
        rng.normal(size=problem.real_dimension)
    )
    wave = problem.wave_from_vector(vector)
    tangent = _directional_wave(problem, vector, direction)
    measured = problem.model.reynolds_stress_divergence_tangent(
        wave, tangent
    )
    step = 1e-6
    expected = (
        problem.model.reynolds_stress_divergence(wave + step * tangent)
        - problem.model.reynolds_stress_divergence(wave - step * tangent)
    ) / (2.0 * step)
    assert np.allclose(measured, expected, rtol=2e-9, atol=2e-11)


def test_reynolds_stress_tangent_has_quadratic_and_phase_identities() -> None:
    problem, _ = _models()
    wave = problem.wave_from_vector(problem.gaussian_vector())
    forcing = problem.model.reynolds_stress_divergence(wave)

    radial = problem.model.reynolds_stress_divergence_tangent(wave, wave)
    phase = problem.model.reynolds_stress_divergence_tangent(wave, 1j * wave)

    np.testing.assert_allclose(radial, 2.0 * forcing, atol=1e-14)
    assert np.linalg.norm(phase) < 1e-13 * np.linalg.norm(forcing)


def test_second_order_mean_rate_is_linear() -> None:
    problem, model = _models()
    rng = np.random.default_rng(63)
    raw = rng.normal(size=model.model.tensor_shape) + 1j * rng.normal(
        size=model.model.tensor_shape
    )
    mean = model.model.mean_space.project(model.model.realify_tensor(raw))
    mean = model.model.realify_tensor(mean)

    rate = model.linear_mean_rhs(mean)
    doubled_rate = model.linear_mean_rhs(2.0 * mean)

    np.testing.assert_allclose(doubled_rate, 2.0 * rate, atol=2e-14)
    zero = np.zeros_like(mean)
    wave = problem.wave_from_vector(problem.gaussian_vector())
    np.testing.assert_allclose(
        model.rhs_at(0.0, RNLState(mean=mean, wave=zero)).mean,
        rate,
        atol=2e-14,
    )
    assert np.linalg.norm(model.reynolds_forcing(wave)) > 0.0


def test_second_order_batched_tangent_matches_full_target_difference() -> None:
    problem, model = _models()
    rng = np.random.default_rng(62)
    vector = problem.gaussian_vector()
    direction = problem.normalize_real_vector(
        rng.normal(size=problem.real_dimension)
    )
    wave = problem.wave_from_vector(vector)
    tangent_wave = _directional_wave(problem, vector, direction)
    zero = np.zeros(model.model.tensor_shape, dtype=complex)
    initial = RNLState(mean=zero, wave=wave)
    tangent = RNLState(mean=zero, wave=tangent_wave)
    evaluated = integrate_second_order_target(model, initial, (tangent,))

    step = 2e-5
    plus = RNLState(
        mean=zero,
        wave=problem.wave_from_vector(vector + step * direction),
    )
    minus = RNLState(
        mean=zero,
        wave=problem.wave_from_vector(vector - step * direction),
    )
    plus_final = integrate_second_order_target(model, plus).state
    minus_final = integrate_second_order_target(model, minus).state
    mean_difference = (plus_final.mean - minus_final.mean) / (2.0 * step)
    wave_difference = (plus_final.wave - minus_final.wave) / (2.0 * step)

    assert np.allclose(
        evaluated.tangents[0].mean,
        mean_difference,
        rtol=2e-6,
        atol=2e-9,
    )
    assert np.allclose(
        evaluated.tangents[0].wave,
        wave_difference,
        rtol=2e-6,
        atol=2e-9,
    )
    assert np.linalg.norm(evaluated.state.mean[:, 0, :]) > 0.0


def test_second_order_mean_is_exactly_quadratic_in_wave_amplitude() -> None:
    problem, model = _models()
    wave = problem.wave_from_vector(problem.gaussian_vector())
    zero = np.zeros(model.model.tensor_shape, dtype=complex)
    unit = integrate_second_order_target(
        model, RNLState(mean=zero, wave=wave)
    ).state
    scaled = integrate_second_order_target(
        model, RNLState(mean=zero, wave=0.25 * wave)
    ).state

    assert np.allclose(scaled.wave, 0.25 * unit.wave, rtol=2e-9, atol=1e-12)
    assert np.allclose(
        scaled.mean, 0.25**2 * unit.mean, rtol=2e-9, atol=1e-12
    )


def test_second_order_model_is_the_weak_limit_of_full_rnl() -> None:
    discretization = HermiteFourierDiscretization(
        hermite_modes=4,
        fourier_modes=3,
        quadrature_order=16,
        z_points=25,
    )
    parameters = RNLParameters(
        nu=0.05,
        streamwise_mode=1,
        final_time=0.2,
        relative_tolerance=1e-11,
        absolute_tolerance=1e-13,
    )
    eulerian = SingleStreamwiseModeRNL(parameters, discretization)
    sheared = ShearedSingleStreamwiseModeRNL(parameters, discretization)
    problem = ObliquePairRollForcingProblem(eulerian, 1)
    wave = problem.wave_from_vector(problem.gaussian_vector())
    zero = np.zeros_like(wave)
    weak = integrate_second_order_target(
        SecondOrderShearedRNL(sheared), RNLState(mean=zero, wave=wave)
    ).state

    errors: list[tuple[float, float]] = []
    for amplitude in (0.8, 0.4):
        full = integrate_sheared_rnl(
            sheared, RNLState(mean=zero, wave=amplitude * wave)
        ).evaluate(parameters.final_time)
        errors.append(
            (
                float(
                    np.linalg.norm(full.mean / amplitude**2 - weak.mean)
                    / np.linalg.norm(weak.mean)
                ),
                float(
                    np.linalg.norm(full.wave / amplitude - weak.wave)
                    / np.linalg.norm(weak.wave)
                ),
            )
        )

    assert errors[1][0] < 0.35 * errors[0][0]
    assert errors[1][1] < 0.35 * errors[0][1]
