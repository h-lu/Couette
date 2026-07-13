import numpy as np

from couette.numerics.hermite import HermiteFourierDiscretization


def test_hermite_operators_have_expected_adjoint_structure() -> None:
    discretization = HermiteFourierDiscretization(8, 2, quadrature_order=24)
    y, derivative, second = discretization.operators()
    assert np.allclose(y, y.T)
    assert np.allclose(derivative, -derivative.T)
    assert np.allclose(second, second.T)
    assert derivative[0, 1] == np.sqrt(0.5)
    assert second[0, 0] == -0.5
    assert second[2, 0] == np.sqrt(2.0) / 2.0


def test_hermite_fourier_projection_round_trip() -> None:
    discretization = HermiteFourierDiscretization(
        6, 2, quadrature_order=24, z_points=17
    )
    coefficients = np.zeros((6, 5), dtype=complex)
    coefficients[0, 2] = 0.75
    coefficients[2, 1] = 0.25j
    coefficients[1, 3] = -0.25j
    recovered = discretization.project(discretization.evaluate(coefficients))
    assert np.allclose(recovered, coefficients, atol=1e-12)


def test_hermite_product_is_stable_under_quadrature_refinement() -> None:
    coarse = HermiteFourierDiscretization(
        8, 2, quadrature_order=16, z_points=17
    )
    refined = HermiteFourierDiscretization(
        8, 2, quadrature_order=64, z_points=33
    )
    left = np.zeros((8, 5), dtype=complex)
    right = np.zeros_like(left)
    left[-1, 1] = 1.0
    right[-1, 3] = 1.0
    assert np.allclose(coarse.multiply(left, right), refined.multiply(left, right))


def test_h2_factor_retains_second_derivative_overflow() -> None:
    discretization = HermiteFourierDiscretization(4, 0, scale=1.25)
    factor = discretization.scalar_h2_factors(2.0 * np.pi)[0]
    assert factor.shape == (6, 4)
    expected_overflow = -np.sqrt(4 * 5) / (2.0 * discretization.scale**2)
    assert factor[5, 3] == expected_overflow
    gram = discretization.scalar_h2_gram(2.0 * np.pi)[0]
    assert np.allclose(gram, factor.T @ factor)
    assert np.linalg.eigvalsh(gram)[0] > 0.0
