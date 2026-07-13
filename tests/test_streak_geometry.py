from dataclasses import FrozenInstanceError, fields

import numpy as np
import pytest

from couette.diagnostics.streak_geometry import (
    STREAK_GEOMETRY_DEFINITION_VERSION,
    compute_streak_geometry,
)
from couette.numerics.hermite import HermiteFourierDiscretization


def _evaluate_at(
    discretization: HermiteFourierDiscretization,
    coefficients: np.ndarray,
    y_nodes: np.ndarray,
    z_nodes: np.ndarray,
) -> np.ndarray:
    basis = discretization.basis_values(y_nodes)
    fourier = np.exp(
        2j * np.pi * np.outer(discretization.z_mode_numbers.astype(float), z_nodes)
    )
    values = basis @ coefficients @ fourier
    assert np.max(np.abs(values.imag)) < 1e-12
    return values.real


def _slice_strength(curvature: np.ndarray, axis: int) -> float:
    maxima = np.max(curvature, axis=axis)
    minima = np.min(curvature, axis=axis)
    return float(np.max(np.sqrt(np.maximum(maxima, 0.0) * np.maximum(-minima, 0.0))))


def test_low_mode_geometry_matches_finite_difference_reference() -> None:
    discretization = HermiteFourierDiscretization(5, 1, scale=1.2)
    coefficients = np.zeros((5, 3), dtype=complex)
    coefficients[0, 1] = 0.7
    coefficients[1, 0] = 0.1
    coefficients[1, 2] = 0.1
    coefficients[2, 0] = 0.075j
    coefficients[2, 2] = -0.075j
    quadrature_order = 24
    z_points = 20

    diagnostic = compute_streak_geometry(
        coefficients,
        discretization,
        quadrature_order=quadrature_order,
        z_points=z_points,
    )

    common = HermiteFourierDiscretization(
        7,
        1,
        scale=discretization.scale,
        quadrature_order=quadrature_order,
        z_points=z_points,
    )
    y_nodes = common.collocation()[0]
    z_nodes = np.arange(z_points, dtype=float) / z_points
    h_y = 2e-4
    h_z = 2e-5
    values = _evaluate_at(discretization, coefficients, y_nodes, z_nodes)
    plus_y = _evaluate_at(discretization, coefficients, y_nodes + h_y, z_nodes)
    minus_y = _evaluate_at(discretization, coefficients, y_nodes - h_y, z_nodes)
    plus_z = _evaluate_at(discretization, coefficients, y_nodes, z_nodes + h_z)
    minus_z = _evaluate_at(discretization, coefficients, y_nodes, z_nodes - h_z)
    finite_y = (plus_y - minus_y) / (2.0 * h_y)
    finite_z = (plus_z - minus_z) / (2.0 * h_z)
    finite_yy = (plus_y - 2.0 * values + minus_y) / h_y**2
    finite_zz = (plus_z - 2.0 * values + minus_z) / h_z**2

    assert np.isclose(diagnostic.streak_abs_max_collocation, np.max(abs(values)))
    assert np.isclose(
        diagnostic.streak_y_abs_max_collocation,
        np.max(abs(finite_y)),
        rtol=2e-7,
    )
    assert np.isclose(
        diagnostic.streak_z_abs_max_collocation,
        np.max(abs(finite_z)),
        rtol=2e-8,
    )
    assert np.isclose(
        diagnostic.streak_yy_abs_max_collocation,
        np.max(abs(finite_yy)),
        rtol=2e-6,
    )
    assert np.isclose(
        diagnostic.streak_zz_abs_max_collocation,
        np.max(abs(finite_zz)),
        rtol=2e-6,
    )
    assert np.isclose(
        diagnostic.inflection_strength_y_collocation,
        _slice_strength(finite_yy, axis=0),
        rtol=2e-6,
    )
    assert np.isclose(
        diagnostic.inflection_strength_z_collocation,
        _slice_strength(finite_zz, axis=1),
        rtol=2e-6,
    )


def test_highest_hermite_mode_retains_derivative_overflow() -> None:
    discretization = HermiteFourierDiscretization(4, 0, scale=0.9)
    coefficients = np.zeros((4, 1), dtype=complex)
    coefficients[-1, 0] = 1.0
    quadrature_order = 20
    diagnostic = compute_streak_geometry(
        coefficients,
        discretization,
        quadrature_order=quadrature_order,
        z_points=1,
    )

    common = HermiteFourierDiscretization(
        6,
        0,
        scale=discretization.scale,
        quadrature_order=quadrature_order,
        z_points=1,
    )
    basis = common.collocation()[2]
    exact_first = np.zeros((6, 1), dtype=complex)
    exact_first[:5] = discretization.first_derivative_matrix(5) @ coefficients
    exact_second = discretization.second_derivative_matrix(6) @ coefficients
    truncated_first = np.zeros((6, 1), dtype=complex)
    truncated_first[:4] = discretization.first_derivative_matrix() @ coefficients
    truncated_second = np.zeros((6, 1), dtype=complex)
    truncated_second[:4] = discretization.second_derivative_matrix() @ coefficients
    exact_first_max = float(np.max(abs(basis @ exact_first)))
    exact_second_max = float(np.max(abs(basis @ exact_second)))
    truncated_first_max = float(np.max(abs(basis @ truncated_first)))
    truncated_second_max = float(np.max(abs(basis @ truncated_second)))

    assert np.isclose(
        diagnostic.streak_y_abs_max_collocation, exact_first_max, atol=1e-14
    )
    assert np.isclose(
        diagnostic.streak_yy_abs_max_collocation, exact_second_max, atol=1e-14
    )
    assert not np.isclose(exact_first_max, truncated_first_max, rtol=0.05)
    assert not np.isclose(exact_second_max, truncated_second_max, rtol=0.05)


def test_axis_inflection_proxy_requires_both_curvature_signs_in_one_slice() -> None:
    discretization = HermiteFourierDiscretization(4, 1)
    coefficients = np.zeros((4, 3), dtype=complex)
    coefficients[0, 0] = 0.5
    coefficients[0, 2] = 0.5

    diagnostic = compute_streak_geometry(
        coefficients,
        discretization,
        quadrature_order=20,
        z_points=20,
    )

    assert diagnostic.inflection_strength_y_collocation > 0.0
    assert diagnostic.inflection_strength_z_collocation > 0.0
    assert diagnostic.inflection_strength_axis_collocation == max(
        diagnostic.inflection_strength_y_collocation,
        diagnostic.inflection_strength_z_collocation,
    )

    one_sided = np.array([[0.0, 1.0], [0.0, 2.0]])
    assert _slice_strength(one_sided, axis=0) == 0.0


def test_geometry_contract_is_frozen_versioned_and_validated() -> None:
    discretization = HermiteFourierDiscretization(4, 1)
    coefficients = np.zeros((4, 3), dtype=complex)
    coefficients[0, 1] = 1.0 + 1e-13j
    diagnostic = compute_streak_geometry(
        coefficients,
        discretization,
        quadrature_order=20,
        z_points=9,
    )

    assert diagnostic.definition_version == STREAK_GEOMETRY_DEFINITION_VERSION
    assert diagnostic.reality_defect_collocation > 0.0
    assert all(
        field.name == "definition_version" or field.name.endswith("_collocation")
        for field in fields(diagnostic)
    )
    with pytest.raises(FrozenInstanceError):
        diagnostic.z_points_collocation = 17  # type: ignore[misc]

    with pytest.raises(ValueError, match="shape"):
        compute_streak_geometry(
            coefficients[:-1],
            discretization,
            quadrature_order=20,
            z_points=9,
        )
    nonfinite = coefficients.copy()
    nonfinite[0, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        compute_streak_geometry(
            nonfinite,
            discretization,
            quadrature_order=20,
            z_points=9,
        )
    nonreal = np.zeros_like(coefficients)
    nonreal[0, 2] = 1.0
    with pytest.raises(ValueError, match="real field"):
        compute_streak_geometry(
            nonreal,
            discretization,
            quadrature_order=20,
            z_points=9,
        )
    with pytest.raises(ValueError, match="quadrature_order"):
        compute_streak_geometry(
            coefficients,
            discretization,
            quadrature_order=11,
            z_points=9,
        )
    with pytest.raises(ValueError, match="z_points"):
        compute_streak_geometry(
            coefficients,
            discretization,
            quadrature_order=20,
            z_points=4,
        )
    with pytest.raises(ValueError, match="integer"):
        compute_streak_geometry(
            coefficients,
            discretization,
            quadrature_order=20.0,  # type: ignore[arg-type]
            z_points=9,
        )
    with pytest.raises(ValueError, match="reality_tolerance"):
        compute_streak_geometry(
            coefficients,
            discretization,
            quadrature_order=20,
            z_points=9,
            reality_tolerance=-1.0,
        )
