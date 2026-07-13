"""Collocation diagnostics for the geometry of a frozen streak profile."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from couette.numerics.hermite import (
    ComplexArray,
    HermiteFourierDiscretization,
)

STREAK_GEOMETRY_DEFINITION_VERSION = "streak_geometry_collocation_v1"


@dataclass(frozen=True)
class StreakGeometryCollocation:
    r"""Discrete geometric diagnostics evaluated on one common grid.

    For a real curvature field ``K``, the same-axis slice strength is

    ``sqrt([max K]_+ [-min K]_+)``.

    The wall-normal diagnostic takes the maxima and minima along ``y`` at
    each fixed ``z`` before maximizing over the ``z`` slices.  The spanwise
    diagnostic analogously works along ``z`` at fixed ``y``.  Thus a large
    one-sided curvature alone is not labelled as an axis inflection.
    """

    definition_version: str
    quadrature_order_collocation: int
    z_points_collocation: int
    reality_defect_collocation: float
    streak_abs_max_collocation: float
    streak_y_abs_max_collocation: float
    streak_z_abs_max_collocation: float
    streak_yy_abs_max_collocation: float
    streak_zz_abs_max_collocation: float
    inflection_strength_y_collocation: float
    inflection_strength_z_collocation: float
    inflection_strength_axis_collocation: float


def _validated_grid_integer(name: str, value: int, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    validated = int(value)
    if validated < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return validated


def _relative_reality_defect(values: ComplexArray) -> float:
    scale = float(np.max(np.abs(values), initial=0.0))
    imaginary = float(np.max(np.abs(values.imag), initial=0.0))
    if scale == 0.0:
        return 0.0
    return imaginary / scale


def _same_axis_inflection_strength(
    curvature: np.ndarray, *, variation_axis: int
) -> float:
    maxima = np.max(curvature, axis=variation_axis)
    minima = np.min(curvature, axis=variation_axis)
    slice_strengths = np.sqrt(np.maximum(maxima, 0.0) * np.maximum(-minima, 0.0))
    return float(np.max(slice_strengths, initial=0.0))


def compute_streak_geometry(
    streak: ComplexArray,
    discretization: HermiteFourierDiscretization,
    *,
    quadrature_order: int,
    z_points: int,
    reality_tolerance: float = 1e-10,
) -> StreakGeometryCollocation:
    r"""Compute frozen-streak geometry on an explicitly supplied grid.

    ``streak`` uses shape ``(hermite_modes, mode_count)`` with Fourier modes
    ordered from ``-fourier_modes`` through ``+fourier_modes``.  The first
    wall-normal derivative retains the exact ``N + 1`` Hermite overflow mode,
    and the second derivative retains the exact ``N + 2`` modes.  The streak
    and every derivative are then evaluated using the same ``N + 2`` basis,
    Hermite nodes, and Fourier nodes.

    Profiles whose conjugate symmetry exceeds ``reality_tolerance`` are
    rejected.  A smaller defect is recorded and explicitly removed by the
    orthogonal conjugate-symmetry projection before differentiation.  Any
    remaining collocation roundoff is checked before converting the fields
    to real arrays.
    """
    if not isinstance(discretization, HermiteFourierDiscretization):
        raise TypeError("discretization must be HermiteFourierDiscretization")
    coefficients = np.asarray(streak, dtype=np.complex128)
    expected = (discretization.hermite_modes, discretization.mode_count)
    if coefficients.shape != expected:
        raise ValueError(f"streak must have shape {expected}")
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("streak coefficients must be finite")
    if not np.isfinite(reality_tolerance) or reality_tolerance < 0.0:
        raise ValueError("reality_tolerance must be finite and nonnegative")

    source_modes = discretization.hermite_modes
    target_modes = source_modes + 2
    quadrature = _validated_grid_integer(
        "quadrature_order", quadrature_order, 2 * target_modes
    )
    spanwise_points = _validated_grid_integer(
        "z_points", z_points, 4 * discretization.fourier_modes + 1
    )

    coefficient_norm = float(np.linalg.norm(coefficients))
    coefficient_reality_defect = (
        0.0
        if coefficient_norm == 0.0
        else float(
            np.linalg.norm(coefficients - coefficients[:, ::-1].conj())
            / coefficient_norm
        )
    )
    if coefficient_reality_defect > reality_tolerance:
        raise ValueError(
            "streak coefficients do not represent a real field: "
            f"relative defect {coefficient_reality_defect:.3e} exceeds "
            f"tolerance {reality_tolerance:.3e}"
        )
    real_coefficients = 0.5 * (coefficients + coefficients[:, ::-1].conj())

    diagnostic_discretization = HermiteFourierDiscretization(
        hermite_modes=target_modes,
        fourier_modes=discretization.fourier_modes,
        scale=discretization.scale,
        quadrature_order=quadrature,
        z_points=spanwise_points,
    )
    _y_nodes, _weights, basis, fourier = diagnostic_discretization.collocation()

    embedded = np.zeros((target_modes, discretization.mode_count), dtype=complex)
    embedded[:source_modes] = real_coefficients

    first = np.zeros_like(embedded)
    first[: source_modes + 1] = (
        discretization.first_derivative_matrix(source_modes + 1) @ real_coefficients
    )
    second = discretization.second_derivative_matrix(target_modes) @ real_coefficients

    z_wavenumbers = discretization.z_wavenumbers
    spanwise_first = np.zeros_like(embedded)
    spanwise_second = np.zeros_like(embedded)
    spanwise_first[:source_modes] = real_coefficients * (1j * z_wavenumbers)[None, :]
    spanwise_second[:source_modes] = real_coefficients * (-(z_wavenumbers**2))[None, :]

    coefficient_fields = (
        embedded,
        first,
        spanwise_first,
        second,
        spanwise_second,
    )
    complex_fields = tuple(basis @ field @ fourier for field in coefficient_fields)
    collocation_reality_defect = max(
        _relative_reality_defect(field) for field in complex_fields
    )
    reality_defect = max(coefficient_reality_defect, collocation_reality_defect)
    if reality_defect > reality_tolerance:
        raise ValueError(
            "streak or derivative is not real on the diagnostic grid: "
            f"relative defect {reality_defect:.3e} exceeds tolerance "
            f"{reality_tolerance:.3e}"
        )

    physical_fields = tuple(
        np.asarray(field.real, dtype=float) for field in complex_fields
    )
    streak_values, streak_y, streak_z, streak_yy, streak_zz = physical_fields
    inflection_y = _same_axis_inflection_strength(streak_yy, variation_axis=0)
    inflection_z = _same_axis_inflection_strength(streak_zz, variation_axis=1)

    return StreakGeometryCollocation(
        definition_version=STREAK_GEOMETRY_DEFINITION_VERSION,
        quadrature_order_collocation=quadrature,
        z_points_collocation=spanwise_points,
        reality_defect_collocation=reality_defect,
        streak_abs_max_collocation=float(np.max(np.abs(streak_values))),
        streak_y_abs_max_collocation=float(np.max(np.abs(streak_y))),
        streak_z_abs_max_collocation=float(np.max(np.abs(streak_z))),
        streak_yy_abs_max_collocation=float(np.max(np.abs(streak_yy))),
        streak_zz_abs_max_collocation=float(np.max(np.abs(streak_zz))),
        inflection_strength_y_collocation=inflection_y,
        inflection_strength_z_collocation=inflection_z,
        inflection_strength_axis_collocation=max(inflection_y, inflection_z),
    )


__all__ = [
    "STREAK_GEOMETRY_DEFINITION_VERSION",
    "StreakGeometryCollocation",
    "compute_streak_geometry",
]
