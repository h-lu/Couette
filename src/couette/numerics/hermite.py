"""Hermite--Fourier utilities for the unbounded wall-normal direction."""

from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.typing import NDArray

ComplexArray = NDArray[np.complex128]
FloatArray = NDArray[np.float64]


def _basis_values(count: int, scale: float, y_nodes: FloatArray) -> FloatArray:
    scaled_nodes = np.asarray(y_nodes, dtype=float) / scale
    basis = np.empty((scaled_nodes.size, count), dtype=float)
    basis[:, 0] = (
        np.pi ** (-0.25) * np.exp(-0.5 * scaled_nodes**2) / np.sqrt(scale)
    )
    if count > 1:
        basis[:, 1] = np.sqrt(2.0) * scaled_nodes * basis[:, 0]
    for n in range(1, count - 1):
        basis[:, n + 1] = (
            np.sqrt(2.0 / (n + 1)) * scaled_nodes * basis[:, n]
            - np.sqrt(n / (n + 1)) * basis[:, n - 1]
        )
    return basis


@cache
def _ordinary_collocation(
    count: int, modes: int, scale: float, quadrature_order: int, z_points: int
) -> tuple[FloatArray, FloatArray, FloatArray, ComplexArray]:
    scaled_nodes, gaussian_weights = hermgauss(quadrature_order)
    y_nodes = scale * scaled_nodes
    integration_weights = scale * gaussian_weights * np.exp(scaled_nodes**2)
    basis = _basis_values(count, scale, y_nodes)
    z_nodes = np.arange(z_points, dtype=float) / z_points
    mode_numbers = np.arange(-modes, modes + 1, dtype=float)
    fourier = np.exp(2j * np.pi * np.outer(mode_numbers, z_nodes))
    return y_nodes, integration_weights, basis, fourier


@cache
def _product_collocation(
    count: int, modes: int, scale: float, quadrature_order: int, z_points: int
) -> tuple[FloatArray, FloatArray, ComplexArray]:
    nodes, gaussian_weights = hermgauss(quadrature_order)
    transformed = np.sqrt(2.0 / 3.0) * nodes
    y_nodes = scale * transformed
    basis = _basis_values(count, scale, y_nodes)
    ordinary_weights = (
        scale
        * np.sqrt(2.0 / 3.0)
        * gaussian_weights
        * np.exp(nodes**2)
    )
    z_nodes = np.arange(z_points, dtype=float) / z_points
    mode_numbers = np.arange(-modes, modes + 1, dtype=float)
    fourier = np.exp(2j * np.pi * np.outer(mode_numbers, z_nodes))
    return ordinary_weights, basis, fourier


@dataclass(frozen=True)
class HermiteFourierDiscretization:
    """Tensor-product Hermite(y)--Fourier(z) Galerkin discretization."""

    hermite_modes: int
    fourier_modes: int
    scale: float = 1.0
    quadrature_order: int | None = None
    z_points: int | None = None

    def __post_init__(self) -> None:
        if self.hermite_modes < 2:
            raise ValueError("hermite_modes must be at least two")
        if self.fourier_modes < 0:
            raise ValueError("fourier_modes must be nonnegative")
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("scale must be finite and positive")
        if self.quadrature_order is not None and (
            self.quadrature_order < 2 * self.hermite_modes
        ):
            raise ValueError("quadrature_order must be at least 2 * hermite_modes")
        minimum_z_points = 4 * self.fourier_modes + 1
        if self.z_points is not None and self.z_points < minimum_z_points:
            raise ValueError(
                f"z_points must be at least {minimum_z_points} for dealiasing"
            )

    @property
    def z_mode_numbers(self) -> NDArray[np.int64]:
        """Return retained integer Fourier modes in ascending order."""
        limit = self.fourier_modes
        return np.arange(-limit, limit + 1, dtype=np.int64)

    @property
    def z_wavenumbers(self) -> FloatArray:
        """Return physical Fourier wavenumbers for the unit z torus."""
        return 2.0 * np.pi * self.z_mode_numbers.astype(float)

    @property
    def mode_count(self) -> int:
        return 2 * self.fourier_modes + 1

    @property
    def resolved_quadrature_order(self) -> int:
        return self.quadrature_order or max(2 * self.hermite_modes + 4, 24)

    @property
    def resolved_z_points(self) -> int:
        return self.z_points or max(6 * self.fourier_modes + 1, 17)

    def operators(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return multiplication by y and projected first/second derivatives."""
        count = self.hermite_modes
        scale = self.scale
        y = np.zeros((count, count), dtype=float)
        derivative = self.first_derivative_matrix()
        second = self.second_derivative_matrix()
        for n in range(count):
            if n >= 1:
                coefficient = np.sqrt(n / 2.0)
                y[n - 1, n] = scale * coefficient
            if n + 1 < count:
                coefficient = np.sqrt((n + 1) / 2.0)
                y[n + 1, n] = scale * coefficient
        return y, derivative, second

    def first_derivative_matrix(self, target_modes: int | None = None) -> FloatArray:
        """Map retained Hermite coefficients to first-derivative coefficients."""
        source_modes = self.hermite_modes
        target = source_modes if target_modes is None else int(target_modes)
        if target < source_modes:
            raise ValueError("target_modes must retain all source Hermite modes")
        derivative = np.zeros((target, source_modes), dtype=float)
        for n in range(source_modes):
            if n >= 1:
                derivative[n - 1, n] = np.sqrt(n / 2.0) / self.scale
            if n + 1 < target:
                derivative[n + 1, n] = -np.sqrt((n + 1) / 2.0) / self.scale
        return derivative

    def second_derivative_matrix(self, target_modes: int | None = None) -> FloatArray:
        """Map retained Hermite coefficients to second-derivative coefficients.

        ``target_modes=hermite_modes + 2`` retains the two exact overflow modes
        needed to evaluate the Bessel-potential ``H^2`` norm without silently
        truncating the second derivative.
        """
        source_modes = self.hermite_modes
        target = source_modes if target_modes is None else int(target_modes)
        if target < source_modes:
            raise ValueError("target_modes must retain all source Hermite modes")
        second = np.zeros((target, source_modes), dtype=float)
        scale_squared = self.scale**2
        for n in range(source_modes):
            second[n, n] = -(2 * n + 1) / (2.0 * scale_squared)
            if n >= 2:
                second[n - 2, n] = np.sqrt(n * (n - 1)) / (
                    2.0 * scale_squared
                )
            if n + 2 < target:
                second[n + 2, n] = np.sqrt((n + 1) * (n + 2)) / (
                    2.0 * scale_squared
                )
        return second

    def scalar_h2_factors(self, streamwise_wavenumber: float) -> list[FloatArray]:
        r"""Return exact coefficient maps for ``(I-Delta)`` at each z mode."""
        if not np.isfinite(streamwise_wavenumber):
            raise ValueError("streamwise_wavenumber must be finite")
        count = self.hermite_modes
        target = count + 2
        embedding = np.zeros((target, count), dtype=float)
        embedding[:count] = np.eye(count)
        second = self.second_derivative_matrix(target)
        factors: list[FloatArray] = []
        for wavenumber in self.z_wavenumbers:
            bessel = (
                (1.0 + streamwise_wavenumber**2 + float(wavenumber) ** 2)
                * embedding
                - second
            )
            factors.append(np.asarray(bessel, dtype=float))
        return factors

    def scalar_h2_gram(self, streamwise_wavenumber: float) -> list[FloatArray]:
        r"""Return exact ``||(I-Delta)f||_2^2`` Gramians for each z mode."""
        return [
            np.asarray(factor.T @ factor, dtype=float)
            for factor in self.scalar_h2_factors(streamwise_wavenumber)
        ]

    def basis_values(self, y_nodes: FloatArray) -> FloatArray:
        """Evaluate the scaled orthonormal Hermite basis at arbitrary y nodes."""
        return _basis_values(self.hermite_modes, self.scale, y_nodes)

    def collocation(self) -> tuple[FloatArray, FloatArray, FloatArray, ComplexArray]:
        """Return nodes, integration weights, and basis values."""
        return _ordinary_collocation(
            self.hermite_modes,
            self.fourier_modes,
            self.scale,
            self.resolved_quadrature_order,
            self.resolved_z_points,
        )

    def evaluate(self, coefficients: ComplexArray) -> ComplexArray:
        """Evaluate coefficients shaped ``(hermite_modes, mode_count)``."""
        expected = (self.hermite_modes, self.mode_count)
        if coefficients.shape != expected:
            raise ValueError(f"coefficients must have shape {expected}")
        _, _, basis, fourier = self.collocation()
        return basis @ coefficients @ fourier

    def project(self, values: ComplexArray) -> ComplexArray:
        """Project collocation values to Hermite--Fourier coefficients."""
        _, weights, basis, fourier = self.collocation()
        expected = (self.resolved_quadrature_order, self.resolved_z_points)
        if values.shape != expected:
            raise ValueError(f"values must have shape {expected}")
        fourier_coefficients = values @ fourier.conj().T / self.resolved_z_points
        return basis.T @ (weights[:, None] * fourier_coefficients)

    def multiply(self, left: ComplexArray, right: ComplexArray) -> ComplexArray:
        """Project a product using quadrature exact for retained Hermite triples."""
        expected = (self.hermite_modes, self.mode_count)
        if left.shape != expected or right.shape != expected:
            raise ValueError(f"product coefficients must have shape {expected}")
        ordinary_weights, basis, fourier = _product_collocation(
            self.hermite_modes,
            self.fourier_modes,
            self.scale,
            self.resolved_quadrature_order,
            self.resolved_z_points,
        )
        product_values = (basis @ left @ fourier) * (basis @ right @ fourier)
        fourier_coefficients = (
            product_values @ fourier.conj().T / self.resolved_z_points
        )
        return basis.T @ (ordinary_weights[:, None] * fourier_coefficients)


def tail_fraction(coefficients: ComplexArray, hermite_tail: int = 2) -> float:
    """Return the empirical fraction of coefficient energy on truncation boundaries."""
    total = float(np.vdot(coefficients, coefficients).real)
    if total == 0:
        return 0.0
    mask = np.zeros(coefficients.shape, dtype=bool)
    mask[-min(hermite_tail, coefficients.shape[0]) :, :] = True
    if coefficients.shape[1] > 1:
        mask[:, 0] = True
        mask[:, -1] = True
    boundary = float(np.vdot(coefficients[mask], coefficients[mask]).real)
    return boundary / total
