"""Frozen three-dimensional wave operator about a reachable streak snapshot."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag, eig, null_space

from couette.numerics.hermite import ComplexArray, HermiteFourierDiscretization


@dataclass(frozen=True)
class FrozenStreakParameters:
    """Physical parameters for one nonzero streamwise Fourier mode."""

    nu: float
    streamwise_mode: int

    def __post_init__(self) -> None:
        if not np.isfinite(self.nu) or self.nu <= 0:
            raise ValueError("nu must be finite and positive")
        if self.streamwise_mode == 0:
            raise ValueError("streamwise_mode must be nonzero")


@dataclass(frozen=True)
class SpectrumCandidate:
    """Leading finite-dimensional candidate and its discrete diagnostics."""

    eigenvalue: complex
    right_vector: ComplexArray
    left_vector: ComplexArray
    all_eigenvalues: ComplexArray
    condition_number: float
    discrete_residual: float
    divergence_defect: float
    nearest_gap: float


class FrozenStreakOperator:
    r"""Galerkin operator P_k F about ``(y + S(y,z)) e_1``.

    ``Fq = nu Delta_k q - i alpha (y+S)q
            - ((1+S_y)q_2 + S_z q_3)e_1``.
    """

    def __init__(
        self,
        parameters: FrozenStreakParameters,
        discretization: HermiteFourierDiscretization,
        streak: ComplexArray,
    ) -> None:
        expected = (discretization.hermite_modes, discretization.mode_count)
        if streak.shape != expected:
            raise ValueError(f"streak must have shape {expected}")
        self.parameters = parameters
        self.discretization = discretization
        self.streak = np.asarray(streak, dtype=complex)
        self.y, self.derivative, self.second = discretization.operators()
        self.alpha = 2.0 * np.pi * parameters.streamwise_mode
        self.wavenumbers = discretization.z_wavenumbers
        self.streak_y = self.derivative @ self.streak
        self.streak_z = self.streak * (1j * self.wavenumbers[None, :])
        self.extended_derivative = discretization.first_derivative_matrix(
            discretization.hermite_modes + 1
        )
        self._projectors = self._build_projectors()
        self._null_basis: ComplexArray | None = None
        self._matrix: ComplexArray | None = None
        self._reduced_matrix: ComplexArray | None = None
        self._h2_factor: ComplexArray | None = None
        self._reduced_h2_factor: ComplexArray | None = None
        self._h2_gram: ComplexArray | None = None
        self._reduced_h2_gram: ComplexArray | None = None

    @property
    def full_dimension(self) -> int:
        return 3 * self.discretization.hermite_modes * self.discretization.mode_count

    @property
    def reduced_dimension(self) -> int:
        return (
            (2 * self.discretization.hermite_modes - 1)
            * self.discretization.mode_count
        )

    def _divergence_matrix(self, wavenumber: float) -> ComplexArray:
        count = self.discretization.hermite_modes
        embedding = np.zeros((count + 1, count), dtype=complex)
        embedding[:count] = np.eye(count, dtype=complex)
        return np.hstack(
            [
                1j * self.alpha * embedding,
                self.extended_derivative.astype(complex),
                1j * wavenumber * embedding,
            ]
        )

    def _build_projectors(self) -> list[ComplexArray]:
        projectors: list[ComplexArray] = []
        identity = np.eye(3 * self.discretization.hermite_modes, dtype=complex)
        for wavenumber in self.wavenumbers:
            divergence = self._divergence_matrix(float(wavenumber))
            gram = divergence @ divergence.conj().T
            projectors.append(
                identity
                - divergence.conj().T @ np.linalg.solve(gram, divergence)
            )
        return projectors

    def divergence(self, coefficients: ComplexArray) -> ComplexArray:
        """Return divergence for coefficients shaped ``(z, component, y)``."""
        expected = (
            self.discretization.mode_count,
            3,
            self.discretization.hermite_modes,
        )
        if coefficients.shape != expected:
            raise ValueError(f"coefficients must have shape {expected}")
        result = np.zeros(
            (
                self.discretization.mode_count,
                self.discretization.hermite_modes + 1,
            ),
            dtype=complex,
        )
        count = self.discretization.hermite_modes
        for index, wavenumber in enumerate(self.wavenumbers):
            result[index, :count] = (
                1j * self.alpha * coefficients[index, 0]
                + 1j * wavenumber * coefficients[index, 2]
            )
            result[index] += self.extended_derivative @ coefficients[index, 1]
        return result

    def project(self, coefficients: ComplexArray) -> ComplexArray:
        """Apply the discrete Leray projection to every z mode."""
        projected = np.empty_like(coefficients)
        for index, projector in enumerate(self._projectors):
            projected[index] = (projector @ coefficients[index].ravel()).reshape(
                3, self.discretization.hermite_modes
            )
        return projected

    def _multiply_gradient(
        self, profile_gradient: ComplexArray, coefficients: ComplexArray
    ) -> ComplexArray:
        product = self.discretization.multiply(profile_gradient, coefficients.T)
        return product.T

    def apply(self, coefficients: ComplexArray) -> ComplexArray:
        """Apply the projected frozen operator to a coefficient tensor."""
        expected = (
            self.discretization.mode_count,
            3,
            self.discretization.hermite_modes,
        )
        if coefficients.shape != expected:
            raise ValueError(f"coefficients must have shape {expected}")
        unprojected = np.empty_like(coefficients)
        for component in range(3):
            matrix = coefficients[:, component, :].T
            laplacian = (
                self.second @ matrix
                - matrix * self.wavenumbers[None, :] ** 2
                - self.alpha**2 * matrix
            )
            base_advection = self.y @ matrix + self.discretization.multiply(
                self.streak, matrix
            )
            unprojected[:, component, :] = (
                self.parameters.nu * laplacian - 1j * self.alpha * base_advection
            ).T

        shear_coupling = (
            coefficients[:, 1, :]
            + self._multiply_gradient(self.streak_y, coefficients[:, 1, :])
            + self._multiply_gradient(self.streak_z, coefficients[:, 2, :])
        )
        unprojected[:, 0, :] -= shear_coupling
        return self.project(unprojected)

    def null_basis(self) -> ComplexArray:
        """Return an orthonormal basis for the discrete solenoidal space."""
        if self._null_basis is None:
            blocks = [
                null_space(self._divergence_matrix(float(wavenumber)))
                for wavenumber in self.wavenumbers
            ]
            self._null_basis = np.asarray(block_diag(*blocks), dtype=complex)
        return self._null_basis

    def matrix(self) -> ComplexArray:
        """Materialize the full projected matrix for auditable small scans."""
        if self._matrix is None:
            matrix = np.empty(
                (self.full_dimension, self.full_dimension), dtype=complex
            )
            tensor_shape = (
                self.discretization.mode_count,
                3,
                self.discretization.hermite_modes,
            )
            for column in range(self.full_dimension):
                vector = np.zeros(self.full_dimension, dtype=complex)
                vector[column] = 1.0
                matrix[:, column] = self.apply(vector.reshape(tensor_shape)).ravel()
            self._matrix = matrix
        return self._matrix

    def reduced_matrix(self) -> ComplexArray:
        """Return the operator in an orthonormal solenoidal coefficient basis."""
        if self._reduced_matrix is None:
            basis = self.null_basis()
            self._reduced_matrix = basis.conj().T @ self.matrix() @ basis
        return self._reduced_matrix

    def h2_factor(self) -> ComplexArray:
        r"""Return the full coefficient map representing ``(I-Delta_k)``."""
        if self._h2_factor is None:
            scalar_factors = self.discretization.scalar_h2_factors(self.alpha)
            blocks = [factor for factor in scalar_factors for _ in range(3)]
            self._h2_factor = np.asarray(block_diag(*blocks), dtype=complex)
        return self._h2_factor

    def reduced_h2_factor(self) -> ComplexArray:
        """Return the exact Bessel ``H^2`` factor on the solenoidal space."""
        if self._reduced_h2_factor is None:
            self._reduced_h2_factor = np.asarray(
                self.h2_factor() @ self.null_basis(), dtype=complex
            )
        return self._reduced_h2_factor

    def h2_gram(self) -> ComplexArray:
        r"""Return the full coefficient Gram for ``||(I-Delta_k)q||_2``."""
        if self._h2_gram is None:
            factor = self.h2_factor()
            self._h2_gram = np.asarray(factor.conj().T @ factor, dtype=complex)
        return self._h2_gram

    def reduced_h2_gram(self) -> ComplexArray:
        """Return the Bessel ``H^2`` Gram on the solenoidal reduced space."""
        if self._reduced_h2_gram is None:
            factor = self.reduced_h2_factor()
            gram = factor.conj().T @ factor
            self._reduced_h2_gram = np.asarray(
                0.5 * (gram + gram.conj().T), dtype=complex
            )
        return self._reduced_h2_gram

    def leading_candidate(self) -> SpectrumCandidate:
        """Return the rightmost eigenpair of the reduced discrete operator."""
        basis = self.null_basis()
        reduced = self.reduced_matrix()
        eigenvalues, left_vectors, right_vectors = eig(
            reduced, left=True, right=True
        )
        index = int(np.argmax(eigenvalues.real))
        eigenvalue = complex(eigenvalues[index])
        right = basis @ right_vectors[:, index]
        left = basis @ left_vectors[:, index]
        right /= np.linalg.norm(right)
        overlap = abs(np.vdot(left, right))
        condition_number = float(
            np.linalg.norm(left) * np.linalg.norm(right) / max(overlap, 1e-300)
        )
        tensor_shape = (
            self.discretization.mode_count,
            3,
            self.discretization.hermite_modes,
        )
        tensor = right.reshape(tensor_shape)
        residual = self.apply(tensor).ravel() - eigenvalue * right
        divergence = self.divergence(tensor)
        other = np.delete(eigenvalues, index)
        nearest_gap = (
            float(np.min(np.abs(other - eigenvalue))) if other.size else np.inf
        )
        return SpectrumCandidate(
            eigenvalue=eigenvalue,
            right_vector=np.asarray(right, dtype=complex),
            left_vector=np.asarray(left, dtype=complex),
            all_eigenvalues=np.asarray(eigenvalues, dtype=complex),
            condition_number=condition_number,
            discrete_residual=float(np.linalg.norm(residual)),
            divergence_defect=float(np.linalg.norm(divergence)),
            nearest_gap=nearest_gap,
        )


class ReachableOrbitWaveOperator(FrozenStreakOperator):
    r"""Wave operator about ``(y+S, nu V, nu W)`` on the reachable orbit."""

    def __init__(
        self,
        parameters: FrozenStreakParameters,
        discretization: HermiteFourierDiscretization,
        streak: ComplexArray,
        roll_y: ComplexArray,
        roll_z: ComplexArray,
    ) -> None:
        super().__init__(parameters, discretization, streak)
        expected = (discretization.hermite_modes, discretization.mode_count)
        if roll_y.shape != expected or roll_z.shape != expected:
            raise ValueError(f"roll components must have shape {expected}")
        self.roll_y = np.asarray(roll_y, dtype=complex)
        self.roll_z = np.asarray(roll_z, dtype=complex)
        self.roll_y_y = self.derivative @ self.roll_y
        self.roll_y_z = self.roll_y * (1j * self.wavenumbers[None, :])
        self.roll_z_y = self.derivative @ self.roll_z
        self.roll_z_z = self.roll_z * (1j * self.wavenumbers[None, :])

    def apply(self, coefficients: ComplexArray) -> ComplexArray:
        """Apply the projected full-orbit wave operator in physical time."""
        base = super().apply(coefficients)
        roll_terms = np.empty_like(coefficients)
        for component in range(3):
            matrix = coefficients[:, component, :].T
            advected = self.discretization.multiply(
                self.roll_y, self.derivative @ matrix
            ) + self.discretization.multiply(
                self.roll_z,
                matrix * (1j * self.wavenumbers[None, :]),
            )
            roll_terms[:, component, :] = (-self.parameters.nu * advected).T
        roll_terms[:, 1, :] -= self.parameters.nu * (
            self._multiply_gradient(self.roll_y_y, coefficients[:, 1, :])
            + self._multiply_gradient(self.roll_y_z, coefficients[:, 2, :])
        )
        roll_terms[:, 2, :] -= self.parameters.nu * (
            self._multiply_gradient(self.roll_z_y, coefficients[:, 1, :])
            + self._multiply_gradient(self.roll_z_z, coefficients[:, 2, :])
        )
        return base + self.project(roll_terms)


def lift_coefficients(
    coefficients: ComplexArray,
    source: HermiteFourierDiscretization,
    target: HermiteFourierDiscretization,
    components: int,
) -> ComplexArray:
    """Zero-pad a tensor from one nested truncation to another."""
    if source.scale != target.scale:
        raise ValueError("coefficient lifting requires identical Hermite scales")
    if target.hermite_modes < source.hermite_modes:
        raise ValueError("target must retain at least as many Hermite modes")
    if target.fourier_modes < source.fourier_modes:
        raise ValueError("target must retain at least as many Fourier modes")
    expected = (source.mode_count, components, source.hermite_modes)
    if coefficients.shape != expected:
        raise ValueError(f"coefficients must have shape {expected}")
    lifted = np.zeros(
        (target.mode_count, components, target.hermite_modes), dtype=complex
    )
    target_index = {
        int(mode): index for index, mode in enumerate(target.z_mode_numbers)
    }
    for source_index, mode in enumerate(source.z_mode_numbers):
        lifted[target_index[int(mode)], :, : source.hermite_modes] = coefficients[
            source_index
        ]
    return lifted


def reproject_coefficients(
    coefficients: ComplexArray,
    source: HermiteFourierDiscretization,
    target: HermiteFourierDiscretization,
    components: int,
) -> ComplexArray:
    """Project a physical tensor between Hermite scales on the same z torus."""
    expected = (source.mode_count, components, source.hermite_modes)
    if coefficients.shape != expected:
        raise ValueError(f"coefficients must have shape {expected}")
    y_nodes, _, _, target_fourier = target.collocation()
    z_nodes = (
        np.arange(target.resolved_z_points, dtype=float) / target.resolved_z_points
    )
    source_basis = source.basis_values(y_nodes)
    source_fourier = np.exp(
        2j * np.pi * np.outer(source.z_mode_numbers.astype(float), z_nodes)
    )
    projected = np.empty(
        (target.mode_count, components, target.hermite_modes), dtype=complex
    )
    for component in range(components):
        source_matrix = coefficients[:, component, :].T
        values = source_basis @ source_matrix @ source_fourier
        target_modes = values @ target_fourier.conj().T / target.resolved_z_points
        _, weights, target_basis, _ = target.collocation()
        projected[:, component, :] = (
            target_basis.T @ (weights[:, None] * target_modes)
        ).T
    return projected


def lifted_tail_fraction(
    residual: ComplexArray,
    source: HermiteFourierDiscretization,
    target: HermiteFourierDiscretization,
) -> float:
    """Return residual energy outside the source truncation after lifting."""
    total = float(np.vdot(residual, residual).real)
    if total == 0:
        return 0.0
    retained = np.zeros(residual.shape, dtype=bool)
    target_index = {
        int(mode): index for index, mode in enumerate(target.z_mode_numbers)
    }
    for mode in source.z_mode_numbers:
        retained[target_index[int(mode)], :, : source.hermite_modes] = True
    outside = residual[~retained]
    return float(np.vdot(outside, outside).real / total)
