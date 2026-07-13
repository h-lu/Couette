"""Conforming Hermite--Fourier solenoidal spaces."""

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import block_diag, null_space

from couette.numerics.hermite import ComplexArray, HermiteFourierDiscretization


@dataclass
class HermiteFourierSolenoidalSpace:
    """L2-orthogonal discrete divergence-free space at one streamwise mode."""

    discretization: HermiteFourierDiscretization
    streamwise_wavenumber: float
    _block_bases: list[ComplexArray] = field(init=False, repr=False)
    _basis: ComplexArray | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if not np.isfinite(self.streamwise_wavenumber):
            raise ValueError("streamwise_wavenumber must be finite")
        self._block_bases = [
            np.asarray(null_space(self.divergence_matrix(float(beta))), dtype=complex)
            for beta in self.discretization.z_wavenumbers
        ]

    @property
    def full_dimension(self) -> int:
        return (
            3
            * self.discretization.hermite_modes
            * self.discretization.mode_count
        )

    @property
    def reduced_dimension(self) -> int:
        return sum(block.shape[1] for block in self._block_bases)

    def block_basis(self, mode_index: int) -> ComplexArray:
        """Return a copy of one Fourier block's orthonormal null basis."""
        if (
            isinstance(mode_index, bool)
            or not isinstance(mode_index, (int, np.integer))
            or not 0 <= int(mode_index) < len(self._block_bases)
        ):
            raise ValueError("mode_index lies outside the retained Fourier blocks")
        return np.asarray(self._block_bases[int(mode_index)].copy(), dtype=complex)

    def divergence_matrix(self, spanwise_wavenumber: float) -> ComplexArray:
        """Return the rectangular N-to-N+1 divergence block."""
        count = self.discretization.hermite_modes
        embedding = np.zeros((count + 1, count), dtype=complex)
        embedding[:count] = np.eye(count, dtype=complex)
        derivative = self.discretization.first_derivative_matrix(count + 1)
        return np.hstack(
            [
                1j * self.streamwise_wavenumber * embedding,
                derivative.astype(complex),
                1j * spanwise_wavenumber * embedding,
            ]
        )

    def divergence(self, coefficients: ComplexArray) -> ComplexArray:
        """Evaluate the exact retained-plus-overflow divergence."""
        expected = (
            self.discretization.mode_count,
            3,
            self.discretization.hermite_modes,
        )
        if coefficients.shape != expected:
            raise ValueError(f"coefficients must have shape {expected}")
        result = np.empty(
            (
                self.discretization.mode_count,
                self.discretization.hermite_modes + 1,
            ),
            dtype=complex,
        )
        for index, beta in enumerate(self.discretization.z_wavenumbers):
            result[index] = (
                self.divergence_matrix(float(beta)) @ coefficients[index].ravel()
            )
        return result

    def project(self, coefficients: ComplexArray) -> ComplexArray:
        """Apply the L2-orthogonal Leray projector blockwise."""
        expected = (
            self.discretization.mode_count,
            3,
            self.discretization.hermite_modes,
        )
        if coefficients.shape != expected:
            raise ValueError(f"coefficients must have shape {expected}")
        projected = np.empty(expected, dtype=complex)
        for index, basis in enumerate(self._block_bases):
            vector = coefficients[index].ravel()
            projected[index] = (basis @ (basis.conj().T @ vector)).reshape(
                3, self.discretization.hermite_modes
            )
        return projected

    def null_basis(self) -> ComplexArray:
        """Return a block-diagonal orthonormal basis."""
        if self._basis is None:
            self._basis = np.asarray(block_diag(*self._block_bases), dtype=complex)
        return self._basis

    def to_full(self, reduced: ComplexArray) -> ComplexArray:
        """Lift reduced coordinates to a full coefficient tensor."""
        if reduced.shape != (self.reduced_dimension,):
            raise ValueError(
                f"reduced coefficients must have shape {(self.reduced_dimension,)}"
            )
        full = np.empty(
            (
                self.discretization.mode_count,
                3,
                self.discretization.hermite_modes,
            ),
            dtype=complex,
        )
        offset = 0
        for index, basis in enumerate(self._block_bases):
            width = basis.shape[1]
            full[index] = (basis @ reduced[offset : offset + width]).reshape(
                3, self.discretization.hermite_modes
            )
            offset += width
        return full

    def to_reduced(
        self, coefficients: ComplexArray, *, project: bool = False
    ) -> ComplexArray:
        """Return reduced coordinates, optionally projecting first."""
        full = self.project(coefficients) if project else coefficients
        expected = (
            self.discretization.mode_count,
            3,
            self.discretization.hermite_modes,
        )
        if full.shape != expected:
            raise ValueError(f"coefficients must have shape {expected}")
        blocks = [
            basis.conj().T @ full[index].ravel()
            for index, basis in enumerate(self._block_bases)
        ]
        return np.asarray(np.concatenate(blocks), dtype=complex)
