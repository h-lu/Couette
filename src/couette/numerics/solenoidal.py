"""Conforming Hermite--Fourier solenoidal spaces."""

from dataclasses import dataclass, field
from functools import cache

import numpy as np
from scipy.linalg import block_diag, null_space

from couette.numerics.hermite import ComplexArray, HermiteFourierDiscretization


def _divergence_matrix(
    discretization: HermiteFourierDiscretization,
    streamwise_wavenumber: float,
    spanwise_wavenumber: float,
) -> ComplexArray:
    count = discretization.hermite_modes
    embedding = np.zeros((count + 1, count), dtype=complex)
    embedding[:count] = np.eye(count, dtype=complex)
    derivative = discretization.first_derivative_matrix(count + 1)
    return np.hstack(
        [
            1j * streamwise_wavenumber * embedding,
            derivative.astype(complex),
            1j * spanwise_wavenumber * embedding,
        ]
    )


@cache
def _cached_block_bases(
    hermite_modes: int,
    fourier_modes: int,
    scale: float,
    streamwise_wavenumber: float,
) -> tuple[ComplexArray, ...]:
    """Return immutable null bases shared by identical solenoidal spaces."""
    discretization = HermiteFourierDiscretization(
        hermite_modes=hermite_modes,
        fourier_modes=fourier_modes,
        scale=scale,
    )
    bases: list[ComplexArray] = []
    for beta in discretization.z_wavenumbers:
        basis = np.asarray(
            null_space(
                _divergence_matrix(
                    discretization,
                    streamwise_wavenumber,
                    float(beta),
                )
            ),
            dtype=complex,
        )
        basis.setflags(write=False)
        bases.append(basis)
    return tuple(bases)


@cache
def _cached_null_basis(
    hermite_modes: int,
    fourier_modes: int,
    scale: float,
    streamwise_wavenumber: float,
) -> ComplexArray:
    """Return the immutable block-diagonal basis for one discrete space."""
    basis = np.asarray(
        block_diag(
            *_cached_block_bases(
                hermite_modes,
                fourier_modes,
                scale,
                streamwise_wavenumber,
            )
        ),
        dtype=complex,
    )
    basis.setflags(write=False)
    return basis


@dataclass
class HermiteFourierSolenoidalSpace:
    """L2-orthogonal discrete divergence-free space at one streamwise mode."""

    discretization: HermiteFourierDiscretization
    streamwise_wavenumber: float
    _block_bases: tuple[ComplexArray, ...] = field(init=False, repr=False)
    _basis: ComplexArray | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if not np.isfinite(self.streamwise_wavenumber):
            raise ValueError("streamwise_wavenumber must be finite")
        self._block_bases = _cached_block_bases(
            self.discretization.hermite_modes,
            self.discretization.fourier_modes,
            float(self.discretization.scale),
            float(self.streamwise_wavenumber),
        )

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
        return _divergence_matrix(
            self.discretization,
            float(self.streamwise_wavenumber),
            spanwise_wavenumber,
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
            self._basis = _cached_null_basis(
                self.discretization.hermite_modes,
                self.discretization.fourier_modes,
                float(self.discretization.scale),
                float(self.streamwise_wavenumber),
            )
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
