"""Sheared-coordinate single-mode RNL model for long Couette mixing times."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import qr, solve_triangular

from couette.models.rnl import (
    RNLNormBreakdown,
    RNLParameters,
    RNLState,
    SingleStreamwiseModeRNL,
)
from couette.numerics.hermite import ComplexArray, HermiteFourierDiscretization


@dataclass(frozen=True)
class ShearedRNLTrajectory:
    """Dense evaluator for one sheared-coordinate RNL trajectory."""

    model: "ShearedSingleStreamwiseModeRNL"
    maximum_time: float
    state_evaluator: Any
    nfev: int

    def evaluate(self, time: float) -> RNLState:
        """Evaluate sheared wave coefficients and the physical mean."""
        if not np.isfinite(time) or time < 0.0 or time > self.maximum_time:
            raise ValueError("time lies outside the integrated trajectory")
        packed = np.asarray(self.state_evaluator(float(time)), dtype=complex)
        state = self.model.unpack_mixed(packed)
        return RNLState(
            mean=state.mean,
            wave=self.model.project_wave(state.wave, float(time)),
        )


class ShearedSingleStreamwiseModeRNL(SingleStreamwiseModeRNL):
    r"""RNL in the modulation ``q=exp(-i alpha t y) a``.

    The mean remains in fixed solenoidal reduced coordinates.  The wave uses
    full coefficients and an affine Leray correction tangent to its moving
    divergence-free subspace.
    """

    constraint_damping = 1.0

    def __init__(
        self,
        parameters: RNLParameters,
        discretization: HermiteFourierDiscretization,
    ) -> None:
        super().__init__(parameters, discretization)
        count = discretization.hermite_modes
        self._embedding_one = np.zeros((count + 1, count), dtype=complex)
        self._embedding_one[:count] = np.eye(count, dtype=complex)
        self._extended_derivative = discretization.first_derivative_matrix(
            count + 1
        ).astype(complex)
        self._embedding_two = np.zeros((count + 2, count), dtype=complex)
        self._embedding_two[:count] = np.eye(count, dtype=complex)
        self._h2_derivative = discretization.first_derivative_matrix(
            count + 2
        ).astype(complex)
        self._h2_second = discretization.second_derivative_matrix(
            count + 2
        ).astype(complex)

    @property
    def mixed_dimension(self) -> int:
        """Return mean-reduced plus wave-full state dimension."""
        return self.mean_space.reduced_dimension + self.wave_space.full_dimension

    def shifted_derivative(
        self, coefficients: ComplexArray, time: float
    ) -> ComplexArray:
        r"""Apply ``D_y-i alpha t`` to scalar ``(y,z)`` coefficients."""
        shift = self.alpha * float(time)
        return np.asarray(
            self.derivative @ coefficients - 1j * shift * coefficients,
            dtype=complex,
        )

    def extended_shifted_derivative(self, time: float) -> ComplexArray:
        r"""Return the rectangular ``D_y-i alpha t`` coefficient map."""
        return np.asarray(
            self._extended_derivative
            - 1j * self.alpha * float(time) * self._embedding_one,
            dtype=complex,
        )

    def wave_divergence_matrix(
        self, spanwise_wavenumber: float, time: float
    ) -> ComplexArray:
        """Return the moving rectangular wave-divergence block."""
        return np.hstack(
            [
                1j * self.alpha * self._embedding_one,
                self.extended_shifted_derivative(time),
                1j * spanwise_wavenumber * self._embedding_one,
            ]
        )

    def wave_constraint_time_derivative(self) -> ComplexArray:
        """Return the time derivative of a wave-divergence block."""
        zeros = np.zeros_like(self._embedding_one)
        return np.hstack(
            [zeros, -1j * self.alpha * self._embedding_one, zeros]
        )

    def wave_divergence(
        self, coefficients: ComplexArray, time: float
    ) -> ComplexArray:
        """Evaluate the moving retained-plus-overflow divergence."""
        self._validate_tensor(coefficients, "wave")
        result = np.empty(
            (
                self.discretization.mode_count,
                self.discretization.hermite_modes + 1,
            ),
            dtype=complex,
        )
        for index, beta in enumerate(self.wavenumbers):
            result[index] = (
                self.wave_divergence_matrix(float(beta), time)
                @ coefficients[index].ravel()
            )
        return result

    def project_wave(
        self, coefficients: ComplexArray, time: float
    ) -> ComplexArray:
        """Orthogonally project onto the instantaneous wave constraint."""
        self._validate_tensor(coefficients, "wave")
        projected = np.empty(self.tensor_shape, dtype=complex)
        for index, beta in enumerate(self.wavenumbers):
            constraint = self.wave_divergence_matrix(float(beta), time)
            orthogonal, _ = qr(
                constraint.conj().T,
                mode="economic",
                check_finite=False,
            )
            vector = coefficients[index].ravel()
            projected[index] = (
                vector - orthogonal @ (orthogonal.conj().T @ vector)
            ).reshape(3, self.discretization.hermite_modes)
        return projected

    def project_state_at(self, state: RNLState, time: float) -> RNLState:
        """Project a physical mean and sheared wave at one time."""
        self._validate_tensor(state.mean, "mean")
        self._validate_tensor(state.wave, "wave")
        mean = self.mean_space.project(self.realify_tensor(state.mean))
        mean = self.realify_tensor(mean)
        return RNLState(mean=mean, wave=self.project_wave(state.wave, time))

    def validate_state_at(
        self, state: RNLState, time: float, tolerance: float = 1e-9
    ) -> None:
        """Validate the fixed mean and moving wave constraints."""
        if not np.isfinite(time) or time < 0.0:
            raise ValueError("time must be finite and nonnegative")
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tolerance must be finite and positive")
        self._validate_tensor(state.mean, "mean")
        self._validate_tensor(state.wave, "wave")
        if not np.all(np.isfinite(state.mean)) or not np.all(np.isfinite(state.wave)):
            raise ValueError("state coefficients must be finite")
        mean_scale = max(float(np.linalg.norm(state.mean)), 1.0)
        wave_scale = max(float(np.linalg.norm(state.wave)), 1.0)
        if (
            np.linalg.norm(self.mean_space.divergence(state.mean))
            > tolerance * mean_scale
        ):
            raise ValueError("mean is not discretely divergence free")
        if np.linalg.norm(self.wave_divergence(state.wave, time)) > (
            tolerance * wave_scale
        ):
            raise ValueError("wave violates the moving divergence constraint")
        if self.real_symmetry_defect(state.mean) > tolerance:
            raise ValueError("mean does not represent a real physical field")

    def shifted_laplacian(
        self, coefficients: ComplexArray, time: float
    ) -> ComplexArray:
        """Apply the energy-dissipative sheared scalar Laplacian."""
        derivative = self.extended_shifted_derivative(time)
        result = np.empty_like(coefficients, dtype=complex)
        for index, beta in enumerate(self.wavenumbers):
            column = coefficients[:, index]
            result[:, index] = (
                -derivative.conj().T @ (derivative @ column)
                - (self.alpha**2 + float(beta) ** 2) * column
            )
        return result

    def split_sheared_cross_transport(
        self,
        velocity_y: ComplexArray,
        velocity_z: ComplexArray,
        advected: ComplexArray,
        time: float,
    ) -> ComplexArray:
        r"""Skew split of ``V(D_y-i alpha t)+W D_z``."""
        product_y = self.discretization.multiply(velocity_y, advected)
        product_z = self.discretization.multiply(velocity_z, advected)
        return np.asarray(
            0.5
            * (
                self.discretization.multiply(
                    velocity_y, self.shifted_derivative(advected, time)
                )
                + self.shifted_derivative(product_y, time)
                + self.discretization.multiply(
                    velocity_z, self.derivative_z(advected)
                )
                + self.derivative_z(product_z)
            ),
            dtype=complex,
        )

    def unconstrained_wave_rhs(
        self, time: float, mean: ComplexArray, wave: ComplexArray
    ) -> ComplexArray:
        """Return the pressure-free sheared wave rate."""
        self._validate_tensor(mean, "mean")
        self._validate_tensor(wave, "wave")
        streak = mean[:, 0, :].T
        velocity_y = mean[:, 1, :].T
        velocity_z = mean[:, 2, :].T
        gradient_coupling = self.mean_gradient_coupling(mean, wave)
        unprojected = np.empty(self.tensor_shape, dtype=complex)
        for component in range(3):
            field = wave[:, component, :].T
            rate = self.parameters.nu * self.shifted_laplacian(field, time)
            rate -= 1j * self.alpha * self.discretization.multiply(streak, field)
            rate -= self.split_sheared_cross_transport(
                velocity_y, velocity_z, field, time
            )
            unprojected[:, component, :] = (
                rate.T - gradient_coupling[:, component, :]
            )
        unprojected[:, 0, :] -= wave[:, 1, :]
        return unprojected

    def affine_wave_rate(
        self,
        time: float,
        wave: ComplexArray,
        unconstrained: ComplexArray,
    ) -> ComplexArray:
        """Add pressure and moving-subspace connection by thin QR."""
        self._validate_tensor(wave, "wave")
        self._validate_tensor(unconstrained, "unconstrained wave rate")
        rate = np.empty(self.tensor_shape, dtype=complex)
        constraint_rate = self.wave_constraint_time_derivative()
        for index, beta in enumerate(self.wavenumbers):
            constraint = self.wave_divergence_matrix(float(beta), time)
            orthogonal, upper = qr(
                constraint.conj().T,
                mode="economic",
                check_finite=False,
            )
            vector = wave[index].ravel()
            forcing = unconstrained[index].ravel()
            constraint_defect = constraint @ vector
            residual = (
                constraint @ forcing
                + constraint_rate @ vector
                + self.constraint_damping * constraint_defect
            )
            coordinate = solve_triangular(
                upper.conj().T,
                residual,
                lower=True,
                check_finite=False,
            )
            correction = orthogonal @ coordinate
            rate[index] = (forcing - correction).reshape(
                3, self.discretization.hermite_modes
            )
        return rate

    def wave_rhs_at(
        self, time: float, mean: ComplexArray, wave: ComplexArray
    ) -> ComplexArray:
        """Return the constraint-tangent sheared wave rate."""
        unconstrained = self.unconstrained_wave_rhs(time, mean, wave)
        return self.affine_wave_rate(time, wave, unconstrained)

    def rhs_at(self, time: float, state: RNLState) -> RNLState:
        """Return the coupled mean/sheared-wave rate."""
        return RNLState(
            mean=self.mean_rhs(state.mean, state.wave),
            wave=self.wave_rhs_at(time, state.mean, state.wave),
        )

    def pack_mixed(self, state: RNLState) -> ComplexArray:
        """Pack the initial fixed-mean/moving-wave representation."""
        self.validate_state_at(state, 0.0)
        return np.concatenate(
            [self.mean_space.to_reduced(state.mean), state.wave.ravel()]
        )

    def unpack_mixed(self, packed: ComplexArray) -> RNLState:
        """Unpack mean-reduced and wave-full coefficients."""
        if packed.shape != (self.mixed_dimension,):
            raise ValueError(f"packed state must have shape {(self.mixed_dimension,)}")
        split = self.mean_space.reduced_dimension
        return RNLState(
            mean=self.mean_space.to_full(packed[:split]),
            wave=packed[split:].reshape(self.tensor_shape),
        )

    def rhs_mixed(self, time: float, packed: ComplexArray) -> ComplexArray:
        """Return the coupled ODE rate in mixed coordinates."""
        state = self.unpack_mixed(packed)
        rate = self.rhs_at(time, state)
        return np.concatenate(
            [self.mean_space.to_reduced(rate.mean), rate.wave.ravel()]
        )

    def physical_h2_breakdown(
        self, state: RNLState, time: float
    ) -> RNLNormBreakdown:
        """Return exact physical H2 norms from sheared wave coefficients."""
        self._validate_tensor(state.mean, "mean")
        self._validate_tensor(state.wave, "wave")
        mean_squared = self._h2_squared(state.mean, self._mean_h2_factors)
        shift = self.alpha * float(time)
        wave_squared = 0.0
        for index, beta in enumerate(self.wavenumbers):
            factor = (
                (
                    1.0
                    + self.alpha**2
                    + float(beta) ** 2
                    + shift**2
                )
                * self._embedding_two
                - self._h2_second
                + 2j * shift * self._h2_derivative
            )
            for component in range(3):
                transformed = factor @ state.wave[index, component]
                wave_squared += float(np.vdot(transformed, transformed).real)
        mean = float(np.sqrt(mean_squared))
        wave = float(np.sqrt(wave_squared))
        return RNLNormBreakdown(mean, wave, float(np.hypot(mean, wave)))

    def wave_h2_overflow_fraction(
        self, wave: ComplexArray, time: float
    ) -> float:
        """Return physical-H2 energy in the two exact overflow rows."""
        self._validate_tensor(wave, "wave")
        shift = self.alpha * float(time)
        total = 0.0
        overflow = 0.0
        for index, beta in enumerate(self.wavenumbers):
            factor = (
                (
                    1.0
                    + self.alpha**2
                    + float(beta) ** 2
                    + shift**2
                )
                * self._embedding_two
                - self._h2_second
                + 2j * shift * self._h2_derivative
            )
            for component in range(3):
                transformed = factor @ wave[index, component]
                total += float(np.vdot(transformed, transformed).real)
                overflow += float(
                    np.vdot(transformed[-2:], transformed[-2:]).real
                )
        return overflow / max(total, 1e-300)

    def wave_dissipation(self, wave: ComplexArray, time: float) -> float:
        """Return positive physical wave dissipation without viscosity."""
        self._validate_tensor(wave, "wave")
        derivative = self.extended_shifted_derivative(time)
        total = 0.0
        for index, beta in enumerate(self.wavenumbers):
            for component in range(3):
                field = wave[index, component]
                total += float(np.linalg.norm(derivative @ field) ** 2)
                total += float(
                    (self.alpha**2 + float(beta) ** 2)
                    * np.linalg.norm(field) ** 2
                )
        return total


def integrate_sheared_rnl(
    model: ShearedSingleStreamwiseModeRNL, initial_state: RNLState
) -> ShearedRNLTrajectory:
    """Integrate one admissible sheared-coordinate RNL state."""
    model.validate_state_at(initial_state, 0.0)
    initial_packed = model.pack_mixed(initial_state)
    solution = solve_ivp(
        model.rhs_mixed,
        (0.0, model.parameters.final_time),
        initial_packed,
        method="DOP853",
        rtol=model.parameters.relative_tolerance,
        atol=model.parameters.absolute_tolerance,
        dense_output=True,
    )
    if not solution.success:
        raise RuntimeError(f"sheared RNL integration failed: {solution.message}")
    if solution.sol is None:
        raise RuntimeError("sheared RNL dense output is unavailable")
    return ShearedRNLTrajectory(
        model=model,
        maximum_time=model.parameters.final_time,
        state_evaluator=solution.sol,
        nfev=int(solution.nfev),
    )
