"""Energy-consistent single-streamwise-mode restricted nonlinear model."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from couette.numerics.hermite import ComplexArray, HermiteFourierDiscretization
from couette.numerics.solenoidal import HermiteFourierSolenoidalSpace


@dataclass(frozen=True)
class RNLParameters:
    """Physical and integration parameters for the single-mode RNL system."""

    nu: float
    streamwise_mode: int
    final_time: float
    relative_tolerance: float = 1e-9
    absolute_tolerance: float = 1e-11

    def __post_init__(self) -> None:
        if not np.isfinite(self.nu) or self.nu <= 0.0:
            raise ValueError("nu must be finite and positive")
        if (
            isinstance(self.streamwise_mode, bool)
            or not isinstance(self.streamwise_mode, (int, np.integer))
            or self.streamwise_mode == 0
        ):
            raise ValueError("streamwise_mode must be a nonzero integer")
        if not np.isfinite(self.final_time) or self.final_time <= 0.0:
            raise ValueError("final_time must be finite and positive")
        if (
            not np.isfinite(self.relative_tolerance)
            or not np.isfinite(self.absolute_tolerance)
            or self.relative_tolerance <= 0.0
            or self.absolute_tolerance <= 0.0
        ):
            raise ValueError("ODE tolerances must be finite and positive")


@dataclass(frozen=True)
class RNLState:
    r"""Mean distortion and normalized complex wave-pair envelope.

    The represented real perturbation is
    ``mean + (wave exp(i alpha x) + c.c.) / sqrt(2)``.
    """

    mean: ComplexArray
    wave: ComplexArray


@dataclass(frozen=True)
class RNLNormBreakdown:
    """Orthogonal mean, wave-pair, and total norms."""

    mean: float
    wave: float
    total: float


@dataclass(frozen=True)
class RNLTrajectory:
    """Dense evaluator for one RNL trajectory."""

    model: "SingleStreamwiseModeRNL"
    maximum_time: float
    state_evaluator: Any
    nfev: int

    def evaluate(self, time: float) -> RNLState:
        """Evaluate the trajectory at one physical time."""
        if (
            not np.isfinite(time)
            or time < 0.0
            or time > self.maximum_time
        ):
            raise ValueError("time lies outside the integrated trajectory")
        reduced = np.asarray(self.state_evaluator(float(time)), dtype=complex)
        return self.model.unpack_reduced(reduced)


class SingleStreamwiseModeRNL:
    r"""Galerkin RNL closure retaining ``kx=0`` and one real ``+-alpha`` pair."""

    def __init__(
        self,
        parameters: RNLParameters,
        discretization: HermiteFourierDiscretization,
    ) -> None:
        self.parameters = parameters
        self.discretization = discretization
        self.alpha = 2.0 * np.pi * parameters.streamwise_mode
        self.wavenumbers = discretization.z_wavenumbers
        self.y, self.derivative, self.second = discretization.operators()
        self.mean_space = HermiteFourierSolenoidalSpace(discretization, 0.0)
        self.wave_space = HermiteFourierSolenoidalSpace(
            discretization, self.alpha
        )
        self._mean_h2_factors = discretization.scalar_h2_factors(0.0)
        self._wave_h2_factors = discretization.scalar_h2_factors(self.alpha)

    @property
    def tensor_shape(self) -> tuple[int, int, int]:
        """Return the common ``(z mode, component, y mode)`` tensor shape."""
        return (
            self.discretization.mode_count,
            3,
            self.discretization.hermite_modes,
        )

    @staticmethod
    def sharp_scalar(coefficients: ComplexArray) -> ComplexArray:
        r"""Return coefficients of the physical conjugate in ``(y,z)`` order."""
        if coefficients.ndim != 2:
            raise ValueError("scalar coefficients must be a two-dimensional array")
        return np.asarray(coefficients[:, ::-1].conj(), dtype=complex)

    @classmethod
    def realify_scalar(cls, coefficients: ComplexArray) -> ComplexArray:
        """Project scalar coefficients onto real physical fields."""
        return np.asarray(
            0.5 * (coefficients + cls.sharp_scalar(coefficients)), dtype=complex
        )

    @staticmethod
    def sharp_tensor(coefficients: ComplexArray) -> ComplexArray:
        r"""Return the physical conjugate of a ``(z,component,y)`` tensor."""
        if coefficients.ndim != 3:
            raise ValueError("tensor coefficients must be a three-dimensional array")
        return np.asarray(coefficients[::-1].conj(), dtype=complex)

    @classmethod
    def realify_tensor(cls, coefficients: ComplexArray) -> ComplexArray:
        """Project tensor coefficients onto real physical fields."""
        return np.asarray(
            0.5 * (coefficients + cls.sharp_tensor(coefficients)), dtype=complex
        )

    def _validate_tensor(self, coefficients: ComplexArray, name: str) -> None:
        if coefficients.shape != self.tensor_shape:
            raise ValueError(f"{name} must have shape {self.tensor_shape}")

    def real_symmetry_defect(self, coefficients: ComplexArray) -> float:
        """Return the relative defect from a real physical field."""
        self._validate_tensor(coefficients, "coefficients")
        denominator = max(float(np.linalg.norm(coefficients)), 1e-300)
        return float(
            np.linalg.norm(coefficients - self.sharp_tensor(coefficients))
            / denominator
        )

    def project_state(self, state: RNLState) -> RNLState:
        """Project arbitrary tensors onto the admissible mean and wave spaces."""
        self._validate_tensor(state.mean, "mean")
        self._validate_tensor(state.wave, "wave")
        mean = self.mean_space.project(self.realify_tensor(state.mean))
        mean = self.realify_tensor(mean)
        wave = self.wave_space.project(state.wave)
        return RNLState(mean=np.asarray(mean), wave=np.asarray(wave))

    def validate_state(self, state: RNLState, tolerance: float = 1e-9) -> None:
        """Reject shape, divergence, or mean-reality defects above tolerance."""
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tolerance must be finite and positive")
        self._validate_tensor(state.mean, "mean")
        self._validate_tensor(state.wave, "wave")
        if not np.all(np.isfinite(state.mean)) or not np.all(np.isfinite(state.wave)):
            raise ValueError("state coefficients must be finite")
        mean_scale = max(float(np.linalg.norm(state.mean)), 1.0)
        wave_scale = max(float(np.linalg.norm(state.wave)), 1.0)
        mean_divergence = np.linalg.norm(self.mean_space.divergence(state.mean))
        wave_divergence = np.linalg.norm(self.wave_space.divergence(state.wave))
        if mean_divergence > tolerance * mean_scale:
            raise ValueError("mean is not discretely divergence free")
        if wave_divergence > tolerance * wave_scale:
            raise ValueError("wave is not discretely divergence free")
        if self.real_symmetry_defect(state.mean) > tolerance:
            raise ValueError("mean does not represent a real physical field")

    def derivative_z(self, coefficients: ComplexArray) -> ComplexArray:
        """Differentiate scalar ``(y,z)`` coefficients in the spanwise direction."""
        return np.asarray(
            coefficients * (1j * self.wavenumbers[None, :]), dtype=complex
        )

    def laplacian(
        self, coefficients: ComplexArray, streamwise_wavenumber: float
    ) -> ComplexArray:
        """Apply the projected scalar Laplacian."""
        return np.asarray(
            self.second @ coefficients
            - coefficients * self.wavenumbers[None, :] ** 2
            - streamwise_wavenumber**2 * coefficients,
            dtype=complex,
        )

    def split_cross_transport(
        self,
        velocity_y: ComplexArray,
        velocity_z: ComplexArray,
        advected: ComplexArray,
    ) -> ComplexArray:
        r"""Apply the skew split of ``V d_y + W d_z`` to one scalar field."""
        product_y = self.discretization.multiply(velocity_y, advected)
        product_z = self.discretization.multiply(velocity_z, advected)
        return np.asarray(
            0.5
            * (
                self.discretization.multiply(
                    velocity_y, self.derivative @ advected
                )
                + self.derivative @ product_y
                + self.discretization.multiply(
                    velocity_z, self.derivative_z(advected)
                )
                + self.derivative_z(product_z)
            ),
            dtype=complex,
        )

    def reynolds_stress_divergence(self, wave: ComplexArray) -> ComplexArray:
        """Return conservative wave Reynolds-stress divergence forcing the mean."""
        self._validate_tensor(wave, "wave")
        wave_y = wave[:, 1, :].T
        wave_z = wave[:, 2, :].T
        sharp_y = self.sharp_scalar(wave_y)
        sharp_z = self.sharp_scalar(wave_z)
        divergence = np.empty(self.tensor_shape, dtype=complex)
        for component in range(3):
            field = wave[:, component, :].T
            flux_y = self.realify_scalar(
                self.discretization.multiply(sharp_y, field)
            )
            flux_z = self.realify_scalar(
                self.discretization.multiply(sharp_z, field)
            )
            divergence[:, component, :] = (
                self.derivative @ flux_y + self.derivative_z(flux_z)
            ).T
        return np.asarray(divergence, dtype=complex)

    def reynolds_stress_divergence_tangent(
        self, wave: ComplexArray, tangent: ComplexArray
    ) -> ComplexArray:
        """Differentiate the conservative Reynolds-stress divergence.

        The wave envelope is a complex coordinate for a real streamwise mode
        pair, so this is a real-linear derivative: both the field and its
        physical conjugate contribute.
        """
        self._validate_tensor(wave, "wave")
        self._validate_tensor(tangent, "tangent")
        wave_y = wave[:, 1, :].T
        wave_z = wave[:, 2, :].T
        tangent_y = tangent[:, 1, :].T
        tangent_z = tangent[:, 2, :].T
        sharp_wave_y = self.sharp_scalar(wave_y)
        sharp_wave_z = self.sharp_scalar(wave_z)
        sharp_tangent_y = self.sharp_scalar(tangent_y)
        sharp_tangent_z = self.sharp_scalar(tangent_z)
        divergence = np.empty(self.tensor_shape, dtype=complex)
        for component in range(3):
            field = wave[:, component, :].T
            field_tangent = tangent[:, component, :].T
            flux_y = self.realify_scalar(
                self.discretization.multiply(sharp_tangent_y, field)
                + self.discretization.multiply(sharp_wave_y, field_tangent)
            )
            flux_z = self.realify_scalar(
                self.discretization.multiply(sharp_tangent_z, field)
                + self.discretization.multiply(sharp_wave_z, field_tangent)
            )
            divergence[:, component, :] = (
                self.derivative @ flux_y + self.derivative_z(flux_z)
            ).T
        return np.asarray(divergence, dtype=complex)

    def mean_gradient_coupling(
        self, mean: ComplexArray, wave: ComplexArray
    ) -> ComplexArray:
        r"""Return ``(q_y d_y + q_z d_z) mean`` without base-Couette shear."""
        self._validate_tensor(mean, "mean")
        self._validate_tensor(wave, "wave")
        wave_y = wave[:, 1, :].T
        wave_z = wave[:, 2, :].T
        coupling = np.empty(self.tensor_shape, dtype=complex)
        for component in range(3):
            field = mean[:, component, :].T
            coupling[:, component, :] = (
                self.discretization.multiply(wave_y, self.derivative @ field)
                + self.discretization.multiply(wave_z, self.derivative_z(field))
            ).T
        return np.asarray(coupling, dtype=complex)

    def mean_rhs(self, mean: ComplexArray, wave: ComplexArray) -> ComplexArray:
        """Return the projected streamwise-mean distortion rate."""
        self._validate_tensor(mean, "mean")
        self._validate_tensor(wave, "wave")
        velocity_y = mean[:, 1, :].T
        velocity_z = mean[:, 2, :].T
        reynolds = self.reynolds_stress_divergence(wave)
        unprojected = np.empty(self.tensor_shape, dtype=complex)
        for component in range(3):
            field = mean[:, component, :].T
            rate = self.parameters.nu * self.laplacian(field, 0.0)
            rate -= self.split_cross_transport(velocity_y, velocity_z, field)
            unprojected[:, component, :] = rate.T - reynolds[:, component, :]
        unprojected[:, 0, :] -= mean[:, 1, :]
        return np.asarray(self.mean_space.project(unprojected), dtype=complex)

    def wave_rhs(self, mean: ComplexArray, wave: ComplexArray) -> ComplexArray:
        """Return the projected normalized wave-envelope rate."""
        self._validate_tensor(mean, "mean")
        self._validate_tensor(wave, "wave")
        streak = mean[:, 0, :].T
        velocity_y = mean[:, 1, :].T
        velocity_z = mean[:, 2, :].T
        gradient_coupling = self.mean_gradient_coupling(mean, wave)
        unprojected = np.empty(self.tensor_shape, dtype=complex)
        for component in range(3):
            field = wave[:, component, :].T
            rate = self.parameters.nu * self.laplacian(field, self.alpha)
            base_advection = self.y @ field + self.discretization.multiply(
                streak, field
            )
            rate -= 1j * self.alpha * base_advection
            rate -= self.split_cross_transport(velocity_y, velocity_z, field)
            unprojected[:, component, :] = (
                rate.T - gradient_coupling[:, component, :]
            )
        unprojected[:, 0, :] -= wave[:, 1, :]
        return np.asarray(self.wave_space.project(unprojected), dtype=complex)

    def rhs(self, state: RNLState) -> RNLState:
        """Return the coupled RNL rate in full coefficient tensors."""
        return RNLState(
            mean=self.mean_rhs(state.mean, state.wave),
            wave=self.wave_rhs(state.mean, state.wave),
        )

    def pack_reduced(self, state: RNLState) -> ComplexArray:
        """Pack an admissible state in orthonormal solenoidal coordinates."""
        self.validate_state(state)
        return np.concatenate(
            [
                self.mean_space.to_reduced(state.mean),
                self.wave_space.to_reduced(state.wave),
            ]
        )

    def unpack_reduced(self, reduced: ComplexArray) -> RNLState:
        """Lift concatenated solenoidal coordinates to full tensors."""
        expected = self.mean_space.reduced_dimension + self.wave_space.reduced_dimension
        if reduced.shape != (expected,):
            raise ValueError(f"reduced state must have shape {(expected,)}")
        split = self.mean_space.reduced_dimension
        return RNLState(
            mean=self.mean_space.to_full(reduced[:split]),
            wave=self.wave_space.to_full(reduced[split:]),
        )

    def rhs_reduced(self, _: float, reduced: ComplexArray) -> ComplexArray:
        """Return the coupled ODE rate in solenoidal coordinates."""
        state = self.unpack_reduced(reduced)
        rate = self.rhs(state)
        return np.concatenate(
            [
                self.mean_space.to_reduced(rate.mean),
                self.wave_space.to_reduced(rate.wave),
            ]
        )

    def _h2_squared(
        self, coefficients: ComplexArray, factors: list[np.ndarray]
    ) -> float:
        return float(
            sum(
                np.vdot(
                    factor @ coefficients[index, component],
                    factor @ coefficients[index, component],
                ).real
                for index, factor in enumerate(factors)
                for component in range(3)
            )
        )

    def l2_breakdown(self, state: RNLState) -> RNLNormBreakdown:
        """Return the physical L2 norm under the normalized real-pair convention."""
        self._validate_tensor(state.mean, "mean")
        self._validate_tensor(state.wave, "wave")
        mean = float(np.linalg.norm(state.mean))
        wave = float(np.linalg.norm(state.wave))
        return RNLNormBreakdown(mean, wave, float(np.hypot(mean, wave)))

    def h2_breakdown(self, state: RNLState) -> RNLNormBreakdown:
        """Return the exact Bessel H2 norm and its orthogonal components."""
        self._validate_tensor(state.mean, "mean")
        self._validate_tensor(state.wave, "wave")
        mean = float(np.sqrt(self._h2_squared(state.mean, self._mean_h2_factors)))
        wave = float(np.sqrt(self._h2_squared(state.wave, self._wave_h2_factors)))
        return RNLNormBreakdown(mean, wave, float(np.hypot(mean, wave)))

    def normalize_joint_h2(self, state: RNLState, radius: float) -> RNLState:
        """Project and scale a nonzero state onto the joint exact-H2 sphere."""
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("radius must be finite and positive")
        projected = self.project_state(state)
        norm = self.h2_breakdown(projected).total
        if norm == 0.0:
            raise ValueError("cannot normalize the zero state")
        scale = radius / norm
        return RNLState(mean=scale * projected.mean, wave=scale * projected.wave)


def integrate_rnl(
    model: SingleStreamwiseModeRNL, initial_state: RNLState
) -> RNLTrajectory:
    """Integrate one admissible RNL state with dense physical-time output."""
    model.validate_state(initial_state)
    initial_reduced = model.pack_reduced(initial_state)
    solution = solve_ivp(
        model.rhs_reduced,
        (0.0, model.parameters.final_time),
        initial_reduced,
        method="DOP853",
        rtol=model.parameters.relative_tolerance,
        atol=model.parameters.absolute_tolerance,
        dense_output=True,
    )
    if not solution.success:
        raise RuntimeError(f"RNL integration failed: {solution.message}")
    if solution.sol is None:
        raise RuntimeError("RNL dense output is unavailable")
    return RNLTrajectory(
        model=model,
        maximum_time=model.parameters.final_time,
        state_evaluator=solution.sol,
        nfev=int(solution.nfev),
    )
