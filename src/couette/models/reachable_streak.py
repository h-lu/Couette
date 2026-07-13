"""Galerkin approximation of the Stage 1 reachable roll--streak orbit."""

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.linalg import null_space

from couette.numerics.hermite import (
    ComplexArray,
    HermiteFourierDiscretization,
    tail_fraction,
)


@dataclass(frozen=True)
class ReachableStreakParameters:
    """Parameters for the viscosity-independent slow-time system."""

    slow_time: float
    discretization: HermiteFourierDiscretization
    roll_mode: int = 1
    amplitude: float = 1.0
    initial_width: float = 1.0
    relative_tolerance: float = 1e-9
    absolute_tolerance: float = 1e-11

    def __post_init__(self) -> None:
        if not np.isfinite(self.slow_time) or self.slow_time <= 0:
            raise ValueError("slow_time must be finite and positive")
        if self.discretization.hermite_modes % 2:
            raise ValueError("reachable orbit requires an even number of Hermite modes")
        if (
            self.roll_mode == 0
            or abs(self.roll_mode) > self.discretization.fourier_modes
        ):
            raise ValueError(
                "roll_mode must be nonzero and retained by the discretization"
            )
        if not np.isfinite(self.amplitude) or self.amplitude == 0:
            raise ValueError("amplitude must be finite and nonzero")
        if not np.isfinite(self.initial_width) or self.initial_width <= 0:
            raise ValueError("initial_width must be finite and positive")
        if self.relative_tolerance <= 0 or self.absolute_tolerance <= 0:
            raise ValueError("ODE tolerances must be positive")


@dataclass(frozen=True)
class ReachableStreakSnapshot:
    """A numerical snapshot tied to the exact Stage 1 slow orbit."""

    streak: ComplexArray
    roll_y: ComplexArray
    roll_z: ComplexArray
    initial_roll_y: ComplexArray
    initial_roll_z: ComplexArray
    diagnostics: dict[str, float | int | str | bool]
    trajectory: "ReachableStreakTrajectory"


@dataclass(frozen=True)
class ReachableStreakTrajectory:
    """Dense evaluator for one viscosity-independent reachable slow orbit."""

    discretization: HermiteFourierDiscretization
    maximum_slow_time: float
    state_evaluator: Any

    def evaluate(
        self, slow_time: float
    ) -> tuple[ComplexArray, ComplexArray, ComplexArray]:
        """Return ``(roll_y, roll_z, streak)`` at one slow time."""
        if (
            not np.isfinite(slow_time)
            or slow_time < 0.0
            or slow_time > self.maximum_slow_time
        ):
            raise ValueError("slow_time lies outside the integrated trajectory")
        state = np.asarray(self.state_evaluator(float(slow_time)), dtype=complex)
        count = self.discretization.hermite_modes
        modes = self.discretization.mode_count
        block = count * modes
        shape = (count, modes)
        roll_y = state[:block].reshape(shape)
        roll_z = state[block : 2 * block].reshape(shape)
        streak = state[2 * block : 3 * block].reshape(shape)
        return roll_y, roll_z, streak


def _roll_project(
    first: ComplexArray,
    second: ComplexArray,
    discretization: HermiteFourierDiscretization,
) -> tuple[ComplexArray, ComplexArray]:
    count = discretization.hermite_modes
    derivative = discretization.first_derivative_matrix(count + 1)
    embedding = np.zeros((count + 1, count), dtype=complex)
    embedding[:count] = np.eye(count)
    projected_first = np.empty_like(first)
    projected_second = np.empty_like(second)
    for index, wavenumber in enumerate(discretization.z_wavenumbers):
        divergence = np.hstack(
            [derivative.astype(complex), 1j * wavenumber * embedding]
        )
        vector = np.concatenate([first[:, index], second[:, index]])
        basis = null_space(divergence)
        projected = basis @ (basis.conj().T @ vector)
        projected_first[:, index] = projected[:count]
        projected_second[:, index] = projected[count:]
    return projected_first, projected_second


def _real_symmetry_defect(coefficients: ComplexArray) -> float:
    reflected = coefficients[:, ::-1].conj()
    denominator = max(float(np.linalg.norm(coefficients)), 1e-300)
    return float(np.linalg.norm(coefficients - reflected) / denominator)


def generate_reachable_streak(
    parameters: ReachableStreakParameters,
) -> ReachableStreakSnapshot:
    """Integrate the 2D slow system from the Gaussian Stage 1 roll."""
    discretization = parameters.discretization
    count = discretization.hermite_modes
    modes = discretization.mode_count
    wavenumbers = discretization.z_wavenumbers
    _, derivative, second = discretization.operators()
    extended_derivative = discretization.first_derivative_matrix(count + 1)

    y_nodes, _, _, _ = discretization.collocation()
    z_nodes = (
        np.arange(discretization.resolved_z_points, dtype=float)
        / discretization.resolved_z_points
    )
    gaussian = (
        np.pi ** (-0.25)
        * np.exp(-0.5 * (y_nodes / parameters.initial_width) ** 2)
        / np.sqrt(parameters.initial_width)
    )
    streamfunction_values = (
        parameters.amplitude
        * gaussian[:, None]
        * np.sin(2.0 * np.pi * parameters.roll_mode * z_nodes[None, :])
    )
    streamfunction = discretization.project(streamfunction_values.astype(complex))
    initial_roll_y = streamfunction * (1j * wavenumbers[None, :])
    initial_roll_z = -(derivative @ streamfunction)
    initial_roll_y, initial_roll_z = _roll_project(
        initial_roll_y, initial_roll_z, discretization
    )
    initial_streak = np.zeros_like(initial_roll_y)

    def laplacian(coefficients: ComplexArray) -> ComplexArray:
        return second @ coefficients - coefficients * wavenumbers[None, :] ** 2

    def derivative_z(coefficients: ComplexArray) -> ComplexArray:
        return coefficients * (1j * wavenumbers[None, :])

    def product(left: ComplexArray, right: ComplexArray) -> ComplexArray:
        return discretization.multiply(left, right)

    h2_factors = discretization.scalar_h2_factors(0.0)

    def h2_norm(coefficients: ComplexArray) -> float:
        squared = sum(
            float(
                np.vdot(
                    factor @ coefficients[:, index],
                    factor @ coefficients[:, index],
                ).real
            )
            for index, factor in enumerate(h2_factors)
        )
        return float(np.sqrt(squared))

    shape = (count, modes)
    block = count * modes

    def unpack(state: NDArray[np.complex128]) -> tuple[ComplexArray, ...]:
        return tuple(
            state[offset * block : (offset + 1) * block].reshape(shape)
            for offset in range(3)
        )

    def rhs(_: float, state: NDArray[np.complex128]) -> NDArray[np.complex128]:
        roll_y, roll_z, streak = unpack(state)
        nonlinear_y = product(roll_y, derivative @ roll_y) + product(
            roll_z, derivative_z(roll_y)
        )
        nonlinear_z = product(roll_y, derivative @ roll_z) + product(
            roll_z, derivative_z(roll_z)
        )
        roll_y_rate, roll_z_rate = _roll_project(
            laplacian(roll_y) - nonlinear_y,
            laplacian(roll_z) - nonlinear_z,
            discretization,
        )
        streak_rate = (
            laplacian(streak)
            - roll_y
            - product(roll_y, derivative @ streak)
            - product(roll_z, derivative_z(streak))
        )
        return np.concatenate(
            [roll_y_rate.ravel(), roll_z_rate.ravel(), streak_rate.ravel()]
        )

    initial_state = np.concatenate(
        [initial_roll_y.ravel(), initial_roll_z.ravel(), initial_streak.ravel()]
    )
    solution = solve_ivp(
        rhs,
        (0.0, parameters.slow_time),
        initial_state,
        method="DOP853",
        rtol=parameters.relative_tolerance,
        atol=parameters.absolute_tolerance,
        dense_output=True,
    )
    if not solution.success:
        raise RuntimeError(f"reachable-orbit integration failed: {solution.message}")
    if solution.sol is None:
        raise RuntimeError("reachable-orbit dense output is unavailable")
    roll_y, roll_z, streak = unpack(solution.y[:, -1])

    divergence = extended_derivative @ roll_y
    divergence[:count] += derivative_z(roll_z)
    tangent = -parameters.slow_time * initial_roll_y
    tangent_error = float(
        np.linalg.norm(streak - tangent) / max(np.linalg.norm(tangent), 1e-300)
    )
    digest = sha256()
    digest.update(
        json.dumps(
            {
                "absolute_tolerance": parameters.absolute_tolerance,
                "amplitude": parameters.amplitude,
                "fourier_modes": discretization.fourier_modes,
                "hermite_modes": discretization.hermite_modes,
                "initial_width": parameters.initial_width,
                "quadrature_order": discretization.resolved_quadrature_order,
                "relative_tolerance": parameters.relative_tolerance,
                "roll_mode": parameters.roll_mode,
                "scale": discretization.scale,
                "slow_time": parameters.slow_time,
                "z_points": discretization.resolved_z_points,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    digest.update(b"\0")
    for coefficients in (streak, roll_y, roll_z):
        digest.update(np.ascontiguousarray(coefficients.real).tobytes())
        digest.update(np.ascontiguousarray(coefficients.imag).tobytes())
    diagnostics: dict[str, float | int | str | bool] = {
        "artifact_sha256": digest.hexdigest(),
        "divergence_defect": float(
            np.linalg.norm(divergence)
            / max(np.hypot(np.linalg.norm(roll_y), np.linalg.norm(roll_z)), 1e-300)
        ),
        "initial_roll_h2": float(
            np.hypot(h2_norm(initial_roll_y), h2_norm(initial_roll_z))
        ),
        "initial_width": parameters.initial_width,
        "nfev": int(solution.nfev),
        "profile_l2": float(np.linalg.norm(streak)),
        "profile_real_symmetry_defect": _real_symmetry_defect(streak),
        "profile_tail_fraction": tail_fraction(streak),
        "roll_l2": float(np.hypot(np.linalg.norm(roll_y), np.linalg.norm(roll_z))),
        "slow_time": parameters.slow_time,
        "success": bool(solution.success),
        "tangent_relative_error": tangent_error,
    }
    return ReachableStreakSnapshot(
        streak=streak,
        roll_y=roll_y,
        roll_z=roll_z,
        initial_roll_y=initial_roll_y,
        initial_roll_z=initial_roll_z,
        diagnostics=diagnostics,
        trajectory=ReachableStreakTrajectory(
            discretization=discretization,
            maximum_slow_time=parameters.slow_time,
            state_evaluator=solution.sol,
        ),
    )
