"""Finite-time weakly nonlinear optimization of an oblique RNL seed."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from couette.experiments.rnl_seed_optimization import (
    ObliquePairRollForcingProblem,
)
from couette.io import build_metadata, prepare_run_directory, write_csv, write_json
from couette.models.rnl import RNLParameters, RNLState
from couette.models.sheared_rnl import ShearedSingleStreamwiseModeRNL
from couette.models.weak_rnl import (
    SecondOrderShearedRNL,
    integrate_second_order_target,
)
from couette.numerics.hermite import (
    ComplexArray,
    HermiteFourierDiscretization,
)


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return int(value)


def _nonzero_integer(value: Any, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) == 0
    ):
        raise ValueError(f"{name} must be a nonzero integer")
    return int(value)


def _discretization(raw: Any) -> HermiteFourierDiscretization:
    if not isinstance(raw, dict):
        raise ValueError("each discretization must be a mapping")
    quadrature_order = raw.get("quadrature_order")
    z_points = raw.get("z_points")
    return HermiteFourierDiscretization(
        hermite_modes=_integer(
            raw.get("hermite_modes"), "hermite_modes", minimum=2
        ),
        fourier_modes=_integer(raw.get("fourier_modes"), "fourier_modes"),
        scale=float(raw.get("scale", 1.0)),
        quadrature_order=(
            None
            if quadrature_order is None
            else _integer(quadrature_order, "quadrature_order", minimum=1)
        ),
        z_points=(
            None
            if z_points is None
            else _integer(z_points, "z_points", minimum=1)
        ),
    )


def _phase_direction(vector: np.ndarray) -> np.ndarray:
    half = vector.size // 2
    return np.concatenate([-vector[half:], vector[:half]])


def _coefficient_tail_fraction(coefficients: ComplexArray, count: int) -> float:
    total = float(np.vdot(coefficients, coefficients).real)
    if total == 0.0:
        return 0.0
    tail = coefficients[..., -min(count, coefficients.shape[-1]) :]
    return float(np.vdot(tail, tail).real / total)


@dataclass(frozen=True)
class StreakTargetEvaluation:
    """One fixed-time objective and its optional real gradient."""

    log_streak_energy: float
    streak_l2: float
    gradient: np.ndarray | None
    state: RNLState
    nfev: int


class SecondOrderStreakTargetProblem:
    """Exact-H2 sphere objective for beta=+-2 roll-generated streak."""

    def __init__(
        self,
        *,
        nu: float,
        streamwise_mode: int,
        spanwise_mode: int,
        target_time: float,
        discretization: HermiteFourierDiscretization,
        target_kind: str = "roll_lift_up_streak",
        tail_modes: int = 4,
        relative_tolerance: float = 1e-9,
        absolute_tolerance: float = 1e-12,
    ) -> None:
        if target_kind not in {
            "roll_lift_up_streak",
            "total_beta_doubled_streak",
        }:
            raise ValueError(
                "target_kind must be roll_lift_up_streak or "
                "total_beta_doubled_streak"
            )
        parameters = RNLParameters(
            nu=nu,
            streamwise_mode=streamwise_mode,
            final_time=target_time,
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
        )
        self.model = ShearedSingleStreamwiseModeRNL(
            parameters, discretization
        )
        forcing_kind = (
            "roll_only" if target_kind == "roll_lift_up_streak" else "total"
        )
        self.second_order_model = SecondOrderShearedRNL(
            self.model, forcing_kind=forcing_kind
        )
        self.sphere = ObliquePairRollForcingProblem(
            self.model, spanwise_mode, tail_modes=tail_modes
        )
        self.target_kind = target_kind
        self.tail_modes = tail_modes
        modes = discretization.z_mode_numbers
        target = np.flatnonzero(np.abs(modes) == 2 * abs(spanwise_mode))
        if target.size != 2:
            raise ValueError("both doubled spanwise streak modes must be retained")
        self.target_indices = np.asarray(target, dtype=int)
        zero = np.flatnonzero(modes == 0)
        if zero.size != 1:
            raise ValueError("the zero spanwise mode must be retained")
        self.zero_index = int(zero[0])
        identity = np.eye(self.sphere.real_dimension)
        self._wave_basis = np.stack(
            [self.sphere.wave_from_vector(column) for column in identity],
            axis=-1,
        )

    @property
    def real_dimension(self) -> int:
        """Return the real dimension of the normalized seed coordinate."""
        return self.sphere.real_dimension

    def target_streak(self, mean: ComplexArray) -> ComplexArray:
        """Select only streamwise mean at beta=+-2b."""
        return np.asarray(mean[self.target_indices, 0, :], dtype=complex)

    def streak_breakdown(self, mean: ComplexArray) -> dict[str, float]:
        """Split streamwise mean into beta=0, target, and other modes."""
        streamwise = mean[:, 0, :]
        total_squared = float(np.vdot(streamwise, streamwise).real)
        zero = streamwise[self.zero_index]
        target = streamwise[self.target_indices]
        zero_squared = float(np.vdot(zero, zero).real)
        target_squared = float(np.vdot(target, target).real)
        other_squared = max(total_squared - zero_squared - target_squared, 0.0)
        return {
            "all_streak_l2": float(np.sqrt(total_squared)),
            "beta_zero_streak_l2": float(np.sqrt(zero_squared)),
            "beta_doubled_streak_l2": float(np.sqrt(target_squared)),
            "other_streak_l2": float(np.sqrt(other_squared)),
        }

    def resolution_diagnostics(self, state: RNLState) -> dict[str, float]:
        """Return target-time Hermite and physical-H2 resolution checks."""
        return {
            "final_wave_coefficient_tail_fraction": (
                _coefficient_tail_fraction(state.wave, self.tail_modes)
            ),
            "final_wave_h2_overflow_fraction": (
                self.model.wave_h2_overflow_fraction(
                    state.wave, self.model.parameters.final_time
                )
            ),
            "target_streak_hermite_tail_fraction": (
                _coefficient_tail_fraction(
                    self.target_streak(state.mean), self.tail_modes
                )
            ),
        }

    def _wave_and_jacobian(
        self, raw_vector: np.ndarray
    ) -> tuple[ComplexArray, ComplexArray]:
        raw_vector = np.asarray(raw_vector, dtype=float)
        if raw_vector.shape != (self.real_dimension,):
            raise ValueError(
                f"vector must have shape {(self.real_dimension,)}"
            )
        norm = float(np.linalg.norm(raw_vector))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError("vector must be finite and nonzero")
        vector = raw_vector / norm
        wave = np.asarray(
            np.tensordot(self._wave_basis, vector, axes=(-1, 0)),
            dtype=complex,
        )
        jacobian = (
            self._wave_basis - wave[..., None] * vector[None, None, None, :]
        ) / norm
        return wave, np.asarray(jacobian, dtype=complex)

    def evaluate(
        self, raw_vector: np.ndarray, *, with_gradient: bool = True
    ) -> StreakTargetEvaluation:
        """Evaluate log streak energy and an exact batched-tangent gradient."""
        wave, jacobian = self._wave_and_jacobian(raw_vector)
        zero = np.zeros(self.model.tensor_shape, dtype=complex)
        initial = RNLState(mean=zero, wave=wave)
        tangents = (
            tuple(
                RNLState(mean=zero, wave=jacobian[..., index])
                for index in range(self.real_dimension)
            )
            if with_gradient
            else ()
        )
        target = integrate_second_order_target(
            self.second_order_model, initial, tangents
        )
        streak = self.target_streak(target.state.mean)
        energy = float(np.vdot(streak, streak).real)
        if not np.isfinite(energy) or energy <= 0.0:
            raise RuntimeError("target streak energy must be finite and positive")
        gradient: np.ndarray | None = None
        if with_gradient:
            gradient = np.asarray(
                [
                    2.0
                    * float(
                        np.vdot(
                            streak,
                            self.target_streak(tangent.mean),
                        ).real
                    )
                    / energy
                    for tangent in target.tangents
                ],
                dtype=float,
            )
        return StreakTargetEvaluation(
            log_streak_energy=float(np.log(energy)),
            streak_l2=float(np.sqrt(energy)),
            gradient=gradient,
            state=target.state,
            nfev=target.nfev,
        )

    def response_decomposition(
        self, raw_vector: np.ndarray
    ) -> tuple[dict[str, float], dict[str, RNLState]]:
        """Replay total, direct-RS, and roll/lift-up second-order responses."""
        wave, _ = self._wave_and_jacobian(raw_vector)
        zero = np.zeros(self.model.tensor_shape, dtype=complex)
        initial = RNLState(mean=zero, wave=wave)
        states: dict[str, RNLState] = {}
        for name, forcing_kind in (
            ("total", "total"),
            ("direct", "direct_only"),
            ("roll", "roll_only"),
        ):
            states[name] = integrate_second_order_target(
                SecondOrderShearedRNL(
                    self.model, forcing_kind=forcing_kind
                ),
                initial,
            ).state
        target_vectors = {
            name: self.target_streak(state.mean) for name, state in states.items()
        }
        energies = {
            name: float(np.vdot(value, value).real)
            for name, value in target_vectors.items()
        }
        additivity = float(
            np.linalg.norm(
                states["total"].mean
                - states["direct"].mean
                - states["roll"].mean
            )
            / max(float(np.linalg.norm(states["total"].mean)), 1e-300)
        )
        interference = energies["total"] - energies["direct"] - energies["roll"]
        metrics: dict[str, float] = {
            "target_total_streak_l2": float(np.sqrt(energies["total"])),
            "target_direct_streak_l2": float(np.sqrt(energies["direct"])),
            "target_roll_lift_up_streak_l2": float(
                np.sqrt(energies["roll"])
            ),
            "target_interference_energy": float(interference),
            "target_interference_relative": float(
                interference
                / max(
                    energies["total"],
                    energies["direct"] + energies["roll"],
                    1e-300,
                )
            ),
            "mean_response_additivity_defect": additivity,
        }
        for name, state in states.items():
            for key, value in self.streak_breakdown(state.mean).items():
                metrics[f"{name}_{key}"] = value
        return metrics, states


def _load_seed(
    configured_path: Any,
    repository_root: Path,
) -> tuple[Path | None, str | None, dict[str, Any] | None]:
    if configured_path is None:
        return None, None, None
    if not isinstance(configured_path, (str, Path)):
        raise ValueError("initial_seed_path must be a path")
    path = Path(configured_path)
    if not path.is_absolute():
        path = repository_root / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"initial seed does not exist: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    required = {
        "positive_oblique",
        "streamwise_mode",
        "spanwise_mode",
        "hermite_modes",
        "scale",
    }
    with np.load(path, allow_pickle=False) as saved:
        missing = required.difference(saved.files)
        if missing:
            raise ValueError(
                "initial seed is missing fields: " + ", ".join(sorted(missing))
            )
        seed = {
            "positive_oblique": np.asarray(
                saved["positive_oblique"], dtype=complex
            ),
            "streamwise_mode": int(np.asarray(saved["streamwise_mode"]).item()),
            "spanwise_mode": int(np.asarray(saved["spanwise_mode"]).item()),
            "hermite_modes": int(np.asarray(saved["hermite_modes"]).item()),
            "scale": float(np.asarray(saved["scale"]).item()),
        }
    positive = seed["positive_oblique"]
    if positive.shape != (3, seed["hermite_modes"]) or not np.all(
        np.isfinite(positive)
    ):
        raise ValueError("initial positive_oblique has invalid shape or values")
    return path, digest, seed


def _seed_vector(
    problem: SecondOrderStreakTargetProblem,
    seed: dict[str, Any],
    streamwise_mode: int,
    spanwise_mode: int,
) -> np.ndarray:
    if seed["streamwise_mode"] != streamwise_mode:
        raise ValueError("initial seed streamwise_mode does not match")
    if seed["spanwise_mode"] != spanwise_mode:
        raise ValueError("initial seed spanwise_mode does not match")
    if not np.isclose(
        seed["scale"],
        problem.model.discretization.scale,
        rtol=0.0,
        atol=1e-14,
    ):
        raise ValueError("initial seed Hermite scale does not match")
    count = problem.model.discretization.hermite_modes
    positive = np.asarray(seed["positive_oblique"], dtype=complex)[:, :count]
    return problem.sphere.vector_from_positive(positive)


def _gradient_audit(
    problem: SecondOrderStreakTargetProblem,
    vector: np.ndarray,
    evaluation: StreakTargetEvaluation,
    step: float,
) -> dict[str, float]:
    if evaluation.gradient is None:
        raise RuntimeError("gradient audit requires a gradient")
    gradient = evaluation.gradient
    norm = float(np.linalg.norm(gradient))
    if norm == 0.0:
        direction = np.zeros_like(vector)
        direction[0] = 1.0
    else:
        direction = gradient / norm
    plus = problem.evaluate(vector + step * direction, with_gradient=False)
    minus = problem.evaluate(vector - step * direction, with_gradient=False)
    centered = (plus.log_streak_energy - minus.log_streak_energy) / (2.0 * step)
    tangent = float(np.dot(gradient, direction))
    unit = problem.sphere.normalize_real_vector(vector)
    phase = _phase_direction(unit)
    return {
        "gradient_audit_step": step,
        "gradient_directional_tangent": tangent,
        "gradient_directional_centered": float(centered),
        "gradient_directional_absolute_error": abs(tangent - centered),
        "gradient_directional_relative_error": abs(tangent - centered)
        / max(abs(tangent), abs(centered), 1e-12),
        "radial_gradient_defect": abs(float(np.dot(unit, gradient)))
        / max(norm, 1e-300),
        "phase_gradient_defect": abs(float(np.dot(phase, gradient)))
        / max(norm, 1e-300),
        "projected_gradient_norm": norm,
    }


def run_rnl_finite_time_optimization(
    config: dict[str, Any], repository_root: Path
) -> Path:
    """Optimize a fixed-time second-order beta=+-2 streak response."""
    nu = float(config.get("nu"))
    if not np.isfinite(nu) or nu <= 0.0:
        raise ValueError("nu must be finite and positive")
    streamwise_mode = _nonzero_integer(
        config.get("streamwise_mode"), "streamwise_mode"
    )
    spanwise_mode = _nonzero_integer(
        config.get("spanwise_mode"), "spanwise_mode"
    )
    target_time_factor = float(config.get("target_time_factor"))
    if not np.isfinite(target_time_factor) or target_time_factor <= 0.0:
        raise ValueError("target_time_factor must be finite and positive")
    target_kind = str(config.get("target_kind", "roll_lift_up_streak"))
    if target_kind not in {
        "roll_lift_up_streak",
        "total_beta_doubled_streak",
    }:
        raise ValueError("unsupported target_kind")
    random_seed = _integer(config.get("random_seed", 0), "random_seed")
    tail_modes = _integer(
        config.get("tail_modes", 4), "tail_modes", minimum=1
    )
    audit_step = float(config.get("gradient_audit_step", 1e-5))
    if not np.isfinite(audit_step) or audit_step <= 0.0:
        raise ValueError("gradient_audit_step must be finite and positive")
    relative_tolerance = float(config.get("ode_relative_tolerance", 1e-9))
    absolute_tolerance = float(config.get("ode_absolute_tolerance", 1e-12))
    levels_raw = config.get("levels")
    transfers_raw = config.get("transfer_discretizations", [])
    if not isinstance(levels_raw, list) or not levels_raw:
        raise ValueError("levels must be a nonempty list")
    if not isinstance(transfers_raw, list):
        raise ValueError("transfer_discretizations must be a list")
    levels: list[tuple[HermiteFourierDiscretization, int, int]] = []
    previous_modes = 0
    scale: float | None = None
    for raw in levels_raw:
        if not isinstance(raw, dict):
            raise ValueError("each optimization level must be a mapping")
        discretization = _discretization(raw)
        if discretization.hermite_modes > 16:
            raise ValueError(
                "batched-tangent optimization levels are limited to 16 Hermite modes"
            )
        if discretization.hermite_modes <= previous_modes:
            raise ValueError("optimization Hermite levels must strictly increase")
        if scale is None:
            scale = discretization.scale
        elif discretization.scale != scale:
            raise ValueError("all discretizations must use the same scale")
        previous_modes = discretization.hermite_modes
        levels.append(
            (
                discretization,
                _integer(raw.get("random_restarts", 0), "random_restarts"),
                _integer(
                    raw.get("max_iterations", 50),
                    "max_iterations",
                    minimum=1,
                ),
            )
        )
    transfer_discretizations = [_discretization(raw) for raw in transfers_raw]
    for discretization in transfer_discretizations:
        if discretization.hermite_modes <= previous_modes:
            raise ValueError(
                "transfer Hermite modes must increase beyond optimization levels"
            )
        if discretization.scale != scale:
            raise ValueError("all discretizations must use the same scale")
        previous_modes = discretization.hermite_modes

    configured_seed_path = config.get("initial_seed_path")
    seed_path, seed_sha256, saved_seed = _load_seed(
        configured_seed_path, repository_root
    )
    run_config = {key: value for key, value in config.items() if key != "output_root"}
    if seed_sha256 is not None:
        run_config["initial_seed_sha256"] = seed_sha256
    metadata = build_metadata(repository_root, run_config)
    output_root = Path(config.get("output_root", "results"))
    if not output_root.is_absolute():
        output_root = repository_root / output_root
    directory = prepare_run_directory(
        output_root,
        "rnl_finite_time_optimization",
        run_config,
        source_tree_sha256=str(metadata["source_tree_sha256"]),
    )

    alpha = 2.0 * np.pi * streamwise_mode
    enhanced_dissipation_time = (nu * alpha**2) ** (-1.0 / 3.0)
    target_time = target_time_factor * enhanced_dissipation_time
    rng = np.random.default_rng(random_seed)
    optimization_rows: list[dict[str, Any]] = []
    level_rows: list[dict[str, Any]] = []
    positive: ComplexArray | None = None
    best_vector: np.ndarray | None = None
    final_problem: SecondOrderStreakTargetProblem | None = None
    final_evaluation: StreakTargetEvaluation | None = None
    for level_index, (
        discretization,
        random_restarts,
        max_iterations,
    ) in enumerate(levels):
        problem = SecondOrderStreakTargetProblem(
            nu=nu,
            streamwise_mode=streamwise_mode,
            spanwise_mode=spanwise_mode,
            target_time=target_time,
            discretization=discretization,
            target_kind=target_kind,
            tail_modes=tail_modes,
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
        )
        starts: list[tuple[str, np.ndarray]] = [
            ("gaussian", problem.sphere.gaussian_vector())
        ]
        if saved_seed is not None:
            starts.append(
                (
                    "saved",
                    _seed_vector(
                        problem,
                        saved_seed,
                        streamwise_mode,
                        spanwise_mode,
                    ),
                )
            )
        if positive is not None:
            starts.append(
                ("transferred", problem.sphere.vector_from_positive(positive))
            )
        for restart in range(random_restarts):
            starts.append(
                (
                    f"random_{restart}",
                    problem.sphere.normalize_real_vector(
                        rng.normal(size=problem.real_dimension)
                    ),
                )
            )

        chosen_log = -np.inf
        chosen_vector: np.ndarray | None = None
        chosen_evaluation: StreakTargetEvaluation | None = None
        for start_kind, initial in starts:
            initial_evaluation = problem.evaluate(initial, with_gradient=False)

            def objective(
                raw: np.ndarray,
                target_problem: SecondOrderStreakTargetProblem = problem,
            ) -> tuple[float, np.ndarray]:
                evaluation = target_problem.evaluate(raw, with_gradient=True)
                if evaluation.gradient is None:
                    raise RuntimeError("batched tangent did not return a gradient")
                return -evaluation.log_streak_energy, -evaluation.gradient

            result = minimize(
                objective,
                initial,
                jac=True,
                method="L-BFGS-B",
                options={
                    "maxiter": max_iterations,
                    "ftol": 1e-12,
                    "gtol": 1e-8,
                    "maxls": 30,
                },
            )
            candidate = problem.sphere.normalize_real_vector(result.x)
            candidate_evaluation = problem.evaluate(candidate, with_gradient=True)
            if (
                candidate_evaluation.log_streak_energy
                < initial_evaluation.log_streak_energy
            ):
                candidate = initial
                candidate_evaluation = problem.evaluate(
                    candidate, with_gradient=True
                )
            optimization_rows.append(
                {
                    "level": level_index,
                    "hermite_modes": discretization.hermite_modes,
                    "start_kind": start_kind,
                    "initial_streak_l2": initial_evaluation.streak_l2,
                    "final_streak_l2": candidate_evaluation.streak_l2,
                    "improvement_over_start": (
                        candidate_evaluation.streak_l2
                        / initial_evaluation.streak_l2
                    ),
                    "optimizer_success": bool(result.success),
                    "optimizer_iterations": int(result.nit),
                    "optimizer_function_evaluations": int(result.nfev),
                    "optimizer_message": str(result.message),
                }
            )
            if candidate_evaluation.log_streak_energy > chosen_log:
                chosen_log = candidate_evaluation.log_streak_energy
                chosen_vector = candidate
                chosen_evaluation = candidate_evaluation
        if chosen_vector is None or chosen_evaluation is None:
            raise RuntimeError("no optimization start was available")
        audit = _gradient_audit(
            problem, chosen_vector, chosen_evaluation, audit_step
        )
        decomposition, _ = problem.response_decomposition(chosen_vector)
        seed_diagnostics = problem.sphere.diagnostics(chosen_vector)
        resolution = problem.resolution_diagnostics(chosen_evaluation.state)
        level_rows.append(
            {
                "level": level_index,
                "hermite_modes": discretization.hermite_modes,
                "fourier_modes": discretization.fourier_modes,
                "scale": discretization.scale,
                "real_dimension": problem.real_dimension,
                "target_kind": target_kind,
                "target_streak_l2": chosen_evaluation.streak_l2,
                "initial_seed_h2": seed_diagnostics.h2,
                "initial_seed_l2": seed_diagnostics.l2,
                "initial_roll_forcing_l2": seed_diagnostics.kappa,
                "initial_seed_relative_divergence": (
                    seed_diagnostics.relative_divergence
                ),
                "initial_seed_tail_fraction": (
                    seed_diagnostics.coefficient_tail_fraction
                ),
                "initial_seed_h2_output_tail_fraction": (
                    seed_diagnostics.h2_output_tail_fraction
                ),
                "initial_roll_forcing_tail_fraction": (
                    seed_diagnostics.forcing_tail_fraction
                ),
                **decomposition,
                **resolution,
                **audit,
            }
        )
        best_vector = chosen_vector
        final_problem = problem
        final_evaluation = chosen_evaluation
        positive = problem.sphere.wave_from_vector(chosen_vector)[
            problem.sphere.positive_index
        ]

    if (
        positive is None
        or best_vector is None
        or final_problem is None
        or final_evaluation is None
    ):
        raise RuntimeError("optimization levels produced no seed")

    transfer_rows: list[dict[str, Any]] = []
    finest_problem = final_problem
    finest_vector = best_vector
    for transfer_index, discretization in enumerate(transfer_discretizations):
        problem = SecondOrderStreakTargetProblem(
            nu=nu,
            streamwise_mode=streamwise_mode,
            spanwise_mode=spanwise_mode,
            target_time=target_time,
            discretization=discretization,
            target_kind=target_kind,
            tail_modes=tail_modes,
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
        )
        vector = problem.sphere.vector_from_positive(positive)
        evaluation = problem.evaluate(vector, with_gradient=False)
        decomposition, _ = problem.response_decomposition(vector)
        diagnostics = problem.sphere.diagnostics(vector)
        resolution = problem.resolution_diagnostics(evaluation.state)
        transfer_rows.append(
            {
                "transfer": transfer_index,
                "hermite_modes": discretization.hermite_modes,
                "fourier_modes": discretization.fourier_modes,
                "scale": discretization.scale,
                "target_streak_l2": evaluation.streak_l2,
                "initial_seed_h2": diagnostics.h2,
                "initial_seed_l2": diagnostics.l2,
                "initial_roll_forcing_l2": diagnostics.kappa,
                "initial_seed_relative_divergence": (
                    diagnostics.relative_divergence
                ),
                "initial_seed_tail_fraction": (
                    diagnostics.coefficient_tail_fraction
                ),
                "initial_seed_h2_output_tail_fraction": (
                    diagnostics.h2_output_tail_fraction
                ),
                "initial_roll_forcing_tail_fraction": (
                    diagnostics.forcing_tail_fraction
                ),
                **decomposition,
                **resolution,
            }
        )
        finest_problem = problem
        finest_vector = vector

    final_wave = final_problem.sphere.wave_from_vector(best_vector)
    np.savez_compressed(
        directory / "seed.npz",
        positive_oblique=positive,
        unit_wave=final_wave,
        z_mode_numbers=final_problem.model.discretization.z_mode_numbers,
        streamwise_wavenumber=np.array([final_problem.model.alpha]),
        streamwise_mode=np.array([streamwise_mode]),
        spanwise_mode=np.array([spanwise_mode]),
        hermite_modes=np.array(
            [final_problem.model.discretization.hermite_modes]
        ),
        fourier_modes=np.array(
            [final_problem.model.discretization.fourier_modes]
        ),
        scale=np.array([final_problem.model.discretization.scale]),
        target_kind=np.array([target_kind]),
        target_time=np.array([target_time]),
    )
    finest_wave = finest_problem.sphere.wave_from_vector(finest_vector)
    np.savez_compressed(
        directory / "finest_seed.npz",
        positive_oblique=finest_wave[finest_problem.sphere.positive_index],
        unit_wave=finest_wave,
        z_mode_numbers=finest_problem.model.discretization.z_mode_numbers,
        streamwise_wavenumber=np.array([finest_problem.model.alpha]),
        streamwise_mode=np.array([streamwise_mode]),
        spanwise_mode=np.array([spanwise_mode]),
        hermite_modes=np.array(
            [finest_problem.model.discretization.hermite_modes]
        ),
        fourier_modes=np.array(
            [finest_problem.model.discretization.fourier_modes]
        ),
        scale=np.array([finest_problem.model.discretization.scale]),
        source_optimized_hermite_modes=np.array(
            [final_problem.model.discretization.hermite_modes]
        ),
        target_kind=np.array([target_kind]),
        target_time=np.array([target_time]),
    )
    final_decomposition, final_states = final_problem.response_decomposition(
        best_vector
    )
    np.savez_compressed(
        directory / "target_states.npz",
        total_mean=final_states["total"].mean,
        direct_mean=final_states["direct"].mean,
        roll_mean=final_states["roll"].mean,
        wave=final_states["total"].wave,
        z_mode_numbers=final_problem.model.discretization.z_mode_numbers,
        target_indices=final_problem.target_indices,
    )
    write_csv(
        directory / "optimizations.csv",
        optimization_rows,
        tuple(optimization_rows[0]),
    )
    write_csv(directory / "levels.csv", level_rows, tuple(level_rows[0]))
    if transfer_rows:
        write_csv(
            directory / "transfers.csv",
            transfer_rows,
            tuple(transfer_rows[0]),
        )
    finest = transfer_rows[-1] if transfer_rows else level_rows[-1]
    write_json(
        directory / "summary.json",
        {
            "evidence_level": (
                "finite-dimensional attained lower bound from a local search "
                "of a second-order weakly nonlinear fixed-time objective"
            ),
            "local_optimality": (
                "only a multistart local-search candidate; optimizer status and "
                "the projected-gradient residual are reported at every level"
            ),
            "global_optimality": (
                "not claimed; deterministic Gaussian, saved-seed, transfer, "
                "and configured random multistarts only"
            ),
            "conjecture_status": (
                "not tested: this fixed-time second-order local objective does "
                "not establish finite-amplitude RNL growth, late wave regrowth, "
                "or an H2 transition upper bound"
            ),
            "model_scope": (
                "q1 evolves linearly about zero mean; U2 retains linear mean "
                "viscosity/lift-up and quadratic q1 Reynolds forcing only"
            ),
            "excluded_effects": (
                "mean self-advection, U2-to-q1 feedback, finite-amplitude "
                "RNL dynamics, peak-time optimization, and higher streamwise modes"
            ),
            "objective": (
                "log squared L2 norm of beta=+-2 streamwise U2 at one target time"
            ),
            "target_kind": target_kind,
            "target_time": target_time,
            "target_time_enhanced_dissipation_units": target_time_factor,
            "nu": nu,
            "streamwise_mode": streamwise_mode,
            "spanwise_mode": spanwise_mode,
            "tail_modes": tail_modes,
            "normalization": (
                "unit exact-H2 first-order beta reflection pair; reported U2 "
                "is the unit-amplitude second-order coefficient"
            ),
            "symmetry": (
                "q_-beta = diag(1,1,-1) q_+beta without conjugation"
            ),
            "optimized_seed_file": "seed.npz",
            "optimized_seed_hermite_modes": (
                final_problem.model.discretization.hermite_modes
            ),
            "finest_transferred_seed_file": "finest_seed.npz",
            "finest_transferred_seed_hermite_modes": (
                finest_problem.model.discretization.hermite_modes
            ),
            "target_states_file": "target_states.npz",
            "initial_seed_path": (
                str(configured_seed_path) if seed_path is not None else None
            ),
            "initial_seed_sha256": seed_sha256,
            "final_optimized_target_streak_l2": (
                final_evaluation.streak_l2
            ),
            "finest_transferred_target_streak_l2": finest[
                "target_streak_l2"
            ],
            "final_to_finest_relative_drift": abs(
                float(finest["target_streak_l2"])
                / final_evaluation.streak_l2
                - 1.0
            ),
            "response_decomposition": final_decomposition,
            "all_levels": level_rows,
            "transfers": transfer_rows,
        },
    )
    write_json(directory / "metadata.json", metadata)
    return directory.resolve()
