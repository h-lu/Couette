"""Time-ordered pure-streak propagation along a reachable slow orbit."""

from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import expm, svdvals

from couette.diagnostics.nonmodal import weighted_operator_svd
from couette.diagnostics.time_ordered import (
    exponential_midpoint,
    gauss_magnus4,
    relative_propagator_difference,
)
from couette.io import build_metadata, prepare_run_directory, write_csv, write_json
from couette.models.frozen_streak import (
    FrozenStreakOperator,
    FrozenStreakParameters,
    ReachableOrbitWaveOperator,
    lift_coefficients,
)
from couette.models.reachable_streak import (
    ReachableStreakParameters,
    ReachableStreakTrajectory,
    generate_reachable_streak,
)
from couette.numerics.hermite import ComplexArray, HermiteFourierDiscretization


def _discretization(config: dict[str, Any]) -> HermiteFourierDiscretization:
    return HermiteFourierDiscretization(
        hermite_modes=int(config["hermite_modes"]),
        fourier_modes=int(config["fourier_modes"]),
        scale=float(config.get("scale", 1.0)),
        quadrature_order=(
            None
            if config.get("quadrature_order") is None
            else int(config["quadrature_order"])
        ),
        z_points=None if config.get("z_points") is None else int(config["z_points"]),
    )


def _overlap(left: ComplexArray, right: ComplexArray) -> float:
    return float(
        abs(np.vdot(left, right))
        / max(np.linalg.norm(left) * np.linalg.norm(right), 1e-300)
    )


def _lift_reduced(
    vector: ComplexArray,
    source_operator: FrozenStreakOperator,
    target_operator: FrozenStreakOperator,
) -> ComplexArray:
    source = source_operator.discretization
    target = target_operator.discretization
    full = source_operator.null_basis() @ vector
    tensor = full.reshape(source.mode_count, 3, source.hermite_modes)
    lifted = lift_coefficients(tensor, source, target, 3)
    projected = target_operator.project(lifted).ravel()
    return np.asarray(
        target_operator.null_basis().conj().T @ projected, dtype=complex
    )


def _profile_difference(
    base: ComplexArray,
    refined: ComplexArray,
    base_discretization: HermiteFourierDiscretization,
    refined_discretization: HermiteFourierDiscretization,
) -> float:
    lifted = lift_coefficients(
        base.T[:, None, :], base_discretization, refined_discretization, 1
    )[:, 0, :].T
    return float(
        np.linalg.norm(refined - lifted)
        / max(np.linalg.norm(refined), 1e-300)
    )


def _streak(
    trajectory: ReachableStreakTrajectory, slow_time: float
) -> ComplexArray:
    return trajectory.evaluate(slow_time)[2]


class _SlowGenerator:
    """Cache ``A_nu,S(tau)/nu`` on the nodes requested by an integrator."""

    def __init__(
        self,
        parameters: FrozenStreakParameters,
        discretization: HermiteFourierDiscretization,
        trajectory: ReachableStreakTrajectory,
        include_roll: bool,
    ) -> None:
        self.parameters = parameters
        self.discretization = discretization
        self.trajectory = trajectory
        self.include_roll = include_roll
        self.cache: dict[float, ComplexArray] = {}

    def __call__(self, slow_time: float) -> ComplexArray:
        key = float(slow_time)
        if key not in self.cache:
            roll_y, roll_z, streak = self.trajectory.evaluate(key)
            operator = (
                ReachableOrbitWaveOperator(
                    self.parameters,
                    self.discretization,
                    streak,
                    roll_y,
                    roll_z,
                )
                if self.include_roll
                else FrozenStreakOperator(
                    self.parameters,
                    self.discretization,
                    streak,
                )
            )
            self.cache[key] = (
                operator.reduced_matrix() / self.parameters.nu
            )
        return self.cache[key]


def run_time_ordered_streak(
    config: dict[str, Any], repository_root: Path
) -> Path:
    """Compute pure-streak time ordering in slow time ``tau=nu*t``."""
    run_config = {key: value for key, value in config.items() if key != "output_root"}
    metadata = build_metadata(repository_root, run_config)
    output_root = Path(config.get("output_root", "results"))
    if not output_root.is_absolute():
        output_root = repository_root / output_root
    directory = prepare_run_directory(
        output_root,
        "time_ordered_streak",
        run_config,
        source_tree_sha256=str(metadata["source_tree_sha256"]),
    )

    base_discretization = _discretization(dict(config["base_discretization"]))
    refined_discretization = _discretization(
        dict(config["refined_discretization"])
    )
    if base_discretization.scale != refined_discretization.scale:
        raise ValueError("nested trajectory comparison requires identical scales")
    start = float(config["slow_time_start"])
    if not np.isfinite(start) or start < 0.0:
        raise ValueError("slow_time_start must be finite and nonnegative")
    raw_checkpoints = config.get("slow_time_checkpoints")
    checkpoints: np.ndarray | None
    if raw_checkpoints is None:
        checkpoints = None
        time_factors = np.unique(
            np.asarray(config["elapsed_tau_ed_factors"], dtype=float)
        )
        if (
            time_factors.size < 2
            or time_factors[0] != 0.0
            or np.any(time_factors < 0)
        ):
            raise ValueError("elapsed_tau_ed_factors must start at zero")
    else:
        checkpoints = np.unique(np.asarray(raw_checkpoints, dtype=float))
        if (
            checkpoints.size < 2
            or not np.isclose(checkpoints[0], start)
            or np.any(checkpoints < start)
        ):
            raise ValueError("slow_time_checkpoints must start at slow_time_start")
        time_factors = np.array([], dtype=float)
    raw_nus = config.get("nus")
    if not isinstance(raw_nus, list) or not raw_nus:
        raise ValueError("nus must be a nonempty list")
    nus = np.asarray(raw_nus, dtype=float)
    if np.any(nus <= 0) or not np.all(np.isfinite(nus)):
        raise ValueError("nus must be finite and positive")
    streamwise_mode = int(config["streamwise_mode"])
    if streamwise_mode == 0:
        raise ValueError("streamwise_mode must be nonzero")
    alpha = 2.0 * np.pi * streamwise_mode
    tau_ed_values = nus ** (2.0 / 3.0) / abs(alpha) ** (2.0 / 3.0)
    maximum_slow_time = (
        float(checkpoints[-1])
        if checkpoints is not None
        else start + float(time_factors[-1] * np.max(tau_ed_values))
    )
    orbit_options = {
        "slow_time": maximum_slow_time,
        "roll_mode": int(config.get("roll_mode", 1)),
        "amplitude": float(config.get("amplitude", 1.0)),
        "initial_width": float(config.get("initial_width", base_discretization.scale)),
        "relative_tolerance": float(config.get("ode_relative_tolerance", 1e-9)),
        "absolute_tolerance": float(config.get("ode_absolute_tolerance", 1e-11)),
    }
    base_orbit = generate_reachable_streak(
        ReachableStreakParameters(
            discretization=base_discretization, **orbit_options
        )
    )
    refined_orbit = generate_reachable_streak(
        ReachableStreakParameters(
            discretization=refined_discretization, **orbit_options
        )
    )
    np.savez_compressed(
        directory / "trajectory_endpoints.npz",
        base_start=_streak(base_orbit.trajectory, start),
        base_end=base_orbit.streak,
        refined_start=_streak(refined_orbit.trajectory, start),
        refined_end=refined_orbit.streak,
    )

    steps_per_tau_ed = int(config.get("magnus_steps_per_tau_ed", 8))
    if steps_per_tau_ed < 1:
        raise ValueError("magnus_steps_per_tau_ed must be positive")
    step_log_tolerance = float(config.get("step_log_gain_tolerance", 0.02))
    midpoint_log_tolerance = float(config.get("midpoint_log_gain_tolerance", 0.05))
    refinement_log_tolerance = float(
        config.get("refinement_log_gain_tolerance", 0.1)
    )
    transfer_tolerance = float(config.get("transfer_efficiency_tolerance", 0.8))
    overlap_tolerance = float(config.get("final_overlap_tolerance", 0.8))
    profile_tolerance = float(config.get("profile_refinement_tolerance", 0.05))
    include_full_orbit = bool(config.get("include_full_orbit", True))

    rows: list[dict[str, Any]] = []
    validations: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    optimal_initial: list[ComplexArray] = []
    optimal_final: list[ComplexArray] = []
    for nu, tau_ed in zip(nus, tau_ed_values, strict=True):
        parameters = FrozenStreakParameters(float(nu), streamwise_mode)
        base_start_roll_y, base_start_roll_z, base_start_streak = (
            base_orbit.trajectory.evaluate(start)
        )
        _, _, refined_start_streak = refined_orbit.trajectory.evaluate(start)
        base_start_operator = FrozenStreakOperator(
            parameters,
            base_discretization,
            base_start_streak,
        )
        refined_start_operator = FrozenStreakOperator(
            parameters,
            refined_discretization,
            refined_start_streak,
        )
        base_primary_start_operator = (
            ReachableOrbitWaveOperator(
                parameters,
                base_discretization,
                base_start_streak,
                base_start_roll_y,
                base_start_roll_z,
            )
            if include_full_orbit
            else base_start_operator
        )
        base_h2_factor = base_start_operator.reduced_h2_factor()
        refined_h2_factor = refined_start_operator.reduced_h2_factor()
        control_operator = FrozenStreakOperator(
            parameters,
            base_discretization,
            np.zeros_like(base_start_operator.streak),
        )
        control_matrix = control_operator.reduced_matrix()
        control_h2_factor = control_operator.reduced_h2_factor()
        base_generator = _SlowGenerator(
            parameters,
            base_discretization,
            base_orbit.trajectory,
            include_full_orbit,
        )
        refined_generator = _SlowGenerator(
            parameters,
            refined_discretization,
            refined_orbit.trajectory,
            include_full_orbit,
        )
        pure_streak_generator = _SlowGenerator(
            parameters,
            base_discretization,
            base_orbit.trajectory,
            False,
        )

        nu_rows: list[dict[str, Any]] = []
        nu_peaks: list[tuple[float, Any, ComplexArray]] = []
        elapsed_pairs = (
            [
                (float((checkpoint - start) / tau_ed), float(checkpoint - start))
                for checkpoint in checkpoints
            ]
            if checkpoints is not None
            else [(float(factor), float(factor * tau_ed)) for factor in time_factors]
        )
        for factor, elapsed_tau in elapsed_pairs:
            end = start + elapsed_tau
            if factor == 0.0:
                base_dimension = base_start_operator.reduced_dimension
                refined_dimension = refined_start_operator.reduced_dimension
                base_propagator = np.eye(base_dimension, dtype=complex)
                refined_propagator = np.eye(refined_dimension, dtype=complex)
                fine_propagator = base_propagator
                midpoint_propagator = base_propagator
                pure_streak_propagator = base_propagator
                steps = 0
            else:
                steps = max(1, int(np.ceil(float(factor) * steps_per_tau_ed)))
                base_propagator = gauss_magnus4(
                    base_generator, start, end, steps
                ).propagator
                fine_propagator = gauss_magnus4(
                    base_generator, start, end, 2 * steps
                ).propagator
                midpoint_propagator = exponential_midpoint(
                    base_generator, start, end, 2 * steps
                ).propagator
                refined_propagator = gauss_magnus4(
                    refined_generator, start, end, 2 * steps
                ).propagator
                pure_streak_propagator = gauss_magnus4(
                    pure_streak_generator, start, end, 2 * steps
                ).propagator
            base_peak = weighted_operator_svd(base_propagator, base_h2_factor)
            fine_peak = weighted_operator_svd(fine_propagator, base_h2_factor)
            midpoint_peak = weighted_operator_svd(
                midpoint_propagator, base_h2_factor
            )
            refined_peak = weighted_operator_svd(
                refined_propagator, refined_h2_factor
            )
            control_propagator = expm(elapsed_tau * control_matrix / float(nu))
            control_peak = weighted_operator_svd(
                control_propagator, control_h2_factor
            )
            pure_streak_peak = weighted_operator_svd(
                pure_streak_propagator, base_h2_factor
            )
            start_frozen = expm(
                elapsed_tau
                * base_primary_start_operator.reduced_matrix()
                / float(nu)
            )
            midpoint_roll_y, midpoint_roll_z, midpoint_streak = (
                base_orbit.trajectory.evaluate(start + 0.5 * elapsed_tau)
            )
            midpoint_operator = (
                ReachableOrbitWaveOperator(
                    parameters,
                    base_discretization,
                    midpoint_streak,
                    midpoint_roll_y,
                    midpoint_roll_z,
                )
                if include_full_orbit
                else FrozenStreakOperator(
                    parameters,
                    base_discretization,
                    midpoint_streak,
                )
            )
            midpoint_frozen = expm(
                elapsed_tau * midpoint_operator.reduced_matrix() / float(nu)
            )
            start_frozen_peak = weighted_operator_svd(
                start_frozen, base_h2_factor
            )
            midpoint_frozen_peak = weighted_operator_svd(
                midpoint_frozen, base_h2_factor
            )
            lifted_initial = _lift_reduced(
                fine_peak.initial_vector,
                base_start_operator,
                refined_start_operator,
            )
            lifted_initial /= max(
                np.linalg.norm(refined_h2_factor @ lifted_initial), 1e-300
            )
            transferred = refined_propagator @ lifted_initial
            transfer_gain = float(np.linalg.norm(transferred))
            transfer_efficiency = transfer_gain / max(refined_peak.gain, 1e-300)
            lifted_final = _lift_reduced(
                fine_peak.final_vector,
                base_start_operator,
                refined_start_operator,
            )
            final_overlap = _overlap(
                transferred / max(np.linalg.norm(transferred), 1e-300),
                lifted_final,
            )
            endpoint_profile_difference = _profile_difference(
                _streak(base_orbit.trajectory, end),
                _streak(refined_orbit.trajectory, end),
                base_discretization,
                refined_discretization,
            )
            row = {
                "control_h2_to_l2_gain": control_peak.gain,
                "elapsed_physical_time": elapsed_tau / float(nu),
                "elapsed_tau": elapsed_tau,
                "elapsed_tau_ed_factor": float(factor),
                "endpoint_profile_refinement_difference": (
                    endpoint_profile_difference
                ),
                "final_direction_overlap": final_overlap,
                "frozen_midpoint_h2_to_l2_gain": midpoint_frozen_peak.gain,
                "frozen_start_h2_to_l2_gain": start_frozen_peak.gain,
                "full_vs_pure_log_gain_drift": abs(
                    np.log(fine_peak.gain) - np.log(pure_streak_peak.gain)
                ),
                "h2_to_l2_gain": fine_peak.gain,
                "l2_to_l2_gain": float(svdvals(fine_propagator)[0]),
                "midpoint_log_gain_drift": abs(
                    np.log(midpoint_peak.gain) - np.log(fine_peak.gain)
                ),
                "nu": float(nu),
                "nu_times_h2_to_l2_gain": float(nu) * fine_peak.gain,
                "pure_streak_h2_to_l2_gain": pure_streak_peak.gain,
                "propagator_step_relative_difference": (
                    relative_propagator_difference(
                        base_propagator, fine_propagator
                    )
                ),
                "refined_h2_to_l2_gain": refined_peak.gain,
                "refinement_log_gain_drift": abs(
                    np.log(refined_peak.gain) - np.log(fine_peak.gain)
                ),
                "step_log_gain_drift": abs(
                    np.log(base_peak.gain) - np.log(fine_peak.gain)
                ),
                "steps": steps,
                "streak_control_gain_ratio": fine_peak.gain
                / max(control_peak.gain, 1e-300),
                "transfer_efficiency": transfer_efficiency,
            }
            rows.append(row)
            nu_rows.append(row)
            nu_peaks.append((float(factor), fine_peak, fine_propagator))

        peak_index = int(
            np.argmax([item[1].gain for item in nu_peaks])
        )
        peak_factor, peak, _ = nu_peaks[peak_index]
        peak_row = nu_rows[peak_index]
        peak_on_boundary = peak_index in {0, len(nu_peaks) - 1}
        screened = (
            not peak_on_boundary
            and peak_row["step_log_gain_drift"] <= step_log_tolerance
            and peak_row["midpoint_log_gain_drift"] <= midpoint_log_tolerance
            and peak_row["refinement_log_gain_drift"]
            <= refinement_log_tolerance
            and peak_row["transfer_efficiency"] >= transfer_tolerance
            and peak_row["final_direction_overlap"] >= overlap_tolerance
            and peak_row["endpoint_profile_refinement_difference"]
            <= profile_tolerance
            and peak.primal_residual <= 1e-10
            and peak.adjoint_residual <= 1e-10
        )
        validations.append(
            {
                "final_direction_overlap": peak_row["final_direction_overlap"],
                "full_vs_pure_log_gain_drift": peak_row[
                    "full_vs_pure_log_gain_drift"
                ],
                "initial_roll_h2": base_orbit.diagnostics["initial_roll_h2"],
                "midpoint_log_gain_drift": peak_row["midpoint_log_gain_drift"],
                "nu": float(nu),
                "peak_adjoint_residual": peak.adjoint_residual,
                "peak_input_norm_defect": peak.input_norm_defect,
                "peak_on_time_boundary": peak_on_boundary,
                "peak_primal_residual": peak.primal_residual,
                "peak_singular_separation": peak.singular_separation,
                "profile_refinement_difference": peak_row[
                    "endpoint_profile_refinement_difference"
                ],
                "propagator_step_relative_difference": peak_row[
                    "propagator_step_relative_difference"
                ],
                "refinement_log_gain_drift": peak_row[
                    "refinement_log_gain_drift"
                ],
                "status": (
                    (
                        "screened_discrete_full_orbit_candidate"
                        if include_full_orbit
                        else "screened_discrete_pure_streak_candidate"
                    )
                    if screened
                    else "raw_time_ordered_candidate"
                ),
                "step_log_gain_drift": peak_row["step_log_gain_drift"],
                "transfer_efficiency": peak_row["transfer_efficiency"],
            }
        )
        summaries.append(
            {
                "frozen_start_gain_at_dynamic_peak_time": peak_row[
                    "frozen_start_h2_to_l2_gain"
                ],
                "full_vs_pure_log_gain_drift": peak_row[
                    "full_vs_pure_log_gain_drift"
                ],
                "initial_roll_h2": base_orbit.diagnostics["initial_roll_h2"],
                "nu": float(nu),
                "nu_times_peak_h2_to_l2_gain": float(nu) * peak.gain,
                "peak_elapsed_physical_time": (
                    peak_factor * float(tau_ed) / float(nu)
                ),
                "peak_elapsed_tau": peak_factor * float(tau_ed),
                "peak_elapsed_tau_ed_factor": peak_factor,
                "peak_h2_to_l2_gain": peak.gain,
                "pure_streak_gain_at_dynamic_peak_time": peak_row[
                    "pure_streak_h2_to_l2_gain"
                ],
                "streak_control_gain_ratio": peak_row[
                    "streak_control_gain_ratio"
                ],
            }
        )
        optimal_initial.append(peak.initial_vector)
        optimal_final.append(peak.final_vector)

    write_csv(
        directory / "gain.csv",
        rows,
        (
            "nu",
            "elapsed_tau_ed_factor",
            "elapsed_tau",
            "elapsed_physical_time",
            "steps",
            "h2_to_l2_gain",
            "nu_times_h2_to_l2_gain",
            "l2_to_l2_gain",
            "control_h2_to_l2_gain",
            "pure_streak_h2_to_l2_gain",
            "full_vs_pure_log_gain_drift",
            "streak_control_gain_ratio",
            "frozen_start_h2_to_l2_gain",
            "frozen_midpoint_h2_to_l2_gain",
            "step_log_gain_drift",
            "midpoint_log_gain_drift",
            "propagator_step_relative_difference",
            "refined_h2_to_l2_gain",
            "refinement_log_gain_drift",
            "transfer_efficiency",
            "final_direction_overlap",
            "endpoint_profile_refinement_difference",
        ),
    )
    write_json(directory / "validation.json", {"entries": validations})
    np.savez_compressed(
        directory / "optimal_vectors.npz",
        nus=nus,
        initial=np.asarray(optimal_initial),
        final=np.asarray(optimal_final),
    )
    write_json(
        directory / "summary.json",
        {
            "entries": summaries,
            "evidence_level": (
                "finite-dimensional time-ordered full-orbit candidate"
                if include_full_orbit
                else "finite-dimensional time-ordered pure-streak candidate"
            ),
            "included_reachable_roll": include_full_orbit,
            "statuses": [entry["status"] for entry in validations],
            "validated_full_orbit_linear_regrowth": False,
            "validated_linear_dynamic_pde_regrowth": False,
            "validated_nonlinear_breakdown": False,
            "warning": (
                "Time ordering remains finite-dimensional and omits "
                "infinite-dimensional tails and nonlinear feedback."
            ),
        },
    )
    write_json(
        directory / "discretization.json",
        {
            "base": {
                "fourier_modes": base_discretization.fourier_modes,
                "hermite_modes": base_discretization.hermite_modes,
                "scale": base_discretization.scale,
            },
            "divergence_constraint": "conforming Hermite N to N+1",
            "input_norm": "H2=||(I-Delta)q||_2 with N+2 Hermite overflow",
            "output_norm": "L2",
            "refined": {
                "fourier_modes": refined_discretization.fourier_modes,
                "hermite_modes": refined_discretization.hermite_modes,
                "scale": refined_discretization.scale,
            },
            "slow_time_equation": (
                "dU/dtau=(A_nu,S(tau)/nu-C_roll(tau))U"
                if include_full_orbit
                else "dU/dtau=(A_nu,S(tau)/nu)U"
            ),
        },
    )
    write_json(directory / "metadata.json", metadata)
    return directory.resolve()
