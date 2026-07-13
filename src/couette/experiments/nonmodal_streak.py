"""Resolvent and finite-time growth diagnostics for a reachable streak."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import expm

from couette.diagnostics.nonmodal import (
    matrix_nonnormality,
    resolvent_scan,
    transient_growth_scan,
    weighted_transient_growth_scan,
)
from couette.io import build_metadata, prepare_run_directory, write_csv, write_json
from couette.models.enhanced_dissipation import (
    ShearingWaveModel,
    ShearingWaveParameters,
)
from couette.models.frozen_streak import (
    FrozenStreakOperator,
    FrozenStreakParameters,
    lift_coefficients,
    reproject_coefficients,
)
from couette.models.reachable_streak import (
    ReachableStreakParameters,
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


def _lift_reduced_vector(
    vector: ComplexArray,
    source_operator: FrozenStreakOperator,
    target_operator: FrozenStreakOperator,
) -> ComplexArray:
    reduced = _lift_reduced_raw(vector, source_operator, target_operator)
    norm = np.linalg.norm(reduced)
    if norm == 0:
        raise RuntimeError("lifted reduced vector vanished")
    return np.asarray(reduced / norm, dtype=complex)


def _lift_reduced_raw(
    vector: ComplexArray,
    source_operator: FrozenStreakOperator,
    target_operator: FrozenStreakOperator,
) -> ComplexArray:
    lifted = _lift_full_coefficients(vector, source_operator, target_operator)
    projected = target_operator.project(lifted).ravel()
    reduced = target_operator.null_basis().conj().T @ projected
    return np.asarray(reduced, dtype=complex)


def _lift_full_coefficients(
    vector: ComplexArray,
    source_operator: FrozenStreakOperator,
    target_operator: FrozenStreakOperator,
) -> ComplexArray:
    source = source_operator.discretization
    target = target_operator.discretization
    full = source_operator.null_basis() @ vector
    tensor = full.reshape(source.mode_count, 3, source.hermite_modes)
    lifted = lift_coefficients(tensor, source, target, 3)
    return np.asarray(lifted, dtype=complex)


def _reproject_reduced_raw(
    vector: ComplexArray,
    source_operator: FrozenStreakOperator,
    target_operator: FrozenStreakOperator,
) -> ComplexArray:
    source = source_operator.discretization
    target = target_operator.discretization
    full = source_operator.null_basis() @ vector
    tensor = full.reshape(source.mode_count, 3, source.hermite_modes)
    reprojected = reproject_coefficients(tensor, source, target, 3)
    projected = target_operator.project(reprojected).ravel()
    reduced = target_operator.null_basis().conj().T @ projected
    return np.asarray(reduced, dtype=complex)


def _reproject_reduced_vector(
    vector: ComplexArray,
    source_operator: FrozenStreakOperator,
    target_operator: FrozenStreakOperator,
) -> ComplexArray:
    reduced = _reproject_reduced_raw(vector, source_operator, target_operator)
    norm = np.linalg.norm(reduced)
    if norm == 0:
        raise RuntimeError("reprojected reduced vector vanished")
    return np.asarray(reduced / norm, dtype=complex)


def _overlap(left: ComplexArray, right: ComplexArray) -> float:
    return float(
        abs(np.vdot(left, right))
        / max(np.linalg.norm(left) * np.linalg.norm(right), 1e-300)
    )


def _factored_norm(vector: ComplexArray, factor: ComplexArray) -> float:
    return float(np.linalg.norm(factor @ vector))


def _factored_overlap(
    left: ComplexArray, right: ComplexArray, factor: ComplexArray
) -> float:
    factored_left = factor @ left
    factored_right = factor @ right
    return _overlap(factored_left, factored_right)


def run_nonmodal_streak(config: dict[str, Any], repository_root: Path) -> Path:
    """Run fixed-shift resolvent and frozen-propagator diagnostics."""
    run_config = {key: value for key, value in config.items() if key != "output_root"}
    metadata = build_metadata(repository_root, run_config)
    output_root = Path(config.get("output_root", "results"))
    if not output_root.is_absolute():
        output_root = repository_root / output_root
    directory = prepare_run_directory(
        output_root,
        "nonmodal_streak",
        run_config,
        source_tree_sha256=str(metadata["source_tree_sha256"]),
    )

    base_discretization = _discretization(dict(config["base_discretization"]))
    refined_discretization = _discretization(
        dict(config["refined_discretization"])
    )
    if base_discretization.scale != refined_discretization.scale:
        raise ValueError("base and refined scales must match for coefficient lifting")
    slow_time = float(config["slow_time"])
    streamwise_mode = int(config["streamwise_mode"])
    if streamwise_mode == 0:
        raise ValueError("streamwise_mode must be nonzero")
    raw_nus = config.get("nus")
    if not isinstance(raw_nus, list) or not raw_nus:
        raise ValueError("nus must be a nonempty list")
    nus = np.asarray(raw_nus, dtype=float)
    if not np.all(np.isfinite(nus)) or np.any(nus <= 0):
        raise ValueError("all nu values must be finite and positive")

    orbit_options = {
        "slow_time": slow_time,
        "roll_mode": int(config.get("roll_mode", 1)),
        "amplitude": float(config.get("amplitude", 1.0)),
        "initial_width": float(
            config.get("initial_width", base_discretization.scale)
        ),
        "relative_tolerance": float(config.get("ode_relative_tolerance", 1e-9)),
        "absolute_tolerance": float(config.get("ode_absolute_tolerance", 1e-11)),
    }
    base_snapshot = generate_reachable_streak(
        ReachableStreakParameters(
            discretization=base_discretization, **orbit_options
        )
    )
    refined_snapshot = generate_reachable_streak(
        ReachableStreakParameters(
            discretization=refined_discretization, **orbit_options
        )
    )
    lifted_profile = lift_coefficients(
        base_snapshot.streak.T[:, None, :],
        base_discretization,
        refined_discretization,
        1,
    )[:, 0, :].T
    profile_difference = float(
        np.linalg.norm(refined_snapshot.streak - lifted_profile)
        / max(np.linalg.norm(refined_snapshot.streak), 1e-300)
    )
    raw_scales = config.get("scale_scan", [base_discretization.scale])
    if not isinstance(raw_scales, list) or not raw_scales:
        raise ValueError("scale_scan must be a nonempty list")
    scales = [float(value) for value in raw_scales]
    if not all(np.isfinite(value) and value > 0 for value in scales):
        raise ValueError("all scale_scan values must be finite and positive")
    if not any(np.isclose(value, base_discretization.scale) for value in scales):
        scales.append(base_discretization.scale)
    scale_snapshots = []
    for scale in sorted(set(scales)):
        if np.isclose(scale, base_discretization.scale):
            scale_snapshots.append(
                (base_discretization.scale, base_discretization, base_snapshot)
            )
            continue
        scale_discretization = replace(base_discretization, scale=scale)
        scale_snapshot = generate_reachable_streak(
            ReachableStreakParameters(
                discretization=scale_discretization, **orbit_options
            )
        )
        scale_snapshots.append((scale, scale_discretization, scale_snapshot))
    np.savez_compressed(
        directory / "profile.npz",
        base_streak=base_snapshot.streak,
        base_roll_y=base_snapshot.roll_y,
        base_roll_z=base_snapshot.roll_z,
        refined_streak=refined_snapshot.streak,
        refined_roll_y=refined_snapshot.roll_y,
        refined_roll_z=refined_snapshot.roll_z,
    )
    write_json(
        directory / "profile.json",
        {
            "base": base_snapshot.diagnostics,
            "candidate_reachability_only": True,
            "profile_refinement_relative_difference": profile_difference,
            "refined": refined_snapshot.diagnostics,
            "scale_scan": [
                {"diagnostics": snapshot.diagnostics, "scale": scale}
                for scale, _, snapshot in scale_snapshots
            ],
            "slow_time_symbol": "tau_snap",
        },
    )

    eta_factors = np.asarray(config["resolvent_eta_factors"], dtype=float)
    if np.any(eta_factors <= 0) or not np.all(np.isfinite(eta_factors)):
        raise ValueError("resolvent_eta_factors must be finite and positive")
    frequency_max = float(config["resolvent_frequency_max"])
    frequency_points = int(config["resolvent_frequency_points"])
    if frequency_max <= 0 or frequency_points < 3:
        raise ValueError("resolvent frequency grid is invalid")
    frequency_refinement_points = int(
        config.get("resolvent_frequency_refinement_points", 9)
    )
    if frequency_refinement_points < 3:
        raise ValueError("resolvent_frequency_refinement_points must be at least 3")
    time_factors = np.asarray(config["transient_time_factors"], dtype=float)
    if np.any(time_factors < 0) or not np.all(np.isfinite(time_factors)):
        raise ValueError("transient_time_factors must be finite and nonnegative")
    time_refinement_points = int(config.get("transient_time_refinement_points", 9))
    if time_refinement_points < 3:
        raise ValueError("transient_time_refinement_points must be at least 3")
    frozen_slow_window = float(config.get("frozen_slow_window", 0.1))

    gain_log_tolerance = float(config.get("gain_log_drift_tolerance", 0.25))
    frequency_grid_log_tolerance = float(
        config.get("frequency_grid_log_drift_tolerance", 0.05)
    )
    time_grid_log_tolerance = float(
        config.get("time_grid_log_drift_tolerance", 0.05)
    )
    peak_time_factor_tolerance = float(
        config.get("peak_time_factor_drift_tolerance", 0.25)
    )
    vector_overlap_tolerance = float(config.get("vector_overlap_tolerance", 0.5))
    scale_gain_tolerance = float(config.get("scale_log_drift_tolerance", 0.25))
    scale_transfer_tolerance = float(
        config.get("scale_transfer_efficiency_tolerance", 0.5)
    )
    generator_defect_tolerance = float(
        config.get("generator_lift_defect_tolerance", 0.5)
    )
    separation_tolerance = float(config.get("singular_separation_tolerance", 1.1))
    symmetry_tolerance = float(config.get("symmetry_tolerance", 1e-8))
    profile_tolerance = float(config.get("profile_refinement_tolerance", 0.05))

    resolvent_rows: list[dict[str, Any]] = []
    transient_rows: list[dict[str, Any]] = []
    scale_rows: list[dict[str, Any]] = []
    validations: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []
    resolvent_forcing: list[ComplexArray] = []
    resolvent_response: list[ComplexArray] = []
    resolvent_forcing_full: list[ComplexArray] = []
    resolvent_response_full: list[ComplexArray] = []
    transient_initial: list[ComplexArray] = []
    transient_final: list[ComplexArray] = []
    transient_initial_full: list[ComplexArray] = []
    transient_final_full: list[ComplexArray] = []
    h2_transient_initial: list[ComplexArray] = []
    h2_transient_final: list[ComplexArray] = []
    h2_transient_initial_full: list[ComplexArray] = []
    h2_transient_final_full: list[ComplexArray] = []
    summary_entries: list[dict[str, Any]] = []

    alpha = 2.0 * np.pi * streamwise_mode
    frequencies = np.linspace(-frequency_max, frequency_max, frequency_points)
    for nu in nus:
        parameters = FrozenStreakParameters(float(nu), streamwise_mode)
        base_operator = FrozenStreakOperator(
            parameters, base_discretization, base_snapshot.streak
        )
        refined_operator = FrozenStreakOperator(
            parameters, refined_discretization, refined_snapshot.streak
        )
        control_operator = FrozenStreakOperator(
            parameters,
            base_discretization,
            np.zeros_like(base_snapshot.streak),
        )
        base_matrix = base_operator.reduced_matrix()
        refined_matrix = refined_operator.reduced_matrix()
        control_matrix = control_operator.reduced_matrix()
        base_h2_factor = base_operator.reduced_h2_factor()
        refined_h2_factor = refined_operator.reduced_h2_factor()
        control_h2_factor = control_operator.reduced_h2_factor()
        nonnormality = matrix_nonnormality(base_matrix)
        refined_nonnormality = matrix_nonnormality(refined_matrix)
        control_nonnormality = matrix_nonnormality(control_matrix)
        matrix_rows.append(
            {
                "control_spectral_abscissa": control_nonnormality.spectral_abscissa,
                "henrici_departure": nonnormality.henrici_departure,
                "nu": float(nu),
                "numerical_abscissa": nonnormality.numerical_abscissa,
                "refined_numerical_abscissa": (
                    refined_nonnormality.numerical_abscissa
                ),
                "refined_spectral_abscissa": (
                    refined_nonnormality.spectral_abscissa
                ),
                "spectral_abscissa": nonnormality.spectral_abscissa,
                "spectral_abscissa_drift": abs(
                    refined_nonnormality.spectral_abscissa
                    - nonnormality.spectral_abscissa
                ),
            }
        )

        enhanced_rate = (float(nu) * alpha**2) ** (1.0 / 3.0)
        real_shifts = eta_factors * enhanced_rate
        _, coarse_resolvent_peak = resolvent_scan(
            base_matrix, real_shifts, frequencies
        )
        sampled_frequencies = frequencies
        if not coarse_resolvent_peak.on_frequency_boundary:
            peak_frequency_index = int(
                np.argmin(
                    np.abs(frequencies - coarse_resolvent_peak.point.shift.imag)
                )
            )
            local_frequencies = np.linspace(
                frequencies[peak_frequency_index - 1],
                frequencies[peak_frequency_index + 1],
                frequency_refinement_points,
            )
            sampled_frequencies = np.unique(
                np.concatenate((frequencies, local_frequencies))
            )
        base_points, base_peak = resolvent_scan(
            base_matrix, real_shifts, sampled_frequencies
        )
        frequency_grid_log_drift = float(
            abs(
                np.log(base_peak.point.resolvent_norm)
                - np.log(coarse_resolvent_peak.point.resolvent_norm)
            )
        )
        for point in base_points:
            resolvent_rows.append(
                {
                    "eta": point.shift.real,
                    "gain": point.resolvent_norm,
                    "kreiss_value": point.kreiss_value,
                    "nu": float(nu),
                    "numerical_floor": point.numerical_floor,
                    "numerically_resolved": point.numerically_resolved,
                    "omega": point.shift.imag,
                    "sigma_min": point.smallest_singular_value,
                    "singular_separation": point.singular_separation,
                }
            )
        refined_points, refined_peak = resolvent_scan(
            refined_matrix,
            np.array([base_peak.point.shift.real]),
            np.array([base_peak.point.shift.imag]),
        )
        del refined_points
        control_points, control_peak = resolvent_scan(
            control_matrix,
            np.array([base_peak.point.shift.real]),
            np.array([base_peak.point.shift.imag]),
        )
        del control_points
        negative_operator = FrozenStreakOperator(
            FrozenStreakParameters(float(nu), -streamwise_mode),
            base_discretization,
            base_snapshot.streak,
        )
        _, negative_peak = resolvent_scan(
            negative_operator.reduced_matrix(),
            np.array([base_peak.point.shift.real]),
            np.array([-base_peak.point.shift.imag]),
        )

        lifted_forcing = _lift_reduced_vector(
            base_peak.forcing_vector, base_operator, refined_operator
        )
        lifted_response = _lift_reduced_vector(
            base_peak.response_vector, base_operator, refined_operator
        )
        forcing_overlap = _overlap(lifted_forcing, refined_peak.forcing_vector)
        response_overlap = _overlap(lifted_response, refined_peak.response_vector)
        resolvent_log_drift = float(
            abs(
                np.log(refined_peak.point.resolvent_norm)
                - np.log(base_peak.point.resolvent_norm)
            )
        )
        symmetry_error = float(
            abs(
                np.log(negative_peak.point.resolvent_norm)
                - np.log(base_peak.point.resolvent_norm)
            )
        )
        resolvent_converged = (
            not base_peak.on_frequency_boundary
            and not base_peak.on_real_shift_boundary
            and frequency_grid_log_drift <= frequency_grid_log_tolerance
            and base_peak.point.singular_separation >= separation_tolerance
            and resolvent_log_drift <= gain_log_tolerance
            and forcing_overlap >= vector_overlap_tolerance
            and response_overlap >= vector_overlap_tolerance
            and symmetry_error <= symmetry_tolerance
            and profile_difference <= profile_tolerance
        )

        t_ed = enhanced_rate**-1
        coarse_times = np.unique(time_factors * t_ed)
        _, coarse_transient_peak = transient_growth_scan(base_matrix, coarse_times)
        _, coarse_h2_transient_peak = weighted_transient_growth_scan(
            base_matrix, coarse_times, base_h2_factor
        )
        times = coarse_times
        for coarse_peak_time, on_boundary in (
            (
                coarse_transient_peak.point.time,
                coarse_transient_peak.on_time_boundary,
            ),
            (
                coarse_h2_transient_peak.point.time,
                coarse_h2_transient_peak.on_time_boundary,
            ),
        ):
            if on_boundary:
                continue
            peak_time_index = int(
                np.argmin(np.abs(coarse_times - coarse_peak_time))
            )
            local_times = np.linspace(
                coarse_times[peak_time_index - 1],
                coarse_times[peak_time_index + 1],
                time_refinement_points,
            )
            times = np.unique(np.concatenate((coarse_times, local_times)))
        base_transient_points, base_transient_peak = transient_growth_scan(
            base_matrix, times
        )
        refined_transient_points, refined_transient_peak = transient_growth_scan(
            refined_matrix, times
        )
        control_transient_points, _ = transient_growth_scan(control_matrix, times)
        base_h2_points, base_h2_peak = weighted_transient_growth_scan(
            base_matrix, times, base_h2_factor
        )
        refined_h2_points, refined_h2_peak = weighted_transient_growth_scan(
            refined_matrix, times, refined_h2_factor
        )
        control_h2_points, _ = weighted_transient_growth_scan(
            control_matrix, times, control_h2_factor
        )
        control_by_time = {
            point.time: point.amplitude_gain for point in control_transient_points
        }
        refined_by_time = {
            point.time: point.amplitude_gain for point in refined_transient_points
        }
        h2_by_time = {point.time: point.gain for point in base_h2_points}
        refined_h2_by_time = {
            point.time: point.gain for point in refined_h2_points
        }
        control_h2_by_time = {
            point.time: point.gain for point in control_h2_points
        }
        for point in base_transient_points:
            transient_rows.append(
                {
                    "amplitude_gain": point.amplitude_gain,
                    "control_amplitude_gain": control_by_time[point.time],
                    "energy_gain": point.energy_gain,
                    "h2_to_l2_gain": h2_by_time[point.time],
                    "modal_amplitude_baseline": point.modal_amplitude_baseline,
                    "nonnormal_excess": point.nonnormal_excess,
                    "nu": float(nu),
                    "slow_increment": float(nu) * point.time,
                    "time": point.time,
                    "control_h2_to_l2_gain": control_h2_by_time[point.time],
                    "nu_times_h2_to_l2_gain": (
                        float(nu) * h2_by_time[point.time]
                    ),
                }
            )
        peak_time = base_transient_peak.point.time
        time_grid_log_drift = float(
            abs(
                np.log(base_transient_peak.point.amplitude_gain)
                - np.log(coarse_transient_peak.point.amplitude_gain)
            )
        )
        refined_gain_at_peak = refined_by_time[peak_time]
        transient_log_drift = float(
            abs(
                np.log(refined_gain_at_peak)
                - np.log(base_transient_peak.point.amplitude_gain)
            )
        )
        lifted_initial = _lift_reduced_vector(
            base_transient_peak.initial_vector, base_operator, refined_operator
        )
        transferred = expm(peak_time * refined_matrix) @ lifted_initial
        transfer_gain = float(np.linalg.norm(transferred))
        transfer_efficiency = transfer_gain / max(refined_gain_at_peak, 1e-300)
        lifted_final = _lift_reduced_vector(
            base_transient_peak.final_vector, base_operator, refined_operator
        )
        propagated_direction = transferred / max(np.linalg.norm(transferred), 1e-300)
        propagated_final_overlap = _overlap(
            propagated_direction, lifted_final
        )
        raw_lifted_initial = _lift_reduced_raw(
            base_transient_peak.initial_vector, base_operator, refined_operator
        )
        raw_lifted_generator = _lift_reduced_raw(
            base_matrix @ base_transient_peak.initial_vector,
            base_operator,
            refined_operator,
        )
        generator_defect = float(
            np.linalg.norm(
                refined_matrix @ raw_lifted_initial - raw_lifted_generator
            )
            / max(
                np.linalg.norm(refined_matrix @ raw_lifted_initial),
                np.linalg.norm(raw_lifted_generator),
                1e-300,
            )
        )
        peak_time_drift = float(abs(refined_transient_peak.point.time - peak_time))
        peak_time_factor_drift = peak_time_drift / t_ed
        within_frozen_window = float(nu) * peak_time <= frozen_slow_window

        h2_peak_time = base_h2_peak.point.time
        h2_time_grid_log_drift = float(
            abs(
                np.log(base_h2_peak.point.gain)
                - np.log(coarse_h2_transient_peak.point.gain)
            )
        )
        refined_h2_gain_at_peak = refined_h2_by_time[h2_peak_time]
        h2_log_drift = float(
            abs(
                np.log(refined_h2_gain_at_peak)
                - np.log(base_h2_peak.point.gain)
            )
        )
        raw_lifted_h2_initial = _lift_reduced_raw(
            base_h2_peak.initial_vector, base_operator, refined_operator
        )
        lifted_h2_norm = _factored_norm(
            raw_lifted_h2_initial, refined_h2_factor
        )
        lifted_h2_initial = raw_lifted_h2_initial / max(lifted_h2_norm, 1e-300)
        h2_transferred = expm(h2_peak_time * refined_matrix) @ lifted_h2_initial
        h2_transfer_gain = float(np.linalg.norm(h2_transferred))
        h2_transfer_efficiency = h2_transfer_gain / max(
            refined_h2_gain_at_peak, 1e-300
        )
        h2_input_overlap = _factored_overlap(
            lifted_h2_initial,
            refined_h2_peak.initial_vector,
            refined_h2_factor,
        )
        lifted_h2_final = _lift_reduced_vector(
            base_h2_peak.final_vector, base_operator, refined_operator
        )
        h2_propagated_direction = h2_transferred / max(
            np.linalg.norm(h2_transferred), 1e-300
        )
        h2_final_overlap = _overlap(
            h2_propagated_direction, lifted_h2_final
        )
        raw_h2_lifted_generator = _lift_reduced_raw(
            base_matrix @ base_h2_peak.initial_vector,
            base_operator,
            refined_operator,
        )
        h2_generator_defect = float(
            np.linalg.norm(
                refined_matrix @ raw_lifted_h2_initial
                - raw_h2_lifted_generator
            )
            / max(
                np.linalg.norm(refined_matrix @ raw_lifted_h2_initial),
                np.linalg.norm(raw_h2_lifted_generator),
                1e-300,
            )
        )
        h2_peak_time_drift = float(
            abs(refined_h2_peak.point.time - h2_peak_time)
        )
        h2_peak_time_factor_drift = h2_peak_time_drift / t_ed
        h2_within_frozen_window = (
            float(nu) * h2_peak_time <= frozen_slow_window
        )
        raw_full_h2_lift = _lift_full_coefficients(
            base_h2_peak.initial_vector, base_operator, refined_operator
        )
        projected_full_h2_lift = refined_operator.project(raw_full_h2_lift)
        raw_full_h2_flat = raw_full_h2_lift.ravel()
        projected_full_h2_flat = projected_full_h2_lift.ravel()
        raw_full_h2_norm = float(
            np.linalg.norm(refined_operator.h2_factor() @ raw_full_h2_flat)
        )
        h2_lift_divergence_defect = float(
            np.linalg.norm(refined_operator.divergence(raw_full_h2_lift))
            / max(raw_full_h2_norm, 1e-300)
        )
        h2_lift_projection_correction_l2 = float(
            np.linalg.norm(projected_full_h2_flat - raw_full_h2_flat)
            / max(np.linalg.norm(raw_full_h2_flat), 1e-300)
        )
        h2_lift_projection_correction_h2 = float(
            np.linalg.norm(
                refined_operator.h2_factor()
                @ (projected_full_h2_flat - raw_full_h2_flat)
            )
            / max(raw_full_h2_norm, 1e-300)
        )

        requested_early_time = (
            float(config.get("early_entry_time_factor", 1.0)) * t_ed
        )
        snapshot_time = slow_time / float(nu)
        early_interval_nonoverlap = requested_early_time <= snapshot_time
        if early_interval_nonoverlap:
            optimistic_eta = alpha * requested_early_time / 2.0
            early_model = ShearingWaveModel(
                ShearingWaveParameters(
                    float(nu), alpha, optimistic_eta, 0.0
                )
            )
            early_log_decay: float | None = float(
                early_model.log_decay([requested_early_time])[0]
            )
            net_amplitude_proxy: float | None = float(
                np.exp(early_log_decay)
                * base_transient_peak.point.amplitude_gain
            )
        else:
            optimistic_eta = None
            early_log_decay = None
            net_amplitude_proxy = None
        resolvent_scale_drifts: list[float] = []
        resolvent_scale_overlaps: list[float] = []
        transient_scale_drifts: list[float] = []
        transient_scale_efficiencies: list[float] = []
        h2_scale_drifts: list[float] = []
        h2_scale_efficiencies: list[float] = []
        for scale, scale_discretization, scale_snapshot in scale_snapshots:
            if np.isclose(scale, base_discretization.scale):
                scale_resolvent_gain = base_peak.point.resolvent_norm
                scale_resolvent_drift = 0.0
                scale_resolvent_overlap = 1.0
                scale_transient_gain = base_transient_peak.point.amplitude_gain
                scale_transient_drift = 0.0
                scale_transient_efficiency = 1.0
                scale_h2_gain = base_h2_peak.point.gain
                scale_h2_drift = 0.0
                scale_h2_efficiency = 1.0
                scale_spectral_abscissa = nonnormality.spectral_abscissa
            else:
                scale_operator = FrozenStreakOperator(
                    parameters, scale_discretization, scale_snapshot.streak
                )
                scale_matrix = scale_operator.reduced_matrix()
                scale_spectral_abscissa = matrix_nonnormality(
                    scale_matrix
                ).spectral_abscissa
                _, scale_resolvent_peak = resolvent_scan(
                    scale_matrix,
                    np.array([base_peak.point.shift.real]),
                    np.array([base_peak.point.shift.imag]),
                )
                scale_resolvent_gain = scale_resolvent_peak.point.resolvent_norm
                scale_resolvent_drift = float(
                    abs(
                        np.log(scale_resolvent_gain)
                        - np.log(base_peak.point.resolvent_norm)
                    )
                )
                scale_forcing = _reproject_reduced_vector(
                    base_peak.forcing_vector, base_operator, scale_operator
                )
                scale_response = _reproject_reduced_vector(
                    base_peak.response_vector, base_operator, scale_operator
                )
                scale_resolvent_overlap = min(
                    _overlap(scale_forcing, scale_resolvent_peak.forcing_vector),
                    _overlap(scale_response, scale_resolvent_peak.response_vector),
                )
                scale_transient_points, _ = transient_growth_scan(
                    scale_matrix, np.array([peak_time])
                )
                scale_transient_gain = scale_transient_points[0].amplitude_gain
                scale_transient_drift = float(
                    abs(
                        np.log(scale_transient_gain)
                        - np.log(base_transient_peak.point.amplitude_gain)
                    )
                )
                scale_initial = _reproject_reduced_vector(
                    base_transient_peak.initial_vector,
                    base_operator,
                    scale_operator,
                )
                scale_transfer_gain = float(
                    np.linalg.norm(expm(peak_time * scale_matrix) @ scale_initial)
                )
                scale_transient_efficiency = scale_transfer_gain / max(
                    scale_transient_gain, 1e-300
                )
                scale_h2_factor = scale_operator.reduced_h2_factor()
                scale_h2_points, _ = weighted_transient_growth_scan(
                    scale_matrix, np.array([h2_peak_time]), scale_h2_factor
                )
                scale_h2_gain = scale_h2_points[0].gain
                scale_h2_drift = float(
                    abs(
                        np.log(scale_h2_gain)
                        - np.log(base_h2_peak.point.gain)
                    )
                )
                raw_scale_h2_initial = _reproject_reduced_raw(
                    base_h2_peak.initial_vector,
                    base_operator,
                    scale_operator,
                )
                scale_h2_initial_norm = _factored_norm(
                    raw_scale_h2_initial, scale_h2_factor
                )
                scale_h2_initial = raw_scale_h2_initial / max(
                    scale_h2_initial_norm, 1e-300
                )
                scale_h2_transfer_gain = float(
                    np.linalg.norm(
                        expm(h2_peak_time * scale_matrix) @ scale_h2_initial
                    )
                )
                scale_h2_efficiency = scale_h2_transfer_gain / max(
                    scale_h2_gain, 1e-300
                )
            resolvent_scale_drifts.append(scale_resolvent_drift)
            resolvent_scale_overlaps.append(scale_resolvent_overlap)
            transient_scale_drifts.append(scale_transient_drift)
            transient_scale_efficiencies.append(scale_transient_efficiency)
            h2_scale_drifts.append(scale_h2_drift)
            h2_scale_efficiencies.append(scale_h2_efficiency)
            scale_rows.append(
                {
                    "nu": float(nu),
                    "resolvent_gain": scale_resolvent_gain,
                    "resolvent_log_drift": scale_resolvent_drift,
                    "resolvent_vector_overlap": scale_resolvent_overlap,
                    "scale": scale,
                    "spectral_abscissa": scale_spectral_abscissa,
                    "h2_to_l2_gain": scale_h2_gain,
                    "h2_to_l2_log_drift": scale_h2_drift,
                    "h2_to_l2_transfer_efficiency": scale_h2_efficiency,
                    "transient_gain": scale_transient_gain,
                    "transient_log_drift": scale_transient_drift,
                    "transient_transfer_efficiency": (
                        scale_transient_efficiency
                    ),
                }
            )
        maximum_resolvent_scale_drift = max(resolvent_scale_drifts)
        minimum_resolvent_scale_overlap = min(resolvent_scale_overlaps)
        maximum_transient_scale_drift = max(transient_scale_drifts)
        minimum_transient_scale_efficiency = min(transient_scale_efficiencies)
        maximum_h2_scale_drift = max(h2_scale_drifts)
        minimum_h2_scale_efficiency = min(h2_scale_efficiencies)
        transient_converged = (
            not base_transient_peak.on_time_boundary
            and time_grid_log_drift <= time_grid_log_tolerance
            and transient_log_drift <= gain_log_tolerance
            and peak_time_factor_drift <= peak_time_factor_tolerance
            and transfer_efficiency >= vector_overlap_tolerance
            and propagated_final_overlap >= vector_overlap_tolerance
            and generator_defect <= generator_defect_tolerance
            and maximum_transient_scale_drift <= scale_gain_tolerance
            and minimum_transient_scale_efficiency >= scale_transfer_tolerance
            and within_frozen_window
            and profile_difference <= profile_tolerance
        )
        resolvent_converged = (
            resolvent_converged
            and maximum_resolvent_scale_drift <= scale_gain_tolerance
            and minimum_resolvent_scale_overlap >= vector_overlap_tolerance
        )
        h2_transient_screened = (
            not base_h2_peak.on_time_boundary
            and h2_time_grid_log_drift <= time_grid_log_tolerance
            and h2_log_drift <= gain_log_tolerance
            and h2_peak_time_factor_drift <= peak_time_factor_tolerance
            and h2_transfer_efficiency >= vector_overlap_tolerance
            and h2_input_overlap >= vector_overlap_tolerance
            and h2_final_overlap >= vector_overlap_tolerance
            and h2_generator_defect <= generator_defect_tolerance
            and maximum_h2_scale_drift <= scale_gain_tolerance
            and minimum_h2_scale_efficiency >= scale_transfer_tolerance
            and h2_within_frozen_window
            and profile_difference <= profile_tolerance
        )

        validations.append(
            {
                "forcing_overlap": forcing_overlap,
                "generator_lift_defect": generator_defect,
                "h2_generator_lift_defect": h2_generator_defect,
                "h2_input_direction_overlap": h2_input_overlap,
                "h2_lift_divergence_defect": h2_lift_divergence_defect,
                "h2_lift_projection_correction_h2": (
                    h2_lift_projection_correction_h2
                ),
                "h2_lift_projection_correction_l2": (
                    h2_lift_projection_correction_l2
                ),
                "h2_peak_adjoint_residual": base_h2_peak.adjoint_residual,
                "h2_peak_final_direction_overlap": h2_final_overlap,
                "h2_peak_gram_condition_number": (
                    base_h2_peak.gram_condition_number
                ),
                "h2_peak_input_norm_defect": base_h2_peak.input_norm_defect,
                "h2_peak_on_time_boundary": base_h2_peak.on_time_boundary,
                "h2_peak_primal_residual": base_h2_peak.primal_residual,
                "h2_peak_time_drift": h2_peak_time_drift,
                "h2_peak_time_factor_drift": h2_peak_time_factor_drift,
                "h2_to_l2_log_gain_drift": h2_log_drift,
                "h2_to_l2_status": (
                    "screened_discrete_h2_to_l2_candidate"
                    if h2_transient_screened
                    else "raw_h2_to_l2_candidate"
                ),
                "h2_to_l2_time_grid_log_gain_drift": (
                    h2_time_grid_log_drift
                ),
                "h2_to_l2_transfer_efficiency": h2_transfer_efficiency,
                "nu": float(nu),
                "maximum_resolvent_scale_log_drift": (
                    maximum_resolvent_scale_drift
                ),
                "maximum_transient_scale_log_drift": (
                    maximum_transient_scale_drift
                ),
                "maximum_h2_to_l2_scale_log_drift": maximum_h2_scale_drift,
                "minimum_resolvent_scale_vector_overlap": (
                    minimum_resolvent_scale_overlap
                ),
                "minimum_transient_scale_transfer_efficiency": (
                    minimum_transient_scale_efficiency
                ),
                "minimum_h2_to_l2_scale_transfer_efficiency": (
                    minimum_h2_scale_efficiency
                ),
                "profile_refinement_relative_difference": profile_difference,
                "refined_spectral_abscissa": (
                    refined_nonnormality.spectral_abscissa
                ),
                "resolvent_frequency_grid_log_gain_drift": (
                    frequency_grid_log_drift
                ),
                "resolvent_log_gain_drift": resolvent_log_drift,
                "resolvent_peak_adjoint_residual": base_peak.adjoint_residual,
                "resolvent_peak_on_frequency_boundary": (
                    base_peak.on_frequency_boundary
                ),
                "resolvent_peak_on_real_shift_boundary": (
                    base_peak.on_real_shift_boundary
                ),
                "resolvent_peak_primal_residual": base_peak.primal_residual,
                "resolvent_peak_singular_separation": (
                    base_peak.point.singular_separation
                ),
                "resolvent_status": (
                    "screened_discrete_resolvent_candidate"
                    if resolvent_converged
                    else "raw_resolvent_candidate"
                ),
                "response_overlap": response_overlap,
                "spectral_abscissa_drift": abs(
                    refined_nonnormality.spectral_abscissa
                    - nonnormality.spectral_abscissa
                ),
                "symmetry_log_gain_error": symmetry_error,
                "transient_final_direction_overlap": propagated_final_overlap,
                "transient_log_gain_drift": transient_log_drift,
                "transient_peak_on_time_boundary": (
                    base_transient_peak.on_time_boundary
                ),
                "transient_peak_adjoint_residual": (
                    base_transient_peak.adjoint_residual
                ),
                "transient_peak_primal_residual": (
                    base_transient_peak.primal_residual
                ),
                "transient_peak_time_drift": peak_time_drift,
                "transient_peak_time_factor_drift": peak_time_factor_drift,
                "transient_time_grid_log_gain_drift": time_grid_log_drift,
                "transient_status": (
                    "screened_discrete_transient_candidate"
                    if transient_converged
                    else "raw_transient_candidate"
                ),
                "transfer_efficiency": transfer_efficiency,
                "within_frozen_slow_window": within_frozen_window,
                "h2_within_frozen_slow_window": h2_within_frozen_window,
            }
        )
        summary_entries.append(
            {
                "control_resolvent_gain_at_peak_shift": (
                    control_peak.point.resolvent_norm
                ),
                "control_spectral_abscissa": (
                    control_nonnormality.spectral_abscissa
                ),
                "control_transient_gain_at_peak_time": control_by_time[peak_time],
                "control_h2_to_l2_gain_at_peak_time": (
                    control_h2_by_time[h2_peak_time]
                ),
                "early_interval_nonoverlap": early_interval_nonoverlap,
                "early_log_decay": early_log_decay,
                "early_optimistic_eta": optimistic_eta,
                "early_requested_time": requested_early_time,
                "initial_roll_h2": base_snapshot.diagnostics["initial_roll_h2"],
                "maximum_kreiss_sample": max(
                    point.kreiss_value for point in base_points
                ),
                "net_amplitude_proxy": net_amplitude_proxy,
                "early_h2_to_l2_gain_proxy": (
                    None
                    if early_log_decay is None
                    else float(np.exp(early_log_decay) * base_h2_peak.point.gain)
                ),
                "nu": float(nu),
                "numerical_abscissa": nonnormality.numerical_abscissa,
                "peak_resolvent_gain": base_peak.point.resolvent_norm,
                "peak_resolvent_shift": {
                    "imag": base_peak.point.shift.imag,
                    "real": base_peak.point.shift.real,
                },
                "peak_transient_amplitude_gain": (
                    base_transient_peak.point.amplitude_gain
                ),
                "peak_transient_time": peak_time,
                "peak_h2_to_l2_gain": base_h2_peak.point.gain,
                "peak_h2_to_l2_squared_gain": base_h2_peak.point.energy_gain,
                "peak_h2_to_l2_time": h2_peak_time,
                "nu_times_peak_h2_to_l2_gain": (
                    float(nu) * base_h2_peak.point.gain
                ),
                "profile_divergence_defect": base_snapshot.diagnostics[
                    "divergence_defect"
                ],
                "profile_real_symmetry_defect": base_snapshot.diagnostics[
                    "profile_real_symmetry_defect"
                ],
                "profile_tail_fraction": base_snapshot.diagnostics[
                    "profile_tail_fraction"
                ],
                "refined_spectral_abscissa": (
                    refined_nonnormality.spectral_abscissa
                ),
                "snapshot_time": snapshot_time,
                "spectral_abscissa": nonnormality.spectral_abscissa,
                "streak_to_control_transient_gain_ratio": (
                    base_transient_peak.point.amplitude_gain
                    / max(control_by_time[peak_time], 1e-300)
                ),
                "streak_to_control_h2_to_l2_gain_ratio": (
                    base_h2_peak.point.gain
                    / max(control_h2_by_time[h2_peak_time], 1e-300)
                ),
            }
        )
        resolvent_forcing.append(base_peak.forcing_vector)
        resolvent_response.append(base_peak.response_vector)
        transient_initial.append(base_transient_peak.initial_vector)
        transient_final.append(base_transient_peak.final_vector)
        h2_transient_initial.append(base_h2_peak.initial_vector)
        h2_transient_final.append(base_h2_peak.final_vector)
        null_basis = base_operator.null_basis()
        resolvent_forcing_full.append(null_basis @ base_peak.forcing_vector)
        resolvent_response_full.append(null_basis @ base_peak.response_vector)
        transient_initial_full.append(null_basis @ base_transient_peak.initial_vector)
        transient_final_full.append(null_basis @ base_transient_peak.final_vector)
        h2_transient_initial_full.append(null_basis @ base_h2_peak.initial_vector)
        h2_transient_final_full.append(null_basis @ base_h2_peak.final_vector)

    write_csv(
        directory / "resolvent_scan.csv",
        resolvent_rows,
        (
            "nu",
            "eta",
            "omega",
            "sigma_min",
            "gain",
            "kreiss_value",
            "singular_separation",
            "numerical_floor",
            "numerically_resolved",
        ),
    )
    write_csv(
        directory / "transient_gain.csv",
        transient_rows,
        (
            "nu",
            "time",
            "slow_increment",
            "amplitude_gain",
            "energy_gain",
            "control_amplitude_gain",
            "h2_to_l2_gain",
            "control_h2_to_l2_gain",
            "nu_times_h2_to_l2_gain",
            "modal_amplitude_baseline",
            "nonnormal_excess",
        ),
    )
    write_csv(
        directory / "matrix_diagnostics.csv",
        matrix_rows,
        (
            "nu",
            "spectral_abscissa",
            "refined_spectral_abscissa",
            "spectral_abscissa_drift",
            "control_spectral_abscissa",
            "numerical_abscissa",
            "refined_numerical_abscissa",
            "henrici_departure",
        ),
    )
    write_csv(
        directory / "scale_validation.csv",
        scale_rows,
        (
            "nu",
            "scale",
            "resolvent_gain",
            "resolvent_log_drift",
            "resolvent_vector_overlap",
            "spectral_abscissa",
            "h2_to_l2_gain",
            "h2_to_l2_log_drift",
            "h2_to_l2_transfer_efficiency",
            "transient_gain",
            "transient_log_drift",
            "transient_transfer_efficiency",
        ),
    )
    write_json(directory / "validation.json", {"entries": validations})
    np.savez_compressed(
        directory / "optimal_vectors.npz",
        nus=nus,
        h2_transient_final=np.asarray(h2_transient_final),
        h2_transient_final_full=np.asarray(h2_transient_final_full),
        h2_transient_initial=np.asarray(h2_transient_initial),
        h2_transient_initial_full=np.asarray(h2_transient_initial_full),
        resolvent_forcing=np.asarray(resolvent_forcing),
        resolvent_forcing_full=np.asarray(resolvent_forcing_full),
        resolvent_response=np.asarray(resolvent_response),
        resolvent_response_full=np.asarray(resolvent_response_full),
        transient_final=np.asarray(transient_final),
        transient_final_full=np.asarray(transient_final_full),
        transient_initial=np.asarray(transient_initial),
        transient_initial_full=np.asarray(transient_initial_full),
    )
    write_json(
        directory / "discretization.json",
        {
            "base": {
                "fourier_modes": base_discretization.fourier_modes,
                "hermite_modes": base_discretization.hermite_modes,
                "reduced_dimension": (
                    (2 * base_discretization.hermite_modes - 1)
                    * base_discretization.mode_count
                ),
                "scale": base_discretization.scale,
            },
            "domain": "(R/Z)_x x R_y x (R/Z)_z",
            "divergence_constraint": (
                "conforming rectangular Hermite derivative N -> N+1"
            ),
            "norm": (
                "L2->L2 amplitude plus exact Bessel H2->L2 gain; "
                "H2=||(I-Delta)q||_2 retains Hermite N+2 overflow"
            ),
            "refined": {
                "fourier_modes": refined_discretization.fourier_modes,
                "hermite_modes": refined_discretization.hermite_modes,
                "reduced_dimension": (
                    (2 * refined_discretization.hermite_modes - 1)
                    * refined_discretization.mode_count
                ),
                "scale": refined_discretization.scale,
            },
        },
    )
    write_json(
        directory / "summary.json",
        {
            "entries": summary_entries,
            "evidence_level": "finite-dimensional frozen nonmodal candidate",
            "resolvent_statuses": [
                entry["resolvent_status"] for entry in validations
            ],
            "strict_pde_resolvent_validated": False,
            "h2_to_l2_statuses": [
                entry["h2_to_l2_status"] for entry in validations
            ],
            "transient_statuses": [
                entry["transient_status"] for entry in validations
            ],
            "validated_dynamic_regrowth": False,
            "validation_tolerances": {
                "gain_log_drift": gain_log_tolerance,
                "frequency_grid_log_drift": frequency_grid_log_tolerance,
                "generator_lift_defect": generator_defect_tolerance,
                "peak_time_factor_drift": peak_time_factor_tolerance,
                "profile_refinement": profile_tolerance,
                "scale_log_drift": scale_gain_tolerance,
                "scale_transfer_efficiency": scale_transfer_tolerance,
                "singular_separation": separation_tolerance,
                "time_grid_log_drift": time_grid_log_tolerance,
                "vector_overlap": vector_overlap_tolerance,
            },
            "warning": (
                "Frozen resolvent/propagator gains do not validate the slow, "
                "nonautonomous PDE evolution or nonlinear breakdown."
            ),
        },
    )
    write_json(directory / "metadata.json", metadata)
    return directory.resolve()
