"""Reproducible wave-only mechanism scout for the single-mode RNL model."""

import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from couette.experiments.rnl_selection import (
    RNL_SNAPSHOT_CRITERION_ROLES,
    SelectedSnapshotRecord,
    diagnose_dangerous_snapshots,
    resolve_snapshot_diagnostic_grid,
    trajectory_sha256,
    write_selected_snapshots,
)
from couette.io import build_metadata, prepare_run_directory, write_csv, write_json
from couette.models.rnl import (
    RNLParameters,
    RNLState,
    SingleStreamwiseModeRNL,
    integrate_rnl,
)
from couette.models.sheared_rnl import (
    ShearedSingleStreamwiseModeRNL,
    integrate_sheared_rnl,
)
from couette.numerics.hermite import HermiteFourierDiscretization


def _positive_values(config: dict[str, Any], key: str) -> np.ndarray:
    raw = config.get(key)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{key} must be a nonempty list")
    values = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError(f"all {key} values must be finite and positive")
    if np.unique(values).size != values.size:
        raise ValueError(f"all {key} values must be unique")
    return values


def _discretization(config: dict[str, Any]) -> HermiteFourierDiscretization:
    raw = config.get("discretization")
    if not isinstance(raw, dict):
        raise ValueError("discretization must be a mapping")
    return HermiteFourierDiscretization(
        hermite_modes=int(raw["hermite_modes"]),
        fourier_modes=int(raw["fourier_modes"]),
        scale=float(raw.get("scale", 1.0)),
        quadrature_order=(
            None
            if raw.get("quadrature_order") is None
            else int(raw["quadrature_order"])
        ),
        z_points=None if raw.get("z_points") is None else int(raw["z_points"]),
    )


def _relative_divergence(
    space: Any, coefficients: np.ndarray
) -> float:
    return float(
        np.linalg.norm(space.divergence(coefficients))
        / max(float(np.linalg.norm(coefficients)), 1e-300)
    )


def _interaction_exchange_defect(
    model: SingleStreamwiseModeRNL, state: RNLState
) -> float:
    mean_rate = model.mean_space.project(
        -model.reynolds_stress_divergence(state.wave)
    )
    wave_rate = -model.mean_gradient_coupling(state.mean, state.wave)
    mean_transfer = float(np.vdot(state.mean, mean_rate).real)
    wave_transfer = float(np.vdot(state.wave, wave_rate).real)
    scale = max(abs(mean_transfer), abs(wave_transfer), 1e-300)
    return abs(mean_transfer + wave_transfer) / scale


def _component_l2(coefficients: np.ndarray, components: tuple[int, ...]) -> float:
    return float(np.linalg.norm(coefficients[:, components, :]))


def _tensor_tail_fraction(coefficients: np.ndarray) -> float:
    total = float(np.vdot(coefficients, coefficients).real)
    if total == 0.0:
        return 0.0
    mask = np.zeros(coefficients.shape, dtype=bool)
    mask[:, :, -min(2, coefficients.shape[2]) :] = True
    if coefficients.shape[0] > 1:
        mask[0] = True
        mask[-1] = True
    return float(np.vdot(coefficients[mask], coefficients[mask]).real / total)


def run_rnl_scout(config: dict[str, Any], repository_root: Path) -> Path:
    """Run a deterministic wave-only RNL mechanism scout."""
    nus = _positive_values(config, "nus")
    amplitude_factors = _positive_values(config, "amplitude_factors")
    streamwise_mode = config.get("streamwise_mode")
    final_time_factor = float(config["final_time_factor"])
    time_points = int(config["time_points"])
    coordinate_system = str(config.get("coordinate_system", "sheared"))
    seed_kind = str(config.get("seed_kind", "gaussian_oblique_pair"))
    random_seed = int(config.get("random_seed", 0))
    seed_hermite_decay = float(config.get("seed_hermite_decay", 1.5))
    seed_spanwise_mode = int(config.get("seed_spanwise_mode", 1))
    seed_width = float(config.get("seed_width", 1.0))
    seed_crossflow_ratio = float(config.get("seed_crossflow_ratio", 1.0))
    nonmonotonicity_ratio = float(config.get("nonmonotonicity_ratio", 1.05))
    candidate_regrowth_ratio = float(config.get("candidate_regrowth_ratio", 2.0))
    candidate_initial_fraction = float(config.get("candidate_initial_fraction", 0.1))
    tail_fraction_tolerance = float(config.get("tail_fraction_tolerance", 0.05))
    resolution_amplitude_fraction = float(
        config.get("resolution_amplitude_fraction", 1e-6)
    )
    relative_tolerance = float(config.get("ode_relative_tolerance", 1e-9))
    absolute_tolerance = float(config.get("ode_absolute_tolerance", 1e-11))
    if not np.isfinite(final_time_factor) or final_time_factor <= 0.0:
        raise ValueError("final_time_factor must be finite and positive")
    if time_points < 2:
        raise ValueError("time_points must be at least two")
    if coordinate_system not in {"eulerian", "sheared"}:
        raise ValueError("coordinate_system must be eulerian or sheared")
    if (
        not np.isfinite(seed_hermite_decay)
        or seed_hermite_decay < 0.0
    ):
        raise ValueError("seed Hermite decay must be finite and nonnegative")
    if seed_kind not in {
        "gaussian_oblique_pair",
        "projected_random_oblique_pair",
        "saved_oblique_pair",
    }:
        raise ValueError("unsupported seed_kind")
    if not np.isfinite(seed_width) or seed_width <= 0.0:
        raise ValueError("seed_width must be finite and positive")
    if not np.isfinite(seed_crossflow_ratio):
        raise ValueError("seed_crossflow_ratio must be finite")
    if not np.isfinite(nonmonotonicity_ratio) or nonmonotonicity_ratio <= 1.0:
        raise ValueError("nonmonotonicity_ratio must be finite and exceed one")
    if not np.isfinite(candidate_regrowth_ratio) or candidate_regrowth_ratio <= 1.0:
        raise ValueError("candidate_regrowth_ratio must be finite and exceed one")
    if (
        not np.isfinite(candidate_initial_fraction)
        or not 0.0 < candidate_initial_fraction <= 1.0
    ):
        raise ValueError("candidate_initial_fraction must lie in (0, 1]")
    if (
        not np.isfinite(tail_fraction_tolerance)
        or not 0.0 < tail_fraction_tolerance < 1.0
    ):
        raise ValueError("tail_fraction_tolerance must lie in (0, 1)")
    if (
        not np.isfinite(resolution_amplitude_fraction)
        or not 0.0 < resolution_amplitude_fraction < 1.0
    ):
        raise ValueError("resolution_amplitude_fraction must lie in (0, 1)")
    discretization = _discretization(config)
    if (
        seed_spanwise_mode == 0
        or 2 * abs(seed_spanwise_mode) >= discretization.fourier_modes
    ):
        raise ValueError(
            "seed_spanwise_mode must be nonzero and its doubled Reynolds-stress "
            "mode must lie strictly inside the Fourier truncation"
        )
    diagnostic_quadrature_order, diagnostic_z_points = (
        resolve_snapshot_diagnostic_grid(config, discretization)
    )

    seed_file: Path | None = None
    seed_file_sha256: str | None = None
    configured_seed_path = config.get("seed_path")
    if seed_kind == "saved_oblique_pair":
        if not isinstance(configured_seed_path, (str, Path)):
            raise ValueError("saved_oblique_pair requires seed_path")
        seed_file = Path(configured_seed_path)
        if not seed_file.is_absolute():
            seed_file = repository_root / seed_file
        seed_file = seed_file.resolve()
        if not seed_file.is_file():
            raise ValueError(f"saved seed does not exist: {seed_file}")
        seed_file_sha256 = hashlib.sha256(seed_file.read_bytes()).hexdigest()
    elif configured_seed_path is not None:
        raise ValueError("seed_path is only valid for saved_oblique_pair")

    run_config = {key: value for key, value in config.items() if key != "output_root"}
    # Materialize the physical coordinate convention in the provenance even
    # when the caller relies on the runtime default.  Older artifacts omitted
    # this field and therefore require an explicit legacy compatibility rule.
    run_config["coordinate_system"] = coordinate_system
    run_config["snapshot_diagnostic_quadrature_order"] = diagnostic_quadrature_order
    run_config["snapshot_diagnostic_z_points"] = diagnostic_z_points
    if seed_file_sha256 is not None:
        run_config["seed_file_sha256"] = seed_file_sha256
    metadata = build_metadata(repository_root, run_config)
    output_root = Path(config.get("output_root", "results"))
    if not output_root.is_absolute():
        output_root = repository_root / output_root
    directory = prepare_run_directory(
        output_root,
        "rnl_scout",
        run_config,
        source_tree_sha256=str(metadata["source_tree_sha256"]),
    )
    source_config_sha256 = hashlib.sha256(
        (directory / "config.json").read_bytes()
    ).hexdigest()

    model_type = (
        ShearedSingleStreamwiseModeRNL
        if coordinate_system == "sheared"
        else SingleStreamwiseModeRNL
    )
    reference_model = model_type(
        RNLParameters(
            float(nus[0]),
            streamwise_mode,
            final_time_factor
            * (float(nus[0]) * (2.0 * np.pi * streamwise_mode) ** 2)
            ** (-1.0 / 3.0),
            relative_tolerance,
            absolute_tolerance,
        ),
        discretization,
    )
    raw_wave = np.zeros(reference_model.tensor_shape, dtype=complex)
    positive_index = int(
        np.flatnonzero(discretization.z_mode_numbers == seed_spanwise_mode)[0]
    )
    negative_index = int(
        np.flatnonzero(discretization.z_mode_numbers == -seed_spanwise_mode)[0]
    )
    seed_source_hermite_modes: int | None = None
    seed_source_scale: float | None = None
    if seed_kind == "saved_oblique_pair":
        if seed_file is None:
            raise RuntimeError("saved seed path was not resolved")
        required = {
            "positive_oblique",
            "streamwise_wavenumber",
            "streamwise_mode",
            "spanwise_mode",
            "hermite_modes",
            "scale",
        }
        with np.load(seed_file, allow_pickle=False) as saved:
            missing = required.difference(saved.files)
            if missing:
                raise ValueError(
                    "saved seed is missing fields: " + ", ".join(sorted(missing))
                )
            source_positive = np.asarray(
                saved["positive_oblique"], dtype=complex
            )
            source_alpha = float(np.asarray(saved["streamwise_wavenumber"]).item())
            source_streamwise_mode = int(
                np.asarray(saved["streamwise_mode"]).item()
            )
            source_spanwise_mode = int(
                np.asarray(saved["spanwise_mode"]).item()
            )
            seed_source_hermite_modes = int(
                np.asarray(saved["hermite_modes"]).item()
            )
            seed_source_scale = float(np.asarray(saved["scale"]).item())
        if (
            source_positive.shape != (3, seed_source_hermite_modes)
            or not np.all(np.isfinite(source_positive))
        ):
            raise ValueError("saved positive_oblique has invalid shape or values")
        if seed_source_hermite_modes > discretization.hermite_modes:
            raise ValueError(
                "saved seed Hermite truncation exceeds the scout truncation"
            )
        if not np.isclose(
            seed_source_scale,
            discretization.scale,
            rtol=0.0,
            atol=1e-14,
        ):
            raise ValueError("saved seed and scout must use the same Hermite scale")
        if source_streamwise_mode != int(streamwise_mode):
            raise ValueError("saved seed streamwise_mode does not match the scout")
        if source_spanwise_mode != seed_spanwise_mode:
            raise ValueError("saved seed spanwise_mode does not match the scout")
        if not np.isclose(
            source_alpha,
            reference_model.alpha,
            rtol=0.0,
            atol=1e-13,
        ):
            raise ValueError(
                "saved seed streamwise wavenumber does not match the scout"
            )
        positive_oblique = np.zeros(
            (3, discretization.hermite_modes), dtype=complex
        )
        positive_oblique[:, :seed_source_hermite_modes] = source_positive
    elif seed_kind == "projected_random_oblique_pair":
        rng = np.random.default_rng(random_seed)
        positive_oblique = rng.normal(
            size=(3, discretization.hermite_modes)
        ) + 1j * rng.normal(size=(3, discretization.hermite_modes))
        positive_oblique *= np.exp(
            -seed_hermite_decay
            * np.arange(discretization.hermite_modes, dtype=float)[None, :]
        )
    else:
        y_nodes, weights, basis, _ = discretization.collocation()
        gaussian = (
            np.pi ** (-0.25)
            * np.exp(-0.5 * (y_nodes / seed_width) ** 2)
            / np.sqrt(seed_width)
        )
        wall_normal = basis.T @ (weights * gaussian)
        spanwise = seed_crossflow_ratio * wall_normal
        beta = float(discretization.z_wavenumbers[positive_index])
        streamwise = -(
            reference_model.derivative @ wall_normal + 1j * beta * spanwise
        ) / (1j * reference_model.alpha)
        positive_oblique = np.stack(
            [streamwise, wall_normal, spanwise], axis=0
        ).astype(complex)
    raw_wave[positive_index] = positive_oblique
    raw_wave[negative_index] = positive_oblique
    raw_wave[negative_index, 2] *= -1.0
    raw_projection_defect = float(
        np.linalg.norm(reference_model.wave_space.project(raw_wave) - raw_wave)
        / max(float(np.linalg.norm(raw_wave)), 1e-300)
    )
    if seed_kind == "saved_oblique_pair" and raw_projection_defect > 1e-10:
        raise ValueError("saved seed is not divergence free after exact embedding")
    zero_mean = np.zeros(reference_model.tensor_shape, dtype=complex)
    unit_state = reference_model.normalize_joint_h2(
        RNLState(mean=zero_mean, wave=raw_wave), 1.0
    )
    unit_mean_forcing = reference_model.mean_space.project(
        -reference_model.reynolds_stress_divergence(unit_state.wave)
    )
    np.savez_compressed(
        directory / "seed.npz",
        unit_wave=unit_state.wave,
        z_mode_numbers=discretization.z_mode_numbers,
        streamwise_wavenumber=np.array([reference_model.alpha]),
        seed_spanwise_mode=np.array([seed_spanwise_mode]),
        seed_kind=np.array([seed_kind]),
        source_seed_sha256=np.array(
            [seed_file_sha256 if seed_file_sha256 is not None else "generated"]
        ),
    )
    seed_artifact_sha256 = hashlib.sha256(
        (directory / "seed.npz").read_bytes()
    ).hexdigest()

    series_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    peak_snapshot_means: list[np.ndarray] = []
    peak_snapshot_nus: list[float] = []
    peak_snapshot_amplitudes: list[float] = []
    peak_snapshot_times: list[float] = []
    selected_snapshot_records: list[SelectedSnapshotRecord] = []
    for nu in nus:
        enhanced_dissipation_time = (
            float(nu) * reference_model.alpha**2
        ) ** (-1.0 / 3.0)
        final_time = final_time_factor * enhanced_dissipation_time
        model = model_type(
            RNLParameters(
                float(nu),
                streamwise_mode,
                final_time,
                relative_tolerance,
                absolute_tolerance,
            ),
            discretization,
        )
        times = np.linspace(0.0, final_time, time_points)
        for amplitude_factor in amplitude_factors:
            initial_state = RNLState(
                mean=np.zeros(model.tensor_shape, dtype=complex),
                wave=float(amplitude_factor * nu) * unit_state.wave,
            )
            if isinstance(model, ShearedSingleStreamwiseModeRNL):
                trajectory = integrate_sheared_rnl(model, initial_state)
            else:
                trajectory = integrate_rnl(model, initial_state)
            sampled_states = tuple(trajectory.evaluate(float(time)) for time in times)
            sampled_means = np.asarray(
                [state.mean for state in sampled_states], dtype=complex
            )
            sampled_waves = np.asarray(
                [state.wave for state in sampled_states], dtype=complex
            )
            danger = diagnose_dangerous_snapshots(
                sampled_means,
                sampled_waves,
                discretization,
                quadrature_order=diagnostic_quadrature_order,
                z_points=diagnostic_z_points,
            )
            run_trajectory_sha256 = trajectory_sha256(
                times, sampled_means, sampled_waves
            )
            run_rows: list[dict[str, Any]] = []
            for time, state, geometry in zip(
                times, sampled_states, danger.geometries, strict=True
            ):
                l2 = model.l2_breakdown(state)
                if isinstance(model, ShearedSingleStreamwiseModeRNL):
                    h2 = model.physical_h2_breakdown(state, float(time))
                    wave_divergence = float(
                        np.linalg.norm(model.wave_divergence(state.wave, float(time)))
                        / max(float(np.linalg.norm(state.wave)), 1e-300)
                    )
                    h2_overflow = model.wave_h2_overflow_fraction(
                        state.wave, float(time)
                    )
                else:
                    h2 = model.h2_breakdown(state)
                    wave_divergence = _relative_divergence(
                        model.wave_space, state.wave
                    )
                    h2_overflow = 0.0
                row = {
                    "nu": float(nu),
                    "amplitude_factor": float(amplitude_factor),
                    "time": float(time),
                    "enhanced_dissipation_units": float(
                        time / enhanced_dissipation_time
                    ),
                    "mean_l2": l2.mean,
                    "streak_l2": _component_l2(state.mean, (0,)),
                    "roll_l2": _component_l2(state.mean, (1, 2)),
                    "wave_l2": l2.wave,
                    "total_l2": l2.total,
                    "mean_h2": h2.mean,
                    "wave_h2": h2.wave,
                    "total_h2": h2.total,
                    "mean_divergence_defect": _relative_divergence(
                        model.mean_space, state.mean
                    ),
                    "wave_divergence_defect": wave_divergence,
                    "mean_reality_defect": model.real_symmetry_defect(state.mean),
                    "interaction_exchange_defect": _interaction_exchange_defect(
                        model, state
                    ),
                    "mean_tail_fraction": _tensor_tail_fraction(state.mean),
                    "wave_tail_fraction": _tensor_tail_fraction(state.wave),
                    "wave_h2_overflow_fraction": h2_overflow,
                }
                row.update(asdict(geometry))
                series_rows.append(row)
                run_rows.append(row)

            wave_values = np.asarray([row["wave_l2"] for row in run_rows])
            streak_values = np.asarray([row["streak_l2"] for row in run_rows])
            roll_values = np.asarray([row["roll_l2"] for row in run_rows])
            minimum_index = int(np.argmin(wave_values))
            late_index = minimum_index + int(np.argmax(wave_values[minimum_index:]))
            streak_index = int(np.argmax(streak_values))
            roll_index = int(np.argmax(roll_values))
            joint_values = streak_values * wave_values
            joint_index = int(np.argmax(joint_values))
            peak_snapshot = sampled_states[streak_index]
            peak_snapshot_means.append(peak_snapshot.mean)
            peak_snapshot_nus.append(float(nu))
            peak_snapshot_amplitudes.append(float(amplitude_factor))
            peak_snapshot_times.append(float(times[streak_index]))
            selected_summary: dict[str, dict[str, float | int | str]] = {}
            for selection in danger.selections:
                selected_state = sampled_states[selection.sample_index]
                selected_snapshot_records.append(
                    SelectedSnapshotRecord(
                        nu=float(nu),
                        amplitude_factor=float(amplitude_factor),
                        time=float(times[selection.sample_index]),
                        sample_index=selection.sample_index,
                        criterion=selection.criterion,
                        selector_value=selection.selector_value,
                        mean=selected_state.mean,
                        wave=selected_state.wave,
                        trajectory_sha256=run_trajectory_sha256,
                        trajectory_sample_count=time_points,
                    )
                )
                selected_summary[selection.criterion] = {
                    "criterion_role": RNL_SNAPSHOT_CRITERION_ROLES[
                        selection.criterion
                    ],
                    "sample_index": selection.sample_index,
                    "time": float(times[selection.sample_index]),
                    "selector_value": selection.selector_value,
                }
            late_from_minimum = float(
                wave_values[late_index]
                / max(wave_values[minimum_index], 1e-300)
            )
            late_from_initial = float(
                wave_values[late_index] / max(wave_values[0], 1e-300)
            )
            minimum_is_interior = 0 < minimum_index < time_points - 1
            active_rows = [
                row
                for row in run_rows
                if row["wave_l2"]
                >= resolution_amplitude_fraction * wave_values[0]
            ]
            maximum_mean_tail = max(row["mean_tail_fraction"] for row in run_rows)
            maximum_wave_tail_all = max(
                row["wave_tail_fraction"] for row in run_rows
            )
            maximum_h2_overflow_all = max(
                row["wave_h2_overflow_fraction"] for row in run_rows
            )
            maximum_wave_tail = max(
                row["wave_tail_fraction"] for row in active_rows
            )
            maximum_h2_overflow = max(
                row["wave_h2_overflow_fraction"] for row in active_rows
            )
            wave_resolution_resolved = (
                maximum_wave_tail <= tail_fraction_tolerance
                and maximum_h2_overflow <= tail_fraction_tolerance
            )
            summaries.append(
                {
                    "nu": float(nu),
                    "amplitude_factor": float(amplitude_factor),
                    "initial_h2_over_nu": float(amplitude_factor),
                    "initial_h2": model.h2_breakdown(initial_state).total,
                    "initial_wave_l2": float(wave_values[0]),
                    "initial_h2_l2_ratio": float(
                        model.h2_breakdown(initial_state).total
                        / max(wave_values[0], 1e-300)
                    ),
                    "minimum_wave_l2": float(wave_values[minimum_index]),
                    "minimum_wave_time": float(times[minimum_index]),
                    "wave_minimum_is_interior": bool(minimum_is_interior),
                    "wave_minimum_on_final_boundary": bool(
                        minimum_index == time_points - 1
                    ),
                    "late_peak_wave_l2": float(wave_values[late_index]),
                    "late_peak_wave_time": float(times[late_index]),
                    "late_regrowth_from_minimum": late_from_minimum,
                    "late_wave_relative_to_initial": late_from_initial,
                    "late_wave_below_resolution_amplitude": bool(
                        late_from_initial < resolution_amplitude_fraction
                    ),
                    "sampled_wave_nonmonotonicity": bool(
                        minimum_is_interior
                        and late_index > minimum_index
                        and late_from_minimum >= nonmonotonicity_ratio
                    ),
                    "regrowth_candidate": bool(
                        wave_resolution_resolved
                        and minimum_is_interior
                        and late_index > minimum_index
                        and late_from_minimum >= candidate_regrowth_ratio
                        and late_from_initial >= candidate_initial_fraction
                    ),
                    "peak_streak_l2": float(streak_values[streak_index]),
                    "peak_streak_time": float(times[streak_index]),
                    "peak_streak_on_final_boundary": bool(
                        streak_index == time_points - 1
                    ),
                    "wave_at_peak_streak": float(wave_values[streak_index]),
                    "peak_roll_l2": float(roll_values[roll_index]),
                    "peak_roll_time": float(times[roll_index]),
                    "peak_roll_on_final_boundary": bool(
                        roll_index == time_points - 1
                    ),
                    "streak_at_late_peak_wave": float(streak_values[late_index]),
                    "peak_streak_wave_product": float(joint_values[joint_index]),
                    "peak_streak_wave_product_time": float(times[joint_index]),
                    "selected_snapshots": selected_summary,
                    "maximum_interaction_exchange_defect": max(
                        row["interaction_exchange_defect"] for row in run_rows
                    ),
                    "maximum_mean_divergence_defect": max(
                        row["mean_divergence_defect"] for row in run_rows
                    ),
                    "maximum_wave_divergence_defect": max(
                        row["wave_divergence_defect"] for row in run_rows
                    ),
                    "maximum_mean_reality_defect": max(
                        row["mean_reality_defect"] for row in run_rows
                    ),
                    "maximum_mean_tail_fraction": maximum_mean_tail,
                    "maximum_wave_tail_fraction": maximum_wave_tail,
                    "maximum_wave_tail_fraction_all_samples": (
                        maximum_wave_tail_all
                    ),
                    "maximum_wave_h2_overflow_fraction": maximum_h2_overflow,
                    "maximum_wave_h2_overflow_fraction_all_samples": (
                        maximum_h2_overflow_all
                    ),
                    "wave_resolution_resolved": wave_resolution_resolved,
                    "nfev": float(trajectory.nfev),
                }
            )

    write_selected_snapshots(
        directory / "selected_snapshots.npz",
        selected_snapshot_records,
        discretization=discretization,
        diagnostic_quadrature_order=diagnostic_quadrature_order,
        diagnostic_z_points=diagnostic_z_points,
        streamwise_mode=int(streamwise_mode),
        coordinate_system=coordinate_system,
        source_config_sha256=source_config_sha256,
        config_digest=directory.name,
        seed_artifact_sha256=seed_artifact_sha256,
        source_tree_sha256=str(metadata["source_tree_sha256"]),
        source_git_commit=str(metadata["git_commit"]),
    )
    np.savez_compressed(
        directory / "peak_streak_snapshots.npz",
        means=np.asarray(peak_snapshot_means),
        streaks=np.asarray(
            [mean[:, 0, :].T for mean in peak_snapshot_means]
        ),
        roll_ys=np.asarray(
            [mean[:, 1, :].T for mean in peak_snapshot_means]
        ),
        roll_zs=np.asarray(
            [mean[:, 2, :].T for mean in peak_snapshot_means]
        ),
        nus=np.asarray(peak_snapshot_nus),
        amplitude_factors=np.asarray(peak_snapshot_amplitudes),
        times=np.asarray(peak_snapshot_times),
        z_mode_numbers=discretization.z_mode_numbers,
        hermite_modes=np.array([discretization.hermite_modes]),
        fourier_modes=np.array([discretization.fourier_modes]),
        scale=np.array([discretization.scale]),
        coordinate_system=np.array([coordinate_system]),
        peak_selection=np.array(["maximum_over_configured_time_samples"]),
        seed_artifact_sha256=np.array([seed_artifact_sha256]),
        source_oblique_seed_sha256=np.array(
            [seed_file_sha256 if seed_file_sha256 is not None else "generated"]
        ),
        source_tree_sha256=np.array([str(metadata["source_tree_sha256"])]),
        config_digest=np.array([directory.name]),
    )
    fields = tuple(series_rows[0])
    write_csv(directory / "series.csv", series_rows, fields)
    write_json(directory / "runs.json", summaries)
    write_json(
        directory / "discretization.json",
        {
            "hermite_modes": discretization.hermite_modes,
            "fourier_modes": discretization.fourier_modes,
            "mode_count": discretization.mode_count,
            "scale": discretization.scale,
            "quadrature_order": discretization.resolved_quadrature_order,
            "z_points": discretization.resolved_z_points,
            "mean_reduced_dimension": reference_model.mean_space.reduced_dimension,
            "wave_reduced_dimension": reference_model.wave_space.reduced_dimension,
        },
    )
    write_json(
        directory / "summary.json",
        {
            "evidence_level": "raw finite-dimensional RNL mechanism scout",
            "conjecture_status": (
                "not tested: this pilot covers only the enhanced-dissipation "
                "window, not the O(nu^-1) late-regrowth window"
            ),
            "initial_condition": (
                "zero mean plus a saved optimized beta=+-b reflection pair"
                if seed_kind == "saved_oblique_pair"
                else (
                    "zero mean plus a deterministic projected beta=+-b "
                    "oblique pair; u,v have equal signs and w has opposite signs"
                )
            ),
            "seed_kind": seed_kind,
            "seed_path": (
                str(configured_seed_path)
                if seed_kind == "saved_oblique_pair"
                else None
            ),
            "seed_file_sha256": seed_file_sha256,
            "seed_source_hermite_modes": seed_source_hermite_modes,
            "seed_source_scale": seed_source_scale,
            "seed_raw_projection_defect": raw_projection_defect,
            "coordinate_system": coordinate_system,
            "normalization": (
                "mean + (q exp(i alpha x) + c.c.) / sqrt(2); "
                "initial exact-H2 norm = amplitude_factor * nu"
            ),
            "seed_h2": reference_model.h2_breakdown(unit_state).total,
            "seed_wave_l2": reference_model.l2_breakdown(unit_state).wave,
            "seed_tail_fraction": _tensor_tail_fraction(unit_state.wave),
            "seed_spanwise_mode": seed_spanwise_mode,
            "reynolds_stress_spanwise_mode": 2 * abs(seed_spanwise_mode),
            "unit_seed_roll_forcing_l2": _component_l2(
                unit_mean_forcing, (1, 2)
            ),
            "nonmonotonicity_ratio": nonmonotonicity_ratio,
            "candidate_regrowth_ratio": candidate_regrowth_ratio,
            "candidate_initial_fraction": candidate_initial_fraction,
            "tail_fraction_tolerance": tail_fraction_tolerance,
            "resolution_amplitude_fraction": resolution_amplitude_fraction,
            "run_count": len(summaries),
            "all_runs_wave_resolution_resolved": all(
                bool(row["wave_resolution_resolved"]) for row in summaries
            ),
            "any_sampled_wave_nonmonotonicity": any(
                bool(row["sampled_wave_nonmonotonicity"]) for row in summaries
            ),
            "any_regrowth_candidate": any(
                bool(row["regrowth_candidate"]) for row in summaries
            ),
            "maximum_interaction_exchange_defect": max(
                float(row["maximum_interaction_exchange_defect"])
                for row in summaries
            ),
            "runs": summaries,
        },
    )
    write_json(directory / "metadata.json", metadata)
    return directory.resolve()
