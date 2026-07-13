"""Reachable-streak generation and frozen-spectrum candidate workflow."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from couette.io import build_metadata, prepare_run_directory, write_csv, write_json
from couette.models.frozen_streak import (
    FrozenStreakOperator,
    FrozenStreakParameters,
    lift_coefficients,
    lifted_tail_fraction,
    reproject_coefficients,
)
from couette.models.reachable_streak import (
    ReachableStreakParameters,
    generate_reachable_streak,
)
from couette.numerics.hermite import HermiteFourierDiscretization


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


def _complex_parts(value: complex) -> dict[str, float]:
    return {"imag": float(value.imag), "real": float(value.real)}


def _profile_difference(
    low: np.ndarray,
    high: np.ndarray,
    low_discretization: HermiteFourierDiscretization,
    high_discretization: HermiteFourierDiscretization,
) -> float:
    lifted = lift_coefficients(
        low.T[:, None, :], low_discretization, high_discretization, 1
    )[:, 0, :].T
    return float(np.linalg.norm(high - lifted) / max(np.linalg.norm(high), 1e-300))


def run_frozen_streak(config: dict[str, Any], repository_root: Path) -> Path:
    """Generate a reachable profile and screen its frozen discrete spectrum."""
    run_config = {key: value for key, value in config.items() if key != "output_root"}
    metadata = build_metadata(repository_root, run_config)
    output_root = Path(config.get("output_root", "results"))
    if not output_root.is_absolute():
        output_root = repository_root / output_root
    directory = prepare_run_directory(
        output_root,
        "frozen_streak",
        run_config,
        source_tree_sha256=str(metadata["source_tree_sha256"]),
    )

    slow_time = float(config["slow_time"])
    roll_mode = int(config.get("roll_mode", 1))
    amplitude = float(config.get("amplitude", 1.0))
    streamwise_mode = int(config["streamwise_mode"])
    if streamwise_mode == 0:
        raise ValueError("streamwise_mode must be nonzero")
    raw_nus = config.get("nus")
    if not isinstance(raw_nus, list) or not raw_nus:
        raise ValueError("nus must be a nonempty list")
    nus = np.asarray(raw_nus, dtype=float)
    if not np.all(np.isfinite(nus)) or np.any(nus <= 0):
        raise ValueError("all nu values must be finite and positive")

    base_discretization = _discretization(dict(config["base_discretization"]))
    refined_discretization = _discretization(
        dict(config["refined_discretization"])
    )
    if base_discretization.scale != refined_discretization.scale:
        raise ValueError("base and refined Hermite scales must match for lifting")
    if refined_discretization.hermite_modes < base_discretization.hermite_modes:
        raise ValueError("refined Hermite truncation must contain the base truncation")
    if refined_discretization.fourier_modes < base_discretization.fourier_modes:
        raise ValueError("refined Fourier truncation must contain the base truncation")

    orbit_options = {
        "slow_time": slow_time,
        "roll_mode": roll_mode,
        "amplitude": amplitude,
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
    profile_difference = _profile_difference(
        base_snapshot.streak,
        refined_snapshot.streak,
        base_discretization,
        refined_discretization,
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
            "construction": {
                "artifact_hash_contract": (
                    "SHA-256(parameters, discretization, S, R_y, R_z)"
                ),
                "initial_streamfunction": (
                    "amplitude * h_0(y/initial_width) * sin(2*pi*roll_mode*z)"
                ),
                "orbit": "unit-viscosity 2D Navier-Stokes plus forced scalar streak",
                "stage_1_exact_scaling": (
                    "u^nu(t)=(S(nu*t),nu*R_y(nu*t),nu*R_z(nu*t))"
                ),
            },
            "profile_refinement_relative_difference": profile_difference,
            "refined": refined_snapshot.diagnostics,
            "scale_scan": [
                {
                    "diagnostics": snapshot.diagnostics,
                    "scale": scale,
                }
                for scale, _, snapshot in scale_snapshots
            ],
        },
    )

    discrete_tolerance = float(config.get("discrete_residual_tolerance", 1e-9))
    lifted_tolerance = float(config.get("lifted_residual_tolerance", 0.2))
    eigenvalue_tolerance = float(config.get("eigenvalue_drift_tolerance", 0.1))
    profile_tolerance = float(config.get("profile_refinement_tolerance", 0.05))
    scale_tolerance = float(config.get("scale_drift_tolerance", 0.25))
    scale_overlap_tolerance = float(config.get("scale_overlap_tolerance", 0.5))
    symmetry_tolerance = float(config.get("symmetry_tolerance", 1e-8))
    convergence_rows: list[dict[str, Any]] = []
    residual_entries: list[dict[str, Any]] = []
    scale_rows: list[dict[str, Any]] = []
    isolation_entries: list[dict[str, Any]] = []
    uniformity_entries: list[dict[str, Any]] = []
    eigenvalues: list[complex] = []
    right_vectors: list[np.ndarray] = []
    left_vectors: list[np.ndarray] = []

    _, base_derivative, _ = base_discretization.operators()
    base_wavenumbers = base_discretization.z_wavenumbers[None, :]
    base_roll_gradient = float(
        np.sqrt(
            np.linalg.norm(base_derivative @ base_snapshot.roll_y) ** 2
            + np.linalg.norm(base_derivative @ base_snapshot.roll_z) ** 2
            + np.linalg.norm(1j * base_wavenumbers * base_snapshot.roll_y) ** 2
            + np.linalg.norm(1j * base_wavenumbers * base_snapshot.roll_z) ** 2
        )
    )
    for nu in nus:
        parameters = FrozenStreakParameters(float(nu), streamwise_mode)
        base_operator = FrozenStreakOperator(
            parameters, base_discretization, base_snapshot.streak
        )
        refined_operator = FrozenStreakOperator(
            parameters, refined_discretization, refined_snapshot.streak
        )
        base_candidate = base_operator.leading_candidate()
        refined_candidate = refined_operator.leading_candidate()

        base_tensor = base_candidate.right_vector.reshape(
            base_discretization.mode_count,
            3,
            base_discretization.hermite_modes,
        )
        lifted = lift_coefficients(
            base_tensor, base_discretization, refined_discretization, 3
        )
        lifted_residual_tensor = (
            refined_operator.apply(lifted) - base_candidate.eigenvalue * lifted
        )
        lifted_residual = float(
            np.linalg.norm(lifted_residual_tensor)
            / max(np.linalg.norm(lifted), 1e-300)
        )
        lifted_divergence = float(
            np.linalg.norm(refined_operator.divergence(lifted))
            / max(np.linalg.norm(lifted), 1e-300)
        )
        tail = lifted_tail_fraction(
            lifted_residual_tensor, base_discretization, refined_discretization
        )
        nearest_refined = refined_candidate.all_eigenvalues[
            np.argmin(
                np.abs(refined_candidate.all_eigenvalues - base_candidate.eigenvalue)
            )
        ]
        eigenvalue_drift = float(abs(nearest_refined - base_candidate.eigenvalue))

        negative_operator = FrozenStreakOperator(
            FrozenStreakParameters(float(nu), -streamwise_mode),
            base_discretization,
            base_snapshot.streak,
        )
        negative_candidate = negative_operator.leading_candidate()
        symmetry_error = float(
            np.min(
                np.abs(
                    negative_candidate.all_eigenvalues
                    - np.conj(base_candidate.eigenvalue)
                )
            )
        )
        scale_drifts: list[float] = []
        scale_overlaps: list[float] = []
        for scale, scale_discretization, scale_snapshot in scale_snapshots:
            if np.isclose(scale, base_discretization.scale):
                scale_eigenvalue = base_candidate.eigenvalue
                scale_drift = 0.0
                scale_overlap = 1.0
            else:
                scale_operator = FrozenStreakOperator(
                    parameters, scale_discretization, scale_snapshot.streak
                )
                scale_candidate = scale_operator.leading_candidate()
                scale_eigenvalue = scale_candidate.eigenvalue
                scale_drift = float(abs(scale_eigenvalue - base_candidate.eigenvalue))
                reprojected = reproject_coefficients(
                    base_tensor,
                    base_discretization,
                    scale_discretization,
                    3,
                )
                reprojected = scale_operator.project(reprojected).ravel()
                scale_overlap = float(
                    abs(np.vdot(reprojected, scale_candidate.right_vector))
                    / max(
                        np.linalg.norm(reprojected)
                        * np.linalg.norm(scale_candidate.right_vector),
                        1e-300,
                    )
                )
            scale_drifts.append(scale_drift)
            scale_overlaps.append(scale_overlap)
            scale_rows.append(
                {
                    "nu": float(nu),
                    "scale": scale,
                    "eigenvalue_real": scale_eigenvalue.real,
                    "eigenvalue_imag": scale_eigenvalue.imag,
                    "drift_from_base": scale_drift,
                    "eigenvector_overlap": scale_overlap,
                }
            )
        maximum_scale_drift = max(scale_drifts)
        minimum_scale_overlap = min(scale_overlaps)
        converged = (
            base_candidate.discrete_residual <= discrete_tolerance
            and base_candidate.divergence_defect <= discrete_tolerance
            and lifted_residual <= lifted_tolerance
            and lifted_divergence <= lifted_tolerance
            and eigenvalue_drift <= eigenvalue_tolerance
            and profile_difference <= profile_tolerance
            and maximum_scale_drift <= scale_tolerance
            and minimum_scale_overlap >= scale_overlap_tolerance
            and symmetry_error <= symmetry_tolerance
        )
        status = "converged_discrete_candidate" if converged else "raw_candidate"

        convergence_rows.append(
            {
                "nu": float(nu),
                "base_real": base_candidate.eigenvalue.real,
                "base_imag": base_candidate.eigenvalue.imag,
                "nearest_refined_real": nearest_refined.real,
                "nearest_refined_imag": nearest_refined.imag,
                "eigenvalue_drift": eigenvalue_drift,
                "lifted_residual": lifted_residual,
                "lifted_divergence": lifted_divergence,
                "maximum_scale_drift": maximum_scale_drift,
                "minimum_scale_overlap": minimum_scale_overlap,
                "symmetry_error": symmetry_error,
                "status": status,
            }
        )
        residual_entries.append(
            {
                "discrete_divergence_defect": base_candidate.divergence_defect,
                "discrete_residual": base_candidate.discrete_residual,
                "lifted_divergence_defect": lifted_divergence,
                "lifted_residual": lifted_residual,
                "nu": float(nu),
                "residual_tail_fraction": tail,
            }
        )
        isolation_entries.append(
            {
                "condition_number": base_candidate.condition_number,
                "discrete_nearest_gap": base_candidate.nearest_gap,
                "discrete_only": True,
                "nu": float(nu),
            }
        )
        roll_modeling_proxy = float(
            nu * (base_snapshot.diagnostics["roll_l2"] + base_roll_gradient)
        )
        uniformity_entries.append(
            {
                "eigenvalue": _complex_parts(base_candidate.eigenvalue),
                "nu": float(nu),
                "profile_artifact_sha256": base_snapshot.diagnostics[
                    "artifact_sha256"
                ],
                "roll_omission_graph_norm_proxy": roll_modeling_proxy,
                "status": status,
            }
        )
        eigenvalues.append(base_candidate.eigenvalue)
        right_vectors.append(base_candidate.right_vector)
        left_vectors.append(base_candidate.left_vector)

    np.savez_compressed(
        directory / "eigenpair.npz",
        eigenvalues=np.asarray(eigenvalues),
        left_vectors=np.asarray(left_vectors),
        nus=nus,
        right_vectors=np.asarray(right_vectors),
    )
    write_csv(
        directory / "convergence.csv",
        convergence_rows,
        (
            "nu",
            "base_real",
            "base_imag",
            "nearest_refined_real",
            "nearest_refined_imag",
            "eigenvalue_drift",
            "lifted_residual",
            "lifted_divergence",
            "maximum_scale_drift",
            "minimum_scale_overlap",
            "symmetry_error",
            "status",
        ),
    )
    write_csv(
        directory / "scale_scan.csv",
        scale_rows,
        (
            "nu",
            "scale",
            "eigenvalue_real",
            "eigenvalue_imag",
            "drift_from_base",
            "eigenvector_overlap",
        ),
    )
    write_json(directory / "residual.json", {"entries": residual_entries})
    write_json(
        directory / "spectral_isolation.json",
        {
            "entries": isolation_entries,
            "warning": (
                "Finite-dimensional gaps and condition numbers are not a PDE "
                "resolvent bound."
            ),
        },
    )
    write_json(
        directory / "tail_bound.json",
        {
            "analytic_infinite_dimensional_bound_closed": False,
            "empirical_profile_tail_fraction": base_snapshot.diagnostics[
                "profile_tail_fraction"
            ],
            "profile_refinement_relative_difference": profile_difference,
            "warning": (
                "Hermite/Fourier refinement is numerical evidence, not an "
                "infinite-dimensional tail proof."
            ),
        },
    )
    write_json(directory / "uniformity.json", {"entries": uniformity_entries})
    write_json(
        directory / "discretization.json",
        {
            "base": {
                "fourier_modes": base_discretization.fourier_modes,
                "hermite_modes": base_discretization.hermite_modes,
                "quadrature_order": base_discretization.resolved_quadrature_order,
                "scale": base_discretization.scale,
                "z_points": base_discretization.resolved_z_points,
            },
            "basis": "Hermite(y) x Fourier(z) x fixed nonzero Fourier(k)",
            "domain": "(R/Z)_x x R_y x (R/Z)_z",
            "refined": {
                "fourier_modes": refined_discretization.fourier_modes,
                "hermite_modes": refined_discretization.hermite_modes,
                "quadrature_order": (
                    refined_discretization.resolved_quadrature_order
                ),
                "scale": refined_discretization.scale,
                "z_points": refined_discretization.resolved_z_points,
            },
        },
    )
    statuses = [str(row["status"]) for row in convergence_rows]
    write_json(
        directory / "summary.json",
        {
            "all_candidates_have_positive_real_part": all(
                value.real > 0 for value in eigenvalues
            ),
            "evidence_level": "numerical frozen-spectrum candidate",
            "maximum_real_part": max(value.real for value in eigenvalues),
            "stage_2_status": (
                "converged_discrete_candidate"
                if all(status == "converged_discrete_candidate" for status in statuses)
                else "raw_candidate"
            ),
            "validation_tolerances": {
                "discrete_residual": discrete_tolerance,
                "eigenvalue_drift": eigenvalue_tolerance,
                "lifted_residual_and_divergence": lifted_tolerance,
                "profile_refinement": profile_tolerance,
                "scale_drift": scale_tolerance,
                "scale_overlap": scale_overlap_tolerance,
                "symmetry": symmetry_tolerance,
            },
            "strict_pde_eigenvalue_validated": False,
        },
    )
    write_json(directory / "metadata.json", metadata)
    return directory.resolve()
