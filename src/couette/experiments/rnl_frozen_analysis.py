"""Frozen spectrum and exact-H2 transient analysis of RNL mean snapshots."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh, expm

from couette.diagnostics.nonmodal import (
    WeightedTransientPeak,
    WeightedTransientPoint,
    weighted_transient_growth_scan,
)
from couette.experiments.rnl_snapshot import (
    RNLPeakStreakSnapshot,
    load_rnl_peak_streak_snapshot,
)
from couette.io import build_metadata, prepare_run_directory, write_csv, write_json
from couette.models.frozen_streak import (
    FrozenStreakOperator,
    FrozenStreakParameters,
    MeanWaveOperator,
    SpectrumCandidate,
    lift_coefficients,
)
from couette.models.rnl import SingleStreamwiseModeRNL
from couette.numerics.hermite import ComplexArray, HermiteFourierDiscretization
from couette.numerics.solenoidal import HermiteFourierSolenoidalSpace

_OPERATOR_KINDS = ("zero", "pure", "full")
_MECHANISM_THRESHOLD_KEYS = (
    "relative_resolution_drift",
    "spectral_relative_materiality",
    "transient_relative_materiality",
)
_VALIDATION_THRESHOLD_KEYS = (
    "direction_overlap_defect",
    "discrete_residual",
    "divergence_defect",
    "eigenpair_lift_relative_residual",
    "eigenvector_tail_fraction",
    "generator_lift_defect",
    "h2_overflow_fraction",
    "profile_source_relative_drift",
    "projection_relative_drift",
    "spectral_abscissa_relative_drift",
    "transfer_efficiency_defect",
    "transient_log_peak_gain_drift",
    "transient_peak_time_ed_drift",
    "transient_tail_fraction",
)


def _discretization(raw: Any, name: str) -> HermiteFourierDiscretization:
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be a mapping")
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


def _artifact_path(value: Any, repository_root: Path, name: str) -> Path:
    if not isinstance(value, (str, Path)):
        raise ValueError(f"{name} must be a path")
    path = Path(value)
    if not path.is_absolute():
        path = repository_root / path
    path = path.resolve()
    if not path.is_dir():
        raise ValueError(f"{name} does not exist: {path}")
    return path


def _positive_values(config: dict[str, Any], key: str) -> np.ndarray:
    raw = config.get(key)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{key} must be a nonempty list")
    values = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError(f"all {key} values must be finite and positive")
    return values


def _validation_thresholds(config: dict[str, Any]) -> dict[str, float]:
    raw = config.get("validation_thresholds")
    if not isinstance(raw, dict):
        raise ValueError("validation_thresholds must be a mapping")
    missing = set(_VALIDATION_THRESHOLD_KEYS).difference(raw)
    extra = set(raw).difference(_VALIDATION_THRESHOLD_KEYS)
    if missing or extra:
        detail = []
        if missing:
            detail.append("missing " + ", ".join(sorted(missing)))
        if extra:
            detail.append("unknown " + ", ".join(sorted(extra)))
        raise ValueError("invalid validation_thresholds: " + "; ".join(detail))
    thresholds = {key: float(raw[key]) for key in _VALIDATION_THRESHOLD_KEYS}
    if any(not np.isfinite(value) or value < 0.0 for value in thresholds.values()):
        raise ValueError("validation thresholds must be finite and nonnegative")
    return thresholds


def _mechanism_thresholds(config: dict[str, Any]) -> dict[str, float]:
    raw = config.get("mechanism_thresholds")
    if not isinstance(raw, dict):
        raise ValueError("mechanism_thresholds must be a mapping")
    missing = set(_MECHANISM_THRESHOLD_KEYS).difference(raw)
    extra = set(raw).difference(_MECHANISM_THRESHOLD_KEYS)
    if missing or extra:
        detail = []
        if missing:
            detail.append("missing " + ", ".join(sorted(missing)))
        if extra:
            detail.append("unknown " + ", ".join(sorted(extra)))
        raise ValueError("invalid mechanism_thresholds: " + "; ".join(detail))
    thresholds = {key: float(raw[key]) for key in _MECHANISM_THRESHOLD_KEYS}
    if any(not np.isfinite(value) or value < 0.0 for value in thresholds.values()):
        raise ValueError("mechanism thresholds must be finite and nonnegative")
    return thresholds


def _scout_artifact_digest(directory: Path) -> str:
    """Bind the downstream run to all inputs that determine its snapshot."""
    digest = hashlib.sha256()
    names = (
        "config.json",
        "metadata.json",
        "runs.json",
        "seed.npz",
        "peak_streak_snapshots.npz",
    )
    for name in names:
        path = directory / name
        if name == "peak_streak_snapshots.npz" and not path.is_file():
            continue
        if not path.is_file():
            raise ValueError(f"RNL scout artifact is missing {path}")
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _scout_semantic_signature(directory: Path) -> dict[str, Any]:
    """Return the seed and peak-grid convention needed for a fair comparison."""
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read RNL artifact config: {directory}") from error
    if not isinstance(config, dict):
        raise ValueError("RNL artifact config.json must contain a mapping")

    seed_kind = str(config.get("seed_kind", "gaussian_oblique_pair"))
    seed: dict[str, Any] = {
        "kind": seed_kind,
        "spanwise_mode": int(config.get("seed_spanwise_mode", 1)),
    }
    if seed_kind == "saved_oblique_pair":
        seed_sha256 = config.get("seed_file_sha256")
        if not isinstance(seed_sha256, str) or len(seed_sha256) != 64:
            raise ValueError("saved RNL seed is missing its source SHA-256")
        seed["source_sha256"] = seed_sha256
    elif seed_kind == "gaussian_oblique_pair":
        seed.update(
            {
                "crossflow_ratio": float(config.get("seed_crossflow_ratio", 1.0)),
                "width": float(config.get("seed_width", 1.0)),
            }
        )
    elif seed_kind == "projected_random_oblique_pair":
        raw_discretization = config.get("discretization")
        if not isinstance(raw_discretization, dict):
            raise ValueError("random-seed RNL artifact is missing discretization")
        # A projected random coefficient vector is not naturally nested across
        # truncations.  Binding its native space prevents a false resolution
        # comparison between unrelated draws made with the same RNG seed.
        seed.update(
            {
                "fourier_modes": int(raw_discretization["fourier_modes"]),
                "hermite_decay": float(config.get("seed_hermite_decay", 1.5)),
                "hermite_modes": int(raw_discretization["hermite_modes"]),
                "random_seed": int(config.get("random_seed", 0)),
                "scale": float(raw_discretization.get("scale", 1.0)),
            }
        )
    else:
        raise ValueError(f"unsupported RNL seed kind: {seed_kind}")

    return {
        "final_time_factor": float(config["final_time_factor"]),
        "peak_selection": "maximum_over_configured_time_samples",
        "seed": seed,
        "time_points": int(config["time_points"]),
    }


def _relative_difference(left: ComplexArray, right: ComplexArray) -> float:
    return float(
        np.linalg.norm(left - right) / max(float(np.linalg.norm(right)), 1e-300)
    )


def _overlap(left: ComplexArray, right: ComplexArray) -> float:
    return float(
        abs(np.vdot(left, right))
        / max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1e-300)
    )


def _tensor_tail_fraction(coefficients: ComplexArray) -> float:
    total = float(np.vdot(coefficients, coefficients).real)
    if total == 0.0:
        return 0.0
    mask = np.zeros(coefficients.shape, dtype=bool)
    mask[:, :, -min(2, coefficients.shape[2]) :] = True
    if coefficients.shape[0] > 1:
        mask[0] = True
        mask[-1] = True
    return float(np.vdot(coefficients[mask], coefficients[mask]).real / total)


def _h2_overflow_fraction(
    operator: FrozenStreakOperator, reduced: ComplexArray
) -> float:
    full = operator.null_basis() @ reduced
    transformed = operator.h2_factor() @ full
    target = operator.discretization.hermite_modes + 2
    tensor = transformed.reshape(operator.discretization.mode_count, 3, target)
    total = float(np.vdot(tensor, tensor).real)
    overflow = float(np.vdot(tensor[:, :, -2:], tensor[:, :, -2:]).real)
    return overflow / max(total, 1e-300)


def _profile_diagnostics(snapshot: RNLPeakStreakSnapshot) -> dict[str, Any]:
    discretization = snapshot.discretization
    mean_space = HermiteFourierSolenoidalSpace(discretization, 0.0)
    mean_norm = max(float(np.linalg.norm(snapshot.mean)), 1e-300)
    _, derivative, _ = discretization.operators()
    streak_y = derivative @ snapshot.streak
    streak_z = snapshot.streak * (1j * discretization.z_wavenumbers[None, :])
    return {
        "coordinate_system": snapshot.coordinate_system,
        "coordinate_system_source": snapshot.coordinate_system_source,
        "mean_divergence_defect": float(
            np.linalg.norm(mean_space.divergence(snapshot.mean)) / mean_norm
        ),
        "mean_reality_defect": float(
            np.linalg.norm(
                SingleStreamwiseModeRNL.sharp_tensor(snapshot.mean) - snapshot.mean
            )
            / mean_norm
        ),
        "mean_tail_fraction": _tensor_tail_fraction(snapshot.mean),
        "reconstructed_streak_l2": snapshot.reconstructed_peak_streak_l2,
        "reported_native_streak_l2": snapshot.reported_peak_streak_l2,
        "roll_l2": float(np.linalg.norm(snapshot.mean[:, 1:, :])),
        "sampled_peak_time": snapshot.time,
        "source": snapshot.source,
        "source_config_digest": snapshot.config_digest,
        "source_git_commit": snapshot.source_git_commit,
        "source_oblique_seed_sha256": snapshot.source_oblique_seed_sha256,
        "source_tree_sha256": snapshot.source_tree_sha256,
        "streak_l2": float(np.linalg.norm(snapshot.streak)),
        "streak_linf_collocation": float(
            np.max(np.abs(discretization.evaluate(snapshot.streak)))
        ),
        "streak_y_linf_collocation": float(
            np.max(np.abs(discretization.evaluate(streak_y)))
        ),
        "streak_z_linf_collocation": float(
            np.max(np.abs(discretization.evaluate(streak_z)))
        ),
    }


def _operators(
    snapshot: RNLPeakStreakSnapshot,
) -> dict[str, FrozenStreakOperator]:
    parameters = FrozenStreakParameters(snapshot.nu, snapshot.streamwise_mode)
    zero_streak = np.zeros_like(snapshot.streak)
    return {
        "zero": FrozenStreakOperator(
            parameters, snapshot.discretization, zero_streak
        ),
        "pure": FrozenStreakOperator(
            parameters, snapshot.discretization, snapshot.streak
        ),
        "full": MeanWaveOperator(
            parameters,
            snapshot.discretization,
            snapshot.streak,
            snapshot.roll_y,
            snapshot.roll_z,
        ),
    }


def _matrix_diagnostics(
    operator: FrozenStreakOperator,
) -> tuple[ComplexArray, SpectrumCandidate, dict[str, float], ComplexArray]:
    candidate = operator.leading_candidate()
    matrix = operator.reduced_matrix()
    hermitian_values, hermitian_vectors = eigh(
        0.5 * (matrix + matrix.conj().T)
    )
    numerical_abscissa = float(hermitian_values[-1].real)
    numerical_vector = np.asarray(hermitian_vectors[:, -1], dtype=complex)
    departure_squared = max(
        float(
            np.linalg.norm(matrix, "fro") ** 2
            - np.sum(np.abs(candidate.all_eigenvalues) ** 2)
        ),
        0.0,
    )
    tensor = candidate.right_vector.reshape(
        operator.discretization.mode_count,
        3,
        operator.discretization.hermite_modes,
    )
    return matrix, candidate, {
        "condition_number": candidate.condition_number,
        "discrete_residual": candidate.discrete_residual,
        "divergence_defect": candidate.divergence_defect,
        "henrici_departure": float(np.sqrt(departure_squared)),
        "nearest_gap": candidate.nearest_gap,
        "numerical_abscissa": numerical_abscissa,
        "right_vector_tail_fraction": _tensor_tail_fraction(tensor),
        "spectral_abscissa": float(candidate.eigenvalue.real),
    }, numerical_vector


def _lift_reduced_raw(
    vector: ComplexArray,
    source: FrozenStreakOperator,
    target: FrozenStreakOperator,
) -> ComplexArray:
    full = source.null_basis() @ vector
    tensor = full.reshape(
        source.discretization.mode_count,
        3,
        source.discretization.hermite_modes,
    )
    lifted = lift_coefficients(
        tensor, source.discretization, target.discretization, 3
    )
    projected = target.project(lifted).ravel()
    return np.asarray(target.null_basis().conj().T @ projected, dtype=complex)


def _eigenpair_transfer(
    base_candidate: SpectrumCandidate,
    refined_candidate: SpectrumCandidate,
    base_operator: FrozenStreakOperator,
    refined_operator: FrozenStreakOperator,
) -> dict[str, float]:
    tensor = base_candidate.right_vector.reshape(
        base_operator.discretization.mode_count,
        3,
        base_operator.discretization.hermite_modes,
    )
    lifted = lift_coefficients(
        tensor,
        base_operator.discretization,
        refined_operator.discretization,
        3,
    )
    lifted_norm = max(float(np.linalg.norm(lifted)), 1e-300)
    refined_applied = refined_operator.apply(lifted)
    modal_applied = base_candidate.eigenvalue * lifted
    residual = refined_applied - modal_applied
    divergence = refined_operator.divergence(lifted)
    nearest = refined_candidate.all_eigenvalues[
        int(
            np.argmin(
                np.abs(
                    refined_candidate.all_eigenvalues
                    - base_candidate.eigenvalue
                )
            )
        )
    ]
    return {
        "leading_eigenvector_overlap": _overlap(
            lifted.ravel(), refined_candidate.right_vector
        ),
        "lifted_divergence_defect": float(
            np.linalg.norm(divergence) / lifted_norm
        ),
        "lifted_eigen_residual": float(np.linalg.norm(residual) / lifted_norm),
        "lifted_eigen_relative_residual": float(
            np.linalg.norm(residual)
            / max(
                float(np.linalg.norm(refined_applied)),
                float(np.linalg.norm(modal_applied)),
                1e-300,
            )
        ),
        "nearest_refined_eigenvalue_drift": float(
            abs(nearest - base_candidate.eigenvalue)
        ),
    }


def _refined_times(
    coarse_times: np.ndarray, peak_time: float, refinement_points: int
) -> np.ndarray:
    if refinement_points < 3 or coarse_times.size < 3:
        return coarse_times
    index = int(np.argmin(np.abs(coarse_times - peak_time)))
    if index == 0 or index == coarse_times.size - 1:
        return coarse_times
    local = np.linspace(
        coarse_times[index - 1],
        coarse_times[index + 1],
        refinement_points,
    )
    return np.unique(np.concatenate((coarse_times, local)))


def _independent_transient_scan(
    matrix: ComplexArray,
    coarse_times: np.ndarray,
    input_factor: ComplexArray,
    refinement_points: int,
) -> tuple[list[WeightedTransientPoint], WeightedTransientPeak]:
    """Scan and locally refine one resolution without recomputing coarse times."""
    coarse_points, coarse_peak = weighted_transient_growth_scan(
        matrix, coarse_times, input_factor
    )
    times = _refined_times(
        coarse_times, coarse_peak.point.time, refinement_points
    )
    additional_times = np.asarray(
        [
            time
            for time in times
            if not np.any(
                np.isclose(coarse_times, time, rtol=1e-13, atol=1e-15)
            )
        ],
        dtype=float,
    )
    if additional_times.size == 0:
        return coarse_points, coarse_peak

    additional_points, additional_peak = weighted_transient_growth_scan(
        matrix, additional_times, input_factor
    )
    points = sorted(
        [*coarse_points, *additional_points], key=lambda point: point.time
    )
    peak = max(
        (coarse_peak, additional_peak), key=lambda candidate: candidate.point.gain
    )
    peak = replace(
        peak,
        on_time_boundary=bool(
            np.isclose(peak.point.time, times[0])
            or np.isclose(peak.point.time, times[-1])
        ),
    )
    return points, peak


def _gains_at_times(
    points: list[WeightedTransientPoint], times: np.ndarray
) -> np.ndarray:
    gains: list[float] = []
    point_times = np.asarray([point.time for point in points], dtype=float)
    for time in times:
        matches = np.flatnonzero(
            np.isclose(point_times, time, rtol=1e-13, atol=1e-15)
        )
        if matches.size != 1:
            raise RuntimeError("transient scan does not contain each coarse time once")
        gains.append(points[int(matches[0])].gain)
    return np.asarray(gains, dtype=float)


def _relative_resolution_drift(base: float, refined: float) -> float:
    return float(
        abs(base - refined) / max(abs(base), abs(refined), 1e-300)
    )


def _one_mechanism_contrast(
    *,
    base_spectral_effect: float,
    refined_spectral_effect: float,
    base_spectral_reference: float,
    refined_spectral_reference: float,
    base_gain_effects: np.ndarray,
    refined_gain_effects: np.ndarray,
    time_factors: np.ndarray,
    thresholds: dict[str, float],
    spectral_participants_converged: bool,
    transient_participants_converged: bool,
) -> dict[str, Any]:
    base_spectral_relative = float(
        base_spectral_effect / max(abs(base_spectral_reference), 1e-12)
    )
    refined_spectral_relative = float(
        refined_spectral_effect / max(abs(refined_spectral_reference), 1e-12)
    )
    base_index = int(np.argmax(np.abs(base_gain_effects)))
    refined_index = int(np.argmax(np.abs(refined_gain_effects)))
    base_transient_effect = float(base_gain_effects[base_index])
    refined_transient_effect = float(refined_gain_effects[refined_index])
    spectral_below_materiality = bool(
        max(abs(base_spectral_relative), abs(refined_spectral_relative))
        <= thresholds["spectral_relative_materiality"]
    )
    transient_below_materiality = bool(
        max(abs(base_transient_effect), abs(refined_transient_effect))
        <= thresholds["transient_relative_materiality"]
    )
    spectral_resolution_drift = _relative_resolution_drift(
        base_spectral_relative, refined_spectral_relative
    )
    transient_signed_curve_drift = float(
        np.max(np.abs(base_gain_effects - refined_gain_effects))
        / max(
            float(np.max(np.abs(base_gain_effects))),
            float(np.max(np.abs(refined_gain_effects))),
            1e-300,
        )
    )
    transient_peak_time_drift = float(
        abs(time_factors[base_index] - time_factors[refined_index])
        / max(float(np.ptp(time_factors)), 1e-300)
    )
    spectral_contrast_converged = bool(
        spectral_resolution_drift
        <= thresholds["relative_resolution_drift"]
    )
    transient_contrast_converged = bool(
        transient_signed_curve_drift
        <= thresholds["relative_resolution_drift"]
        and transient_peak_time_drift
        <= thresholds["relative_resolution_drift"]
    )
    if not spectral_participants_converged:
        spectral_classification = "unresolved_participant_screen"
    elif spectral_below_materiality:
        spectral_classification = "below_declared_materiality"
    elif spectral_contrast_converged:
        spectral_classification = "converged_material_contrast"
    else:
        spectral_classification = "unresolved_material_contrast"
    if not transient_participants_converged:
        transient_classification = "unresolved_participant_screen"
    elif transient_below_materiality:
        transient_classification = "below_declared_materiality"
    elif transient_contrast_converged:
        transient_classification = "converged_material_contrast"
    else:
        transient_classification = "unresolved_material_contrast"

    below_materiality = bool(
        spectral_below_materiality and transient_below_materiality
    )
    contrast_converged = bool(
        spectral_contrast_converged and transient_contrast_converged
    )
    participants_converged = bool(
        spectral_participants_converged and transient_participants_converged
    )
    if not participants_converged:
        classification = "unresolved_participant_screen"
    elif below_materiality:
        classification = "below_declared_materiality"
    elif (
        spectral_classification
        in {"below_declared_materiality", "converged_material_contrast"}
        and transient_classification
        in {"below_declared_materiality", "converged_material_contrast"}
    ):
        classification = "converged_material_contrast"
    else:
        classification = "unresolved_material_contrast"
    return {
        "base_max_relative_transient_gain_effect": base_transient_effect,
        "base_max_transient_effect_time_factor": float(time_factors[base_index]),
        "base_spectral_effect": base_spectral_effect,
        "base_spectral_relative_effect": base_spectral_relative,
        "below_declared_materiality": below_materiality,
        "classification": classification,
        "contrast_converged": contrast_converged,
        "participants_converged": participants_converged,
        "refined_max_relative_transient_gain_effect": refined_transient_effect,
        "refined_max_transient_effect_time_factor": float(
            time_factors[refined_index]
        ),
        "refined_spectral_effect": refined_spectral_effect,
        "refined_spectral_relative_effect": refined_spectral_relative,
        "spectral_relative_resolution_drift": spectral_resolution_drift,
        "spectral_classification": spectral_classification,
        "spectral_contrast_converged": spectral_contrast_converged,
        "spectral_participants_converged": spectral_participants_converged,
        "spectral_below_declared_materiality": spectral_below_materiality,
        "transient_below_declared_materiality": transient_below_materiality,
        "transient_classification": transient_classification,
        "transient_contrast_converged": transient_contrast_converged,
        "transient_participants_converged": transient_participants_converged,
        "transient_peak_time_factor_drift": transient_peak_time_drift,
        "transient_signed_curve_relative_drift": (
            transient_signed_curve_drift
        ),
    }


def _mechanism_contrasts(
    operator_summaries: dict[str, Any],
    coarse_gains: dict[str, dict[str, np.ndarray]],
    time_factors: np.ndarray,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    zero = operator_summaries["zero"]
    contrasts: dict[str, Any] = {}
    for kind in ("pure", "full"):
        summary = operator_summaries[kind]
        spectral_participants_converged = bool(
            summary["discrete_screen"]["spectrum_converged"]
            and zero["discrete_screen"]["spectrum_converged"]
        )
        transient_participants_converged = bool(
            summary["discrete_screen"]["transient_converged"]
            and zero["discrete_screen"]["transient_converged"]
        )
        contrasts[f"{kind}_relative_to_zero"] = _one_mechanism_contrast(
            base_spectral_effect=(
                summary["base_spectral_abscissa"]
                - zero["base_spectral_abscissa"]
            ),
            refined_spectral_effect=(
                summary["refined_spectral_abscissa"]
                - zero["refined_spectral_abscissa"]
            ),
            base_spectral_reference=zero["base_spectral_abscissa"],
            refined_spectral_reference=zero["refined_spectral_abscissa"],
            base_gain_effects=(
                coarse_gains[kind]["base"] / coarse_gains["zero"]["base"]
                - 1.0
            ),
            refined_gain_effects=(
                coarse_gains[kind]["refined"]
                / coarse_gains["zero"]["refined"]
                - 1.0
            ),
            time_factors=time_factors,
            thresholds=thresholds,
            spectral_participants_converged=spectral_participants_converged,
            transient_participants_converged=transient_participants_converged,
        )
    full = operator_summaries["full"]
    pure = operator_summaries["pure"]
    contrasts["full_roll_increment_relative_to_pure"] = _one_mechanism_contrast(
        base_spectral_effect=(
            full["base_spectral_abscissa"] - pure["base_spectral_abscissa"]
        ),
        refined_spectral_effect=(
            full["refined_spectral_abscissa"]
            - pure["refined_spectral_abscissa"]
        ),
        base_spectral_reference=pure["base_spectral_abscissa"],
        refined_spectral_reference=pure["refined_spectral_abscissa"],
        base_gain_effects=(
            coarse_gains["full"]["base"] / coarse_gains["pure"]["base"]
            - 1.0
        ),
        refined_gain_effects=(
            coarse_gains["full"]["refined"]
            / coarse_gains["pure"]["refined"]
            - 1.0
        ),
        time_factors=time_factors,
        thresholds=thresholds,
        spectral_participants_converged=bool(
            full["discrete_screen"]["spectrum_converged"]
            and pure["discrete_screen"]["spectrum_converged"]
        ),
        transient_participants_converged=bool(
            full["discrete_screen"]["transient_converged"]
            and pure["discrete_screen"]["transient_converged"]
        ),
    )
    return {
        "comparisons": contrasts,
        "policy": (
            "Each spectral or transient channel first requires both participant "
            "operator screens to converge. A gated contrast below its declared "
            "relative materiality threshold is screen-negative even when its "
            "tiny nonzero difference is not relatively converged. Material "
            "contrasts require signed base/refined curve and peak-location "
            "agreement within the declared relative-drift bound."
        ),
        "thresholds": thresholds,
    }


def _energy_budget(
    budget_operator: FrozenStreakOperator,
    evaluated_operator: FrozenStreakOperator,
    reduced: ComplexArray,
    *,
    budget_operator_kind: str,
    evaluated_operator_kind: str,
) -> dict[str, Any]:
    full = budget_operator.null_basis() @ reduced
    tensor = full.reshape(
        budget_operator.discretization.mode_count,
        3,
        budget_operator.discretization.hermite_modes,
    )
    budget = budget_operator.energy_budget(tensor)
    evaluated_rate = float(
        np.vdot(tensor, evaluated_operator.apply(tensor)).real
    )
    remainder = evaluated_rate - budget.operator_rate
    return {
        "base_shear_production": budget.base_shear_production,
        "budget_closure_scope": budget_operator_kind,
        "closure_defect": budget.closure_defect,
        "evaluated_operator_kind": evaluated_operator_kind,
        "evaluated_operator_rate": evaluated_rate,
        "budget_operator_rate": budget.operator_rate,
        "evaluated_minus_budget_operator_rate": remainder,
        "full_mean_roll_remainder": (
            remainder if evaluated_operator_kind == "full" else 0.0
        ),
        "spanwise_push_over_production": budget.spanwise_push_over_production,
        "viscous_dissipation": budget.viscous_dissipation,
        "wall_normal_streak_shear_production": (
            budget.wall_normal_streak_shear_production
        ),
    }


def _upper_check(value: float | None, upper_bound: float) -> dict[str, Any]:
    return {
        "passed": bool(
            value is not None and np.isfinite(value) and value <= upper_bound
        ),
        "upper_bound": upper_bound,
        "value": value,
    }


def _false_check(value: bool) -> dict[str, Any]:
    return {"passed": not value, "required": False, "value": value}


def _discrete_screen(
    *,
    kind: str,
    profile: dict[str, Any],
    base_spectrum: dict[str, float],
    refined_spectrum: dict[str, float],
    eigenpair_transfer: dict[str, float],
    validation: dict[str, Any],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    spectral_scale = max(
        abs(base_spectrum["spectral_abscissa"]),
        abs(refined_spectrum["spectral_abscissa"]),
        1e-12,
    )
    spectrum_checks = {
        "discrete_residual": _upper_check(
            max(
                base_spectrum["discrete_residual"],
                refined_spectrum["discrete_residual"],
            ),
            thresholds["discrete_residual"],
        ),
        "divergence_defect": _upper_check(
            max(
                base_spectrum["divergence_defect"],
                refined_spectrum["divergence_defect"],
                eigenpair_transfer["lifted_divergence_defect"],
            ),
            thresholds["divergence_defect"],
        ),
        "eigenpair_lift_relative_residual": _upper_check(
            eigenpair_transfer["lifted_eigen_relative_residual"],
            thresholds["eigenpair_lift_relative_residual"],
        ),
        "energy_rate_identity_defect": _upper_check(
            max(
                validation["base_leading_energy_rate_identity_defect"],
                validation["base_numerical_energy_rate_identity_defect"],
                validation["refined_leading_energy_rate_identity_defect"],
                validation["refined_numerical_energy_rate_identity_defect"],
            ),
            thresholds["discrete_residual"],
        ),
        "eigenvector_tail_fraction": _upper_check(
            max(
                base_spectrum["right_vector_tail_fraction"],
                refined_spectrum["right_vector_tail_fraction"],
                validation["base_numerical_vector_tail_fraction"],
                validation["refined_numerical_vector_tail_fraction"],
            ),
            thresholds["eigenvector_tail_fraction"],
        ),
        "spectral_abscissa_relative_drift": _upper_check(
            abs(
                refined_spectrum["spectral_abscissa"]
                - base_spectrum["spectral_abscissa"]
            )
            / spectral_scale,
            thresholds["spectral_abscissa_relative_drift"],
        ),
    }
    transient_checks = {
        "adjoint_residual": _upper_check(
            max(
                validation["base_adjoint_residual"],
                validation["refined_adjoint_residual"],
            ),
            thresholds["discrete_residual"],
        ),
        "direction_overlap_defect": _upper_check(
            max(
                1.0 - validation["input_direction_h2_overlap"],
                1.0 - validation["final_direction_overlap"],
            ),
            thresholds["direction_overlap_defect"],
        ),
        "generator_lift_defect": _upper_check(
            validation["generator_lift_defect"],
            thresholds["generator_lift_defect"],
        ),
        "h2_input_norm_defect": _upper_check(
            max(
                validation["base_h2_input_norm_defect"],
                validation["refined_h2_input_norm_defect"],
            ),
            thresholds["discrete_residual"],
        ),
        "h2_overflow_fraction": _upper_check(
            max(
                validation["base_h2_overflow_fraction"],
                validation["refined_h2_overflow_fraction"],
            ),
            thresholds["h2_overflow_fraction"],
        ),
        "peak_on_final_boundary": _false_check(
            bool(
                validation["base_peak_on_final_boundary"]
                or validation["refined_peak_on_final_boundary"]
            )
        ),
        "primal_residual": _upper_check(
            max(
                validation["base_primal_residual"],
                validation["refined_primal_residual"],
            ),
            thresholds["discrete_residual"],
        ),
        "tail_fraction": _upper_check(
            max(
                validation["base_tail_fraction"],
                validation["refined_tail_fraction"],
            ),
            thresholds["transient_tail_fraction"],
        ),
        "transfer_efficiency_defect": _upper_check(
            abs(1.0 - validation["transfer_efficiency"]),
            thresholds["transfer_efficiency_defect"],
        ),
        "transient_log_peak_gain_drift": _upper_check(
            validation["log_peak_gain_drift"],
            thresholds["transient_log_peak_gain_drift"],
        ),
        "transient_peak_time_ed_drift": _upper_check(
            validation[
                "refined_peak_time_drift_in_enhanced_dissipation_units"
            ],
            thresholds["transient_peak_time_ed_drift"],
        ),
    }
    profile_checks: dict[str, dict[str, Any]] = {}
    if kind != "zero":
        profile_checks = {
            "profile_source_relative_drift": _upper_check(
                max(
                    profile["mean_source_drift_on_base_target"],
                    profile["mean_source_drift_on_refined_target"],
                ),
                thresholds["profile_source_relative_drift"],
            ),
            "projection_relative_drift": _upper_check(
                (
                    max(
                        profile["base_projection_quadrature_drift"],
                        profile["refined_projection_quadrature_drift"],
                    )
                    if "base_projection_quadrature_drift" in profile
                    and "refined_projection_quadrature_drift" in profile
                    else None
                ),
                thresholds["projection_relative_drift"],
            ),
        }
    spectrum_converged = all(
        check["passed"]
        for check in (*profile_checks.values(), *spectrum_checks.values())
    )
    transient_converged = all(
        check["passed"]
        for check in (*profile_checks.values(), *transient_checks.values())
    )
    return {
        "checks": {
            "profile": profile_checks,
            "spectrum": spectrum_checks,
            "transient": transient_checks,
        },
        "classification": (
            "converged_discrete_screen"
            if spectrum_converged and transient_converged
            else "raw_candidate"
        ),
        "spectrum_converged": spectrum_converged,
        "transient_converged": transient_converged,
    }


def run_rnl_frozen_analysis(
    config: dict[str, Any], repository_root: Path
) -> Path:
    """Analyze full/pure/zero frozen operators at sampled RNL streak peaks."""
    nus = _positive_values(config, "nus")
    amplitude_factor = float(config["amplitude_factor"])
    if not np.isfinite(amplitude_factor) or amplitude_factor <= 0.0:
        raise ValueError("amplitude_factor must be finite and positive")
    validation_thresholds = _validation_thresholds(config)
    mechanism_thresholds = _mechanism_thresholds(config)
    base_source = _artifact_path(
        config.get("base_scout_directory"), repository_root, "base_scout_directory"
    )
    refined_source = _artifact_path(
        config.get("refined_scout_directory"),
        repository_root,
        "refined_scout_directory",
    )
    base_semantic_signature = _scout_semantic_signature(base_source)
    refined_semantic_signature = _scout_semantic_signature(refined_source)
    if base_semantic_signature != refined_semantic_signature:
        raise ValueError(
            "base/refined RNL scouts use incompatible seed or peak-grid "
            "conventions"
        )
    base_discretization = _discretization(
        config.get("base_discretization"), "base_discretization"
    )
    refined_discretization = _discretization(
        config.get("refined_discretization"), "refined_discretization"
    )
    if base_discretization.scale != refined_discretization.scale:
        raise ValueError("base and refined target scales must match for lifting")
    if (
        refined_discretization.hermite_modes < base_discretization.hermite_modes
        or refined_discretization.fourier_modes < base_discretization.fourier_modes
    ):
        raise ValueError("refined target must contain the base target truncation")
    raw_time_factors = config.get("transient_time_factors")
    if not isinstance(raw_time_factors, list) or not raw_time_factors:
        raise ValueError("transient_time_factors must be a nonempty list")
    time_factors = np.asarray(raw_time_factors, dtype=float)
    if not np.all(np.isfinite(time_factors)) or np.any(time_factors < 0.0):
        raise ValueError("transient_time_factors must be finite and nonnegative")
    time_factors = np.unique(time_factors)
    time_refinement_points = int(config.get("transient_time_refinement_points", 9))
    if time_refinement_points < 3:
        raise ValueError("transient_time_refinement_points must be at least three")
    projection_reference_order = config.get(
        "projection_reference_quadrature_order"
    )
    if projection_reference_order is not None:
        projection_reference_order = int(projection_reference_order)
        if projection_reference_order < 2 * refined_discretization.hermite_modes:
            raise ValueError(
                "projection_reference_quadrature_order must resolve the refined "
                "target"
            )
    projection_reference_z_points = config.get("projection_reference_z_points")
    if projection_reference_z_points is not None:
        projection_reference_z_points = int(projection_reference_z_points)
    snapshot_time_tolerance = float(config.get("snapshot_time_tolerance", 1e-12))
    if not np.isfinite(snapshot_time_tolerance) or snapshot_time_tolerance < 0.0:
        raise ValueError("snapshot_time_tolerance must be finite and nonnegative")

    run_config = {key: value for key, value in config.items() if key != "output_root"}
    run_config["base_scout_artifact_sha256"] = _scout_artifact_digest(base_source)
    run_config["refined_scout_artifact_sha256"] = _scout_artifact_digest(
        refined_source
    )
    run_config["scout_semantic_signature"] = base_semantic_signature
    metadata = build_metadata(repository_root, run_config)
    output_root = Path(config.get("output_root", "results"))
    if not output_root.is_absolute():
        output_root = repository_root / output_root
    directory = prepare_run_directory(
        output_root,
        "rnl_frozen_analysis",
        run_config,
        source_tree_sha256=str(metadata["source_tree_sha256"]),
    )

    spectrum_rows: list[dict[str, Any]] = []
    transient_rows: list[dict[str, Any]] = []
    validation_entries: list[dict[str, Any]] = []
    profile_entries: list[dict[str, Any]] = []
    summary_entries: list[dict[str, Any]] = []
    labels: list[str] = []
    base_eigenvectors: list[ComplexArray] = []
    base_reduced_numerical_abscissa_vectors: list[ComplexArray] = []
    refined_eigenvectors: list[ComplexArray] = []
    refined_reduced_numerical_abscissa_vectors: list[ComplexArray] = []
    base_initial_vectors: list[ComplexArray] = []
    base_final_vectors: list[ComplexArray] = []
    refined_initial_vectors: list[ComplexArray] = []
    refined_final_vectors: list[ComplexArray] = []
    refined_at_base_peak_initial_vectors: list[ComplexArray] = []
    refined_at_base_peak_final_vectors: list[ComplexArray] = []
    base_means: list[ComplexArray] = []
    refined_means: list[ComplexArray] = []

    for nu in nus:
        base_native = load_rnl_peak_streak_snapshot(
            base_source, nu=float(nu), amplitude_factor=amplitude_factor
        )
        refined_native = load_rnl_peak_streak_snapshot(
            refined_source, nu=float(nu), amplitude_factor=amplitude_factor
        )
        if (
            base_native.streamwise_mode != refined_native.streamwise_mode
            or base_native.coordinate_system != refined_native.coordinate_system
        ):
            raise ValueError("base/refined snapshots use incompatible conventions")
        if (
            base_native.source_oblique_seed_sha256
            != refined_native.source_oblique_seed_sha256
        ):
            raise ValueError("base/refined snapshots use different oblique seeds")
        if abs(base_native.time - refined_native.time) > snapshot_time_tolerance:
            raise ValueError(
                "base/refined snapshots do not represent the same sampled time"
            )
        base_snapshot = base_native.reproject_to(base_discretization)
        refined_snapshot = refined_native.reproject_to(refined_discretization)
        base_on_refined = base_native.reproject_to(refined_discretization)
        refined_on_base = refined_native.reproject_to(base_discretization)
        base_means.append(base_snapshot.mean)
        refined_means.append(refined_snapshot.mean)
        profile_row = {
            "amplitude_factor": amplitude_factor,
            "base": _profile_diagnostics(base_snapshot),
            "base_native": _profile_diagnostics(base_native),
            "base_refined_time_drift": abs(base_native.time - refined_native.time),
            "mean_source_drift_on_base_target": _relative_difference(
                base_snapshot.mean, refined_on_base.mean
            ),
            "mean_source_drift_on_refined_target": _relative_difference(
                base_on_refined.mean, refined_snapshot.mean
            ),
            "nu": float(nu),
            "refined": _profile_diagnostics(refined_snapshot),
            "refined_native": _profile_diagnostics(refined_native),
            "roll_source_drift_on_refined_target": _relative_difference(
                base_on_refined.mean[:, 1:, :], refined_snapshot.mean[:, 1:, :]
            ),
            "streak_source_drift_on_refined_target": _relative_difference(
                base_on_refined.mean[:, 0, :], refined_snapshot.mean[:, 0, :]
            ),
        }
        if projection_reference_order is not None:
            base_reference_discretization = replace(
                base_discretization,
                quadrature_order=projection_reference_order,
                z_points=(
                    base_discretization.resolved_z_points
                    if projection_reference_z_points is None
                    else projection_reference_z_points
                ),
            )
            refined_reference_discretization = replace(
                refined_discretization,
                quadrature_order=projection_reference_order,
                z_points=(
                    refined_discretization.resolved_z_points
                    if projection_reference_z_points is None
                    else projection_reference_z_points
                ),
            )
            base_projection_reference = base_native.reproject_to(
                base_reference_discretization
            )
            refined_projection_reference = refined_native.reproject_to(
                refined_reference_discretization
            )
            profile_row["base_projection_quadrature_drift"] = (
                _relative_difference(
                    base_snapshot.mean, base_projection_reference.mean
                )
            )
            profile_row["refined_projection_quadrature_drift"] = (
                _relative_difference(
                    refined_snapshot.mean, refined_projection_reference.mean
                )
            )
        profile_entries.append(profile_row)

        base_operators = _operators(base_snapshot)
        refined_operators = _operators(refined_snapshot)
        matrices: dict[tuple[str, str], ComplexArray] = {}
        candidates: dict[tuple[str, str], SpectrumCandidate] = {}
        diagnostics: dict[tuple[str, str], dict[str, float]] = {}
        numerical_vectors: dict[tuple[str, str], ComplexArray] = {}
        for kind in _OPERATOR_KINDS:
            for resolution, operator in (
                ("base", base_operators[kind]),
                ("refined", refined_operators[kind]),
            ):
                (
                    matrix,
                    candidate,
                    matrix_diagnostics,
                    numerical_vector,
                ) = _matrix_diagnostics(operator)
                matrices[(kind, resolution)] = matrix
                candidates[(kind, resolution)] = candidate
                diagnostics[(kind, resolution)] = matrix_diagnostics
                numerical_vectors[(kind, resolution)] = numerical_vector
                spectrum_rows.append(
                    {
                        "condition_number": candidate.condition_number,
                        "discrete_residual": candidate.discrete_residual,
                        "divergence_defect": candidate.divergence_defect,
                        "eigenvalue_imag": float(candidate.eigenvalue.imag),
                        "eigenvalue_real": float(candidate.eigenvalue.real),
                        "henrici_departure": matrix_diagnostics["henrici_departure"],
                        "nearest_gap": candidate.nearest_gap,
                        "nu": float(nu),
                        "numerical_abscissa": matrix_diagnostics[
                            "numerical_abscissa"
                        ],
                        "operator_kind": kind,
                        "resolution": resolution,
                        "right_vector_tail_fraction": matrix_diagnostics[
                            "right_vector_tail_fraction"
                        ],
                    }
                )

        eigenpair_transfers = {
            kind: _eigenpair_transfer(
                candidates[(kind, "base")],
                candidates[(kind, "refined")],
                base_operators[kind],
                refined_operators[kind],
            )
            for kind in _OPERATOR_KINDS
        }

        alpha = 2.0 * np.pi * base_native.streamwise_mode
        t_ed = (float(nu) * alpha**2) ** (-1.0 / 3.0)
        coarse_times = time_factors * t_ed
        operator_summaries: dict[str, Any] = {}
        coarse_gains: dict[str, dict[str, np.ndarray]] = {}
        for kind in _OPERATOR_KINDS:
            base_operator = base_operators[kind]
            refined_operator = refined_operators[kind]
            base_matrix = matrices[(kind, "base")]
            refined_matrix = matrices[(kind, "refined")]
            base_factor = base_operator.reduced_h2_factor()
            refined_factor = refined_operator.reduced_h2_factor()
            points, base_peak = _independent_transient_scan(
                base_matrix,
                coarse_times,
                base_factor,
                time_refinement_points,
            )
            refined_points, refined_peak = _independent_transient_scan(
                refined_matrix,
                coarse_times,
                refined_factor,
                time_refinement_points,
            )
            coarse_gains[kind] = {
                "base": _gains_at_times(points, coarse_times),
                "refined": _gains_at_times(refined_points, coarse_times),
            }
            _, refined_peak_at_base_time = weighted_transient_growth_scan(
                refined_matrix,
                np.array([base_peak.point.time]),
                refined_factor,
            )
            for point in points:
                transient_rows.append(
                    {
                        "energy_gain": point.energy_gain,
                        "gain": point.gain,
                        "nu": float(nu),
                        "operator_kind": kind,
                        "resolution": "base",
                        "time": point.time,
                        "time_in_enhanced_dissipation_units": point.time / t_ed,
                    }
                )
            for point in refined_points:
                transient_rows.append(
                    {
                        "energy_gain": point.energy_gain,
                        "gain": point.gain,
                        "nu": float(nu),
                        "operator_kind": kind,
                        "resolution": "refined",
                        "time": point.time,
                        "time_in_enhanced_dissipation_units": point.time / t_ed,
                    }
                )
            transient_rows.append(
                {
                    "energy_gain": refined_peak_at_base_time.point.energy_gain,
                    "gain": refined_peak_at_base_time.point.gain,
                    "nu": float(nu),
                    "operator_kind": kind,
                    "resolution": "refined_at_base_peak",
                    "time": base_peak.point.time,
                    "time_in_enhanced_dissipation_units": (
                        base_peak.point.time / t_ed
                    ),
                }
            )

            raw_lifted_initial = _lift_reduced_raw(
                base_peak.initial_vector, base_operator, refined_operator
            )
            lifted_h2_norm = float(np.linalg.norm(refined_factor @ raw_lifted_initial))
            lifted_initial = raw_lifted_initial / max(lifted_h2_norm, 1e-300)
            transferred = expm(base_peak.point.time * refined_matrix) @ lifted_initial
            transfer_gain = float(np.linalg.norm(transferred))
            transfer_efficiency = transfer_gain / max(
                refined_peak_at_base_time.point.gain, 1e-300
            )
            lifted_final = _lift_reduced_raw(
                base_peak.final_vector, base_operator, refined_operator
            )
            lifted_final /= max(float(np.linalg.norm(lifted_final)), 1e-300)
            propagated_direction = transferred / max(transfer_gain, 1e-300)
            raw_lifted_generator = _lift_reduced_raw(
                base_matrix @ base_peak.initial_vector,
                base_operator,
                refined_operator,
            )
            generator_defect = float(
                np.linalg.norm(
                    refined_matrix @ raw_lifted_initial - raw_lifted_generator
                )
                / max(
                    float(np.linalg.norm(refined_matrix @ raw_lifted_initial)),
                    float(np.linalg.norm(raw_lifted_generator)),
                    1e-300,
                )
            )
            peak_on_initial = bool(
                np.isclose(base_peak.point.time, coarse_times[0])
            )
            peak_on_final = bool(
                np.isclose(base_peak.point.time, coarse_times[-1])
            )
            refined_peak_on_initial = bool(
                np.isclose(refined_peak.point.time, coarse_times[0])
            )
            refined_peak_on_final = bool(
                np.isclose(refined_peak.point.time, coarse_times[-1])
            )
            refined_gain_at_base_time = refined_peak_at_base_time.point.gain
            log_gain_drift_at_base_time = float(
                abs(
                    np.log(refined_gain_at_base_time)
                    - np.log(base_peak.point.gain)
                )
            )
            log_peak_gain_drift = float(
                abs(
                    np.log(refined_peak.point.gain)
                    - np.log(base_peak.point.gain)
                )
            )
            budget_kind = "zero" if kind == "zero" else "pure"
            base_budget_operator = (
                base_operators["zero"] if kind == "zero" else base_operators["pure"]
            )
            refined_budget_operator = (
                refined_operators["zero"]
                if kind == "zero"
                else refined_operators["pure"]
            )
            h2_peak_budget = _energy_budget(
                base_budget_operator,
                base_operator,
                base_peak.initial_vector,
                budget_operator_kind=budget_kind,
                evaluated_operator_kind=kind,
            )
            spectrum_base = diagnostics[(kind, "base")]
            spectrum_refined = diagnostics[(kind, "refined")]
            base_numerical_budget = _energy_budget(
                base_budget_operator,
                base_operator,
                numerical_vectors[(kind, "base")],
                budget_operator_kind=budget_kind,
                evaluated_operator_kind=kind,
            )
            refined_numerical_budget = _energy_budget(
                refined_budget_operator,
                refined_operator,
                numerical_vectors[(kind, "refined")],
                budget_operator_kind=budget_kind,
                evaluated_operator_kind=kind,
            )
            base_leading_reduced = np.asarray(
                base_operator.null_basis().conj().T
                @ candidates[(kind, "base")].right_vector,
                dtype=complex,
            )
            refined_leading_reduced = np.asarray(
                refined_operator.null_basis().conj().T
                @ candidates[(kind, "refined")].right_vector,
                dtype=complex,
            )
            base_leading_budget = _energy_budget(
                base_budget_operator,
                base_operator,
                base_leading_reduced,
                budget_operator_kind=budget_kind,
                evaluated_operator_kind=kind,
            )
            refined_leading_budget = _energy_budget(
                refined_budget_operator,
                refined_operator,
                refined_leading_reduced,
                budget_operator_kind=budget_kind,
                evaluated_operator_kind=kind,
            )
            validation = {
                "base_adjoint_residual": base_peak.adjoint_residual,
                "base_leading_eigenvector_energy_budget": base_leading_budget,
                "base_leading_energy_rate_identity_defect": abs(
                    base_leading_budget["evaluated_operator_rate"]
                    - spectrum_base["spectral_abscissa"]
                ),
                "base_numerical_abscissa_energy_budget": base_numerical_budget,
                "base_numerical_energy_rate_identity_defect": abs(
                    base_numerical_budget["evaluated_operator_rate"]
                    - spectrum_base["numerical_abscissa"]
                ),
                "base_numerical_vector_tail_fraction": _tensor_tail_fraction(
                    (
                        base_operator.null_basis()
                        @ numerical_vectors[(kind, "base")]
                    ).reshape(
                        base_discretization.mode_count,
                        3,
                        base_discretization.hermite_modes,
                    )
                ),
                "energy_budget_at_h2_peak_input": h2_peak_budget,
                "eigenpair_transfer": eigenpair_transfers[kind],
                "final_direction_overlap": _overlap(
                    propagated_direction, lifted_final
                ),
                "generator_lift_defect": generator_defect,
                "base_h2_input_norm_defect": base_peak.input_norm_defect,
                "base_h2_overflow_fraction": _h2_overflow_fraction(
                    base_operator, base_peak.initial_vector
                ),
                "input_direction_h2_overlap": _overlap(
                    refined_factor @ lifted_initial,
                    refined_factor @ refined_peak_at_base_time.initial_vector,
                ),
                "log_gain_drift_at_base_peak_time": (
                    log_gain_drift_at_base_time
                ),
                "log_peak_gain_drift": log_peak_gain_drift,
                "nu": float(nu),
                "operator_kind": kind,
                "base_peak_on_final_boundary": peak_on_final,
                "base_peak_on_initial_boundary": peak_on_initial,
                "base_primal_residual": base_peak.primal_residual,
                "base_tail_fraction": _tensor_tail_fraction(
                    (base_operator.null_basis() @ base_peak.initial_vector).reshape(
                        base_discretization.mode_count,
                        3,
                        base_discretization.hermite_modes,
                    )
                ),
                "refined_adjoint_residual": refined_peak.adjoint_residual,
                "refined_gain_at_base_peak_time": refined_gain_at_base_time,
                "refined_h2_input_norm_defect": refined_peak.input_norm_defect,
                "refined_h2_overflow_fraction": _h2_overflow_fraction(
                    refined_operator, refined_peak.initial_vector
                ),
                "refined_peak_on_final_boundary": refined_peak_on_final,
                "refined_peak_on_initial_boundary": refined_peak_on_initial,
                "refined_peak_time_drift_in_enhanced_dissipation_units": (
                    abs(refined_peak.point.time - base_peak.point.time) / t_ed
                ),
                "refined_primal_residual": refined_peak.primal_residual,
                "refined_leading_eigenvector_energy_budget": (
                    refined_leading_budget
                ),
                "refined_leading_energy_rate_identity_defect": abs(
                    refined_leading_budget["evaluated_operator_rate"]
                    - spectrum_refined["spectral_abscissa"]
                ),
                "refined_numerical_abscissa_energy_budget": (
                    refined_numerical_budget
                ),
                "refined_numerical_energy_rate_identity_defect": abs(
                    refined_numerical_budget["evaluated_operator_rate"]
                    - spectrum_refined["numerical_abscissa"]
                ),
                "refined_numerical_vector_tail_fraction": _tensor_tail_fraction(
                    (
                        refined_operator.null_basis()
                        @ numerical_vectors[(kind, "refined")]
                    ).reshape(
                        refined_discretization.mode_count,
                        3,
                        refined_discretization.hermite_modes,
                    )
                ),
                "refined_tail_fraction": _tensor_tail_fraction(
                    (
                        refined_operator.null_basis()
                        @ refined_peak.initial_vector
                    ).reshape(
                        refined_discretization.mode_count,
                        3,
                        refined_discretization.hermite_modes,
                    )
                ),
                "transfer_efficiency": transfer_efficiency,
            }
            discrete_screen = _discrete_screen(
                kind=kind,
                profile=profile_row,
                base_spectrum=spectrum_base,
                refined_spectrum=spectrum_refined,
                eigenpair_transfer=eigenpair_transfers[kind],
                validation=validation,
                thresholds=validation_thresholds,
            )
            validation["discrete_screen"] = discrete_screen
            validation_entries.append(validation)
            operator_summaries[kind] = {
                "base_h2_to_l2_peak_gain": base_peak.point.gain,
                "base_numerical_abscissa": spectrum_base["numerical_abscissa"],
                "base_peak_time": base_peak.point.time,
                "base_peak_time_in_enhanced_dissipation_units": (
                    base_peak.point.time / t_ed
                ),
                "base_spectral_abscissa": spectrum_base["spectral_abscissa"],
                "h2_peak_on_final_boundary": peak_on_final,
                "h2_peak_on_initial_boundary": peak_on_initial,
                "refined_h2_peak_on_final_boundary": refined_peak_on_final,
                "refined_h2_peak_on_initial_boundary": refined_peak_on_initial,
                "refined_h2_to_l2_gain_at_base_peak": (
                    refined_gain_at_base_time
                ),
                "refined_h2_to_l2_peak_gain": refined_peak.point.gain,
                "refined_numerical_abscissa": spectrum_refined[
                    "numerical_abscissa"
                ],
                "refined_peak_time": refined_peak.point.time,
                "refined_peak_time_in_enhanced_dissipation_units": (
                    refined_peak.point.time / t_ed
                ),
                "refined_spectral_abscissa": spectrum_refined[
                    "spectral_abscissa"
                ],
                "spectral_abscissa_drift": abs(
                    spectrum_refined["spectral_abscissa"]
                    - spectrum_base["spectral_abscissa"]
                ),
                "log_peak_gain_drift": log_peak_gain_drift,
                "peak_time_drift_in_enhanced_dissipation_units": (
                    abs(refined_peak.point.time - base_peak.point.time) / t_ed
                ),
                "eigenpair_transfer": eigenpair_transfers[kind],
                "discrete_screen": discrete_screen,
                "validation": validation,
            }
            label = f"nu={float(nu):.17g};operator={kind}"
            labels.append(label)
            base_eigenvectors.append(candidates[(kind, "base")].right_vector)
            base_reduced_numerical_abscissa_vectors.append(
                numerical_vectors[(kind, "base")]
            )
            refined_eigenvectors.append(
                candidates[(kind, "refined")].right_vector
            )
            refined_reduced_numerical_abscissa_vectors.append(
                numerical_vectors[(kind, "refined")]
            )
            base_initial_vectors.append(base_peak.initial_vector)
            base_final_vectors.append(base_peak.final_vector)
            refined_initial_vectors.append(
                refined_peak.initial_vector
            )
            refined_final_vectors.append(refined_peak.final_vector)
            refined_at_base_peak_initial_vectors.append(
                refined_peak_at_base_time.initial_vector
            )
            refined_at_base_peak_final_vectors.append(
                refined_peak_at_base_time.final_vector
            )

        zero_summary = operator_summaries["zero"]
        for kind in ("pure", "full"):
            operator_summaries[kind]["log_h2_gain_relative_to_zero"] = float(
                np.log(operator_summaries[kind]["base_h2_to_l2_peak_gain"])
                - np.log(zero_summary["base_h2_to_l2_peak_gain"])
            )
            operator_summaries[kind]["spectral_shift_relative_to_zero"] = float(
                operator_summaries[kind]["base_spectral_abscissa"]
                - zero_summary["base_spectral_abscissa"]
            )
            operator_summaries[kind][
                "refined_spectral_shift_relative_to_zero"
            ] = float(
                operator_summaries[kind]["refined_spectral_abscissa"]
                - zero_summary["refined_spectral_abscissa"]
            )
        mechanism_contrast = _mechanism_contrasts(
            operator_summaries,
            coarse_gains,
            time_factors,
            mechanism_thresholds,
        )
        for comparison, contrast in mechanism_contrast["comparisons"].items():
            if comparison == "pure_relative_to_zero":
                operator_summaries["pure"]["mechanism_contrast"] = contrast
            elif comparison == "full_relative_to_zero":
                operator_summaries["full"]["mechanism_contrast"] = contrast
            else:
                operator_summaries["full"]["roll_increment_contrast"] = contrast
        summary_entries.append(
            {
                "amplitude_factor": amplitude_factor,
                "enhanced_dissipation_time": t_ed,
                "mechanism_contrast": mechanism_contrast,
                "nu": float(nu),
                "operators": operator_summaries,
                "profile": profile_row,
            }
        )

    np.savez_compressed(
        directory / "profiles.npz",
        base_means=np.asarray(base_means),
        base_z_mode_numbers=base_discretization.z_mode_numbers,
        nus=nus,
        refined_means=np.asarray(refined_means),
        refined_z_mode_numbers=refined_discretization.z_mode_numbers,
    )
    np.savez_compressed(
        directory / "optimal_vectors.npz",
        base_eigenvectors=np.asarray(base_eigenvectors),
        base_final_vectors=np.asarray(base_final_vectors),
        base_initial_vectors=np.asarray(base_initial_vectors),
        base_reduced_numerical_abscissa_vectors=np.asarray(
            base_reduced_numerical_abscissa_vectors
        ),
        labels=np.asarray(labels),
        refined_eigenvectors=np.asarray(refined_eigenvectors),
        refined_at_base_peak_final_vectors=np.asarray(
            refined_at_base_peak_final_vectors
        ),
        refined_at_base_peak_initial_vectors=np.asarray(
            refined_at_base_peak_initial_vectors
        ),
        refined_final_vectors=np.asarray(refined_final_vectors),
        refined_initial_vectors=np.asarray(refined_initial_vectors),
        refined_reduced_numerical_abscissa_vectors=np.asarray(
            refined_reduced_numerical_abscissa_vectors
        ),
    )
    write_csv(directory / "spectrum.csv", spectrum_rows, tuple(spectrum_rows[0]))
    write_csv(directory / "transient.csv", transient_rows, tuple(transient_rows[0]))
    write_json(directory / "profiles.json", {"entries": profile_entries})
    write_json(
        directory / "validation.json",
        {
            "entries": validation_entries,
            "validation_thresholds": validation_thresholds,
        },
    )
    write_json(
        directory / "discretization.json",
        {
            "base": {
                "fourier_modes": base_discretization.fourier_modes,
                "hermite_modes": base_discretization.hermite_modes,
                "quadrature_order": base_discretization.resolved_quadrature_order,
                "reduced_dimension": (
                    HermiteFourierSolenoidalSpace(
                        base_discretization, 2.0 * np.pi
                    ).reduced_dimension
                ),
                "scale": base_discretization.scale,
                "z_points": base_discretization.resolved_z_points,
            },
            "domain": "(R/Z)_x x R_y x (R/Z)_z",
            "norm": "exact Bessel H2=(I-Delta) input to coefficient L2 output",
            "optimal_vectors_coordinate_spaces": {
                "base_eigenvectors": "base full Hermite-Fourier coefficients",
                "base_final_vectors": "base reduced solenoidal coordinates",
                "base_initial_vectors": "base reduced solenoidal coordinates",
                "base_reduced_numerical_abscissa_vectors": (
                    "base reduced solenoidal coordinates"
                ),
                "refined_at_base_peak_final_vectors": (
                    "refined reduced solenoidal coordinates"
                ),
                "refined_at_base_peak_initial_vectors": (
                    "refined reduced solenoidal coordinates"
                ),
                "refined_eigenvectors": (
                    "refined full Hermite-Fourier coefficients"
                ),
                "refined_final_vectors": (
                    "refined reduced solenoidal coordinates"
                ),
                "refined_initial_vectors": (
                    "refined reduced solenoidal coordinates"
                ),
                "refined_reduced_numerical_abscissa_vectors": (
                    "refined reduced solenoidal coordinates"
                ),
            },
            "refined": {
                "fourier_modes": refined_discretization.fourier_modes,
                "hermite_modes": refined_discretization.hermite_modes,
                "quadrature_order": (
                    refined_discretization.resolved_quadrature_order
                ),
                "reduced_dimension": (
                    HermiteFourierSolenoidalSpace(
                        refined_discretization, 2.0 * np.pi
                    ).reduced_dimension
                ),
                "scale": refined_discretization.scale,
                "z_points": refined_discretization.resolved_z_points,
            },
        },
    )
    write_json(
        directory / "summary.json",
        {
            "entries": summary_entries,
            "evidence_level": "finite-dimensional sampled-RNL-peak screening",
            "mechanism_thresholds": mechanism_thresholds,
            "peak_selection": "maximum_over_configured_rnl_scout_time_samples",
            "screen_classification": (
                "converged_discrete_screen requires every declared profile, "
                "spectrum, and transient validation check to pass; it is not "
                "a PDE theorem"
            ),
            "strict_pde_eigenvalue_validated": False,
            "validation_thresholds": validation_thresholds,
            "validated_dynamic_regrowth": False,
            "warning": (
                "Frozen finite-dimensional spectra and propagators are screening "
                "evidence, not an infinite-dimensional or nonlinear theorem."
            ),
        },
    )
    write_json(directory / "metadata.json", metadata)
    return directory.resolve()
