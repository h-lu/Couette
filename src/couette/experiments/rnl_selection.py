"""Shared selection and hashing rules for sampled RNL trajectories."""

import csv
import hashlib
import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from couette.diagnostics.streak_geometry import (
    STREAK_GEOMETRY_DEFINITION_VERSION,
    StreakGeometryCollocation,
    compute_streak_geometry,
)
from couette.io import config_digest as compute_config_digest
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
from couette.numerics.hermite import ComplexArray, HermiteFourierDiscretization
from couette.numerics.solenoidal import HermiteFourierSolenoidalSpace

DANGEROUS_SNAPSHOT_CRITERIA = (
    "streak_y_abs_max_collocation",
    "streak_z_abs_max_collocation",
    "inflection_strength_axis_collocation",
    "streak_wave_l2_product",
)
RNL_SNAPSHOT_CRITERION_ROLES = {
    "streak_y_abs_max_collocation": ("literature_motivated_wall_normal_shear_selector"),
    "streak_z_abs_max_collocation": ("literature_motivated_spanwise_shear_selector"),
    "inflection_strength_axis_collocation": ("same_axis_curvature_sign_change_proxy"),
    "streak_wave_l2_product": (
        "coexistence_diversity_heuristic_not_an_instability_score"
    ),
}
RNL_SNAPSHOT_SELECTION_RULE = (
    "maximum_over_configured_time_samples_ties_choose_earliest_index"
)
RNL_SNAPSHOT_SELECTION_VERSION = "rnl_dangerous_snapshot_selection_v1"
RNL_TRAJECTORY_NORM_AUDIT_VERSION = "rnl_solver_scaled_trajectory_norm_v1"


@dataclass(frozen=True)
class TrajectoryNormAudit:
    """Solver-scaled tolerance metadata for one stored norm series."""

    reference_scale: float
    real_scalar_dimension: int
    tolerance: float


def solver_scaled_trajectory_norm_audit(
    stored_values: np.ndarray,
    *,
    complex_coefficient_count: int,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> TrajectoryNormAudit:
    """Return a trajectory-constant solver-scaled norm tolerance."""
    values = np.asarray(stored_values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("stored norm values must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("stored norm values must be finite and nonnegative")
    if (
        isinstance(complex_coefficient_count, bool)
        or not isinstance(complex_coefficient_count, (int, np.integer))
        or complex_coefficient_count <= 0
    ):
        raise ValueError("complex coefficient count must be a positive integer")
    if (
        not np.isfinite(relative_tolerance)
        or not np.isfinite(absolute_tolerance)
        or relative_tolerance <= 0.0
        or absolute_tolerance <= 0.0
    ):
        raise ValueError("ODE tolerances must be finite and positive")
    reference_scale = float(np.max(values))
    real_scalar_dimension = 2 * int(complex_coefficient_count)
    tolerance = float(
        relative_tolerance * reference_scale
        + absolute_tolerance * np.sqrt(real_scalar_dimension)
    )
    return TrajectoryNormAudit(
        reference_scale=reference_scale,
        real_scalar_dimension=real_scalar_dimension,
        tolerance=tolerance,
    )


@dataclass(frozen=True)
class DangerousSnapshotSelection:
    """One earliest maximizer in the dangerous-candidate coverage set."""

    criterion: str
    sample_index: int
    selector_value: float


@dataclass(frozen=True)
class DangerousTrajectoryDiagnostics:
    """Geometry at every sample and the four selected sample indices."""

    geometries: tuple[StreakGeometryCollocation, ...]
    selections: tuple[DangerousSnapshotSelection, ...]


@dataclass(frozen=True)
class SelectedSnapshotRecord:
    """One selected sample ready for the versioned NPZ writer."""

    nu: float
    amplitude_factor: float
    time: float
    sample_index: int
    criterion: str
    selector_value: float
    mean: ComplexArray
    wave: ComplexArray
    trajectory_sha256: str
    trajectory_sample_count: int


@dataclass(frozen=True)
class RNLSelectedSnapshot:
    """One audited sample in the dangerous-candidate coverage set."""

    run_directory: Path
    discretization: HermiteFourierDiscretization
    nu: float
    amplitude_factor: float
    time: float
    sample_index: int
    criterion: str
    criterion_role: str
    selector_value: float
    mean: ComplexArray
    wave: ComplexArray
    streamwise_mode: int
    coordinate_system: str
    coordinate_system_source: str
    diagnostic_quadrature_order: int
    diagnostic_z_points: int
    selection_rule: str
    selection_version: str
    geometry_definition_version: str
    source: Literal["stored", "replayed_legacy", "replayed_forced"]
    source_config_sha256: str
    trajectory_sha256: str
    mean_sha256: str
    wave_sha256: str
    seed_artifact_sha256: str
    source_tree_sha256: str
    source_git_commit: str
    artifact_source_tree_sha256: str
    artifact_source_git_commit: str
    config_digest: str

    def __post_init__(self) -> None:
        expected = (
            self.discretization.mode_count,
            3,
            self.discretization.hermite_modes,
        )
        if self.mean.shape != expected or self.wave.shape != expected:
            raise ValueError(f"selected mean and wave must have shape {expected}")
        if not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.wave)):
            raise ValueError("selected snapshot coefficients must be finite")
        if self.criterion not in DANGEROUS_SNAPSHOT_CRITERIA:
            raise ValueError("selected snapshot has an unsupported criterion")
        if self.criterion_role != RNL_SNAPSHOT_CRITERION_ROLES[self.criterion]:
            raise ValueError("selected snapshot criterion role is inconsistent")
        if self.sample_index < 0:
            raise ValueError("selected snapshot index must be nonnegative")
        if not np.isfinite(self.time) or self.time < 0.0:
            raise ValueError("selected snapshot time must be finite and nonnegative")
        if not np.isfinite(self.selector_value) or self.selector_value < 0.0:
            raise ValueError("selected snapshot value must be finite and nonnegative")
        mean_scale = max(float(np.linalg.norm(self.mean)), 1e-300)
        mean_space = HermiteFourierSolenoidalSpace(self.discretization, 0.0)
        divergence_defect = float(
            np.linalg.norm(mean_space.divergence(self.mean)) / mean_scale
        )
        reality_defect = float(
            np.linalg.norm(SingleStreamwiseModeRNL.sharp_tensor(self.mean) - self.mean)
            / mean_scale
        )
        if divergence_defect > 1e-9:
            raise ValueError("selected mean is not discretely divergence free")
        if reality_defect > 1e-9:
            raise ValueError("selected mean does not represent a real field")
        for name, value in (
            ("source_config_sha256", self.source_config_sha256),
            ("trajectory_sha256", self.trajectory_sha256),
            ("mean_sha256", self.mean_sha256),
            ("wave_sha256", self.wave_sha256),
            ("seed_artifact_sha256", self.seed_artifact_sha256),
            ("source_tree_sha256", self.source_tree_sha256),
            (
                "artifact_source_tree_sha256",
                self.artifact_source_tree_sha256,
            ),
        ):
            _sha256_text(value, name)

    @property
    def streak(self) -> ComplexArray:
        """Return native ``(y,z)`` coefficients of the streamwise mean."""
        return self.mean[:, 0, :].T

    @property
    def roll_y(self) -> ComplexArray:
        """Return native wall-normal roll coefficients."""
        return self.mean[:, 1, :].T

    @property
    def roll_z(self) -> ComplexArray:
        """Return native spanwise roll coefficients."""
        return self.mean[:, 2, :].T


def array_sha256(values: np.ndarray) -> str:
    """Hash an array together with its exact dtype and shape."""
    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"\0")
    digest.update(",".join(str(size) for size in array.shape).encode("ascii"))
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def trajectory_sha256(times: np.ndarray, means: np.ndarray, waves: np.ndarray) -> str:
    """Hash one complete configured sample grid and its state arrays."""
    digest = hashlib.sha256()
    for label, values in (("times", times), ("means", means), ("waves", waves)):
        digest.update(label.encode("ascii"))
        digest.update(b"\0")
        digest.update(array_sha256(np.asarray(values)).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def resolve_snapshot_diagnostic_grid(
    config: dict[str, Any],
    discretization: HermiteFourierDiscretization,
    *,
    quadrature_order: int | None = None,
    z_points: int | None = None,
) -> tuple[int, int]:
    """Resolve and validate the common ``N+2`` snapshot collocation grid."""
    default_quadrature = max(
        discretization.resolved_quadrature_order,
        2 * (discretization.hermite_modes + 2),
    )
    raw_quadrature = (
        config.get("snapshot_diagnostic_quadrature_order", default_quadrature)
        if quadrature_order is None
        else quadrature_order
    )
    raw_z_points = (
        config.get("snapshot_diagnostic_z_points", discretization.resolved_z_points)
        if z_points is None
        else z_points
    )
    if isinstance(raw_quadrature, bool) or not isinstance(
        raw_quadrature, (int, np.integer)
    ):
        raise ValueError("snapshot_diagnostic_quadrature_order must be an integer")
    if isinstance(raw_z_points, bool) or not isinstance(
        raw_z_points, (int, np.integer)
    ):
        raise ValueError("snapshot_diagnostic_z_points must be an integer")
    quadrature_order = int(raw_quadrature)
    z_points = int(raw_z_points)
    HermiteFourierDiscretization(
        hermite_modes=discretization.hermite_modes + 2,
        fourier_modes=discretization.fourier_modes,
        scale=discretization.scale,
        quadrature_order=quadrature_order,
        z_points=z_points,
    )
    return quadrature_order, z_points


def _earliest_finite_maximum(values: np.ndarray, criterion: str) -> tuple[int, float]:
    series = np.asarray(values, dtype=float)
    if series.ndim != 1 or series.size == 0:
        raise ValueError(f"{criterion} selector series must be nonempty and 1D")
    if not np.all(np.isfinite(series)):
        raise ValueError(f"{criterion} selector series must be finite")
    maximum = float(np.max(series))
    tied = np.flatnonzero(series == maximum)
    if tied.size == 0:
        raise RuntimeError(f"{criterion} selector maximum has no sample index")
    return int(tied[0]), maximum


def diagnose_dangerous_snapshots(
    means: np.ndarray,
    waves: np.ndarray,
    discretization: HermiteFourierDiscretization,
    *,
    quadrature_order: int,
    z_points: int,
) -> DangerousTrajectoryDiagnostics:
    r"""Select a layered dangerous-candidate coverage set from one trajectory.

    ``means`` and ``waves`` have common shape ``(samples, z_mode, 3, y_mode)``.
    The first two selectors are literature-motivated wall-normal/spanwise
    shear magnitudes.  The third is a same-axis curvature-sign-change proxy.
    These geometric series are computed exclusively through
    :func:`compute_streak_geometry` on the explicitly supplied common grid.
    ``streak_wave_l2_product = ||S||_2 ||q||_2`` is only a coexistence/diversity
    heuristic; it is not an instability or danger score.  Exact ties use the
    earliest sample index.
    """
    mean_array = np.asarray(means, dtype=np.complex128)
    wave_array = np.asarray(waves, dtype=np.complex128)
    state_shape = (
        discretization.mode_count,
        3,
        discretization.hermite_modes,
    )
    if mean_array.ndim != 4 or mean_array.shape[1:] != state_shape:
        raise ValueError(f"means must have shape (samples, {state_shape})")
    if wave_array.shape != mean_array.shape:
        raise ValueError("waves must have the same shape as means")
    if mean_array.shape[0] == 0:
        raise ValueError("sampled trajectory must contain at least one state")
    if not np.all(np.isfinite(mean_array)) or not np.all(np.isfinite(wave_array)):
        raise ValueError("sampled trajectory coefficients must be finite")

    geometries = tuple(
        compute_streak_geometry(
            mean[:, 0, :].T,
            discretization,
            quadrature_order=quadrature_order,
            z_points=z_points,
        )
        for mean in mean_array
    )
    selector_series = {
        "streak_y_abs_max_collocation": np.asarray(
            [item.streak_y_abs_max_collocation for item in geometries]
        ),
        "streak_z_abs_max_collocation": np.asarray(
            [item.streak_z_abs_max_collocation for item in geometries]
        ),
        "inflection_strength_axis_collocation": np.asarray(
            [item.inflection_strength_axis_collocation for item in geometries]
        ),
        "streak_wave_l2_product": np.asarray(
            [
                np.linalg.norm(mean[:, 0, :]) * np.linalg.norm(wave)
                for mean, wave in zip(mean_array, wave_array, strict=True)
            ],
            dtype=float,
        ),
    }
    selections = []
    for criterion in DANGEROUS_SNAPSHOT_CRITERIA:
        sample_index, selector_value = _earliest_finite_maximum(
            selector_series[criterion], criterion
        )
        selections.append(
            DangerousSnapshotSelection(
                criterion=criterion,
                sample_index=sample_index,
                selector_value=selector_value,
            )
        )
    return DangerousTrajectoryDiagnostics(
        geometries=geometries,
        selections=tuple(selections),
    )


def write_selected_snapshots(
    path: Path,
    records: list[SelectedSnapshotRecord],
    *,
    discretization: HermiteFourierDiscretization,
    diagnostic_quadrature_order: int,
    diagnostic_z_points: int,
    streamwise_mode: int,
    coordinate_system: str,
    source_config_sha256: str,
    config_digest: str,
    seed_artifact_sha256: str,
    source_tree_sha256: str,
    source_git_commit: str,
) -> None:
    """Write the complete versioned selected-snapshot NPZ schema."""
    if not records:
        raise ValueError("selected snapshot records must be nonempty")
    expected_state_shape = (
        discretization.mode_count,
        3,
        discretization.hermite_modes,
    )
    for record in records:
        if record.mean.shape != expected_state_shape:
            raise ValueError("selected record mean shape mismatches discretization")
        if record.wave.shape != expected_state_shape:
            raise ValueError("selected record wave shape mismatches discretization")
        if record.criterion not in DANGEROUS_SNAPSHOT_CRITERIA:
            raise ValueError("selected record has an unsupported criterion")
        if (
            not np.isfinite(record.nu)
            or record.nu <= 0.0
            or not np.isfinite(record.amplitude_factor)
            or record.amplitude_factor <= 0.0
            or not np.isfinite(record.time)
            or record.time < 0.0
            or not np.isfinite(record.selector_value)
            or record.selector_value < 0.0
            or record.sample_index < 0
            or record.trajectory_sample_count <= 0
        ):
            raise ValueError("selected record scalar metadata is invalid")
        if not np.all(np.isfinite(record.mean)) or not np.all(np.isfinite(record.wave)):
            raise ValueError("selected record coefficient arrays must be finite")
        _sha256_text(record.trajectory_sha256, "trajectory_sha256")
    criterion_count = len(DANGEROUS_SNAPSHOT_CRITERIA)
    if len(records) % criterion_count:
        raise ValueError("selected records must contain four entries per run")
    for start in range(0, len(records), criterion_count):
        group = records[start : start + criterion_count]
        first = group[0]
        if tuple(record.criterion for record in group) != (DANGEROUS_SNAPSHOT_CRITERIA):
            raise ValueError("selected record criteria must use declared order")
        if any(
            record.nu != first.nu
            or record.amplitude_factor != first.amplitude_factor
            or record.trajectory_sha256 != first.trajectory_sha256
            or record.trajectory_sample_count != first.trajectory_sample_count
            for record in group
        ):
            raise ValueError("selected records for one run have mixed provenance")

    means = np.asarray([record.mean for record in records], dtype=complex)
    waves = np.asarray([record.wave for record in records], dtype=complex)
    nus = np.asarray([record.nu for record in records], dtype=float)
    amplitudes = np.asarray(
        [record.amplitude_factor for record in records], dtype=float
    )
    times = np.asarray([record.time for record in records], dtype=float)
    indices = np.asarray([record.sample_index for record in records], dtype=np.int64)
    criteria = np.asarray([record.criterion for record in records])
    criterion_roles = np.asarray(
        [RNL_SNAPSHOT_CRITERION_ROLES[record.criterion] for record in records]
    )
    values = np.asarray([record.selector_value for record in records], dtype=float)
    trajectory_hashes = np.asarray([record.trajectory_sha256 for record in records])
    sample_counts = np.asarray(
        [record.trajectory_sample_count for record in records],
        dtype=np.int64,
    )
    mean_hashes = np.asarray([array_sha256(mean) for mean in means])
    wave_hashes = np.asarray([array_sha256(wave) for wave in waves])
    np.savez_compressed(
        path,
        means=means,
        waves=waves,
        nus=nus,
        amplitude_factors=amplitudes,
        times=times,
        sample_indices=indices,
        criteria=criteria,
        criterion_roles=criterion_roles,
        selector_values=values,
        trajectory_sha256s=trajectory_hashes,
        trajectory_sample_counts=sample_counts,
        mean_sha256s=mean_hashes,
        wave_sha256s=wave_hashes,
        z_mode_numbers=discretization.z_mode_numbers,
        hermite_modes=np.array([discretization.hermite_modes]),
        fourier_modes=np.array([discretization.fourier_modes]),
        scale=np.array([discretization.scale]),
        diagnostic_quadrature_order=np.array([diagnostic_quadrature_order]),
        diagnostic_z_points=np.array([diagnostic_z_points]),
        streamwise_mode=np.array([streamwise_mode]),
        coordinate_system=np.array([coordinate_system]),
        selection_rule=np.array([RNL_SNAPSHOT_SELECTION_RULE]),
        selection_version=np.array([RNL_SNAPSHOT_SELECTION_VERSION]),
        geometry_definition_version=np.array([STREAK_GEOMETRY_DEFINITION_VERSION]),
        source_config_sha256=np.array([source_config_sha256]),
        config_digest=np.array([config_digest]),
        seed_artifact_sha256=np.array([seed_artifact_sha256]),
        source_tree_sha256=np.array([source_tree_sha256]),
        source_git_commit=np.array([source_git_commit]),
        artifact_source_tree_sha256=np.array([source_tree_sha256]),
        artifact_source_git_commit=np.array([source_git_commit]),
        peak_streak_control_artifact=np.array(["peak_streak_snapshots.npz"]),
        peak_streak_control_rule=np.array(
            ["maximum_streak_l2_over_configured_time_samples"]
        ),
        selected_means_sha256=np.array([array_sha256(means)]),
        selected_waves_sha256=np.array([array_sha256(waves)]),
        nus_sha256=np.array([array_sha256(nus)]),
        amplitude_factors_sha256=np.array([array_sha256(amplitudes)]),
        times_sha256=np.array([array_sha256(times)]),
        sample_indices_sha256=np.array([array_sha256(indices)]),
        criteria_sha256=np.array([array_sha256(criteria)]),
        criterion_roles_sha256=np.array([array_sha256(criterion_roles)]),
        selector_values_sha256=np.array([array_sha256(values)]),
        trajectory_sha256s_sha256=np.array([array_sha256(trajectory_hashes)]),
        trajectory_sample_counts_sha256=np.array([array_sha256(sample_counts)]),
        mean_sha256s_sha256=np.array([array_sha256(mean_hashes)]),
        wave_sha256s_sha256=np.array([array_sha256(wave_hashes)]),
    )


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read RNL artifact file: {path}") from error


def _artifact_discretization(
    config: dict[str, Any],
) -> HermiteFourierDiscretization:
    raw = config.get("discretization")
    if not isinstance(raw, dict):
        raise ValueError("RNL artifact config is missing discretization")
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


def _coordinate_system(config: dict[str, Any], evidence_path: Path) -> tuple[str, str]:
    configured = config.get("coordinate_system")
    if configured is not None:
        coordinate_system = str(configured)
        source = "config"
    elif evidence_path.is_file():
        try:
            archive = np.load(evidence_path, allow_pickle=False)
        except (OSError, ValueError) as error:
            raise ValueError(
                f"could not read RNL snapshot archive: {evidence_path}"
            ) from error
        with archive:
            if "coordinate_system" in archive.files:
                coordinate_system = str(np.asarray(archive["coordinate_system"]).item())
                source = "snapshot_schema"
            else:
                coordinate_system = "sheared"
                source = "snapshot_schema_default_sheared"
    else:
        coordinate_system = "eulerian"
        source = "legacy_default_eulerian"
    if coordinate_system not in {"eulerian", "sheared"}:
        raise ValueError("RNL artifact has unsupported coordinate_system")
    return coordinate_system, source


def _configured_run_pairs(
    config: dict[str, Any], runs: Any
) -> tuple[tuple[float, float], ...]:
    raw_nus = config.get("nus")
    raw_amplitudes = config.get("amplitude_factors")
    if not isinstance(raw_nus, list) or not raw_nus:
        raise ValueError("RNL artifact config nus must be a nonempty list")
    if not isinstance(raw_amplitudes, list) or not raw_amplitudes:
        raise ValueError(
            "RNL artifact config amplitude_factors must be a nonempty list"
        )
    nus = np.asarray(raw_nus, dtype=float)
    amplitudes = np.asarray(raw_amplitudes, dtype=float)
    if (
        not np.all(np.isfinite(nus))
        or np.any(nus <= 0.0)
        or not np.all(np.isfinite(amplitudes))
        or np.any(amplitudes <= 0.0)
    ):
        raise ValueError("RNL artifact selectors must be finite and positive")
    if not isinstance(runs, list):
        raise ValueError("RNL artifact runs.json must contain a list")
    pairs = tuple(
        (float(nu), float(amplitude)) for nu in nus for amplitude in amplitudes
    )
    for nu, amplitude in pairs:
        matches = [
            row
            for row in runs
            if isinstance(row, dict)
            and float(row.get("nu", np.nan)) == nu
            and float(row.get("amplitude_factor", np.nan)) == amplitude
        ]
        if len(matches) != 1:
            raise ValueError(
                "RNL artifact must contain exactly one run matching "
                f"nu={nu} and amplitude_factor={amplitude}"
            )
    return pairs


def _requested_run_pairs(
    configured_pairs: tuple[tuple[float, float], ...],
    run_pairs: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    """Validate an ordered exact subset of configured trajectory selectors."""
    if isinstance(run_pairs, (str, bytes)) or not run_pairs:
        raise ValueError("requested RNL run_pairs must be a nonempty sequence")
    requested: list[tuple[float, float]] = []
    for raw_pair in run_pairs:
        if (
            isinstance(raw_pair, (str, bytes))
            or not isinstance(raw_pair, Sequence)
            or len(raw_pair) != 2
        ):
            raise ValueError(
                "each requested RNL run pair must contain nu and amplitude"
            )
        raw_nu, raw_amplitude = raw_pair
        if isinstance(raw_nu, bool) or isinstance(raw_amplitude, bool):
            raise ValueError("requested RNL run selectors must be numeric")
        try:
            pair = (float(raw_nu), float(raw_amplitude))
        except (TypeError, ValueError) as error:
            raise ValueError("requested RNL run selectors must be numeric") from error
        if not np.isfinite(pair[0]) or pair[0] <= 0.0:
            raise ValueError("requested RNL viscosity must be finite and positive")
        if not np.isfinite(pair[1]) or pair[1] <= 0.0:
            raise ValueError("requested RNL amplitude must be finite and positive")
        if pair not in configured_pairs:
            raise ValueError(
                "requested RNL run pair is not an exact configured selector: "
                f"nu={pair[0]} and amplitude_factor={pair[1]}"
            )
        if pair in requested:
            raise ValueError("requested RNL run pairs must be unique")
        requested.append(pair)
    return tuple(requested)


_SERIES_BASE_COLUMNS = {
    "nu",
    "amplitude_factor",
    "time",
    "streak_l2",
    "wave_l2",
}
_SERIES_GEOMETRY_COLUMNS = set(DANGEROUS_SNAPSHOT_CRITERIA[:-1]) | {
    "definition_version"
}


def _series_by_run(
    directory: Path,
    config: dict[str, Any],
    pairs: tuple[tuple[float, float], ...],
    time_points: int,
    *,
    require_geometry: bool,
) -> dict[tuple[float, float], list[dict[str, float]]]:
    path = directory / "series.csv"
    required = _SERIES_BASE_COLUMNS | (
        _SERIES_GEOMETRY_COLUMNS if require_geometry else set()
    )
    try:
        handle = path.open(encoding="utf-8", newline="")
    except OSError as error:
        raise ValueError(f"could not read RNL series: {path}") from error
    with handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError("RNL series.csv is missing required selector columns")
        grouped: dict[tuple[float, float], list[dict[str, float]]] = {
            pair: [] for pair in pairs
        }
        numeric_columns = required.difference({"definition_version"})
        for raw in reader:
            try:
                pair = (float(raw["nu"]), float(raw["amplitude_factor"]))
                row = {name: float(raw[name]) for name in numeric_columns}
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    "RNL series.csv contains invalid numeric data"
                ) from error
            if pair not in grouped:
                raise ValueError("RNL series.csv contains an unconfigured run pair")
            if not all(np.isfinite(value) for value in row.values()):
                raise ValueError("RNL series.csv selector data must be finite")
            if require_geometry and raw["definition_version"] != (
                STREAK_GEOMETRY_DEFINITION_VERSION
            ):
                raise ValueError("RNL series.csv geometry definition is incompatible")
            grouped[pair].append(row)
    if any(len(rows) != time_points for rows in grouped.values()):
        raise ValueError("RNL series.csv run sample count mismatches config")
    for (nu, _amplitude_factor), rows in grouped.items():
        streak_values = np.asarray([row["streak_l2"] for row in rows])
        wave_values = np.asarray([row["wave_l2"] for row in rows])
        if np.any(streak_values < 0.0) or np.any(wave_values < 0.0):
            raise ValueError("RNL series.csv L2 norm columns must be nonnegative")
        actual_times = np.asarray([row["time"] for row in rows])
        expected_times = np.linspace(0.0, _scout_final_time(config, nu), time_points)
        if not np.all(np.isclose(actual_times, expected_times, rtol=1e-13, atol=1e-14)):
            raise ValueError("RNL series.csv time samples do not match config grid")
    return grouped


def _series_selector_values(rows: list[dict[str, float]], criterion: str) -> np.ndarray:
    if criterion == "streak_wave_l2_product":
        return np.asarray(
            [row["streak_l2"] * row["wave_l2"] for row in rows],
            dtype=float,
        )
    return np.asarray([row[criterion] for row in rows], dtype=float)


def _validate_stored_selection_against_series(
    directory: Path,
    config: dict[str, Any],
    pairs: tuple[tuple[float, float], ...],
    time_points: int,
    sample_indices: np.ndarray,
    times: np.ndarray,
    criteria: np.ndarray,
    selector_values: np.ndarray,
) -> None:
    grouped = _series_by_run(
        directory,
        config,
        pairs,
        time_points,
        require_geometry=True,
    )
    criterion_count = len(DANGEROUS_SNAPSHOT_CRITERIA)
    for run_index, pair in enumerate(pairs):
        rows = grouped[pair]
        for offset, criterion in enumerate(DANGEROUS_SNAPSHOT_CRITERIA):
            archive_index = run_index * criterion_count + offset
            if criteria[archive_index] != criterion:
                raise ValueError("selected snapshot criterion order is inconsistent")
            expected_index, expected_value = _earliest_finite_maximum(
                _series_selector_values(rows, criterion), criterion
            )
            if int(sample_indices[archive_index]) != expected_index:
                raise ValueError("selected snapshot fails series.csv argmax audit")
            if float(times[archive_index]) != rows[expected_index]["time"]:
                raise ValueError("selected snapshot fails series.csv time audit")
            if float(selector_values[archive_index]) != expected_value:
                raise ValueError("selected snapshot fails series.csv value audit")


def _stored_unit_wave(
    directory: Path,
    discretization: HermiteFourierDiscretization,
    streamwise_wavenumber: float,
) -> ComplexArray:
    seed_path = directory / "seed.npz"
    required = {"unit_wave", "z_mode_numbers", "streamwise_wavenumber"}
    try:
        archive = np.load(seed_path, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise ValueError(f"could not read RNL seed archive: {seed_path}") from error
    with archive:
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(
                "RNL seed archive is missing fields: " + ", ".join(sorted(missing))
            )
        unit_wave = np.asarray(archive["unit_wave"], dtype=complex)
        mode_numbers = np.asarray(archive["z_mode_numbers"], dtype=int)
        stored_alpha = float(np.asarray(archive["streamwise_wavenumber"]).item())
    expected = (
        discretization.mode_count,
        3,
        discretization.hermite_modes,
    )
    if unit_wave.shape != expected or not np.all(np.isfinite(unit_wave)):
        raise ValueError("stored unit_wave has invalid shape or values")
    if not np.array_equal(mode_numbers, discretization.z_mode_numbers):
        raise ValueError("stored seed spanwise modes do not match config")
    if not np.isclose(stored_alpha, streamwise_wavenumber, rtol=0.0, atol=1e-13):
        raise ValueError("stored seed streamwise wavenumber does not match config")
    return unit_wave


def _scout_final_time(config: dict[str, Any], nu: float) -> float:
    streamwise_mode = int(config["streamwise_mode"])
    alpha = 2.0 * np.pi * streamwise_mode
    return float(config["final_time_factor"]) * (nu * alpha**2) ** (-1.0 / 3.0)


def _selected_model(
    config: dict[str, Any],
    discretization: HermiteFourierDiscretization,
    nu: float,
    coordinate_system: str,
) -> SingleStreamwiseModeRNL:
    parameters = RNLParameters(
        nu,
        int(config["streamwise_mode"]),
        _scout_final_time(config, nu),
        float(config.get("ode_relative_tolerance", 1e-9)),
        float(config.get("ode_absolute_tolerance", 1e-11)),
    )
    model_type = (
        ShearedSingleStreamwiseModeRNL
        if coordinate_system == "sheared"
        else SingleStreamwiseModeRNL
    )
    return model_type(parameters, discretization)


def _validate_selected_state(
    model: SingleStreamwiseModeRNL,
    mean: ComplexArray,
    wave: ComplexArray,
    time: float,
) -> None:
    state = RNLState(mean=mean, wave=wave)
    if isinstance(model, ShearedSingleStreamwiseModeRNL):
        model.validate_state_at(state, time, tolerance=1e-8)
    else:
        model.validate_state(state, tolerance=1e-8)


def _selector_value_from_state(
    criterion: str,
    mean: ComplexArray,
    wave: ComplexArray,
    discretization: HermiteFourierDiscretization,
    quadrature_order: int,
    z_points: int,
) -> float:
    if criterion == "streak_wave_l2_product":
        return float(np.linalg.norm(mean[:, 0, :]) * np.linalg.norm(wave))
    geometry = compute_streak_geometry(
        mean[:, 0, :].T,
        discretization,
        quadrature_order=quadrature_order,
        z_points=z_points,
    )
    return float(getattr(geometry, criterion))


def _sha256_text(value: str, name: str) -> str:
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"selected snapshot {name} is not a SHA-256 digest")
    return value


def _current_source_provenance() -> tuple[str, str]:
    """Return current source-tree and Git provenance under the io.py contract."""
    repository_root = Path(__file__).resolve().parents[3]
    source_root = repository_root / "src" / "couette"
    if not source_root.is_dir():
        raise ValueError("could not locate the current couette source tree")
    digest = hashlib.sha256()
    for path in sorted(source_root.rglob("*.py")):
        digest.update(path.relative_to(repository_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        )
        git_commit = completed.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        git_commit = "unknown"
    return digest.hexdigest(), git_commit


_SELECTED_ARCHIVE_ARRAY_HASHES = {
    "selected_means_sha256": "means",
    "selected_waves_sha256": "waves",
    "nus_sha256": "nus",
    "amplitude_factors_sha256": "amplitude_factors",
    "times_sha256": "times",
    "sample_indices_sha256": "sample_indices",
    "criteria_sha256": "criteria",
    "criterion_roles_sha256": "criterion_roles",
    "selector_values_sha256": "selector_values",
    "trajectory_sha256s_sha256": "trajectory_sha256s",
    "trajectory_sample_counts_sha256": "trajectory_sample_counts",
    "mean_sha256s_sha256": "mean_sha256s",
    "wave_sha256s_sha256": "wave_sha256s",
}

_SELECTED_ARCHIVE_FIELDS = {
    "means",
    "waves",
    "nus",
    "amplitude_factors",
    "times",
    "sample_indices",
    "criteria",
    "criterion_roles",
    "selector_values",
    "trajectory_sha256s",
    "trajectory_sample_counts",
    "mean_sha256s",
    "wave_sha256s",
    "z_mode_numbers",
    "hermite_modes",
    "fourier_modes",
    "scale",
    "diagnostic_quadrature_order",
    "diagnostic_z_points",
    "streamwise_mode",
    "coordinate_system",
    "selection_rule",
    "selection_version",
    "geometry_definition_version",
    "source_config_sha256",
    "config_digest",
    "seed_artifact_sha256",
    "source_tree_sha256",
    "source_git_commit",
    "artifact_source_tree_sha256",
    "artifact_source_git_commit",
    "peak_streak_control_artifact",
    "peak_streak_control_rule",
} | set(_SELECTED_ARCHIVE_ARRAY_HASHES)


def _read_selected_archive(path: Path) -> dict[str, np.ndarray]:
    try:
        archive = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise ValueError(
            f"could not read selected RNL snapshot archive: {path}"
        ) from error
    with archive:
        missing = _SELECTED_ARCHIVE_FIELDS.difference(archive.files)
        if missing:
            raise ValueError(
                "selected_snapshots.npz is missing fields: "
                + ", ".join(sorted(missing))
            )
        return {name: np.asarray(archive[name]) for name in _SELECTED_ARCHIVE_FIELDS}


def _validate_archive_scalars(
    stored: dict[str, np.ndarray],
    *,
    directory: Path,
    config: dict[str, Any],
    metadata: dict[str, Any],
    discretization: HermiteFourierDiscretization,
    coordinate_system: str,
    source_config_sha256: str,
    seed_artifact_sha256: str,
    quadrature_order: int,
    z_points: int,
) -> None:
    expectations: tuple[tuple[str, Any], ...] = (
        ("hermite_modes", discretization.hermite_modes),
        ("fourier_modes", discretization.fourier_modes),
        ("scale", discretization.scale),
        ("diagnostic_quadrature_order", quadrature_order),
        ("diagnostic_z_points", z_points),
        ("streamwise_mode", int(config["streamwise_mode"])),
        ("coordinate_system", coordinate_system),
        ("selection_rule", RNL_SNAPSHOT_SELECTION_RULE),
        ("selection_version", RNL_SNAPSHOT_SELECTION_VERSION),
        (
            "geometry_definition_version",
            STREAK_GEOMETRY_DEFINITION_VERSION,
        ),
        ("source_config_sha256", source_config_sha256),
        ("config_digest", directory.name),
        ("seed_artifact_sha256", seed_artifact_sha256),
        ("source_tree_sha256", str(metadata["source_tree_sha256"])),
        ("source_git_commit", str(metadata.get("git_commit", ""))),
        (
            "artifact_source_tree_sha256",
            str(metadata["source_tree_sha256"]),
        ),
        (
            "artifact_source_git_commit",
            str(metadata.get("git_commit", "")),
        ),
        ("peak_streak_control_artifact", "peak_streak_snapshots.npz"),
        (
            "peak_streak_control_rule",
            "maximum_streak_l2_over_configured_time_samples",
        ),
    )
    for name, expected in expectations:
        try:
            value = stored[name].item()
        except ValueError as error:
            raise ValueError(f"selected snapshot {name} must be scalar") from error
        matches = (
            np.isclose(float(value), expected, rtol=0.0, atol=1e-14)
            if isinstance(expected, float)
            else str(value) == str(expected)
        )
        if not matches:
            raise ValueError(f"selected snapshot {name} mismatches provenance")
    if not np.array_equal(
        np.asarray(stored["z_mode_numbers"], dtype=int),
        discretization.z_mode_numbers,
    ):
        raise ValueError("selected snapshot spanwise modes mismatch config")
    for hash_name, array_name in _SELECTED_ARCHIVE_ARRAY_HASHES.items():
        stored_hash = _sha256_text(str(stored[hash_name].item()), hash_name)
        if stored_hash != array_sha256(stored[array_name]):
            raise ValueError(f"selected snapshot {hash_name} does not match its array")


def _stored_selected_snapshots(
    path: Path,
    *,
    directory: Path,
    config: dict[str, Any],
    metadata: dict[str, Any],
    runs: Any,
    discretization: HermiteFourierDiscretization,
    coordinate_system: str,
    coordinate_system_source: str,
    source_config_sha256: str,
    seed_artifact_sha256: str,
) -> tuple[RNLSelectedSnapshot, ...]:
    stored = _read_selected_archive(path)
    means = np.asarray(stored["means"], dtype=complex)
    waves = np.asarray(stored["waves"], dtype=complex)
    nus = np.asarray(stored["nus"], dtype=float)
    amplitudes = np.asarray(stored["amplitude_factors"], dtype=float)
    times = np.asarray(stored["times"], dtype=float)
    if not np.issubdtype(stored["sample_indices"].dtype, np.integer):
        raise ValueError("selected snapshot indices must be integers")
    if not np.issubdtype(stored["trajectory_sample_counts"].dtype, np.integer):
        raise ValueError("selected snapshot sample counts must be integers")
    sample_indices = np.asarray(stored["sample_indices"], dtype=np.int64)
    sample_counts = np.asarray(stored["trajectory_sample_counts"], dtype=np.int64)
    criteria = np.asarray(stored["criteria"]).astype(str)
    criterion_roles = np.asarray(stored["criterion_roles"]).astype(str)
    selector_values = np.asarray(stored["selector_values"], dtype=float)
    trajectory_hashes = np.asarray(stored["trajectory_sha256s"]).astype(str)
    mean_hashes = np.asarray(stored["mean_sha256s"]).astype(str)
    wave_hashes = np.asarray(stored["wave_sha256s"]).astype(str)

    pairs = _configured_run_pairs(config, runs)
    criterion_count = len(DANGEROUS_SNAPSHOT_CRITERIA)
    expected_count = len(pairs) * criterion_count
    state_shape = (
        expected_count,
        discretization.mode_count,
        3,
        discretization.hermite_modes,
    )
    if means.shape != state_shape or waves.shape != state_shape:
        raise ValueError("selected snapshot coefficient shapes are invalid")
    aligned = (
        nus,
        amplitudes,
        times,
        sample_indices,
        sample_counts,
        criteria,
        criterion_roles,
        selector_values,
        trajectory_hashes,
        mean_hashes,
        wave_hashes,
    )
    if any(array.shape != (expected_count,) for array in aligned):
        raise ValueError("selected snapshot selector arrays are not aligned")
    if not all(
        np.all(np.isfinite(array))
        for array in (nus, amplitudes, times, selector_values)
    ):
        raise ValueError("selected snapshot selectors must be finite")

    expected_nus = np.asarray(
        [nu for nu, _amplitude in pairs for _ in DANGEROUS_SNAPSHOT_CRITERIA]
    )
    expected_amplitudes = np.asarray(
        [amplitude for _nu, amplitude in pairs for _ in DANGEROUS_SNAPSHOT_CRITERIA]
    )
    expected_criteria = np.asarray(
        [criterion for _pair in pairs for criterion in DANGEROUS_SNAPSHOT_CRITERIA]
    )
    expected_roles = np.asarray(
        [
            RNL_SNAPSHOT_CRITERION_ROLES[criterion]
            for _pair in pairs
            for criterion in DANGEROUS_SNAPSHOT_CRITERIA
        ]
    )
    if not np.array_equal(nus, expected_nus):
        raise ValueError("selected snapshot nus do not match config order")
    if not np.array_equal(amplitudes, expected_amplitudes):
        raise ValueError("selected snapshot amplitudes do not match config order")
    if not np.array_equal(criteria, expected_criteria):
        raise ValueError("selected snapshot criteria do not match declared order")
    if not np.array_equal(criterion_roles, expected_roles):
        raise ValueError("selected snapshot criterion roles are inconsistent")

    quadrature_order, z_points = resolve_snapshot_diagnostic_grid(
        config, discretization
    )
    _validate_archive_scalars(
        stored,
        directory=directory,
        config=config,
        metadata=metadata,
        discretization=discretization,
        coordinate_system=coordinate_system,
        source_config_sha256=source_config_sha256,
        seed_artifact_sha256=seed_artifact_sha256,
        quadrature_order=quadrature_order,
        z_points=z_points,
    )

    time_points = int(config["time_points"])
    _validate_stored_selection_against_series(
        directory,
        config,
        pairs,
        time_points,
        sample_indices,
        times,
        criteria,
        selector_values,
    )
    models: dict[float, SingleStreamwiseModeRNL] = {}
    snapshots: list[RNLSelectedSnapshot] = []
    for index in range(expected_count):
        nu = float(nus[index])
        if sample_counts[index] != time_points:
            raise ValueError(
                "selected snapshot trajectory sample count mismatches config"
            )
        sample_index = int(sample_indices[index])
        if not 0 <= sample_index < time_points:
            raise ValueError("selected snapshot sample index lies outside trajectory")
        sample_grid = np.linspace(0.0, _scout_final_time(config, nu), time_points)
        if not np.isclose(
            times[index], sample_grid[sample_index], rtol=1e-13, atol=1e-14
        ):
            raise ValueError("selected snapshot time does not match sample index")
        group_start = (index // criterion_count) * criterion_count
        group_stop = group_start + criterion_count
        if len(set(trajectory_hashes[group_start:group_stop])) != 1:
            raise ValueError("one configured run has inconsistent trajectory hashes")
        trajectory_hash = _sha256_text(trajectory_hashes[index], "trajectory_sha256s")
        mean_hash = _sha256_text(mean_hashes[index], "mean_sha256s")
        wave_hash = _sha256_text(wave_hashes[index], "wave_sha256s")
        if mean_hash != array_sha256(means[index]):
            raise ValueError("selected snapshot mean SHA-256 does not match")
        if wave_hash != array_sha256(waves[index]):
            raise ValueError("selected snapshot wave SHA-256 does not match")
        reproduced = _selector_value_from_state(
            criteria[index],
            means[index],
            waves[index],
            discretization,
            quadrature_order,
            z_points,
        )
        if not np.isclose(selector_values[index], reproduced, rtol=5e-13, atol=1e-15):
            raise ValueError("selected snapshot selector value is not reproducible")
        model = models.get(nu)
        if model is None:
            model = _selected_model(config, discretization, nu, coordinate_system)
            models[nu] = model
        _validate_selected_state(model, means[index], waves[index], float(times[index]))
        snapshots.append(
            RNLSelectedSnapshot(
                run_directory=directory,
                discretization=discretization,
                nu=nu,
                amplitude_factor=float(amplitudes[index]),
                time=float(times[index]),
                sample_index=sample_index,
                criterion=criteria[index],
                criterion_role=criterion_roles[index],
                selector_value=float(selector_values[index]),
                mean=np.asarray(means[index], dtype=complex),
                wave=np.asarray(waves[index], dtype=complex),
                streamwise_mode=int(config["streamwise_mode"]),
                coordinate_system=coordinate_system,
                coordinate_system_source=coordinate_system_source,
                diagnostic_quadrature_order=quadrature_order,
                diagnostic_z_points=z_points,
                selection_rule=RNL_SNAPSHOT_SELECTION_RULE,
                selection_version=RNL_SNAPSHOT_SELECTION_VERSION,
                geometry_definition_version=(STREAK_GEOMETRY_DEFINITION_VERSION),
                source="stored",
                source_config_sha256=source_config_sha256,
                trajectory_sha256=trajectory_hash,
                mean_sha256=mean_hash,
                wave_sha256=wave_hash,
                seed_artifact_sha256=seed_artifact_sha256,
                source_tree_sha256=str(metadata["source_tree_sha256"]),
                source_git_commit=str(metadata.get("git_commit", "")),
                artifact_source_tree_sha256=str(metadata["source_tree_sha256"]),
                artifact_source_git_commit=str(metadata.get("git_commit", "")),
                config_digest=directory.name,
            )
        )
    return tuple(snapshots)


def _replayed_selected_snapshots(
    *,
    directory: Path,
    config: dict[str, Any],
    metadata: dict[str, Any],
    runs: Any,
    discretization: HermiteFourierDiscretization,
    coordinate_system: str,
    coordinate_system_source: str,
    source_config_sha256: str,
    seed_artifact_sha256: str,
    run_pairs: Sequence[tuple[float, float]] | None = None,
    diagnostic_quadrature_order: int | None = None,
    diagnostic_z_points: int | None = None,
    replay_source: Literal["replayed_legacy", "replayed_forced"] = ("replayed_legacy"),
) -> tuple[RNLSelectedSnapshot, ...]:
    configured_pairs = _configured_run_pairs(config, runs)
    pairs = (
        configured_pairs
        if run_pairs is None
        else _requested_run_pairs(configured_pairs, run_pairs)
    )
    quadrature_order, z_points = resolve_snapshot_diagnostic_grid(
        config,
        discretization,
        quadrature_order=diagnostic_quadrature_order,
        z_points=diagnostic_z_points,
    )
    streamwise_mode = int(config["streamwise_mode"])
    alpha = 2.0 * np.pi * streamwise_mode
    unit_wave = _stored_unit_wave(directory, discretization, alpha)
    time_points = int(config["time_points"])
    if time_points < 2:
        raise ValueError("RNL artifact time_points must be at least two")
    series = _series_by_run(
        directory,
        config,
        configured_pairs,
        time_points,
        require_geometry=False,
    )
    current_source_tree_sha256, current_source_git_commit = _current_source_provenance()
    snapshots: list[RNLSelectedSnapshot] = []
    for nu, amplitude_factor in pairs:
        model = _selected_model(config, discretization, nu, coordinate_system)
        initial_state = RNLState(
            mean=np.zeros(model.tensor_shape, dtype=complex),
            wave=float(amplitude_factor * nu) * unit_wave,
        )
        if isinstance(model, ShearedSingleStreamwiseModeRNL):
            model.validate_state_at(initial_state, 0.0)
            trajectory = integrate_sheared_rnl(model, initial_state)
        else:
            model.validate_state(initial_state)
            trajectory = integrate_rnl(model, initial_state)
        times = np.linspace(0.0, model.parameters.final_time, time_points)
        sampled_states = tuple(trajectory.evaluate(float(time)) for time in times)
        means = np.asarray([state.mean for state in sampled_states], dtype=complex)
        waves = np.asarray([state.wave for state in sampled_states], dtype=complex)
        stored_rows = series[(nu, amplitude_factor)]
        first_state = sampled_states[0]
        audits = {
            "streak_l2": solver_scaled_trajectory_norm_audit(
                np.asarray([row["streak_l2"] for row in stored_rows]),
                complex_coefficient_count=first_state.mean[:, 0, :].size,
                relative_tolerance=model.parameters.relative_tolerance,
                absolute_tolerance=model.parameters.absolute_tolerance,
            ),
            "wave_l2": solver_scaled_trajectory_norm_audit(
                np.asarray([row["wave_l2"] for row in stored_rows]),
                complex_coefficient_count=first_state.wave.size,
                relative_tolerance=model.parameters.relative_tolerance,
                absolute_tolerance=model.parameters.absolute_tolerance,
            ),
        }
        for sample_index, (time, state, row) in enumerate(
            zip(times, sampled_states, stored_rows, strict=True)
        ):
            replay_time = float(time)
            stored_time = row["time"]
            if replay_time != stored_time:
                raise ValueError(
                    "legacy replay time mismatch: "
                    f"nu={nu:.17g}, amplitude_factor={amplitude_factor:.17g}, "
                    f"sample_index={sample_index}, expected_time={stored_time:.17g}, "
                    f"replay_time={replay_time:.17g}"
                )
            observed = {
                "streak_l2": float(np.linalg.norm(state.mean[:, 0, :])),
                "wave_l2": model.l2_breakdown(state).wave,
            }
            for quantity, replayed_value in observed.items():
                stored_value = row[quantity]
                tolerance = audits[quantity].tolerance
                residual = abs(replayed_value - stored_value)
                score = residual / tolerance
                if residual > tolerance:
                    raise ValueError(
                        "legacy replay trajectory norm mismatch: "
                        f"nu={nu:.17g}, amplitude_factor={amplitude_factor:.17g}, "
                        f"sample_index={sample_index}, time={replay_time:.17g}, "
                        f"quantity={quantity}, replayed={replayed_value:.17g}, "
                        f"stored={stored_value:.17g}, "
                        f"absolute_residual={residual:.17g}, "
                        f"tolerance={tolerance:.17g}, normalized_score={score:.17g}"
                    )
        danger = diagnose_dangerous_snapshots(
            means,
            waves,
            discretization,
            quadrature_order=quadrature_order,
            z_points=z_points,
        )
        trajectory_hash = trajectory_sha256(times, means, waves)
        for selection in danger.selections:
            selected = sampled_states[selection.sample_index]
            selected_time = float(times[selection.sample_index])
            _validate_selected_state(model, selected.mean, selected.wave, selected_time)
            snapshots.append(
                RNLSelectedSnapshot(
                    run_directory=directory,
                    discretization=discretization,
                    nu=nu,
                    amplitude_factor=amplitude_factor,
                    time=selected_time,
                    sample_index=selection.sample_index,
                    criterion=selection.criterion,
                    criterion_role=RNL_SNAPSHOT_CRITERION_ROLES[selection.criterion],
                    selector_value=selection.selector_value,
                    mean=np.asarray(selected.mean, dtype=complex),
                    wave=np.asarray(selected.wave, dtype=complex),
                    streamwise_mode=streamwise_mode,
                    coordinate_system=coordinate_system,
                    coordinate_system_source=coordinate_system_source,
                    diagnostic_quadrature_order=quadrature_order,
                    diagnostic_z_points=z_points,
                    selection_rule=RNL_SNAPSHOT_SELECTION_RULE,
                    selection_version=RNL_SNAPSHOT_SELECTION_VERSION,
                    geometry_definition_version=(STREAK_GEOMETRY_DEFINITION_VERSION),
                    source=replay_source,
                    source_config_sha256=source_config_sha256,
                    trajectory_sha256=trajectory_hash,
                    mean_sha256=array_sha256(selected.mean),
                    wave_sha256=array_sha256(selected.wave),
                    seed_artifact_sha256=seed_artifact_sha256,
                    source_tree_sha256=current_source_tree_sha256,
                    source_git_commit=current_source_git_commit,
                    artifact_source_tree_sha256=str(metadata["source_tree_sha256"]),
                    artifact_source_git_commit=str(metadata.get("git_commit", "")),
                    config_digest=directory.name,
                )
            )
    return tuple(snapshots)


def _selection_artifact_context(
    run_directory: Path | str,
) -> tuple[Path, dict[str, Any]]:
    """Read and validate the immutable inputs shared by selection loaders."""
    directory = Path(run_directory).resolve()
    config_path = directory / "config.json"
    config = _json(config_path)
    if not isinstance(config, dict):
        raise ValueError("RNL artifact config.json must contain a mapping")
    metadata = _json(directory / "metadata.json")
    if not isinstance(metadata, dict):
        raise ValueError("RNL artifact metadata.json must contain a mapping")
    computed_config_digest = compute_config_digest(config)
    if computed_config_digest != str(metadata.get("config_digest", "")):
        raise ValueError("config digest mismatch between config.json and metadata.json")
    if directory.name != computed_config_digest:
        raise ValueError("config digest mismatch between config.json and run directory")
    _sha256_text(
        str(metadata.get("source_tree_sha256", "")),
        "source_tree_sha256",
    )
    source_config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    seed_path = directory / "seed.npz"
    try:
        seed_artifact_sha256 = hashlib.sha256(seed_path.read_bytes()).hexdigest()
    except OSError as error:
        raise ValueError(f"could not hash RNL seed archive: {seed_path}") from error
    runs = _json(directory / "runs.json")
    discretization = _artifact_discretization(config)
    selected_path = directory / "selected_snapshots.npz"
    coordinate_evidence = (
        selected_path
        if selected_path.is_file()
        else directory / "peak_streak_snapshots.npz"
    )
    coordinate_system, coordinate_system_source = _coordinate_system(
        config, coordinate_evidence
    )
    common = {
        "directory": directory,
        "config": config,
        "metadata": metadata,
        "runs": runs,
        "discretization": discretization,
        "coordinate_system": coordinate_system,
        "coordinate_system_source": coordinate_system_source,
        "source_config_sha256": source_config_sha256,
        "seed_artifact_sha256": seed_artifact_sha256,
    }
    return selected_path, common


def replay_rnl_selected_snapshots(
    run_directory: Path | str,
    *,
    run_pairs: Sequence[tuple[float, float]],
    diagnostic_quadrature_order: int | None = None,
    diagnostic_z_points: int | None = None,
) -> tuple[RNLSelectedSnapshot, ...]:
    """Force one replay of each requested exact scout trajectory.

    The complete parent ``series.csv`` is parsed and validated before any
    requested trajectory is integrated.  Only the exact configured pairs in
    ``run_pairs`` are then replayed, and each replay supplies all four declared
    selectors on one explicitly resolved diagnostic grid.  This function is
    read-only with respect to the source artifact, including when that artifact
    has no stored selected-snapshot archive.
    """
    _selected_path, common = _selection_artifact_context(run_directory)
    return _replayed_selected_snapshots(
        **common,
        run_pairs=run_pairs,
        diagnostic_quadrature_order=diagnostic_quadrature_order,
        diagnostic_z_points=diagnostic_z_points,
        replay_source="replayed_forced",
    )


def load_rnl_selected_snapshots(
    run_directory: Path | str,
) -> tuple[RNLSelectedSnapshot, ...]:
    """Bulk-load all four candidate-coverage samples for every scout run.

    Current artifacts are loaded from ``selected_snapshots.npz`` with array,
    selector, grid, and provenance validation.  For an older artifact without
    that archive, every configured trajectory is replayed once in memory and
    selected under the current versioned rule.  The compatibility path never
    writes into the old artifact directory.
    """
    selected_path, common = _selection_artifact_context(run_directory)
    if selected_path.is_file():
        return _stored_selected_snapshots(selected_path, **common)
    return _replayed_selected_snapshots(**common)


__all__ = [
    "DANGEROUS_SNAPSHOT_CRITERIA",
    "RNL_SNAPSHOT_CRITERION_ROLES",
    "RNL_SNAPSHOT_SELECTION_RULE",
    "RNL_SNAPSHOT_SELECTION_VERSION",
    "RNL_TRAJECTORY_NORM_AUDIT_VERSION",
    "DangerousSnapshotSelection",
    "DangerousTrajectoryDiagnostics",
    "RNLSelectedSnapshot",
    "SelectedSnapshotRecord",
    "TrajectoryNormAudit",
    "array_sha256",
    "diagnose_dangerous_snapshots",
    "load_rnl_selected_snapshots",
    "replay_rnl_selected_snapshots",
    "resolve_snapshot_diagnostic_grid",
    "solver_scaled_trajectory_norm_audit",
    "trajectory_sha256",
    "write_selected_snapshots",
]
