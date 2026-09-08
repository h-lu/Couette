"""Export filtered dangerous RNL snapshots as an immutable derived artifact."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from couette.diagnostics.streak_geometry import STREAK_GEOMETRY_DEFINITION_VERSION
from couette.experiments.rnl_selection import (
    DANGEROUS_SNAPSHOT_CRITERIA,
    RNL_SNAPSHOT_SELECTION_RULE,
    RNL_SNAPSHOT_SELECTION_VERSION,
    RNL_TRAJECTORY_NORM_AUDIT_VERSION,
    RNLSelectedSnapshot,
    _coordinate_system,
    array_sha256,
    replay_rnl_selected_snapshots,
)
from couette.io import (
    build_metadata,
    config_digest,
    prepare_run_directory,
    write_csv,
    write_json,
)

RNL_SELECTED_EXPORT_SCHEMA_VERSION = "rnl_selected_snapshot_export_v1"
_PARENT_REQUIRED_INPUTS = (
    "config.json",
    "metadata.json",
    "runs.json",
    "seed.npz",
    "series.csv",
)
_ARCHIVE_HASHED_ARRAYS = (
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
)


def _read_json(path: Path, description: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read {description}: {path}") from error


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise ValueError(f"could not hash artifact file: {path}") from error


def _path_safe_label(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("each source scout requires a string label")
    label = value
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    if not label or any(character not in allowed for character in label):
        raise ValueError("source scout labels must use letters, digits, '-' or '_'")
    return label


def _exact_positive_config_values(
    config: dict[str, Any], key: str
) -> tuple[float, ...]:
    raw = config.get(key)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"parent RNL {key} must be a nonempty list")
    values = tuple(float(value) for value in raw)
    if any(not np.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError(f"parent RNL {key} must be finite and positive")
    if len(set(values)) != len(values):
        raise ValueError(f"parent RNL {key} must be unique")
    return values


def _parent_compatibility_signature(
    directory: Path,
    config: dict[str, Any],
    requested_run_pairs: tuple[tuple[float, float], ...],
) -> dict[str, Any]:
    """Return the dynamics shared across resolution-only parent variants."""
    streamwise_mode = config.get("streamwise_mode")
    if (
        isinstance(streamwise_mode, bool)
        or not isinstance(streamwise_mode, (int, np.integer))
        or int(streamwise_mode) == 0
    ):
        raise ValueError("parent RNL streamwise_mode must be a nonzero integer")
    final_time_factor = float(config.get("final_time_factor", np.nan))
    if not np.isfinite(final_time_factor) or final_time_factor <= 0.0:
        raise ValueError("parent RNL final_time_factor must be finite and positive")
    time_points = config.get("time_points")
    if (
        isinstance(time_points, bool)
        or not isinstance(time_points, (int, np.integer))
        or int(time_points) < 2
    ):
        raise ValueError("parent RNL time_points must be an integer of at least two")
    raw_discretization = config.get("discretization")
    if not isinstance(raw_discretization, dict):
        raise ValueError("parent RNL discretization must be a mapping")
    hermite_scale = float(raw_discretization.get("scale", 1.0))
    if not np.isfinite(hermite_scale) or hermite_scale <= 0.0:
        raise ValueError("parent RNL Hermite scale must be finite and positive")

    seed_kind = str(config.get("seed_kind", "gaussian_oblique_pair"))
    seed_spanwise_mode = config.get("seed_spanwise_mode", 1)
    if (
        isinstance(seed_spanwise_mode, bool)
        or not isinstance(seed_spanwise_mode, (int, np.integer))
        or int(seed_spanwise_mode) == 0
    ):
        raise ValueError("parent RNL seed_spanwise_mode must be a nonzero integer")
    seed_identity: dict[str, Any] = {
        "kind": seed_kind,
        "spanwise_mode": int(seed_spanwise_mode),
    }
    if seed_kind == "saved_oblique_pair":
        seed_source_sha256 = config.get("seed_file_sha256")
        if not isinstance(seed_source_sha256, str) or (
            len(seed_source_sha256) != 64
            or any(
                character not in "0123456789abcdef" for character in seed_source_sha256
            )
        ):
            raise ValueError("saved parent RNL seed requires a source SHA-256")
        seed_identity["source_sha256"] = seed_source_sha256
    elif seed_kind == "gaussian_oblique_pair":
        seed_width = float(config.get("seed_width", 1.0))
        seed_crossflow_ratio = float(config.get("seed_crossflow_ratio", 1.0))
        if not np.isfinite(seed_width) or seed_width <= 0.0:
            raise ValueError("Gaussian parent RNL seed width must be positive")
        if not np.isfinite(seed_crossflow_ratio):
            raise ValueError("Gaussian parent RNL crossflow ratio must be finite")
        seed_identity.update(
            {"width": seed_width, "crossflow_ratio": seed_crossflow_ratio}
        )
    elif seed_kind == "projected_random_oblique_pair":
        random_seed = config.get("random_seed", 0)
        if isinstance(random_seed, bool) or not isinstance(
            random_seed, (int, np.integer)
        ):
            raise ValueError("random parent RNL seed must use an integer RNG seed")
        hermite_decay = float(config.get("seed_hermite_decay", 1.5))
        if not np.isfinite(hermite_decay) or hermite_decay < 0.0:
            raise ValueError("random parent RNL Hermite decay must be nonnegative")
        hermite_modes = raw_discretization.get("hermite_modes")
        fourier_modes = raw_discretization.get("fourier_modes")
        if (
            isinstance(hermite_modes, bool)
            or not isinstance(hermite_modes, (int, np.integer))
            or int(hermite_modes) < 2
            or isinstance(fourier_modes, bool)
            or not isinstance(fourier_modes, (int, np.integer))
            or int(fourier_modes) < 0
        ):
            raise ValueError("random parent RNL native truncation is invalid")
        seed_identity.update(
            {
                "random_seed": int(random_seed),
                "hermite_decay": hermite_decay,
                "hermite_modes": int(hermite_modes),
                "fourier_modes": int(fourier_modes),
                "scale": hermite_scale,
            }
        )
    else:
        raise ValueError(f"unsupported parent RNL seed kind: {seed_kind}")

    relative_tolerance = float(config.get("ode_relative_tolerance", 1e-9))
    absolute_tolerance = float(config.get("ode_absolute_tolerance", 1e-11))
    if (
        not np.isfinite(relative_tolerance)
        or relative_tolerance <= 0.0
        or not np.isfinite(absolute_tolerance)
        or absolute_tolerance <= 0.0
    ):
        raise ValueError("parent RNL ODE tolerances must be finite and positive")

    available_nus = _exact_positive_config_values(config, "nus")
    available_amplitudes = _exact_positive_config_values(config, "amplitude_factors")
    for nu, amplitude_factor in requested_run_pairs:
        if nu not in available_nus or amplitude_factor not in available_amplitudes:
            raise ValueError(
                "requested RNL run pair is not available in every parent: "
                f"nu={nu} and amplitude_factor={amplitude_factor}"
            )

    selected_path = directory / "selected_snapshots.npz"
    coordinate_evidence = (
        selected_path
        if selected_path.is_file()
        else directory / "peak_streak_snapshots.npz"
    )
    coordinate_system, _source = _coordinate_system(config, coordinate_evidence)
    return {
        "streamwise_mode": int(streamwise_mode),
        "coordinate_system": coordinate_system,
        "final_time_factor": final_time_factor,
        "time_points": int(time_points),
        "seed_identity": seed_identity,
        "ode_relative_tolerance": relative_tolerance,
        "ode_absolute_tolerance": absolute_tolerance,
        "hermite_scale": hermite_scale,
    }


def _parent_input_manifest(
    directory: Path,
    *,
    label: str,
    requested_run_pairs: tuple[tuple[float, float], ...],
) -> dict[str, Any]:
    """Hash every parent file actually consulted by the forced replay."""
    config_path = directory / "config.json"
    parent_config = _read_json(config_path, "parent RNL config")
    if not isinstance(parent_config, dict):
        raise ValueError("parent RNL config.json must contain a mapping")
    metadata = _read_json(directory / "metadata.json", "parent RNL metadata")
    if not isinstance(metadata, dict):
        raise ValueError("parent RNL metadata.json must contain a mapping")
    parent_digest = config_digest(parent_config)
    if directory.name != parent_digest or str(metadata.get("config_digest")) != (
        parent_digest
    ):
        raise ValueError("parent RNL config digest does not match its directory")
    compatibility_signature = _parent_compatibility_signature(
        directory, parent_config, requested_run_pairs
    )

    names = list(_PARENT_REQUIRED_INPUTS)
    if "coordinate_system" not in parent_config:
        selected_evidence = directory / "selected_snapshots.npz"
        peak_evidence = directory / "peak_streak_snapshots.npz"
        if selected_evidence.is_file():
            names.append(selected_evidence.name)
        elif peak_evidence.is_file():
            names.append(peak_evidence.name)
    digest = hashlib.sha256()
    file_hashes: dict[str, str] = {}
    for name in names:
        path = directory / name
        try:
            contents = path.read_bytes()
        except OSError as error:
            raise ValueError(f"parent RNL artifact is missing {path}") from error
        file_hashes[name] = hashlib.sha256(contents).hexdigest()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(contents)
        digest.update(b"\0")
    return {
        "label": label,
        "locator": {"kind": "rnl_scout", "config_digest": parent_digest},
        "resolved_directory": str(directory),
        "config_digest": parent_digest,
        "config_sha256": file_hashes["config.json"],
        "seed_sha256": file_hashes["seed.npz"],
        "trajectory_sample_count": compatibility_signature["time_points"],
        "input_sha256": digest.hexdigest(),
        "input_file_sha256s": file_hashes,
        "source_tree_sha256": str(metadata.get("source_tree_sha256", "")),
        "source_git_commit": str(metadata.get("git_commit", "")),
        "compatibility_signature": compatibility_signature,
    }


def _positive_unique_nus(config: dict[str, Any]) -> tuple[float, ...]:
    raw = config.get("nus")
    if not isinstance(raw, list) or not raw:
        raise ValueError("nus must be a nonempty list")
    values = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("all nus must be finite and positive")
    if np.unique(values).size != values.size:
        raise ValueError("all nus must be unique")
    return tuple(float(value) for value in values)


def _positive_scalar(config: dict[str, Any], key: str) -> float:
    raw = config.get(key)
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be a finite positive number")
    try:
        value = float(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} must be a finite positive number") from error
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{key} must be a finite positive number")
    return value


def _positive_integer(config: dict[str, Any], key: str) -> int:
    raw = config.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        raise ValueError(f"{key} must be a positive integer")
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _source_scouts(
    config: dict[str, Any],
    repository_root: Path,
    requested_run_pairs: tuple[tuple[float, float], ...],
) -> tuple[dict[str, Any], ...]:
    raw_sources = config.get("source_scouts")
    if not isinstance(raw_sources, list) or len(raw_sources) != 2:
        raise ValueError("source_scouts must contain exactly two mappings")
    sources: list[dict[str, Any]] = []
    labels: set[str] = set()
    directories: set[Path] = set()
    for raw in raw_sources:
        if not isinstance(raw, dict):
            raise ValueError("each source_scouts entry must be a mapping")
        label = _path_safe_label(raw.get("label"))
        if label in labels:
            raise ValueError("source scout labels must be unique")
        configured = raw.get("directory")
        locator = raw.get("locator")
        if configured is not None and locator is not None:
            raise ValueError("source scout must use either directory or locator")
        if configured is not None:
            if not isinstance(configured, (str, Path)):
                raise ValueError("source scout directory must be path-like")
            path = Path(configured)
            if not path.is_absolute():
                path = repository_root / path
        else:
            if not isinstance(locator, dict):
                raise ValueError("each source scout requires a directory or locator")
            kind = str(locator.get("kind", ""))
            digest = str(locator.get("config_digest", ""))
            if kind != "rnl_scout":
                raise ValueError("source scout locator kind must be rnl_scout")
            if len(digest) != 12 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                raise ValueError("source scout locator config_digest is invalid")
            path = repository_root / "results" / kind / digest
        directory = path.resolve()
        if not directory.is_dir():
            raise ValueError(f"source scout directory does not exist: {directory}")
        if directory in directories:
            raise ValueError("source scout directories must be unique")
        source = _parent_input_manifest(
            directory,
            label=label,
            requested_run_pairs=requested_run_pairs,
        )
        for configured_key, source_key in (
            ("parent_input_manifest_sha256", "input_sha256"),
            ("parent_input_file_sha256s", "input_file_sha256s"),
            ("parent_source_tree_sha256", "source_tree_sha256"),
            ("parent_source_git_commit", "source_git_commit"),
        ):
            if configured_key in raw and raw[configured_key] != source[source_key]:
                raise ValueError(
                    f"source scout locator {configured_key} mismatches content"
                )
        sources.append(source)
        labels.add(label)
        directories.add(directory)
    signature = sources[0]["compatibility_signature"]
    if any(source["compatibility_signature"] != signature for source in sources[1:]):
        raise ValueError("source scouts have incompatible dynamics signatures")
    configured_signature = config.get("parent_compatibility_signature")
    if configured_signature is not None and configured_signature != signature:
        raise ValueError("materialized parent compatibility signature mismatches")
    configured_signature_sha256 = config.get("parent_compatibility_signature_sha256")
    if configured_signature_sha256 is not None and configured_signature_sha256 != (
        _compatibility_signature_sha256(signature)
    ):
        raise ValueError("materialized compatibility signature hash mismatches")
    return tuple(sources)


def _compatibility_signature_sha256(signature: dict[str, Any]) -> str:
    payload = json.dumps(
        signature, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _persistent_parent(source: dict[str, Any]) -> dict[str, Any]:
    """Strip runtime paths and retain only content-addressed parent identity."""
    return {
        "label": source["label"],
        "locator": source["locator"],
        "config_sha256": source["config_sha256"],
        "seed_sha256": source["seed_sha256"],
        "trajectory_sample_count": source["trajectory_sample_count"],
        "input_sha256": source["input_sha256"],
        "input_file_sha256s": source["input_file_sha256s"],
        "source_tree_sha256": source["source_tree_sha256"],
        "source_git_commit": source["source_git_commit"],
    }


def _verify_parent_unchanged(
    source: dict[str, Any],
    requested_run_pairs: tuple[tuple[float, float], ...],
) -> None:
    """Reject a parent that changed while its trajectories were replayed."""
    refreshed = _parent_input_manifest(
        Path(source["resolved_directory"]),
        label=source["label"],
        requested_run_pairs=requested_run_pairs,
    )
    if (
        refreshed["input_sha256"] != source["input_sha256"]
        or refreshed["input_file_sha256s"] != source["input_file_sha256s"]
    ):
        raise RuntimeError("parent RNL input changed during forced replay")


def _archive_payload(
    snapshots: tuple[RNLSelectedSnapshot, ...],
    *,
    expected_run_pairs: tuple[tuple[float, float], ...],
    source: dict[str, Any],
    derived_config_digest: str,
    derived_config_sha256: str,
    replay_source_tree_sha256: str,
    replay_source_git_commit: str,
) -> dict[str, np.ndarray]:
    criterion_count = len(DANGEROUS_SNAPSHOT_CRITERIA)
    if len(snapshots) != len(expected_run_pairs) * criterion_count:
        raise ValueError("derived snapshots must contain four records per trajectory")
    first = snapshots[0]
    expected_criteria = tuple(
        criterion
        for _start in range(0, len(snapshots), criterion_count)
        for criterion in DANGEROUS_SNAPSHOT_CRITERIA
    )
    if tuple(snapshot.criterion for snapshot in snapshots) != expected_criteria:
        raise ValueError("derived snapshots do not use the declared criterion order")
    for start in range(0, len(snapshots), criterion_count):
        group = snapshots[start : start + criterion_count]
        head = group[0]
        expected_pair = expected_run_pairs[start // criterion_count]
        if (head.nu, head.amplitude_factor) != expected_pair:
            raise ValueError("derived snapshots do not match requested run-pair order")
        if any(
            snapshot.nu != head.nu
            or snapshot.amplitude_factor != head.amplitude_factor
            or snapshot.trajectory_sha256 != head.trajectory_sha256
            for snapshot in group
        ):
            raise ValueError("derived snapshot trajectory provenance is mixed")
    if any(
        snapshot.discretization != first.discretization
        or snapshot.diagnostic_quadrature_order != first.diagnostic_quadrature_order
        or snapshot.diagnostic_z_points != first.diagnostic_z_points
        or snapshot.streamwise_mode != first.streamwise_mode
        or snapshot.coordinate_system != first.coordinate_system
        or snapshot.coordinate_system_source != first.coordinate_system_source
        or snapshot.config_digest != source["config_digest"]
        or snapshot.source_config_sha256 != source["config_sha256"]
        or snapshot.seed_artifact_sha256 != source["seed_sha256"]
        or snapshot.source != "replayed_forced"
        or snapshot.source_tree_sha256 != replay_source_tree_sha256
        or snapshot.source_git_commit != replay_source_git_commit
        or snapshot.artifact_source_tree_sha256 != source["source_tree_sha256"]
        or snapshot.artifact_source_git_commit != source["source_git_commit"]
        for snapshot in snapshots
    ):
        raise ValueError(
            "derived snapshots have inconsistent parent or replay provenance"
        )
    if any(
        snapshot.mean_sha256 != array_sha256(snapshot.mean)
        or snapshot.wave_sha256 != array_sha256(snapshot.wave)
        for snapshot in snapshots
    ):
        raise ValueError("derived snapshot coefficient hashes are inconsistent")

    payload: dict[str, np.ndarray] = {
        "means": np.asarray([snapshot.mean for snapshot in snapshots], dtype=complex),
        "waves": np.asarray([snapshot.wave for snapshot in snapshots], dtype=complex),
        "nus": np.asarray([snapshot.nu for snapshot in snapshots], dtype=float),
        "amplitude_factors": np.asarray(
            [snapshot.amplitude_factor for snapshot in snapshots], dtype=float
        ),
        "times": np.asarray([snapshot.time for snapshot in snapshots], dtype=float),
        "sample_indices": np.asarray(
            [snapshot.sample_index for snapshot in snapshots], dtype=np.int64
        ),
        "criteria": np.asarray([snapshot.criterion for snapshot in snapshots]),
        "criterion_roles": np.asarray(
            [snapshot.criterion_role for snapshot in snapshots]
        ),
        "selector_values": np.asarray(
            [snapshot.selector_value for snapshot in snapshots], dtype=float
        ),
        "trajectory_sha256s": np.asarray(
            [snapshot.trajectory_sha256 for snapshot in snapshots]
        ),
        "trajectory_sample_counts": np.asarray(
            [source["trajectory_sample_count"] for _snapshot in snapshots],
            dtype=np.int64,
        ),
        "mean_sha256s": np.asarray([snapshot.mean_sha256 for snapshot in snapshots]),
        "wave_sha256s": np.asarray([snapshot.wave_sha256 for snapshot in snapshots]),
        "z_mode_numbers": first.discretization.z_mode_numbers,
        "hermite_modes": np.array([first.discretization.hermite_modes]),
        "fourier_modes": np.array([first.discretization.fourier_modes]),
        "scale": np.array([first.discretization.scale]),
        "diagnostic_quadrature_order": np.array([first.diagnostic_quadrature_order]),
        "diagnostic_z_points": np.array([first.diagnostic_z_points]),
        "streamwise_mode": np.array([first.streamwise_mode]),
        "coordinate_system": np.array([first.coordinate_system]),
        "coordinate_system_source": np.array([first.coordinate_system_source]),
        "selection_rule": np.array([RNL_SNAPSHOT_SELECTION_RULE]),
        "selection_version": np.array([RNL_SNAPSHOT_SELECTION_VERSION]),
        "geometry_definition_version": np.array([STREAK_GEOMETRY_DEFINITION_VERSION]),
        "export_schema_version": np.array([RNL_SELECTED_EXPORT_SCHEMA_VERSION]),
        "trajectory_norm_audit_version": np.array([RNL_TRAJECTORY_NORM_AUDIT_VERSION]),
        "record_source": np.array(["replayed_forced"]),
        "derived_config_digest": np.array([derived_config_digest]),
        "derived_config_sha256": np.array([derived_config_sha256]),
        "parent_label": np.array([source["label"]]),
        "parent_config_digest": np.array([source["config_digest"]]),
        "parent_config_sha256": np.array([source["config_sha256"]]),
        "parent_input_manifest_sha256": np.array([source["input_sha256"]]),
        "parent_seed_sha256": np.array([source["seed_sha256"]]),
        "parent_source_tree_sha256": np.array([source["source_tree_sha256"]]),
        "parent_source_git_commit": np.array([source["source_git_commit"]]),
        "replay_source_tree_sha256": np.array([replay_source_tree_sha256]),
        "replay_source_git_commit": np.array([replay_source_git_commit]),
    }
    for name in _ARCHIVE_HASHED_ARRAYS:
        payload[f"{name}_array_sha256"] = np.array([array_sha256(payload[name])])
    return payload


def _selection_csv_rows(
    label: str,
    source: dict[str, Any],
    snapshots: tuple[RNLSelectedSnapshot, ...],
) -> list[dict[str, Any]]:
    return [
        {
            "source_label": label,
            "parent_config_digest": source["config_digest"],
            "parent_input_manifest_sha256": source["input_sha256"],
            "parent_source_tree_sha256": source["source_tree_sha256"],
            "parent_source_git_commit": source["source_git_commit"],
            "replay_source_tree_sha256": snapshot.source_tree_sha256,
            "replay_source_git_commit": snapshot.source_git_commit,
            "nu": snapshot.nu,
            "amplitude_factor": snapshot.amplitude_factor,
            "time": snapshot.time,
            "sample_index": snapshot.sample_index,
            "criterion": snapshot.criterion,
            "criterion_role": snapshot.criterion_role,
            "selector_value": snapshot.selector_value,
            "trajectory_sha256": snapshot.trajectory_sha256,
            "mean_sha256": snapshot.mean_sha256,
            "wave_sha256": snapshot.wave_sha256,
            "diagnostic_quadrature_order": snapshot.diagnostic_quadrature_order,
            "diagnostic_z_points": snapshot.diagnostic_z_points,
            "selection_rule": snapshot.selection_rule,
            "selection_version": snapshot.selection_version,
            "geometry_definition_version": snapshot.geometry_definition_version,
            "trajectory_norm_audit_version": RNL_TRAJECTORY_NORM_AUDIT_VERSION,
        }
        for snapshot in snapshots
    ]


def run_rnl_selected_snapshot_export(
    config: dict[str, Any], repository_root: Path
) -> Path:
    """Replay a filtered source pair and persist an auditable derived artifact."""
    nus = _positive_unique_nus(config)
    amplitude_factor = _positive_scalar(config, "amplitude_factor")
    diagnostic_quadrature_order = _positive_integer(
        config, "diagnostic_quadrature_order"
    )
    diagnostic_z_points = _positive_integer(config, "diagnostic_z_points")
    run_pairs = tuple((nu, amplitude_factor) for nu in nus)
    sources = _source_scouts(config, repository_root, run_pairs)
    compatibility_signature = sources[0]["compatibility_signature"]
    compatibility_signature_sha256 = _compatibility_signature_sha256(
        compatibility_signature
    )

    run_config = {key: value for key, value in config.items() if key != "output_root"}
    run_config["source_scouts"] = [
        {
            "label": source["label"],
            "locator": source["locator"],
            "parent_input_manifest_sha256": source["input_sha256"],
            "parent_input_file_sha256s": source["input_file_sha256s"],
            "parent_source_tree_sha256": source["source_tree_sha256"],
            "parent_source_git_commit": source["source_git_commit"],
        }
        for source in sources
    ]
    run_config["selection_rule"] = RNL_SNAPSHOT_SELECTION_RULE
    run_config["selection_version"] = RNL_SNAPSHOT_SELECTION_VERSION
    run_config["geometry_definition_version"] = STREAK_GEOMETRY_DEFINITION_VERSION
    run_config["export_schema_version"] = RNL_SELECTED_EXPORT_SCHEMA_VERSION
    run_config["trajectory_norm_audit_version"] = RNL_TRAJECTORY_NORM_AUDIT_VERSION
    run_config["parent_compatibility_signature"] = compatibility_signature
    run_config["parent_compatibility_signature_sha256"] = compatibility_signature_sha256
    metadata = build_metadata(repository_root, run_config)
    metadata["trajectory_norm_audit_version"] = RNL_TRAJECTORY_NORM_AUDIT_VERSION
    output_root = Path(config.get("output_root", "results"))
    if not output_root.is_absolute():
        output_root = repository_root / output_root
    directory = prepare_run_directory(
        output_root,
        "rnl_selected_snapshots",
        run_config,
        source_tree_sha256=str(metadata["source_tree_sha256"]),
    )
    derived_config_sha256 = _file_sha256(directory / "config.json")

    all_rows: list[dict[str, Any]] = []
    parent_outputs: list[dict[str, Any]] = []
    replayed_sources: list[tuple[dict[str, Any], tuple[RNLSelectedSnapshot, ...]]] = []
    for source in sources:
        snapshots = replay_rnl_selected_snapshots(
            source["resolved_directory"],
            run_pairs=run_pairs,
            diagnostic_quadrature_order=diagnostic_quadrature_order,
            diagnostic_z_points=diagnostic_z_points,
        )
        replayed_sources.append((source, snapshots))
    for source, _snapshots in replayed_sources:
        _verify_parent_unchanged(source, run_pairs)
    for source, snapshots in replayed_sources:
        archive_name = f"{source['label']}_selected_snapshots.npz"
        archive_path = directory / archive_name
        payload = _archive_payload(
            snapshots,
            expected_run_pairs=run_pairs,
            source=source,
            derived_config_digest=directory.name,
            derived_config_sha256=derived_config_sha256,
            replay_source_tree_sha256=str(metadata["source_tree_sha256"]),
            replay_source_git_commit=str(metadata["git_commit"]),
        )
        np.savez_compressed(archive_path, **payload)
        all_rows.extend(_selection_csv_rows(source["label"], source, snapshots))
        parent_outputs.append(
            {
                **_persistent_parent(source),
                "archive": archive_name,
                "archive_sha256": _file_sha256(archive_path),
                "trajectory_count": len(snapshots) // len(DANGEROUS_SNAPSHOT_CRITERIA),
                "selected_record_count": len(snapshots),
                "hermite_modes": snapshots[0].discretization.hermite_modes,
                "fourier_modes": snapshots[0].discretization.fourier_modes,
                "scale": snapshots[0].discretization.scale,
            }
        )

    fields = tuple(all_rows[0])
    selections_path = directory / "selections.csv"
    write_csv(selections_path, all_rows, fields)
    summary = {
        "evidence_level": "raw finite-dimensional filtered RNL snapshot selection",
        "conjecture_status": (
            "not tested: this artifact only selects reachable candidates"
        ),
        "export_schema_version": RNL_SELECTED_EXPORT_SCHEMA_VERSION,
        "trajectory_norm_audit_version": RNL_TRAJECTORY_NORM_AUDIT_VERSION,
        "amplitude_factor": amplitude_factor,
        "nus": list(nus),
        "diagnostic_quadrature_order": diagnostic_quadrature_order,
        "diagnostic_z_points": diagnostic_z_points,
        "source_count": len(sources),
        "trajectory_count": len(sources) * len(run_pairs),
        "selected_record_count": len(all_rows),
        "criteria": list(DANGEROUS_SNAPSHOT_CRITERIA),
        "parent_compatibility_signature": compatibility_signature,
        "parent_compatibility_signature_sha256": (compatibility_signature_sha256),
        "source_outputs": [
            {
                key: value
                for key, value in source.items()
                if key not in {"resolved_directory", "input_file_sha256s"}
            }
            for source in parent_outputs
        ],
    }
    summary_path = directory / "summary.json"
    write_json(summary_path, summary)
    metadata_path = directory / "metadata.json"
    write_json(metadata_path, metadata)
    manifest = {
        "export_schema_version": RNL_SELECTED_EXPORT_SCHEMA_VERSION,
        "trajectory_norm_audit_version": RNL_TRAJECTORY_NORM_AUDIT_VERSION,
        "derived_config_digest": directory.name,
        "derived_config_sha256": derived_config_sha256,
        "selection_rule": RNL_SNAPSHOT_SELECTION_RULE,
        "selection_version": RNL_SNAPSHOT_SELECTION_VERSION,
        "geometry_definition_version": STREAK_GEOMETRY_DEFINITION_VERSION,
        "requested_nus": list(nus),
        "requested_amplitude_factor": amplitude_factor,
        "diagnostic_quadrature_order": diagnostic_quadrature_order,
        "diagnostic_z_points": diagnostic_z_points,
        "parent_compatibility_signature": compatibility_signature,
        "parent_compatibility_signature_sha256": (compatibility_signature_sha256),
        "replay_provenance": {
            "source_tree_sha256": metadata["source_tree_sha256"],
            "git_commit": metadata["git_commit"],
            "git_worktree_dirty": metadata["git_worktree_dirty"],
        },
        "parents": parent_outputs,
        "outputs": {
            "selections.csv": _file_sha256(selections_path),
            "summary.json": _file_sha256(summary_path),
            "metadata.json": _file_sha256(metadata_path),
        },
    }
    write_json(directory / "manifest.json", manifest)
    return directory.resolve()


__all__ = [
    "RNL_SELECTED_EXPORT_SCHEMA_VERSION",
    "run_rnl_selected_snapshot_export",
]
