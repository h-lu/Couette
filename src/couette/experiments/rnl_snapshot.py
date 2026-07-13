"""Load sampled peak-streak mean snapshots from RNL scout artifacts."""

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from couette.experiments.rnl_selection import (
    RNLSelectedSnapshot,
    load_rnl_selected_snapshots,
)
from couette.io import config_digest as compute_config_digest
from couette.models.frozen_streak import (
    FrozenStreakOperator,
    FrozenStreakParameters,
    MeanWaveOperator,
    reproject_coefficients,
)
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


@dataclass(frozen=True)
class RNLPeakStreakSnapshot:
    """A scout's native mean coefficients at its sampled streak maximum."""

    run_directory: Path
    discretization: HermiteFourierDiscretization
    nu: float
    amplitude_factor: float
    time: float
    mean: ComplexArray
    streamwise_mode: int
    coordinate_system: str
    coordinate_system_source: str
    reported_peak_streak_l2: float
    reconstructed_peak_streak_l2: float
    source: Literal["stored", "replayed"]
    seed_artifact_sha256: str
    source_oblique_seed_sha256: str | None
    source_tree_sha256: str
    source_git_commit: str
    config_digest: str
    reprojected_from: tuple[int, int, float] | None = None

    def __post_init__(self) -> None:
        expected = (
            self.discretization.mode_count,
            3,
            self.discretization.hermite_modes,
        )
        if self.mean.shape != expected:
            raise ValueError(f"mean must have shape {expected}")
        if not np.all(np.isfinite(self.mean)):
            raise ValueError("mean coefficients must be finite")
        scale = max(float(np.linalg.norm(self.mean)), 1e-300)
        mean_space = HermiteFourierSolenoidalSpace(self.discretization, 0.0)
        divergence_defect = float(
            np.linalg.norm(mean_space.divergence(self.mean)) / scale
        )
        reality_defect = float(
            np.linalg.norm(
                SingleStreamwiseModeRNL.sharp_tensor(self.mean) - self.mean
            )
            / scale
        )
        if divergence_defect > 1e-9:
            raise ValueError(
                "mean snapshot is not discretely divergence free: "
                f"relative defect {divergence_defect:.3e}"
            )
        if reality_defect > 1e-9:
            raise ValueError(
                "mean snapshot does not represent a real physical field: "
                f"relative defect {reality_defect:.3e}"
            )

    @property
    def streak(self) -> ComplexArray:
        """Return native ``(y,z)`` coefficients of the streamwise mean."""
        return self.mean[:, 0, :].T

    @property
    def roll_y(self) -> ComplexArray:
        """Return native ``(y,z)`` coefficients of wall-normal mean velocity."""
        return self.mean[:, 1, :].T

    @property
    def roll_z(self) -> ComplexArray:
        """Return native ``(y,z)`` coefficients of spanwise mean velocity."""
        return self.mean[:, 2, :].T

    def frozen_operator(self, *, include_roll: bool = True) -> FrozenStreakOperator:
        """Build the frozen wave operator without fitting or rescaling the mean.

        With ``include_roll=True``, the physical RNL roll is passed directly to
        :class:`MeanWaveOperator`.  In particular, it is not multiplied by
        ``nu`` a second time as a slow-orbit roll would be.
        """
        parameters = FrozenStreakParameters(self.nu, self.streamwise_mode)
        if include_roll:
            return MeanWaveOperator(
                parameters,
                self.discretization,
                self.streak,
                self.roll_y,
                self.roll_z,
            )
        return FrozenStreakOperator(
            parameters,
            self.discretization,
            self.streak,
        )

    def reproject_to(
        self, discretization: HermiteFourierDiscretization
    ) -> "RNLPeakStreakSnapshot":
        """Physically reproject the mean, then apply the alpha-zero Leray map.

        This computes the target Galerkin approximation without norm or
        amplitude rescaling.  Truncation, cross-scale quadrature, and the
        target Leray map can change the resolved field; the source artifact's
        reported peak norm is therefore retained separately from the norm of
        the reprojected coefficients.
        """
        coefficients = reproject_coefficients(
            self.mean,
            self.discretization,
            discretization,
            3,
        )
        mean_space = HermiteFourierSolenoidalSpace(discretization, 0.0)
        projected = mean_space.project(coefficients)
        projected = SingleStreamwiseModeRNL.realify_tensor(projected)
        return replace(
            self,
            discretization=discretization,
            mean=np.asarray(projected, dtype=complex),
            reconstructed_peak_streak_l2=float(
                np.linalg.norm(projected[:, 0, :])
            ),
            reprojected_from=(
                self.discretization.hermite_modes,
                self.discretization.fourier_modes,
                self.discretization.scale,
            ),
        )


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read RNL artifact file: {path}") from error


def _discretization(config: dict[str, Any]) -> HermiteFourierDiscretization:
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


def _selected_run(
    runs: Any, nu: float, amplitude_factor: float
) -> dict[str, Any]:
    if not isinstance(runs, list):
        raise ValueError("RNL artifact runs.json must contain a list")
    matches = [
        row
        for row in runs
        if isinstance(row, dict)
        and np.isclose(float(row.get("nu", np.nan)), nu, rtol=1e-13, atol=0.0)
        and np.isclose(
            float(row.get("amplitude_factor", np.nan)),
            amplitude_factor,
            rtol=1e-13,
            atol=0.0,
        )
    ]
    if len(matches) != 1:
        raise ValueError(
            "RNL artifact must contain exactly one run matching "
            f"nu={nu} and amplitude_factor={amplitude_factor}"
        )
    selected = matches[0]
    required = {"peak_streak_l2", "peak_streak_time"}
    missing = required.difference(selected)
    if missing:
        raise ValueError(
            "selected RNL run is missing fields: " + ", ".join(sorted(missing))
        )
    return selected


def _coordinate_system(
    config: dict[str, Any], snapshot_path: Path
) -> tuple[str, str]:
    """Resolve the coordinate convention with an auditable schema rule."""
    configured = config.get("coordinate_system")
    if configured is not None:
        coordinate_system = str(configured)
        source = "config"
    elif snapshot_path.is_file():
        try:
            archive = np.load(snapshot_path, allow_pickle=False)
        except (OSError, ValueError) as error:
            raise ValueError(
                f"could not read RNL snapshot archive: {snapshot_path}"
            ) from error
        with archive:
            if "coordinate_system" in archive.files:
                coordinate_system = str(
                    np.asarray(archive["coordinate_system"]).item()
                )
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


def _selector_index(
    nus: np.ndarray,
    amplitude_factors: np.ndarray,
    nu: float,
    amplitude_factor: float,
) -> int:
    if nus.ndim != 1 or amplitude_factors.shape != nus.shape:
        raise ValueError("peak_streak_snapshots.npz selectors have invalid shapes")
    matches = np.flatnonzero(
        np.isclose(nus, nu, rtol=1e-13, atol=0.0)
        & np.isclose(
            amplitude_factors, amplitude_factor, rtol=1e-13, atol=0.0
        )
    )
    if matches.size != 1:
        raise ValueError(
            "peak_streak_snapshots.npz must contain exactly one matching snapshot"
        )
    return int(matches[0])


def _stored_mean(
    path: Path,
    discretization: HermiteFourierDiscretization,
    nu: float,
    amplitude_factor: float,
    expected_time: float,
    seed_artifact_sha256: str,
    source_tree_sha256: str,
    config_digest: str,
    source_oblique_seed_sha256: str | None,
    coordinate_system: str,
) -> ComplexArray:
    required = {
        "means",
        "streaks",
        "roll_ys",
        "roll_zs",
        "nus",
        "amplitude_factors",
        "times",
        "z_mode_numbers",
        "hermite_modes",
        "fourier_modes",
        "scale",
        "peak_selection",
        "seed_artifact_sha256",
        "source_oblique_seed_sha256",
        "source_tree_sha256",
        "config_digest",
    }
    try:
        archive = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise ValueError(f"could not read RNL snapshot archive: {path}") from error
    with archive:
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(
                "RNL snapshot archive is missing fields: "
                + ", ".join(sorted(missing))
            )
        means = np.asarray(archive["means"], dtype=complex)
        streaks = np.asarray(archive["streaks"], dtype=complex)
        roll_ys = np.asarray(archive["roll_ys"], dtype=complex)
        roll_zs = np.asarray(archive["roll_zs"], dtype=complex)
        nus = np.asarray(archive["nus"], dtype=float)
        amplitudes = np.asarray(archive["amplitude_factors"], dtype=float)
        times = np.asarray(archive["times"], dtype=float)
        mode_numbers = np.asarray(archive["z_mode_numbers"], dtype=int)
        stored_hermite_modes = int(np.asarray(archive["hermite_modes"]).item())
        stored_fourier_modes = int(np.asarray(archive["fourier_modes"]).item())
        stored_scale = float(np.asarray(archive["scale"]).item())
        peak_selection = str(np.asarray(archive["peak_selection"]).item())
        stored_seed_sha256 = str(
            np.asarray(archive["seed_artifact_sha256"]).item()
        )
        stored_source_tree_sha256 = str(
            np.asarray(archive["source_tree_sha256"]).item()
        )
        stored_source_oblique_seed_sha256 = str(
            np.asarray(archive["source_oblique_seed_sha256"]).item()
        )
        stored_config_digest = str(np.asarray(archive["config_digest"]).item())
        stored_coordinate_system = (
            str(np.asarray(archive["coordinate_system"]).item())
            if "coordinate_system" in archive.files
            else None
        )
    index = _selector_index(nus, amplitudes, nu, amplitude_factor)
    expected_shape = (
        nus.size,
        discretization.mode_count,
        3,
        discretization.hermite_modes,
    )
    if means.shape != expected_shape or times.shape != nus.shape:
        raise ValueError("peak_streak_snapshots.npz coefficient shapes are invalid")
    component_shape = (
        nus.size,
        discretization.hermite_modes,
        discretization.mode_count,
    )
    if (
        streaks.shape != component_shape
        or roll_ys.shape != component_shape
        or roll_zs.shape != component_shape
    ):
        raise ValueError("peak_streak_snapshots.npz component shapes are invalid")
    if not (
        np.array_equal(streaks[index], means[index, :, 0, :].T)
        and np.array_equal(roll_ys[index], means[index, :, 1, :].T)
        and np.array_equal(roll_zs[index], means[index, :, 2, :].T)
    ):
        raise ValueError("stored streak/roll components do not match native mean")
    if not np.array_equal(mode_numbers, discretization.z_mode_numbers):
        raise ValueError("stored snapshot spanwise modes do not match config")
    if (
        stored_hermite_modes != discretization.hermite_modes
        or stored_fourier_modes != discretization.fourier_modes
        or not np.isclose(
            stored_scale, discretization.scale, rtol=0.0, atol=1e-14
        )
    ):
        raise ValueError(
            "stored snapshot truncation or Hermite scale mismatches config"
        )
    if peak_selection != "maximum_over_configured_time_samples":
        raise ValueError("stored snapshot has unsupported peak selection")
    if stored_seed_sha256 != seed_artifact_sha256:
        raise ValueError("stored snapshot seed artifact SHA-256 does not match")
    if stored_source_tree_sha256 != source_tree_sha256:
        raise ValueError("stored snapshot source-tree SHA-256 does not match metadata")
    expected_source_sha256 = (
        "generated"
        if source_oblique_seed_sha256 is None
        else source_oblique_seed_sha256
    )
    if stored_source_oblique_seed_sha256 != expected_source_sha256:
        raise ValueError("stored snapshot oblique-seed SHA-256 does not match config")
    if stored_config_digest != config_digest:
        raise ValueError("stored snapshot config digest does not match metadata")
    if (
        stored_coordinate_system is not None
        and stored_coordinate_system != coordinate_system
    ):
        raise ValueError("stored snapshot coordinate system does not match config")
    if not np.isclose(times[index], expected_time, rtol=1e-13, atol=1e-14):
        raise ValueError("stored snapshot time does not match runs.json")
    return np.asarray(means[index], dtype=complex)


def _replayed_mean(
    directory: Path,
    config: dict[str, Any],
    discretization: HermiteFourierDiscretization,
    nu: float,
    amplitude_factor: float,
    peak_time: float,
    coordinate_system: str,
) -> ComplexArray:
    streamwise_mode = int(config["streamwise_mode"])
    alpha = 2.0 * np.pi * streamwise_mode
    scout_final_time = float(config["final_time_factor"]) * (
        float(nu) * alpha**2
    ) ** (-1.0 / 3.0)
    if not 0.0 <= peak_time <= scout_final_time:
        raise ValueError("reported peak_streak_time lies outside scout interval")
    if peak_time == 0.0:
        return np.zeros(
            (discretization.mode_count, 3, discretization.hermite_modes),
            dtype=complex,
        )
    parameters = RNLParameters(
        float(nu),
        streamwise_mode,
        peak_time,
        float(config.get("ode_relative_tolerance", 1e-9)),
        float(config.get("ode_absolute_tolerance", 1e-11)),
    )
    model_type = (
        ShearedSingleStreamwiseModeRNL
        if coordinate_system == "sheared"
        else SingleStreamwiseModeRNL
    )
    model = model_type(parameters, discretization)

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
                "RNL seed archive is missing fields: "
                + ", ".join(sorted(missing))
            )
        unit_wave = np.asarray(archive["unit_wave"], dtype=complex)
        mode_numbers = np.asarray(archive["z_mode_numbers"], dtype=int)
        stored_alpha = float(np.asarray(archive["streamwise_wavenumber"]).item())
    if unit_wave.shape != model.tensor_shape or not np.all(np.isfinite(unit_wave)):
        raise ValueError("stored unit_wave has invalid shape or values")
    if not np.array_equal(mode_numbers, discretization.z_mode_numbers):
        raise ValueError("stored seed spanwise modes do not match config")
    if not np.isclose(stored_alpha, model.alpha, rtol=0.0, atol=1e-13):
        raise ValueError("stored seed streamwise wavenumber does not match config")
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
    state = trajectory.evaluate(peak_time)
    return np.asarray(state.mean, dtype=complex)


def load_rnl_peak_streak_snapshot(
    run_directory: Path | str,
    *,
    nu: float,
    amplitude_factor: float,
) -> RNLPeakStreakSnapshot:
    """Load one run's sampled peak-streak mean in native Galerkin coordinates.

    New scout artifacts contain ``peak_streak_snapshots.npz`` and are loaded
    directly.  Older artifacts are replayed from their content-addressed unit
    wave and integration config, then checked against the reported peak norm.
    """
    directory = Path(run_directory).resolve()
    config = _json(directory / "config.json")
    if not isinstance(config, dict):
        raise ValueError("RNL artifact config.json must contain a mapping")
    metadata = _json(directory / "metadata.json")
    if not isinstance(metadata, dict):
        raise ValueError("RNL artifact metadata.json must contain a mapping")
    source_tree_sha256 = str(metadata.get("source_tree_sha256", ""))
    source_git_commit = str(metadata.get("git_commit", ""))
    metadata_config_digest = str(metadata.get("config_digest", ""))
    computed_config_digest = compute_config_digest(config)
    if computed_config_digest != metadata_config_digest:
        raise ValueError(
            "config digest mismatch between config.json and metadata.json"
        )
    if directory.name != computed_config_digest:
        raise ValueError(
            "config digest mismatch between config.json and run directory"
        )
    if len(source_tree_sha256) != 64:
        raise ValueError("RNL artifact metadata is missing source provenance")
    selected = _selected_run(
        _json(directory / "runs.json"), float(nu), float(amplitude_factor)
    )
    discretization = _discretization(config)
    seed_path = directory / "seed.npz"
    try:
        seed_artifact_sha256 = hashlib.sha256(seed_path.read_bytes()).hexdigest()
    except OSError as error:
        raise ValueError(f"could not hash RNL seed archive: {seed_path}") from error
    configured_source_sha = config.get("seed_file_sha256")
    source_oblique_seed_sha256 = (
        None if configured_source_sha is None else str(configured_source_sha)
    )
    peak_time = float(selected["peak_streak_time"])
    reported = float(selected["peak_streak_l2"])
    snapshot_path = directory / "peak_streak_snapshots.npz"
    coordinate_system, coordinate_system_source = _coordinate_system(
        config, snapshot_path
    )
    if snapshot_path.is_file():
        mean = _stored_mean(
            snapshot_path,
            discretization,
            float(nu),
            float(amplitude_factor),
            peak_time,
            seed_artifact_sha256,
            source_tree_sha256,
            computed_config_digest,
            source_oblique_seed_sha256,
            coordinate_system,
        )
        source: Literal["stored", "replayed"] = "stored"
    else:
        mean = _replayed_mean(
            directory,
            config,
            discretization,
            float(nu),
            float(amplitude_factor),
            peak_time,
            coordinate_system,
        )
        source = "replayed"
    reconstructed = float(np.linalg.norm(mean[:, 0, :]))
    relative_error = abs(reconstructed - reported) / max(abs(reported), 1e-300)
    if not np.isfinite(relative_error) or relative_error > 1e-6:
        raise ValueError(
            "loaded peak snapshot does not reproduce reported peak_streak_l2: "
            f"relative error {relative_error:.3e}"
        )
    return RNLPeakStreakSnapshot(
        run_directory=directory,
        discretization=discretization,
        nu=float(nu),
        amplitude_factor=float(amplitude_factor),
        time=peak_time,
        mean=mean,
        streamwise_mode=int(config["streamwise_mode"]),
        coordinate_system=coordinate_system,
        coordinate_system_source=coordinate_system_source,
        reported_peak_streak_l2=reported,
        reconstructed_peak_streak_l2=reconstructed,
        source=source,
        seed_artifact_sha256=seed_artifact_sha256,
        source_oblique_seed_sha256=source_oblique_seed_sha256,
        source_tree_sha256=source_tree_sha256,
        source_git_commit=source_git_commit,
        config_digest=computed_config_digest,
    )


__all__ = [
    "RNLPeakStreakSnapshot",
    "RNLSelectedSnapshot",
    "load_rnl_peak_streak_snapshot",
    "load_rnl_selected_snapshots",
]
