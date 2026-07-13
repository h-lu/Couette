"""Reproducible viscosity scan for the exact lift-up model."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from couette.diagnostics.scaling import fit_power_law
from couette.io import (
    build_metadata,
    prepare_run_directory,
    write_csv,
    write_json,
)
from couette.models.lift_up import LiftUpModel, LiftUpParameters
from couette.plotting.benchmarks import plot_lift_up


def _positive_nus(config: dict[str, Any]) -> np.ndarray:
    raw = config.get("nus")
    if not isinstance(raw, list) or len(raw) < 2:
        raise ValueError("nus must contain at least two nu values")
    nus = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(nus)) or np.any(nus <= 0):
        raise ValueError("all nu values must be finite and positive")
    return nus


def run_lift_up(config: dict[str, Any], repository_root: Path) -> Path:
    """Run the default lift-up scaling experiment."""
    nus = _positive_nus(config)
    epsilon_factor = float(config["epsilon_factor"])
    eigenvalue = float(config["laplacian_eigenvalue"])
    time_points = int(config["time_points"])
    time_max_factor = float(config.get("time_max_factor", 3.0))
    if epsilon_factor <= 0:
        raise ValueError("epsilon_factor must be positive")
    if eigenvalue <= 0:
        raise ValueError("laplacian_eigenvalue must be positive")
    if time_points < 2:
        raise ValueError("time_points must be at least two")
    if time_max_factor <= 1:
        raise ValueError("time_max_factor must be greater than one")

    run_config = {key: value for key, value in config.items() if key != "output_root"}
    metadata = build_metadata(repository_root, run_config)
    output_root = Path(config.get("output_root", "results"))
    if not output_root.is_absolute():
        output_root = repository_root / output_root
    directory = prepare_run_directory(
        output_root,
        "lift_up",
        run_config,
        source_tree_sha256=str(metadata["source_tree_sha256"]),
    )

    series_rows: list[dict[str, float]] = []
    scaling_rows: list[dict[str, float]] = []
    runs: list[dict[str, Any]] = []
    for nu in nus:
        parameters = LiftUpParameters(
            nu=float(nu),
            laplacian_eigenvalue=eigenvalue,
            epsilon=epsilon_factor * float(nu),
        )
        model = LiftUpModel(parameters)
        times = np.linspace(0.0, time_max_factor * model.peak_time(), time_points)
        rolls = model.roll(times)
        streaks = model.streak(times)
        scaled_time = nu * eigenvalue * times
        runs.append(
            {
                "nu": float(nu),
                "scaled_time": scaled_time,
                "streak": streaks,
            }
        )
        series_rows.extend(
            {
                "nu": float(nu),
                "epsilon": parameters.epsilon,
                "time": float(time),
                "scaled_time": float(scaled),
                "roll": float(roll),
                "streak": float(streak),
            }
            for time, scaled, roll, streak in zip(
                times, scaled_time, rolls, streaks, strict=True
            )
        )
        scaling_rows.append(
            {
                "nu": float(nu),
                "peak_time": model.peak_time(),
                "peak_streak": model.peak_streak(),
            }
        )

    peak_times = np.array([row["peak_time"] for row in scaling_rows])
    peak_streaks = np.array([row["peak_streak"] for row in scaling_rows])
    time_fit = fit_power_law(nus, peak_times)
    streak_fit = fit_power_law(nus, peak_streaks)
    write_csv(
        directory / "series.csv",
        series_rows,
        ("nu", "epsilon", "time", "scaled_time", "roll", "streak"),
    )
    write_csv(
        directory / "scaling.csv",
        scaling_rows,
        ("nu", "peak_time", "peak_streak"),
    )
    write_json(
        directory / "summary.json",
        {
            "evidence_level": "numerical benchmark of an exact formula",
            "peak_streak_scaling": asdict(streak_fit),
            "peak_time_scaling": asdict(time_fit),
        },
    )
    write_json(directory / "metadata.json", metadata)
    plot_lift_up(runs, nus, peak_times, peak_streaks, directory)
    return directory.resolve()
