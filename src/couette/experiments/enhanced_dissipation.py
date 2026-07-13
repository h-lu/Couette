"""Reproducible viscosity scan for Couette enhanced dissipation."""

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
from couette.models.enhanced_dissipation import (
    ShearingWaveModel,
    ShearingWaveParameters,
)
from couette.numerics.quadrature import integrated_wavenumber_quad
from couette.plotting.benchmarks import plot_enhanced_dissipation


def _positive_nus(config: dict[str, Any]) -> np.ndarray:
    raw = config.get("nus")
    if not isinstance(raw, list) or len(raw) < 2:
        raise ValueError("nus must contain at least two nu values")
    nus = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(nus)) or np.any(nus <= 0):
        raise ValueError("all nu values must be finite and positive")
    return nus


def run_enhanced_dissipation(
    config: dict[str, Any], repository_root: Path
) -> Path:
    """Run the shearing-wave enhanced-dissipation experiment."""
    nus = _positive_nus(config)
    k = float(config["k"])
    eta = float(config["eta"])
    ell = float(config["ell"])
    threshold = float(config["threshold"])
    time_points = int(config["time_points"])
    time_max_factor = float(config.get("time_max_factor", 3.0))
    if k == 0:
        raise ValueError("k must be nonzero")
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie strictly between zero and one")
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
        "enhanced_dissipation",
        run_config,
        source_tree_sha256=str(metadata["source_tree_sha256"]),
    )

    series_rows: list[dict[str, float]] = []
    scaling_rows: list[dict[str, float]] = []
    runs: list[dict[str, Any]] = []
    for nu in nus:
        parameters = ShearingWaveParameters(float(nu), k, eta, ell)
        model = ShearingWaveModel(parameters)
        dissipation_time = model.dissipation_time(threshold)
        times = np.linspace(0.0, time_max_factor * dissipation_time, time_points)
        log_decay = model.log_decay(times)
        decay = model.decay(times)
        runs.append(
            {
                "nu": float(nu),
                "scaled_time": times / dissipation_time,
                "log_decay": log_decay,
            }
        )
        series_rows.extend(
            {
                "nu": float(nu),
                "time": float(time),
                "scaled_time": float(time / dissipation_time),
                "log_decay": float(log_value),
                "decay": float(decay_value),
            }
            for time, log_value, decay_value in zip(
                times, log_decay, decay, strict=True
            )
        )
        closed_form = float(
            model.integrated_wavenumber(np.array([dissipation_time]))[0]
        )
        quadrature = integrated_wavenumber_quad(parameters, dissipation_time)
        relative_error = abs(closed_form - quadrature) / max(abs(closed_form), 1e-300)
        scaling_rows.append(
            {
                "nu": float(nu),
                "dissipation_time": dissipation_time,
                "quadrature_relative_error": relative_error,
            }
        )

    dissipation_times = np.array(
        [row["dissipation_time"] for row in scaling_rows]
    )
    time_fit = fit_power_law(nus, dissipation_times)
    write_csv(
        directory / "series.csv",
        series_rows,
        ("nu", "time", "scaled_time", "log_decay", "decay"),
    )
    write_csv(
        directory / "scaling.csv",
        scaling_rows,
        ("nu", "dissipation_time", "quadrature_relative_error"),
    )
    write_json(
        directory / "summary.json",
        {
            "dissipation_time_scaling": asdict(time_fit),
            "evidence_level": "numerical benchmark of an exact formula",
            "maximum_quadrature_relative_error": max(
                row["quadrature_relative_error"] for row in scaling_rows
            ),
        },
    )
    write_json(directory / "metadata.json", metadata)
    plot_enhanced_dissipation(runs, nus, dissipation_times, directory)
    return directory.resolve()
