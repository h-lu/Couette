#!/usr/bin/env python3
"""Aggregate viscosity trends from full-orbit time-ordered scans."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _trend(nus: np.ndarray, gains: np.ndarray) -> tuple[float, float]:
    x = np.log(nus)
    y = np.log(gains)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    residual = float(np.sum((y - fitted) ** 2))
    total = float(np.sum((y - np.mean(y)) ** 2))
    return -float(slope), 1.0 if total <= 1e-30 else 1.0 - residual / total


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    manifest = json.loads(arguments.manifest.read_text(encoding="utf-8"))
    failed = [record for record in manifest["records"] if record["status"] != "ok"]
    groups: dict[tuple[float, float, int], list[dict[str, Any]]] = defaultdict(list)
    for record in manifest["records"]:
        if record["status"] != "ok":
            continue
        config = record["config"]
        key = (
            float(config["amplitude"]),
            float(config["slow_time_start"]),
            int(config["streamwise_mode"]),
        )
        groups[key].append(record)

    rankings: list[dict[str, Any]] = []
    for (amplitude, start, streamwise_mode), records in groups.items():
        records.sort(key=lambda item: float(item["config"]["nu"]), reverse=True)
        nus = np.asarray([record["config"]["nu"] for record in records], dtype=float)
        summaries = [record["summary"]["entries"][0] for record in records]
        validations = [record["validation"]["entries"][0] for record in records]
        gains = np.asarray(
            [summary["peak_h2_to_l2_gain"] for summary in summaries], dtype=float
        )
        nu_gains = nus * gains
        beta, r_squared = (
            _trend(nus, gains) if len(records) >= 3 else (float("nan"), float("nan"))
        )
        screened_all = all(
            validation["status"] == "screened_discrete_full_orbit_candidate"
            for validation in validations
        )
        gain_monotone = bool(np.all(np.diff(gains) >= -1e-12))
        matching_monotone = bool(np.all(np.diff(nu_gains) >= -1e-12))
        if (
            screened_all
            and gain_monotone
            and matching_monotone
            and beta >= 0.8
            and r_squared >= 0.95
        ):
            classification = "strong_h2_matching_screen"
        elif screened_all:
            classification = "screened_subcritical_full_orbit"
        else:
            classification = "raw_full_orbit_scaling_signal"
        rankings.append(
            {
                "amplitude": amplitude,
                "beta_h2_to_l2_gain": beta,
                "classification": classification,
                "gain_monotone_as_nu_decreases": gain_monotone,
                "gain_r_squared": r_squared,
                "initial_roll_h2": summaries[-1]["initial_roll_h2"],
                "maximum_full_vs_pure_log_gain_drift": max(
                    summary["full_vs_pure_log_gain_drift"] for summary in summaries
                ),
                "minimum_final_direction_overlap": min(
                    validation["final_direction_overlap"]
                    for validation in validations
                ),
                "minimum_transfer_efficiency": min(
                    validation["transfer_efficiency"] for validation in validations
                ),
                "nu_times_gains": nu_gains.tolist(),
                "nu_times_gain_nondecreasing_as_nu_decreases": matching_monotone,
                "nus": nus.tolist(),
                "peak_h2_to_l2_gains": gains.tolist(),
                "screened_status_all_nus": screened_all,
                "slow_time_start": start,
                "smallest_nu": float(nus[-1]),
                "smallest_nu_gain": float(gains[-1]),
                "smallest_nu_times_gain": float(nu_gains[-1]),
                "streamwise_mode": streamwise_mode,
            }
        )
    class_order = {
        "strong_h2_matching_screen": 0,
        "screened_subcritical_full_orbit": 1,
        "raw_full_orbit_scaling_signal": 2,
    }
    rankings.sort(
        key=lambda item: (
            class_order[item["classification"]],
            -item["beta_h2_to_l2_gain"]
            if np.isfinite(item["beta_h2_to_l2_gain"])
            else np.inf,
            -item["smallest_nu_gain"],
            item["amplitude"],
        )
    )
    output = arguments.output or arguments.manifest.with_name("scan_ranking.json")
    output.write_text(
        json.dumps(
            {
                "failed_records": len(failed),
                "ranking": rankings,
                "warning": (
                    "Rankings remain finite-dimensional linear full-orbit screens; "
                    "they do not validate nonlinear breakdown."
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    fields = (
        "classification",
        "amplitude",
        "slow_time_start",
        "streamwise_mode",
        "beta_h2_to_l2_gain",
        "gain_r_squared",
        "gain_monotone_as_nu_decreases",
        "nu_times_gain_nondecreasing_as_nu_decreases",
        "smallest_nu",
        "smallest_nu_gain",
        "smallest_nu_times_gain",
        "screened_status_all_nus",
        "minimum_transfer_efficiency",
        "minimum_final_direction_overlap",
        "maximum_full_vs_pure_log_gain_drift",
        "initial_roll_h2",
    )
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: item[field] for field in fields} for item in rankings)
    print(output.resolve())
    print(csv_path.resolve())
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
