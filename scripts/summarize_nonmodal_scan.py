#!/usr/bin/env python3
"""Aggregate viscosity trends from a nonmodal parameter scan manifest."""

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
    r_squared = 1.0 if total <= 1e-30 else max(0.0, 1.0 - residual / total)
    return -float(slope), r_squared


def _strict_numerics(summary: dict[str, Any], validation: dict[str, Any]) -> bool:
    if "h2_to_l2_log_gain_drift" not in validation:
        return False
    maximum_residual = max(
        float(validation["transient_peak_adjoint_residual"]),
        float(validation["transient_peak_primal_residual"]),
    )
    return bool(
        float(validation["profile_refinement_relative_difference"]) <= 0.03
        and float(summary["profile_tail_fraction"]) <= 0.02
        and float(summary["profile_divergence_defect"]) <= 1e-10
        and float(summary["profile_real_symmetry_defect"]) <= 1e-10
        and float(validation["transient_log_gain_drift"]) <= 0.10
        and float(validation["maximum_transient_scale_log_drift"]) <= 0.10
        and float(validation["transfer_efficiency"]) >= 0.80
        and float(validation["transient_final_direction_overlap"]) >= 0.80
        and float(validation["minimum_transient_scale_transfer_efficiency"])
        >= 0.80
        and float(validation["generator_lift_defect"]) <= 0.25
        and maximum_residual <= 1e-10
        and bool(validation["within_frozen_slow_window"])
        and not bool(validation["transient_peak_on_time_boundary"])
        and float(validation["h2_to_l2_log_gain_drift"]) <= 0.10
        and float(validation["maximum_h2_to_l2_scale_log_drift"]) <= 0.10
        and float(validation["h2_to_l2_transfer_efficiency"]) >= 0.80
        and float(validation["minimum_h2_to_l2_scale_transfer_efficiency"])
        >= 0.80
        and float(validation["h2_peak_primal_residual"]) <= 1e-10
        and float(validation["h2_peak_adjoint_residual"]) <= 1e-10
    )


def _entry(record: dict[str, Any]) -> dict[str, Any]:
    summary = record["summary"]["entries"][0]
    validation = record["validation"]["entries"][0]
    return {
        "config": record["config"],
        "strict_numerics": _strict_numerics(summary, validation),
        "summary": summary,
        "validation": validation,
    }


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
        item = _entry(record)
        config = item["config"]
        key = (
            float(config["amplitude"]),
            float(config["slow_time"]),
            int(config["streamwise_mode"]),
        )
        groups[key].append(item)

    rankings: list[dict[str, Any]] = []
    for (amplitude, slow_time, streamwise_mode), items in groups.items():
        items.sort(key=lambda item: float(item["config"]["nu"]), reverse=True)
        nus = np.asarray([item["config"]["nu"] for item in items], dtype=float)
        gains = np.asarray(
            [item["summary"]["peak_transient_amplitude_gain"] for item in items],
            dtype=float,
        )
        has_h2 = all(
            "peak_h2_to_l2_gain" in item["summary"] for item in items
        )
        h2_gains = (
            np.asarray(
                [item["summary"]["peak_h2_to_l2_gain"] for item in items],
                dtype=float,
            )
            if has_h2
            else np.full_like(gains, np.nan)
        )
        beta_gain, r_squared = (
            _trend(nus, gains) if len(items) >= 3 else (float("nan"), float("nan"))
        )
        beta_h2_gain, h2_r_squared = (
            _trend(nus, h2_gains)
            if has_h2 and len(items) >= 3
            else (float("nan"), float("nan"))
        )
        monotone_as_nu_decreases = bool(np.all(np.diff(gains) >= -1e-12))
        smallest_nu = items[-1]
        smallest_summary = smallest_nu["summary"]
        strict_all = all(item["strict_numerics"] for item in items)
        screened_all = all(
            item["validation"]["transient_status"]
            == "screened_discrete_transient_candidate"
            for item in items
        )
        h2_screened_all = has_h2 and all(
            item["validation"]["h2_to_l2_status"]
            == "screened_discrete_h2_to_l2_candidate"
            for item in items
        )
        spectral_abscissae = np.asarray(
            [item["summary"]["spectral_abscissa"] for item in items], dtype=float
        )
        refined_spectral_abscissae = np.asarray(
            [
                item["summary"].get(
                    "refined_spectral_abscissa",
                    item["summary"]["spectral_abscissa"],
                )
                for item in items
            ],
            dtype=float,
        )
        positive_spectrum_any = bool(
            np.any(spectral_abscissae > 0.0)
            or np.any(refined_spectral_abscissae > 0.0)
        )
        time_boundary_any = any(
            item["validation"]["transient_peak_on_time_boundary"] for item in items
        )
        if positive_spectrum_any:
            classification = "raw_spectral_instability_branch"
        elif (
            strict_all
            and screened_all
            and monotone_as_nu_decreases
            and beta_gain >= 0.8
            and r_squared >= 0.95
        ):
            classification = "strong_asymptotic_screen"
        elif (
            screened_all
            and monotone_as_nu_decreases
            and beta_gain >= 0.3
            and r_squared >= 0.9
        ):
            classification = "screened_transient_scaling_signal"
        elif monotone_as_nu_decreases and beta_gain >= 0.3 and r_squared >= 0.9:
            classification = "raw_transient_scaling_signal"
        else:
            classification = "finite_dimensional_mechanism_only"
        net_proxy = smallest_summary["net_amplitude_proxy"]
        rankings.append(
            {
                "amplitude": amplitude,
                "beta_gain": beta_gain,
                "beta_h2_to_l2_gain": beta_h2_gain,
                "classification": classification,
                "gain_monotone_as_nu_decreases": monotone_as_nu_decreases,
                "gain_r_squared": r_squared,
                "h2_to_l2_gain_r_squared": h2_r_squared,
                "h2_to_l2_peak_gains": h2_gains.tolist(),
                "h2_to_l2_screened_status_all_nus": h2_screened_all,
                "initial_roll_h2": smallest_summary["initial_roll_h2"],
                "maximum_generator_lift_defect": max(
                    item["validation"]["generator_lift_defect"] for item in items
                ),
                "maximum_profile_refinement_difference": max(
                    item["validation"]["profile_refinement_relative_difference"]
                    for item in items
                ),
                "maximum_spectral_abscissa": float(
                    max(np.max(spectral_abscissae), np.max(refined_spectral_abscissae))
                ),
                "minimum_transfer_efficiency": min(
                    item["validation"]["transfer_efficiency"] for item in items
                ),
                "nus": nus.tolist(),
                "peak_gains": gains.tolist(),
                "positive_spectrum_any_nu": positive_spectrum_any,
                "screened_status_all_nus": screened_all,
                "slow_time": slow_time,
                "smallest_nu": float(nus[-1]),
                "smallest_nu_h2_to_l2_gain": (
                    None if not has_h2 else float(h2_gains[-1])
                ),
                "smallest_nu_times_h2_to_l2_gain": (
                    None
                    if not has_h2
                    else float(nus[-1] * h2_gains[-1])
                ),
                "smallest_nu_gain": float(gains[-1]),
                "smallest_nu_net_amplitude_proxy": net_proxy,
                "smallest_nu_streak_control_ratio": smallest_summary[
                    "streak_to_control_transient_gain_ratio"
                ],
                "streamwise_mode": streamwise_mode,
                "strict_numerics_all_nus": strict_all,
                "time_boundary_any_nu": time_boundary_any,
            }
        )
    class_order = {
        "strong_asymptotic_screen": 0,
        "screened_transient_scaling_signal": 1,
        "raw_transient_scaling_signal": 2,
        "raw_spectral_instability_branch": 3,
        "finite_dimensional_mechanism_only": 4,
    }
    rankings.sort(
        key=lambda item: (
            class_order[item["classification"]],
            -item["beta_gain"] if np.isfinite(item["beta_gain"]) else np.inf,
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
                    "Rankings screen finite-dimensional frozen propagation only; "
                    "they do not validate H2-to-L2 matching or dynamic regrowth."
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    csv_path = output.with_suffix(".csv")
    fieldnames = (
        "classification",
        "amplitude",
        "slow_time",
        "streamwise_mode",
        "beta_gain",
        "gain_r_squared",
        "beta_h2_to_l2_gain",
        "h2_to_l2_gain_r_squared",
        "gain_monotone_as_nu_decreases",
        "smallest_nu",
        "smallest_nu_gain",
        "smallest_nu_h2_to_l2_gain",
        "smallest_nu_times_h2_to_l2_gain",
        "smallest_nu_net_amplitude_proxy",
        "smallest_nu_streak_control_ratio",
        "strict_numerics_all_nus",
        "screened_status_all_nus",
        "h2_to_l2_screened_status_all_nus",
        "positive_spectrum_any_nu",
        "time_boundary_any_nu",
        "maximum_spectral_abscissa",
        "maximum_generator_lift_defect",
        "maximum_profile_refinement_difference",
        "minimum_transfer_efficiency",
        "initial_roll_h2",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: item[key] for key in fieldnames} for item in rankings)
    print(output.resolve())
    print(csv_path.resolve())
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
