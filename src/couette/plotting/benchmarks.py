"""Figures for the two analytic Couette benchmarks."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def _save_figure(figure: plt.Figure, directory: Path, stem: str) -> None:
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(directory / f"{stem}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_lift_up(
    runs: Sequence[Mapping[str, Any]],
    nus: np.ndarray,
    peak_times: np.ndarray,
    peak_streaks: np.ndarray,
    directory: Path,
) -> None:
    """Plot roll/streak histories and their viscosity scaling."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for run in runs:
        axes[0].plot(run["scaled_time"], run["streak"], label=f"ν={run['nu']:g}")
    axes[0].set_xlabel(r"scaled time $\nu\lambda t$")
    axes[0].set_ylabel("streak amplitude")
    axes[0].set_title("Lift-up histories")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].loglog(nus, peak_times, "o-", label=r"$t_{\max}$")
    axes[1].loglog(nus, peak_streaks, "s-", label=r"$S_{\max}$")
    reference = peak_times[-1] * (nus / nus[-1]) ** -1
    axes[1].loglog(nus, reference, "--", color="0.35", label=r"$\nu^{-1}$")
    axes[1].set_xlabel(r"viscosity $\nu$")
    axes[1].set_ylabel("peak diagnostic")
    axes[1].set_title("Lift-up scaling")
    axes[1].legend(fontsize=8)
    axes[1].grid(which="both", alpha=0.25)
    _save_figure(figure, directory, "lift_up")


def plot_enhanced_dissipation(
    runs: Sequence[Mapping[str, Any]],
    nus: np.ndarray,
    dissipation_times: np.ndarray,
    directory: Path,
) -> None:
    """Plot shearing-wave decay and enhanced-dissipation scaling."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for run in runs:
        axes[0].plot(
            run["scaled_time"],
            run["log_decay"],
            label=f"ν={run['nu']:g}",
        )
    axes[0].set_xlabel(r"scaled time $t/t_{\rm ED}$")
    axes[0].set_ylabel("log decay")
    axes[0].set_title("Shearing-wave decay")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].loglog(nus, dissipation_times, "o-", label=r"$t_{\rm ED}$")
    reference = dissipation_times[-1] * (nus / nus[-1]) ** (-1.0 / 3.0)
    axes[1].loglog(
        nus, reference, "--", color="0.35", label=r"$\nu^{-1/3}$"
    )
    axes[1].set_xlabel(r"viscosity $\nu$")
    axes[1].set_ylabel("dissipation time")
    axes[1].set_title("Enhanced-dissipation scaling")
    axes[1].legend(fontsize=8)
    axes[1].grid(which="both", alpha=0.25)
    _save_figure(figure, directory, "enhanced_dissipation")
