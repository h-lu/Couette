"""Command-line interface for reproducible Couette benchmarks."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from couette.experiments.enhanced_dissipation import run_enhanced_dissipation
from couette.experiments.frozen_streak import run_frozen_streak
from couette.experiments.lift_up import run_lift_up
from couette.experiments.nonmodal_streak import run_nonmodal_streak
from couette.experiments.rnl_finite_time_optimization import (
    run_rnl_finite_time_optimization,
)
from couette.experiments.rnl_frozen_analysis import run_rnl_frozen_analysis
from couette.experiments.rnl_scout import run_rnl_scout
from couette.experiments.rnl_seed_optimization import (
    run_rnl_seed_optimization,
)
from couette.experiments.rnl_selected_snapshot_export import (
    run_rnl_selected_snapshot_export,
)
from couette.experiments.time_ordered_streak import run_time_ordered_streak
from couette.io import load_yaml


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="couette")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in (
        "lift-up",
        "enhanced-dissipation",
        "frozen-streak",
        "nonmodal-streak",
        "rnl-finite-time-optimize",
        "rnl-frozen-analyze",
        "rnl-seed-optimize",
        "rnl-scout",
        "rnl-selected-export",
        "time-ordered-streak",
    ):
        command = subparsers.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
    reproduce = subparsers.add_parser("reproduce")
    reproduce.add_argument("--all", action="store_true", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a configured experiment and return a process exit status."""
    arguments = _parser().parse_args(argv)
    repository_root = Path.cwd()
    try:
        if arguments.command == "lift-up":
            result = run_lift_up(load_yaml(arguments.config), repository_root)
            print(result)
        elif arguments.command == "enhanced-dissipation":
            result = run_enhanced_dissipation(
                load_yaml(arguments.config), repository_root
            )
            print(result)
        elif arguments.command == "frozen-streak":
            result = run_frozen_streak(load_yaml(arguments.config), repository_root)
            print(result)
        elif arguments.command == "nonmodal-streak":
            result = run_nonmodal_streak(load_yaml(arguments.config), repository_root)
            print(result)
        elif arguments.command == "time-ordered-streak":
            result = run_time_ordered_streak(
                load_yaml(arguments.config), repository_root
            )
            print(result)
        elif arguments.command == "rnl-scout":
            result = run_rnl_scout(load_yaml(arguments.config), repository_root)
            print(result)
        elif arguments.command == "rnl-selected-export":
            result = run_rnl_selected_snapshot_export(
                load_yaml(arguments.config), repository_root
            )
            print(result)
        elif arguments.command == "rnl-finite-time-optimize":
            result = run_rnl_finite_time_optimization(
                load_yaml(arguments.config), repository_root
            )
            print(result)
        elif arguments.command == "rnl-frozen-analyze":
            result = run_rnl_frozen_analysis(
                load_yaml(arguments.config), repository_root
            )
            print(result)
        elif arguments.command == "rnl-seed-optimize":
            result = run_rnl_seed_optimization(
                load_yaml(arguments.config), repository_root
            )
            print(result)
        else:
            for config_path, runner in (
                (Path("configs/lift_up.yaml"), run_lift_up),
                (
                    Path("configs/enhanced_dissipation.yaml"),
                    run_enhanced_dissipation,
                ),
                (Path("configs/frozen_streak.yaml"), run_frozen_streak),
                (Path("configs/nonmodal_streak.yaml"), run_nonmodal_streak),
                (
                    Path("configs/time_ordered_streak.yaml"),
                    run_time_ordered_streak,
                ),
                (Path("configs/rnl_scout.yaml"), run_rnl_scout),
            ):
                print(runner(load_yaml(config_path), repository_root))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
