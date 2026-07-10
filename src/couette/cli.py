"""Command-line interface for reproducible Couette benchmarks."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from couette.experiments.enhanced_dissipation import run_enhanced_dissipation
from couette.experiments.lift_up import run_lift_up
from couette.io import load_yaml


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="couette")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("lift-up", "enhanced-dissipation"):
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
        else:
            for config_path, runner in (
                (Path("configs/lift_up.yaml"), run_lift_up),
                (
                    Path("configs/enhanced_dissipation.yaml"),
                    run_enhanced_dissipation,
                ),
            ):
                print(runner(load_yaml(config_path), repository_root))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
