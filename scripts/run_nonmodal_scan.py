#!/usr/bin/env python3
"""Run independent nonmodal-streak configurations in parallel."""

import argparse
import hashlib
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    # The outer process pool supplies parallelism.  Force dense kernels to one
    # thread so that an inherited BLAS setting cannot oversubscribe the host.
    os.environ[variable] = "1"

from couette.experiments.nonmodal_streak import run_nonmodal_streak  # noqa: E402
from couette.io import load_yaml  # noqa: E402


def _numbers(raw: str, conversion: type[float] | type[int]) -> list[float | int]:
    values = [conversion(item) for item in raw.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("parameter list must be nonempty")
    return values


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_one(config: dict[str, Any], repository_root: str) -> dict[str, Any]:
    try:
        directory = run_nonmodal_streak(config, Path(repository_root))
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        validation = json.loads(
            (directory / "validation.json").read_text(encoding="utf-8")
        )
        metadata = json.loads(
            (directory / "metadata.json").read_text(encoding="utf-8")
        )
        artifacts = {
            path.name: _sha256(path)
            for path in sorted(directory.iterdir())
            if path.is_file()
        }
        completion = {
            "artifacts_sha256": artifacts,
            "completed_utc": datetime.now(UTC).isoformat(),
        }
        (directory / "completed.json").write_text(
            json.dumps(completion, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return {
            "artifacts_sha256": artifacts,
            "config": {
                "amplitude": config["amplitude"],
                "nu": config["nus"][0],
                "slow_time": config["slow_time"],
                "streamwise_mode": config["streamwise_mode"],
            },
            "result_digest": directory.name,
            "status": "ok",
            "summary": summary,
            "validation": validation,
            "worker_provenance": {
                key: metadata[key]
                for key in (
                    "git_commit",
                    "git_worktree_dirty",
                    "packages",
                    "platform",
                    "python",
                    "source_tree_sha256",
                )
            },
        }
    except Exception as error:  # noqa: BLE001 - batch manifest must retain failures
        return {
            "config": {
                "amplitude": config.get("amplitude"),
                "nu": config.get("nus", [None])[0],
                "slow_time": config.get("slow_time"),
                "streamwise_mode": config.get("streamwise_mode"),
            },
            "error": f"{type(error).__name__}: {error}",
            "status": "failed",
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--amplitudes", default="20,40,60")
    parser.add_argument("--slow-times", default="0.015,0.025,0.04")
    parser.add_argument("--nus", default="0.02,0.01,0.005")
    parser.add_argument("--streamwise-modes", default="1")
    parser.add_argument("--snapshot-sha256")
    arguments = parser.parse_args()
    if arguments.workers < 1:
        parser.error("workers must be positive")

    base_config = load_yaml(arguments.base_config)
    amplitudes = sorted(set(_numbers(arguments.amplitudes, float)))
    slow_times = sorted(set(_numbers(arguments.slow_times, float)))
    nus = sorted(set(_numbers(arguments.nus, float)))
    streamwise_modes = sorted(set(_numbers(arguments.streamwise_modes, int)))
    repository_root = Path.cwd().resolve()
    output_root = arguments.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    configs: list[dict[str, Any]] = []
    for amplitude, slow_time, nu, streamwise_mode in product(
        amplitudes, slow_times, nus, streamwise_modes
    ):
        config = dict(base_config)
        config.update(
            {
                "amplitude": amplitude,
                "nus": [nu],
                "output_root": str(output_root),
                "slow_time": slow_time,
                "streamwise_mode": streamwise_mode,
            }
        )
        configs.append(config)

    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=arguments.workers) as executor:
        futures = {
            executor.submit(_run_one, config, str(repository_root)): config
            for config in configs
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            records.append(record)
            print(
                f"[{completed}/{len(futures)}] {record['status']} {record['config']}",
                flush=True,
            )

    records.sort(
        key=lambda item: (
            item["config"]["amplitude"],
            item["config"]["slow_time"],
            item["config"]["nu"],
            item["config"]["streamwise_mode"],
        )
    )
    successful = next(
        (record for record in records if record["status"] == "ok"), None
    )
    worker_provenance = (
        None if successful is None else successful["worker_provenance"]
    )
    for record in records:
        record.pop("worker_provenance", None)
    manifest = {
        "base_config": base_config,
        "created_utc": datetime.now(UTC).isoformat(),
        "failed": sum(record["status"] != "ok" for record in records),
        "host": platform.node(),
        "parameter_grid": {
            "amplitudes": amplitudes,
            "nus": nus,
            "slow_times": slow_times,
            "streamwise_modes": streamwise_modes,
        },
        "python": sys.version,
        "records": records,
        "snapshot_sha256": arguments.snapshot_sha256,
        "source_config": str(arguments.base_config),
        "source_config_sha256": _sha256(arguments.base_config),
        "succeeded": sum(record["status"] == "ok" for record in records),
        "worker_blas_threads": 1,
        "worker_provenance": worker_provenance,
        "workers": arguments.workers,
    }
    (output_root / "scan_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 1 if manifest["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
