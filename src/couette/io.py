"""Configuration and provenance helpers for reproducible experiments."""

import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping from ``path``."""
    with path.open(encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    if not isinstance(loaded, dict):
        raise ValueError(f"configuration {path} must contain a YAML mapping")
    return loaded


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def config_digest(config: Mapping[str, Any]) -> str:
    """Return a short SHA-256 digest of a canonical configuration."""
    payload = _canonical_json(config)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def write_json(path: Path, value: Any) -> None:
    """Write deterministic, human-readable JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_csv(
    path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]
) -> None:
    """Write rows with a fixed, explicit CSV schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fieldnames, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def prepare_run_directory(
    output_root: Path,
    experiment: str,
    config: Mapping[str, Any],
    *,
    source_tree_sha256: str | None = None,
) -> Path:
    """Create a result directory without mixing distinct source trees."""
    if not experiment or any(character in experiment for character in "/\\"):
        raise ValueError("experiment must be a nonempty path-safe name")
    directory = output_root / experiment / config_digest(config)
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if _canonical_json(existing) != _canonical_json(config):
            raise RuntimeError(f"configuration digest collision at {directory}")
        if source_tree_sha256 is not None:
            metadata_path = directory / "metadata.json"
            if not metadata_path.exists():
                other_artifacts = [
                    path for path in directory.iterdir() if path != config_path
                ]
                if other_artifacts:
                    raise RuntimeError(
                        "existing result artifacts have no source provenance at "
                        f"{directory}; archive them or choose another output_root"
                    )
            else:
                existing_metadata = json.loads(
                    metadata_path.read_text(encoding="utf-8")
                )
                existing_source = existing_metadata.get("source_tree_sha256")
                if existing_source != source_tree_sha256:
                    raise RuntimeError(
                        "source tree differs from the existing result at "
                        f"{directory}; archive it or choose another output_root"
                    )
    else:
        write_json(config_path, dict(config))
    return directory


def _git_commit(repository_root: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


def _git_dirty(repository_root: Path) -> bool | None:
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(completed.stdout.strip())


def _source_tree_digest(repository_root: Path) -> str:
    source_root = repository_root / "src" / "couette"
    if not source_root.is_dir():
        return "unknown"
    digest = hashlib.sha256()
    for path in sorted(source_root.rglob("*.py")):
        digest.update(path.relative_to(repository_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_metadata(
    repository_root: Path,
    config: Mapping[str, Any],
    invocation: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build a provenance record for a completed experiment."""
    packages: dict[str, str] = {}
    for package in ("numpy", "scipy", "matplotlib", "pyyaml"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "unknown"
    return {
        "config_digest": config_digest(config),
        "git_commit": _git_commit(repository_root),
        "git_worktree_dirty": _git_dirty(repository_root),
        "invocation": list(invocation if invocation is not None else sys.argv),
        "packages": packages,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "source_tree_sha256": _source_tree_digest(repository_root),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
