import json
from pathlib import Path

import pytest

from couette.experiments.enhanced_dissipation import run_enhanced_dissipation
from couette.experiments.lift_up import run_lift_up
from couette.io import load_yaml


def test_default_lift_up_workflow_writes_expected_artifacts(tmp_path: Path) -> None:
    config = load_yaml(Path("configs/lift_up.yaml"))
    config["output_root"] = str(tmp_path)
    result = run_lift_up(config, Path.cwd())
    expected = {
        "config.json",
        "metadata.json",
        "series.csv",
        "scaling.csv",
        "summary.json",
        "lift_up.png",
        "lift_up.pdf",
    }
    assert expected <= {path.name for path in result.iterdir()}
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert summary["peak_time_scaling"]["exponent"] == pytest.approx(-1.0)
    assert abs(summary["peak_streak_scaling"]["exponent"]) < 1e-12


def test_default_dissipation_workflow_recovers_asymptotic_scaling(
    tmp_path: Path,
) -> None:
    config = load_yaml(Path("configs/enhanced_dissipation.yaml"))
    config["output_root"] = str(tmp_path)
    result = run_enhanced_dissipation(config, Path.cwd())
    expected = {
        "config.json",
        "metadata.json",
        "series.csv",
        "scaling.csv",
        "summary.json",
        "enhanced_dissipation.png",
        "enhanced_dissipation.pdf",
    }
    assert expected <= {path.name for path in result.iterdir()}
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert summary["dissipation_time_scaling"]["exponent"] == pytest.approx(
        -1.0 / 3.0, abs=0.02
    )
    assert summary["maximum_quadrature_relative_error"] < 1e-9
