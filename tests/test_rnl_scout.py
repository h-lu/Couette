import json
from pathlib import Path

import pytest

from couette.experiments.rnl_scout import run_rnl_scout


@pytest.mark.parametrize("coordinate_system", ["eulerian", "sheared"])
def test_rnl_scout_writes_wave_only_contract(
    tmp_path: Path, coordinate_system: str
) -> None:
    config = {
        "nus": [0.05],
        "amplitude_factors": [1.0],
        "streamwise_mode": 1,
        "coordinate_system": coordinate_system,
        "final_time_factor": 0.001,
        "time_points": 3,
        "seed_kind": "gaussian_oblique_pair",
        "seed_spanwise_mode": 1,
        "seed_width": 1.0,
        "seed_crossflow_ratio": 1.0,
        "discretization": {
            "hermite_modes": 4,
            "fourier_modes": 3,
            "quadrature_order": 16,
            "z_points": 13,
        },
        "output_root": str(tmp_path / coordinate_system),
    }
    result = run_rnl_scout(config, Path.cwd())
    expected = {
        "config.json",
        "discretization.json",
        "metadata.json",
        "runs.json",
        "seed.npz",
        "series.csv",
        "summary.json",
    }
    assert expected <= {path.name for path in result.iterdir()}
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    run = summary["runs"][0]
    assert summary["seed_h2"] == pytest.approx(1.0)
    assert run["initial_h2"] == pytest.approx(0.05)
    assert run["peak_roll_l2"] > 0.0
    assert run["maximum_mean_divergence_defect"] < 1e-10
    assert run["maximum_wave_divergence_defect"] < 1e-10
    assert run["maximum_mean_reality_defect"] < 1e-10
    assert run["maximum_interaction_exchange_defect"] < 1e-10
    assert summary["coordinate_system"] == coordinate_system
