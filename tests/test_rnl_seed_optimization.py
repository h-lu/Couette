import json
from pathlib import Path

import numpy as np
import pytest

from couette.experiments.rnl_seed_optimization import (
    ObliquePairRollForcingProblem,
    run_rnl_seed_optimization,
)
from couette.models.rnl import RNLParameters, RNLState, SingleStreamwiseModeRNL
from couette.numerics.hermite import HermiteFourierDiscretization


def _problem() -> ObliquePairRollForcingProblem:
    discretization = HermiteFourierDiscretization(
        hermite_modes=6,
        fourier_modes=3,
        quadrature_order=24,
        z_points=25,
    )
    model = SingleStreamwiseModeRNL(
        RNLParameters(0.1, 1, 1.0), discretization
    )
    return ObliquePairRollForcingProblem(model, 1, tail_modes=2)


def test_oblique_pair_is_unit_h2_solenoidal_and_forces_doubled_mode() -> None:
    problem = _problem()
    vector = problem.gaussian_vector()
    wave = problem.wave_from_vector(vector)
    state = RNLState(mean=np.zeros_like(wave), wave=wave)
    positive = wave[problem.positive_index]
    negative = wave[problem.negative_index]

    assert problem.model.h2_breakdown(state).wave == pytest.approx(1.0)
    assert np.linalg.norm(problem.model.wave_space.divergence(wave)) < 1e-12
    np.testing.assert_allclose(negative[:2], positive[:2], atol=1e-14)
    np.testing.assert_allclose(negative[2], -positive[2], atol=1e-14)
    diagnostics = problem.diagnostics(vector)
    assert diagnostics.kappa > 0.0
    assert diagnostics.doubled_mode_fraction == pytest.approx(1.0, abs=1e-12)
    assert diagnostics.mean_reality_defect < 1e-12


def test_random_oblique_pair_has_exact_contracts() -> None:
    problem = _problem()
    vector = np.random.default_rng(28).normal(size=problem.real_dimension)
    diagnostics = problem.diagnostics(vector)

    assert diagnostics.h2 == pytest.approx(1.0)
    assert diagnostics.relative_divergence < 1e-12
    assert diagnostics.doubled_mode_fraction == pytest.approx(1.0, abs=1e-12)
    assert diagnostics.mean_reality_defect < 1e-12


def test_vector_transfer_preserves_exact_h2() -> None:
    source = _problem()
    vector = source.gaussian_vector()
    positive = source.wave_from_vector(vector)[source.positive_index]
    discretization = HermiteFourierDiscretization(
        hermite_modes=10,
        fourier_modes=4,
        quadrature_order=24,
        z_points=33,
    )
    target_model = SingleStreamwiseModeRNL(
        RNLParameters(0.1, 1, 1.0), discretization
    )
    target = ObliquePairRollForcingProblem(target_model, 1)
    transferred = target.vector_from_positive(positive)

    diagnostics = target.diagnostics(transferred)
    assert diagnostics.h2 == pytest.approx(1.0)
    assert diagnostics.relative_divergence < 1e-12


def test_seed_optimization_writes_auditable_artifacts(tmp_path: Path) -> None:
    config = {
        "streamwise_mode": 1,
        "spanwise_mode": 1,
        "random_seed": 17,
        "tail_modes": 2,
        "levels": [
            {
                "hermite_modes": 4,
                "fourier_modes": 3,
                "quadrature_order": 24,
                "z_points": 25,
                "screening_samples": 8,
                "random_restarts": 1,
                "max_iterations": 5,
            }
        ],
        "transfer_discretizations": [
            {
                "hermite_modes": 6,
                "fourier_modes": 4,
                "quadrature_order": 24,
                "z_points": 33,
            }
        ],
        "output_root": str(tmp_path),
    }
    result = run_rnl_seed_optimization(config, Path.cwd())

    expected = {
        "config.json",
        "finest_seed.npz",
        "levels.csv",
        "metadata.json",
        "optimizations.csv",
        "seed.npz",
        "summary.json",
        "transfers.csv",
    }
    assert expected <= {path.name for path in result.iterdir()}
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    assert summary["final_optimized_kappa"] >= 0.0
    assert summary["finest_improvement_over_gaussian"] >= 1.0 - 1e-12
    assert summary["all_levels"][0]["h2"] == pytest.approx(1.0)
    assert summary["transfers"][0]["relative_divergence"] < 1e-12


def test_seed_optimization_rejects_fractional_discretization(
    tmp_path: Path,
) -> None:
    config = {
        "streamwise_mode": 1,
        "spanwise_mode": 1,
        "levels": [
            {
                "hermite_modes": 4.5,
                "fourier_modes": 3,
                "screening_samples": 0,
                "random_restarts": 0,
            }
        ],
        "output_root": str(tmp_path),
    }
    with pytest.raises(ValueError, match="hermite_modes"):
        run_rnl_seed_optimization(config, Path.cwd())


def test_oblique_pair_rejects_missing_doubled_mode() -> None:
    discretization = HermiteFourierDiscretization(4, 1)
    model = SingleStreamwiseModeRNL(
        RNLParameters(0.1, 1, 1.0), discretization
    )
    with pytest.raises(ValueError, match="doubled"):
        ObliquePairRollForcingProblem(model, 1)
