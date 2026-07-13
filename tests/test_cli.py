from pathlib import Path

import pytest

from couette.cli import main


def test_cli_reports_invalid_configuration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "invalid.yaml"
    config.write_text("nus: [0]\n", encoding="utf-8")
    assert main(["lift-up", "--config", str(config)]) == 2
    assert "nu" in capsys.readouterr().err


def test_cli_runs_lift_up_configuration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "lift_up.yaml"
    config.write_text(
        "\n".join(
            [
                "nus: [0.01, 0.001]",
                "epsilon_factor: 0.2",
                "laplacian_eigenvalue: 1.0",
                "time_points: 20",
                "time_max_factor: 2.0",
                f"output_root: {tmp_path / 'results'}",
            ]
        ),
        encoding="utf-8",
    )
    assert main(["lift-up", "--config", str(config)]) == 0
    result_path = Path(capsys.readouterr().out.strip())
    assert result_path.is_dir()
    assert (result_path / "summary.json").is_file()


def test_cli_runs_small_finite_time_seed_optimization(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "finite_time.yaml"
    config.write_text(
        "\n".join(
            [
                "nu: 0.05",
                "streamwise_mode: 1",
                "spanwise_mode: 1",
                "target_kind: roll_lift_up_streak",
                "target_time_factor: 0.0005",
                "random_seed: 81",
                "gradient_audit_step: 1.0e-5",
                "levels:",
                "  - hermite_modes: 4",
                "    fourier_modes: 3",
                "    quadrature_order: 16",
                "    z_points: 25",
                "    random_restarts: 0",
                "    max_iterations: 1",
                f"output_root: {tmp_path / 'results'}",
            ]
        ),
        encoding="utf-8",
    )

    assert (
        main(["rnl-finite-time-optimize", "--config", str(config)]) == 0
    )
    result_path = Path(capsys.readouterr().out.strip())
    assert result_path.is_dir()
    assert (result_path / "seed.npz").is_file()
    assert (result_path / "summary.json").is_file()


def test_cli_routes_rnl_frozen_analysis_configuration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "rnl_frozen_analysis.json"
    config.write_text('{"amplitude_factor": 30.0}\n', encoding="utf-8")
    expected = tmp_path / "analysis"
    expected.mkdir()
    received: dict[str, object] = {}

    def fake_runner(configuration: dict[str, object], root: Path) -> Path:
        received["configuration"] = configuration
        received["root"] = root
        return expected

    monkeypatch.setattr(
        "couette.cli.run_rnl_frozen_analysis",
        fake_runner,
    )

    assert main(["rnl-frozen-analyze", "--config", str(config)]) == 0
    assert Path(capsys.readouterr().out.strip()) == expected
    assert received == {
        "configuration": {"amplitude_factor": 30.0},
        "root": Path.cwd(),
    }
