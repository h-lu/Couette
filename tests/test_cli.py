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
