import numpy as np
import pytest

from couette.models.enhanced_dissipation import (
    ShearingWaveModel,
    ShearingWaveParameters,
)
from couette.numerics.quadrature import integrated_wavenumber_quad


def test_closed_form_integral_matches_quadrature() -> None:
    parameters = ShearingWaveParameters(nu=1e-3, k=2.0, eta=-0.5, ell=1.5)
    model = ShearingWaveModel(parameters)
    expected = integrated_wavenumber_quad(parameters, 7.0)
    assert model.integrated_wavenumber(np.array([7.0]))[0] == pytest.approx(
        expected
    )


def test_dissipation_time_hits_requested_threshold() -> None:
    model = ShearingWaveModel(ShearingWaveParameters(1e-4, 1.0, 0.0, 0.0))
    time = model.dissipation_time(np.e**-1)
    assert model.log_decay(np.array([time]))[0] == pytest.approx(-1.0)


def test_log_decay_remains_finite_when_decay_underflows() -> None:
    model = ShearingWaveModel(ShearingWaveParameters(1e-4, 1.0, 0.0, 0.0))
    assert np.isfinite(model.log_decay(np.array([1e6]))[0])
    assert model.decay(np.array([1e6]))[0] == 0.0


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"nu": 0.0, "k": 1.0, "eta": 0.0, "ell": 0.0}, "nu"),
        ({"nu": 0.1, "k": 0.0, "eta": 0.0, "ell": 0.0}, "k"),
    ],
)
def test_shearing_wave_rejects_invalid_parameters(
    kwargs: dict[str, float], field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        ShearingWaveParameters(**kwargs)


@pytest.mark.parametrize("threshold", [0.0, 1.0, -0.5, 2.0])
def test_dissipation_time_rejects_invalid_threshold(threshold: float) -> None:
    model = ShearingWaveModel(ShearingWaveParameters(0.1, 1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="threshold"):
        model.dissipation_time(threshold)


def test_shearing_wave_rejects_negative_times() -> None:
    model = ShearingWaveModel(ShearingWaveParameters(0.1, 1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="times"):
        model.log_decay(np.array([-0.1]))
