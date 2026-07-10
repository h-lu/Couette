import numpy as np
import pytest

from couette.diagnostics.scaling import fit_power_law


def test_power_law_fit_recovers_exponent() -> None:
    x = np.logspace(-6, -2, 9)
    fit = fit_power_law(x, 3.5 * x ** (-1.0 / 3.0))
    assert fit.exponent == pytest.approx(-1.0 / 3.0)
    assert fit.prefactor == pytest.approx(3.5)
    assert fit.r_squared == pytest.approx(1.0)


def test_power_law_fit_rejects_nonpositive_data() -> None:
    with pytest.raises(ValueError, match="positive"):
        fit_power_law(np.array([1.0, 2.0]), np.array([1.0, 0.0]))


def test_power_law_fit_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="same shape"):
        fit_power_law(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
