"""Quadrature checks that are independent of analytic polynomial formulas."""

import numpy as np
from scipy.integrate import quad

from couette.models.enhanced_dissipation import ShearingWaveParameters


def integrated_wavenumber_quad(
    parameters: ShearingWaveParameters, time: float
) -> float:
    """Numerically integrate the squared sheared frequency through ``time``."""
    if not np.isfinite(time) or time < 0:
        raise ValueError("time must be finite and nonnegative")
    value, _error = quad(
        lambda s: parameters.k**2
        + (parameters.eta - parameters.k * s) ** 2
        + parameters.ell**2,
        0.0,
        time,
    )
    return float(value)
