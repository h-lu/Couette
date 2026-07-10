"""Log--log regression for positive power-law data."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class PowerLawFit:
    """Parameters of ``y = prefactor * x**exponent`` in log space."""

    exponent: float
    prefactor: float
    r_squared: float


def fit_power_law(x: ArrayLike, y: ArrayLike) -> PowerLawFit:
    """Fit a positive power law by ordinary least squares in log space."""
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if x_values.ndim != 1 or y_values.ndim != 1:
        raise ValueError("x and y must be one-dimensional")
    if x_values.shape != y_values.shape:
        raise ValueError("x and y must have the same shape")
    if x_values.size < 2:
        raise ValueError("at least two observations are required")
    if not np.all(np.isfinite(x_values)) or not np.all(np.isfinite(y_values)):
        raise ValueError("x and y must be finite")
    if np.any(x_values <= 0) or np.any(y_values <= 0):
        raise ValueError("x and y must be positive")
    if np.all(x_values == x_values[0]):
        raise ValueError("x values must not all be equal")

    log_x = np.log(x_values)
    log_y = np.log(y_values)
    exponent, intercept = np.polyfit(log_x, log_y, 1)
    predicted = exponent * log_x + intercept
    residual_sum = float(np.sum((log_y - predicted) ** 2))
    total_sum = float(np.sum((log_y - np.mean(log_y)) ** 2))
    r_squared = 1.0 if total_sum == 0.0 else 1.0 - residual_sum / total_sum
    return PowerLawFit(
        exponent=float(exponent),
        prefactor=float(np.exp(intercept)),
        r_squared=float(r_squared),
    )
