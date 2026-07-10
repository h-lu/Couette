"""Exact shearing-wave model for Couette enhanced dissipation."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq


@dataclass(frozen=True)
class ShearingWaveParameters:
    """Viscosity and Fourier frequencies for a shearing wave."""

    nu: float
    k: float
    eta: float
    ell: float

    def __post_init__(self) -> None:
        values = np.array([self.nu, self.k, self.eta, self.ell], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("wave parameters must be finite")
        if self.nu <= 0:
            raise ValueError("nu must be positive")
        if self.k == 0:
            raise ValueError("k must be nonzero for enhanced dissipation")


class ShearingWaveModel:
    """Evaluate the exact viscous decay of one Couette shearing wave."""

    def __init__(self, parameters: ShearingWaveParameters) -> None:
        self.parameters = parameters

    @staticmethod
    def _times(values: ArrayLike) -> NDArray[np.float64]:
        times = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(times)):
            raise ValueError("times must be finite")
        if np.any(times < 0):
            raise ValueError("times must be nonnegative")
        return times

    def integrated_wavenumber(self, times: ArrayLike) -> NDArray[np.float64]:
        """Return the time-integrated squared sheared frequency."""
        t = self._times(times)
        parameters = self.parameters
        return (
            (parameters.k**2 + parameters.eta**2 + parameters.ell**2) * t
            - parameters.eta * parameters.k * t**2
            + (parameters.k**2 / 3.0) * t**3
        )

    def log_decay(self, times: ArrayLike) -> NDArray[np.float64]:
        """Return the logarithm of the viscous decay factor."""
        return -self.parameters.nu * self.integrated_wavenumber(times)

    def decay(self, times: ArrayLike) -> NDArray[np.float64]:
        """Return the viscous decay factor, permitting numerical underflow."""
        with np.errstate(under="ignore"):
            return np.exp(self.log_decay(times))

    def dissipation_time(self, threshold: float = float(np.e**-1)) -> float:
        """Return the first time at which decay reaches ``threshold``."""
        if not np.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError("threshold must lie strictly between zero and one")

        target = float(np.log(threshold))

        def residual(time: float) -> float:
            value = self.log_decay(np.array([time]))[0]
            return float(value - target)

        parameters = self.parameters
        upper = max(1.0, (1.0 / (parameters.nu * parameters.k**2)) ** (1.0 / 3.0))
        while residual(upper) > 0:
            upper *= 2.0
        return float(brentq(residual, 0.0, upper))
