"""Dense time-ordered propagators for slowly varying frozen generators."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from couette.numerics.hermite import ComplexArray

Generator = Callable[[float], ComplexArray]


@dataclass(frozen=True)
class TimeOrderedPropagator:
    """One finite-dimensional approximation of a time-ordered propagator."""

    propagator: ComplexArray
    start: float
    end: float
    steps: int
    method: str
    generator_evaluations: int


def _interval(start: float, end: float, steps: int) -> tuple[float, float, int]:
    if not np.isfinite(start) or not np.isfinite(end) or end <= start:
        raise ValueError("time interval must be finite and increasing")
    if steps < 1:
        raise ValueError("steps must be positive")
    return float(start), float(end), int(steps)


def _generator_value(
    generator: Generator, time: float, dimension: int | None
) -> ComplexArray:
    value = np.asarray(generator(time), dtype=complex)
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError("generator must return square matrices")
    if dimension is not None and value.shape != (dimension, dimension):
        raise ValueError("generator dimension changed across the interval")
    if not np.all(np.isfinite(value)):
        raise ValueError("generator must be finite")
    return value


def gauss_magnus4(
    generator: Generator, start: float, end: float, steps: int
) -> TimeOrderedPropagator:
    """Integrate with the fourth-order two-node Gauss--Magnus formula."""
    start, end, steps = _interval(start, end, steps)
    step = (end - start) / steps
    c_left = 0.5 - np.sqrt(3.0) / 6.0
    c_right = 0.5 + np.sqrt(3.0) / 6.0
    propagator: ComplexArray | None = None
    dimension: int | None = None
    for index in range(steps):
        left = start + index * step
        first = _generator_value(generator, left + c_left * step, dimension)
        if dimension is None:
            dimension = first.shape[0]
            propagator = np.eye(dimension, dtype=complex)
        second = _generator_value(generator, left + c_right * step, dimension)
        commutator = first @ second - second @ first
        omega = (
            0.5 * step * (first + second)
            - np.sqrt(3.0) * step**2 * commutator / 12.0
        )
        propagator = expm(omega) @ propagator
    if propagator is None:
        raise RuntimeError("time-ordered integration produced no propagator")
    return TimeOrderedPropagator(
        propagator=np.asarray(propagator, dtype=complex),
        start=start,
        end=end,
        steps=steps,
        method="gauss_magnus4",
        generator_evaluations=2 * steps,
    )


def exponential_midpoint(
    generator: Generator, start: float, end: float, steps: int
) -> TimeOrderedPropagator:
    """Integrate with the second-order exponential midpoint rule."""
    start, end, steps = _interval(start, end, steps)
    step = (end - start) / steps
    propagator: ComplexArray | None = None
    dimension: int | None = None
    for index in range(steps):
        midpoint = start + (index + 0.5) * step
        value = _generator_value(generator, midpoint, dimension)
        if dimension is None:
            dimension = value.shape[0]
            propagator = np.eye(dimension, dtype=complex)
        propagator = expm(step * value) @ propagator
    if propagator is None:
        raise RuntimeError("time-ordered integration produced no propagator")
    return TimeOrderedPropagator(
        propagator=np.asarray(propagator, dtype=complex),
        start=start,
        end=end,
        steps=steps,
        method="exponential_midpoint",
        generator_evaluations=steps,
    )


def relative_propagator_difference(left: ComplexArray, right: ComplexArray) -> float:
    """Return a relative spectral-norm difference between two propagators."""
    left_values = np.asarray(left, dtype=complex)
    right_values = np.asarray(right, dtype=complex)
    if left_values.shape != right_values.shape:
        raise ValueError("propagators must have identical shapes")
    return float(
        np.linalg.norm(left_values - right_values, 2)
        / max(np.linalg.norm(left_values, 2), np.linalg.norm(right_values, 2), 1e-300)
    )
