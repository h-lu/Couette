"""Finite-dimensional resolvent and transient-growth diagnostics."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigvals, eigvalsh, expm, solve_triangular, svd, svdvals

from couette.numerics.hermite import ComplexArray


@dataclass(frozen=True)
class ResolventPoint:
    """One sampled value of ``(shift I - A)^{-1}``."""

    shift: complex
    smallest_singular_value: float
    singular_separation: float
    resolvent_norm: float
    kreiss_value: float
    numerical_floor: float
    numerically_resolved: bool


@dataclass(frozen=True)
class ResolventPeak:
    """Largest sampled resolvent response and its singular directions."""

    point: ResolventPoint
    forcing_vector: ComplexArray
    response_vector: ComplexArray
    primal_residual: float
    adjoint_residual: float
    on_real_shift_boundary: bool
    on_frequency_boundary: bool


@dataclass(frozen=True)
class TransientPoint:
    """Largest singular value of the frozen propagator at one time."""

    time: float
    amplitude_gain: float
    energy_gain: float
    modal_amplitude_baseline: float
    nonnormal_excess: float


@dataclass(frozen=True)
class TransientPeak:
    """Largest sampled finite-time gain and optimal directions."""

    point: TransientPoint
    initial_vector: ComplexArray
    final_vector: ComplexArray
    primal_residual: float
    adjoint_residual: float
    on_time_boundary: bool


@dataclass(frozen=True)
class WeightedTransientPoint:
    """Induced propagator gain from a Gram-weighted input to L2 output."""

    time: float
    gain: float
    energy_gain: float


@dataclass(frozen=True)
class WeightedTransientPeak:
    """Largest sampled Gram-to-L2 gain and its optimal directions."""

    point: WeightedTransientPoint
    initial_vector: ComplexArray
    whitened_initial_vector: ComplexArray
    final_vector: ComplexArray
    primal_residual: float
    adjoint_residual: float
    input_norm_defect: float
    gram_condition_number: float
    on_time_boundary: bool


@dataclass(frozen=True)
class WeightedOperatorPeak:
    """Largest singular triplet of one Gram-to-L2 linear map."""

    gain: float
    singular_separation: float
    initial_vector: ComplexArray
    whitened_initial_vector: ComplexArray
    final_vector: ComplexArray
    primal_residual: float
    adjoint_residual: float
    input_norm_defect: float
    gram_condition_number: float


@dataclass(frozen=True)
class MatrixNonnormality:
    """Scalar diagnostics for a reduced finite-dimensional generator."""

    spectral_abscissa: float
    numerical_abscissa: float
    henrici_departure: float


def _square_matrix(matrix: ComplexArray) -> ComplexArray:
    values = np.asarray(matrix, dtype=complex)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("matrix must be square")
    if not np.all(np.isfinite(values)):
        raise ValueError("matrix must be finite")
    return values


def matrix_nonnormality(matrix: ComplexArray) -> MatrixNonnormality:
    """Return spectral/numerical abscissae and Henrici departure."""
    values = _square_matrix(matrix)
    spectrum = eigvals(values)
    spectral_abscissa = float(np.max(spectrum.real))
    hermitian_part = 0.5 * (values + values.conj().T)
    numerical_abscissa = float(eigvalsh(hermitian_part)[-1].real)
    departure_squared = max(
        float(np.linalg.norm(values, "fro") ** 2 - np.sum(np.abs(spectrum) ** 2)),
        0.0,
    )
    return MatrixNonnormality(
        spectral_abscissa=spectral_abscissa,
        numerical_abscissa=numerical_abscissa,
        henrici_departure=float(np.sqrt(departure_squared)),
    )


def weighted_operator_svd(
    operator: ComplexArray, input_factor: ComplexArray
) -> WeightedOperatorPeak:
    """Return the optimal map from a factored input norm to Euclidean L2."""
    values = _square_matrix(operator)
    factor = np.asarray(input_factor, dtype=complex)
    if factor.ndim != 2 or factor.shape[1] != values.shape[0]:
        raise ValueError("input_factor must have one column per operator dimension")
    if factor.shape[0] < factor.shape[1] or not np.all(np.isfinite(factor)):
        raise ValueError("input_factor must be finite with full-column shape")
    _, upper = np.linalg.qr(factor, mode="reduced")
    factor_singular_values = svdvals(upper)
    if factor_singular_values[-1] <= (
        100.0 * np.finfo(float).eps * factor_singular_values[0]
    ):
        raise ValueError("input_factor must have numerically full column rank")
    weighted_adjoint = solve_triangular(
        upper.conj().T,
        values.conj().T,
        lower=True,
        check_finite=False,
    )
    weighted = weighted_adjoint.conj().T
    left, singular_values, right_adjoint = svd(
        weighted, full_matrices=False, lapack_driver="gesvd"
    )
    gain = float(singular_values[0])
    whitened_initial = right_adjoint.conj().T[:, 0]
    initial = solve_triangular(
        upper,
        whitened_initial,
        lower=False,
        check_finite=False,
    )
    final = left[:, 0]
    factored_initial = factor @ initial
    primal = float(
        np.linalg.norm(values @ initial - gain * final) / max(gain, 1e-300)
    )
    adjoint_left = values.conj().T @ final
    adjoint_right = gain * factor.conj().T @ factored_initial
    adjoint = float(
        np.linalg.norm(adjoint_left - adjoint_right)
        / max(np.linalg.norm(adjoint_left), np.linalg.norm(adjoint_right), 1e-300)
    )
    separation = float(
        np.inf
        if singular_values.size == 1
        else singular_values[0] / max(singular_values[1], 1e-300)
    )
    return WeightedOperatorPeak(
        gain=gain,
        singular_separation=separation,
        initial_vector=np.asarray(initial, dtype=complex),
        whitened_initial_vector=np.asarray(whitened_initial, dtype=complex),
        final_vector=np.asarray(final, dtype=complex),
        primal_residual=primal,
        adjoint_residual=adjoint,
        input_norm_defect=abs(
            float(np.vdot(factored_initial, factored_initial).real) - 1.0
        ),
        gram_condition_number=float(
            (factor_singular_values[0] / factor_singular_values[-1]) ** 2
        ),
    )
def resolvent_scan(
    matrix: ComplexArray,
    real_shifts: np.ndarray,
    imaginary_shifts: np.ndarray,
) -> tuple[list[ResolventPoint], ResolventPeak]:
    """Sample the smallest singular value of ``shift I - matrix``."""
    values = _square_matrix(matrix)
    real_axis = np.asarray(real_shifts, dtype=float)
    imaginary_axis = np.asarray(imaginary_shifts, dtype=float)
    if real_axis.ndim != 1 or imaginary_axis.ndim != 1:
        raise ValueError("shift axes must be one-dimensional")
    if real_axis.size == 0 or imaginary_axis.size == 0:
        raise ValueError("shift axes must be nonempty")
    if not np.all(np.isfinite(real_axis)) or not np.all(np.isfinite(imaginary_axis)):
        raise ValueError("shift axes must be finite")
    if np.any(real_axis <= 0):
        raise ValueError("resolvent real shifts must be strictly positive")

    identity = np.eye(values.shape[0], dtype=complex)
    epsilon = np.finfo(float).eps
    points: list[ResolventPoint] = []
    best_index = -1
    best_norm = -np.inf
    for real_part in real_axis:
        for imaginary_part in imaginary_axis:
            shift = complex(real_part, imaginary_part)
            singular_values = svdvals(shift * identity - values)
            smallest = float(singular_values[-1])
            separation = float(
                np.inf
                if singular_values.size == 1
                else singular_values[-2] / max(smallest, 1e-300)
            )
            numerical_floor = float(
                epsilon * values.shape[0] * singular_values[0]
            )
            resolvent_norm = float(np.inf if smallest == 0 else 1.0 / smallest)
            point = ResolventPoint(
                shift=shift,
                smallest_singular_value=smallest,
                singular_separation=separation,
                resolvent_norm=resolvent_norm,
                kreiss_value=float(real_part) * resolvent_norm,
                numerical_floor=numerical_floor,
                numerically_resolved=smallest > 100.0 * numerical_floor,
            )
            points.append(point)
            if point.numerically_resolved and resolvent_norm > best_norm:
                best_norm = resolvent_norm
                best_index = len(points) - 1
    if best_index < 0:
        raise RuntimeError("no numerically resolved resolvent sample")

    best = points[best_index]
    left, singular_values, right_adjoint = svd(
        best.shift * identity - values,
        full_matrices=False,
        lapack_driver="gesvd",
    )
    forcing = left[:, -1]
    response = right_adjoint.conj().T[:, -1]
    smallest = float(singular_values[-1])
    matrix_at_shift = best.shift * identity - values
    scale = max(float(singular_values[0]), 1e-300)
    primal = float(
        np.linalg.norm(matrix_at_shift @ response - smallest * forcing) / scale
    )
    adjoint = float(
        np.linalg.norm(matrix_at_shift.conj().T @ forcing - smallest * response)
        / scale
    )
    on_frequency_boundary = bool(
        np.isclose(best.shift.imag, imaginary_axis[0])
        or np.isclose(best.shift.imag, imaginary_axis[-1])
    )
    on_real_shift_boundary = bool(
        np.isclose(best.shift.real, real_axis[0])
        or np.isclose(best.shift.real, real_axis[-1])
    )
    return points, ResolventPeak(
        point=best,
        forcing_vector=np.asarray(forcing, dtype=complex),
        response_vector=np.asarray(response, dtype=complex),
        primal_residual=primal,
        adjoint_residual=adjoint,
        on_real_shift_boundary=on_real_shift_boundary,
        on_frequency_boundary=on_frequency_boundary,
    )


def transient_growth_scan(
    matrix: ComplexArray, times: np.ndarray
) -> tuple[list[TransientPoint], TransientPeak]:
    """Sample the induced L2 norm of the frozen propagator ``exp(t A)``."""
    values = _square_matrix(matrix)
    time_values = np.asarray(times, dtype=float)
    if time_values.ndim != 1 or time_values.size == 0:
        raise ValueError("times must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(time_values)) or np.any(time_values < 0):
        raise ValueError("times must be finite and nonnegative")

    spectral_abscissa = float(np.max(eigvals(values).real))
    points: list[TransientPoint] = []
    best_index = -1
    best_gain = -np.inf
    for time in time_values:
        propagator = expm(float(time) * values)
        amplitude_gain = float(svdvals(propagator)[0])
        modal_baseline = float(np.exp(float(time) * spectral_abscissa))
        point = TransientPoint(
            time=float(time),
            amplitude_gain=amplitude_gain,
            energy_gain=amplitude_gain**2,
            modal_amplitude_baseline=modal_baseline,
            nonnormal_excess=amplitude_gain / max(modal_baseline, 1e-300),
        )
        points.append(point)
        if amplitude_gain > best_gain:
            best_gain = amplitude_gain
            best_index = len(points) - 1

    best = points[best_index]
    propagator = expm(best.time * values)
    left, singular_values, right_adjoint = svd(
        propagator, full_matrices=False, lapack_driver="gesvd"
    )
    initial = right_adjoint.conj().T[:, 0]
    final = left[:, 0]
    largest = float(singular_values[0])
    scale = max(largest, 1e-300)
    primal = float(np.linalg.norm(propagator @ initial - largest * final) / scale)
    adjoint = float(
        np.linalg.norm(propagator.conj().T @ final - largest * initial) / scale
    )
    return points, TransientPeak(
        point=best,
        initial_vector=np.asarray(initial, dtype=complex),
        final_vector=np.asarray(final, dtype=complex),
        primal_residual=primal,
        adjoint_residual=adjoint,
        on_time_boundary=bool(
            np.isclose(best.time, np.min(time_values))
            or np.isclose(best.time, np.max(time_values))
        ),
    )


def weighted_transient_growth_scan(
    matrix: ComplexArray,
    times: np.ndarray,
    input_factor: ComplexArray,
) -> tuple[list[WeightedTransientPoint], WeightedTransientPeak]:
    r"""Sample ``exp(tA)`` from a Gram-weighted input norm to Euclidean L2.

    If ``K = Z R`` is the reduced QR factorization of ``input_factor``, the
    computed singular values are those of ``exp(tA) R^{-1}``.  QR avoids
    forming the squared-condition-number Gram ``K^*K``.
    """
    values = _square_matrix(matrix)
    factor = np.asarray(input_factor, dtype=complex)
    if factor.ndim != 2 or factor.shape[1] != values.shape[0]:
        raise ValueError("input_factor must have one column per matrix dimension")
    if factor.shape[0] < factor.shape[1] or not np.all(np.isfinite(factor)):
        raise ValueError("input_factor must be finite with full-column shape")
    time_values = np.asarray(times, dtype=float)
    if time_values.ndim != 1 or time_values.size == 0:
        raise ValueError("times must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(time_values)) or np.any(time_values < 0):
        raise ValueError("times must be finite and nonnegative")

    _, upper = np.linalg.qr(factor, mode="reduced")
    singular_values_factor = svdvals(upper)
    if singular_values_factor[-1] <= (
        100.0 * np.finfo(float).eps * singular_values_factor[0]
    ):
        raise ValueError("input_factor must have numerically full column rank")
    gram_condition_number = float(
        (singular_values_factor[0] / singular_values_factor[-1]) ** 2
    )
    points: list[WeightedTransientPoint] = []
    best_index = -1
    best_gain = -np.inf
    for time in time_values:
        propagator = expm(float(time) * values)
        weighted_adjoint = solve_triangular(
            upper.conj().T,
            propagator.conj().T,
            lower=True,
            check_finite=False,
        )
        weighted_propagator = weighted_adjoint.conj().T
        gain = float(svdvals(weighted_propagator)[0])
        point = WeightedTransientPoint(
            time=float(time),
            gain=gain,
            energy_gain=gain**2,
        )
        points.append(point)
        if gain > best_gain:
            best_gain = gain
            best_index = len(points) - 1

    best = points[best_index]
    propagator = expm(best.time * values)
    weighted_adjoint = solve_triangular(
        upper.conj().T,
        propagator.conj().T,
        lower=True,
        check_finite=False,
    )
    weighted_propagator = weighted_adjoint.conj().T
    left, singular_values, right_adjoint = svd(
        weighted_propagator, full_matrices=False, lapack_driver="gesvd"
    )
    whitened_initial = right_adjoint.conj().T[:, 0]
    initial = solve_triangular(
        upper,
        whitened_initial,
        lower=False,
        check_finite=False,
    )
    final = left[:, 0]
    gain = float(singular_values[0])
    factored_initial = factor @ initial
    input_norm_squared = float(np.vdot(factored_initial, factored_initial).real)
    primal = float(
        np.linalg.norm(propagator @ initial - gain * final) / max(gain, 1e-300)
    )
    adjoint_left = propagator.conj().T @ final
    adjoint_right = gain * factor.conj().T @ factored_initial
    adjoint = float(
        np.linalg.norm(adjoint_left - adjoint_right)
        / max(np.linalg.norm(adjoint_left), np.linalg.norm(adjoint_right), 1e-300)
    )
    return points, WeightedTransientPeak(
        point=best,
        initial_vector=np.asarray(initial, dtype=complex),
        whitened_initial_vector=np.asarray(whitened_initial, dtype=complex),
        final_vector=np.asarray(final, dtype=complex),
        primal_residual=primal,
        adjoint_residual=adjoint,
        input_norm_defect=abs(input_norm_squared - 1.0),
        gram_condition_number=gram_condition_number,
        on_time_boundary=bool(
            np.isclose(best.time, np.min(time_values))
            or np.isclose(best.time, np.max(time_values))
        ),
    )
