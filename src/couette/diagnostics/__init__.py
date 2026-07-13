"""Scaling, resolvent, and transient-growth diagnostics."""

from couette.diagnostics.nonmodal import (
    MatrixNonnormality,
    ResolventPeak,
    ResolventPoint,
    TransientPeak,
    TransientPoint,
    WeightedOperatorPeak,
    WeightedTransientPeak,
    WeightedTransientPoint,
    matrix_nonnormality,
    resolvent_scan,
    transient_growth_scan,
    weighted_operator_svd,
    weighted_transient_growth_scan,
)
from couette.diagnostics.scaling import PowerLawFit, fit_power_law
from couette.diagnostics.streak_geometry import (
    STREAK_GEOMETRY_DEFINITION_VERSION,
    StreakGeometryCollocation,
    compute_streak_geometry,
)
from couette.diagnostics.time_ordered import (
    TimeOrderedPropagator,
    exponential_midpoint,
    gauss_magnus4,
    relative_propagator_difference,
)

__all__ = [
    "MatrixNonnormality",
    "PowerLawFit",
    "ResolventPeak",
    "ResolventPoint",
    "STREAK_GEOMETRY_DEFINITION_VERSION",
    "StreakGeometryCollocation",
    "TransientPeak",
    "TransientPoint",
    "TimeOrderedPropagator",
    "WeightedOperatorPeak",
    "WeightedTransientPeak",
    "WeightedTransientPoint",
    "exponential_midpoint",
    "compute_streak_geometry",
    "fit_power_law",
    "gauss_magnus4",
    "matrix_nonnormality",
    "resolvent_scan",
    "relative_propagator_difference",
    "transient_growth_scan",
    "weighted_operator_svd",
    "weighted_transient_growth_scan",
]
