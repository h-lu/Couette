"""Analytic benchmark models."""

from couette.models.enhanced_dissipation import (
    ShearingWaveModel,
    ShearingWaveParameters,
)
from couette.models.frozen_streak import (
    FrozenStreakOperator,
    FrozenStreakParameters,
    MeanWaveOperator,
    ReachableOrbitWaveOperator,
    SpectrumCandidate,
)
from couette.models.lift_up import LiftUpModel, LiftUpParameters
from couette.models.reachable_streak import (
    ReachableStreakParameters,
    ReachableStreakSnapshot,
    ReachableStreakTrajectory,
    generate_reachable_streak,
)
from couette.models.rnl import (
    RNLNormBreakdown,
    RNLParameters,
    RNLState,
    RNLTrajectory,
    SingleStreamwiseModeRNL,
    integrate_rnl,
)

__all__ = [
    "FrozenStreakOperator",
    "FrozenStreakParameters",
    "LiftUpModel",
    "LiftUpParameters",
    "MeanWaveOperator",
    "ReachableStreakParameters",
    "ReachableStreakSnapshot",
    "ReachableStreakTrajectory",
    "ReachableOrbitWaveOperator",
    "RNLNormBreakdown",
    "RNLParameters",
    "RNLState",
    "RNLTrajectory",
    "ShearingWaveModel",
    "ShearingWaveParameters",
    "SpectrumCandidate",
    "SingleStreamwiseModeRNL",
    "generate_reachable_streak",
    "integrate_rnl",
]
