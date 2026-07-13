"""Reproducible experiment workflows."""

from couette.experiments.enhanced_dissipation import run_enhanced_dissipation
from couette.experiments.frozen_streak import run_frozen_streak
from couette.experiments.lift_up import run_lift_up
from couette.experiments.nonmodal_streak import run_nonmodal_streak
from couette.experiments.rnl_finite_time_optimization import (
    run_rnl_finite_time_optimization,
)
from couette.experiments.rnl_frozen_analysis import run_rnl_frozen_analysis
from couette.experiments.rnl_scout import run_rnl_scout
from couette.experiments.rnl_seed_optimization import (
    run_rnl_seed_optimization,
)
from couette.experiments.rnl_selected_snapshot_export import (
    run_rnl_selected_snapshot_export,
)
from couette.experiments.rnl_selection import replay_rnl_selected_snapshots
from couette.experiments.rnl_snapshot import (
    RNLPeakStreakSnapshot,
    RNLSelectedSnapshot,
    load_rnl_peak_streak_snapshot,
    load_rnl_selected_snapshots,
)
from couette.experiments.time_ordered_streak import run_time_ordered_streak

__all__ = [
    "run_enhanced_dissipation",
    "run_frozen_streak",
    "run_lift_up",
    "run_nonmodal_streak",
    "run_rnl_finite_time_optimization",
    "run_rnl_frozen_analysis",
    "run_rnl_seed_optimization",
    "run_rnl_scout",
    "run_rnl_selected_snapshot_export",
    "replay_rnl_selected_snapshots",
    "run_time_ordered_streak",
    "RNLPeakStreakSnapshot",
    "RNLSelectedSnapshot",
    "load_rnl_peak_streak_snapshot",
    "load_rnl_selected_snapshots",
]
