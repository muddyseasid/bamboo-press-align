"""Public interface for lookahead micro-batch shear gradient scheduling."""

from bamboo_press_align.char_grad_scheduler.contracts import (
    LookaheadStepResult,
    RevisionFenceError,
    SchedulerConfig,
    StagedGradientBuffer,
    WeightState,
)
from bamboo_press_align.char_grad_scheduler.service import (
    DEFAULT_INITIAL_WEIGHTS,
    CharGradSchedulerService,
    clip_gradient_l2,
    compute_weight_digest,
)

__all__ = [
    "DEFAULT_INITIAL_WEIGHTS",
    "CharGradSchedulerService",
    "LookaheadStepResult",
    "RevisionFenceError",
    "SchedulerConfig",
    "StagedGradientBuffer",
    "WeightState",
    "clip_gradient_l2",
    "compute_weight_digest",
]
