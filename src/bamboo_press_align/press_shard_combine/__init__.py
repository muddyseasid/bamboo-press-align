"""Public interface for fixed-point scaled-integer platen shard combination."""

from bamboo_press_align.press_shard_combine.contracts import (
    FIXED_SCALE,
    FIXED_SCALE_EXP,
    BayResidualMicroStats,
    CombinedPlatenSummary,
    PlatenShardAggregate,
    RetractionDelta,
    ShardCombineConfig,
)
from bamboo_press_align.press_shard_combine.service import (
    PressShardCombineService,
    compute_aggregate_digest,
    dequantize_mean,
    quantize_to_micro,
)

__all__ = [
    "FIXED_SCALE",
    "FIXED_SCALE_EXP",
    "BayResidualMicroStats",
    "CombinedPlatenSummary",
    "PlatenShardAggregate",
    "PressShardCombineService",
    "RetractionDelta",
    "ShardCombineConfig",
    "compute_aggregate_digest",
    "dequantize_mean",
    "quantize_to_micro",
]
