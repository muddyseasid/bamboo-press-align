"""Public interface for multi-daylight platen batch intake."""

from bamboo_press_align.platen_batch_intake.contracts import (
    FEATURE_NAMES,
    CanonicalShardKey,
    IntakeBatchResult,
    IntakePolicy,
    PlatenReading,
    RejectedPlatenRecord,
)
from bamboo_press_align.platen_batch_intake.service import (
    PlatenBatchIntakeService,
    compute_canonical_digest,
    compute_shard_key,
    is_reading_finite,
    parse_platen_reading,
)

__all__ = [
    "FEATURE_NAMES",
    "CanonicalShardKey",
    "IntakeBatchResult",
    "IntakePolicy",
    "PlatenBatchIntakeService",
    "PlatenReading",
    "RejectedPlatenRecord",
    "compute_canonical_digest",
    "compute_shard_key",
    "is_reading_finite",
    "parse_platen_reading",
]
