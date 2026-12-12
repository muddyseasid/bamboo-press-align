"""Contracts for SQLite WAL lamination revision ledger and optimistic locking."""

from __future__ import annotations

from dataclasses import dataclass

from bamboo_press_align.char_grad_scheduler.contracts import WeightState
from bamboo_press_align.glue_bond_norm.contracts import NormalizationSnapshot
from bamboo_press_align.press_shard_combine.contracts import PlatenShardAggregate
from bamboo_press_align.void_outlier_fence.contracts import VoidFenceState


class OptimisticLockError(RuntimeError):
    """Raised when a commit or revocation sees a stale head revision."""


class LedgerConflictError(RuntimeError):
    """Raised when an existing batch_key is resubmitted with a different payload digest."""


@dataclass(frozen=True)
class LedgerConfig:
    """SQLite WAL connection and lock timeout configuration."""

    db_path: str = ":memory:"
    busy_timeout_ms: int = 5000


@dataclass(frozen=True)
class RevisionRecord:
    """Full persisted checkpoint state for one lamination revision."""

    revision_id: int
    parent_revision: int | None
    event_type: str
    batch_key: str | None
    weight_state: WeightState
    norm_snapshot: NormalizationSnapshot
    fence_state: VoidFenceState
    cumulative_aggregate: PlatenShardAggregate
    parity_digest: str
    is_active: bool
    created_at_ms: int


@dataclass(frozen=True)
class CommitReceipt:
    """Result of an atomic batch commit or idempotent replay."""

    batch_key: str
    revision_id: int
    payload_digest: str
    parity_digest: str
    sample_count: int
    replayed: bool


@dataclass(frozen=True)
class RevocationReceipt:
    """Result of revoking a previously committed batch and recording its delta."""

    batch_key: str
    revoked_at_revision: int
    reason: str
    retracted_samples: int
    updated_parity_digest: str


@dataclass(frozen=True)
class RollbackReceipt:
    """Result of rolling back head revision and returning exact checkpoint snapshots."""

    previous_revision: int
    restored_revision: int
    reason: str
    rolled_back_commit_count: int
    restored_record: RevisionRecord
