"""Scoped ledger reconciliation contracts and reviewable correction evidence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


EVIDENCE_SCHEMA = "bamboo-press-align/reconciliation-evidence/v1"

#: Exact frontier restore: the withdrawn batch is the latest ledger commit, so the
#: correction reuses the immutable parent checkpoint (no downstream calibration moves).
METHOD_FRONTIER_PARENT_RESTORE = "frontier_parent_checkpoint_restore"

#: Scoped replay: the withdrawn batch is buried under later committed batches, so the
#: retained committed checkpoints are replayed from persisted integer aggregates to build
#: one corrected frontier. Historical revisions and receipts are never rewritten.
METHOD_SCOPED_CHECKPOINT_REPLAY = "scoped_checkpoint_replay"

#: State components that carry a withdrawn batch's deviation and are corrected.
CORRECTED_COMPONENTS: tuple[str, ...] = (
    "cumulative_aggregate",
    "weight_state",
    "normalization_snapshot",
    "void_fence_state",
)


@dataclass(frozen=True)
class ReconciliationScopeItem:
    """One batch accounted for by a reconciliation correction."""

    batch_key: str
    commit_revision: int
    status: str
    reason: str
    sample_count: int
    batch_parity_digest: str
    components: tuple[str, ...] = CORRECTED_COMPONENTS

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key,
            "commit_revision": self.commit_revision,
            "status": self.status,
            "reason": self.reason,
            "sample_count": self.sample_count,
            "batch_parity_digest": self.batch_parity_digest,
            "components": list(self.components),
        }


@dataclass(frozen=True)
class ReconciliationScope:
    """System-determined minimal correction scope for one withdrawal."""

    trigger_batch_key: str
    correction_revision: int
    method: str
    excluded_batch_keys: tuple[str, ...]
    retained_batch_keys: tuple[str, ...]
    items: tuple[ReconciliationScopeItem, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "trigger_batch_key": self.trigger_batch_key,
            "correction_revision": self.correction_revision,
            "method": self.method,
            "excluded_batch_keys": list(self.excluded_batch_keys),
            "retained_batch_keys": list(self.retained_batch_keys),
            "items": [item.to_dict() for item in self.items],
        }


@dataclass(frozen=True)
class CorrectionPlan:
    """Result of scope analysis plus the corrected frontier state content."""

    scope: ReconciliationScope
    method: str
    weight_state: object
    norm_snapshot: object
    fence_state: object
    rebuilt_cumulative_digest: str
    rebuilt_sample_count: int
    cross_checks: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ReconciliationEvidence:
    """Tamper-evident, human-reviewable reconciliation voucher persisted in the WAL ledger."""

    evidence_id: str
    schema: str
    correction_revision: int
    trigger_batch_key: str
    reason: str
    method: str
    scope: dict[str, object]
    before: dict[str, object]
    after: dict[str, object]
    checks: dict[str, object]
    previous_evidence_digest: str
    evidence_digest: str
    created_at_ms: int

    def to_dict(self) -> dict[str, object]:
        return {
            "evidence_id": self.evidence_id,
            "schema": self.schema,
            "correction_revision": self.correction_revision,
            "trigger_batch_key": self.trigger_batch_key,
            "reason": self.reason,
            "method": self.method,
            "scope": self.scope,
            "before": self.before,
            "after": self.after,
            "checks": self.checks,
            "previous_evidence_digest": self.previous_evidence_digest,
            "evidence_digest": self.evidence_digest,
            "created_at_ms": self.created_at_ms,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ReconciliationEvidence":
        return cls(
            evidence_id=str(payload["evidence_id"]),
            schema=str(payload.get("schema", EVIDENCE_SCHEMA)),
            correction_revision=int(payload["correction_revision"]),
            trigger_batch_key=str(payload["trigger_batch_key"]),
            reason=str(payload.get("reason", "")),
            method=str(payload["method"]),
            scope=dict(payload.get("scope", {})),  # type: ignore[arg-type]
            before=dict(payload.get("before", {})),  # type: ignore[arg-type]
            after=dict(payload.get("after", {})),  # type: ignore[arg-type]
            checks=dict(payload.get("checks", {})),  # type: ignore[arg-type]
            previous_evidence_digest=str(payload.get("previous_evidence_digest", "")),
            evidence_digest=str(payload["evidence_digest"]),
            created_at_ms=int(payload["created_at_ms"]),
        )
