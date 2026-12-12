"""System-determined correction scope and targeted, evidence-backed ledger reconciliation.

The reconciler never rewrites immutable revision checkpoints or commit receipts. It
analyses the WAL ledger to decide the minimal correction scope and builds one corrected
frontier:

* When the withdrawn batch is itself the current ledger head commit, the correction is
  the batch's immutable parent checkpoint (exact calibration restore, zero downstream
  movement).
* When the withdrawn batch is buried under later accepted commits, the still-committed
  batch aggregates are replayed through the same deterministic scheduler/fence/norm
  machinery from persisted integer summaries. The result is a single correction revision;
  historical calibrations and receipts stay frozen (no repeated press-calibration jumps).

Every correction is wrapped in a hash-chained :class:`ReconciliationEvidence` voucher that
can be independently recomputed and audited.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Mapping, Sequence

from bamboo_press_align.char_grad_scheduler import (
    CharGradSchedulerService,
    SchedulerConfig,
    compute_weight_digest,
)
from bamboo_press_align.glue_bond_norm import GlueBondNormService, NormConfig, subtract_feature_moments
from bamboo_press_align.glue_bond_norm.contracts import NormalizationSnapshot
from bamboo_press_align.lamination_wal_db.contracts import LedgerConflictError
from bamboo_press_align.ledger_reconcile.contracts import (
    EVIDENCE_SCHEMA,
    METHOD_FRONTIER_PARENT_RESTORE,
    METHOD_SCOPED_CHECKPOINT_REPLAY,
    CorrectionPlan,
    ReconciliationEvidence,
    ReconciliationScope,
    ReconciliationScopeItem,
)
from bamboo_press_align.press_shard_combine import (
    PlatenShardAggregate,
    PressShardCombineService,
    compute_aggregate_digest,
)
from bamboo_press_align.void_outlier_fence import VoidFenceConfig, VoidOutlierFenceService


def canonical_json(payload: Mapping[str, object]) -> bytes:
    """Deterministic canonical JSON encoding used for evidence digests."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def compute_evidence_digest(content: Mapping[str, object]) -> str:
    """SHA-256 over canonical evidence content (digest field excluded by caller)."""
    return hashlib.sha256(canonical_json(content)).hexdigest()


def verify_evidence_record(record: Mapping[str, object]) -> bool:
    """Recompute and compare an evidence record's self-digest."""
    expected = str(record.get("evidence_digest", ""))
    if not expected:
        return False
    content = {k: v for k, v in record.items() if k != "evidence_digest"}
    return compute_evidence_digest(content) == expected


class LedgerReconcileService:
    """Plans scoped corrections and assures hash-chained reconciliation evidence."""

    def __init__(
        self,
        combiner: PressShardCombineService,
        scheduler_config: SchedulerConfig | None = None,
        norm_config: NormConfig | None = None,
        fence_config: VoidFenceConfig | None = None,
    ) -> None:
        self._combiner = combiner
        self._scheduler_config = scheduler_config or SchedulerConfig()
        self._norm_config = norm_config or NormConfig()
        self._fence_config = fence_config or VoidFenceConfig()

    # ------------------------------------------------------------------ scope
    def _commit_rows(self, db: Any) -> list[dict[str, Any]]:
        rows = db.list_commit_records()
        return sorted(rows, key=lambda r: (int(r["revision_id"]), str(r["batch_key"])))

    def _excluded_keys(self, rows: Sequence[Mapping[str, Any]], trigger_key: str) -> tuple[str, ...]:
        keys = {trigger_key}
        for row in rows:
            if str(row["status"]) in ("revoked",) and str(row["batch_key"]) != trigger_key:
                keys.add(str(row["batch_key"]))
        return tuple(sorted(keys))

    def _retained_rows(
        self, rows: Sequence[Mapping[str, Any]], excluded: set[str]
    ) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in rows
            if str(row["status"]) == "committed" and str(row["batch_key"]) not in excluded
        ]

    def _scope_items(
        self, db: Any, rows: Sequence[Mapping[str, Any]], excluded: Sequence[str], trigger_key: str,
        trigger_reason: str,
    ) -> tuple[ReconciliationScopeItem, ...]:
        by_key = {str(r["batch_key"]): r for r in rows}
        items: list[ReconciliationScopeItem] = []
        for key in sorted(excluded):
            row = by_key.get(key)
            if row is None:
                continue
            agg = PlatenShardAggregate.from_dict(json.loads(str(row["aggregate_json"])))
            item_reason = trigger_reason if key == trigger_key else "prior_revocation"
            items.append(
                ReconciliationScopeItem(
                    batch_key=key,
                    commit_revision=int(row["revision_id"]),
                    status=str(row["status"]),
                    reason=item_reason,
                    sample_count=int(row["sample_count"]),
                    batch_parity_digest=compute_aggregate_digest(agg),
                )
            )
        return tuple(items)

    # ------------------------------------------------------------- state rebuild
    def _extract_batch_norm(
        self, db: Any, commit_row: Mapping[str, Any]
    ) -> NormalizationSnapshot:
        """Recover one committed batch's standalone norm moments from revision deltas."""
        rec = db.get_revision(int(commit_row["revision_id"]))
        if rec.parent_revision is None:
            return rec.norm_snapshot
        parent = db.get_revision(rec.parent_revision)
        if parent.norm_snapshot.empty_tier or parent.norm_snapshot.sample_count <= 0:
            return rec.norm_snapshot
        batch_count = rec.norm_snapshot.sample_count - parent.norm_snapshot.sample_count
        if batch_count <= 0:
            return rec.norm_snapshot
        stats = tuple(
            subtract_feature_moments(
                rec.norm_snapshot.feature_stats[i],
                parent.norm_snapshot.feature_stats[i],
                self._norm_config,
            )
            for i in range(len(rec.norm_snapshot.feature_stats))
        )
        return NormalizationSnapshot(
            resin_revision=rec.norm_snapshot.resin_revision,
            sample_count=batch_count,
            feature_stats=stats,
            empty_tier=False,
        )

    def _replay_frontier(self, db: Any, retained: Sequence[Mapping[str, Any]]) -> tuple[Any, Any, NormalizationSnapshot]:
        """Replay retained commits through scheduler, fence, and moment merge."""
        scheduler = CharGradSchedulerService(self._scheduler_config)
        fence = VoidOutlierFenceService(self._fence_config)
        norm = GlueBondNormService(self._norm_config)
        baseline = norm.baseline_snapshot

        for index, row in enumerate(retained, start=1):
            agg = PlatenShardAggregate.from_dict(json.loads(str(row["aggregate_json"])))
            summary = self._combiner.summarize(agg)
            fence.evaluate_batch(summary, expected_revision=index - 1, new_revision=index, scale=self._combiner.scale)
            scheduler.apply_combined_summary(summary, expected_revision=index - 1, new_revision=index)
            batch_norm = self._extract_batch_norm(db, row)
            baseline = norm.merge_snapshots(baseline, batch_norm, index)

        return scheduler.state, fence.snapshot_state(), baseline

    def _rebuild_aggregate_digest(self, retained: Sequence[Mapping[str, Any]]) -> tuple[str, int]:
        aggregates = [
            PlatenShardAggregate.from_dict(json.loads(str(row["aggregate_json"]))) for row in retained
        ]
        if not aggregates:
            empty = self._combiner.empty_aggregate("reconciled-genesis")
            summary = self._combiner.summarize(empty)
            return summary.parity_digest, 0
        merged = self._combiner.combine_shards(aggregates, label="reconciled-retained")
        return merged.parity_digest, merged.aggregate.sample_count

    # ------------------------------------------------------------------ plan
    def build_correction(
        self, db: Any, trigger_batch_key: str, reason: str = "late_billet_revocation"
    ) -> CorrectionPlan:
        """Determine scope and build the corrected frontier for one withdrawal."""
        rows = self._commit_rows(db)
        trigger_row = next((r for r in rows if str(r["batch_key"]) == trigger_batch_key), None)
        if trigger_row is None:
            raise KeyError(f"Batch key {trigger_batch_key!r} not found")
        if str(trigger_row["status"]) != "committed":
            raise LedgerConflictError(
                f"Batch key {trigger_batch_key!r} is not currently committed "
                f"(status={trigger_row['status']})"
            )

        excluded = set(self._excluded_keys(rows, trigger_batch_key))
        retained = self._retained_rows(rows, excluded)
        correction_revision = int(db.peek_next_revision_id())
        current_head = int(db.current_revision())
        trigger_revision = int(trigger_row["revision_id"])

        scope = ReconciliationScope(
            trigger_batch_key=trigger_batch_key,
            correction_revision=correction_revision,
            method="",  # filled below once strategy is chosen
            excluded_batch_keys=tuple(sorted(excluded)),
            retained_batch_keys=tuple(str(r["batch_key"]) for r in retained),
            items=self._scope_items(db, rows, tuple(sorted(excluded)), trigger_batch_key, reason),
        )
        rebuild_digest, rebuild_count = self._rebuild_aggregate_digest(retained)

        # Exact fast path: the withdrawn commit is the current ledger head, so the
        # immutable parent checkpoint is precisely the corrected frontier.
        trigger_rec = db.get_revision(trigger_revision)
        if current_head == trigger_revision and trigger_rec.parent_revision is not None:
            parent = db.get_revision(trigger_rec.parent_revision)
            method = METHOD_FRONTIER_PARENT_RESTORE
            scope = ReconciliationScope(
                trigger_batch_key=scope.trigger_batch_key,
                correction_revision=correction_revision,
                method=method,
                excluded_batch_keys=scope.excluded_batch_keys,
                retained_batch_keys=scope.retained_batch_keys,
                items=scope.items,
            )
            checks = {
                "strategy": method,
                "parent_revision": parent.revision_id,
                "parent_parity_digest": parent.parity_digest,
                "retained_rebuild_digest": rebuild_digest,
                "parent_matches_rebuild": parent.parity_digest == rebuild_digest,
                "retained_sample_count": rebuild_count,
                "exact_checkpoint_restore": True,
            }
            return CorrectionPlan(
                scope=scope,
                method=method,
                weight_state=parent.weight_state,
                norm_snapshot=parent.norm_snapshot,
                fence_state=parent.fence_state,
                rebuilt_cumulative_digest=rebuild_digest,
                rebuilt_sample_count=rebuild_count,
                cross_checks=checks,
            )

        # General scoped replay over every still-committed batch.
        method = METHOD_SCOPED_CHECKPOINT_REPLAY
        weight_state, fence_state, norm_snapshot = self._replay_frontier(db, retained)
        scope = ReconciliationScope(
            trigger_batch_key=scope.trigger_batch_key,
            correction_revision=correction_revision,
            method=method,
            excluded_batch_keys=scope.excluded_batch_keys,
            retained_batch_keys=scope.retained_batch_keys,
            items=scope.items,
        )
        checks = {
            "strategy": method,
            "retained_commit_count": len(retained),
            "retained_rebuild_digest": rebuild_digest,
            "retained_sample_count": rebuild_count,
            "exact_checkpoint_restore": False,
        }
        return CorrectionPlan(
            scope=scope,
            method=method,
            weight_state=weight_state,
            norm_snapshot=norm_snapshot,
            fence_state=fence_state,
            rebuilt_cumulative_digest=rebuild_digest,
            rebuilt_sample_count=rebuild_count,
            cross_checks=checks,
        )

    # --------------------------------------------------------------- evidence
    def create_evidence(
        self,
        *,
        db: Any,
        correction_record: Any,
        trigger_batch_key: str,
        reason: str,
        plan: CorrectionPlan,
        before_record: Any,
        retraction_digest: str,
    ) -> ReconciliationEvidence:
        """Assemble, digest, and chain a reviewable reconciliation voucher."""
        previous = db.list_reconciliation_evidence()
        previous_digest = str(previous[-1].get("evidence_digest", "")) if previous else ""

        before = {
            "head_revision": int(before_record.revision_id),
            "head_parity_digest": str(before_record.parity_digest),
            "head_weight_digest": compute_weight_digest(before_record.weight_state),
            "head_weight_state": before_record.weight_state.to_dict(),
            "head_norm_sample_count": int(before_record.norm_snapshot.sample_count),
            "head_fence_state": before_record.fence_state.to_dict(),
        }
        after = {
            "correction_revision": int(correction_record.revision_id),
            "correction_parity_digest": str(correction_record.parity_digest),
            "correction_weight_digest": compute_weight_digest(correction_record.weight_state),
            "correction_weight_state": correction_record.weight_state.to_dict(),
            "correction_norm_sample_count": int(correction_record.norm_snapshot.sample_count),
            "correction_fence_state": correction_record.fence_state.to_dict(),
        }
        checks = dict(plan.cross_checks)
        checks.update(
            {
                "incremental_retraction_digest": retraction_digest,
                "retraction_matches_rebuild": retraction_digest == plan.rebuilt_cumulative_digest,
                "correction_digest_matches_rebuild": correction_record.parity_digest == plan.rebuilt_cumulative_digest,
                "components_corrected": list(plan.scope.items[0].components) if plan.scope.items else [],
            }
        )
        content: dict[str, object] = {
            "schema": EVIDENCE_SCHEMA,
            "correction_revision": int(correction_record.revision_id),
            "trigger_batch_key": trigger_batch_key,
            "reason": reason,
            "method": plan.method,
            "scope": plan.scope.to_dict(),
            "before": before,
            "after": after,
            "checks": checks,
            "previous_evidence_digest": previous_digest,
            "created_at_ms": int(time.time() * 1000),
        }
        content_digest = compute_evidence_digest(content)
        evidence_id = f"REC-{int(correction_record.revision_id):06d}-{content_digest[:12]}"
        # The outer digest signs the complete voucher record (including its id), so any
        # tampering with any field is detected by verify_evidence_record.
        signed_record = dict(content)
        signed_record["evidence_id"] = evidence_id
        digest = compute_evidence_digest(signed_record)
        return ReconciliationEvidence(
            evidence_id=evidence_id,
            schema=EVIDENCE_SCHEMA,
            correction_revision=int(correction_record.revision_id),
            trigger_batch_key=trigger_batch_key,
            reason=reason,
            method=plan.method,
            scope=content["scope"],  # type: ignore[arg-type]
            before=before,
            after=after,
            checks=checks,
            previous_evidence_digest=previous_digest,
            evidence_digest=digest,
            created_at_ms=content["created_at_ms"],  # type: ignore[arg-type]
        )

    @staticmethod
    def verify_chain(records: Sequence[Mapping[str, object]]) -> bool:
        """Verify every self-digest and the hash chain linkage."""
        previous_digest = ""
        for record in records:
            if not verify_evidence_record(record):
                return False
            if str(record.get("previous_evidence_digest", "")) != previous_digest:
                return False
            previous_digest = str(record.get("evidence_digest", ""))
        return True
