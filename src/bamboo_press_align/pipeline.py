"""End-to-end orchestration pipeline for multi-daylight bamboo hot-press alignment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from bamboo_press_align.char_grad_scheduler import (
    CharGradSchedulerService,
    SchedulerConfig,
    compute_weight_digest,
)
from bamboo_press_align.glue_bond_norm import GlueBondNormService, NormConfig
from bamboo_press_align.ledger_reconcile import LedgerReconcileService
from bamboo_press_align.lamination_wal_db import (
    LaminationWalDbService,
    LedgerConfig,
    LedgerConflictError,
    RevisionRecord,
)
from bamboo_press_align.platen_batch_intake import (
    IntakePolicy,
    PlatenBatchIntakeService,
    PlatenReading,
    parse_platen_reading,
)
from bamboo_press_align.press_shard_combine import (
    PlatenShardAggregate,
    PressShardCombineService,
    ShardCombineConfig,
    compute_aggregate_digest,
)
from bamboo_press_align.void_outlier_fence import VoidFenceConfig, VoidOutlierFenceService


def load_default_config(config_path: Path | None = None) -> dict[str, object]:
    """Load default JSON configuration from config/defaults.json if present."""
    candidate = config_path or (Path(__file__).resolve().parents[2] / "config" / "defaults.json")
    return dict(json.loads(candidate.read_text(encoding="utf-8"))) if candidate.is_file() else {}


class BambooPressPipeline:
    """Coordinates intake, shifted normalization, fixed-point reduction, scheduling, fencing, and WAL."""

    def __init__(self, db_path: str = ":memory:", config: Mapping[str, object] | None = None) -> None:
        cfg = dict(config) if config is not None else load_default_config()
        ic = dict(cfg.get("intake", {}))  # type: ignore[arg-type]
        nc = dict(cfg.get("normalization", {}))  # type: ignore[arg-type]
        cc = dict(cfg.get("shard_combine", {}))  # type: ignore[arg-type]
        sc = dict(cfg.get("scheduler", {}))  # type: ignore[arg-type]
        fc = dict(cfg.get("void_fence", {}))  # type: ignore[arg-type]
        lc = dict(cfg.get("ledger", {}))  # type: ignore[arg-type]

        self._intake = PlatenBatchIntakeService(
            IntakePolicy(int(ic.get("shard_count", 4)), allow_duplicate_billets=bool(ic.get("allow_duplicate_billets", False)))
        )
        norm_config = NormConfig(int(nc.get("decimal_precision", 34)), float(nc.get("variance_floor", 1e-12)))
        self._norm = GlueBondNormService(norm_config)
        combine_config = ShardCombineConfig(int(cc.get("fixed_scale_exp", 11)))
        self._combiner = PressShardCombineService(combine_config)
        scheduler_config = SchedulerConfig(
            base_lr=float(sc.get("base_lr", 0.05)),
            momentum=float(sc.get("momentum", 0.7)),
            curing_decay=float(sc.get("curing_decay", 0.08)),
            max_grad_norm=float(sc.get("max_grad_norm", 4.0)),
            l2_regularization=float(sc.get("l2_regularization", 0.001)),
        )
        self._scheduler = CharGradSchedulerService(scheduler_config)
        fence_config = VoidFenceConfig(
            quarantine_z_threshold=float(fc.get("quarantine_z_threshold", 3.5)),
            drift_warning_threshold=float(fc.get("drift_warning_threshold", 2.2)),
            min_baseline_samples=int(fc.get("min_baseline_samples", 4)),
            temperature_scale=float(fc.get("temperature_scale", 1.0)),
        )
        self._fence = VoidOutlierFenceService(fence_config)
        self._reconciler = LedgerReconcileService(
            self._combiner,
            scheduler_config=scheduler_config,
            norm_config=norm_config,
            fence_config=fence_config,
        )
        resolved_db = db_path or str(lc.get("db_path", ":memory:"))
        self._db = LaminationWalDbService(LedgerConfig(resolved_db, int(lc.get("busy_timeout_ms", 5000))))

        empty_agg = self._combiner.empty_aggregate("genesis")
        head = self._db.initialize_genesis(
            self._scheduler.state, self._norm.baseline_snapshot, self._fence.snapshot_state(),
            empty_agg, self._combiner.summarize(empty_agg).parity_digest,
        )
        self._sync_modules_from_record(head)

    def _sync_modules_from_record(self, record: RevisionRecord) -> None:
        self._norm.reset_for_revision(record.revision_id, record.norm_snapshot)
        self._scheduler.rollback_to_state(record.weight_state)
        self._fence.restore_state(record.fence_state)

    def close(self) -> None:
        self._db.close()

    def _replay_receipt(self, row: Mapping[str, object]) -> dict[str, object]:
        """Echo the exact first-issue receipt for an idempotent batch replay."""
        receipt_json = row.get("receipt_json")
        if isinstance(receipt_json, str) and receipt_json:
            stored = json.loads(receipt_json)
            if isinstance(stored, dict):
                stored["replayed"] = True
                return stored
        # Fallback for commits written directly through the ledger service (no pipeline receipt).
        revision_id = int(row["revision_id"])  # type: ignore[index]
        record = self._db.get_revision(revision_id)
        aggregate = PlatenShardAggregate.from_dict(json.loads(str(row["aggregate_json"])))  # type: ignore[index]
        return {
            "batch_key": str(row["batch_key"]),
            "revision_id": revision_id,
            "replayed": True,
            "valid_samples": int(row["sample_count"]),  # type: ignore[index]
            "rejected_samples": 0,
            "batch_parity_digest": compute_aggregate_digest(aggregate),
            "cumulative_parity_digest": str(row["parity_digest"]),  # type: ignore[index]
            "weight_digest": compute_weight_digest(record.weight_state),
            "updated_weights": list(record.weight_state.weights),
            "drift_status": "replayed",
            "quarantined_bays": [q.press_bay for q in record.fence_state.quarantined_bays],
        }

    def ingest_batch(
        self,
        batch_key: str,
        readings: Iterable[PlatenReading | Mapping[str, object]],
        expected_revision: int | None = None,
        causal_cutoff_ts_ms: int | None = None,
    ) -> dict[str, object]:
        """Run full aligned ingestion, drift gating, lookahead update, and WAL commit."""
        typed = [r if isinstance(r, PlatenReading) else parse_platen_reading(r) for r in readings]
        intake_res = self._intake.ingest(typed, causal_cutoff_ts_ms=causal_cutoff_ts_ms)
        if not intake_res.valid_readings:
            raise ValueError("No valid finite non-spacer platen readings remained after intake filtering")

        # Idempotent replay fast path: a known batch_key with the identical payload digest
        # always echoes its original receipt, independent of later revocations/rollbacks or
        # out-of-order replay. No module state is mutated and no new revision is minted.
        existing_row = self._db.get_commit_row(batch_key)
        if existing_row is not None:
            if str(existing_row["payload_digest"]) != intake_res.canonical_digest:
                raise LedgerConflictError(
                    f"Batch key {batch_key!r} already committed with a different payload digest"
                )
            return self._replay_receipt(existing_row)

        head_rev = self._db.current_revision()
        exp_rev = head_rev if expected_revision is None else int(expected_revision)
        head_rec = self._db.get_revision(head_rev)
        next_rev = head_rev + 1

        batch_norm = self._norm.fit_snapshot(intake_res.valid_readings, resin_revision=next_rev)
        merged_norm = self._norm.merge_snapshots(head_rec.norm_snapshot, batch_norm, next_rev)
        probe_weights = self._scheduler.lookahead_weights()

        shard_aggs = [
            self._combiner.reduce_rows(
                self._norm.transform_readings(intake_res.shard_map[sid], merged_norm),
                probe_weights, f"shard-{sid}",
            )
            for sid in sorted(intake_res.shard_map) if intake_res.shard_map[sid]
        ]
        batch_sum = self._combiner.combine_shards(shard_aggs, label=batch_key)
        cum_sum = self._combiner.combine_shards([head_rec.cumulative_aggregate, batch_sum.aggregate], f"rev-{next_rev}")

        try:
            fence_dec = self._fence.evaluate_batch(batch_sum, head_rev, next_rev, self._combiner.scale)
            step_res = self._scheduler.apply_combined_summary(batch_sum, head_rev, next_rev)
            self._norm.update_baseline(batch_norm)
            receipt = self._db.commit_batch(
                batch_key, exp_rev, intake_res.canonical_digest, batch_sum.aggregate, cum_sum.aggregate,
                cum_sum.parity_digest, self._scheduler.state, self._norm.baseline_snapshot, self._fence.snapshot_state(),
            )
            sync_rev = self._db.current_revision() if receipt.replayed else receipt.revision_id
            self._sync_modules_from_record(self._db.get_revision(sync_rev))
        except Exception:
            self._sync_modules_from_record(head_rec)
            raise

        response: dict[str, object] = {
            "batch_key": receipt.batch_key,
            "revision_id": receipt.revision_id,
            "replayed": receipt.replayed,
            "valid_samples": len(intake_res.valid_readings),
            "rejected_samples": len(intake_res.rejected),
            "batch_parity_digest": batch_sum.parity_digest,
            "cumulative_parity_digest": cum_sum.parity_digest,
            "weight_digest": step_res.weight_digest,
            "updated_weights": list(self._scheduler.state.weights),
            "drift_status": fence_dec.status,
            "quarantined_bays": [q.press_bay for q in self._fence.snapshot_state().quarantined_bays],
        }
        # Freeze the exact first-issue receipt so later out-of-order replays return it verbatim.
        self._db.save_commit_receipt(batch_key, response)
        return response

    def revoke_batch(
        self, batch_key: str, reason: str = "late_billet_revocation", expected_revision: int | None = None
    ) -> dict[str, object]:
        """Withdraw a sampled faulty batch and post a system-scoped, evidence-backed correction.

        The exact integer aggregate delta is retracted (account correction) while the
        scheduler weights/velocity, normalization moments, and void-fence state are rebuilt
        over the remaining committed scope. Historical revisions and receipts are untouched;
        one correction revision plus a hash-chained reconciliation voucher are persisted.
        """
        head_rev = self._db.current_revision()
        exp_rev = head_rev if expected_revision is None else int(expected_revision)
        head_rec = self._db.get_revision(head_rev)
        row = self._db.get_commit_row(batch_key)
        if row is None:
            raise KeyError(f"Batch key {batch_key!r} not found")
        if str(row["status"]) != "committed":
            raise LedgerConflictError(
                f"Batch key {batch_key!r} is not currently committed (status={row['status']})"
            )
        batch_agg = PlatenShardAggregate.from_dict(json.loads(str(row["aggregate_json"])))

        plan = self._reconciler.build_correction(self._db, batch_key, reason=reason)
        delta = self._combiner.build_retraction_delta(batch_key, batch_agg, reason=reason)
        updated_sum = self._combiner.apply_retraction_delta(head_rec.cumulative_aggregate, delta)

        receipt = self._db.record_revocation(
            batch_key, exp_rev, reason, updated_sum.aggregate, updated_sum.parity_digest,
            plan.weight_state,  # type: ignore[arg-type]
            plan.norm_snapshot,  # type: ignore[arg-type]
            plan.fence_state,  # type: ignore[arg-type]
        )
        correction_rec = self._db.get_revision(receipt.revoked_at_revision)
        evidence = self._reconciler.create_evidence(
            db=self._db,
            correction_record=correction_rec,
            trigger_batch_key=batch_key,
            reason=reason,
            plan=plan,
            before_record=head_rec,
            retraction_digest=updated_sum.parity_digest,
        )
        self._db.insert_reconciliation_evidence(evidence.to_dict())
        self._sync_modules_from_record(correction_rec)
        evidence_dict = evidence.to_dict()
        return {
            "batch_key": receipt.batch_key,
            "revoked_at_revision": receipt.revoked_at_revision,
            "retracted_samples": receipt.retracted_samples,
            "updated_parity_digest": receipt.updated_parity_digest,
            "reason": receipt.reason,
            "correction_method": plan.method,
            "correction_scope": plan.scope.to_dict(),
            "reconciliation_evidence": evidence_dict,
            "reconciliation": evidence_dict,
        }

    # Descriptive aliases for the withdrawal-correction entry point.
    def reconcile_batch(
        self, batch_key: str, reason: str = "sampling_inspection_withdrawal",
        expected_revision: int | None = None,
    ) -> dict[str, object]:
        """Withdraw a faulty batch and run the system-scoped reconciliation correction."""
        return self.revoke_batch(batch_key, reason=reason, expected_revision=expected_revision)

    def withdraw_batch(
        self, batch_key: str, reason: str = "sampling_inspection_withdrawal",
        expected_revision: int | None = None,
    ) -> dict[str, object]:
        """Alias for :meth:`revoke_batch` describing the QA sampling withdrawal action."""
        return self.revoke_batch(batch_key, reason=reason, expected_revision=expected_revision)

    def list_reconciliation_evidence(self) -> list[dict[str, object]]:
        """Return all persisted reconciliation vouchers in chain order."""
        return self._db.list_reconciliation_evidence()

    def get_reconciliation_report(self) -> dict[str, object]:
        """Return reviewable reconciliation evidence plus hash-chain verification."""
        evidence = self._db.list_reconciliation_evidence()
        return {
            "evidence_count": len(evidence),
            "chain_valid": LedgerReconcileService.verify_chain(evidence),
            "evidence": evidence,
        }

    def reconcile(self) -> dict[str, object]:
        """System-determined reconciliation overview: scope vouchers and chain status."""
        return self.get_reconciliation_report()

    def predict_shear(
        self,
        readings: Iterable[PlatenReading | Mapping[str, object]],
        snapshot: object | None = None,
        weights: tuple[float, float, float, float, float] | Sequence[float] | None = None,
    ) -> list[float]:
        """Forward dry-wet shear bond-strength predictions for platen readings."""
        typed = [r if isinstance(r, PlatenReading) else parse_platen_reading(r) for r in readings]
        ref_snapshot = snapshot if snapshot is not None else self._norm.baseline_snapshot
        w = tuple(weights) if weights is not None else self._scheduler.state.weights
        rows = self._norm.transform_readings(typed, ref_snapshot)  # type: ignore[arg-type]
        return [
            float(w[4] + sum(float(w[i]) * row.normalized_features[i] for i in range(4)))
            for row in rows
        ]

    def rollback_revision(self, target_revision: int, reason: str = "operator_rollback") -> dict[str, object]:
        """Roll back SQLite WAL head and atomically fence/reset norm, scheduler, and void fence."""
        receipt = self._db.rollback_to_revision(target_revision=target_revision, reason=reason)
        self._sync_modules_from_record(receipt.restored_record)
        return {
            "previous_revision": receipt.previous_revision,
            "restored_revision": receipt.restored_revision,
            "rolled_back_commit_count": receipt.rolled_back_commit_count,
            "reason": receipt.reason,
            "restored_weights": list(self._scheduler.state.weights),
            "active_quarantined_bays": [q.press_bay for q in self._fence.snapshot_state().quarantined_bays],
            "parity_digest": receipt.restored_record.parity_digest,
        }

    def get_state(self) -> dict[str, object]:
        """Return current durable ledger head, model parameters, drift fence, and commit history."""
        head_rev = self._db.current_revision()
        rec = self._db.get_revision(head_rev)
        commits = self._db.list_commits()
        evidence = self._db.list_reconciliation_evidence()
        latest_evidence = evidence[-1] if evidence else None
        return {
            "current_revision": head_rev,
            "journal_mode": self._db.journal_mode(),
            "weight_state": self._scheduler.state.to_dict(),
            "staged_buffer": {
                "staged_batches": self._scheduler.staged_buffer().staged_batches,
                "sample_count": self._scheduler.staged_buffer().sample_count,
            },
            "normalization": self._norm.baseline_snapshot.to_dict(),
            "void_fence": self._fence.snapshot_state().to_dict(),
            "cumulative_sample_count": rec.cumulative_aggregate.sample_count,
            "parity_digest": rec.parity_digest,
            "commit_count": len(commits),
            "commits": commits,
            "reconciliation_report": self.get_reconciliation_report(),
            "reconciliation": {
                "evidence_count": len(evidence),
                "chain_valid": LedgerReconcileService.verify_chain(evidence),
                "latest_evidence_digest": (
                    str(latest_evidence["evidence_digest"]) if latest_evidence else None
                ),
                "latest_correction_revision": (
                    int(latest_evidence["correction_revision"]) if latest_evidence else None
                ),
            },
        }
