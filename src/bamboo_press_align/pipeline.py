"""End-to-end orchestration pipeline for multi-daylight bamboo hot-press alignment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

from bamboo_press_align.char_grad_scheduler import CharGradSchedulerService, SchedulerConfig
from bamboo_press_align.glue_bond_norm import GlueBondNormService, NormConfig
from bamboo_press_align.lamination_wal_db import LaminationWalDbService, LedgerConfig, RevisionRecord
from bamboo_press_align.platen_batch_intake import (
    IntakePolicy,
    PlatenBatchIntakeService,
    PlatenReading,
    parse_platen_reading,
)
from bamboo_press_align.press_shard_combine import PressShardCombineService, ShardCombineConfig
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
        self._norm = GlueBondNormService(
            NormConfig(int(nc.get("decimal_precision", 34)), float(nc.get("variance_floor", 1e-12)))
        )
        self._combiner = PressShardCombineService(ShardCombineConfig(int(cc.get("fixed_scale_exp", 11))))
        self._scheduler = CharGradSchedulerService(
            SchedulerConfig(
                base_lr=float(sc.get("base_lr", 0.05)),
                momentum=float(sc.get("momentum", 0.7)),
                curing_decay=float(sc.get("curing_decay", 0.08)),
                max_grad_norm=float(sc.get("max_grad_norm", 4.0)),
                l2_regularization=float(sc.get("l2_regularization", 0.001)),
            )
        )
        self._fence = VoidOutlierFenceService(
            VoidFenceConfig(
                quarantine_z_threshold=float(fc.get("quarantine_z_threshold", 3.5)),
                drift_warning_threshold=float(fc.get("drift_warning_threshold", 2.2)),
                min_baseline_samples=int(fc.get("min_baseline_samples", 4)),
                temperature_scale=float(fc.get("temperature_scale", 1.0)),
            )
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

        return {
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

    def revoke_batch(
        self, batch_key: str, reason: str = "late_billet_revocation", expected_revision: int | None = None
    ) -> dict[str, object]:
        """Retract a committed batch's exact fixed-point contribution and record revocation."""
        head_rev = self._db.current_revision()
        exp_rev = head_rev if expected_revision is None else int(expected_revision)
        head_rec = self._db.get_revision(head_rev)
        batch_agg, _, _ = self._db.get_commit_aggregate(batch_key)
        delta = self._combiner.build_retraction_delta(batch_key, batch_agg, reason=reason)
        updated_sum = self._combiner.apply_retraction_delta(head_rec.cumulative_aggregate, delta)
        receipt = self._db.record_revocation(
            batch_key, exp_rev, reason, updated_sum.aggregate, updated_sum.parity_digest,
            head_rec.weight_state, head_rec.norm_snapshot, head_rec.fence_state,
        )
        self._sync_modules_from_record(self._db.get_revision(receipt.revoked_at_revision))
        return {
            "batch_key": receipt.batch_key,
            "revoked_at_revision": receipt.revoked_at_revision,
            "retracted_samples": receipt.retracted_samples,
            "updated_parity_digest": receipt.updated_parity_digest,
            "reason": receipt.reason,
        }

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
        }
