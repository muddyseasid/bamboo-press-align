"""Unit tests for lamination_wal_db SQLite WAL persistence, locking, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from bamboo_press_align.char_grad_scheduler import CharGradSchedulerService
from bamboo_press_align.glue_bond_norm import GlueBondNormService, NormalizedPlatenRow
from bamboo_press_align.lamination_wal_db import (
    LaminationWalDbService,
    LedgerConfig,
    LedgerConflictError,
    OptimisticLockError,
)
from bamboo_press_align.press_shard_combine import PressShardCombineService
from bamboo_press_align.void_outlier_fence import VoidOutlierFenceService


class TestLaminationWalDb(unittest.TestCase):
    def _init_services(self, db_path: str = ":memory:") -> tuple[
        LaminationWalDbService,
        GlueBondNormService,
        PressShardCombineService,
        CharGradSchedulerService,
        VoidOutlierFenceService,
    ]:
        norm = GlueBondNormService()
        combiner = PressShardCombineService()
        sched = CharGradSchedulerService()
        fence = VoidOutlierFenceService()
        db = LaminationWalDbService(LedgerConfig(db_path=db_path))
        empty = combiner.empty_aggregate("genesis")
        db.initialize_genesis(
            weight_state=sched.state,
            norm_snapshot=norm.baseline_snapshot,
            fence_state=fence.snapshot_state(),
            empty_aggregate=empty,
            parity_digest=combiner.summarize(empty).parity_digest,
        )
        return db, norm, combiner, sched, fence

    def _agg(self, combiner: PressShardCombineService, seed_bias: float) -> object:
        rows = [
            NormalizedPlatenRow("BAY-A", 1, f"B-{seed_bias}", 1000, 1, (0.2, -0.1, 0.3, -0.2), 12.0 + seed_bias)
        ]
        return combiner.reduce_rows(rows, (0.8, 0.5, 0.4, -0.5, 12.0), f"agg-{seed_bias}")

    def test_wal_journal_mode_enabled_on_file_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "lamination.sqlite3")
            db, _, _, _, _ = self._init_services(db_file)
            try:
                self.assertEqual(db.journal_mode(), "wal")
                self.assertEqual(db.current_revision(), 0)
            finally:
                db.close()

    def test_idempotent_batch_key_replay_and_digest_conflict(self) -> None:
        db, norm, combiner, sched, fence = self._init_services()
        try:
            agg = self._agg(combiner, 0.5)
            summ = combiner.summarize(agg)
            rec1 = db.commit_batch(
                "key-001", 0, "payload-abc", agg, agg, summ.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            self.assertFalse(rec1.replayed)
            self.assertEqual(rec1.revision_id, 1)

            replay = db.commit_batch(
                "key-001", 0, "payload-abc", agg, agg, summ.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            self.assertTrue(replay.replayed)
            self.assertEqual(replay.revision_id, 1)
            self.assertEqual(db.current_revision(), 1)

            with self.assertRaises(LedgerConflictError):
                db.commit_batch(
                    "key-001", 1, "payload-DIFFERENT", agg, agg, summ.parity_digest,
                    sched.state, norm.baseline_snapshot, fence.snapshot_state(),
                )
        finally:
            db.close()

    def test_optimistic_lock_rejects_stale_expected_revision(self) -> None:
        db, norm, combiner, sched, fence = self._init_services()
        try:
            agg = self._agg(combiner, 0.2)
            summ = combiner.summarize(agg)
            db.commit_batch(
                "k1", 0, "p1", agg, agg, summ.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            with self.assertRaises(OptimisticLockError):
                db.commit_batch(
                    "k2", 0, "p2", agg, agg, summ.parity_digest,
                    sched.state, norm.baseline_snapshot, fence.snapshot_state(),
                )
        finally:
            db.close()

    def test_late_batch_revocation_marks_revoked_and_advances_revision(self) -> None:
        db, norm, combiner, sched, fence = self._init_services()
        try:
            agg1 = self._agg(combiner, 0.3)
            agg2 = self._agg(combiner, 0.7)
            sum1 = combiner.summarize(agg1)
            sum12 = combiner.combine_shards([agg1, agg2])
            db.commit_batch(
                "b1", 0, "p1", agg1, agg1, sum1.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            db.commit_batch(
                "b2", 1, "p2", agg2, sum12.aggregate, sum12.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            rev = db.record_revocation(
                "b2", 2, "sensor_recalibration", agg1, sum1.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            self.assertEqual(rev.revoked_at_revision, 3)
            self.assertEqual(rev.updated_parity_digest, sum1.parity_digest)
            _, status, _ = db.get_commit_aggregate("b2")
            self.assertEqual(status, "revoked")
        finally:
            db.close()

    def test_rollback_restores_target_revision_and_marks_superseded_commits(self) -> None:
        db, norm, combiner, sched, fence = self._init_services()
        try:
            agg1 = self._agg(combiner, 0.1)
            agg2 = self._agg(combiner, 0.9)
            sum1 = combiner.summarize(agg1)
            sum12 = combiner.combine_shards([agg1, agg2])
            db.commit_batch(
                "b1", 0, "p1", agg1, agg1, sum1.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            db.commit_batch(
                "b2", 1, "p2", agg2, sum12.aggregate, sum12.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            rb = db.rollback_to_revision(1, reason="defect_detected")
            self.assertEqual(rb.previous_revision, 2)
            self.assertEqual(rb.restored_revision, 1)
            self.assertEqual(rb.rolled_back_commit_count, 1)
            self.assertEqual(db.current_revision(), 1)
            _, status_b2, _ = db.get_commit_aggregate("b2")
            self.assertEqual(status_b2, "rolled_back")
        finally:
            db.close()

    def test_rollback_rejects_unknown_or_future_revision(self) -> None:
        db, _, _, _, _ = self._init_services()
        try:
            with self.assertRaises(KeyError):
                db.rollback_to_revision(99)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
