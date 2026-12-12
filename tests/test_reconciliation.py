"""Regression tests for sampled-batch withdrawal reconciliation, receipt parity, and limits.

These tests lock the acceptance behavior described in the withdrawal incident:

* after a delaminated batch is withdrawn through the existing revoke/submit entries,
  newly pressed batches match a clean counterfactual that never ingested the batch;
* out-of-order replays of old batches echo the exact initial receipts;
* correction scope is system-determined and every correction leaves hash-chained,
  independently verifiable reconciliation evidence;
* thousand-billet computation stays within conservative time/memory bounds.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
import tracemalloc
import unittest
from pathlib import Path

from bamboo_press_align.cli import main as cli_main
from bamboo_press_align.http_api import PressApiDispatcher
from bamboo_press_align.ledger_reconcile import LedgerReconcileService, verify_evidence_record
from bamboo_press_align.pipeline import BambooPressPipeline
from bamboo_press_align.press_replay_audit import (
    PressReplayAuditService,
    generate_delamination_readings,
    generate_press_readings,
)


def _fields_except_replay(receipt: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in receipt.items() if key != "replayed"}


class TestWithdrawalReconciliation(unittest.TestCase):
    def test_head_withdrawal_makes_new_press_match_clean_counterfactual(self) -> None:
        clean = BambooPressPipeline(db_path=":memory:")
        corrected = BambooPressPipeline(db_path=":memory:")
        try:
            good_1 = generate_press_readings(count=12, seed=101)
            delam = generate_delamination_readings(count=12, seed=999)
            new_press = generate_press_readings(count=12, seed=303)

            clean.ingest_batch("good-1", good_1, expected_revision=0)
            clean_new = clean.ingest_batch("new-press", new_press, expected_revision=1)
            clean_weights = list(clean_new["updated_weights"])  # type: ignore[index]
            clean_preds = clean.predict_shear(new_press)

            corrected.ingest_batch("good-1", good_1, expected_revision=0)
            bad_receipt = corrected.ingest_batch("delam-batch", delam, expected_revision=1)
            self.assertEqual(bad_receipt["revision_id"], 2)

            withdrawal = corrected.revoke_batch(
                "delam-batch", reason="sampling_inspection_withdrawal"
            )
            self.assertEqual(withdrawal["revoked_at_revision"], 3)
            self.assertEqual(
                withdrawal["correction_method"], "frontier_parent_checkpoint_restore"
            )
            evidence = withdrawal["reconciliation_evidence"]
            self.assertTrue(evidence["checks"]["retraction_matches_rebuild"])
            self.assertTrue(evidence["checks"]["correction_digest_matches_rebuild"])
            self.assertTrue(evidence["checks"]["parent_matches_rebuild"])

            # The post-withdrawal submission entry must not hit a stale revision fence.
            new_receipt = corrected.ingest_batch(
                "new-press", new_press, expected_revision=withdrawal["revoked_at_revision"]
            )
            corrected_weights = list(new_receipt["updated_weights"])  # type: ignore[index]

            self.assertEqual(corrected_weights, clean_weights)
            self.assertEqual(
                new_receipt["batch_parity_digest"], clean_new["batch_parity_digest"]
            )
            self.assertEqual(
                new_receipt["cumulative_parity_digest"], clean_new["cumulative_parity_digest"]
            )
            self.assertEqual(new_receipt["drift_status"], clean_new["drift_status"])

            corrected_preds = corrected.predict_shear(new_press)
            self.assertEqual(len(corrected_preds), len(clean_preds))
            self.assertLess(
                max(abs(a - b) for a, b in zip(corrected_preds, clean_preds)), 1e-12
            )

            # The revoked batch's exact contribution is gone from the account count/digest.
            state = corrected.get_state()
            self.assertEqual(state["cumulative_sample_count"], 12 + 12)
            self.assertTrue(state["reconciliation"]["chain_valid"])  # type: ignore[index]
        finally:
            clean.close()
            corrected.close()

    def test_revocation_then_ingest_does_not_raise_fence_error_without_expected(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            pipe.ingest_batch("g", generate_press_readings(8, seed=1), expected_revision=0)
            pipe.ingest_batch("bad", generate_delamination_readings(8, seed=2), expected_revision=1)
            pipe.revoke_batch("bad", reason="qa")
            # No explicit expected_revision: the pipeline follows the durable head.
            result = pipe.ingest_batch("after", generate_press_readings(8, seed=3))
            self.assertEqual(result["revision_id"], 4)
            self.assertFalse(result["replayed"])
        finally:
            pipe.close()

    def test_shuffled_old_batch_replays_echo_initial_receipts(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            batches = {
                "old-good-1": generate_press_readings(count=12, seed=101),
                "old-good-2": generate_press_readings(count=12, seed=202),
                "delam-batch": generate_delamination_readings(count=12, seed=999),
            }
            first = {
                "old-good-1": pipe.ingest_batch("old-good-1", batches["old-good-1"], expected_revision=0),
                "old-good-2": pipe.ingest_batch("old-good-2", batches["old-good-2"], expected_revision=1),
                "delam-batch": pipe.ingest_batch("delam-batch", batches["delam-batch"], expected_revision=2),
            }
            pipe.revoke_batch("delam-batch", reason="sampling_withdrawal")
            head_after_revoke = pipe.get_state()["current_revision"]

            import random

            order = ["old-good-2", "delam-batch", "old-good-1"]
            random.Random(7).shuffle(order)
            for key in order:
                replay = pipe.ingest_batch(key, batches[key])  # out-of-order, no expected rev
                self.assertTrue(replay["replayed"], key)
                self.assertEqual(
                    _fields_except_replay(replay), _fields_except_replay(first[key]), key
                )

            # Replays mint no revisions and leave the head untouched.
            self.assertEqual(pipe.get_state()["current_revision"], head_after_revoke)
            commits = {row["batch_key"]: row["status"] for row in pipe.get_state()["commits"]}
            self.assertEqual(commits["delam-batch"], "revoked")
            self.assertEqual(commits["old-good-1"], "committed")
            self.assertEqual(commits["old-good-2"], "committed")
        finally:
            pipe.close()

    def test_replay_same_key_different_payload_conflicts(self) -> None:
        from bamboo_press_align.lamination_wal_db import LedgerConflictError

        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            readings = generate_press_readings(8, seed=10)
            pipe.ingest_batch("key", readings, expected_revision=0)
            mutated = [dict(r.to_dict()) for r in readings]
            mutated[0]["target_shear_mpa"] = 0.01
            with self.assertRaises(LedgerConflictError):
                pipe.ingest_batch("key", mutated)
        finally:
            pipe.close()

    def test_buried_batch_revocation_uses_scoped_replay_and_evidence(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            pipe.ingest_batch("g1", generate_press_readings(8, seed=101), expected_revision=0)
            pipe.ingest_batch("bad", generate_delamination_readings(8, seed=999), expected_revision=1)
            pipe.ingest_batch("g2", generate_press_readings(8, seed=202), expected_revision=2)
            withdrawal = pipe.revoke_batch("bad", reason="line_sampling_recall")
            self.assertEqual(withdrawal["correction_method"], "scoped_checkpoint_replay")
            scope = withdrawal["correction_scope"]
            self.assertEqual(scope["excluded_batch_keys"], ["bad"])
            self.assertEqual(scope["retained_batch_keys"], ["g1", "g2"])
            evidence = withdrawal["reconciliation_evidence"]
            self.assertTrue(evidence["checks"]["retraction_matches_rebuild"])
            self.assertTrue(verify_evidence_record(evidence))

            report = pipe.get_reconciliation_report()
            self.assertEqual(report["evidence_count"], 1)
            self.assertTrue(report["chain_valid"])

            # New production after a buried-batch correction remains fenced and usable.
            result = pipe.ingest_batch("g3", generate_press_readings(8, seed=303))
            self.assertEqual(result["revision_id"], 5)
        finally:
            pipe.close()

    def test_evidence_chain_links_and_detects_tampering(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            pipe.ingest_batch("a", generate_press_readings(6, seed=1), expected_revision=0)
            pipe.ingest_batch("b", generate_delamination_readings(6, seed=2), expected_revision=1)
            pipe.revoke_batch("b", reason="first_recall")
            pipe.ingest_batch("c", generate_press_readings(6, seed=3), expected_revision=3)
            pipe.ingest_batch("d", generate_delamination_readings(6, seed=4), expected_revision=4)
            pipe.revoke_batch("d", reason="second_recall")

            report = pipe.get_reconciliation_report()
            records = report["evidence"]
            self.assertEqual(len(records), 2)
            self.assertTrue(LedgerReconcileService.verify_chain(records))
            self.assertEqual(
                records[1]["previous_evidence_digest"], records[0]["evidence_digest"]
            )
            tampered = dict(records[0])
            tampered["reason"] = "rewritten_after_the_fact"
            self.assertFalse(LedgerReconcileService.verify_chain([tampered, records[1]]))
        finally:
            pipe.close()

    def test_rollback_then_identical_replay_still_returns_initial_receipt(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            first_a = pipe.ingest_batch("ra", generate_press_readings(8, seed=11), expected_revision=0)
            first_b = pipe.ingest_batch("rb", generate_press_readings(8, seed=22), expected_revision=1)
            rollback = pipe.rollback_revision(1, reason="withdraw_defect_line")
            self.assertEqual(rollback["restored_revision"], 1)
            self.assertEqual(rollback["rolled_back_commit_count"], 1)

            replay_b = pipe.ingest_batch("rb", generate_press_readings(8, seed=22))
            self.assertTrue(replay_b["replayed"])
            self.assertEqual(
                _fields_except_replay(replay_b), _fields_except_replay(first_b)
            )
            # The still-active earlier batch also replays identically.
            replay_a = pipe.ingest_batch("ra", generate_press_readings(8, seed=11))
            self.assertEqual(
                _fields_except_replay(replay_a), _fields_except_replay(first_a)
            )
        finally:
            pipe.close()


class TestReconciliationHttpAndCli(unittest.TestCase):
    def test_http_revoke_and_reconciliation_routes(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            dispatcher = PressApiDispatcher(pipe)
            good = [r.to_dict() for r in generate_press_readings(8, seed=77)]
            bad = [r.to_dict() for r in generate_delamination_readings(8, seed=88)]

            code, first = dispatcher.dispatch(
                "POST", "/api/v1/platen/batches",
                {"batch_key": "h1", "expected_revision": 0, "readings": good},
            )
            self.assertEqual(code, 200)
            code, _ = dispatcher.dispatch(
                "POST", "/api/v1/platen/batches",
                {"batch_key": "hb", "expected_revision": 1, "readings": bad},
            )
            self.assertEqual(code, 200)

            code, revoked = dispatcher.dispatch(
                "POST", "/api/v1/platen/revoke",
                {"batch_key": "hb", "reason": "sampling_withdrawal"},
            )
            self.assertEqual(code, 200)
            self.assertIn("reconciliation_evidence", revoked)

            code, report = dispatcher.dispatch("GET", "/api/v1/platen/reconciliation")
            self.assertEqual(code, 200)
            self.assertTrue(report["chain_valid"])
            self.assertEqual(report["evidence_count"], 1)

            code, replay = dispatcher.dispatch(
                "POST", "/api/v1/platen/batches", {"batch_key": "h1", "readings": good}
            )
            self.assertEqual(code, 200)
            self.assertTrue(replay["replayed"])
            self.assertEqual(replay["cumulative_parity_digest"], first["cumulative_parity_digest"])

            code, missing = dispatcher.dispatch(
                "POST", "/api/v1/platen/revoke", {"batch_key": "nope"}
            )
            self.assertEqual(code, 400)
            self.assertIn("error", missing)

            code, routes = dispatcher.dispatch("GET", "/routes")
            paths = {route["path"] for route in routes["routes"]}  # type: ignore[index]
            self.assertIn("/api/v1/platen/revoke", paths)
            self.assertIn("/api/v1/platen/reconciliation", paths)
        finally:
            pipe.close()

    def test_cli_reconcile_drill_passes_and_writes_evidence_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "reconciliation-report.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli_main(["reconcile", "--items", "200", "--out", str(out_path)])
            self.assertEqual(code, 0)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["weight_max_abs_diff"], 0.0)
            self.assertTrue(report["replay_receipt_parity"])
            self.assertTrue(report["evidence_chain_valid"])
            self.assertTrue(report["resource_within_limits"])
            self.assertLess(report["benchmark"]["peak_memory_kib"], 250_000.0)
            # The command also emits its JSON report on stdout.
            emitted = json.loads(buf.getvalue())
            self.assertTrue(emitted["passed"])

    def test_audit_service_reconciliation_drill_directly(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            report = PressReplayAuditService(shard_count=4).run_reconciliation_drill(
                pipe, items=120
            )
            self.assertTrue(report["passed"], json.dumps(report, sort_keys=True)[:2000])
        finally:
            pipe.close()


class TestThousandBilletLimits(unittest.TestCase):
    def test_benchmark_1000_billets_stays_within_time_and_memory_limits(self) -> None:
        report = PressReplayAuditService(shard_count=4).run_benchmark(items=1000, batches=20)
        self.assertEqual(report.total_items, 1000)
        self.assertLess(report.elapsed_ms, 15_000.0)
        # The established 200-item test uses a 50_000 KiB ceiling; the 1000-billet
        # reduction is linear and stays an order of magnitude below a generous bound.
        self.assertLess(report.peak_memory_kib, 100_000.0)
        self.assertGreater(report.throughput_items_per_sec, 0.0)

    def test_pipeline_1000_billet_withdrawal_path_is_linear_and_bounded(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            good = generate_press_readings(count=1000, seed=2026)
            bad = generate_delamination_readings(count=1000, seed=777)
            tracemalloc.start()
            tracemalloc.reset_peak()
            started = time.perf_counter()
            pipe.ingest_batch("big-good", good, expected_revision=0)
            pipe.ingest_batch("big-delam", bad, expected_revision=1)
            withdrawal = pipe.revoke_batch("big-delam", reason="sampling_recall")
            pipe.ingest_batch(
                "big-new", generate_press_readings(count=1000, seed=303),
                expected_revision=withdrawal["revoked_at_revision"],
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            self.assertEqual(withdrawal["correction_method"], "frontier_parent_checkpoint_restore")
            self.assertTrue(pipe.get_reconciliation_report()["chain_valid"])
            self.assertEqual(pipe.get_state()["cumulative_sample_count"], 2000)
            self.assertLess(elapsed_ms, 30_000.0)
            self.assertLess(peak_bytes / 1024.0, 100_000.0)
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            pipe.close()


if __name__ == "__main__":
    unittest.main()
