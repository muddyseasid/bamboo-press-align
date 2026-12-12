"""Unit tests for press_replay_audit six-mode parity, fault replay, and memory benchmark."""

from __future__ import annotations

import unittest

from bamboo_press_align.press_replay_audit import (
    PressReplayAuditService,
    generate_press_readings,
)


class TestPressReplayAudit(unittest.TestCase):
    def test_six_mode_parity_audit_matches_bit_for_bit(self) -> None:
        auditor = PressReplayAuditService(shard_count=4)
        audit = auditor.run_six_mode_parity_audit(count=20, seed=1507)
        self.assertTrue(audit.all_modes_exact_match)
        self.assertEqual(len(audit.modes), 6)
        self.assertLess(audit.norm_max_abs_diff, 1e-11)
        digests = {mode.parity_digest for mode in audit.modes}
        self.assertEqual(len(digests), 1)

    def test_fault_replay_passes_all_invariants(self) -> None:
        auditor = PressReplayAuditService(shard_count=4)
        report = auditor.run_fault_replay()
        self.assertTrue(report.passed)
        self.assertTrue(report.parity_exact)
        self.assertTrue(report.retraction_exact)
        self.assertTrue(report.rollback_fencing_ok)
        self.assertTrue(report.idempotency_and_conflict_ok)
        self.assertTrue(report.optimistic_lock_ok)

    def test_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        auditor = PressReplayAuditService(shard_count=4)
        rep = auditor.run_benchmark(items=200, batches=8)
        self.assertEqual(rep.total_items, 200)
        self.assertEqual(rep.total_batches, 8)
        self.assertGreater(rep.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(rep.p95_batch_latency_ms, 0.0)
        self.assertGreater(rep.peak_memory_kib, 0.0)
        self.assertLess(rep.peak_memory_kib, 50_000.0)

    def test_benchmark_rejects_non_positive_arguments(self) -> None:
        auditor = PressReplayAuditService()
        with self.assertRaises(ValueError):
            auditor.run_benchmark(items=0, batches=4)
        with self.assertRaises(ValueError):
            auditor.run_benchmark(items=10, batches=0)

    def test_synthetic_press_readings_are_deterministic(self) -> None:
        a = generate_press_readings(count=10, seed=42, temp_offset=1e6)
        b = generate_press_readings(count=10, seed=42, temp_offset=1e6)
        self.assertEqual(a, b)
        self.assertTrue(all(r.platen_temp_c > 1e6 for r in a))

    def test_audit_reports_serialize_cleanly(self) -> None:
        auditor = PressReplayAuditService(shard_count=3)
        parity_dict = auditor.run_six_mode_parity_audit(count=12, seed=1509).to_dict()
        self.assertIn("modes", parity_dict)
        self.assertEqual(len(parity_dict["modes"]), 6)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
