"""Unit tests for void_outlier_fence drift gating, reliability weights, and bay quarantine."""

from __future__ import annotations

import math
import unittest

from bamboo_press_align.glue_bond_norm import NormalizedPlatenRow
from bamboo_press_align.press_shard_combine import PressShardCombineService
from bamboo_press_align.void_outlier_fence import (
    FenceRevisionError,
    VoidFenceConfig,
    VoidFenceState,
    VoidOutlierFenceService,
    compute_reliability_weights,
)


class TestVoidOutlierFence(unittest.TestCase):
    def _summary_for_bays(self, bay_targets: list[tuple[str, float]]) -> object:
        combiner = PressShardCombineService()
        rows = [
            NormalizedPlatenRow(bay, idx + 1, f"B-{idx}", 1000 + idx, 1, (0.0, 0.0, 0.0, 0.0), target)
            for idx, (bay, target) in enumerate(bay_targets)
        ]
        # With zero features and bias=12.0, residual = 12.0 - target.
        return combiner.summarize(combiner.reduce_rows(rows, (0.0, 0.0, 0.0, 0.0, 12.0), "eval"))

    def test_reliability_weights_immune_to_exp_overflow_and_underflow(self) -> None:
        huge_pos = compute_reliability_weights({"BAY-A": 1200.0, "BAY-B": 1199.0, "BAY-C": 1198.0})
        self.assertAlmostEqual(sum(huge_pos.values()), 1.0, places=12)
        self.assertGreater(huge_pos["BAY-A"], huge_pos["BAY-B"])
        self.assertTrue(all(math.isfinite(w) for w in huge_pos.values()))

        huge_neg = compute_reliability_weights({"BAY-A": -1500.0, "BAY-B": -1501.0, "BAY-C": -2500.0})
        self.assertAlmostEqual(sum(huge_neg.values()), 1.0, places=12)
        self.assertGreater(huge_neg["BAY-A"], huge_neg["BAY-B"])
        self.assertEqual(huge_neg["BAY-C"], 0.0)

    def test_anomalous_press_bay_is_quarantined(self) -> None:
        fence = VoidOutlierFenceService(VoidFenceConfig(quarantine_z_threshold=3.0))
        summary = self._summary_for_bays(
            [
                ("BAY-A", 12.2),
                ("BAY-A", 11.8),
                ("BAY-B", 12.1),
                ("BAY-B", 11.9),
                ("BAY-C", 12.3),
                ("BAY-C", 11.7),
                ("BAY-OUTLIER", 35.0),
                ("BAY-OUTLIER", 36.0),
            ]
        )
        decision = fence.evaluate_batch(summary, expected_revision=0, new_revision=1)
        self.assertEqual(decision.status, "quarantine_triggered")
        self.assertIn("BAY-OUTLIER", decision.active_quarantined_bays)
        self.assertTrue(fence.is_bay_quarantined("BAY-OUTLIER"))
        self.assertLess(decision.reliability_weights["BAY-OUTLIER"], decision.reliability_weights["BAY-A"])

    def test_cross_batch_drift_warning_detected_on_elevated_mse(self) -> None:
        fence = VoidOutlierFenceService(VoidFenceConfig(drift_warning_threshold=2.0, quarantine_z_threshold=6.0))
        calm = self._summary_for_bays([("BAY-A", 12.1), ("BAY-B", 11.9), ("BAY-C", 12.0)])
        fence.evaluate_batch(calm, expected_revision=0, new_revision=1)
        fence.evaluate_batch(calm, expected_revision=1, new_revision=2)

        shifted = self._summary_for_bays([("BAY-A", 14.5), ("BAY-B", 14.4), ("BAY-C", 14.6)])
        dec = fence.evaluate_batch(shifted, expected_revision=2, new_revision=3)
        self.assertEqual(dec.status, "warn")
        self.assertGreater(dec.drift_z_score, 2.0)

    def test_stale_revision_raises_fence_revision_error(self) -> None:
        fence = VoidOutlierFenceService(initial_revision=2)
        summary = self._summary_for_bays([("BAY-A", 12.0), ("BAY-B", 12.1)])
        with self.assertRaises(FenceRevisionError):
            fence.evaluate_batch(summary, expected_revision=1, new_revision=3)

    def test_restore_state_clears_rolled_back_quarantine(self) -> None:
        fence = VoidOutlierFenceService()
        snap_0 = fence.snapshot_state()
        bad = self._summary_for_bays(
            [("BAY-A", 12.0), ("BAY-B", 12.1), ("BAY-C", 11.9), ("BAY-X", 45.0)]
        )
        fence.evaluate_batch(bad, expected_revision=0, new_revision=1)
        self.assertTrue(fence.is_bay_quarantined("BAY-X"))

        restored = fence.restore_state(VoidFenceState.from_dict(snap_0.to_dict()))
        self.assertEqual(restored.active_revision, 0)
        self.assertFalse(fence.is_bay_quarantined("BAY-X"))

    def test_empty_and_non_finite_scores_handled_safely(self) -> None:
        self.assertEqual(compute_reliability_weights({}), {})
        weights = compute_reliability_weights({"BAY-A": math.nan, "BAY-B": math.inf})
        self.assertAlmostEqual(weights["BAY-A"], 0.5, places=12)
        self.assertAlmostEqual(weights["BAY-B"], 0.5, places=12)


if __name__ == "__main__":
    unittest.main()
