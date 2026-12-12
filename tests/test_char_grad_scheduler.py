"""Unit tests for char_grad_scheduler lookahead momentum and revision fencing."""

from __future__ import annotations

import math
import unittest

from bamboo_press_align.char_grad_scheduler import (
    CharGradSchedulerService,
    RevisionFenceError,
    SchedulerConfig,
    WeightState,
    clip_gradient_l2,
)
from bamboo_press_align.glue_bond_norm import NormalizedPlatenRow
from bamboo_press_align.press_shard_combine import PressShardCombineService


class TestCharGradScheduler(unittest.TestCase):
    def _sample_rows(self) -> list[NormalizedPlatenRow]:
        return [
            NormalizedPlatenRow("BAY-A", 1, "B-1", 1000, 1, (0.6, -0.3, 0.2, -0.5), 13.4),
            NormalizedPlatenRow("BAY-B", 2, "B-2", 1001, 1, (-0.4, 0.5, -0.2, 0.4), 11.8),
            NormalizedPlatenRow("BAY-C", 3, "B-3", 1002, 1, (0.2, 0.1, 0.7, -0.1), 12.9),
            NormalizedPlatenRow("BAY-A", 4, "B-4", 1003, 1, (-0.5, -0.2, -0.6, 0.3), 11.2),
        ]

    def test_staged_micro_batches_match_combined_step_exactly(self) -> None:
        combiner = PressShardCombineService()
        rows = self._sample_rows()

        sched_staged = CharGradSchedulerService()
        w_probe = sched_staged.lookahead_weights()
        agg_1 = combiner.reduce_rows(rows[:2], w_probe, "m1")
        agg_2 = combiner.reduce_rows(rows[2:], w_probe, "m2")
        sched_staged.stage_aggregate(agg_1, expected_revision=0)
        sched_staged.stage_aggregate(agg_2, expected_revision=0)
        res_staged = sched_staged.commit_staged(expected_revision=0, new_revision=1)

        sched_full = CharGradSchedulerService()
        summary_full = combiner.summarize(combiner.reduce_rows(rows, w_probe, "full"))
        res_full = sched_full.apply_combined_summary(summary_full, expected_revision=0, new_revision=1)

        self.assertEqual(res_staged.weight_digest, res_full.weight_digest)
        self.assertEqual(res_staged.updated_weights, res_full.updated_weights)

    def test_l2_clipping_bounds_extreme_gradients_and_handles_zero(self) -> None:
        clipped, norm, flag = clip_gradient_l2((30.0, 40.0, 0.0, 0.0, 0.0), max_norm=5.0)
        self.assertTrue(flag)
        self.assertAlmostEqual(norm, 50.0, places=10)
        clipped_norm = math.sqrt(sum(c * c for c in clipped))
        self.assertAlmostEqual(clipped_norm, 5.0, places=10)

        zero_g, zero_norm, zero_flag = clip_gradient_l2((0.0, 0.0, 0.0, 0.0, 0.0), max_norm=5.0)
        self.assertFalse(zero_flag)
        self.assertEqual(zero_norm, 0.0)
        self.assertEqual(zero_g, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_curing_stage_decay_reduces_learning_rate_monotonically(self) -> None:
        sched = CharGradSchedulerService(SchedulerConfig(base_lr=0.1, curing_decay=0.25))
        lr0 = sched.effective_learning_rate(0)
        lr1 = sched.effective_learning_rate(1)
        lr4 = sched.effective_learning_rate(4)
        self.assertGreater(lr0, lr1)
        self.assertGreater(lr1, lr4)
        self.assertAlmostEqual(lr4, 0.05, places=12)

    def test_lookahead_probe_shifts_by_momentum_velocity(self) -> None:
        combiner = PressShardCombineService()
        sched = CharGradSchedulerService(SchedulerConfig(base_lr=0.05, momentum=0.8))
        summary = combiner.summarize(combiner.reduce_rows(self._sample_rows(), sched.lookahead_weights()))
        sched.apply_combined_summary(summary, expected_revision=0, new_revision=1)
        probe = sched.lookahead_weights()
        for idx in range(5):
            expected = sched.state.weights[idx] - 0.8 * sched.state.velocity[idx]
            self.assertAlmostEqual(probe[idx], expected, places=12)

    def test_revision_fence_rejects_stale_stage_and_commit(self) -> None:
        combiner = PressShardCombineService()
        sched = CharGradSchedulerService(initial_revision=3)
        agg = combiner.reduce_rows(self._sample_rows(), sched.lookahead_weights())
        with self.assertRaises(RevisionFenceError):
            sched.stage_aggregate(agg, expected_revision=2)
        with self.assertRaises(RevisionFenceError):
            sched.apply_combined_summary(combiner.summarize(agg), expected_revision=2, new_revision=4)

    def test_rollback_restores_state_and_purges_staged_buffer(self) -> None:
        combiner = PressShardCombineService()
        sched = CharGradSchedulerService()
        checkpoint_0 = sched.state
        agg = combiner.reduce_rows(self._sample_rows(), sched.lookahead_weights())
        sched.stage_aggregate(agg, expected_revision=0)
        self.assertEqual(sched.staged_buffer().staged_batches, 1)

        restored = sched.rollback_to_state(WeightState.from_dict(checkpoint_0.to_dict()))
        self.assertEqual(restored, checkpoint_0)
        self.assertEqual(sched.staged_buffer().staged_batches, 0)
        self.assertEqual(sched.staged_buffer().sample_count, 0)


if __name__ == "__main__":
    unittest.main()
