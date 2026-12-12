"""Unit tests for press_shard_combine fixed-point 10^11 associative summation."""

from __future__ import annotations

import random
import unittest

from bamboo_press_align.glue_bond_norm import NormalizedPlatenRow
from bamboo_press_align.press_shard_combine import (
    FIXED_SCALE,
    PlatenShardAggregate,
    PressShardCombineService,
    ShardCombineConfig,
    quantize_to_micro,
)


class TestPressShardCombine(unittest.TestCase):
    def _rows(self, count: int = 12, start_idx: int = 0) -> list[NormalizedPlatenRow]:
        rng = random.Random(1507 + start_idx)
        items: list[NormalizedPlatenRow] = []
        bays = ("BAY-A", "BAY-B", "BAY-C")
        for idx in range(start_idx, start_idx + count):
            items.append(
                NormalizedPlatenRow(
                    press_bay=bays[idx % 3],
                    daylight_tier=(idx % 6) + 1,
                    billet_id=f"BLT-{idx:03d}",
                    cycle_ts_ms=10000 + idx,
                    resin_formula_rev=1,
                    normalized_features=(
                        round(rng.uniform(-1.8, 1.8), 6),
                        round(rng.uniform(-1.5, 1.5), 6),
                        round(rng.uniform(-1.2, 1.2), 6),
                        round(rng.uniform(-1.4, 1.4), 6),
                    ),
                    target_shear_mpa=round(12.0 + rng.uniform(-1.5, 1.5), 6),
                )
            )
        return items

    def test_single_micro_full_and_shuffled_bit_exact_parity(self) -> None:
        svc = PressShardCombineService(ShardCombineConfig(scale_exponent=11))
        rows = self._rows(15)
        weights = (0.8, 0.5, 0.4, -0.5, 12.2)

        full_sum = svc.summarize(svc.reduce_rows(rows, weights, "full"))
        single_sum = svc.combine_shards([svc.reduce_rows([r], weights, "s") for r in rows])
        micro_sum = svc.combine_shards(
            [svc.reduce_rows(rows[i : i + 4], weights, "m") for i in range(0, len(rows), 4)]
        )
        shuffled = list(rows)
        random.Random(99).shuffle(shuffled)
        shuf_sum = svc.combine_shards(
            [svc.reduce_rows(shuffled[i : i + 5], weights, "sh") for i in range(0, len(shuffled), 5)]
        )

        self.assertEqual(full_sum.parity_digest, single_sum.parity_digest)
        self.assertEqual(full_sum.parity_digest, micro_sum.parity_digest)
        self.assertEqual(full_sum.parity_digest, shuf_sum.parity_digest)
        self.assertEqual(full_sum.mean_gradient, shuf_sum.mean_gradient)

    def test_fixed_point_scale_is_10_pow_11(self) -> None:
        self.assertEqual(FIXED_SCALE, 10**11)
        self.assertEqual(quantize_to_micro(1.25, FIXED_SCALE), 125_000_000_000)

    def test_late_billet_retraction_delta_restores_exact_digest(self) -> None:
        svc = PressShardCombineService()
        weights = (0.85, 0.6, 0.45, -0.55, 12.5)
        rows_a = self._rows(8, start_idx=0)
        rows_b = self._rows(6, start_idx=100)

        agg_a = svc.reduce_rows(rows_a, weights, "batch-a")
        agg_b = svc.reduce_rows(rows_b, weights, "batch-b")
        sum_a = svc.summarize(agg_a)
        sum_ab = svc.combine_shards([agg_a, agg_b], "ab")

        delta = svc.build_retraction_delta("batch-b", agg_b, reason="late_moisture_fault")
        retracted = svc.apply_retraction_delta(sum_ab.aggregate, delta)
        self.assertEqual(retracted.aggregate.sample_count, len(rows_a))
        self.assertEqual(retracted.parity_digest, sum_a.parity_digest)
        self.assertEqual(retracted.mean_gradient, sum_a.mean_gradient)

    def test_retraction_exceeding_count_raises(self) -> None:
        svc = PressShardCombineService()
        weights = (0.5, 0.5, 0.5, 0.5, 12.0)
        agg_small = svc.reduce_rows(self._rows(2), weights, "small")
        agg_big = svc.reduce_rows(self._rows(5, start_idx=10), weights, "big")
        delta = svc.build_retraction_delta("big", agg_big)
        with self.assertRaises(ValueError):
            svc.apply_retraction_delta(agg_small, delta)

    def test_empty_shard_combine_is_identity(self) -> None:
        svc = PressShardCombineService()
        weights = (0.5, 0.5, 0.5, 0.5, 12.0)
        agg = svc.reduce_rows(self._rows(6), weights, "real")
        empty = svc.empty_aggregate("empty")
        merged = svc.combine_shards([empty, agg, empty], "merged")
        self.assertEqual(merged.parity_digest, svc.summarize(agg).parity_digest)

    def test_aggregate_roundtrip_serialization(self) -> None:
        svc = PressShardCombineService()
        agg = svc.reduce_rows(self._rows(5), (0.8, 0.4, 0.3, -0.4, 12.0), "rt")
        restored = PlatenShardAggregate.from_dict(agg.to_dict())
        self.assertEqual(restored, agg)


if __name__ == "__main__":
    unittest.main()
