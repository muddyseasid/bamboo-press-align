"""Unit tests for platen_batch_intake."""

from __future__ import annotations

import math
import unittest

from bamboo_press_align.platen_batch_intake import (
    IntakePolicy,
    PlatenBatchIntakeService,
    PlatenReading,
    compute_shard_key,
    parse_platen_reading,
)


class TestPlatenBatchIntake(unittest.TestCase):
    def _sample(
        self,
        bay: str = "BAY-A",
        tier: int = 1,
        billet: str = "BLT-01",
        ts: int = 1000,
        temp: float = 160.0,
        spacer: bool = False,
    ) -> PlatenReading:
        return PlatenReading(
            press_bay=bay,
            daylight_tier=tier,
            billet_id=billet,
            cycle_ts_ms=ts,
            resin_formula_rev=1,
            platen_temp_c=temp,
            hydraulic_mpa=3.9,
            resin_solids_pct=49.5,
            strip_moisture_pct=8.8,
            target_shear_mpa=13.2,
            is_spacer_pad=spacer,
        )

    def test_spacer_pad_and_non_finite_masking(self) -> None:
        svc = PlatenBatchIntakeService(IntakePolicy(shard_count=4))
        rows = [
            self._sample(billet="OK-1"),
            self._sample(billet="PAD-1", spacer=True),
            self._sample(billet="NAN-1", temp=math.nan),
            self._sample(billet="INF-1", temp=math.inf),
        ]
        res = svc.ingest(rows)
        self.assertEqual(len(res.valid_readings), 1)
        self.assertEqual(res.valid_readings[0].billet_id, "OK-1")
        self.assertEqual(res.spacer_pad_count, 1)
        self.assertEqual(res.non_finite_count, 2)

    def test_causal_cutoff_blocks_future_press_cycles(self) -> None:
        svc = PlatenBatchIntakeService(IntakePolicy(shard_count=3))
        rows = [
            self._sample(billet="PAST-1", ts=1000),
            self._sample(billet="AT-CUTOFF", ts=2000),
            self._sample(billet="FUTURE-1", ts=2001),
        ]
        res = svc.ingest(rows, causal_cutoff_ts_ms=2000)
        ids = [r.billet_id for r in res.valid_readings]
        self.assertEqual(ids, ["AT-CUTOFF", "PAST-1"])
        self.assertEqual(res.future_cutoff_count, 1)

    def test_permutation_invariant_canonical_ordering_and_digest(self) -> None:
        svc = PlatenBatchIntakeService(IntakePolicy(shard_count=4))
        rows = [
            self._sample(bay="BAY-B", tier=2, billet="B-2", ts=1200),
            self._sample(bay="BAY-A", tier=1, billet="A-1", ts=1000),
            self._sample(bay="BAY-A", tier=3, billet="A-3", ts=1100),
        ]
        res_fwd = svc.ingest(rows)
        res_rev = svc.ingest(list(reversed(rows)))
        self.assertEqual(res_fwd.valid_readings, res_rev.valid_readings)
        self.assertEqual(res_fwd.canonical_digest, res_rev.canonical_digest)
        self.assertEqual(res_fwd.shard_map, res_rev.shard_map)

    def test_duplicate_billet_identity_deduplicated_deterministically(self) -> None:
        svc = PlatenBatchIntakeService(IntakePolicy(shard_count=4, allow_duplicate_billets=False))
        earlier = self._sample(billet="DUP-1", ts=1000, temp=155.0)
        later = self._sample(billet="DUP-1", ts=2000, temp=175.0)
        res_a = svc.ingest([later, earlier])
        res_b = svc.ingest([earlier, later])
        self.assertEqual(len(res_a.valid_readings), 1)
        self.assertEqual(res_a.duplicate_count, 1)
        self.assertEqual(res_a.valid_readings[0].cycle_ts_ms, 1000)
        self.assertEqual(res_a.canonical_digest, res_b.canonical_digest)

    def test_stable_shard_assignment_and_tier_bounds(self) -> None:
        k1 = compute_shard_key("BAY-A", 4, "BLT-009", shard_count=6)
        k2 = compute_shard_key("BAY-A", 4, "BLT-009", shard_count=6)
        self.assertEqual(k1, k2)
        self.assertGreaterEqual(k1.shard_id, 0)
        self.assertLess(k1.shard_id, 6)

        svc = PlatenBatchIntakeService(IntakePolicy(min_daylight_tier=1, max_daylight_tier=12))
        res = svc.ingest([self._sample(tier=0, billet="BAD-T0"), self._sample(tier=15, billet="BAD-T15")])
        self.assertEqual(len(res.valid_readings), 0)
        self.assertEqual(len(res.rejected), 2)

    def test_parse_platen_reading_and_micro_batch_partition(self) -> None:
        raw = self._sample(billet="JSON-1").to_dict()
        parsed = parse_platen_reading(raw)
        self.assertEqual(parsed.billet_id, "JSON-1")
        svc = PlatenBatchIntakeService()
        batches = svc.partition_micro_batches([parsed] * 5, batch_size=2)
        self.assertEqual([len(b) for b in batches], [2, 2, 1])


if __name__ == "__main__":
    unittest.main()
