"""Unit tests for glue_bond_norm shifted central-moment scaling."""

from __future__ import annotations

import unittest

from bamboo_press_align.glue_bond_norm import (
    GlueBondNormService,
    NormConfig,
    compute_shifted_feature_moments,
    merge_feature_moments,
)
from bamboo_press_align.platen_batch_intake import PlatenReading


class TestGlueBondNorm(unittest.TestCase):
    def _reading(self, idx: int, temp: float, pressure: float = 3.8) -> PlatenReading:
        return PlatenReading(
            press_bay="BAY-A",
            daylight_tier=(idx % 4) + 1,
            billet_id=f"B-{idx:02d}",
            cycle_ts_ms=1000 + idx,
            resin_formula_rev=1,
            platen_temp_c=temp,
            hydraulic_mpa=pressure,
            resin_solids_pct=50.0,
            strip_moisture_pct=9.0 + idx * 0.25,
            target_shear_mpa=12.5,
        )

    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        base_vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        shifted_vals = [1e9 + v for v in base_vals]
        s_base = compute_shifted_feature_moments("platen_temp_c", base_vals)
        s_shift = compute_shifted_feature_moments("platen_temp_c", shifted_vals)
        self.assertAlmostEqual(s_base.variance, 2.0, places=12)
        self.assertAlmostEqual(s_shift.variance, 2.0, places=12)
        self.assertAlmostEqual(s_shift.std_dev, s_base.std_dev, places=12)

    def test_associative_merge_matches_full_batch_moments(self) -> None:
        offset = 1e8
        readings = [self._reading(i, offset + i * 0.5, 3.0 + i * 0.1) for i in range(10)]
        svc = GlueBondNormService(NormConfig(decimal_precision=34))
        full = svc.fit_snapshot(readings, resin_revision=1)
        left = svc.fit_snapshot(readings[:4], resin_revision=1)
        right = svc.fit_snapshot(readings[4:], resin_revision=1)
        merged = svc.merge_snapshots(left, right, resin_revision=1)

        self.assertEqual(merged.sample_count, full.sample_count)
        for idx in range(4):
            self.assertAlmostEqual(
                merged.feature_stats[idx].variance,
                full.feature_stats[idx].variance,
                places=12,
            )

    def test_zero_variance_feature_guarded_without_nan(self) -> None:
        readings = [self._reading(i, 160.0 + i, 4.0) for i in range(5)]
        svc = GlueBondNormService()
        snap = svc.fit_snapshot(readings, resin_revision=1)
        by_name = snap.by_name()
        self.assertTrue(by_name["hydraulic_mpa"].is_zero_variance)
        self.assertTrue(by_name["resin_solids_pct"].is_zero_variance)

        transformed = svc.transform_readings(readings, snapshot=snap)
        for row in transformed:
            self.assertEqual(row.normalized_features[1], 0.0)
            self.assertEqual(row.normalized_features[2], 0.0)
            self.assertTrue(row.zero_variance_mask[1])

    def test_empty_tier_guard_returns_safe_snapshot(self) -> None:
        svc = GlueBondNormService()
        snap = svc.fit_snapshot([], resin_revision=2)
        self.assertTrue(snap.empty_tier)
        self.assertEqual(snap.sample_count, 0)
        for stat in snap.feature_stats:
            self.assertTrue(stat.is_empty)
            self.assertEqual(stat.variance, 0.0)
            self.assertEqual(stat.std_dev, 0.0)

    def test_transform_large_offset_produces_exact_z_scores(self) -> None:
        offset = 1e9
        readings = [self._reading(i, offset + float(i)) for i in range(5)]
        svc = GlueBondNormService()
        snap = svc.fit_snapshot(readings, resin_revision=1)
        rows = svc.transform_readings(readings, snapshot=snap)
        by_billet = {r.billet_id: r.normalized_features[0] for r in rows}
        self.assertAlmostEqual(sum(by_billet.values()), 0.0, places=10)
        self.assertAlmostEqual(by_billet["B-02"], 0.0, places=10)
        self.assertAlmostEqual(by_billet["B-04"], -by_billet["B-00"], places=10)

    def test_revision_reset_and_merge_empty_moment(self) -> None:
        svc = GlueBondNormService()
        snap_1 = svc.fit_snapshot([self._reading(i, 155.0 + i) for i in range(4)], resin_revision=1)
        svc.update_baseline(snap_1)
        self.assertEqual(svc.active_revision, 1)

        reset_snap = svc.reset_for_revision(0)
        self.assertTrue(reset_snap.empty_tier)
        self.assertEqual(svc.active_revision, 0)

        empty_m = compute_shifted_feature_moments("platen_temp_c", ())
        non_empty = compute_shifted_feature_moments("platen_temp_c", [150.0, 160.0])
        merged = merge_feature_moments(empty_m, non_empty)
        self.assertEqual(merged.count, 2)
        self.assertAlmostEqual(merged.variance, 25.0, places=12)


if __name__ == "__main__":
    unittest.main()
