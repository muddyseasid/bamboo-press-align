"""Shifted two-pass central-moment feature scaling for hot-press shear modeling."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Iterable, Sequence

from bamboo_press_align.glue_bond_norm.contracts import (
    FeatureMomentStats,
    NormalizationSnapshot,
    NormalizedPlatenRow,
    NormConfig,
)
from bamboo_press_align.platen_batch_intake.contracts import FEATURE_NAMES, PlatenReading


def _to_decimal(value: float) -> Decimal:
    return Decimal(str(value))


def compute_shifted_feature_moments(
    feature_name: str,
    values: Sequence[float],
    config: NormConfig | None = None,
) -> FeatureMomentStats:
    """Compute shift-anchored two-pass central moments immune to large-offset cancellation."""
    cfg = config or NormConfig()
    count = len(values)
    if count == 0:
        return FeatureMomentStats(feature_name, 0, "0", "0", "0", 0.0, 0.0, True, True)

    with localcontext() as ctx:
        ctx.prec = max(28, cfg.decimal_precision)
        dec_values = [_to_decimal(v) for v in values]
        anchor = dec_values[0]
        shifted = [v - anchor for v in dec_values]
        shifted_mean = sum(shifted, Decimal("0")) / Decimal(count)
        true_mean = anchor + shifted_mean
        m2 = sum(((s - shifted_mean) * (s - shifted_mean) for s in shifted), Decimal("0"))

        denom = count - cfg.ddof if count > cfg.ddof else 1
        variance = max(0.0, float(m2 / Decimal(denom))) if denom > 0 else 0.0
        is_zero_var = variance <= cfg.variance_floor
        return FeatureMomentStats(
            feature_name=feature_name,
            count=count,
            anchor_str=format(anchor, "f"),
            mean_str=format(true_mean, "f"),
            m2_str=format(m2, "f"),
            variance=0.0 if is_zero_var else variance,
            std_dev=0.0 if is_zero_var else math.sqrt(variance),
            is_empty=False,
            is_zero_variance=is_zero_var,
        )


def merge_feature_moments(
    left: FeatureMomentStats,
    right: FeatureMomentStats,
    config: NormConfig | None = None,
) -> FeatureMomentStats:
    """Associatively combine two shifted moment summaries in high-precision Decimal."""
    cfg = config or NormConfig()
    if left.feature_name != right.feature_name:
        raise ValueError(f"Mismatched feature names: {left.feature_name} vs {right.feature_name}")
    if left.is_empty or left.count == 0:
        return right
    if right.is_empty or right.count == 0:
        return left

    with localcontext() as ctx:
        ctx.prec = max(28, cfg.decimal_precision)
        n_a, n_b = Decimal(left.count), Decimal(right.count)
        total_n = n_a + n_b
        mean_a, mean_b = Decimal(left.mean_str), Decimal(right.mean_str)
        delta = mean_b - mean_a
        combined_mean = mean_a + delta * (n_b / total_n)
        combined_m2 = Decimal(left.m2_str) + Decimal(right.m2_str) + (delta * delta) * (n_a * n_b) / total_n

        denom = int(total_n) - cfg.ddof if int(total_n) > cfg.ddof else 1
        variance = max(0.0, float(combined_m2 / Decimal(denom))) if denom > 0 else 0.0
        is_zero_var = variance <= cfg.variance_floor
        chosen_anchor = min(Decimal(left.anchor_str), Decimal(right.anchor_str))
        return FeatureMomentStats(
            feature_name=left.feature_name,
            count=int(total_n),
            anchor_str=format(chosen_anchor, "f"),
            mean_str=format(combined_mean, "f"),
            m2_str=format(combined_m2, "f"),
            variance=0.0 if is_zero_var else variance,
            std_dev=0.0 if is_zero_var else math.sqrt(variance),
            is_empty=False,
            is_zero_variance=is_zero_var,
        )


def subtract_feature_moments(
    current: FeatureMomentStats,
    removed: FeatureMomentStats,
    config: NormConfig | None = None,
) -> FeatureMomentStats:
    """Inverse of :func:`merge_feature_moments` for exact batch retraction.

    Given ``current = merge(remaining, removed)`` recovers the sufficient moments of
    ``remaining`` in high-precision Decimal so a revoked batch's normalization baseline
    can be corrected without re-reading raw telemetry or recomputing the whole line.
    """
    cfg = config or NormConfig()
    if current.feature_name != removed.feature_name:
        raise ValueError(f"Mismatched feature names: {current.feature_name} vs {removed.feature_name}")
    n_total = int(current.count)
    n_removed = int(removed.count)
    n_remaining = n_total - n_removed
    if n_removed <= 0:
        return current
    if n_remaining <= 0:
        return compute_shifted_feature_moments(current.feature_name, (), cfg)

    with localcontext() as ctx:
        ctx.prec = max(28, cfg.decimal_precision)
        n_a, n_b = Decimal(n_remaining), Decimal(n_removed)
        n_total_d = Decimal(n_total)
        mean_total = Decimal(current.mean_str)
        mean_removed = Decimal(removed.mean_str)
        # mean_total = mean_remaining + (mean_removed - mean_remaining) * n_removed / n_total
        mean_remaining = (mean_total * n_total_d - mean_removed * n_b) / n_a
        delta = mean_removed - mean_remaining
        m2_remaining = (
            Decimal(current.m2_str)
            - Decimal(removed.m2_str)
            - (delta * delta) * (n_a * n_b) / n_total_d
        )
        if m2_remaining < 0:
            m2_remaining = Decimal("0")
        denom = n_remaining - cfg.ddof if n_remaining > cfg.ddof else 1
        variance = max(0.0, float(m2_remaining / Decimal(denom))) if denom > 0 else 0.0
        is_zero_var = variance <= cfg.variance_floor
        return FeatureMomentStats(
            feature_name=current.feature_name,
            count=n_remaining,
            anchor_str=current.anchor_str,
            mean_str=format(mean_remaining, "f"),
            m2_str=format(m2_remaining, "f"),
            variance=0.0 if is_zero_var else variance,
            std_dev=0.0 if is_zero_var else math.sqrt(variance),
            is_empty=False,
            is_zero_variance=is_zero_var,
        )


class GlueBondNormService:
    """Manages revision-fenced shifted central-moment baselines and feature standardization."""

    def __init__(self, config: NormConfig | None = None) -> None:
        self._config = config or NormConfig()
        self._active_revision = 0
        self._baseline = self._empty_snapshot(0)

    @property
    def active_revision(self) -> int:
        return self._active_revision

    @property
    def baseline_snapshot(self) -> NormalizationSnapshot:
        return self._baseline

    def _empty_snapshot(self, revision: int) -> NormalizationSnapshot:
        empty_stats = tuple(compute_shifted_feature_moments(n, (), self._config) for n in FEATURE_NAMES)
        return NormalizationSnapshot(revision, 0, empty_stats, True)

    def fit_snapshot(self, readings: Iterable[PlatenReading], resin_revision: int) -> NormalizationSnapshot:
        """Fit a shift-anchored normalization snapshot on canonically ordered readings."""
        ordered = sorted(readings, key=lambda r: (r.press_bay, r.daylight_tier, r.billet_id, r.cycle_ts_ms))
        if not ordered:
            return self._empty_snapshot(resin_revision)
        cols: list[list[float]] = [[], [], [], []]
        for row in ordered:
            vec = row.feature_vector()
            for idx in range(4):
                cols[idx].append(vec[idx])
        stats = tuple(compute_shifted_feature_moments(FEATURE_NAMES[i], cols[i], self._config) for i in range(4))
        return NormalizationSnapshot(resin_revision, len(ordered), stats, False)

    def merge_snapshots(
        self, left: NormalizationSnapshot, right: NormalizationSnapshot, resin_revision: int
    ) -> NormalizationSnapshot:
        """Merge two snapshots across daylight tiers or micro-batches without drift."""
        if left.empty_tier and right.empty_tier:
            return self._empty_snapshot(resin_revision)
        merged = tuple(
            merge_feature_moments(left.feature_stats[i], right.feature_stats[i], self._config)
            for i in range(len(FEATURE_NAMES))
        )
        total = left.sample_count + right.sample_count
        return NormalizationSnapshot(resin_revision, total, merged, total == 0)

    def update_baseline(self, batch_snapshot: NormalizationSnapshot) -> NormalizationSnapshot:
        """Merge a committed batch snapshot into the running revision baseline."""
        if batch_snapshot.empty_tier:
            return self._baseline
        self._baseline = self.merge_snapshots(self._baseline, batch_snapshot, batch_snapshot.resin_revision)
        self._active_revision = batch_snapshot.resin_revision
        return self._baseline

    def subtract_snapshot(
        self,
        current: NormalizationSnapshot,
        removed: NormalizationSnapshot,
        resin_revision: int,
    ) -> NormalizationSnapshot:
        """Exactly retract a batch's moment contribution from a cumulative snapshot."""
        if removed.empty_tier or removed.sample_count <= 0:
            return current
        remaining_count = current.sample_count - removed.sample_count
        stats = tuple(
            subtract_feature_moments(current.feature_stats[i], removed.feature_stats[i], self._config)
            for i in range(len(FEATURE_NAMES))
        )
        return NormalizationSnapshot(resin_revision, max(0, remaining_count), stats, remaining_count <= 0)

    def transform_readings(
        self, readings: Iterable[PlatenReading], snapshot: NormalizationSnapshot | None = None
    ) -> tuple[NormalizedPlatenRow, ...]:
        """Standardize platen readings using exact Decimal subtraction before scaling."""
        ref = snapshot if snapshot is not None else self._baseline
        ordered = sorted(readings, key=lambda r: (r.press_bay, r.daylight_tier, r.billet_id, r.cycle_ts_ms))
        if not ordered:
            return ()
        means = [Decimal(s.mean_str) for s in ref.feature_stats]
        stds = [s.std_dev for s in ref.feature_stats]
        zero_mask = tuple(s.is_zero_variance or s.is_empty for s in ref.feature_stats)

        rows: list[NormalizedPlatenRow] = []
        with localcontext() as ctx:
            ctx.prec = max(28, self._config.decimal_precision)
            for r in ordered:
                vec = r.feature_vector()
                vals = [
                    0.0 if (zero_mask[i] or stds[i] <= 0.0) else float((_to_decimal(vec[i]) - means[i]) / _to_decimal(stds[i]))
                    for i in range(4)
                ]
                rows.append(
                    NormalizedPlatenRow(
                        r.press_bay, r.daylight_tier, r.billet_id, r.cycle_ts_ms, r.resin_formula_rev,
                        (vals[0], vals[1], vals[2], vals[3]), r.target_shear_mpa,
                        (zero_mask[0], zero_mask[1], zero_mask[2], zero_mask[3]),
                    )
                )
        return tuple(rows)

    def reset_for_revision(
        self, target_revision: int, restored_snapshot: NormalizationSnapshot | None = None
    ) -> NormalizationSnapshot:
        """Atomically fence and restore baseline normalization statistics on rollback."""
        self._active_revision = target_revision
        self._baseline = restored_snapshot if restored_snapshot is not None else self._empty_snapshot(target_revision)
        return self._baseline
