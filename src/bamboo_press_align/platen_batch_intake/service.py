"""Platen batch intake service: causal cutoff, sentinel masking, and deterministic sharding."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping

from bamboo_press_align.platen_batch_intake.contracts import (
    CanonicalShardKey,
    IntakeBatchResult,
    IntakePolicy,
    PlatenReading,
    RejectedPlatenRecord,
)


def parse_platen_reading(payload: Mapping[str, object]) -> PlatenReading:
    """Parse a JSON-compatible dictionary into a typed PlatenReading."""
    return PlatenReading(
        press_bay=str(payload["press_bay"]).strip(),
        daylight_tier=int(payload["daylight_tier"]),
        billet_id=str(payload["billet_id"]).strip(),
        cycle_ts_ms=int(payload["cycle_ts_ms"]),
        resin_formula_rev=int(payload.get("resin_formula_rev", 1)),
        platen_temp_c=float(payload["platen_temp_c"]),
        hydraulic_mpa=float(payload["hydraulic_mpa"]),
        resin_solids_pct=float(payload["resin_solids_pct"]),
        strip_moisture_pct=float(payload["strip_moisture_pct"]),
        target_shear_mpa=float(payload["target_shear_mpa"]),
        is_spacer_pad=bool(payload.get("is_spacer_pad", False)),
    )


def compute_shard_key(press_bay: str, daylight_tier: int, billet_id: str, shard_count: int) -> CanonicalShardKey:
    """Compute a stable SHA-256 shard assignment independent of Python hash seeds."""
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    digest = hashlib.sha256(f"{press_bay}|{daylight_tier}|{billet_id}".encode("utf-8")).digest()
    return CanonicalShardKey(press_bay, daylight_tier, billet_id, int.from_bytes(digest[:8], "big") % shard_count)


def is_reading_finite(reading: PlatenReading) -> bool:
    """Verify all numeric feature readings and shear target are finite numbers."""
    vals = (*reading.feature_vector(), reading.target_shear_mpa)
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals)


def compute_canonical_digest(readings: Iterable[PlatenReading]) -> str:
    """Hash canonicalized readings so any equivalent input permutation yields the same digest."""
    ordered = sorted(readings, key=lambda r: (r.press_bay, r.daylight_tier, r.billet_id, r.cycle_ts_ms, r.resin_formula_rev))
    rows = [
        [
            r.press_bay, r.daylight_tier, r.billet_id, r.cycle_ts_ms, r.resin_formula_rev,
            f"{r.platen_temp_c:.12g}", f"{r.hydraulic_mpa:.12g}",
            f"{r.resin_solids_pct:.12g}", f"{r.strip_moisture_pct:.12g}", f"{r.target_shear_mpa:.12g}",
        ]
        for r in ordered
    ]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


class PlatenBatchIntakeService:
    """Validates, masks, causally bounds, and deterministically shards hot-press readings."""

    def __init__(self, policy: IntakePolicy | None = None) -> None:
        self._policy = policy or IntakePolicy()
        if self._policy.shard_count <= 0:
            raise ValueError("IntakePolicy.shard_count must be >= 1")

    @property
    def policy(self) -> IntakePolicy:
        return self._policy

    def ingest(
        self,
        readings: Iterable[PlatenReading],
        causal_cutoff_ts_ms: int | None = None,
    ) -> IntakeBatchResult:
        """Filter invalid/spacer/future readings and emit canonically ordered shards."""
        cutoff = causal_cutoff_ts_ms if causal_cutoff_ts_ms is not None else self._policy.causal_cutoff_ts_ms
        spacer_count = non_finite_count = future_count = duplicate_count = 0
        rejected: list[RejectedPlatenRecord] = []
        candidates: list[PlatenReading] = []

        for r in readings:
            if r.is_spacer_pad:
                spacer_count += 1
                rejected.append(RejectedPlatenRecord(r.billet_id, r.press_bay, r.daylight_tier, "spacer_pad_masked"))
            elif not r.press_bay or not r.billet_id:
                rejected.append(RejectedPlatenRecord(r.billet_id, r.press_bay, r.daylight_tier, "missing_identity"))
            elif not (self._policy.min_daylight_tier <= r.daylight_tier <= self._policy.max_daylight_tier):
                rejected.append(RejectedPlatenRecord(r.billet_id, r.press_bay, r.daylight_tier, "tier_out_of_range"))
            elif not is_reading_finite(r):
                non_finite_count += 1
                rejected.append(RejectedPlatenRecord(r.billet_id, r.press_bay, r.daylight_tier, "non_finite_sensor_value"))
            elif cutoff is not None and r.cycle_ts_ms > cutoff:
                future_count += 1
                rejected.append(RejectedPlatenRecord(r.billet_id, r.press_bay, r.daylight_tier, "causal_cutoff_exceeded"))
            else:
                candidates.append(r)

        candidates.sort(key=lambda r: (r.press_bay, r.daylight_tier, r.billet_id, r.cycle_ts_ms, r.resin_formula_rev))
        valid: list[PlatenReading] = []
        seen: set[tuple[str, int, str]] = set()
        for item in candidates:
            ident = item.canonical_identity()
            if not self._policy.allow_duplicate_billets and ident in seen:
                duplicate_count += 1
                rejected.append(RejectedPlatenRecord(item.billet_id, item.press_bay, item.daylight_tier, "duplicate_billet_identity"))
                continue
            seen.add(ident)
            valid.append(item)

        buckets: dict[int, list[PlatenReading]] = {i: [] for i in range(self._policy.shard_count)}
        for item in valid:
            skey = compute_shard_key(item.press_bay, item.daylight_tier, item.billet_id, self._policy.shard_count)
            buckets[skey.shard_id].append(item)

        return IntakeBatchResult(
            valid_readings=tuple(valid),
            shard_map={sid: tuple(items) for sid, items in buckets.items()},
            rejected=tuple(rejected),
            spacer_pad_count=spacer_count,
            non_finite_count=non_finite_count,
            future_cutoff_count=future_count,
            duplicate_count=duplicate_count,
            canonical_digest=compute_canonical_digest(valid),
        )

    def partition_micro_batches(
        self, readings: Iterable[PlatenReading], batch_size: int
    ) -> list[tuple[PlatenReading, ...]]:
        """Split a sequence of readings into deterministic micro-batches."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        items = list(readings)
        return [tuple(items[i : i + batch_size]) for i in range(0, len(items), batch_size)]
