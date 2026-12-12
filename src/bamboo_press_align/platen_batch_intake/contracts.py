"""Platen batch intake contracts for multi-daylight bamboo hot-press telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


FEATURE_NAMES: tuple[str, ...] = (
    "platen_temp_c",
    "hydraulic_mpa",
    "resin_solids_pct",
    "strip_moisture_pct",
)


@dataclass(frozen=True)
class CanonicalShardKey:
    """Deterministic shard routing identity for a bamboo billet platen slot."""

    press_bay: str
    daylight_tier: int
    billet_id: str
    shard_id: int

    def sort_tuple(self) -> tuple[str, int, str]:
        return (self.press_bay, self.daylight_tier, self.billet_id)


@dataclass(frozen=True)
class PlatenReading:
    """Single hot-press daylight billet telemetry and measured shear strength."""

    press_bay: str
    daylight_tier: int
    billet_id: str
    cycle_ts_ms: int
    resin_formula_rev: int
    platen_temp_c: float
    hydraulic_mpa: float
    resin_solids_pct: float
    strip_moisture_pct: float
    target_shear_mpa: float
    is_spacer_pad: bool = False

    def feature_vector(self) -> tuple[float, float, float, float]:
        return (
            self.platen_temp_c,
            self.hydraulic_mpa,
            self.resin_solids_pct,
            self.strip_moisture_pct,
        )

    def canonical_identity(self) -> tuple[str, int, str]:
        return (self.press_bay, self.daylight_tier, self.billet_id)

    def to_dict(self) -> dict[str, object]:
        return {
            "press_bay": self.press_bay,
            "daylight_tier": self.daylight_tier,
            "billet_id": self.billet_id,
            "cycle_ts_ms": self.cycle_ts_ms,
            "resin_formula_rev": self.resin_formula_rev,
            "platen_temp_c": self.platen_temp_c,
            "hydraulic_mpa": self.hydraulic_mpa,
            "resin_solids_pct": self.resin_solids_pct,
            "strip_moisture_pct": self.strip_moisture_pct,
            "target_shear_mpa": self.target_shear_mpa,
            "is_spacer_pad": self.is_spacer_pad,
        }


@dataclass(frozen=True)
class IntakePolicy:
    """Filtering and sharding rules applied during platen batch intake."""

    shard_count: int = 4
    causal_cutoff_ts_ms: int | None = None
    allow_duplicate_billets: bool = False
    min_daylight_tier: int = 1
    max_daylight_tier: int = 32


@dataclass(frozen=True)
class RejectedPlatenRecord:
    """Diagnostic record describing why an incoming reading was excluded."""

    billet_id: str
    press_bay: str
    daylight_tier: int
    reason: str


@dataclass(frozen=True)
class IntakeBatchResult:
    """Canonicalized, validated, and sharded platen readings for downstream reduction."""

    valid_readings: tuple[PlatenReading, ...]
    shard_map: Mapping[int, tuple[PlatenReading, ...]]
    rejected: tuple[RejectedPlatenRecord, ...] = field(default_factory=tuple)
    spacer_pad_count: int = 0
    non_finite_count: int = 0
    future_cutoff_count: int = 0
    duplicate_count: int = 0
    canonical_digest: str = ""
