"""Contracts for first-valid-platen shifted central-moment feature scaling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class NormConfig:
    """Configuration for shifted central-moment normalization and safety floors."""

    decimal_precision: int = 34
    variance_floor: float = 1e-12
    ddof: int = 0


@dataclass(frozen=True)
class FeatureMomentStats:
    """High-precision shifted central moments for one hot-press sensor channel."""

    feature_name: str
    count: int
    anchor_str: str
    mean_str: str
    m2_str: str
    variance: float
    std_dev: float
    is_empty: bool = False
    is_zero_variance: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "anchor_str": self.anchor_str,
            "mean_str": self.mean_str,
            "m2_str": self.m2_str,
            "variance": self.variance,
            "std_dev": self.std_dev,
            "is_empty": self.is_empty,
            "is_zero_variance": self.is_zero_variance,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "FeatureMomentStats":
        return cls(
            feature_name=str(payload["feature_name"]),
            count=int(payload["count"]),
            anchor_str=str(payload["anchor_str"]),
            mean_str=str(payload["mean_str"]),
            m2_str=str(payload["m2_str"]),
            variance=float(payload["variance"]),
            std_dev=float(payload["std_dev"]),
            is_empty=bool(payload.get("is_empty", False)),
            is_zero_variance=bool(payload.get("is_zero_variance", False)),
        )


@dataclass(frozen=True)
class NormalizationSnapshot:
    """Immutable snapshot of per-feature press statistics anchored at a revision."""

    resin_revision: int
    sample_count: int
    feature_stats: tuple[FeatureMomentStats, ...]
    empty_tier: bool = False

    def by_name(self) -> dict[str, FeatureMomentStats]:
        return {stat.feature_name: stat for stat in self.feature_stats}

    def to_dict(self) -> dict[str, object]:
        return {
            "resin_revision": self.resin_revision,
            "sample_count": self.sample_count,
            "empty_tier": self.empty_tier,
            "feature_stats": [s.to_dict() for s in self.feature_stats],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "NormalizationSnapshot":
        raw_stats = payload.get("feature_stats", [])
        stats = tuple(FeatureMomentStats.from_dict(item) for item in raw_stats)  # type: ignore[union-attr]
        return cls(
            resin_revision=int(payload["resin_revision"]),
            sample_count=int(payload["sample_count"]),
            feature_stats=stats,
            empty_tier=bool(payload.get("empty_tier", False)),
        )


@dataclass(frozen=True)
class NormalizedPlatenRow:
    """Billet reading with standardized features and retained canonical identity."""

    press_bay: str
    daylight_tier: int
    billet_id: str
    cycle_ts_ms: int
    resin_formula_rev: int
    normalized_features: tuple[float, float, float, float]
    target_shear_mpa: float
    zero_variance_mask: tuple[bool, bool, bool, bool] = field(
        default=(False, False, False, False)
    )
