"""Contracts for fixed-point 10^11 scaled-integer associative shard combination."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


FIXED_SCALE_EXP: int = 11
FIXED_SCALE: int = 10**FIXED_SCALE_EXP


@dataclass(frozen=True)
class ShardCombineConfig:
    """Configuration for fixed-point micro-unit scaling and reduction."""

    scale_exponent: int = FIXED_SCALE_EXP

    @property
    def scale(self) -> int:
        return 10**self.scale_exponent


@dataclass(frozen=True)
class BayResidualMicroStats:
    """Exact fixed-point residual accumulator per hot-press bay."""

    press_bay: str
    count: int
    residual_sum_micro: int
    sq_residual_sum_micro: int

    def to_dict(self) -> dict[str, object]:
        return {
            "press_bay": self.press_bay,
            "count": self.count,
            "residual_sum_micro": self.residual_sum_micro,
            "sq_residual_sum_micro": self.sq_residual_sum_micro,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "BayResidualMicroStats":
        return cls(
            press_bay=str(payload["press_bay"]),
            count=int(payload["count"]),
            residual_sum_micro=int(payload["residual_sum_micro"]),
            sq_residual_sum_micro=int(payload["sq_residual_sum_micro"]),
        )


@dataclass(frozen=True)
class PlatenShardAggregate:
    """Exact integer micro-unit partial aggregate for a shard or micro-batch."""

    shard_label: str
    sample_count: int
    feature_sums_micro: tuple[int, int, int, int]
    target_sum_micro: int
    grad_sums_micro: tuple[int, int, int, int, int]
    sq_error_sum_micro: int
    bay_stats: tuple[BayResidualMicroStats, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "shard_label": self.shard_label,
            "sample_count": self.sample_count,
            "feature_sums_micro": list(self.feature_sums_micro),
            "target_sum_micro": self.target_sum_micro,
            "grad_sums_micro": list(self.grad_sums_micro),
            "sq_error_sum_micro": self.sq_error_sum_micro,
            "bay_stats": [b.to_dict() for b in self.bay_stats],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "PlatenShardAggregate":
        f_sums = payload["feature_sums_micro"]
        g_sums = payload["grad_sums_micro"]
        raw_bays = payload.get("bay_stats", [])
        return cls(
            shard_label=str(payload["shard_label"]),
            sample_count=int(payload["sample_count"]),
            feature_sums_micro=(int(f_sums[0]), int(f_sums[1]), int(f_sums[2]), int(f_sums[3])),  # type: ignore[index]
            target_sum_micro=int(payload["target_sum_micro"]),
            grad_sums_micro=(
                int(g_sums[0]),  # type: ignore[index]
                int(g_sums[1]),  # type: ignore[index]
                int(g_sums[2]),  # type: ignore[index]
                int(g_sums[3]),  # type: ignore[index]
                int(g_sums[4]),  # type: ignore[index]
            ),
            sq_error_sum_micro=int(payload["sq_error_sum_micro"]),
            bay_stats=tuple(BayResidualMicroStats.from_dict(b) for b in raw_bays),  # type: ignore[union-attr]
        )


@dataclass(frozen=True)
class RetractionDelta:
    """Exact fixed-point subtraction delta used when revoking a late or faulty batch."""

    revoked_batch_key: str
    reason: str
    sample_count: int
    feature_sums_micro: tuple[int, int, int, int]
    target_sum_micro: int
    grad_sums_micro: tuple[int, int, int, int, int]
    sq_error_sum_micro: int
    bay_stats: tuple[BayResidualMicroStats, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CombinedPlatenSummary:
    """Bit-exact merged aggregate across all shards with decoded floating-point views."""

    aggregate: PlatenShardAggregate
    mean_features: tuple[float, float, float, float]
    mean_target_shear_mpa: float
    mean_gradient: tuple[float, float, float, float, float]
    mean_sq_error: float
    parity_digest: str
