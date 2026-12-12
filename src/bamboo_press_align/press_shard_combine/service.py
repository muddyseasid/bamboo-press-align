"""Fixed-point 10^11 scaled-integer associative shard combination and retraction."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import json
from typing import Iterable, Sequence

from bamboo_press_align.glue_bond_norm.contracts import NormalizedPlatenRow
from bamboo_press_align.press_shard_combine.contracts import (
    BayResidualMicroStats,
    CombinedPlatenSummary,
    PlatenShardAggregate,
    RetractionDelta,
    ShardCombineConfig,
)


def quantize_to_micro(value: Decimal | float, scale: int) -> int:
    """Convert a real value to an exact scaled integer micro-unit with round-half-even."""
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    return int((dec * Decimal(scale)).to_integral_value(rounding=ROUND_HALF_EVEN))


def dequantize_mean(total_micro: int, count: int, scale: int) -> float:
    """Decode an exact integer micro-unit sum into a deterministic floating-point mean."""
    if count <= 0:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 34
        return float(Decimal(total_micro) / (Decimal(count) * Decimal(scale)))


def _combine_bay_groups(
    positive_groups: Iterable[tuple[BayResidualMicroStats, ...]],
    negative_group: tuple[BayResidualMicroStats, ...] = (),
) -> tuple[BayResidualMicroStats, ...]:
    acc: dict[str, list[int]] = {}
    for group in positive_groups:
        for item in group:
            slot = acc.setdefault(item.press_bay, [0, 0, 0])
            slot[0] += item.count
            slot[1] += item.residual_sum_micro
            slot[2] += item.sq_residual_sum_micro
    for item in negative_group:
        slot = acc.setdefault(item.press_bay, [0, 0, 0])
        slot[0] -= item.count
        slot[1] -= item.residual_sum_micro
        slot[2] -= item.sq_residual_sum_micro
    return tuple(
        BayResidualMicroStats(bay, vals[0], vals[1], max(0, vals[2]))
        for bay, vals in sorted(acc.items())
        if vals[0] > 0
    )


def compute_aggregate_digest(aggregate: PlatenShardAggregate) -> str:
    """Compute a deterministic SHA-256 digest solely from exact integer accumulators."""
    canonical = {
        "sample_count": aggregate.sample_count,
        "feature_sums_micro": list(aggregate.feature_sums_micro),
        "target_sum_micro": aggregate.target_sum_micro,
        "grad_sums_micro": list(aggregate.grad_sums_micro),
        "sq_error_sum_micro": aggregate.sq_error_sum_micro,
        "bay_stats": [
            [b.press_bay, b.count, b.residual_sum_micro, b.sq_residual_sum_micro]
            for b in sorted(aggregate.bay_stats, key=lambda x: x.press_bay)
        ],
    }
    return hashlib.sha256(json.dumps(canonical, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


class PressShardCombineService:
    """Reduces normalized platen rows into exact fixed-point integer shard aggregates."""

    def __init__(self, config: ShardCombineConfig | None = None) -> None:
        self._config = config or ShardCombineConfig()
        if not (6 <= self._config.scale_exponent <= 18):
            raise ValueError("scale_exponent must be between 6 and 18")

    @property
    def scale(self) -> int:
        return self._config.scale

    def empty_aggregate(self, shard_label: str = "empty") -> PlatenShardAggregate:
        return PlatenShardAggregate(shard_label, 0, (0, 0, 0, 0), 0, (0, 0, 0, 0, 0), 0, ())

    def reduce_rows(
        self,
        rows: Iterable[NormalizedPlatenRow],
        weights: Sequence[float],
        shard_label: str = "shard",
    ) -> PlatenShardAggregate:
        """Accumulate exact 10^11 micro-unit feature, residual, and gradient sums."""
        if len(weights) != 5:
            raise ValueError("weights must contain 4 feature weights plus 1 bias weight")
        scale = self._config.scale
        w_dec = [Decimal(str(w)) for w in weights]
        f_sums, g_sums = [0, 0, 0, 0], [0, 0, 0, 0, 0]
        target_sum = sq_err_sum = count = 0
        bay_acc: dict[str, list[int]] = {}

        with localcontext() as ctx:
            ctx.prec = 34
            for row in rows:
                z_dec = [Decimal(str(v)) for v in row.normalized_features]
                y_dec = Decimal(str(row.target_shear_mpa))
                pred = w_dec[4] + sum((w_dec[i] * z_dec[i] for i in range(4)), Decimal("0"))
                residual = pred - y_dec
                for i in range(4):
                    f_sums[i] += quantize_to_micro(z_dec[i], scale)
                    g_sums[i] += quantize_to_micro(residual * z_dec[i], scale)
                g_sums[4] += quantize_to_micro(residual, scale)
                target_sum += quantize_to_micro(y_dec, scale)
                res_m, sq_m = quantize_to_micro(residual, scale), quantize_to_micro(residual * residual, scale)
                sq_err_sum += sq_m
                count += 1
                slot = bay_acc.setdefault(row.press_bay, [0, 0, 0])
                slot[0] += 1
                slot[1] += res_m
                slot[2] += sq_m

        bay_stats = tuple(BayResidualMicroStats(b, v[0], v[1], v[2]) for b, v in sorted(bay_acc.items()))
        return PlatenShardAggregate(
            shard_label, count,
            (f_sums[0], f_sums[1], f_sums[2], f_sums[3]), target_sum,
            (g_sums[0], g_sums[1], g_sums[2], g_sums[3], g_sums[4]), sq_err_sum, bay_stats,
        )

    def combine_shards(self, shards: Iterable[PlatenShardAggregate], label: str = "combined") -> CombinedPlatenSummary:
        """Associatively combine partial integer shard aggregates into a bit-exact summary."""
        total_count = target_sum = sq_err_sum = 0
        f_sums, g_sums = [0, 0, 0, 0], [0, 0, 0, 0, 0]
        bay_groups: list[tuple[BayResidualMicroStats, ...]] = []
        for shard in shards:
            if shard.sample_count == 0:
                continue
            total_count += shard.sample_count
            for i in range(4):
                f_sums[i] += shard.feature_sums_micro[i]
            for i in range(5):
                g_sums[i] += shard.grad_sums_micro[i]
            target_sum += shard.target_sum_micro
            sq_err_sum += shard.sq_error_sum_micro
            bay_groups.append(shard.bay_stats)

        merged = PlatenShardAggregate(
            label, total_count,
            (f_sums[0], f_sums[1], f_sums[2], f_sums[3]), target_sum,
            (g_sums[0], g_sums[1], g_sums[2], g_sums[3], g_sums[4]), sq_err_sum,
            _combine_bay_groups(bay_groups),
        )
        return self.summarize(merged)

    def build_retraction_delta(
        self, revoked_batch_key: str, revoked_aggregate: PlatenShardAggregate, reason: str = "late_billet_revocation"
    ) -> RetractionDelta:
        """Create an exact fixed-point retraction delta from a previously committed aggregate."""
        return RetractionDelta(
            revoked_batch_key, reason, revoked_aggregate.sample_count,
            revoked_aggregate.feature_sums_micro, revoked_aggregate.target_sum_micro,
            revoked_aggregate.grad_sums_micro, revoked_aggregate.sq_error_sum_micro, revoked_aggregate.bay_stats,
        )

    def apply_retraction_delta(self, current: PlatenShardAggregate, delta: RetractionDelta) -> CombinedPlatenSummary:
        """Subtract a revoked batch delta cleanly from an existing aggregate."""
        new_count = current.sample_count - delta.sample_count
        if new_count < 0:
            raise ValueError("Retraction delta exceeds current sample count")
        new_f = tuple(current.feature_sums_micro[i] - delta.feature_sums_micro[i] for i in range(4))
        new_g = tuple(current.grad_sums_micro[i] - delta.grad_sums_micro[i] for i in range(5))
        updated = PlatenShardAggregate(
            f"{current.shard_label}:retracted", new_count,
            (new_f[0], new_f[1], new_f[2], new_f[3]),
            current.target_sum_micro - delta.target_sum_micro,
            (new_g[0], new_g[1], new_g[2], new_g[3], new_g[4]),
            max(0, current.sq_error_sum_micro - delta.sq_error_sum_micro),
            _combine_bay_groups([current.bay_stats], delta.bay_stats),
        )
        return self.summarize(updated)

    def summarize(self, aggregate: PlatenShardAggregate) -> CombinedPlatenSummary:
        """Decode exact integer totals into deterministic floats and a parity digest."""
        scale, n = self._config.scale, aggregate.sample_count
        mf = tuple(dequantize_mean(aggregate.feature_sums_micro[i], n, scale) for i in range(4))
        mg = tuple(dequantize_mean(aggregate.grad_sums_micro[i], n, scale) for i in range(5))
        return CombinedPlatenSummary(
            aggregate,
            (mf[0], mf[1], mf[2], mf[3]),
            dequantize_mean(aggregate.target_sum_micro, n, scale),
            (mg[0], mg[1], mg[2], mg[3], mg[4]),
            dequantize_mean(aggregate.sq_error_sum_micro, n, scale),
            compute_aggregate_digest(aggregate),
        )
