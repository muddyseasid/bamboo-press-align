"""Contracts for six-mode parity auditing, fault-replay verification, and memory benchmarking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParityModeReport:
    """Deterministic reduction result for one execution mode."""

    mode_name: str
    sample_count: int
    parity_digest: str
    weight_digest: str
    mean_sq_error: float
    updated_weights: tuple[float, float, float, float, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "mode_name": self.mode_name,
            "sample_count": self.sample_count,
            "parity_digest": self.parity_digest,
            "weight_digest": self.weight_digest,
            "mean_sq_error": self.mean_sq_error,
            "updated_weights": list(self.updated_weights),
        }


@dataclass(frozen=True)
class SixModeParityAudit:
    """Bit-level parity comparison across single, micro, full, shuffled, sharded, and padded modes."""

    all_modes_exact_match: bool
    reference_parity_digest: str
    reference_weight_digest: str
    norm_max_abs_diff: float
    modes: tuple[ParityModeReport, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "all_modes_exact_match": self.all_modes_exact_match,
            "reference_parity_digest": self.reference_parity_digest,
            "reference_weight_digest": self.reference_weight_digest,
            "norm_max_abs_diff": self.norm_max_abs_diff,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Structured report covering parity, retraction, rollback fencing, and lock conflicts."""

    passed: bool
    parity_exact: bool
    retraction_exact: bool
    rollback_fencing_ok: bool
    idempotency_and_conflict_ok: bool
    optimistic_lock_ok: bool
    details: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "parity_exact": self.parity_exact,
            "retraction_exact": self.retraction_exact,
            "rollback_fencing_ok": self.rollback_fencing_ok,
            "idempotency_and_conflict_ok": self.idempotency_and_conflict_ok,
            "optimistic_lock_ok": self.optimistic_lock_ok,
            "details": self.details,
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, P95 batch latency, and tracemalloc peak memory footprint."""

    total_items: int
    total_batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_kib: float
    final_parity_digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "total_items": self.total_items,
            "total_batches": self.total_batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 4),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "final_parity_digest": self.final_parity_digest,
        }
