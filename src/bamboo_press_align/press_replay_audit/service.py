"""Six-mode parity verifier, rollback/revocation fault-replay suite, and memory benchmark."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from bamboo_press_align.char_grad_scheduler import CharGradSchedulerService, RevisionFenceError
from bamboo_press_align.glue_bond_norm import GlueBondNormService, NormalizationSnapshot
from bamboo_press_align.lamination_wal_db import (
    LaminationWalDbService,
    LedgerConfig,
    LedgerConflictError,
    OptimisticLockError,
)
from bamboo_press_align.platen_batch_intake import IntakePolicy, PlatenBatchIntakeService, PlatenReading
from bamboo_press_align.press_replay_audit.contracts import (
    BenchmarkReport,
    FaultReplayReport,
    ParityModeReport,
    SixModeParityAudit,
)
from bamboo_press_align.press_shard_combine import PressShardCombineService
from bamboo_press_align.void_outlier_fence import FenceRevisionError, VoidOutlierFenceService


def generate_press_readings(
    count: int = 24,
    seed: int = 1507,
    base_ts_ms: int = 1_710_000_000_000,
    resin_rev: int = 1,
    temp_offset: float = 0.0,
    bays: Sequence[str] = ("BAY-A", "BAY-B", "BAY-C"),
) -> list[PlatenReading]:
    """Generate deterministic multi-daylight bamboo hot-press billet readings."""
    rng = random.Random(seed)
    readings: list[PlatenReading] = []
    for idx in range(count):
        temp_c = temp_offset + 158.0 + rng.uniform(-6.5, 6.5)
        hydraulic = 3.8 + rng.uniform(-0.45, 0.45)
        solids = 49.0 + rng.uniform(-2.8, 2.8)
        moisture = 9.2 + rng.uniform(-1.6, 1.6)
        shear = (
            12.4
            + 0.045 * (temp_c - temp_offset - 158.0)
            + 1.15 * (hydraulic - 3.8)
            + 0.12 * (solids - 49.0)
            - 0.35 * (moisture - 9.2)
            + rng.uniform(-0.18, 0.18)
        )
        readings.append(
            PlatenReading(
                press_bay=bays[idx % len(bays)],
                daylight_tier=(idx % 8) + 1,
                billet_id=f"BLT-{seed}-{idx:04d}",
                cycle_ts_ms=base_ts_ms + idx * 1000,
                resin_formula_rev=resin_rev,
                platen_temp_c=round(temp_c, 6),
                hydraulic_mpa=round(hydraulic, 6),
                resin_solids_pct=round(solids, 6),
                strip_moisture_pct=round(moisture, 6),
                target_shear_mpa=round(shear, 6),
            )
        )
    return readings


def generate_delamination_readings(
    count: int = 12,
    seed: int = 999,
    base_ts_ms: int = 1_710_000_000_000,
) -> list[PlatenReading]:
    """Generate a sampled delaminated batch: normal telemetry with collapsed shear on a bad bay."""
    base = generate_press_readings(
        count=count, seed=seed, base_ts_ms=base_ts_ms, resin_rev=3, bays=("BAY-DEL", "BAY-A")
    )
    defective: list[PlatenReading] = []
    for i, reading in enumerate(base):
        if i % 2 == 0:
            defective.append(
                PlatenReading(
                    press_bay="BAY-DEL",
                    daylight_tier=(i % 8) + 1,
                    billet_id=f"DELAM-{seed}-{i:04d}",
                    cycle_ts_ms=reading.cycle_ts_ms,
                    resin_formula_rev=3,
                    platen_temp_c=reading.platen_temp_c,
                    hydraulic_mpa=reading.hydraulic_mpa,
                    resin_solids_pct=reading.resin_solids_pct,
                    strip_moisture_pct=reading.strip_moisture_pct,
                    target_shear_mpa=round(3.2 + (i % 5) * 0.35, 6),
                )
            )
        else:
            defective.append(reading)
    return defective


class PressReplayAuditService:
    """Runs six-mode parity checks, fault-replay drills, and bounded-memory benchmarks."""

    def __init__(self, shard_count: int = 4) -> None:
        self._shard_count = shard_count

    def _run_chunked_mode(
        self,
        mode_name: str,
        chunks: Sequence[Sequence[PlatenReading]],
        ref_norm: NormalizationSnapshot,
        cutoff_ts_ms: int | None = None,
    ) -> tuple[ParityModeReport, NormalizationSnapshot]:
        intake = PlatenBatchIntakeService(IntakePolicy(self._shard_count, causal_cutoff_ts_ms=cutoff_ts_ms))
        norm, combiner, scheduler = GlueBondNormService(), PressShardCombineService(), CharGradSchedulerService()
        probe_weights = scheduler.lookahead_weights()
        merged_norm: NormalizationSnapshot | None = None
        partials = []
        for idx, chunk in enumerate(chunks):
            ing = intake.ingest(chunk, causal_cutoff_ts_ms=cutoff_ts_ms)
            if not ing.valid_readings:
                continue
            snap = norm.fit_snapshot(ing.valid_readings, resin_revision=1)
            merged_norm = snap if merged_norm is None else norm.merge_snapshots(merged_norm, snap, 1)
            partials.append(combiner.reduce_rows(norm.transform_readings(ing.valid_readings, ref_norm), probe_weights, f"{mode_name}-{idx}"))

        summary = combiner.combine_shards(partials, label=mode_name)
        step = scheduler.apply_combined_summary(summary, expected_revision=0, new_revision=1)
        report = ParityModeReport(
            mode_name, summary.aggregate.sample_count, summary.parity_digest,
            step.weight_digest, summary.mean_sq_error, step.updated_weights,
        )
        return report, (merged_norm if merged_norm is not None else norm.baseline_snapshot)

    def run_six_mode_parity_audit(self, count: int = 24, seed: int = 1507) -> SixModeParityAudit:
        """Verify bit-exact equivalence across single, micro, full, shuffled, sharded, and padded modes."""
        base = generate_press_readings(count=count, seed=seed)
        max_ts = max(r.cycle_ts_ms for r in base)
        intake, norm = PlatenBatchIntakeService(IntakePolicy(self._shard_count)), GlueBondNormService()
        ref_norm = norm.fit_snapshot(base, resin_revision=1)

        shuffled = list(base)
        random.Random(seed + 77).shuffle(shuffled)
        sharded_res = intake.ingest(base)
        shard_chunks = [sharded_res.shard_map[k] for k in sorted(sharded_res.shard_map) if sharded_res.shard_map[k]]

        padded = list(base)
        padded.insert(3, PlatenReading("BAY-A", 1, "PAD-001", max_ts - 100, 1, 999.0, 9.0, 90.0, 20.0, 0.0, True))
        padded.insert(7, PlatenReading("BAY-B", 2, "NAN-001", max_ts - 50, 1, math.nan, 3.8, 49.0, 9.0, 12.0, False))
        padded.append(PlatenReading("BAY-C", 3, "FUT-001", max_ts + 5000, 1, 160.0, 4.0, 50.0, 9.0, 13.0, False))

        specs = [
            ("single", [[r] for r in base], max_ts),
            ("micro", intake.partition_micro_batches(base, 4), max_ts),
            ("full", [base], max_ts),
            ("shuffled", intake.partition_micro_batches(shuffled, 5), max_ts),
            ("sharded", shard_chunks, max_ts),
            ("padded", intake.partition_micro_batches(padded, 6), max_ts),
        ]
        reports: list[ParityModeReport] = []
        max_diff = 0.0
        for name, chunks, cutoff in specs:
            rep, snap = self._run_chunked_mode(name, chunks, ref_norm, cutoff)
            reports.append(rep)
            for i in range(4):
                max_diff = max(max_diff, abs(snap.feature_stats[i].variance - ref_norm.feature_stats[i].variance))

        ref_d, ref_w = reports[0].parity_digest, reports[0].weight_digest
        exact = all(r.parity_digest == ref_d and r.weight_digest == ref_w and r.sample_count == count for r in reports)
        return SixModeParityAudit(exact, ref_d, ref_w, max_diff, tuple(reports))

    def run_fault_replay(self) -> FaultReplayReport:
        """Exercise 6-mode parity, late revocation, rollback fencing, and lock/idempotency conflicts."""
        parity = self.run_six_mode_parity_audit(count=24, seed=1507)
        intake = PlatenBatchIntakeService(IntakePolicy(self._shard_count))
        norm, combiner = GlueBondNormService(), PressShardCombineService()
        scheduler, fence = CharGradSchedulerService(), VoidOutlierFenceService()
        db = LaminationWalDbService(LedgerConfig(db_path=":memory:"))

        try:
            empty_agg = combiner.empty_aggregate("genesis")
            db.initialize_genesis(
                scheduler.state, norm.baseline_snapshot, fence.snapshot_state(),
                empty_agg, combiner.summarize(empty_agg).parity_digest,
            )
            batch_a = generate_press_readings(count=12, seed=101)
            batch_b = generate_press_readings(count=12, seed=202)
            ref_norm = norm.fit_snapshot(batch_a + batch_b, resin_revision=1)
            norm.update_baseline(ref_norm)

            probe_w = scheduler.lookahead_weights()
            agg_a = combiner.reduce_rows(norm.transform_readings(batch_a, ref_norm), probe_w, "batch-a")
            agg_b = combiner.reduce_rows(norm.transform_readings(batch_b, ref_norm), probe_w, "batch-b")
            sum_a, sum_ab = combiner.summarize(agg_a), combiner.combine_shards([agg_a, agg_b], "ab")
            retracted = combiner.apply_retraction_delta(
                sum_ab.aggregate, combiner.build_retraction_delta("batch-b", agg_b, "moisture_drift")
            )
            retraction_exact = retracted.parity_digest == sum_a.parity_digest

            fence.evaluate_batch(sum_a, expected_revision=0, new_revision=1)
            scheduler.apply_combined_summary(sum_a, expected_revision=0, new_revision=1)
            digest_a = intake.ingest(batch_a).canonical_digest

            def _commit(key: str, exp_rev: int, pd: str, bagg: object, cagg: object, p_dig: str) -> object:
                return db.commit_batch(
                    key, exp_rev, pd, bagg, cagg, p_dig,  # type: ignore[arg-type]
                    scheduler.state, norm.baseline_snapshot, fence.snapshot_state(),
                )

            rec_1 = _commit("batch-a", 0, digest_a, agg_a, sum_a.aggregate, sum_a.parity_digest)
            replay_rec = _commit("batch-a", 0, digest_a, agg_a, sum_a.aggregate, sum_a.parity_digest)
            conflict_caught = False
            try:
                _commit("batch-a", 1, "mutated-digest", agg_a, sum_a.aggregate, sum_a.parity_digest)
            except LedgerConflictError:
                conflict_caught = True
            idempotency_ok = replay_rec.replayed and (replay_rec.revision_id == rec_1.revision_id) and conflict_caught  # type: ignore[attr-defined]

            opt_lock_caught = False
            try:
                _commit("batch-stale", 0, "stale-p", agg_b, sum_ab.aggregate, sum_ab.parity_digest)
            except OptimisticLockError:
                opt_lock_caught = True

            scheduler.stage_aggregate(agg_b, expected_revision=1)
            anomalous = list(batch_b) + [
                PlatenReading("BAY-Z", 4, "OUT-001", 1_710_000_099_000, 2, 160.0, 3.8, 49.0, 9.0, 48.0),
                PlatenReading("BAY-Z", 5, "OUT-002", 1_710_000_100_000, 2, 160.0, 3.8, 49.0, 9.0, 49.0),
            ]
            agg_anom = combiner.reduce_rows(norm.transform_readings(anomalous, ref_norm), scheduler.lookahead_weights(), "anom")
            sum_anom = combiner.summarize(agg_anom)
            dec_2 = fence.evaluate_batch(sum_anom, expected_revision=1, new_revision=2)
            scheduler.apply_combined_summary(sum_anom, expected_revision=1, new_revision=2)
            _commit(
                "batch-anom", 1, intake.ingest(anomalous).canonical_digest, agg_anom,
                combiner.combine_shards([agg_a, agg_anom]).aggregate, sum_anom.parity_digest,
            )

            rb = db.rollback_to_revision(1, reason="quarantined_bay_rollback")
            norm.reset_for_revision(1, rb.restored_record.norm_snapshot)
            scheduler.rollback_to_state(rb.restored_record.weight_state)
            fence.restore_state(rb.restored_record.fence_state)

            stale_sched, stale_fence = False, False
            try:
                scheduler.stage_aggregate(agg_b, expected_revision=2)
            except RevisionFenceError:
                stale_sched = True
            try:
                fence.evaluate_batch(sum_a, expected_revision=2, new_revision=3)
            except FenceRevisionError:
                stale_fence = True

            rollback_ok = (
                "BAY-Z" in dec_2.active_quarantined_bays
                and not fence.is_bay_quarantined("BAY-Z")
                and scheduler.staged_buffer().staged_batches == 0
                and scheduler.state.active_revision == 1
                and stale_sched
                and stale_fence
            )
        finally:
            db.close()

        passed = parity.all_modes_exact_match and retraction_exact and rollback_ok and idempotency_ok and opt_lock_caught
        return FaultReplayReport(
            passed, parity.all_modes_exact_match, retraction_exact, rollback_ok, idempotency_ok, opt_lock_caught,
            {
                "parity_reference_digest": parity.reference_parity_digest,
                "norm_max_abs_diff": parity.norm_max_abs_diff,
                "retracted_digest": retracted.parity_digest,
                "restored_revision": rb.restored_revision,
            },
        )

    def run_benchmark(self, items: int = 800, batches: int = 16) -> BenchmarkReport:
        """Measure micro-batch throughput, P95 latency, and bounded tracemalloc peak memory."""
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive")
        intake, norm = PlatenBatchIntakeService(IntakePolicy(self._shard_count)), GlueBondNormService()
        combiner, scheduler = PressShardCombineService(), CharGradSchedulerService()

        all_readings = generate_press_readings(count=items, seed=1507)
        chunks = intake.partition_micro_batches(all_readings, max(1, math.ceil(items / batches)))
        ref_norm = norm.fit_snapshot(chunks[0], resin_revision=1)

        latencies: list[float] = []
        partials = []
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()
        for idx, chunk in enumerate(chunks):
            b0 = time.perf_counter()
            ing = intake.ingest(chunk)
            partials.append(
                combiner.reduce_rows(norm.transform_readings(ing.valid_readings, ref_norm), scheduler.lookahead_weights(), f"b-{idx}")
            )
            latencies.append((time.perf_counter() - b0) * 1000.0)
        combined = combiner.combine_shards(partials, label="bench-total")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        latencies.sort()
        p95_ms = latencies[max(0, min(len(latencies) - 1, int(math.ceil(0.95 * len(latencies))) - 1))]
        return BenchmarkReport(
            items, len(chunks), elapsed_ms, float(items) / max(elapsed_ms / 1000.0, 1e-6),
            p95_ms, float(peak_bytes) / 1024.0, combined.parity_digest,
        )

    def run_reconciliation_drill(self, pipeline: object, items: int = 1000) -> dict[str, object]:
        """End-to-end withdrawal -> scoped correction -> clean new-press -> replay parity drill.

        Compares the corrected pipeline against a clean counterfactual that never ingested
        the delaminated batch, replays old batches in shuffled order, verifies the evidence
        chain, and re-runs the thousand-billet resource benchmark against conservative limits.
        """
        from bamboo_press_align.pipeline import BambooPressPipeline

        if items <= 0:
            raise ValueError("items must be positive")

        good_1 = generate_press_readings(count=12, seed=101)
        delam = generate_delamination_readings(count=12, seed=999)
        new_press = generate_press_readings(count=12, seed=303)

        clean = BambooPressPipeline(db_path=":memory:")
        try:
            clean_first = clean.ingest_batch("drill-good-1", good_1, expected_revision=0)
            clean_new = clean.ingest_batch("drill-new-press", new_press, expected_revision=1)
            clean_weights = list(clean_new["updated_weights"])  # type: ignore[index]
            clean_preds = clean.predict_shear(new_press)  # type: ignore[attr-defined]
        finally:
            clean.close()

        first_receipts: dict[str, dict[str, object]] = {}
        first_receipts["drill-good-1"] = pipeline.ingest_batch(  # type: ignore[attr-defined]
            "drill-good-1", good_1, expected_revision=0
        )
        first_receipts["drill-delam"] = pipeline.ingest_batch(  # type: ignore[attr-defined]
            "drill-delam", delam, expected_revision=1
        )
        withdrawal = pipeline.revoke_batch(  # type: ignore[attr-defined]
            "drill-delam", reason="sampling_inspection_withdrawal"
        )
        correction_rev = int(withdrawal["revoked_at_revision"])  # type: ignore[arg-type]
        corrected_new = pipeline.ingest_batch(  # type: ignore[attr-defined]
            "drill-new-press", new_press, expected_revision=correction_rev
        )
        corrected_weights = list(corrected_new["updated_weights"])  # type: ignore[index]
        corrected_preds = pipeline.predict_shear(new_press)  # type: ignore[attr-defined]

        weight_max_diff = max(abs(float(a) - float(b)) for a, b in zip(clean_weights, corrected_weights))
        pred_max_diff = max(abs(a - b) for a, b in zip(clean_preds, corrected_preds))
        digest_match = (
            corrected_new["batch_parity_digest"] == clean_new["batch_parity_digest"]
            and corrected_new["cumulative_parity_digest"] == clean_new["cumulative_parity_digest"]
            and corrected_new["drift_status"] == clean_new["drift_status"]
        )

        # Out-of-order replay of every old batch (including the withdrawn key) must echo
        # the exact initial receipt fields.
        replay_inputs = {
            "drill-good-1": good_1,
            "drill-delam": delam,
            "drill-new-press": new_press,
        }
        replay_order = ["drill-new-press", "drill-delam", "drill-good-1"]
        random.Random(4242).shuffle(replay_order)
        replay_parity = True
        replay_details: dict[str, object] = {}
        for key in replay_order:
            replay = pipeline.ingest_batch(key, replay_inputs[key])  # type: ignore[attr-defined]
            first = first_receipts.get(key) or (
                corrected_new if key == "drill-new-press" else None
            )
            if first is None:
                continue
            mismatches: list[str] = []
            for field in (
                "revision_id", "valid_samples", "rejected_samples", "batch_parity_digest",
                "cumulative_parity_digest", "weight_digest", "updated_weights",
                "drift_status", "quarantined_bays",
            ):
                if first.get(field) != replay.get(field):
                    mismatches.append(field)
            if not replay.get("replayed") or mismatches:
                replay_parity = False
                replay_details[key] = {"replayed": replay.get("replayed"), "mismatches": mismatches}
            else:
                replay_details[key] = {"replayed": True, "mismatches": []}

        report = pipeline.get_reconciliation_report()  # type: ignore[attr-defined]
        chain_valid = bool(report["chain_valid"])
        evidence = report["evidence"][-1] if report["evidence"] else None  # type: ignore[index]
        checks = (evidence or {}).get("checks", {}) if isinstance(evidence, dict) else {}

        bench = self.run_benchmark(items=items, batches=max(1, math.ceil(items / 50)))
        resource_ok = bench.elapsed_ms < 15_000.0 and bench.peak_memory_kib < 250_000.0

        passed = bool(
            weight_max_diff <= 1e-12
            and pred_max_diff <= 1e-9
            and digest_match
            and replay_parity
            and chain_valid
            and checks.get("retraction_matches_rebuild") is True
            and checks.get("correction_digest_matches_rebuild") is True
            and resource_ok
        )
        return {
            "passed": passed,
            "scenario": "sampled_delamination_withdrawal_then_new_press_and_shuffled_replay",
            "correction_method": withdrawal.get("correction_method"),
            "correction_revision": correction_rev,
            "weight_max_abs_diff": weight_max_diff,
            "prediction_max_abs_diff": pred_max_diff,
            "clean_counterfactual_digest_match": digest_match,
            "replay_receipt_parity": replay_parity,
            "replay_details": replay_details,
            "evidence_chain_valid": chain_valid,
            "evidence_count": report["evidence_count"],
            "latest_evidence": evidence,
            "cross_checks": checks,
            "benchmark": bench.to_dict(),
            "resource_limits": {
                "max_elapsed_ms": 15_000.0,
                "max_peak_memory_kib": 250_000.0,
            },
            "resource_within_limits": resource_ok,
        }
