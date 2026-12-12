"""Delamination void drift detection, overflow-safe reliability weights, and bay quarantine."""

from __future__ import annotations

import math
import statistics
from typing import Mapping

from bamboo_press_align.press_shard_combine.contracts import (
    FIXED_SCALE,
    CombinedPlatenSummary,
)
from bamboo_press_align.void_outlier_fence.contracts import (
    DriftGateDecision,
    FenceRevisionError,
    QuarantinedPlaten,
    VoidFenceConfig,
    VoidFenceState,
)


def compute_reliability_weights(
    raw_scores: Mapping[str, float],
    temperature: float = 1.0,
) -> dict[str, float]:
    """Normalize arbitrary extreme reliability scores without overflow or underflow."""
    if not raw_scores:
        return {}
    temp = temperature if temperature > 0.0 else 1.0

    finite_items: list[tuple[str, float]] = []
    for key in sorted(raw_scores.keys()):
        val = raw_scores[key]
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            finite_items.append((key, float(val) / temp))

    if not finite_items:
        uniform = 1.0 / float(len(raw_scores))
        return {key: uniform for key in sorted(raw_scores.keys())}

    max_score = max(score for _, score in finite_items)
    shifted_exp: dict[str, float] = {}
    total_exp = 0.0
    for key, score in finite_items:
        delta = score - max_score
        # Clamp extreme negative exponents cleanly to 0.0 without throwing underflow warnings.
        weight_num = 0.0 if delta < -700.0 else math.exp(delta)
        shifted_exp[key] = weight_num
        total_exp += weight_num

    if total_exp <= 0.0 or not math.isfinite(total_exp):
        uniform = 1.0 / float(len(finite_items))
        return {key: uniform for key, _ in finite_items}

    return {key: shifted_exp[key] / total_exp for key, _ in finite_items}


class VoidOutlierFenceService:
    """Monitors cross-batch bond residual drift and quarantines anomalous hot-press bays."""

    def __init__(
        self,
        config: VoidFenceConfig | None = None,
        initial_revision: int = 0,
    ) -> None:
        self._config = config or VoidFenceConfig()
        self._active_revision = initial_revision
        self._observed_batches = 0
        self._baseline_mse = 0.0
        self._baseline_mse_var = 0.0
        self._quarantined: dict[str, QuarantinedPlaten] = {}

    @property
    def active_revision(self) -> int:
        return self._active_revision

    def snapshot_state(self) -> VoidFenceState:
        ordered_q = tuple(
            self._quarantined[bay] for bay in sorted(self._quarantined.keys())
        )
        return VoidFenceState(
            active_revision=self._active_revision,
            observed_batches=self._observed_batches,
            baseline_mse=self._baseline_mse,
            baseline_mse_var=self._baseline_mse_var,
            quarantined_bays=ordered_q,
        )

    def is_bay_quarantined(self, press_bay: str) -> bool:
        return press_bay in self._quarantined

    def evaluate_batch(
        self,
        summary: CombinedPlatenSummary,
        expected_revision: int,
        new_revision: int,
        scale: int = FIXED_SCALE,
    ) -> DriftGateDecision:
        """Assess bay-level reliability, quarantine outlier bays, and track cross-batch drift."""
        if expected_revision != self._active_revision:
            raise FenceRevisionError(
                f"Void fence rejected stale revision {expected_revision}; active is {self._active_revision}"
            )

        bay_rms: dict[str, float] = {}
        for bay_stat in summary.aggregate.bay_stats:
            if bay_stat.count <= 0:
                continue
            mse = float(bay_stat.sq_residual_sum_micro) / (float(bay_stat.count) * float(scale))
            bay_rms[bay_stat.press_bay] = math.sqrt(max(0.0, mse))

        # Lower RMS residual yields higher reliability score.
        raw_reliability = {bay: -rms for bay, rms in bay_rms.items()}
        rel_weights = compute_reliability_weights(
            raw_reliability,
            temperature=self._config.temperature_scale,
        )

        newly_quarantined: list[QuarantinedPlaten] = []
        rms_values = [bay_rms[b] for b in sorted(bay_rms.keys())]
        if len(rms_values) >= 2:
            med_rms = statistics.median(rms_values)
            abs_devs = [abs(v - med_rms) for v in rms_values]
            mad = statistics.median(abs_devs)
            robust_scale = max(mad * 1.4826, 0.25)
            for bay in sorted(bay_rms.keys()):
                z_val = (bay_rms[bay] - med_rms) / robust_scale
                if z_val > self._config.quarantine_z_threshold:
                    record = QuarantinedPlaten(
                        press_bay=bay,
                        resin_revision=new_revision,
                        rms_residual=bay_rms[bay],
                        z_score=z_val,
                        reason="excessive_delamination_residual",
                    )
                    self._quarantined[bay] = record
                    newly_quarantined.append(record)
        elif len(rms_values) == 1 and self._observed_batches >= 1:
            bay = next(iter(bay_rms.keys()))
            baseline_rms = math.sqrt(max(self._baseline_mse, 0.0625))
            z_val = (bay_rms[bay] - baseline_rms) / max(baseline_rms * 0.5, 0.25)
            if z_val > self._config.quarantine_z_threshold:
                record = QuarantinedPlaten(
                    press_bay=bay,
                    resin_revision=new_revision,
                    rms_residual=bay_rms[bay],
                    z_score=z_val,
                    reason="single_bay_delamination_spike",
                )
                self._quarantined[bay] = record
                newly_quarantined.append(record)

        batch_mse = summary.mean_sq_error
        drift_z = 0.0
        if self._observed_batches >= 1:
            denom = math.sqrt(max(self._baseline_mse_var, 0.25))
            drift_z = (batch_mse - self._baseline_mse) / denom

        # Update running drift baseline only when batch is not purely anomalous.
        if not newly_quarantined:
            self._observed_batches += 1
            n = float(self._observed_batches)
            delta = batch_mse - self._baseline_mse
            self._baseline_mse += delta / n
            delta2 = batch_mse - self._baseline_mse
            if self._observed_batches > 1:
                self._baseline_mse_var = (
                    (self._baseline_mse_var * (n - 2.0) + delta * delta2) / (n - 1.0)
                )
            else:
                self._baseline_mse_var = 0.0

        self._active_revision = new_revision
        if newly_quarantined:
            status = "quarantine_triggered"
        elif drift_z >= self._config.drift_warning_threshold:
            status = "warn"
        else:
            status = "ok"

        accepted = len(newly_quarantined) < max(1, len(bay_rms))
        return DriftGateDecision(
            resin_revision=new_revision,
            status=status,
            batch_mse=batch_mse,
            drift_z_score=drift_z,
            reliability_weights=rel_weights,
            newly_quarantined=tuple(newly_quarantined),
            active_quarantined_bays=tuple(sorted(self._quarantined.keys())),
            accepted_for_commit=accepted,
        )

    def restore_state(self, state: VoidFenceState) -> VoidFenceState:
        """Atomically fence and restore drift baseline and quarantine list on rollback."""
        self._active_revision = state.active_revision
        self._observed_batches = state.observed_batches
        self._baseline_mse = state.baseline_mse
        self._baseline_mse_var = state.baseline_mse_var
        self._quarantined = {item.press_bay: item for item in state.quarantined_bays}
        return self.snapshot_state()
