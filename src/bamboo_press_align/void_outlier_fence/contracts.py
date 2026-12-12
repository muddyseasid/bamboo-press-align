"""Contracts for delamination void drift detection, reliability weights, and bay quarantine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


class FenceRevisionError(RuntimeError):
    """Raised when void-fence evaluation references a stale resin revision."""


@dataclass(frozen=True)
class VoidFenceConfig:
    """Thresholds controlling delamination drift alerts and outlier press-bay quarantine."""

    quarantine_z_threshold: float = 3.5
    drift_warning_threshold: float = 2.2
    min_baseline_samples: int = 4
    temperature_scale: float = 1.0


@dataclass(frozen=True)
class QuarantinedPlaten:
    """Record describing an anomalous hot-press bay quarantined from model commits."""

    press_bay: str
    resin_revision: int
    rms_residual: float
    z_score: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "press_bay": self.press_bay,
            "resin_revision": self.resin_revision,
            "rms_residual": self.rms_residual,
            "z_score": self.z_score,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "QuarantinedPlaten":
        return cls(
            press_bay=str(payload["press_bay"]),
            resin_revision=int(payload["resin_revision"]),
            rms_residual=float(payload["rms_residual"]),
            z_score=float(payload["z_score"]),
            reason=str(payload["reason"]),
        )


@dataclass(frozen=True)
class VoidFenceState:
    """Serializable drift baseline and quarantine registry bound to a revision."""

    active_revision: int
    observed_batches: int
    baseline_mse: float
    baseline_mse_var: float
    quarantined_bays: tuple[QuarantinedPlaten, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "active_revision": self.active_revision,
            "observed_batches": self.observed_batches,
            "baseline_mse": self.baseline_mse,
            "baseline_mse_var": self.baseline_mse_var,
            "quarantined_bays": [q.to_dict() for q in self.quarantined_bays],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "VoidFenceState":
        raw_q = payload.get("quarantined_bays", [])
        return cls(
            active_revision=int(payload["active_revision"]),
            observed_batches=int(payload["observed_batches"]),
            baseline_mse=float(payload["baseline_mse"]),
            baseline_mse_var=float(payload["baseline_mse_var"]),
            quarantined_bays=tuple(QuarantinedPlaten.from_dict(item) for item in raw_q),  # type: ignore[union-attr]
        )


@dataclass(frozen=True)
class DriftGateDecision:
    """Evaluation outcome for a batch including reliability weights and quarantine actions."""

    resin_revision: int
    status: str
    batch_mse: float
    drift_z_score: float
    reliability_weights: Mapping[str, float]
    newly_quarantined: tuple[QuarantinedPlaten, ...]
    active_quarantined_bays: tuple[str, ...]
    accepted_for_commit: bool
