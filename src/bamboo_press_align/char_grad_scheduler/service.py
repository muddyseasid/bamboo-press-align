"""Lookahead micro-batch gradient scheduler with L2 clipping and rollback buffer fencing."""

from __future__ import annotations

from decimal import Decimal, localcontext
import hashlib
import json
import math
from typing import Sequence

from bamboo_press_align.char_grad_scheduler.contracts import (
    LookaheadStepResult,
    RevisionFenceError,
    SchedulerConfig,
    StagedGradientBuffer,
    WeightState,
)
from bamboo_press_align.press_shard_combine.contracts import (
    FIXED_SCALE,
    CombinedPlatenSummary,
    PlatenShardAggregate,
)


DEFAULT_INITIAL_WEIGHTS: tuple[float, float, float, float, float] = (
    0.85,
    0.60,
    0.45,
    -0.55,
    12.50,
)


def compute_weight_digest(state: WeightState) -> str:
    """Deterministic SHA-256 fingerprint of weights, velocity, and revision state."""
    payload = {
        "weights": [f"{w:.12f}" for w in state.weights],
        "velocity": [f"{v:.12f}" for v in state.velocity],
        "step_index": state.step_index,
        "active_revision": state.active_revision,
    }
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def clip_gradient_l2(
    gradient: Sequence[float],
    max_norm: float,
) -> tuple[tuple[float, float, float, float, float], float, bool]:
    """Apply L2 norm clipping safely without division by zero."""
    if len(gradient) != 5:
        raise ValueError("gradient must have length 5")
    sq_sum = sum(g * g for g in gradient)
    norm = math.sqrt(sq_sum)
    if norm <= 0.0 or max_norm <= 0.0 or norm <= max_norm:
        return (
            (gradient[0], gradient[1], gradient[2], gradient[3], gradient[4]),
            norm,
            False,
        )
    scale_factor = max_norm / norm
    clipped = tuple(g * scale_factor for g in gradient)
    return (
        (clipped[0], clipped[1], clipped[2], clipped[3], clipped[4]),
        norm,
        True,
    )


class CharGradSchedulerService:
    """Coordinates lookahead momentum updates, staged micro-batches, and revision rollback."""

    def __init__(
        self,
        config: SchedulerConfig | None = None,
        initial_weights: tuple[float, float, float, float, float] | None = None,
        initial_revision: int = 0,
    ) -> None:
        self._config = config or SchedulerConfig()
        if self._config.base_lr <= 0.0:
            raise ValueError("base_lr must be positive")
        if not (0.0 <= self._config.momentum < 1.0):
            raise ValueError("momentum must lie in [0.0, 1.0)")
        w0 = initial_weights if initial_weights is not None else DEFAULT_INITIAL_WEIGHTS
        self._state = WeightState(
            weights=w0,
            velocity=(0.0, 0.0, 0.0, 0.0, 0.0),
            step_index=0,
            active_revision=initial_revision,
        )
        self._staged_batches: int = 0
        self._staged_count: int = 0
        self._staged_grad_micro: list[int] = [0, 0, 0, 0, 0]

    @property
    def config(self) -> SchedulerConfig:
        return self._config

    @property
    def state(self) -> WeightState:
        return self._state

    def staged_buffer(self) -> StagedGradientBuffer:
        return StagedGradientBuffer(
            bound_revision=self._state.active_revision,
            staged_batches=self._staged_batches,
            sample_count=self._staged_count,
            grad_sums_micro=(
                self._staged_grad_micro[0],
                self._staged_grad_micro[1],
                self._staged_grad_micro[2],
                self._staged_grad_micro[3],
                self._staged_grad_micro[4],
            ),
        )

    def lookahead_weights(self) -> tuple[float, float, float, float, float]:
        """Return lookahead probe weights w - momentum * v for gradient evaluation."""
        mu = self._config.momentum
        w = self._state.weights
        v = self._state.velocity
        return (
            w[0] - mu * v[0],
            w[1] - mu * v[1],
            w[2] - mu * v[2],
            w[3] - mu * v[3],
            w[4] - mu * v[4],
        )

    def effective_learning_rate(self, step_index: int | None = None) -> float:
        """Compute curing-stage inverse-time decayed learning rate."""
        idx = self._state.step_index if step_index is None else step_index
        return self._config.base_lr / (1.0 + self._config.curing_decay * float(max(0, idx)))

    def stage_aggregate(
        self,
        aggregate: PlatenShardAggregate,
        expected_revision: int,
    ) -> StagedGradientBuffer:
        """Accumulate a shard aggregate into the uncommitted micro-batch buffer."""
        if expected_revision != self._state.active_revision:
            raise RevisionFenceError(
                f"Stale revision {expected_revision}; active revision is {self._state.active_revision}"
            )
        if aggregate.sample_count <= 0:
            return self.staged_buffer()

        self._staged_batches += 1
        self._staged_count += aggregate.sample_count
        for idx in range(5):
            self._staged_grad_micro[idx] += aggregate.grad_sums_micro[idx]
        return self.staged_buffer()

    def clear_staged_buffer(self) -> None:
        """Discard any uncommitted micro-batch gradient accumulation."""
        self._staged_batches = 0
        self._staged_count = 0
        self._staged_grad_micro = [0, 0, 0, 0, 0]

    def _apply_mean_gradient(
        self,
        mean_gradient: tuple[float, float, float, float, float],
        new_revision: int,
    ) -> LookaheadStepResult:
        prev_w = self._state.weights
        prev_v = self._state.velocity
        reg = self._config.l2_regularization

        # Regularize feature slopes (indices 0..3) while leaving bias (index 4) unpenalized.
        reg_grad = (
            mean_gradient[0] + reg * prev_w[0],
            mean_gradient[1] + reg * prev_w[1],
            mean_gradient[2] + reg * prev_w[2],
            mean_gradient[3] + reg * prev_w[3],
            mean_gradient[4],
        )
        clipped_g, grad_norm, was_clipped = clip_gradient_l2(reg_grad, self._config.max_grad_norm)
        lr = self.effective_learning_rate(self._state.step_index)
        mu = self._config.momentum

        new_v_list: list[float] = []
        new_w_list: list[float] = []
        for idx in range(5):
            v_next = mu * prev_v[idx] + lr * clipped_g[idx]
            w_next = prev_w[idx] - (mu * v_next + lr * clipped_g[idx])
            new_v_list.append(v_next)
            new_w_list.append(w_next)

        next_state = WeightState(
            weights=(new_w_list[0], new_w_list[1], new_w_list[2], new_w_list[3], new_w_list[4]),
            velocity=(new_v_list[0], new_v_list[1], new_v_list[2], new_v_list[3], new_v_list[4]),
            step_index=self._state.step_index + 1,
            active_revision=new_revision,
        )
        self._state = next_state
        return LookaheadStepResult(
            previous_weights=prev_w,
            updated_weights=next_state.weights,
            clipped_gradient=clipped_g,
            grad_l2_norm=grad_norm,
            was_clipped=was_clipped,
            effective_lr=lr,
            step_index=next_state.step_index,
            active_revision=next_state.active_revision,
            weight_digest=compute_weight_digest(next_state),
        )

    def commit_staged(
        self,
        expected_revision: int,
        new_revision: int,
        scale: int = FIXED_SCALE,
    ) -> LookaheadStepResult:
        """Commit accumulated staged micro-batches using exact fixed-point mean decoding."""
        if expected_revision != self._state.active_revision:
            raise RevisionFenceError(
                f"Cannot commit staged buffer for revision {expected_revision}; active is {self._state.active_revision}"
            )
        if self._staged_count <= 0:
            raise ValueError("No staged micro-batch samples available to commit")

        with localcontext() as ctx:
            ctx.prec = 34
            denom = Decimal(self._staged_count) * Decimal(scale)
            mean_g = tuple(float(Decimal(val) / denom) for val in self._staged_grad_micro)

        self.clear_staged_buffer()
        return self._apply_mean_gradient(
            (mean_g[0], mean_g[1], mean_g[2], mean_g[3], mean_g[4]),
            new_revision=new_revision,
        )

    def apply_combined_summary(
        self,
        summary: CombinedPlatenSummary,
        expected_revision: int,
        new_revision: int,
    ) -> LookaheadStepResult:
        """Directly apply a combined shard summary with revision fencing."""
        if expected_revision != self._state.active_revision:
            raise RevisionFenceError(
                f"Revision fence blocked update: expected {expected_revision}, active {self._state.active_revision}"
            )
        if summary.aggregate.sample_count <= 0:
            raise ValueError("Cannot step weights with zero valid samples")
        self.clear_staged_buffer()
        return self._apply_mean_gradient(summary.mean_gradient, new_revision=new_revision)

    def rollback_to_state(self, restored_state: WeightState) -> WeightState:
        """Atomically restore checkpointed weights/velocity and purge uncommitted buffers."""
        self.clear_staged_buffer()
        self._state = restored_state
        return self._state
