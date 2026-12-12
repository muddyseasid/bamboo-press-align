# Architecture & Design

## System Overview

`bamboo_press_align` aligns hot-press telemetry and shear bond-strength estimation across multi-daylight bamboo scrimber presses. Hot-press batches arrive in arbitrary chunks—single billets from manual QA pull-tests, micro-batches from PLC scan cycles, full shift dumps, out-of-order network replays, multi-bay sharded streams, or fixed-width frames containing dummy spacer plates. Naive floating-point aggregation produces order-dependent rounding drift, cancellation on high-offset temperature channels, exponential overflow on reliability weights, and stale in-memory buffers after revision rollback.

## Module Dependency Graph

The package enforces a strict acyclic import graph where each subpackage exposes only `contracts.py`, `service.py`, and `__init__.py`:

```text
platen_batch_intake
        │
        ▼
  glue_bond_norm
        │
        ▼
press_shard_combine
     │       │
     ▼       ▼
char_grad_scheduler   void_outlier_fence
     │       │
     └───┬───┘
         ▼
  lamination_wal_db
         │
         ▼
 ledger_reconcile
         │
         ▼
 press_replay_audit   (and top-level pipeline.py -> http_api.py -> cli.py)
```

No circular imports or shared grab-bag helper files exist.

## Numerical & Persistence Design

### 1. Canonical Sharding, Masking, and Causal Cutoff
`platen_batch_intake` drops spacer plates (`is_spacer_pad=True`), rejects any non-finite sensor reading (`NaN`, `+Inf`, `-Inf`), enforces `cycle_ts_ms <= causal_cutoff_ts_ms` so future press cycles never leak into current statistics, sorts valid records canonically by `(press_bay, daylight_tier, billet_id, cycle_ts_ms, resin_formula_rev)` prior to deduplication, and assigns deterministic SHA-256 shards.

### 2. High-Offset Shift-Anchored Central Moments
`glue_bond_norm` anchors each feature channel at the first valid platen reading in canonical order using 34-digit `Decimal` arithmetic before forming centered sums of squares. Subtracting the first-valid-platen anchor removes large baseline offsets (such as `1e9 + delta`) prior to squaring, eliminating cancellation loss. Associative cross-tier merging preserves identical mean and variance across arbitrary partition boundaries. Constant channels and empty daylight tiers trigger explicit zero-variance and empty-tier guards instead of dividing by zero.

### 3. Fixed-Point Integer (`10^11`) Associative Reduction & Retraction
`press_shard_combine` quantizes each billet's normalized features, residual, squared error, and 5-element shear gradient into exact `10^11` scaled integers (`ROUND_HALF_EVEN`). Because arbitrary-precision Python integer addition is strictly associative and commutative, single-item, micro-batch, full-batch, shuffled, sharded, and padded reductions produce bit-for-bit identical integer accumulators, float means, weight updates, and SHA-256 parity digests. Late-billet revocation subtracts the exact persisted integer micro-unit aggregate of the revoked batch so the remaining state matches a run that never ingested the revoked batch.

### 4. Lookahead Gradient Scheduling & Rollback Buffer Reset
`char_grad_scheduler` evaluates gradients at lookahead probe weights `w - momentum * v`, applies curing-stage inverse-time learning-rate decay and L2 gradient norm clipping, and enforces active revision checks (`RevisionFenceError`). On rollback, any staged uncommitted micro-batch buffer is atomically cleared while weights and momentum velocity are restored to the target checkpoint.

### 5. Delamination Void Drift Gating & Outlier Quarantine
`void_outlier_fence` normalizes per-bay reliability scores by shifting exponents by the maximum score before exponentiation, avoiding overflow on huge positive scores and all-zero underflow on huge negative scores. Press bays whose robust RMS residual Z-score exceeds the quarantine threshold are registered in a revision-fenced quarantine map. Rolling back to an earlier revision restores the prior drift baseline and clears quarantined bays introduced by superseded revisions.

### 6. SQLite WAL Persistence & Optimistic Locking
`lamination_wal_db` enables `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `PRAGMA foreign_keys=ON`, wrapping all state transitions in `BEGIN IMMEDIATE` transactions. Every commit verifies `batch_key` idempotency (identical payload digest replays cleanly without double-stepping; mismatched payload digest raises `LedgerConflictError`) and checks `expected_revision` against `ledger_head.current_revision` (`OptimisticLockError`).

### 7. Scoped Withdrawal Reconciliation & Receipt Vouchers
Sampling inspection can withdraw a delaminated batch after it has already influenced the cumulative aggregate, scheduler weights, normalization baseline, and fence state. Two naive corrections are deliberately rejected: replaying the entire line from raw readings after every withdrawal recomputes downstream calibrations and makes press weights jump repeatedly; gating only new boards leaves the deviation already booked in the ledger.

`ledger_reconcile.LedgerReconcileService` instead determines the minimal correction scope from the registry:

- **Scope analysis**: classify every `platen_commits` row (`committed` / `revoked` / `rolled_back`); the correction excludes the triggered key plus all previously revoked keys and retains every other committed batch in revision order.
- **Frontier exact restore**: when the triggered commit is the current ledger head, the corrected frontier is its immutable parent `RevisionRecord` (weights/velocity/step, norm moments, fence state, cumulative aggregate). The incremental fixed-point retraction is cross-checked against the parent parity digest and an independent rebuild over retained aggregates (`parent_matches_rebuild`, `retraction_matches_rebuild`).
- **Scoped checkpoint replay**: when the withdrawn batch is buried under later accepted commits, a fresh scheduler/fence/norm replay consumes only persisted `PlatenShardAggregate` integers and revision-delta norm snapshots (exact inverse moment merge via `subtract_feature_moments`). This is linear in the number of committed batches and constant in billet count; it produces one correction revision without mutating any historical revision or receipt.
- **Coherent fences**: `record_revocation` relabels the corrected `WeightState`/`NormalizationSnapshot`/`VoidFenceState` to the actual new revision id, so the next submission passes the scheduler and fence revision checks against the WAL head.
- **Receipt parity**: the pipeline freezes the exact first-issue response in `platen_commits.receipt_json`. The ingestion fast path returns that voucher (with `replayed=true`) for any same-`batch_key`/same-payload replay regardless of ordering or later revocation/rollback, and performs no module mutation or revision append.
- **Evidence**: each correction appends a `reconciliation_evidence` row with scope items, before/after weight and digest fingerprints, cross-check results, and a SHA-256 digest over the canonical record chained to the previous voucher. `LedgerReconcileService.verify_chain` recomputes self-digests and links for independent review. The `reconcile` CLI and `run_reconciliation_drill` exercise the complete incident plus the 1000-billet time/memory guards.

## Phase-2 Evolution Hooks

1. **Multi-Plant WAL Replication**: `lamination_revisions` stores self-contained JSON checkpoints and deterministic `parity_digest` hashes per revision, enabling future primary-replica log shipping without changing core reduction contracts.
2. **Per-Species Resin Stratification**: `PlatenReading` and `NormConfig` can be extended with a `bamboo_species` partition key so separate normalization baselines and curing-decay schedules coexist under one WAL ledger.
3. **Edge PLC Frame Streaming**: `PlatenBatchIntakeService.ingest` accepts any iterable of readings, allowing future binary PLC frame decoders to stream micro-batches with bounded memory.
