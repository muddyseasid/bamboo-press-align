> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# bamboo_press_align

Multi-daylight bamboo scrimber flooring hot-press carbonization and phenolic-resin shear bond-strength micro-batch alignment engine built solely on the Python 3.11 standard library.

The engine ingests platen telemetry (platen temperature in °C, hydraulic pressing pressure in MPa, phenolic resin solids percentage, bamboo strip moisture percentage, and measured dry-wet shear bond strength in MPa), enforces deterministic canonical sharding and causal press-cycle cutoffs, standardizes high-offset sensor readings without catastrophic cancellation, accumulates exact fixed-point integer (`10^11` micro-unit) shard summaries, applies lookahead momentum updates, quarantines anomalous press bays, and persists revision checkpoints in SQLite WAL storage.

## Local Python Quickstart & Verification

Run the complete pure-Python test suite and CLI workflows directly with Python 3.11 (zero third-party packages required):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed in your local environment:

```bash
PYTHONPATH=src pytest -q
```

Run the built-in CLI commands:

```bash
# Run multi-batch hot-press alignment demo
PYTHONPATH=src python3 -m bamboo_press_align demo

# Measure micro-batch throughput, P95 latency, and tracemalloc peak memory
PYTHONPATH=src python3 -m bamboo_press_align bench --items 800 --batches 16

# Verify six-mode bit-level parity, late revocation, rollback fencing, and lock conflicts
PYTHONPATH=src python3 -m bamboo_press_align fault-replay

# Withdraw a sampled delaminated batch, verify scoped correction, clean-counterfactual
# parity for new presses, shuffled old-batch receipt parity, the evidence hash chain,
# and the 1000-billet time/memory limits (writes the voucher JSON with --out)
PYTHONPATH=src python3 -m bamboo_press_align reconcile --items 1000 --out reconciliation-report.json

# Start local HTTP API server
PYTHONPATH=src python3 -m bamboo_press_align serve --host 127.0.0.1 --port 8000
```

## Architecture & Module Boundaries

All domain capabilities are separated into seven isolated subpackages under `src/bamboo_press_align/` arranged in a strict directed acyclic graph:

- `platen_batch_intake`: Multi-daylight telemetry validation, dummy-spacer/padding masking, non-finite sentinel filtering, causal press-cycle timestamp cutoff, and canonical `(press_bay, daylight_tier, billet_id)` SHA-256 sharding.
- `glue_bond_norm`: First-valid-platen shifted two-pass central-moment scaling in high-precision `Decimal`, associative cross-tier moment merging, plus zero-variance and empty-tier guards.
- `press_shard_combine`: Exact fixed-point integer (`10^11` scaled micro-units) associative shard summation providing bit-identical outputs across single-item, micro-batch, full-batch, shuffled, sharded, and padded execution, plus exact late-billet retraction deltas.
- `char_grad_scheduler`: Lookahead momentum micro-batch gradient accumulator for shear bond-strength weights, L2 gradient clipping, curing-stage learning-rate decay, revision fencing, and staged-buffer reset on rollback.
- `void_outlier_fence`: Cross-batch delamination void residual drift detection, overflow/underflow-safe normalized reliability weighting, outlier press-bay quarantine, and resin-revision fencing.
- `lamination_wal_db`: SQLite WAL persistence (`lamination_revisions`, `platen_commits`, `revoked_presses`, `reconciliation_evidence`) with `BEGIN IMMEDIATE` optimistic revision locks, idempotent `batch_key` replay/conflict detection, late revocation, and atomic version rollback.
- `ledger_reconcile`: System-determined correction scope for sampled-batch withdrawals. Exact parent-checkpoint restore when the withdrawn batch is the head commit, otherwise a linear-memory replay of retained persisted checkpoints; retracts the exact fixed-point aggregate and rebuilds scheduler weights/velocity, normalization moments, and void-fence state without rewriting history or forcing a full-line recompute. Emits hash-chained, independently verifiable reconciliation vouchers.
- `press_replay_audit`: Six-mode parity verifier, rollback and revocation fault-replay suite, end-to-end withdrawal reconciliation drill, and linear-memory `tracemalloc` benchmark runner.

Top-level modules `pipeline.py`, `http_api.py`, and `cli.py` orchestrate end-to-end execution, HTTP request routing, and command-line observability. See [docs/DESIGN.md](docs/DESIGN.md) and [docs/SPEC.md](docs/SPEC.md) for full details.

## HTTP API & Configuration

Default runtime parameters live in `config/defaults.json` (shard count, `Decimal` precision, fixed-point scale exponent, scheduler learning rate and clipping norm, quarantine Z-threshold, and SQLite busy timeout).

Exposed HTTP endpoints:

- `GET /healthz`: Service liveness, active revision, and SQLite journal mode.
- `GET /routes`: Machine-readable catalog of supported HTTP routes.
- `POST /api/v1/platen/batches`: Ingest, align, drift-gate, update weights, and commit a micro-batch with `batch_key` idempotency and optional `expected_revision` / `causal_cutoff_ts_ms`.
- `GET /api/v1/platen/state`: Inspect current WAL revision, weights, staged buffer status, normalization baseline, quarantine registry, commit log, and reconciliation chain status.
- `POST /api/v1/platen/revoke`: Withdraw a sampled delaminated batch (`{batch_key, reason?, expected_revision?}`), post the system-scoped correction revision, and return the hash-chained reconciliation evidence.
- `POST /api/v1/platen/rollback`: Roll back head revision and atomically reset normalization, scheduler, and void-fence state.
- `GET /api/v1/platen/reconciliation` (alias `GET|POST /api/v1/platen/reconcile`): List every reconciliation evidence voucher and verify the digest chain.
- `POST /api/v1/platen/audit`: Execute the six-mode parity audit on demand.

### Withdrawal correction and replay receipt parity

A sampled delaminated batch is withdrawn with the existing `revoke_batch` / `POST /revoke` entry. The system determines the correction scope from the ledger itself: withdrawing the current head commit restores the immutable parent checkpoint exactly; withdrawing a batch buried under later accepted commits replays only persisted checkpoint aggregates into one corrected frontier (no raw-read full-line recompute, so press calibrations never jump and historical receipts stay frozen). The exact fixed-point retraction is cross-checked against an independent retained-aggregate rebuild, and scheduler weights/velocity, normalization moments, and void-fence state are corrected together. After the correction, new press batches match a clean run that never ingested the withdrawn batch (bit-identical weights and glue predictions in the head-withdrawal topology).

Replays of an old `batch_key` with the identical payload digest — including shuffled/out-of-order replays after revocation or rollback — return the frozen first-issue receipt fields with `replayed: true` and create no revision; a mismatched payload returns `409 LedgerConflictError`. Each correction leaves a `reconciliation_evidence` row (scope, before/after fingerprints, cross-checks, SHA-256 chain) verifiable through `GET /api/v1/platen/reconciliation`, `BambooPressPipeline.get_reconciliation_report()`, or `python3 -m bamboo_press_align reconcile --out report.json`. The `reconcile` drill also re-runs the 1000-billet benchmark and fails if elapsed time or traced peak memory exceed conservative limits.

## Phase-2 Roadmap

Planned extensions documented in `docs/DESIGN.md` and `docs/SPEC.md`:

- Asynchronous multi-press replication across plant floor gateways with signed WAL log shipping.
- Adaptive per-species bamboo density strata (e.g., Moso vs. Dendrocalamus) with separate curing-stage schedules.
- Streaming OPC-UA / MQTT edge adapters writing directly into `platen_batch_intake`.

## Optional Container Deployment

An optional container image definition is provided for isolated service runs (host port `18576` mapped to container port `8000`):

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18576/healthz
```
