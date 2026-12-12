# Technical Specification

## Data Contracts

### PlatenReading
| Field | Type | Description |
|---|---|---|
| `press_bay` | `str` | Hot-press bay identifier (e.g., `BAY-A`) |
| `daylight_tier` | `int` | Multi-daylight platen tier (`1..32`) |
| `billet_id` | `str` | Unique bamboo billet identifier |
| `cycle_ts_ms` | `int` | Press cycle timestamp in Unix milliseconds |
| `resin_formula_rev` | `int` | Phenolic resin formulation revision |
| `platen_temp_c` | `float` | Platen temperature in °C |
| `hydraulic_mpa` | `float` | Hydraulic pressure in MPa |
| `resin_solids_pct` | `float` | Phenolic resin solids content (%) |
| `strip_moisture_pct` | `float` | Bamboo strip moisture content (%) |
| `target_shear_mpa` | `float` | Reference shear bond strength in MPa |
| `is_spacer_pad` | `bool` | Mask flag for dummy spacer plates (default `false`) |

### Fixed-Point Scale
- Scale factor: `10^11` (`FIXED_SCALE = 100_000_000_000`)
- Quantization rounding mode: `ROUND_HALF_EVEN` via 34-digit `Decimal` context.
- Parity digest: SHA-256 over canonical JSON of integer micro-unit accumulators and sorted per-bay residual accumulators.

## SQLite WAL Schema

- `ledger_head`: Single-row head pointer tracking `current_revision` and strictly monotonic `max_revision_id`.
- `lamination_revisions`: Immutable revision checkpoints containing serialized `weight_state_json`, `norm_snapshot_json`, `fence_state_json`, `aggregate_json`, `parity_digest`, `event_type`, and `is_active`.
- `platen_commits`: Idempotency registry keyed by `batch_key` storing `revision_id`, `payload_digest`, `parity_digest`, `sample_count`, `aggregate_json`, `receipt_json` (the exact first-issue pipeline receipt frozen for replay parity), and `status` (`committed`, `revoked`, `rolled_back`).
- `revoked_presses`: Audit table recording revoked batches, `revoked_at_revision`, `reason`, and retracted integer micro-unit aggregates.
- `reconciliation_evidence`: Hash-chained vouchers (`evidence_id`, `correction_revision`, `trigger_batch_key`, `method` `frontier_parent_checkpoint_restore` | `scoped_checkpoint_replay`, `evidence_digest`, `previous_evidence_digest`, full canonical `evidence_json`, `created_at_ms`) recording system-determined scope, before/after state fingerprints, and retraction-vs-rebuild cross-checks.

## HTTP API Specification

| Method | Path | Request Body | Success Status | Error Statuses |
|---|---|---|---|---|
| `GET` | `/healthz` | None | `200 OK` | — |
| `GET` | `/routes` | None | `200 OK` | — |
| `GET` | `/api/v1/platen/state` | None | `200 OK` | — |
| `POST` | `/api/v1/platen/batches` | `{batch_key, readings, expected_revision?, causal_cutoff_ts_ms?}` | `200 OK` | `400`, `409` |
| `POST` | `/api/v1/platen/revoke` | `{batch_key, reason?, expected_revision?}` | `200 OK` | `400`, `409` |
| `POST` | `/api/v1/platen/rollback` | `{target_revision, reason?}` | `200 OK` | `400`, `409` |
| `GET` | `/api/v1/platen/reconciliation` | None | `200 OK` | — |
| `GET\|POST` | `/api/v1/platen/reconcile` | None/`{}` | `200 OK` | — |
| `POST` | `/api/v1/platen/audit` | `{count?, seed?}` | `200 OK` | `400` |

Conflict responses (`409 Conflict`) return `{"error": "...", "error_type": "OptimisticLockError" | "LedgerConflictError" | "RevisionFenceError" | "FenceRevisionError"}`.

## CLI Specification

- `python3 -m bamboo_press_align demo [--db PATH]`: Ingests two synthetic hot-press batches and emits JSON state summary.
- `python3 -m bamboo_press_align bench [--items N] [--batches B] [--shards S]`: Runs `tracemalloc` benchmark reporting throughput, P95 batch latency in ms, and peak memory in KiB.
- `python3 -m bamboo_press_align fault-replay [--shards S]`: Executes six-mode parity, late revocation, rollback fencing, idempotency, and optimistic lock checks; exits `0` on full pass, `1` otherwise.
- `python3 -m bamboo_press_align reconcile [--db PATH] [--items N] [--shards S] [--out PATH]`: Runs the sampled-delamination withdrawal drill (clean-counterfactual weight/prediction parity, shuffled old-batch receipt parity, evidence chain verification, and 1000-billet resource bounds); prints the JSON report and exits `0` only when every check passes. `--out` additionally writes the report (including evidence vouchers) to disk.
- `python3 -m bamboo_press_align serve [--host H] [--port P] [--db PATH] [--shards S]`: Launches standard-library `ThreadingHTTPServer`.

## Phase-2 Extension Targets

- Binary snapshot compaction for long-running WAL databases exceeding 100k revisions.
- Multi-target outputs adding thickness-swell percentage alongside shear bond strength.
- Authenticated webhook notifications on `quarantine_triggered` drift decisions.
