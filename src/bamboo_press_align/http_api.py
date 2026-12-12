"""Standard-library HTTP API server and socket-free request dispatcher."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any

from bamboo_press_align.char_grad_scheduler import RevisionFenceError
from bamboo_press_align.lamination_wal_db import LedgerConflictError, OptimisticLockError
from bamboo_press_align.pipeline import BambooPressPipeline
from bamboo_press_align.press_replay_audit import PressReplayAuditService
from bamboo_press_align.void_outlier_fence import FenceRevisionError


ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL ledger readiness check"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/platen/batches", "summary": "Ingest and align a platen micro-batch"},
    {"method": "GET", "path": "/api/v1/platen/state", "summary": "Inspect current revision, weights, and fence"},
    {"method": "POST", "path": "/api/v1/platen/revoke", "summary": "Withdraw a sampled faulty batch and post scoped reconciliation correction"},
    {"method": "POST", "path": "/api/v1/platen/rollback", "summary": "Roll back revision and fence downstream modules"},
    {"method": "GET", "path": "/api/v1/platen/reconciliation", "summary": "List hash-chained reconciliation evidence vouchers"},
    {"method": "GET", "path": "/api/v1/platen/reconcile", "summary": "Alias for the reconciliation evidence report"},
    {"method": "POST", "path": "/api/v1/platen/audit", "summary": "Run six-mode parity audit on demand"},
)


class PressApiDispatcher:
    """Pure in-process HTTP request dispatcher usable both by ThreadingHTTPServer and direct unit tests."""

    def __init__(
        self,
        pipeline: BambooPressPipeline,
        auditor: PressReplayAuditService | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._auditor = auditor or PressReplayAuditService()

    def dispatch(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, object]]:
        """Route a method/path/JSON payload to the matching domain handler."""
        clean_path = path.split("?", 1)[0].rstrip("/") or "/"
        upper_method = method.upper()
        payload = body or {}

        try:
            if upper_method == "GET" and clean_path == "/healthz":
                state = self._pipeline.get_state()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "bamboo-press-align",
                    "current_revision": state["current_revision"],
                    "journal_mode": state["journal_mode"],
                }

            if upper_method == "GET" and clean_path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(ROUTE_CATALOG)}

            if upper_method == "GET" and clean_path == "/api/v1/platen/state":
                return int(HTTPStatus.OK), self._pipeline.get_state()

            if upper_method == "GET" and clean_path == "/api/v1/platen/reconciliation":
                return int(HTTPStatus.OK), self._pipeline.get_reconciliation_report()

            if clean_path == "/api/v1/platen/reconcile" and upper_method in ("GET", "POST"):
                return int(HTTPStatus.OK), self._pipeline.get_reconciliation_report()

            if upper_method == "POST" and clean_path == "/api/v1/platen/batches":
                batch_key = str(payload.get("batch_key", "")).strip()
                readings = payload.get("readings")
                if not batch_key or not isinstance(readings, list):
                    return int(HTTPStatus.BAD_REQUEST), {
                        "error": "batch_key (str) and readings (list) are required"
                    }
                exp_rev = payload.get("expected_revision")
                cutoff = payload.get("causal_cutoff_ts_ms")
                result = self._pipeline.ingest_batch(
                    batch_key=batch_key,
                    readings=readings,
                    expected_revision=int(exp_rev) if exp_rev is not None else None,
                    causal_cutoff_ts_ms=int(cutoff) if cutoff is not None else None,
                )
                return int(HTTPStatus.OK), result

            if upper_method == "POST" and clean_path == "/api/v1/platen/revoke":
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key:
                    return int(HTTPStatus.BAD_REQUEST), {"error": "batch_key (str) is required"}
                exp_rev = payload.get("expected_revision")
                reason = str(payload.get("reason", "sampling_inspection_withdrawal"))
                result = self._pipeline.revoke_batch(
                    batch_key=batch_key,
                    reason=reason,
                    expected_revision=int(exp_rev) if exp_rev is not None else None,
                )
                return int(HTTPStatus.OK), result

            if upper_method == "POST" and clean_path == "/api/v1/platen/rollback":
                if "target_revision" not in payload:
                    return int(HTTPStatus.BAD_REQUEST), {"error": "target_revision is required"}
                target_rev = int(payload["target_revision"])
                reason = str(payload.get("reason", "api_rollback"))
                result = self._pipeline.rollback_revision(target_revision=target_rev, reason=reason)
                return int(HTTPStatus.OK), result

            if upper_method == "POST" and clean_path == "/api/v1/platen/audit":
                count = int(payload.get("count", 24))
                seed = int(payload.get("seed", 1507))
                audit = self._auditor.run_six_mode_parity_audit(count=count, seed=seed)
                return int(HTTPStatus.OK), audit.to_dict()

            return int(HTTPStatus.NOT_FOUND), {"error": f"Unknown route: {upper_method} {clean_path}"}

        except (OptimisticLockError, LedgerConflictError, RevisionFenceError, FenceRevisionError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc), "error_type": type(exc).__name__}
        except (ValueError, KeyError, TypeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc), "error_type": type(exc).__name__}


def create_http_server(
    host: str,
    port: int,
    pipeline: BambooPressPipeline,
    auditor: PressReplayAuditService | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given host/port (supports port=0)."""
    dispatcher = PressApiDispatcher(pipeline=pipeline, auditor=auditor)

    class _PressHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status_code: int, payload: dict[str, object]) -> None:
            raw = json.dumps(payload, ensure_ascii=True, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            code, resp = dispatcher.dispatch("GET", self.path)
            self._send_json(code, resp)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
                if not isinstance(parsed, dict):
                    self._send_json(int(HTTPStatus.BAD_REQUEST), {"error": "JSON object body required"})
                    return
            except json.JSONDecodeError as exc:
                self._send_json(int(HTTPStatus.BAD_REQUEST), {"error": f"Invalid JSON: {exc}"})
                return
            code, resp = dispatcher.dispatch("POST", self.path, parsed)
            self._send_json(code, resp)

    return ThreadingHTTPServer((host, port), _PressHandler)
