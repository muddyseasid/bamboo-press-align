"""Integration tests for HTTP API dispatcher, ephemeral HTTP server, and CLI subcommands."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib.request import Request, urlopen

from bamboo_press_align.cli import main as cli_main
from bamboo_press_align.http_api import PressApiDispatcher, create_http_server
from bamboo_press_align.pipeline import BambooPressPipeline
from bamboo_press_align.press_replay_audit import generate_press_readings


class TestApiAndCli(unittest.TestCase):
    def _readings_payload(self, count: int = 8, seed: int = 1507) -> list[dict[str, object]]:
        return [r.to_dict() for r in generate_press_readings(count=count, seed=seed)]

    def test_direct_dispatcher_healthz_routes_and_state(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            disp = PressApiDispatcher(pipe)
            code, health = disp.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = disp.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {item["path"] for item in routes["routes"]}  # type: ignore[index]
            self.assertIn("/api/v1/platen/batches", paths)
            self.assertIn("/api/v1/platen/rollback", paths)

            code, state = disp.dispatch("GET", "/api/v1/platen/state")
            self.assertEqual(code, 200)
            self.assertEqual(state["current_revision"], 0)
        finally:
            pipe.close()

    def test_direct_dispatcher_ingest_idempotency_conflict_and_rollback(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            disp = PressApiDispatcher(pipe)
            readings = self._readings_payload(count=8, seed=1507)
            code, res1 = disp.dispatch(
                "POST",
                "/api/v1/platen/batches",
                {"batch_key": "api-b1", "expected_revision": 0, "readings": readings},
            )
            self.assertEqual(code, 200)
            self.assertEqual(res1["revision_id"], 1)

            # Same batch_key + identical payload -> idempotent replay.
            code, replay = disp.dispatch(
                "POST",
                "/api/v1/platen/batches",
                {"batch_key": "api-b1", "expected_revision": 0, "readings": readings},
            )
            self.assertEqual(code, 200)
            self.assertTrue(replay["replayed"])

            # Stale expected_revision on new batch_key -> 409 Conflict.
            code, conflict = disp.dispatch(
                "POST",
                "/api/v1/platen/batches",
                {"batch_key": "api-b2", "expected_revision": 0, "readings": self._readings_payload(6, 1508)},
            )
            self.assertEqual(code, 409)
            self.assertEqual(conflict["error_type"], "OptimisticLockError")

            # Rollback to revision 0.
            code, rb = disp.dispatch(
                "POST",
                "/api/v1/platen/rollback",
                {"target_revision": 0, "reason": "test_reset"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(rb["restored_revision"], 0)
        finally:
            pipe.close()

    def test_direct_dispatcher_audit_and_bad_requests(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        try:
            disp = PressApiDispatcher(pipe)
            code, audit = disp.dispatch("POST", "/api/v1/platen/audit", {"count": 12, "seed": 1507})
            self.assertEqual(code, 200)
            self.assertTrue(audit["all_modes_exact_match"])

            code_400, _ = disp.dispatch("POST", "/api/v1/platen/batches", {"batch_key": ""})
            self.assertEqual(code_400, 400)

            code_404, _ = disp.dispatch("GET", "/nonexistent")
            self.assertEqual(code_404, 404)
        finally:
            pipe.close()

    def test_ephemeral_port_http_smoke(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        server = create_http_server("127.0.0.1", 0, pipe)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")

            req = Request(
                f"http://127.0.0.1:{port}/api/v1/platen/audit",
                data=json.dumps({"count": 12, "seed": 1507}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                audit_data = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(audit_data["all_modes_exact_match"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            pipe.close()

    def test_cli_demo_subcommand(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "demo")
        self.assertEqual(parsed["current_revision"], 2)

    def test_cli_bench_subcommand(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["bench", "--items", "120", "--batches", "6"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "bench")
        self.assertEqual(parsed["total_items"], 120)
        self.assertGreater(parsed["peak_memory_kib"], 0.0)

    def test_cli_fault_replay_subcommand(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["fault-replay"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "fault-replay")
        self.assertTrue(parsed["passed"])


if __name__ == "__main__":
    unittest.main()
