"""CPU-only check that the TP benchmark records complete SSE outputs."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class FakeSGLang(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        assert self.path == "/generate"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        count = body["sampling_params"]["max_new_tokens"]
        assert body["sampling_params"]["ignore_eos"] is True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for index in range(1, count + 1):
            payload = {"output_ids": list(range(index)),
                       "meta_info": {"e2e_latency": 0.01, "id": "fake-request"}}
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, *_: object) -> None:
        pass


class SameHostThroughputTest(unittest.TestCase):
    def test_complete_tokens_and_reference_per_concurrency(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeSGLang)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            script = Path(__file__).resolve().parents[1] / "experiments" / "sglang_samehost_throughput.py"
            with tempfile.TemporaryDirectory() as directory:
                first = Path(directory) / "first"
                second = Path(directory) / "second"
                command = [sys.executable, str(script), "--url",
                           f"http://127.0.0.1:{server.server_port}",
                           "--expected-hostname", socket.gethostname(),
                           "--runs", "1", "--concurrency", "1", "2",
                           "--max-new-tokens", "3"]
                for output, reference in ((first, None), (second, first / "summary.json")):
                    extra = ["--reference", str(reference)] if reference else []
                    result = subprocess.run(command + ["--output", str(output)] + extra,
                                            capture_output=True, text=True, timeout=20)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    summary = json.loads((output / "summary.json").read_text())
                    self.assertTrue(summary["all_passed"])
                    self.assertTrue(summary["all_outputs_match_reference"])
                    self.assertEqual(summary["token_reference_by_concurrency"],
                                     {"1": [0, 1, 2], "2": [0, 1, 2]})
                    self.assertEqual([run["concurrency"] for run in summary["runs"]], [1, 2])
                    self.assertTrue(all(run["token_sequences_match"] for run in summary["runs"]))
                    self.assertEqual(summary["runs"][1]["requests"][0]["server_e2e_seconds"], 0.01)
                    self.assertEqual(summary["runs"][1]["requests"][0]["request_id"], "fake-request")
                    self.assertEqual(summary["medians_by_concurrency"]["2"]["server_e2e_seconds"], 0.01)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
