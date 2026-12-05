"""CPU-only HTTP checks for Ember's incremental generation endpoint."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from ember.cli import _make_handler


class FakeEngine:
    def __init__(self) -> None:
        self.release = threading.Event()
        self.first_sent = threading.Event()

    def generate(self, prompt: str, count: int) -> dict:
        return {"text": prompt, "token_ids": list(range(count))}

    def generate_stream(self, prompt: str, count: int):
        def events():
            yield [7]
            self.first_sent.set()
            if not self.release.wait(timeout=3):
                raise TimeoutError("test did not release the stream")
            yield [7, 8]

        return events()

    def profile_report(self) -> dict:
        return {"requests": [{"prompt_tokens": 5, "ttft_seconds": 0.01}]}


class HttpStreamTest(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = FakeEngine()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.engine))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        self.engine.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def post(self, endpoint: str, payload: dict):
        return urlopen(Request(
            self.url + endpoint, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        ), timeout=3)

    def test_stream_flushes_each_cumulative_token(self) -> None:
        with self.post("/generate_stream", {"prompt": "hello", "max_new_tokens": 2}) as response:
            self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            self.assertEqual(response.readline(), b'data: {"output_ids": [7]}\n')
            self.assertEqual(response.readline(), b"\n")
            self.assertTrue(self.engine.first_sent.wait(timeout=2))
            self.engine.release.set()
            self.assertEqual(response.readline(), b'data: {"output_ids": [7, 8]}\n')
            self.assertEqual(response.readline(), b"\n")
            self.assertEqual(response.readline(), b"data: [DONE]\n")
            self.assertEqual(response.readline(), b"\n")

    def test_existing_json_endpoint(self) -> None:
        with self.post("/generate", {"prompt": "hello", "max_new_tokens": 2}) as response:
            self.assertEqual(json.load(response), {"text": "hello", "token_ids": [0, 1]})

    def test_failed_worker_makes_health_unavailable(self) -> None:
        self.engine.state = "failed"
        with self.assertRaises(HTTPError) as raised:
            urlopen(self.url + "/health", timeout=3)
        self.assertEqual(raised.exception.code, 503)

    def test_profile_endpoint_returns_internal_timings(self) -> None:
        with urlopen(self.url + "/profile", timeout=3) as response:
            self.assertEqual(json.load(response)["requests"][0]["ttft_seconds"], 0.01)

    def test_profile_endpoint_requires_diagnostic_mode(self) -> None:
        def unavailable():
            raise RuntimeError("profiling disabled")

        self.engine.profile_report = unavailable
        with self.assertRaises(HTTPError) as raised:
            urlopen(self.url + "/profile", timeout=3)
        self.assertEqual(raised.exception.code, 409)

    def test_two_streams_can_emit_before_either_finishes(self) -> None:
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = [pool.submit(self.post, "/generate_stream",
                {"prompt": name, "max_new_tokens": 2}) for name in ("long", "short")]
            opened = [future.result(timeout=2) for future in responses]
        try:
            for response in opened:
                self.assertEqual(response.readline(), b'data: {"output_ids": [7]}\n')
            self.engine.release.set()
            for response in opened:
                self.assertIn(b'data: {"output_ids": [7, 8]}\n', response.read())
        finally:
            for response in opened:
                response.close()

    def test_node_client_ember_mode(self) -> None:
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node.js is not installed")
        expected = {
            "long": [3555, 374, 279, 1790, 1894, 304, 279, 8500],
            "short": [12095, 13, 576, 6722, 315, 279, 3639, 4180],
        }

        def stream(prompt: str, count: int):
            ids = expected["long" if prompt.startswith("Continue this ordered") else "short"]
            return (ids[:index] for index in range(1, count + 1))

        self.engine.generate_stream = stream
        script = Path(__file__).resolve().parents[1] / "experiments" / "sglang_http_stream_profile.mjs"
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([
                node, str(script), "--api", "ember", "--url", self.url,
                "--stagger-ms", "10", "--runs", "1",
                "--output", str(Path(directory) / "profile"),
            ], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((Path(directory) / "profile" / "summary.json").read_text())
            self.assertTrue(summary["all_passed"])
            self.assertEqual(summary["runs"][0]["requests"][0]["token_ids"], expected["long"])

    def test_same_host_python_client(self) -> None:
        expected = {
            "long": [3555, 374, 279, 1790, 1894, 304, 279, 8500],
            "short": [12095, 13, 576, 6722, 315, 279, 3639, 4180],
        }

        def stream(prompt: str, count: int):
            ids = expected["long" if prompt.startswith("Continue this ordered") else "short"]
            return (ids[:index] for index in range(1, count + 1))

        self.engine.generate_stream = stream
        script = Path(__file__).resolve().parents[1] / "experiments" / "ember_local_http_profile.py"
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([
                sys.executable, str(script), "--url", self.url,
                "--stagger-ms", "10", "--runs", "1",
                "--output", str(Path(directory) / "profile"),
            ], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((Path(directory) / "profile" / "summary.json").read_text())
            self.assertTrue(summary["all_passed"])
            self.assertEqual(summary["runs"][0]["requests"][0]["token_ids"], expected["long"])
            self.assertEqual(len(summary["runs"][0]["requests"][0]["token_intervals_seconds"]), 7)

    def test_stream_reports_worker_failure_as_event(self) -> None:
        def broken_stream(prompt: str, count: int):
            yield [7]
            raise RuntimeError("GPU worker stopped")

        self.engine.generate_stream = broken_stream
        with self.post("/generate_stream", {"prompt": "hello", "max_new_tokens": 2}) as response:
            body = response.read().decode()
        self.assertIn('data: {"output_ids": [7]}\n\n', body)
        self.assertIn('data: {"error": "GPU worker stopped"}\n\n', body)
        self.assertNotIn("[DONE]", body)


if __name__ == "__main__":
    unittest.main()
