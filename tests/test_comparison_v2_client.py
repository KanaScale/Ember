"""CPU fake-server checks for comparison-v2 arrival and SSE recording."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
import unittest

from experiments import comparison_v2 as client


class FakeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers["Content-Length"])
        json.loads(self.rfile.read(length))
        if self.headers.get("X-Comparison-Request-ID", "").endswith("fail"):
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for ids in ([1, 2], [1, 2, 3]):
            self.wfile.write(b"data: " + json.dumps({"output_ids": ids}).encode() + b"\n\n")
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, *args):
        pass


class ComparisonClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def test_multi_token_sse_and_error_are_preserved(self):
        prompt = {"text": "One", "input_ids": [1]}
        good = client.stream_request(self.url, "sglang_native", prompt, 3, "good")
        self.assertIsNone(good["error"])
        self.assertEqual(good["tokens"], [1, 2, 3])
        self.assertEqual([len(e["added_ids"]) for e in good["events"]], [2, 1])
        bad = client.stream_request(self.url, "sglang_native", prompt, 3, "will-fail")
        self.assertIsNotNone(bad["error"])
        self.assertEqual(bad["tokens"], [])

    def test_arrival_trace_and_scheduled_requests(self):
        trace = client.arrival_trace(5, 0.5, 20261208, 4)
        self.assertEqual(trace, client.arrival_trace(5, 0.5, 20261208, 4))
        self.assertTrue(trace["events"])
        original = client.old.gpu_memory
        client.old.gpu_memory = lambda gpus: {g: 0 for g in gpus}
        try:
            fixture = {"arrival_prompts": [{"text": "One", "input_ids": [1]}] * 4}
            raw = client.arrival_wave(self.url, "sglang_native", fixture, trace, [4], "fake")
        finally:
            client.old.gpu_memory = original
        self.assertEqual(len(raw["requests"]), len(trace["events"]))
        self.assertFalse(raw["pending_indices"])
        self.assertTrue(all(r["sent_ns"] >= r["planned_ns"] for r in raw["requests"]))
        self.assertTrue(all(r["done"] for r in raw["requests"]))


if __name__ == "__main__":
    unittest.main()
