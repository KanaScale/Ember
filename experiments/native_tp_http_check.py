"""Real restored TP serving, incremental SSE, idle-rank failure and cleanup."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ember.cli import _make_handler
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    engine = DistributedEngine(ParallelConfig(args.model, world_size=4, mode="load", archive=args.archive,
        max_batch=4, max_context=64, num_blocks=32), log_dir=args.output)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(engine))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    expected = json.loads(args.reference.read_text())["outputs"][0][0]
    result = {"passed": False}
    def request(path):
        payload = json.dumps({"prompt": "The capital of France is", "max_new_tokens": 8}).encode()
        return urlopen(Request(base + path, data=payload, headers={"Content-Type": "application/json"}), timeout=30)
    try:
        assert json.load(urlopen(base + "/health"))["status"] == "ready"
        def generate(_):
            with request("/generate") as response:
                return json.load(response)["token_ids"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(generate, range(4)))
        assert all(tokens == expected for tokens in outputs)
        with request("/generate_stream") as response:
            events = [json.loads(line[6:])["output_ids"] for line in response
                      if line.startswith(b"data: ") and line.strip() != b"data: [DONE]"]
        assert events == [expected[:length] for length in range(1, len(expected) + 1)]
        result.update(http_outputs=outputs, sse_events=events)
        engine._processes[1].terminate()  # Only this engine's known worker.
        deadline = time.monotonic() + 5
        while engine.state != "failed" and time.monotonic() < deadline:
            time.sleep(0.05)
        assert engine.state == "failed"
        try:
            urlopen(base + "/health", timeout=2)
            raise AssertionError("failed group still reports healthy")
        except HTTPError as exc:
            assert exc.code == 503
        try:
            engine.generate("Hello", 2)
            raise AssertionError("failed group accepted work")
        except RuntimeError:
            pass
        try:
            engine.close()
        except RuntimeError:
            pass
        assert all(process.poll() is not None for process in engine._processes)
        result.update(failed_group_health=503, workers_exited=True)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        try:
            engine.close()
        except RuntimeError:
            pass
        (args.output / "summary.json").write_text(json.dumps(result, indent=2))
    # Closing with queued and active requests must drain them, then stop all ranks.
    draining = DistributedEngine(ParallelConfig(args.model, world_size=4, mode="load", archive=args.archive,
        max_batch=4, max_context=64, num_blocks=32), log_dir=args.output / "drain")
    try:
        futures = draining.submit_many(["The capital of France is"] * 8, 8)
        draining.close()
        assert all(future.result(timeout=1)["token_ids"] == expected for future in futures)
        assert all(process.poll() is not None for process in draining._processes)
        result.update(passed=True, graceful_drain_requests=len(futures))
    finally:
        draining.close()
        (args.output / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
