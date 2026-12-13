"""Ember TP4 HTTP arm for the three-way service comparison."""

import argparse
from http.server import ThreadingHTTPServer
import json
from pathlib import Path


class ComparisonHTTPServer(ThreadingHTTPServer):
    request_queue_size = 128


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--mode', choices=('save', 'load'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    from ember.cli import _make_handler
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine

    config = ParallelConfig(
        args.model, world_size=4, mode=args.mode, archive=args.archive,
        max_batch=64, max_context=4096, block_size=16, num_blocks=4097,
        auto_kv_capacity=True, decode_fastpath=True, elastic_kv=True,
        device_memory_budget_mib=24576, operator_resources=True,
        shared_blas_workspace=True, weight_packing=True,
        prefill_decode_overlap=True, overlap_weight_loading=True,
        worker_prepare_overlap=True, prefill_graphs=True,
        prefill_tail_graphs=True, prefill_qkv_fusion=True,
        prefill_kv_only=True, coalesce_prefill=True,
        prefill_token_relay=True,
    )
    engine = DistributedEngine(config, log_dir=args.output / 'workers')
    engine.tokenizer.eos_token_id = None  # Fixed-length comparison with SG ignore_eos.
    assert engine.num_blocks == 16385 and engine.memory_budget['kv_group_limit'] >= 240
    engine.scheduler.configure_budget(engine._kv_residency, 240)
    (args.output / 'configuration.json').write_text(json.dumps({
        'contract': config.compatibility(), 'num_blocks': engine.num_blocks,
        'kv_group_limit': engine.memory_budget['kv_group_limit'],
        'physical_kv_group_budget': 240}, indent=2))
    (args.output / 'startup.json').write_text(json.dumps(engine.profile_report(), indent=2))
    class ValidationHandler(_make_handler(engine)):
        def do_GET(self):
            if self.path == '/residency':
                payload = engine.kv_memory()
            elif self.path == '/validate-final':
                first = engine.generate('Continue the alphabet after A, B, C:', 1)['token_ids'][0]
                engine.tokenizer.eos_token_id = first
                result = engine.generate('Continue the alphabet after A, B, C:', 8)
                engine.tokenizer.eos_token_id = None
                assert result['token_ids'] == [first]
                trimmed = engine.trim_kv_cache(target_mib=32)
                assert all(x['kv_residency']['mapped_groups'] == [0] for x in trimmed)
                engine.trim_kv_cache()
                payload = dict(eos_passed=True, trim_passed=True, after=engine.kv_memory())
            else:
                return super().do_GET()
            body=json.dumps(payload).encode()
            self.send_response(200);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    server = ComparisonHTTPServer(('127.0.0.1', args.port), ValidationHandler)
    try:
        print(f'Ember ready at http://127.0.0.1:{args.port}', flush=True)
        server.serve_forever()
    finally:
        server.server_close()
        engine.close()
        (args.output / 'final.json').write_text(json.dumps(engine.profile_report(), indent=2))


if __name__ == '__main__':
    main()
