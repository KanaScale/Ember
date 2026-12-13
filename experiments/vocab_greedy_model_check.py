"""One Qwen3-32B TP4 C64 LOAD measurement; SAVE only prepares and validates."""
import argparse
import json
from pathlib import Path
import time

from compare_current_stock_api import memory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--mode', choices=('save', 'load'), required=True)
    parser.add_argument('--fixture', type=Path, required=True,
                        help='Existing input/output fixture, used only for correctness')
    args = parser.parse_args()
    out = args.root / args.mode
    out.mkdir(parents=True)
    result, engine = {'passed': False, 'mode': args.mode}, None
    try:
        from ember.distributed.engine import DistributedEngine
        from ember.distributed.config import ParallelConfig
        cfg = ParallelConfig('/home/kanascale/models/Qwen3-32B', world_size=4, mode=args.mode,
            archive=str(args.root / 'archive'), max_batch=64, max_context=4096,
            block_size=16, num_blocks=4097, auto_kv_capacity=True, decode_fastpath=True,
            elastic_kv=True, device_memory_budget_mib=24576)
        started = time.monotonic()
        engine = DistributedEngine(cfg, log_dir=out / 'workers')
        ready = time.monotonic()
        (out / 'ready.json').write_text(json.dumps({'ready_monotonic': ready}))
        result.update(api_startup_seconds=ready-started, configuration=cfg.compatibility(),
                      rank_startup=engine.rank_startup, ready_memory_mib=memory())
        if args.mode == 'load':
            assert all(r['capture_calls'] == r['cuda_capture_calls'] == 0 for r in engine.rank_startup)
            assert engine.memory_budget['kv_group_limit'] >= 240
            engine.scheduler.configure_budget(engine._kv_residency, 240)
            engine.memory_budget.update(kv_group_limit=240,
                kv_budget_bytes=240*engine.rank_startup[0]['kv_residency']['group_bytes'])
            fixture = json.loads(args.fixture.read_text())
            prompts = [engine.tokenizer.decode(ids) for ids in fixture['input_ids']]
            assert [engine.tokenizer.encode(p) for p in prompts] == fixture['input_ids']
            engine.tokenizer.eos_token_id = None
            started = time.monotonic()
            tokens = [x['token_ids'] for x in engine.generate_many(prompts, 32)]
            elapsed = time.monotonic() - started
            assert tokens == fixture['cold']['tokens']
            result['measurement'] = {'requests': len(prompts), 'input_tokens_per_request': 2048,
                'output_tokens_per_request': 32, 'seconds': elapsed,
                'output_tokens_per_second': sum(map(len, tokens))/elapsed,
                'memory_mib': memory(), 'kv': engine.kv_memory(), 'tokens': tokens,
                'execution': {k: engine.execution_stats()[k] for k in
                              ('prefix_hit_tokens', 'kv_preemptions', 'admission_deferrals')}}
            result['fixture_output_match'] = True
        # Full-logit diagnostics run after measurement, never inflate measured memory.
        result['graph_checks'] = engine.validate_graphs()
        assert all(len(r['graphs']) == 7 for r in result['graph_checks'])
        result['passed'] = True
    finally:
        if engine is not None:
            engine.close()
        (out / 'summary.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__': main()
