"""Matched one-batch LOAD timing; shared harness for pre/post greedy sources."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from compare_current_stock_api import memory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--operator-resources', action='store_true')
    parser.add_argument('--weight-packing', action='store_true')
    parser.add_argument('--shared-blas-workspace', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    result, engine = {'passed': False}, None
    try:
        from ember.distributed.engine import DistributedEngine
        from ember.distributed.config import ParallelConfig
        cfg = ParallelConfig('/home/kanascale/models/Qwen3-32B', world_size=4, mode='load',
            archive=str(args.archive), max_batch=64, max_context=4096,
            block_size=16, num_blocks=4097, auto_kv_capacity=True, decode_fastpath=True,
            elastic_kv=True, device_memory_budget_mib=24576)
        if args.operator_resources:
            from dataclasses import replace
            cfg = replace(cfg, operator_resources=True)
        if args.weight_packing:
            from dataclasses import replace
            cfg = replace(cfg, weight_packing=True)
        if args.shared_blas_workspace:
            from dataclasses import replace
            cfg = replace(cfg, shared_blas_workspace=True)
        started = time.monotonic()
        engine = DistributedEngine(cfg, log_dir=args.out / 'workers')
        ready = time.monotonic()
        (args.out / 'ready.json').write_text(json.dumps({'ready_monotonic': ready}))
        result.update(api_startup_seconds=ready-started, configuration=cfg.compatibility(),
                      rank_startup=engine.rank_startup, ready_memory_mib=memory())
        assert all(r['capture_calls'] == r['cuda_capture_calls'] == 0 for r in engine.rank_startup)
        assert engine.memory_budget['kv_group_limit'] >= 240
        engine.scheduler.configure_budget(engine._kv_residency, 240)
        engine.memory_budget.update(kv_group_limit=240,
            kv_budget_bytes=240*engine.rank_startup[0]['kv_residency']['group_bytes'])
        fixture = json.loads(args.fixture.read_text())
        prompts = [engine.tokenizer.decode(ids) for ids in fixture['input_ids']]
        assert [engine.tokenizer.encode(p) for p in prompts] == fixture['input_ids']
        engine.tokenizer.eos_token_id = None
        # Identical request warmup, then remove every warmup prefix and KV group.
        started = time.monotonic()
        warm = [r['token_ids'] for r in engine.generate_many(prompts[:1], 32)]
        result['warmup_seconds'] = time.monotonic()-started
        assert warm == fixture['cold']['tokens'][:1]
        result['after_warmup_trim'] = engine.trim_kv_cache()
        assert all(r['kv_residency']['mapped_groups'] == [0] for r in result['after_warmup_trim'])
        result['warmup_memory_mib'] = memory()

        # Workers already complete their stream (or synchronous D2H) before reply.
        # No extra CUDA sync/events or production-code changes are introduced.
        calls = []
        original_rpc = engine._rpc

        def timed_rpc(op, **kwargs):
            start = time.monotonic()
            replies = original_rpc(op, **kwargs)
            end = time.monotonic()
            row = {'op': op, 'start': start, 'end': end, 'seconds': end-start}
            if op == 'prefill_batch':
                chunks = kwargs['chunks']
                row.update(tokens=sum(len(c.token_ids) for c in chunks),
                           chunks=len(chunks), samples=sum(c.sample for c in chunks))
            elif op == 'execute':
                row.update(tasks=len(kwargs['plan'].tasks),
                           samples=sum(t.sample for t in kwargs['plan'].tasks))
            calls.append(row)
            return replies

        engine._rpc = timed_rpc
        before = engine.execution_stats()
        started = time.monotonic()
        tokens = [r['token_ids'] for r in engine.generate_many(prompts, 32)]
        ended = time.monotonic()
        engine._rpc = original_rpc
        measured_calls = [r for r in calls if started <= r['start'] and r['end'] <= ended]
        elapsed = ended-started
        result['measurement'] = {
            'seconds': elapsed, 'output_tokens_per_second': sum(map(len, tokens))/elapsed,
            'tokens': tokens, 'memory_mib': memory(), 'kv': engine.kv_memory(),
            'execution': {k: engine.execution_stats()[k]-before[k] for k in
                          ('prefix_hit_tokens', 'kv_preemptions', 'admission_deferrals')},
            'rpc_calls': measured_calls,
            'prefill_seconds': sum(r['seconds'] for r in measured_calls if r['op']=='prefill_batch'),
            'decode_seconds': sum(r['seconds'] for r in measured_calls if r['op']=='execute'),
            'prefill_tokens': sum(r.get('tokens', 0) for r in measured_calls),
            'decode_tokens': sum(r.get('samples', 0) for r in measured_calls if r['op']=='execute'),
            'rpc_counts': dict(Counter(r['op'] for r in measured_calls)),
            'decode_batch_histogram': dict(Counter(r['tasks'] for r in measured_calls if r['op']=='execute')),
        }
        row = result['measurement']
        row['other_seconds'] = elapsed-row['prefill_seconds']-row['decode_seconds']
        assert tokens == fixture['cold']['tokens']
        assert row['prefill_tokens'] == 64*2048 and row['decode_tokens'] == 64*31
        assert row['execution']['prefix_hit_tokens'] == row['execution']['kv_preemptions'] == 0
        result['timing_scope'] = {
            'order': ['startup', 'one_request_2048_to_32', 'trim_all_prefixes',
                      'one_cold_batch_64x2048_to_32', 'memory', 'graph_diagnostics'],
            'clock': 'server time.monotonic',
            'total': 'generate_many entry to return, including tokenization and scheduling',
            'stages': 'sum of disjoint synchronous RPCs, including IPC/input/KV/compute/sampling',
            'other': 'total minus prefill and decode RPC time',
        }
        # Identical placement after timing and memory, independent of oracle transport.
        result['graph_checks'] = engine.validate_graphs()
        assert all(len(r['graphs']) == 7 for r in result['graph_checks'])
        result['passed'] = True
    finally:
        if engine is not None:
            engine.close()
        (args.out / 'summary.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
