"""Qwen3 single-configuration acceptance for schema-budget KV growth."""
import argparse
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('save', 'load'), required=True)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--auto', action='store_true')
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    from experiments.compare_native_engines import PROMPTS
    from experiments.native_tp_throughput_check import compare
    options = {'auto_kv_capacity': True} if args.auto else {}
    config = ParallelConfig('/home/kanascale/models/Qwen3-32B', world_size=4, mode=args.mode,
        archive=args.archive, max_batch=64, max_context=64, num_blocks=40,
        decode_fastpath=True, **options)
    result, engine = {'passed': False, 'config': config.compatibility()}, None
    try:
        engine = DistributedEngine(config, log_dir=args.output/'workers', profile=True)
        engine.tokenizer.eos_token_id = None
        result['startup_seconds'] = engine.startup_seconds
        result['rank_startup'] = engine.rank_startup
        result['resources'] = engine._diagnostic('resource_audit', poison=False)
        result['blocks'] = engine.scheduler.blocks.capacity + 1
        assert result['blocks'] == (257 if args.auto else 40)
        assert all(r['unique_workspace_bytes'] == (128 if args.auto else 1024)*1024**2
                   for r in result['resources'])
        result['graphs'] = engine.validate_graphs()
        engine._diagnostic('resource_audit', poison=True)
        assert engine.validate_graphs() == result['graphs'], 'scratch poisoning changed logits'
        tokens = engine.tokenizer.encode(PROMPTS['long'], add_special_tokens=True)
        result['prompt_tokens'] = tokens
        result['logits'] = {}
        for name, chunk in [('teacher', 0), ('chunk', 128)]:
            replies = engine.teacher_logits(tokens, prefill_chunk_size=chunk)
            assert all(r['logits'] == replies[0]['logits'] for r in replies)
            result['logits'][name] = replies[0]['logits']
        result['prefill_error'] = compare(result['logits']['chunk'], result['logits']['teacher'])
        if args.baseline:
            baseline = json.loads((args.baseline/'summary.json').read_text())
            assert result['graphs'] == baseline['graphs']
            assert result['logits'] == baseline['logits']
        engine._diagnostic('stats')
        before = engine.execution_stats()
        started = time.perf_counter()
        outputs = engine.generate_many([PROMPTS['long']]*16, 32)
        result['c16_seconds'] = time.perf_counter() - started
        result['tokens'] = [r['token_ids'] for r in outputs]
        assert all(len(tokens) == 32 for tokens in result['tokens'])
        result['c16_tokens_per_second'] = 512 / result['c16_seconds']
        after = engine.execution_stats()
        result['counters'] = {key: after[key] - before[key]
            for key in ('kv_preemptions', 'prefix_hit_tokens', 'cow_copies')}
        result['requests'] = engine.completed_metrics[-16:]
        result['stats'] = engine._diagnostic('stats')
        assert engine.scheduler.blocks.free_count == result['blocks'] - 1
        if args.mode == 'load':
            assert all(r['capture_calls'] == r['cuda_capture_calls'] == 0 for r in result['stats'])
        if args.reference:
            previous = json.loads((args.reference/'summary.json').read_text())
            for key in ('graphs', 'logits', 'tokens', 'blocks', 'counters'):
                assert result[key] == previous[key], key
        result['passed'] = True
    finally:
        if engine is not None:
            engine.close()
        (args.output/'summary.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
