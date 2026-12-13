"""Fused Qwen regression for resource ownership and initialization restore."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--mode', choices=['native', 'save', 'load'], required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    from experiments.compare_native_engines import PROMPTS
    from experiments.native_tp_throughput_check import compare
    result, engine = {'passed': False}, None
    try:
        engine = DistributedEngine(ParallelConfig(args.model, world_size=4, mode=args.mode,
            archive=str(args.archive), max_batch=64, max_context=64, num_blocks=40,
            decode_fastpath=True, decode_fusion=True), log_dir=args.output/'workers')
        engine.tokenizer.eos_token_id = None
        result['graphs'] = engine.validate_graphs()
        tokens = engine.tokenizer.encode(PROMPTS['long'], add_special_tokens=True)
        result['logits'] = {}
        for name, size in [('teacher', 0), ('chunk', 128), ('split', 16)]:
            replies = engine.teacher_logits(tokens, prefill_chunk_size=size)
            assert all(r['logits'] == replies[0]['logits'] for r in replies)
            result['logits'][name] = replies[0]['logits']
        result['prefill_errors'] = {k: compare(v, result['logits']['teacher'])
                                   for k, v in result['logits'].items()}
        result['tokens'] = [r['token_ids'] for r in engine.generate_many([PROMPTS['long']]*4,32)]
        result['resources'] = engine._diagnostic('resource_audit', poison=False)
        assert all(r['unique_workspace_bytes'] == 128*1024*1024 for r in result['resources'])
        result['stats'] = engine._diagnostic('stats')
        if args.mode == 'load':
            assert all(r['capture_calls'] == 0 and r['cuda_capture_calls'] == 0 for r in result['stats'])
        if args.reference:
            prior = json.loads((args.reference/'summary.json').read_text())
            for key in ('graphs', 'logits', 'tokens'):
                assert result[key] == prior[key], key
        result['passed'] = True
    finally:
        if engine is not None:
            engine.close()
        (args.output/'summary.json').write_text(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
