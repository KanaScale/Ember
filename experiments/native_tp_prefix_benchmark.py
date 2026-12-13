"""Same configuration and script for frozen old and current engine sources."""
import argparse
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--mode', required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--oracle', type=Path)
    parser.add_argument('--workload-oracle', type=Path)
    args = parser.parse_args()
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    from experiments.compare_native_engines import PROMPTS
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'passed': False, 'mode': args.mode, 'concurrency': 8, 'output_tokens': 32}
    engine = None
    try:
        engine = DistributedEngine(ParallelConfig(args.model, world_size=4, mode=args.mode,
            archive=args.archive, max_batch=8, max_context=64, num_blocks=64,
            decode_fastpath=True, decode_fusion=True), log_dir=args.output/'workers', profile=True)
        engine.tokenizer.eos_token_id = None
        result['startup_seconds'] = engine.startup_seconds
        result['graph_checks'] = engine.validate_graphs()
        prompt = PROMPTS['long']
        result['input_tokens'] = len(engine.tokenizer.encode(prompt, add_special_tokens=True))
        assert result['input_tokens'] == 25
        # Warm the actual batch kernels before cold-prefix steady-state timing.
        expected = engine.generate(prompt, 32)['token_ids']
        result['serial'] = expected
        mixed = [prompt, PROMPTS['short'], 'One plus one is', 'Write a short poem']
        reference = [engine.generate(p, 8)['token_ids'] for p in mixed]
        engine._diagnostic('stats')  # Idle cache invalidation in the current engine.
        result['mixed'] = [r['token_ids'] for r in engine.generate_many(mixed, 8)]
        result['mixed_serial'] = reference
        result['mixed_exact'] = result['mixed'] == reference
        if not hasattr(engine.scheduler, 'prefix'):
            assert result['mixed_exact']
        if args.reference:
            old = json.loads(args.reference.read_text())
            assert reference == old['mixed'] and expected == old['serial']
        warm = [r['token_ids'] for r in engine.generate_many([prompt]*8, 32)]
        assert all(t == expected for t in warm)
        if hasattr(engine.scheduler, 'prefix'):
            import torch
            ids = [engine.tokenizer.encode(p, add_special_tokens=True) for p in mixed]
            dump = args.output/'teacher.pt'
            result['batch_numerics'] = engine._diagnostic('prefill_numerics', tokens=ids,
                forced=reference, dump=str(dump))
            values = torch.load(dump, weights_only=True)
            oracle = torch.load(args.oracle, weights_only=True)
            precision = {}
            for name, logits in values.items():
                difference = logits-oracle
                centered = difference-difference.mean(-1, keepdim=True)
                precision[name] = dict(nrmse=float(difference.square().mean().sqrt()/oracle.square().mean().sqrt()),
                    centered_rmse=float(centered.square().mean().sqrt()),
                    argmax_agreement=float((logits.argmax(-1)==oracle.argmax(-1)).float().mean()),
                    nll=float(torch.nn.functional.cross_entropy(logits.flatten(0,1),torch.tensor(reference).t().flatten())))
            result['fp32_precision'] = precision
            # The frozen independent oracle, not an arbitrary BF16 shape, is the
            # accuracy reference. Record exact-token agreement separately below.
            assert precision['batch']['nrmse'] <= 0.02
            assert precision['batch']['argmax_agreement'] >= precision['serial']['argmax_agreement']
            result['partial_prefix_numerics'] = engine._diagnostic('prefill_numerics',tokens=ids[:3],
                dump=str(args.output/'partial.pt'))
            partial = torch.load(args.output/'partial.pt', weights_only=True)['batch'][0]
            truth = oracle[0,:3]
            result['partial_prefix_nrmse'] = float((partial-truth).square().mean().sqrt()/truth.square().mean().sqrt())
            assert result['partial_prefix_nrmse'] <= 0.02
        if hasattr(engine.scheduler, 'prefix') and args.workload_oracle:
            engine._diagnostic('prefill_numerics',tokens=[ids[0]]*8,
                forced=[expected]*8,dump=str(args.output/'workload.pt'))
            actual = torch.load(args.output/'workload.pt',weights_only=True)
            truth = torch.load(args.workload_oracle,weights_only=True)
            workload = {}
            for name, values in actual.items():
                difference=values-truth
                workload[name]=dict(nrmse=float(difference.square().mean().sqrt()/truth.square().mean().sqrt()),
                    max_abs=float(difference.abs().max()),
                    argmax_agreement=float((values.argmax(-1)==truth.argmax(-1)).float().mean()))
            result['workload_precision']=workload
            assert workload['batch']['nrmse']<=0.02 and workload['batch']['max_abs']<=1.0
            assert workload['batch']['argmax_agreement']>=workload['serial']['argmax_agreement']
        if args.mode == 'load':
            result['measurements'] = {}
            engine._diagnostic('stats')
            for state in ('cold_prefix', 'warm_prefix'):
                before = engine.execution_stats()
                start = time.perf_counter()
                outputs = engine.generate_many([prompt]*8, 32)
                elapsed = time.perf_counter() - start
                assert all(len(r['token_ids']) == 32 and all(0 <= t < 151936 for t in r['token_ids']) for r in outputs)
                after = engine.execution_stats()
                result['measurements'][state] = {'seconds': elapsed, 'output_tokens_per_second': 256/elapsed,
                    'token_ids': [r['token_ids'] for r in outputs],
                    'serial_exact': [r['token_ids'] == expected for r in outputs],
                    'chunk_steps': after['chunk_prefill_steps'] - before['chunk_prefill_steps'],
                    'prefix_hit_tokens': after.get('prefix_hit_tokens', 0) - before.get('prefix_hit_tokens', 0),
                    'cow_copies': after.get('cow_copies', 0) - before.get('cow_copies', 0)}
        result['passed'] = True
    finally:
        if engine is not None:
            engine.close()
            result['profile'] = engine.profile_report()
        (args.output/'summary.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
