"""One real-model KV-pressure regression against serial greedy generation."""
import argparse
import json
from pathlib import Path

from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine
from experiments.compare_native_engines import PROMPTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--oracle', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'passed': False, 'requests': 16, 'max_new_tokens': 32}
    engine = None
    try:
        engine = DistributedEngine(ParallelConfig(args.model, world_size=4, mode='load',
            archive=args.archive, max_batch=64, max_context=64, num_blocks=32,
            decode_fastpath=True, decode_fusion=True), log_dir=args.output/'workers')
        engine.tokenizer.eos_token_id = None
        prompt = PROMPTS['long']
        result['serial'] = engine.generate(prompt, 32)['token_ids']
        result['concurrent'] = [r['token_ids'] for r in engine.generate_many([prompt]*16, 32)]
        result['serial_exact'] = [tokens == result['serial'] for tokens in result['concurrent']]
        assert all(len(tokens)==32 for tokens in result['concurrent'])
        assert engine.scheduler.preemptions > 0, 'workload did not exercise KV pressure'
        assert not engine.scheduler.blocks._owned, 'request KV ownership leaked'
        result['after_recycle'] = engine.generate(prompt, 32)['token_ids']
        assert result['after_recycle'] == result['serial']
        engine.tokenizer.eos_token_id = result['serial'][0]
        result['eos'] = [r['token_ids'] for r in engine.generate_many([prompt]*4, 32)]
        assert all(tokens == result['serial'][:1] for tokens in result['eos'])
        assert not engine.scheduler.blocks._owned
        result['preemptions'] = engine.scheduler.preemptions
        result['prefix_hits'] = engine.scheduler.prefix.hits
        result['cow_copies'] = engine.scheduler.cow_copies
        engine._diagnostic('stats')
        assert engine.scheduler.blocks.free_count == 31
        import torch
        token_ids = engine.tokenizer.encode(prompt, add_special_tokens=True)
        result['teacher_forced'] = engine._diagnostic('prefill_numerics',tokens=[token_ids]*16,
            forced=[result['serial']]*16,dump=str(args.output/'pressure.pt'))
        values = torch.load(args.output/'pressure.pt',weights_only=True)
        oracle = torch.load(args.oracle,weights_only=True)[:,:1].expand(-1,16,-1)
        result['precision'] = {}
        for name, logits in values.items():
            difference = logits-oracle
            result['precision'][name] = dict(
                nrmse=float(difference.square().mean().sqrt()/oracle.square().mean().sqrt()),
                max_abs=float(difference.abs().max()),
                argmax_agreement=float((logits.argmax(-1)==oracle.argmax(-1)).float().mean()))
        assert result['precision']['batch']['nrmse'] <= 0.02
        assert result['precision']['batch']['max_abs'] <= 1.0
        result['passed'] = True
    finally:
        if engine is not None:
            engine.close()
            result['profile'] = engine.profile_report()
        (args.output/'summary.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
