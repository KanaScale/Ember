"""One model/configuration, one cold C8 measurement, with correctness first."""
import argparse
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('save', 'load'), required=True)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    from experiments.native_tp_llama_acceptance import precision
    oracle = Path('/home/kanascale/Ember/experiments/runs/tinyllama-20261205/job/oracle')
    fixture = json.loads((oracle/'fixtures.json').read_text())
    truth = torch.load(oracle/'fp32.pt', weights_only=True)
    config = ParallelConfig('/home/kanascale/models/TinyLlama-1.1B-Chat-v1.0', world_size=4,
        mode=args.mode, archive=args.archive, max_batch=64, max_context=64, num_blocks=40,
        decode_fastpath=True)
    result, engine = {'passed': False, 'config': config.compatibility()}, None
    try:
        engine = DistributedEngine(config, log_dir=args.output/'workers')
        engine.tokenizer.eos_token_id = None
        result['startup_seconds'] = engine.startup_seconds
        result['resources'] = engine._diagnostic('resource_audit', poison=False)
        result['graphs'] = engine.validate_graphs()
        dump = args.output/'logits.pt'
        result['numerics'] = engine._diagnostic('prefill_numerics', tokens=fixture['inputs'],
            forced=fixture['targets'], dump=str(dump))
        logits = torch.load(dump, weights_only=True)
        result['precision'] = {key: precision(value, truth) for key, value in logits.items()}
        assert all(m['nrmse'] <= .02 and m['max_abs'] <= 1.0 for m in result['precision'].values())
        if args.reference:
            previous = torch.load(args.reference/'logits.pt', weights_only=True)
            for key in logits:
                torch.testing.assert_close(logits[key], previous[key], rtol=0, atol=0)
        engine._diagnostic('stats')  # Existing idle barrier clears the prefix cache.
        started = time.perf_counter()
        outputs = engine.generate_many([fixture['prompts'][0]]*8, 32)
        result['c8_seconds'] = time.perf_counter() - started
        result['tokens'] = [r['token_ids'] for r in outputs]
        assert all(len(tokens) == 32 for tokens in result['tokens'])
        result['c8_tokens_per_second'] = 256 / result['c8_seconds']
        result['stats'] = engine._diagnostic('stats')
        if args.mode == 'load':
            assert all(r['capture_calls'] == r['cuda_capture_calls'] == 0 for r in result['stats'])
        if args.reference:
            previous = json.loads((args.reference/'summary.json').read_text())
            assert result['tokens'] == previous['tokens']
            assert result['graphs'] == previous['graphs']
        result['passed'] = True
    finally:
        if engine is not None:
            engine.close()
        (args.output/'summary.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
