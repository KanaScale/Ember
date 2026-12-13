"""Real-weight second-model acceptance; independent FP32 oracle and fresh SAVE/LOAD."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def write(path, value):
    path.write_text(json.dumps(value, indent=2))


def oracle(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    text = 'Explain how a computer works in simple terms. Describe the processor, memory, storage, and how they work together to run a program.'
    tokens = tokenizer.encode(text)[:25]
    prompt = tokenizer.decode(tokens, skip_special_tokens=True)
    tokens = tokenizer.encode(prompt)
    assert len(tokens) == 25
    prompts = [prompt, 'One plus one is', 'Write a short poem about rain.', 'Explain gravity.']
    inputs = [tokenizer.encode(p) for p in prompts]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
        attn_implementation='eager', local_files_only=True).eval().to('cuda:0')
    targets, logits = [], []
    with torch.inference_mode():
        for ids in inputs:
            sequence = torch.tensor([ids], device='cuda:0')
            steps, sampled = [], []
            for _ in range(32):
                output = model(sequence, use_cache=False).logits[0, -1].float()
                steps.append(output.cpu())
                token = int(output.argmax())
                sampled.append(token)
                sequence = torch.cat([sequence, torch.tensor([[token]], device=sequence.device)], dim=1)
            targets.append(sampled)
            logits.append(torch.stack(steps))
    torch.save(torch.stack(logits, dim=1), args.output/'fp32.pt')
    write(args.output/'fixtures.json', dict(prompts=prompts, inputs=inputs, targets=targets,
          dtype='float32', attention='transformers eager', tf32=False))


def precision(actual, reference):
    difference = actual-reference
    return dict(nrmse=float(difference.square().mean().sqrt()/reference.square().mean().sqrt()),
                max_abs=float(difference.abs().max()),
                argmax_agreement=float((actual.argmax(-1)==reference.argmax(-1)).float().mean()))


def engine_check(args):
    import torch
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    fixture = json.loads((args.oracle/'fixtures.json').read_text())
    truth = torch.load(args.oracle/'fp32.pt', weights_only=True)
    result, engine = dict(passed=False, mode=args.mode), None
    def numerical(name, inputs, targets, reference):
        dump = args.output/f'{name}.pt'
        diagnostic = engine._diagnostic('prefill_numerics', tokens=inputs, forced=targets, dump=str(dump))
        values = torch.load(dump, weights_only=True)
        metrics = {key:precision(value, reference) for key,value in values.items()}
        result[name] = dict(diagnostic=diagnostic, precision=metrics,
            logits_sha256={key:hashlib.sha256(value.numpy().tobytes()).hexdigest() for key,value in values.items()})
        for metric in metrics.values():
            assert metric['nrmse'] <= 0.02 and metric['max_abs'] <= 1.0, (name, metrics)
        if args.reference:
            saved = torch.load(args.reference/f'{name}.pt', weights_only=True)
            for key in values:
                torch.testing.assert_close(values[key], saved[key], atol=0, rtol=0)
    try:
        config = ParallelConfig(args.model, world_size=4, mode=args.mode, archive=args.archive,
            max_batch=16, max_context=64, num_blocks=40, decode_fastpath=True)
        engine = DistributedEngine(config, log_dir=args.output/'workers', profile=True)
        engine.tokenizer.eos_token_id = None
        result['startup_seconds'] = engine.startup_seconds
        result['configuration'] = config.compatibility()
        result['graph_checks'] = engine.validate_graphs()
        if args.reference:
            saved = json.loads((args.reference/'summary.json').read_text())
            assert result['graph_checks'] == saved['graph_checks']
        numerical('mixed', fixture['inputs'], fixture['targets'], truth)
        numerical('pressure', [fixture['inputs'][0]]*16, [fixture['targets'][0]]*16,
                  truth[:,:1].expand(-1,16,-1))
        pressure = result['pressure']['diagnostic'][0]['scheduling']['batch']
        assert pressure['preemptions'] > 0 and pressure['cow_copies'] > 0, pressure
        prompt = fixture['prompts'][0]
        result['serial'] = engine.generate(prompt, 32)['token_ids']
        result['mixed_generated'] = [r['token_ids'] for r in engine.generate_many(fixture['prompts'], 8)]
        result['concurrent'] = [r['token_ids'] for r in engine.generate_many([prompt]*16, 32)]
        assert all(len(ids)==32 for ids in result['concurrent'])
        result['serial_exact'] = [ids==result['serial'] for ids in result['concurrent']]
        assert not engine.scheduler.blocks._owned
        result['recycled'] = engine.generate(prompt, 32)['token_ids']
        result['recycled_exact'] = result['recycled'] == result['serial']
        if not result['recycled_exact']:
            # A cold/hot BF16 argmax tie is not a restore mismatch. Require the
            # independent audit of these actual generated paths, without changing
            # the FP32 error limits or SAVE/LOAD bitwise requirements.
            audit = json.loads(args.free_oracle_report.read_text())
            assert audit['passed']
            assert all(p['nrmse'] <= 0.02 and p['max_abs'] <= 1.0 for p in audit['precision'].values())
            for name,key in (('cold','serial'),('mixed','mixed_generated'),('pressure','concurrent'),('recycled','recycled')):
                audited = [r['token_ids'] for r in audit['requests'] if r['group']==name]
                expected = [result[key]] if name in ('cold','recycled') else result[key]
                assert audited == expected, name
            assert audit['stats']['rank_startup'][0]['compatibility']['configuration'] == config.compatibility()
            result['free_generation_audit'] = str(args.free_oracle_report)
        if args.reference:
            for key in ('serial', 'mixed_generated', 'concurrent', 'recycled'):
                assert result[key] == saved[key], key
        engine.tokenizer.eos_token_id = result['serial'][0]
        result['eos'] = [r['token_ids'] for r in engine.generate_many([prompt]*4, 32)]
        assert all(ids==result['serial'][:1] for ids in result['eos'])
        engine.tokenizer.eos_token_id = None
        engine._diagnostic('stats')
        assert engine.scheduler.blocks.free_count == 39
        if args.mode == 'load':
            engine.generate_many([prompt]*8, 32)  # Untimed actual-batch warmup.
            engine._diagnostic('stats')
            result['measurements'] = {}
            for name, count in [('c1_cold',1), ('c8_cold',8), ('c8_warm',8)]:
                if name != 'c8_warm':
                    engine._diagnostic('stats')
                before = engine.execution_stats()
                start = time.perf_counter()
                outputs = engine.generate_many([prompt]*count, 32)
                seconds = time.perf_counter()-start
                after = engine.execution_stats()
                assert all(len(r['token_ids'])==32 for r in outputs)
                result['measurements'][name] = dict(seconds=seconds, output_tokens_per_second=count*32/seconds,
                    tokens=[r['token_ids'] for r in outputs],
                    counters={k:after[k]-before[k] for k in ('prefix_hit_tokens','cow_copies','kv_preemptions')},
                    requests=engine.completed_metrics[-count:])
            assert result['measurements']['c8_warm']['counters']['prefix_hit_tokens'] > 0
            assert result['measurements']['c8_warm']['counters']['cow_copies'] > 0
        result['stats'] = engine._diagnostic('stats')
        if args.mode == 'load':
            assert all(r['cuda_capture_calls']==0 and r['capture_calls']==0 for r in result['stats'])
        result['passed'] = True
    finally:
        if engine is not None:
            engine.close()
            result['profile'] = engine.profile_report()
        write(args.output/'summary.json', result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--mode', choices=['oracle','save','load'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archive')
    parser.add_argument('--oracle', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--free-oracle-report', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (oracle if args.mode=='oracle' else engine_check)(args)


if __name__ == '__main__':
    main()
