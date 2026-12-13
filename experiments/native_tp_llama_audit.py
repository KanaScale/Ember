"""Independent BF16/FP32 audit of a stopped TinyLlama acceptance run."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from experiments.native_tp_llama_acceptance import precision, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    fixture = json.loads((args.root/'oracle/fixtures.json').read_text())
    truth = torch.load(args.root/'oracle/fp32.pt', weights_only=True)
    values = torch.load(args.root/'save/pressure.pt', weights_only=True)
    difference = (values['batch']-truth[:,:1]).abs()
    worst = (difference == difference.max()).nonzero()[0].tolist()
    report = dict(worst=dict(step=worst[0], request=worst[1], vocabulary_id=worst[2],
        fp32_logit=float(truth[worst[0],0,worst[2]]),
        ember_logit=float(values['batch'][tuple(worst)])))
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
        attn_implementation='eager', local_files_only=True).eval().to('cuda:0')
    outputs = []
    with torch.inference_mode():
        for ids, targets in zip(fixture['inputs'], fixture['targets']):
            steps = []
            for step in range(32):
                sequence = torch.tensor([ids+targets[:step]], device='cuda:0')
                steps.append(model(sequence, use_cache=False).logits[0,-1].float().cpu())
            outputs.append(torch.stack(steps))
    baseline = torch.stack(outputs, dim=1)
    torch.save(baseline, args.output/'hf-bf16.pt')
    report['hf_bf16'] = precision(baseline[:,:1], truth[:,:1])
    report['hf_at_worst'] = float(baseline[worst[0],0,worst[2]])
    report['ember_vs_hf_bf16'] = {k:precision(v, baseline[:,:1]) for k,v in values.items()}
    report['per_step'] = [dict(step=i, hf=precision(baseline[i,:1], truth[i,:1]),
        ember=precision(values['batch'][i], truth[i,:1])) for i in range(32)]
    del model
    torch.cuda.empty_cache()
    from ember.distributed.engine import DistributedEngine
    from ember.distributed.config import ParallelConfig
    engine = None
    try:
        engine = DistributedEngine(ParallelConfig(args.model, world_size=4, mode='native',
            max_batch=1, max_context=64, num_blocks=8, attention='torch', dtype='float32',
            optimized=False, prefill_chunk_size=0), log_dir=args.output/'workers')
        report['tp4_fp32'] = []
        for row, step in [(0,0),(0,worst[0]),(1,7),(2,7),(3,7)]:
            replies = engine.teacher_logits(fixture['inputs'][row]+fixture['targets'][row][:step])
            actual = torch.tensor(replies[0]['logits'])
            metric = precision(actual, truth[step,row])
            report['tp4_fp32'].append(dict(row=row, step=step, **metric))
            assert metric['nrmse'] <= 1e-4 and metric['max_abs'] <= 0.002, metric
        report['fp32_passed'] = True
    finally:
        if engine is not None:
            engine.close()
        write(args.output/'summary.json', report)


if __name__ == '__main__':
    main()
