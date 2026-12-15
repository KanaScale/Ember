"""Idle-only graph timing and Nsight capture; excluded from performance requests."""
import argparse
import json
import time
from pathlib import Path


def worker_diagnosis(command, rank, graphs, cache, collective, prefill):
    if command.get('curve'):
        from experiments.decode_curve import measure_worker
        return measure_worker(command, rank, graphs, cache, prefill)
    import torch
    import torch.distributed as dist
    from ember.scheduling.scheduler import ChunkPlan, StepPlan, TokenTask
    tokens, continuation = command['tokens'], command['continuation']
    page = cache.geometry.block_size
    slots = tuple(range(page, page + len(tokens)))
    blocks = tuple(range(1, 1 + (len(tokens) + len(continuation) + page - 1) // page))
    rows = []
    entry = graphs.entries[1]
    with torch.cuda.stream(collective.stream), torch.inference_mode():
        cache.key.zero_()
        cache.value.zero_()
        prefill(ChunkPlan('diagnosis', 0, tuple(tokens), slots, (), True), blocks)
        collective.stream.synchronize()
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        if command.get('nsight'):
            torch.cuda.cudart().cudaProfilerStart()
        graphs.profile = True
        for offset, token in enumerate(continuation):
            position = len(tokens) + offset
            context = tuple(range(page, page + position + 1))
            plan = StepPlan((TokenTask('diagnosis', token, position, context[-1], context, position + 1, True),))
            torch.cuda.nvtx.range_push('decode-step')
            before = time.perf_counter()
            plan_before = graphs.plan_seconds
            graphs._fill(entry, plan, track_copy=False)
            filled = time.perf_counter()
            start.record()
            entry.graph.replay()
            end.record()
            launched = time.perf_counter()
            sample = (entry.output if graphs.execution.greedy_output else
                      entry.output.argmax(-1)).cpu().tolist()
            finished = time.perf_counter()
            rows.append(dict(fill_ms=(filled-before)*1000, plan_ms=(graphs.plan_seconds-plan_before)*1000,
                             launch_ms=(launched-filled)*1000, gpu_ms=start.elapsed_time(end),
                             sample_sync_ms=(finished-launched)*1000, total_ms=(finished-before)*1000,
                             sample=sample))
            torch.cuda.nvtx.range_pop()
        graphs.profile = False
        if command.get('nsight'):
            torch.cuda.cudart().cudaProfilerStop()
        cache.key.zero_()
        cache.value.zero_()
        collective.stream.synchronize()
    return {'rank': rank, 'steps': rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--nsight', action='store_true')
    parser.add_argument('--decode-fusion', action='store_true')
    args = parser.parse_args()
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    from experiments.compare_native_engines import PROMPTS
    args.output.mkdir(parents=True)
    baseline = json.loads(args.reference.read_text())
    arm = next(a for a in baseline['arms'] if a['label']=='candidate-load')
    continuation = arm['warmup']['requests'][0]['tokens'][:8]
    engine = DistributedEngine(ParallelConfig('/home/kanascale/models/Qwen3-32B', world_size=4,
             mode='load', archive=args.archive, max_batch=64, max_context=64, num_blocks=32,
             decode_fastpath=True, decode_fusion=args.decode_fusion), log_dir=args.output/'workers')
    try:
        tokens = engine.tokenizer.encode(PROMPTS['long'], add_special_tokens=True)
        result = engine._diagnostic('diagnose_decode', tokens=tokens, continuation=continuation, nsight=args.nsight)
        (args.output/'diagnosis.json').write_text(json.dumps(result, indent=2))
    finally:
        engine.close()


if __name__ == '__main__':
    main()
