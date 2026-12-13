"""Resource-plan acceptance and server-local timing; invoked inside an allocated job."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def audit_worker(graphs, prefill, *, poison=False):
    import torch
    records, tensors = [], []
    for bucket, entry in graphs.entries.items():
        if entry.float_workspace is not None:
            tensors.append(entry.float_workspace)
            records.append(dict(name=f'decode.{bucket}.float', address=entry.float_workspace.data_ptr(),
                                bytes=entry.float_workspace.numel(),
                                backend=getattr(entry.decode_attention, '_backend', None)))
    if prefill.attention is not None:
        workspace = prefill.attention.workspace
        tensors.append(workspace)
        records.append(dict(name='prefill.float', address=workspace.data_ptr(), bytes=workspace.numel(),
                            backend=getattr(prefill.attention.wrapper, '_backend', None)))
    torch.cuda.synchronize()
    arena = graphs.execution.activation_arena
    if poison:
        for tensor in {t.data_ptr(): t for t in tensors}.values():
            tensor.fill_(165)
        if arena is not None:
            for tensor in arena.bound.provider.tensors.values():
                tensor.fill_(float('nan'))
        step = graphs.execution.step_resources
        if step is not None:
            for bound in (step.host,step.device,step.metadata):
                for tensor in bound.provider.tensors.values():
                    tensor.fill_(1000000)
        torch.cuda.synchronize()
    plan = getattr(graphs.execution, 'workspace_plan', None)
    execution = graphs.execution.resources
    execution.bound.require(execution.ready_requirements, execution.scope)
    free, total = torch.cuda.mem_get_info()
    return dict(resources=records, unique_workspace_bytes=sum({r['address']:r['bytes'] for r in records}.values()),
        activation_arena=arena.report() if arena is not None else None,
        resource_memory=graphs.execution.memory_report(),
        allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
        device_used=total-free, peak_allocated=torch.cuda.max_memory_allocated(),
        plan=plan.description() if plan is not None else None,
        execution_resources=dict(digest=execution.digest,
            logical_resources=len(execution.plan.resources), physical_storages=len(execution.plan.slots),
            physical_bytes=execution.plan.storage_bytes, views=execution.views,
            graph_pins=sorted(execution.bound._pins), readiness_checked=True),
        plan_digest=plan.digest if plan is not None else None)


def run(args):
    import torch
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    from experiments.native_tp_llama_acceptance import precision
    fixture = json.loads((args.oracle/'fixtures.json').read_text())
    truth = torch.load(args.oracle/'fp32.pt', weights_only=True)
    config = ParallelConfig(args.model, world_size=4, mode=args.mode, archive=str(args.archive),
        max_batch=64, max_context=64, num_blocks=args.blocks, decode_fastpath=True)
    result = dict(passed=False, config=config.compatibility())
    engine = None
    try:
        engine = DistributedEngine(config, log_dir=args.output/'workers', profile=True)
        engine.tokenizer.eos_token_id = None
        result['startup_seconds'] = engine.startup_seconds
        result['resources'] = engine._diagnostic('resource_audit', poison=False)
        prompt = fixture['prompts'][0]
        if not args.measure_only:
            result['graphs'] = engine.validate_graphs()
            engine._diagnostic('resource_audit', poison=True)
            assert engine.validate_graphs() == result['graphs'], 'scratch contents changed graph outputs'
            for name, inputs, targets, reference in (
                ('mixed', fixture['inputs'], fixture['targets'], truth),
                ('pressure', [fixture['inputs'][0]]*16, [fixture['targets'][0]]*16,
                 truth[:,:1].expand(-1,16,-1))):
                dump = args.output/f'{name}.pt'
                engine._diagnostic('resource_audit', poison=True)
                checks = engine._diagnostic('prefill_numerics', tokens=inputs, forced=targets, dump=str(dump))
                values = torch.load(dump, weights_only=True)
                result[name] = dict(checks=checks, precision={k:precision(v, reference) for k,v in values.items()})
                for metric in result[name]['precision'].values():
                    assert metric['nrmse'] <= .02 and metric['max_abs'] <= 1.0, (name, metric)
                if args.reference:
                    saved = torch.load(args.reference/f'{name}.pt', weights_only=True)
                    for key in values:
                        torch.testing.assert_close(values[key], saved[key], rtol=0, atol=0)
            result['generated'] = {}
            for name, prompts, count in [('cold', [prompt], 32), ('mixed',fixture['prompts'],8),
                                          ('pressure',[prompt]*16,32), ('recycled',[prompt],32)]:
                result['generated'][name] = [r['token_ids'] for r in engine.generate_many(prompts,count)]
            if args.reference:
                prior = json.loads((args.reference/'summary.json').read_text())
                assert result['graphs'] == prior['graphs']
                assert result['generated'] == prior['generated']
            assert not engine.scheduler.blocks._owned
            engine.tokenizer.eos_token_id = result['generated']['recycled'][0][0]
            assert all(len(r['token_ids']) == 1 for r in engine.generate_many([prompt]*4,32))
            engine.tokenizer.eos_token_id = None
            engine._diagnostic('stats')
            assert engine.scheduler.blocks.free_count == args.blocks-1
        else:
            engine.generate_many([prompt]*8,32)
            result['measurements'] = []
            for repeat in range(10):
                for name, count in [('c1_cold',1),(f'c{args.concurrency}_cold',args.concurrency),
                                    (f'c{args.concurrency}_warm',args.concurrency)]:
                    if not name.endswith('_warm'):
                        engine._diagnostic('stats')  # idle barrier and empty prefix
                    before = engine.execution_stats()
                    start = time.perf_counter()
                    outputs = engine.generate_many([prompt]*count,32)
                    elapsed = time.perf_counter()-start
                    after = engine.execution_stats()
                    assert all(len(r['token_ids'])==32 for r in outputs)
                    result['measurements'].append(dict(repeat=repeat,name=name,seconds=elapsed,
                        output_tokens_per_second=count*32/elapsed,
                        counters={k:after[k]-before[k] for k in ('prefix_hit_tokens','cow_copies','kv_preemptions')},
                        requests=engine.completed_metrics[-count:]))
        result['final_resources'] = engine._diagnostic('resource_audit', poison=False)
        result['stats'] = engine._diagnostic('stats')
        if args.mode == 'load':
            assert all(r['capture_calls']==0 and r['cuda_capture_calls']==0 for r in result['stats'])
        result['passed'] = True
    finally:
        if engine is not None:
            engine.close()
        (args.output/'summary.json').write_text(json.dumps(result,indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--mode', choices=['native','save','load'], required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--oracle', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--blocks', type=int, default=40)
    parser.add_argument('--measure-only', action='store_true')
    parser.add_argument('--concurrency', type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    run(args)


if __name__ == '__main__':
    main()
