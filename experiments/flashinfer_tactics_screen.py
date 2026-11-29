"""Bounded native V2 tactic screening; timers run on the GPU server.

Tune and replay are separate processes. This is an operator screen, not a
model benchmark or a Foundry persistence result. The default graphs are
captured before tuning in a separate, empty, context-scoped managed store.
"""
import argparse
import dataclasses
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import statistics
import time
import traceback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('tune', 'replay'), required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--claim-id', required=True)
    p.add_argument('--gpu', required=True)
    args = p.parse_args()
    if args.output.exists() or (args.phase == 'tune' and args.cache.exists()):
        p.error('use a new output and a new tuning cache')
    if args.phase == 'replay' and not list(args.cache.glob('v2/*/entries/*.json')):
        p.error('replay requires the completed native tuning cache')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    from experiments.run_sglang_custom_ar_screen import allocation
    allocation(args.claim_id, [args.gpu], 'claim')
    import torch
    import flashinfer
    from flashinfer.autotune_cache import MeasurementPolicy, ReplayCoverage

    result = dict(phase=args.phase, claim_id=args.claim_id, gpu=args.gpu,
                  scope='single GPU FP8 cuBLAS operator; no model/Foundry claim',
                  passed=False, cases=[], rounds=[],
                  versions={n: importlib.metadata.version(n)
                            for n in ('torch', 'flashinfer-python')},
                  source_sha256={})
    for name, obj in [('autotune', flashinfer.autotune_v2), ('gemm', flashinfer.bmm_fp8)]:
        result['source_sha256'][name] = hashlib.sha256(Path(inspect.getfile(inspect.unwrap(obj))).read_bytes()).hexdigest()
    try:
        torch.manual_seed(123)
        stream = torch.cuda.Stream()
        policy = MeasurementPolicy(execution_mode='cuda_graph', cold_l2=False,
                                   graph_timing='amortized')
        buckets = (16, 64, 256)
        common = dict(cache_scope='context', measurement_policy=policy,
                      tuning_buckets=buckets, round_up=True)
        result['measurement_policy'] = dataclasses.asdict(policy)
        cases = []
        for m in buckets:
            x = ((torch.randint(0, 2, (1, m, 4096), device='cuda') * 2 - 1) / 16).to(torch.float8_e4m3fn)
            w = ((torch.randint(0, 2, (1, 4096, 4096), device='cuda') * 2 - 1) / 16).to(torch.float8_e4m3fn).transpose(-2, -1)
            sa, sb = torch.ones(1, device='cuda'), torch.ones(1, device='cuda')
            out = torch.empty((1, m, 4096), dtype=torch.bfloat16, device='cuda')
            reference = torch.bmm(x.float(), w.float()).to(torch.bfloat16)
            cases.append(dict(m=m, inputs=(x, w, sa, sb), out=out, reference=reference, graphs={}))
        torch.cuda.synchronize()

        def body(case):
            flashinfer.bmm_fp8(*case['inputs'], torch.bfloat16,
                              out=case['out'], backend='cublas')

        operations_per_graph = 16

        def capture(case, name):
            with torch.cuda.stream(stream):
                body(case)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(operations_per_graph):
                    body(case)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(case['out'], case['reference'], rtol=0, atol=0)
            case['graphs'][name] = graph

        default_report = ReplayCoverage()
        # Separate store and context identity prevent in-memory tuned winners
        # or ambient legacy configs from contaminating the heuristic baseline.
        with flashinfer.autotune_v2(mode='replay', cache_root=str(args.output.with_suffix('.empty-cache')),
                                   replay_report=default_report, **common):
            for case in cases:
                capture(case, 'default')
        result['default_coverage'] = dataclasses.asdict(default_report)
        expected_lookups = (operations_per_graph + 1) * len(cases)
        if default_report.hits or default_report.misses != expected_lookups:
            raise RuntimeError('default baseline lookup coverage differs from expected')
        if args.phase == 'tune':
            start = time.perf_counter()
            with flashinfer.autotune_v2(mode='tune', cache_root=str(args.cache), **common):
                for case in cases:
                    with torch.cuda.stream(stream):
                        body(case)
            torch.cuda.synchronize()
            result['tune_seconds'] = time.perf_counter() - start
        report = ReplayCoverage()
        with flashinfer.autotune_v2(mode='replay', cache_root=str(args.cache),
                                   replay_report=report, strict_replay=True, **common):
            for case in cases:
                capture(case, 'tuned')
        result['tuned_coverage'] = dataclasses.asdict(report)
        if report.misses or report.hits != expected_lookups:
            raise RuntimeError('strict replay lookup coverage differs from expected')
        iterations = 200
        result.update(iterations=iterations, operations_per_graph=operations_per_graph,
                      order=['default', 'tuned', 'tuned', 'default'], repeats=3,
                      timing='CUDA events around 200 graph.replay calls, each with 16 GEMMs; divide by 3200; hot repeated operands; server-local')
        for case in cases:
            samples = {'default': [], 'tuned': []}
            for repeat in range(3):
                for name in result['order']:
                    graph = case['graphs'][name]
                    for _ in range(20):
                        graph.replay()
                    torch.cuda.synchronize()
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                    for _ in range(iterations):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    us = begin.elapsed_time(end) * 1000 / iterations / operations_per_graph
                    samples[name].append(us)
                    result['rounds'].append(dict(m=case['m'], repeat=repeat, mode=name, us=us))
                    torch.testing.assert_close(case['out'], case['reference'], rtol=0, atol=0)
            medians = {k: statistics.median(v) for k, v in samples.items()}
            result['cases'].append(dict(m=case['m'], n=4096, k=4096,
                output_elements=case['out'].numel(), exact_reference=True,
                reference_sha256=hashlib.sha256(case['reference'].view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                samples_us=samples, median_us=medians,
                default_over_tuned=medians['default'] / medians['tuned']))
        result['cache_files'] = {str(f.relative_to(args.cache)): hashlib.sha256(f.read_bytes()).hexdigest()
                                 for f in sorted(args.cache.rglob('*.json'))}
        result['passed'] = True
    except Exception as error:
        result.update(error=str(error), traceback=traceback.format_exc())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('rounds', 'traceback')}))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
