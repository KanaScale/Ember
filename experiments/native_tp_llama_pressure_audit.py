"""Separate BF16 execution effects from KV pressure and graph restoration."""
import argparse
import json
from pathlib import Path
import torch
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine
from experiments.native_tp_llama_acceptance import precision, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', required=True)
    args = p.parse_args()
    args.output.mkdir()
    fixture = json.loads((args.root/'oracle/fixtures.json').read_text())
    truth = torch.load(args.root/'oracle/fp32.pt', weights_only=True)[:,:1]
    report = {}
    # Fixed original accuracy limits remain unchanged; this run is diagnostic,
    # does not claim BF16 acceptance and performs no throughput measurements.
    for name in ('load_bf16','native_fp32'):
        fp32 = name == 'native_fp32'
        engine = None
        try:
            engine = DistributedEngine(ParallelConfig(args.model, world_size=4,
                mode='native' if fp32 else 'load', archive=None if fp32 else str(args.root/'archive'),
                max_batch=16,max_context=64,num_blocks=40,prefill_chunk_size=128,
                dtype='float32' if fp32 else 'bfloat16', attention='torch' if fp32 else 'flashinfer',
                optimized=not fp32,decode_fastpath=not fp32),log_dir=args.output/name/'workers',profile=True)
            report[name] = dict(startup_seconds=engine.startup_seconds, checks=engine.validate_graphs())
            if not fp32:
                saved = json.loads((args.root/'save/summary.json').read_text())
                assert report[name]['checks'] == saved['graph_checks']
            for count in ([1,16] if not fp32 else [16]):
                path = args.output/f'{name}-c{count}.pt'
                result = engine._diagnostic('prefill_numerics', tokens=[fixture['inputs'][0]]*count,
                    forced=[fixture['targets'][0]]*count,dump=str(path))
                values = torch.load(path,weights_only=True)
                metrics = {k:precision(v,truth) for k,v in values.items()}
                report[name][f'c{count}'] = dict(diagnostic=result,precision=metrics)
                if fp32:
                    for metric in metrics.values():
                        assert metric['nrmse']<=1e-4 and metric['max_abs']<=0.002, metric
                elif count == 16:
                    original = torch.load(args.root/'save/pressure.pt',weights_only=True)
                    for k in values:
                        torch.testing.assert_close(values[k],original[k],atol=0,rtol=0)
                    report[name]['save_load_bitwise'] = True
            stats=engine._diagnostic('stats')
            report[name]['stats']=stats
            if not fp32:
                assert all(r['capture_calls']==0 and r['cuda_capture_calls']==0 for r in stats)
            report[name]['diagnostic_completed'] = True
        finally:
            if engine is not None:
                engine.close()
                report[name]['profile']=engine.profile_report()
            write(args.output/'summary.json',report)


if __name__=='__main__':
    main()
