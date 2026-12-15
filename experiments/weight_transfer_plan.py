"""Matched warm LOAD comparison of the archived transfer schedule and v1 index."""
import os
import signal
import sys
from pathlib import Path

from experiments import startup_fairness as bench
from experiments.external_startup import kv

OUT = bench.RUNS / 'weight-transfer-20261215'
LIB = OUT / 'libember_transfer.so'


def run(lease, name):
    devices = list(map(int, os.environ['CUDA_VISIBLE_DEVICES'].split(',')))
    assert devices in ([0, 1, 2, 3], [4, 5, 6, 7])
    first = 90 if devices[0] else 0
    assert sorted(os.sched_getaffinity(0)) == list(range(first, first + 90))
    arm = name.split('_')[0]
    assert arm in ('save', 'index', 'plan')
    bench.OUT = OUT
    base = bench.prepare

    def prepare(folder, _, lease):
        cmd, env, _, files, ref, spec = base(folder, 'E', lease)
        kv.GPUS = devices
        receipt = bench.read(folder/'command.json')
        flags = receipt['env']
        files.remove(Path(flags['EMBER_WEIGHT_TRANSFER_LIBRARY']))
        cfg = bench.read(folder/'config.json')
        archive = OUT/'archive'
        if arm == 'save':
            source = bench.TP4.parent/'save'
            cfg = bench.read(source/'config.json')
            flags.update(bench.read(source/'command.json')['env'])
            flags['EMBER_EXPERIMENT_GPUS'] = os.environ['CUDA_VISIBLE_DEVICES']
            cmd = [cmd[0], '-B', '-m', 'experiments.runtime_startup_pipeline_gpu', '--child',
                   str(folder/'config.json'), str(folder)]
            receipt['argv'] = cmd
        elif arm == 'index':
            flags['EMBER_WEIGHT_TRANSFER_PLAN'] = '0'
        flags.update(EMBER_WEIGHT_TRANSFER_LIBRARY=str(LIB),
                     CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'])
        env.update(flags)
        cfg['archive'] = str(archive)
        bench.write(folder/'config.json', cfg)
        bench.write(folder/'command.json', receipt)
        files.extend([Path(__file__).resolve(), LIB, bench.ROOT/'runtime/weight_transfer/transfer.cpp',
                      bench.ROOT/'ember/weights/weight_transfer.py'])
        return cmd, env, archive, files, ref, spec

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    bench.prepare = prepare
    bench.run(name, 'save-base' if arm == 'save' else 'E', lease)
    if arm == 'save':
        assert all(r['stages']['weight_index']['transfer']['chunks'] > 0
                   for r in bench.read(OUT/'archive/complete.json')['ranks'])
        return
    s = bench.read(OUT/name/'summary.json')
    assert s['groups'] == 449 and not s['preemptions'] and s['steps'] == 1024
    assert not s['mismatches'] and not s['text_misses']
    e = bench.read(OUT/name/'engine.json')
    for r in e['rank_startup']:
        g = r['graph_materialize']
        assert g['execution_binding_source'] == 'archive'
        assert len(g['bucket_restored_seconds']) == 10 and g['warmup_forward_calls'] == 0
        assert r['stages']['weight_pipeline']['transfer_plan'] == (arm == 'plan')
    assert all(not r['eager_batch_sizes'] and r['prefill_graphs']['graphs'] == 22 for r in e['rank_final'])


if __name__ == '__main__':
    run(*sys.argv[1:])
