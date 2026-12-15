"""Paired cold, warm and parked Qwen3-32B TP4 LOADs from one VMM SAVE."""
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import sys

from experiments import native_load as base, resident_runtime as resident, startup_fairness as bench
from experiments.startup_fairness import ROOT, RUNS, read, write

OUT = RUNS/'native-bootstrap-20261215'
SAVE = RUNS/'resident-20261215'
GPUS = resident.GPUS


def prepare(folder, arm, lease):
    cmd, env, archive, files, refs, spec = resident.prepare(folder, arm, lease)
    record = read(folder/'command.json')
    flags = record['env']
    flags.update(EMBER_NATIVE_LOAD='1' if folder.name.startswith('N') else '0',
                 EMBER_MODEL_STAGE_PROFILE='1')
    if 'cold_probe' in folder.name:
        cmd = [cmd[0], '-B', '-m', 'experiments.native_load', '--check', str(folder)]
        record['argv'] = cmd
    write(folder/'command.json', record)
    files.extend([Path(__file__).resolve(), ROOT/'runtime/weight_transfer/bootstrap.inc'])
    env.update(flags)
    return cmd, env, archive, files, refs, spec


def validate(folder, name, probe):
    e = read(folder/'engine.json')
    native = name.startswith('N')
    warm = 'resident' in e['startup_stages']
    for rank in e['rank_startup']:
        s = rank['stages']
        w = s['weight_pipeline']
        assert bool(w.get('native_bootstrap')) == native
        assert w['transfer_plan'] and w['bytes'] == 16382076928 and w['chunks'] == 245
        assert not w['host_staging_live_bytes'] and not rank['cuda_capture_calls']
        if native:
            assert w['reader_threads'] == 8 and w['before_torch'] == (not warm)
            assert w['mapped_monotonic'] <= w['first_h2d_monotonic'] <= w['dma_done_monotonic']
            assert w['data_ready_monotonic'] <= s['graphs_ready_monotonic']
        if probe:
            kv = read(folder/('probe-%d.json' % rank['rank']))
            assert len(kv) == 22 and all(i['equal'] for i in kv)
    if probe:
        assert read(folder/'probe.json')['graphs'] == read(SAVE/'S3/summary.json')['graph_checks']
    print(name, 'native' if native else 'control', 'bind ms, GC ms, transfer ms',
          [[round(1000*v,2) for v in (x['graph_materialize']['execution_bind'],
                                      x['graph_materialize']['bind_gc_seconds'],
                                      x['stages']['weight_pipeline']['total_seconds'])]
           for x in e['rank_startup']], flush=True)


def run(lease, name):
    from experiments.external_startup import kv
    assert Path.cwd() == ROOT and Path(name).name == name and name[0] in 'IN'
    assert GPUS in ([0,1,2,3], [4,5,6,7])
    lo = 90 if GPUS[0] else 0
    assert set(os.sched_getaffinity(0)) == set(range(lo,lo+90))
    base.OUT = bench.OUT = OUT
    base.ARCHIVE = SAVE/'archive'
    base.LIB = OUT/'libember_transfer-v2.so'
    base.DEVICES = kv.GPUS = GPUS
    base.MODES.update(I='root', N='root')
    base.prepare = bench.prepare = prepare
    with ExitStack() as stack:
        resident.hot_shards(stack)
        if 'probe' in name:
            base.probe(OUT/name, lease)
        else:
            bench.run(name, 'E', lease, cache_probe=resident.measured_cache)
    validate(OUT/name, name, 'probe' in name)


if __name__ == '__main__':
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    run(*sys.argv[1:])
