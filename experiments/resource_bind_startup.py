"""Run matched TP4 startup controls from the canonical h20 checkout."""
import os
import signal
import sys
from pathlib import Path
from experiments import startup_fairness as bench
from experiments.external_startup import kv

OUT = bench.RUNS / 'resource-bind-20261214'


def run(claim, name):
    devices = list(map(int, os.environ['CUDA_VISIBLE_DEVICES'].split(',')))
    assert devices in ([0,1,2,3],[4,5,6,7])
    first = 90 if devices[0] else 0
    assert sorted(os.sched_getaffinity(0)) == list(range(first,first+90))
    bench.OUT = OUT
    OUT.mkdir(exist_ok=True)
    base = bench.prepare

    def prepare(folder, arm, lease):
        cmd, env, archive, files, ref, spec = base(folder, 'E', lease)
        kv.GPUS = devices
        receipt = bench.read(folder/'command.json')
        flags = receipt['env']
        flags['CUDA_VISIBLE_DEVICES'] = os.environ['CUDA_VISIBLE_DEVICES']
        if name.startswith('generic'):
            flags['EMBER_LOAD_BINDINGS'] = '0'
        assert kv.digest(archive/'complete.json').startswith('eb71a008f4e4')
        if name in ('save','roundtrip'):
            archive = OUT/'archive'
            cfg = bench.read(folder/'config.json')
            cfg['archive'] = str(archive)
            if name=='save':
                cfg = bench.read(bench.TP4.parent/'save/config.json')
                cfg['archive'] = str(archive)
                flags.update(bench.read(bench.TP4.parent/'save/command.json')['env'])
                flags.update(CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],
                             EMBER_EXPERIMENT_GPUS=os.environ['CUDA_VISIBLE_DEVICES'])
                cmd = [cmd[0],'-B','-m','experiments.runtime_startup_pipeline_gpu','--child',
                       str(folder/'config.json'),str(folder)]
                receipt['argv'] = cmd
            bench.write(folder/'config.json',cfg)
        env.update(flags)
        bench.write(folder/'command.json',receipt)
        files.append(Path(__file__).resolve())
        return cmd,env,archive,files,ref,spec

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM,stop)
    bench.prepare = prepare
    bench.run(name,'save-base' if name=='save' else 'E',claim)
    if name=='save':
        return
    s = bench.read(OUT/name/'summary.json')
    assert s['groups']==449 and not s['preemptions'] and s['steps']==1024
    assert not s['mismatches'] and not s['text_misses']
    e = bench.read(OUT/name/'engine.json')
    for rank in e['rank_startup']:
        g = rank['graph_materialize']
        assert len(g['bucket_restored_seconds'])==10 and g['warmup_forward_calls']==0
        if not name.startswith('base'):
            assert g['execution_binding_source'] == ('compiled' if name.startswith('generic') else 'archive')
    assert all(not r['eager_batch_sizes'] and r['prefill_graphs']['graphs']==22 for r in e['rank_final'])


if __name__=='__main__':
    run(*sys.argv[1:])
