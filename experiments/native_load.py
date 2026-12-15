"""A-D on one archived TP4 engine. Run on h20 with the assigned NUMA cpuset."""
import os
from pathlib import Path
import signal
import subprocess
import sys

from experiments import startup_fairness as bench
from experiments.startup_fairness import ROOT, RUNS, read, write

OUT = RUNS / 'native-load-20261215'
ARCHIVE = RUNS / 'weight-transfer-20261215/archive'
LIB = OUT / 'libember_transfer.so'
MODES = dict(A='model', B='host', C='layout', D='root')
DEVICES = [4, 5, 6, 7]
BASE = bench.prepare


def prepare(folder, arm, lease):
    cmd, env, _, files, ref, spec = BASE(folder, arm, lease)
    cfg = read(folder/'config.json')
    receipt = read(folder/'command.json')
    flags = receipt['env']
    files.remove(Path(flags['EMBER_WEIGHT_TRANSFER_LIBRARY']))
    cfg['archive'] = str(ARCHIVE)
    assert cfg['load_device_memory_budget_mib'] == 32008
    flags.update(EMBER_WEIGHT_TRANSFER_LIBRARY=str(LIB), EMBER_WEIGHT_TRANSFER_PLAN='1',
                 EMBER_EARLY_WEIGHT_GC='1', EMBER_WEIGHT_RESTORE=MODES[folder.name[0]])
    if 'probe' in folder.name:
        cmd = [cmd[0], '-B', '-m', 'experiments.native_load', '--check', str(folder)]
        receipt['argv'] = cmd
    env.update(flags)
    write(folder/'config.json', cfg)
    write(folder/'command.json', receipt)
    files.extend([Path(__file__).resolve(), LIB, ROOT/'runtime/weight_transfer/transfer.cpp'])
    return cmd, env, ARCHIVE, files, ref, spec


def check(folder):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    engine = DistributedEngine(ParallelConfig(**read(folder/'config.json')))
    try:
        engine.tokenizer.eos_token_id = None
        assert not engine.stop_tokens.resolve(None)
        graphs = engine.validate_graphs()
        assert len(graphs) == 4 and all(len(row['graphs']) == 10 for row in graphs)
        prompts = read(folder/'prompts.json')[:5]
        replies = engine.generate_many(prompts[:1], 32) + engine.generate_many(prompts[1:], 32)
        write(folder/'probe.json', dict(graphs=graphs, replies=replies))
    finally:
        engine.close()
        write(folder/'engine.json', engine.profile_report()['execution'])


def probe(folder, lease):
    from experiments.external_startup import kv, init
    folder.mkdir()
    cmd, env, archive, files, ref, _ = prepare(folder, 'E', lease)
    def identity():
        stamp = kv.identity(Path(read(folder/'config.json')['model']))
        stamp['sha256'].update({str(f): kv.digest(f) for f in files})
        stamp['archive'] = init.inventory(archive)
        return stamp
    before = identity()
    write(folder/'before.json', before)
    (folder/'changes.patch').write_text(kv.git('diff', '--binary', 'HEAD'))
    write(folder/'allocation.json', kv.verify_lease(lease, DEVICES))
    assert not kv.gpu_processes(DEVICES)
    proc = None
    try:
        with (folder/'server.log').open('w') as log:
            proc = subprocess.Popen(cmd, env=env, start_new_session=True, stdout=log, stderr=log)
            if proc.wait(timeout=180):
                raise RuntimeError((folder/'server.log').read_text(errors='replace')[-2300:])
    finally:
        if proc is not None and proc.poll() is None:
            kv.stop_server(proc, DEVICES)
        remaining = kv.gpu_processes(DEVICES)
        write(folder/'cleanup.json', dict(remaining=remaining))
        after = identity()
        write(folder/'after.json', after)
        assert not remaining and before == after
    for result, truth in zip(read(folder/'probe.json')['replies'], ref[:5], strict=True):
        assert result['token_ids'] == truth['token_ids']
        assert bench.digest(result['text']) == truth['text_sha256']
    print('Graph checks passed, 5/5 replies correct')


def validate(folder):
    e = read(folder/'engine.json')
    assert len(e['rank_startup']) == len(e['rank_final']) == 4
    for r, f in zip(e['rank_startup'], e['rank_final'], strict=True):
        g, s = r['graph_materialize'], r['stages']
        w = s['weight_pipeline']
        assert s['weight_restore']['mode'] == MODES[folder.name[0]]
        assert w['transfer_plan'] and w['bytes'] == 16382076928 and w['chunks'] == 245
        assert not w['host_staging_live_bytes'] and w['host_staging_bytes'] == 128 << 20
        assert g['execution_binding_source'] == 'archive' and not g['warmup_forward_calls']
        assert len(g['bucket_restored_seconds']) == 10 and f['prefill_graphs']['graphs'] == 22
        assert not r['cuda_capture_calls'] and not f['cuda_capture_calls']
        assert not f['eager_batch_sizes'] and not e['kv_preemptions']
        assert (s['weight_root_monotonic'] <= w['read_dispatch_monotonic'] <= w['first_h2d_monotonic']
                <= w['dma_done_monotonic'] <= w['data_ready_monotonic'] <= g['transfer_join_monotonic'])
        print('rank', r['rank'], 'view end minus first H2D ms',
              round(1000*(s['weight_views_end_monotonic']-w['first_h2d_monotonic']), 3),
              'cursors', s['weight_cursors'], flush=True)
    if 'probe' not in folder.name:
        s = read(folder/'summary.json')
        assert not s['mismatches'] and not s['text_misses'] and s['groups'] == 449
        assert s['inflight'] > 63.9 and s['steady_tokens'] == 65536 and s['steps'] == 1024


def run(lease, name):
    from experiments.external_startup import kv
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '4,5,6,7'
    assert sorted(os.sched_getaffinity(0)) == list(range(90, 180))
    assert Path.cwd() == ROOT and name[0] in MODES and Path(name).name == name
    state = kv.verify_lease(lease, DEVICES)
    assert not any(state['monitor']['processes'][str(d)] for d in DEVICES)
    kv.GPUS = DEVICES
    bench.OUT, bench.prepare = OUT, prepare
    if 'probe' in name:
        probe(OUT/name, lease)
    else:
        bench.run(name, 'E', lease)
    validate(OUT/name)


if __name__ == '__main__':
    if sys.argv[1] == '--check':
        check(Path(sys.argv[2]))
    else:
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        run(*sys.argv[1:])
