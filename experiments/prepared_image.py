"""One cumulative SAVE, then a generic warm LOAD versus a prepared, weightless image."""
import asyncio
from contextlib import ExitStack
import ctypes
import os
from pathlib import Path
import signal
import sys
import time

from experiments import native_load as base, resident_runtime as resident, startup_fairness as bench
from experiments.startup_fairness import ROOT, RUNS, clock, read, write

GPUS = resident.GPUS
OUT = RUNS / ('prepared-image-20261215/tp' + str(len(GPUS)) + '-operators')
ARCHIVE = OUT/'archive'
PROFILE = bench.TP2 if len(GPUS) == 2 else bench.TP4


def prepare(folder, arm, lease):
    from experiments.external_startup import kv
    cmd, env, _, files, ref, spec = base.BASE(folder, 'E2' if len(GPUS)==2 else 'E', lease)
    kv.GPUS = GPUS
    cfg = read(folder/'config.json')
    assert cfg['world_size'] == len(GPUS)
    cfg['archive'] = str(ARCHIVE)
    receipt = read(folder/'command.json')
    flags = receipt['env']
    files.remove(Path(flags['EMBER_WEIGHT_TRANSFER_LIBRARY']))
    ids = ','.join(map(str, GPUS))
    flags.update(CUDA_VISIBLE_DEVICES=ids, EMBER_EXPERIMENT_GPUS=ids,
                 EMBER_WEIGHT_TRANSFER_LIBRARY=str(base.LIB), EMBER_WEIGHT_TRANSFER_PLAN='1',
                 EMBER_EARLY_WEIGHT_GC='1', EMBER_WEIGHT_RESTORE='root', EMBER_WEIGHT_INDEX='1',
                 EMBER_EXECUTION_IMAGE='1', EMBER_IMAGE_STARTUP='full' if cfg['pack_tp_buffers'] else 'operators',
                 EMBER_SAVED_PREFILL_PLANS='1',
                 EMBER_RESIDENT_WEIGHTS='1', EMBER_RESIDENT_SCRATCH='1', EMBER_DECODE_LIVE_KV='1')
    if arm == 'save-base':
        cfg['mode'] = 'save'
        cfg.pop('load_device_memory_budget_mib', None)
        cmd = [cmd[0], '-B', '-m', 'experiments.runtime_startup_pipeline_gpu', '--child',
               str(folder/'config.json'), str(folder)]
    else:
        if 'probe' in folder.name:
            flags['EMBER_PREFILL_KV_CHECK'] = str(folder)
        cmd = [cmd[0], '-B', '-m', 'experiments.prepared_image', '--child', str(folder)]
    receipt['argv'] = cmd
    write(folder/'config.json', cfg)
    write(folder/'command.json', receipt)
    files.extend([Path(__file__).resolve(), Path(resident.__file__), base.LIB,
                  ROOT/'runtime/weight_transfer/transfer.cpp', ROOT/'experiments/startup_prime.py'])
    env.update(flags)
    return cmd, env, ARCHIVE, files, ref, spec


def watch_shards(stack, directory):
    # Probe only. Arm after the parent has warmed the page cache. Verify OPEN
    # events also fire during activation, so zero during prepare is meaningful.
    lib = ctypes.CDLL(None, use_errno=True)
    fd = lib.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    assert fd >= 0
    stack.callback(os.close, fd)
    files = sorted(Path(directory).glob('*.safetensors'))
    assert files
    for p in files:
        assert lib.inotify_add_watch(fd, os.fsencode(p), 0x20) >= 0

    def opened():
        import struct
        try:
            data = os.read(fd, 1 << 20)
        except BlockingIOError:
            return 0
        ids = set()
        for wd, mask, _, size in struct.iter_unpack('iIII', data):
            assert size == 0 and mask & 0x20
            ids.add(wd)
        return len(ids)
    return opened


def verify_prepared(ranks):
    for r in ranks:
        meta = r['preparation']
        assert meta['weight_pipeline'] is None and meta['graph_materialize']['weights_deferred']
        assert not meta['capture_calls'] and not meta['prefill_calls']
        assert not r['weight']['generation'] and not r['weight']['resident_bytes'] and not r['kv_bytes']
        assert r['scratch']['virtual_bytes'] and not r['scratch']['resident_bytes']
        assert len(r['graphs']) and len(r['prefill'])


def check_generation(prepared, report, parked, generation):
    for start, finish, old, idle in zip(report['rank_startup'], report['rank_final'],
                                         prepared, parked, strict=True):
        live = start['resident']
        assert live['weight']['generation'] == generation
        for key in ('graphs', 'prefill', 'pid'):
            assert old[key] == live[key] == idle[key]
        for key in ('weight', 'scratch'):
            assert old[key]['address'] == live[key]['address'] == idle[key]['address']
            assert live[key]['resident_bytes'] == old[key]['virtual_bytes'] > 0
            assert not idle[key]['resident_bytes']
        assert live['kv_bytes'] > 0 and not idle['kv_bytes']
        assert not start['cuda_capture_calls'] and not finish['cuda_capture_calls']
        assert not finish['eager_batch_sizes']
        w = start['stages']['weight_pipeline']
        assert 0 < w['bytes'] <= live['weight']['resident_bytes'] and w['transfer_plan']
        assert not w['host_staging_live_bytes'] and w['chunks']


async def child(folder):
    from ember.distributed.config import ParallelConfig
    cfg = ParallelConfig(**read(folder/'config.json'))
    probe = 'probe' in folder.name
    with ExitStack() as stack:
        runtime = resident.runtime_for(folder)
        stack.callback(runtime.close)
        if 'warm' not in folder.name:
            opened = watch_shards(stack, cfg.model) if probe else None
            begin = clock()
            ranks = runtime.prepare_image(cfg)
            end = clock()
            count = opened() if probe else None
            time.sleep(.25)
            write(folder/'prepared.json', dict(start=begin, end=end, idle_end=clock(),
                                                shard_opens=count, ranks=ranks))
            verify_prepared(ranks)
            if probe:
                assert count == 0 and runtime.prepare_image(cfg) == ranks
        if not probe:
            await bench.child(folder, runtime=runtime)
            time.sleep(.25)
            write(folder/'idle.json', dict(end=clock()))
            return
        prompts = read(folder/'prompts.json')[:5]
        for i in (1, 2):
            engine = runtime.load(cfg)
            count = opened()
            assert count > 0
            engine.tokenizer.eos_token_id = None
            assert not engine.stop_tokens.resolve(None)
            graphs = engine.validate_graphs()
            replies = engine.generate_many(prompts[:1], 32) + engine.generate_many(prompts[1:], 32)
            parked = runtime.unload()
            e = engine.profile_report()['execution']
            kv = [read(folder/f'probe-{r}.json') for r in range(cfg.world_size)]
            check_generation(ranks, e, parked, i)
            assert all(len(k) == len(r['prefill']) and all(x['equal'] for x in k)
                       for k, r in zip(kv, ranks, strict=True))
            report = dict(graphs=graphs, replies=replies, kv=kv, parked=parked, shard_opens=count)
            write(folder/f'checks{i}.json', report)
            write(folder/f'engine{i}.json', e)
            if i == 1:
                write(folder/'probe.json', report)
            else:
                first = read(folder/'probe.json')
                assert first['graphs'] == graphs
                assert all(a['text']==b['text'] and a['token_ids']==b['token_ids']
                           for a,b in zip(first['replies'], replies, strict=True))


def run(lease, name):
    from experiments.external_startup import kv
    assert Path.cwd() == ROOT and Path(name).name == name and len(GPUS) in (2,4)
    cpu = 90 if min(GPUS) >= 4 else 0
    assert set(os.sched_getaffinity(0)) == set(range(cpu, cpu+90))
    OUT.mkdir(parents=True, exist_ok=True)
    base.OUT = bench.OUT = OUT
    base.DEVICES = kv.GPUS = GPUS
    base.prepare = bench.prepare = prepare
    with ExitStack() as stack:
        resident.hot_shards(stack)
        if 'probe' in name:
            base.probe(OUT/name, lease)
            assert read(OUT/name/'probe.json')['graphs'] == read(OUT/'SAVE/summary.json')['graph_checks']
        else:
            arm = 'save-base' if name=='SAVE' else ('E2' if len(GPUS)==2 else 'E')
            bench.run(name, arm, lease, cache_probe=resident.measured_cache)


if __name__ == '__main__':
    if sys.argv[1] == '--child':
        asyncio.run(child(Path(sys.argv[2])))
    else:
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        run(*sys.argv[1:])
