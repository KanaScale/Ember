"""One Qwen3 TP4 archive. Cold process versus warm workers and a second activation."""
import asyncio
import os
from pathlib import Path
import signal
import sys
import time

from experiments import execution_image as image
from experiments import native_load as base
from experiments import startup_fairness as bench
from experiments.startup_fairness import ROOT, RUNS, read, write, clock, digest

OUT = RUNS/'resident-20261215'
GPUS = [int(x) for x in os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3').split(',')]


def prepare(folder, arm, lease):
    from experiments.external_startup import kv
    cmd, env, archive, files, ref, spec = image.prepare(folder, arm, lease)
    kv.GPUS = GPUS
    receipt = read(folder/'command.json')
    flags = receipt['env']
    ids = ','.join(map(str, GPUS))
    flags.update(EMBER_IMAGE_STARTUP='full', EMBER_RESIDENT_WEIGHTS='1',
                 CUDA_VISIBLE_DEVICES=ids, EMBER_EXPERIMENT_GPUS=ids)
    if 'probe' in folder.name or 'cycle' in folder.name:
        cmd = [cmd[0], '-B', '-m', 'experiments.resident_runtime',
               '--probe' if 'probe' in folder.name else '--cycle', str(folder)]
        receipt['argv'] = cmd
    env.update(flags)
    write(folder/'command.json', receipt)
    files.append(Path(__file__).resolve())
    return cmd, env, archive, files, ref, spec


def runtime_for(folder):
    from ember.distributed.resident import ResidentRuntime
    runtime = ResidentRuntime(log_dir=folder)
    start = clock()
    ranks = runtime.prepare()
    end = clock()
    time.sleep(.25)  # allow several idle NVML samples, outside activation timing
    write(folder/'warm.json', dict(start=start, end=end, idle_end=clock(), ranks=ranks))
    return runtime


def probe(folder):
    from ember.distributed.config import ParallelConfig
    cfg = ParallelConfig(**read(folder/'config.json'))
    prompts = read(folder/'prompts.json')[:5]
    runtime = runtime_for(folder)
    try:
        for i in (1,2):
            engine = runtime.load(cfg)
            engine.tokenizer.eos_token_id = None
            assert not engine.stop_tokens.resolve(None)
            graphs = engine.validate_graphs()
            replies = engine.generate_many(prompts[:1], 32) + engine.generate_many(prompts[1:], 32)
            parked = runtime.unload()
            kv = [read(folder/f'probe-{rank}.json') for rank in range(4)]
            assert all(len(checks)==22 and all(c['equal'] for c in checks) for checks in kv)
            report = dict(graphs=graphs, replies=replies, kv=kv, parked=parked)
            write(folder/f'checks{i}.json', report)
            write(folder/f'engine{i}.json', engine.profile_report()['execution'])
            if i == 1:
                write(folder/'probe.json', report)
                write(folder/'engine.json', engine.profile_report()['execution'])
            else:
                first = read(folder/'probe.json')
                assert first['graphs'] == graphs
                assert [x['token_ids'] for x in first['replies']] == [x['token_ids'] for x in replies]
                assert [x['text'] for x in first['replies']] == [x['text'] for x in replies]
        check_cycle(folder, probe=True)
    finally:
        runtime.close()


async def cycle(folder):
    runtime = runtime_for(folder)
    try:
        for target in (folder, folder/'resume'):
            if target != folder:
                target.mkdir()
                for f in ('spec.json','config.json','prompts.json'):
                    write(target/f, read(folder/f))
            await bench.child(target, runtime=runtime)
            time.sleep(.25)
            write(target/'idle.json', dict(end=clock()))
        check_cycle(folder)
    finally:
        runtime.close()


def check_cycle(folder, probe=False):
    warm = read(folder/'warm.json')['ranks']
    if probe:
        reports = [read(folder/f'engine{i}.json') for i in (1,2)]
        parks = [read(folder/f'checks{i}.json')['parked'] for i in (1,2)]
    else:
        reports = [read(d/'engine.json') for d in (folder, folder/'resume')]
        parks = [read(d/'park.json')['ranks'] for d in (folder, folder/'resume')]
    assert len(warm) == len(parks[0]) == len(parks[1]) == 4
    for gen, (e, parked) in enumerate(zip(reports, parks, strict=True), 1):
        assert e['startup_stages']['resident'] == ('warm' if gen==1 else 'resume')
        for x, r, f, idle in zip(warm, e['rank_startup'], e['rank_final'], parked, strict=True):
            a = r['resident']
            assert x['pid'] == a['pid'] == idle['pid']
            assert a['weight']['generation'] == idle['weight']['generation'] == gen
            assert a['weight']['resident_bytes'] >= 16382076928 and a['kv_bytes'] > 0
            assert idle['weight']['resident_bytes'] == idle['kv_bytes'] == 0
            assert len(a['graphs']) == 10 and len(a['prefill']) == 22
            assert not r['cuda_capture_calls'] and not f['cuda_capture_calls']
            if gen == 2:
                prev = parks[0][r['rank']]
                assert prev['weight']['address'] == a['weight']['address']
                assert prev['graphs'] == a['graphs'] and prev['prefill'] == a['prefill']
                assert r['graph_materialize']['execution_binding_source'] == 'resident'
            w = r['stages']['weight_pipeline']
            assert w['transfer_plan'] and w['bytes']==16382076928 and w['chunks']==245
            assert not w['host_staging_live_bytes']
    print('same PIDs, 32 graphs/rank, two weight generations, empty KV and weights at park',flush=True)


def measured_cache(model):
    from experiments.external_startup import init
    state = init.resident(dict(model=model))
    if state['resident'] < state['size'] * .999:
        raise RuntimeError(f'insufficient cached checkpoint pages: {state}')
    return state


def hot_shards(stack):
    """Keep the page-cache working set referenced across both activations."""
    import mmap
    from experiments.external_startup import MODEL, init
    for path in sorted(MODEL.glob('*.safetensors')):
        with path.open('rb') as f:
            view = stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
            view[::mmap.PAGESIZE]
    print('checkpoint cache', init.resident(dict(model=MODEL)), flush=True)


def run(lease, name):
    from experiments.external_startup import kv
    assert Path.cwd()==ROOT and Path(name).name==name
    assert GPUS in ([0,1,2,3], [4,5,6,7])
    assert sorted(os.sched_getaffinity(0)) == list(range(90,180) if GPUS[0] else range(90))
    base.OUT = bench.OUT = OUT
    base.ARCHIVE = OUT/'archive'
    base.DEVICES = kv.GPUS = GPUS
    base.MODES.update(I='root', S='root')
    base.prepare = bench.prepare = prepare
    from contextlib import ExitStack
    with ExitStack() as stack:
        hot_shards(stack)
        if 'probe' in name:
            base.probe(OUT/name, lease)
        else:
            bench.run(name, 'save-base' if name.startswith('S') else 'E', lease, cache_probe=measured_cache)


if __name__ == '__main__':
    if sys.argv[1] == '--probe':
        probe(Path(sys.argv[2]))
    elif sys.argv[1] == '--cycle':
        asyncio.run(cycle(Path(sys.argv[2])))
    else:
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        run(*sys.argv[1:])
