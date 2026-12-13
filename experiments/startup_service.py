"""Replay P0-3 on h20. F Ember, C SGLang + Foundry, A SGLang, V vLLM.
H delays Ember admission to C's observed Ready. K withholds 800 MiB of physical KV.
Run with PYTHONPATH=$PWD and a scheduler allocation for the selected GPUs.
"""
import argparse
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

import aiohttp
from tokenizers import Tokenizer

from experiments import arrival_rate, external_startup as bench, service_curve
from experiments.external_startup import kv, init, read, write, clock, MemorySampler

PROFILE = kv.RUNS/'capabilities-20261213/tp-verified'
HISTORY = kv.RUNS/'comparison-v2-20261208'
REFERENCE = HISTORY/'runs/p2-high-ember/summary.json'
SOURCES = [HISTORY/'arrival-high.json', HISTORY/'fixture.json', REFERENCE,
           bench.MODEL/'tokenizer.json', bench.BASE/'shards.sha256']
SECOND = service_curve.SECOND


def prompts():
    tok = Tokenizer.from_file(str(bench.MODEL/'tokenizer.json'))
    workload = read(HISTORY/'arrival-high.json')
    pool = read(HISTORY/'fixture.json')['arrival_prompts']
    reference = read(REFERENCE)['measurement']['requests']
    assert len(reference) == len(workload['events']) == 444 and workload['duration_seconds'] == 150
    rows = []
    for i, (event, ref) in enumerate(zip(workload['events'], reference)):
        p = pool[event['prompt_index']]
        ids, output = p['input_ids'], ref['tokens']
        assert ref['request_id'] == f'p2-high-ember-{i:04d}' and event['prompt_index'] == i
        assert tok.encode(p['text']).ids == ids and len(ids) == ref['input_tokens']
        assert ref['done'] and not ref['error'] and len(output) == 128
        assert tok.encode(tok.decode(output)).ids == output
        rows.append(dict(id=i, arrival=event['offset_ns'], input=len(ids), text=p['text'],
                         expected=tok.decode(output), ids=output))
    assert len({r['text'] for r in rows}) == len(rows)
    assert [r['arrival'] for r in rows] == sorted(r['arrival'] for r in rows)
    return rows


async def replay(url, trace, start, gate, *, ember=False):
    # One upstream FIFO with 64 outstanding HTTP calls. Arrival times are
    # absolute; capacity or readiness delays dispatch, never the next arrival.
    slots = asyncio.Semaphore(64)
    pending = []

    async def request(r):
        result = {k: r[k] for k in ('id', 'arrival', 'input')}
        result['sent'] = clock()-start
        try:
            x = await bench.stream(client, url, r['text'], 128, prompt_tokens=r['input'],
                                   arrival_ns=start+r['arrival'] if ember else None)
            if [n for t, n in x['counts']] != list(range(1, 129)):
                raise ValueError('Incomplete token timing')
            result.update(sent=x['sent']-start, first=x['first']-start, done=x['done']-start,
                          tokens_ns=[t-start for t, n in x['counts']], match=x['text']==r['expected'],
                          text_sha256=sha256(x['text'].encode()).hexdigest())
        except (aiohttp.ClientError, TimeoutError, RuntimeError, ValueError, AssertionError) as exc:
            result.update(error=str(exc)[:256] or type(exc).__name__, done=clock()-start)
        finally:
            slots.release()
        return result

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as client:
        for row in trace:
            target = start+max(gate, row['arrival'])
            while clock() < target:
                await asyncio.sleep((target-clock())/SECOND)
            await slots.acquire()
            pending.append(asyncio.create_task(request(row)))
        return await asyncio.gather(*pending)


def configure(tag, path, port, claim, streaming_prefill_tokens=None, streaming_ttft_ms=None, recover_backlog=False):
    args = argparse.Namespace(arm='F' if tag in 'FHK' else tag, claim=claim, save=False,
                              streaming_prefill_tokens=streaming_prefill_tokens,
                              streaming_ttft_ms=streaming_ttft_ms, recover_backlog=recover_backlog,
                              archive='c2', fraction=0.315, tokens=196608 if tag=='A' else 163840,
                              ember_profile=PROFILE, load_budget_mib=31208 if tag=='K' else None)
    cmd, env, arch, ext = bench.setup(args, path, port)
    if args.arm == 'F':
        assert cmd[0] == read(PROFILE/'command.json')['argv'][0] and '--record-tokens' in cmd
        command = read(path/'command.json')
        expected = dict(read(PROFILE/'command.json')['env'], CUDA_VISIBLE_DEVICES=env['CUDA_VISIBLE_DEVICES'])
        assert command['env'] == expected
        if kv.GPUS[0] == 0:
            # NUMA 0 uses its own warm compiler caches, NUMA 1 the original profile.
            base = kv.RUNS/'distributed-load-20261212-post/cache0'
            caches = dict(TORCH_EXTENSIONS_DIR='.cache/torch_extensions', TRITON_CACHE_DIR='.triton/cache',
                          CUDA_CACHE_PATH='.nv/ComputeCache', TORCHINDUCTOR_CACHE_DIR='inductor')
            isolated = {k:str(base/v) for k,v in caches.items()}
            env.update(isolated)
            command['env'].update(isolated)
            write(path/'command.json',command)
        assert read(path/'config.json')['model'] == str(bench.MODEL)
        ext.append(PROFILE/'evidence/startup.json')
    if tag == 'C':
        ext.append(path/'foundry.toml')
    if tag == 'V':
        vllm = Path(cmd[0]).parents[1]/'lib/python3.12/site-packages/vllm'
        ext.extend([vllm/'entrypoints/openai/api_server.py', vllm/'v1/core/sched/scheduler.py'])
    return args.arm, cmd, env, arch, ext


def audit(path, arm, trace, rows):
    bench.verify_log(arm, False, path)
    if arm != 'F':
        return {}
    startup = read(path/'evidence/startup.json')['execution']
    final = read(path/'evidence/final.json')['execution']
    verified = read(PROFILE/'evidence/startup.json')['execution']
    opts = [r['stages']['optimizations'] for r in startup['rank_startup']]
    from ember.distributed.config import ParallelConfig
    policy = ParallelConfig(**read(path/'config.json')).schedule
    for opt, ref in zip(opts, verified['rank_startup'], strict=True):
        expected = ref['stages']['optimizations']
        extra = {name:opt['schedule'][name] for name in ('streaming_prefill_tokens','streaming_ttft_ms')}
        assert all(feature['enabled']==bool(getattr(policy,name)) for name,feature in extra.items())
        assert opt == dict(expected, schedule=dict(expected['schedule'], **extra))
    ranks = final['rank_final']
    assert len(ranks)==4 and all(not r['cuda_capture_calls'] and r['prefill_graphs']['graphs']==22 for r in ranks)
    actual = read(path/'evidence/tokens.json')
    ids = {r['prompt_sha256']:r['token_ids'] for r in actual}
    mismatches = [r['id'] for r in trace if ids.get(sha256(r['text'].encode()).hexdigest()) != r['ids']]
    for i in mismatches:
        if 'error' not in rows[i]:
            rows[i]['match'] = False
    return dict(optimizations=opts[0], groups=final['memory_budget']['kv_group_limit'],
                reclaimed=final['reclaimed_kv_groups'], preemptions=final['kv_preemptions'],
                captures=[r['cuda_capture_calls'] for r in ranks], id_mismatches=mismatches)


def run(args):
    tag, root = args.arm, args.root
    assert bench.ROOT == Path('/home/kanascale/Ember')
    assert os.environ['CUDA_VISIBLE_DEVICES']==','.join(map(str,kv.GPUS))
    assert os.sched_getaffinity(0)==set(range(90,180) if kv.GPUS[0] else range(90))
    path = root/(args.name or tag)
    path.mkdir(parents=True)
    trace = prompts()
    if args.arrival_seconds:
        trace = arrival_rate.rescale(trace, args.arrival_seconds)
        write(path/'arrival.json',dict(duration_s=args.arrival_seconds, count=len(trace),
                                      base_s=arrival_rate.BASE_SECONDS))
    release = read(root/'C/result.json')['ready_ns'] if tag=='H' else 0
    if args.startup_probe:
        assert tag=='F'
        release = 6*SECOND
        trace = [x for x in trace if x['arrival']<30*SECOND]
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port = s.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    arm, cmd, env, arch, ext = configure(tag,path,port,args.claim,args.streaming_prefill_tokens,
                                         args.streaming_ttft_ms,args.recover_backlog)
    if args.arrival_seconds:
        ext.extend([Path(arrival_rate.__file__),path/'arrival.json'])
    if tag=='H':
        ext.append(root/'C/result.json')

    def identity():
        stamp = kv.identity(bench.MODEL)
        for f in [Path(__file__),Path(bench.__file__),Path(service_curve.__file__),Path(init.__file__),
                  path/'command.json', *SOURCES, *ext]:
            stamp['sha256'][str(f)] = kv.digest(f)
        if arch:
            stamp['archive'] = init.inventory(arch)
        return stamp

    before = identity()
    write(path/'before.json',before)
    (path/'tracked.patch').write_text(kv.git('diff','--binary','HEAD'))
    dep = 'import importlib.metadata as m,json; print(json.dumps({d.name:d.version for d in m.distributions()}))'
    versions = json.loads(subprocess.check_output([cmd[0],'-B','-c',dep],env=env))
    write(path/'versions.json',versions)
    if tag=='A':
        assert versions['sglang']=='1.0.0'
    if tag=='V':
        assert versions['vllm']=='0.35.0'
    cache = init.resident(dict(model=bench.MODEL))
    if not cache['all_resident']:
        cache = bench.cache(False)
    write(path/'cache.json',cache)
    state = kv.verify_lease(args.claim,kv.GPUS)
    write(path/'allocation.json',state)
    assert not kv.gpu_processes(kv.GPUS)
    sampler = MemorySampler(kv.GPUS)
    sampler.start()
    proc = None
    try:
        with (path/'server.log').open('w') as log:
            start = clock()
            proc = subprocess.Popen(cmd, cwd=bench.ROOT, env=env, start_new_session=True, stdout=log, stderr=log)
            while proc.poll() is None and clock()-start < 330*SECOND:
                try:
                    with urlopen(url+'/health',timeout=2) as reply:
                        if reply.status==200:
                            ready = clock()-start
                            break
                except (URLError,TimeoutError,ConnectionError):
                    time.sleep(.005)
            else:
                raise RuntimeError((path/'server.log').read_text(errors='replace')[-1100:])
            if args.startup_probe and ready>release:
                raise RuntimeError('Service missed the controlled admission time')
            gate = max(ready,release)
            print('READY',tag,ready/SECOND,gate/SECOND,flush=True)
            write(path/'clock.json',dict(start=start, ready_ns=ready, gate_ns=gate))
            rows = asyncio.run(replay(url,trace,start,gate,ember=arm=='F'))
            write(path/'events.json',rows)
    finally:
        try:
            sampler.stop(path/'memory.jsonl')
        finally:
            if proc is not None and proc.poll() is None:
                kv.stop_server(proc,kv.GPUS)
        remaining = kv.gpu_processes(kv.GPUS)
        write(path/'cleanup.json',dict(remaining=remaining, errors=sampler.errors))
        after = identity()
        write(path/'after.json',after)
        assert not remaining and not sampler.errors and before==after

    info = audit(path,arm,trace,rows)
    def peak(left,right):
        return max(dev['used_bytes'] for sample in sampler.rows if left <= sample['perf_ns']-start <= right
                   for dev in sample['devices'].values()) / 2**20
    r = dict(tag=tag, ready_ns=ready, gate_ns=gate, startup_mib=peak(0,ready),
             request_mib=peak(rows[0]['sent'],max(r['done'] for r in rows)), **info)
    write(path/'events.json',rows)
    r.update(arrival_rate.summarize(rows,args.arrival_seconds) if args.arrival_seconds
             else service_curve.analyze(rows))
    if args.startup_probe:
        r.pop('late')
        r['checkpoints'] = {t:v for t,v in r['checkpoints'].items() if int(t)<=30}
        r['drain_s'] = max(0,r['last_done']-30)
    write(path/'result.json',r)
    print('DONE',tag,r['total'],r['first_good'],r.get('late',{}).get('basic_rps'),
          r['drain_s'],r['request_mib'],flush=True)
    assert r['request_mib']<=32768 and r['total']['failed']==0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('claim')
    parser.add_argument('arm',choices=list('FCAVHK'))
    parser.add_argument('--root',type=Path,default=kv.RUNS/'p03-20261213')
    parser.add_argument('--name')
    parser.add_argument('--streaming-prefill-tokens', type=int)
    parser.add_argument('--streaming-ttft-ms', type=int)
    parser.add_argument('--recover-backlog', action='store_true')
    parser.add_argument('--gpus',type=int,nargs=4,default=kv.GPUS)
    parser.add_argument('--arrival-seconds',type=int,help='Scale the full arrival trace to this duration')
    parser.add_argument('--startup-probe',action='store_true',
                        help='Use first 30 s of the trace with the same gate at 6 s for all arms')
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGALRM,stop)
    signal.alarm(720)
    args = parser.parse_args()
    if args.gpus not in ([0,1,2,3],[4,5,6,7]) or (args.arm!='F' and args.gpus!=kv.GPUS):
        parser.error('Select a TP4 group. The alternative group is for Ember only.')
    if args.arrival_seconds is not None and (args.arm not in ('F','A','V') or args.startup_probe or args.arrival_seconds<50):
        parser.error('Rate sweeps require the full Ember, SGLang or vLLM trace and the 30–50 s window.')
    kv.GPUS = args.gpus
    run(args)
