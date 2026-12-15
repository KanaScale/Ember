"""Idle LOAD diagnostic for exact and padded TP4 decode graph replays."""
import json
import os
from pathlib import Path
import random
import signal
import sys

BASELINE = 'decode-curve-20261213'
CONTEXTS = (128, 1024, 4096)
TRACE_LENGTHS = (128, 4096)
LIVE_PAIRS = [(39,39),(39,40),(40,40),(36,40),(39,64),(53,64),(64,64)]
TRACE_PAIRS = [(40,41),(39,39),(48,49),(40,40),(36,39),
               (49,49),(39,40),(41,41),(36,40),(48,48)]


def attention_plan(entry):
    # FA2 PrefillPlanInfo::ToVector gives byte offsets into the int workspace.
    import torch
    w = entry.decode_attention
    p = list(w._plan_info)
    assert len(p)==15 and p[13] and p[14]
    buf = w._int_workspace_buffer.view(torch.uint8)
    def ints(offset, n):
        return buf[offset:offset+4*n].view(torch.int32).tolist()
    ptr = ints(p[7],entry.batch+1)
    return dict(layout=p,chunk_tokens=ints(p[9],1)[0],
                splits=[b-a for a,b in zip(ptr,ptr[1:])])


def cases():
    # Keep the order identical on all ranks without correlating batch with time.
    pairs = [(n, n) for n in range(1, 65)]
    pairs += [(20,32), (22,24), (22,32), (36,64), (53,56), (53,64)]
    random.Random(36).shuffle(pairs)
    return pairs


def measure_worker(command, rank, graphs, cache, prefill):
    import torch
    from ember.scheduling.scheduler import ChunkPlan, StepPlan, TokenTask

    tokens = command['tokens']
    length = len(tokens)
    page = cache.geometry.block_size
    assert length % page == 0 and page + 64*length <= cache.geometry.total_slots
    pages = length // page
    tasks = tuple(TokenTask(str(i), tokens[-1], length-1, page+(i+1)*length-1,
                            (), length, True, tuple(range(1+i*pages, 1+(i+1)*pages)))
                  for i in range(64))
    stream = torch.cuda.current_stream()
    trace = command.get('trace',False)
    live_kv = command.get('live_kv',False)
    data = []
    with torch.inference_mode():
        # Compute one real prefix, then give every row independent KV storage.
        cache.zero()
        stream.synchronize()
        chunk = prefill.config.prefill_chunk_size
        slots = tuple(range(page,page+length-1))
        for begin in range(0,length-1,chunk):
            end = min(length-1,begin+chunk)
            part = ChunkPlan('curve',begin,tuple(tokens[begin:end]),slots[begin:end],slots[:begin],True)
            prefill(part,tasks[0].context_blocks[:(end+page-1)//page])
            prefill.stream.synchronize()
        for plane in (cache.key,cache.value):
            src = plane[:,page:page+length]
            for i in range(1,64):
                plane[:,page+i*length:page+(i+1)*length].copy_(src)
        # Reference outside the timing window, with the same real KV prefix.
        entry = graphs.entries[1]
        graphs._fill(entry, StepPlan(tasks[:1]))
        expected = graphs._forward(entry).item()
        # Replaying the same position overwrites only that position, never the prefix.
        events = [torch.cuda.Event(enable_timing=True) for _ in range(9)]
        for event in events:
            event.record(stream)
        if trace:
            import torch.distributed as dist
            if rank==0 and length==TRACE_LENGTHS[0]:
                torch.cuda.cudart().cudaProfilerStart()
            dist.barrier()
        for live, bucket in command['curve']:
            entry = graphs.entries[bucket]
            graphs._fill(entry, StepPlan(tasks[:live]))
            for _ in range(2):
                entry.graph.replay()
            if trace or live_kv:
                stream.synchronize()
                plan = attention_plan(entry)
            if trace:
                torch.cuda.nvtx.range_push(f'curve/{rank}/{length}/{live}/{bucket}')
            events[0].record(stream)
            for event in events[1:]:
                entry.graph.replay()
                event.record(stream)
            events[-1].synchronize()
            if trace:
                torch.cuda.nvtx.range_pop()
            output = entry.output[:live].tolist()
            data.append(dict(live=live, bucket=bucket, output=output,
                             ms=[a.elapsed_time(b) for a,b in zip(events,events[1:])]))
            if trace or live_kv:
                data[-1]['plan'] = plan
        if trace and length==TRACE_LENGTHS[-1]:
            dist.barrier()
            if rank==0:
                torch.cuda.cudart().cudaProfilerStop()
        cache.zero()
        stream.synchronize()
    return dict(rank=rank, expected=expected, samples=data,kv_heads=cache.geometry.kv_heads,
                sm=torch.cuda.get_device_properties(stream.device).multi_processor_count)


def diagnose(engine, output):
    import hashlib
    from experiments.runtime_startup_pipeline_gpu import ROOT, write
    runs = ROOT/'experiments/runs'
    with (runs/'fixed-memory-matrix-20261209/prepared/long_c64.jsonl').open() as f:
        prompt = json.loads(next(f))['texts'][0]
    key = hashlib.sha256(prompt.encode()).hexdigest()
    reference = runs/'capabilities-20261213/tp-verified/evidence/tokens.json'
    continuation = next(x['token_ids'] for x in json.loads(reference.read_bytes()) if x['prompt_sha256']==key)
    ids = engine.tokenizer.encode(prompt,add_special_tokens=True)
    assert len(ids)==2048 and len(continuation)==1024
    calibration = output.name=='calibrate'
    if calibration:
        spec = json.loads((output.parent/'probes.json').read_bytes())
    for rank in engine.rank_startup:
        assert rank['attention_profile']=='shared-compact-tc'
        assert rank['resource_memory']['attention_workspace_planned_bytes']==128*2**20
        assert len(rank['graph_materialize']['bucket_restored_seconds'])==(
            len(spec['profile']['source_buckets']) if calibration else 64)
    assert engine.memory_budget['kv_group_limit'] >= 513
    # Nested prefixes. Extend the 3072-token history with the first 1024 prompt IDs.
    history = ids + continuation + ids[:1024]
    trace = output.name=='trace'
    live_kv = output.name=='live'
    lengths = {'contexts':CONTEXTS,'trace':TRACE_LENGTHS,'live':TRACE_LENGTHS}.get(output.name,(2560,))
    pairs = TRACE_PAIRS if trace else LIVE_PAIRS if live_kv else cases()
    if calibration:
        pairs = spec['pairs']
    for length in lengths:
        tokens = history[:length]
        ranks = engine._diagnostic('diagnose_decode',curve=pairs,tokens=tokens,trace=trace,
                                   live_kv=live_kv or calibration)
        expected = continuation[512] if length==2560 else ranks[0]['expected']
        filename = 'events.json' if length==2560 else f'events-{length}.json'
        write(output/filename,dict(prompt_sha256=key,expected=expected,tokens=tokens,
              length=length,budget=engine.memory_budget,ranks=ranks))
        assert len(ranks)==4 and all(len(r['samples'])==len(pairs) for r in ranks)
        for rank in ranks:
            assert rank['expected']==expected
            for row in rank['samples']:
                assert row['output']==[expected]*row['live'], (length,rank['rank'],row)
                if calibration:
                    n,b = row['live'],row['bucket']
                    assert row['plan']['splits'][n:]==[0]*(b-n)
                if live_kv:
                    n,b = row['live'],row['bucket']
                    splits = 2 if n<=39 and length==4096 else 1
                    assert row['plan']['splits']==[splits]*n+[0]*(b-n),row


def main(claim, action, name):
    from experiments import memory_attribution as controls
    from experiments.memory_attribution import kv, read
    assert Path.cwd()==kv.ROOT and Path(name).name==name and action in ('save','load','contexts','trace','live')
    kv.GPUS = list(map(int,os.environ['CUDA_VISIBLE_DEVICES'].split(',')))
    assert kv.GPUS==[4,5,6,7] and os.sched_getaffinity(0)==set(range(90,180))
    root = kv.RUNS/name
    saving = action=='save'
    cfg,cmd = controls.profile('full',saving,0)
    archive_root = kv.RUNS/BASELINE if action in ('contexts','trace','live') else root
    cfg.update(decode_buckets=list(range(1,65)),archive=str(archive_root/'archive-all'))
    sources = [Path(__file__),Path(__file__).with_name('decode_diagnosis.py'),
               controls.PROFILE/'evidence/tokens.json',
               kv.RUNS/'fixed-memory-matrix-20261209/prepared/long_c64.jsonl']
    if saving:
        return controls.save(root/action,'all',claim,prepared=(cfg,cmd),sources=sources)
    # The existing idle diagnosis maps the entire virtual KV region (513 slabs).
    cfg.update(load_device_memory_budget_mib=36*1024-764,load_kv_groups=513)
    if action in ('contexts','trace','live'):
        assert cfg == read(archive_root/'load/config.json')
    if action=='live':
        cmd['env']['EMBER_DECODE_LIVE_KV']='1'
        sources.append(kv.ROOT/'ember/execution/live_kv.py')
    cmd['argv'] = read(controls.SAVE/'command.json')['argv']
    cmd['argv'][cmd['argv'].index('experiments.runtime_startup_pipeline_gpu')] = 'experiments.decode_curve'
    if action=='trace':
        env_root = Path(cmd['argv'][0]).parent.parent
        sources.append(next(env_root.glob(
            'lib/python*/site-packages/flashinfer/data/include/flashinfer/attention/scheduler.cuh')))
        cmd['argv'][:0] = ['nsys','profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',
                           '--cuda-graph-trace=node','--capture-range=cudaProfilerApi',
                           '--capture-range-end=stop','--output='+str(root/action/'nodes')]
    controls.run_child(root/action,claim,cfg,cmd,sources)


if __name__=='__main__':
    if sys.argv[1]=='--child':
        from experiments.runtime_startup_pipeline_gpu import child
        child(Path(sys.argv[2]),Path(sys.argv[3]),diagnostic=diagnose)
    else:
        def stop(*_):
            raise KeyboardInterrupt
        for sig in (signal.SIGTERM,signal.SIGALRM,signal.SIGHUP):
            signal.signal(sig,stop)
        signal.alarm(480)
        main(*sys.argv[1:])
