"""Recompute the TP4 baseline tables from server-side evidence, without a GPU."""
import hashlib
import json
from pathlib import Path
import re
import sys
from datetime import datetime, timedelta, timezone
from experiments.external_startup import BASE, PRIOR, ROOT, read, summarize, kv

def hash_text(s):
    return hashlib.sha256(s.encode()).hexdigest()

def analyze(path, prompts, ref, reference):
    r=read(path/'summary.json')
    before,after=[read(path/f'{x}.json') for x in ['before','after']]
    assert not read(path/'cleanup.json')['remaining']
    assert r['identical']
    if r['save']:
        before['archive']=after['archive']
    assert before==after
    a=r['arm']
    cfg=read(path/'command.json')
    group=set(cfg['env']['CUDA_VISIBLE_DEVICES'].split(','))
    versions=read(path/'versions.json')
    log=(path/'server.log').read_text(errors='replace')
    r.update(commit=before['commit'],args=cfg['argv'],env=cfg['env'],
             versions={k:v for k,v in versions.items() if k in ['torch','flashinfer-python','vllm','sglang','sglang-kernel','foundry-core']},
             cache=read(path/'cache.json'),arm_sha=kv.digest(path/'before.json'),
             cmd_sha=kv.digest(path/'command.json'),log_sha=kv.digest(path/'server.log'),
             changes_sha=kv.digest(path/'changes.patch'),driver_sha=before['sha256'][str(ROOT/'experiments/external_startup.py')],
             claim=next(lease['id'] for lease in read(path/'allocation.json')['my_allocations']
                        if lease['state']=='active' and group<=set(map(str,lease['active_gpu_ids']))))
    if 'archive' in after:
        r['archive_digest']=hash_text(json.dumps(after['archive'],sort_keys=True))
        if a=='F':
            archive=Path(read(path/'config.json')['archive'])
        else:
            archive=Path(re.search('workspace_root = "([^"]+)"',(path/'foundry.toml').read_text())[1])
        r['archive_bytes']=sum((archive/f).stat().st_size for f in after['archive'])
    first=read(path/'first.json')
    assert first['text']==ref['first']['text'] and first['usage']['completion_tokens']==32
    assert first['usage']['prompt_tokens']==53 and r['done']==(first['done']-r['start'])/1e9
    r['first_sha']=hash_text(first['text'])
    r['health_to_send_ms']=(first['sent']-r['start'])/1e6-r['ready']*1000
    r['rusage_bytes']=r.pop('read_bytes')  # may omit SGLang child ranks
    r['read_bytes']=r['rusage_bytes'] if a=='F' else None
    if (path/'proc-io.json').is_file():
        r['proc_io']=read(path/'proc-io.json')
        r['read_bytes']=r['proc_io']['read_bytes']
        assert len(r['proc_io']['rank_read_bytes'])==4
    if (path/'jit-after.json').is_file():
        j0,j1=[read(path/f'jit-{phase}.json') for phase in ['before','after']]
        r['jit']=dict(before=len(j0),after=len(j1),unchanged=j0==j1)
    if a in 'ABNOCD':
        r['capacity']=list(map(int,re.findall(r'KV Cache is allocated.*?#tokens: (\d+)',log)))
        r['retractions']=[l for l in log.splitlines() if re.search('retract|preempt',l,re.I) and 'server_args=' not in l][:6]
        r['graph_records']=[l[:300] for l in log.splitlines() if re.search(r'\[Foundry\] (Loaded|init summary)|Capture target (?:decode|prefill) CUDA graph end|Started checkpoint prefetching|Load weight end\.|SGLang decode capture loop on LOAD',l)]
        r['max_decode_batch']=max([0,*map(int,re.findall(r'Decode batch, #running-req: (\d+)',log))])
        if a in 'CD':
            counts=re.findall(r'TP(\d) PID\d+\].*?init summary: cuda-graph persistence \w+, (\d+) graphs (?:saved|restored)',log)
            assert sorted(counts)==[(str(i),'7') for i in range(4)],counts
        if a in 'BOD':
            assert len(re.findall(r'Committed real weights after CUDA graph capture',log))==4
    if a=='F':
        final=read(path/'evidence/final.json')['execution']
        r['batch_histogram']=final['planned_batch_sizes']
        r.update(groups=final['memory_budget']['kv_group_limit'],preemptions=final['kv_preemptions'])
        r['graph_records']=[dict(decode=len(x['graph_materialize']['bucket_restored_seconds']),
            prefill=y['prefill_graphs']['graphs'],captures=y['cuda_capture_calls'],weight=x['stages']['weight_pipeline'],
            submit=x['graph_materialize']['restore_submit_monotonic']-r['start']/1e9,
            handover=x['graph_materialize']['restore_handover_monotonic']-r['start']/1e9)
            for x,y in zip(read(path/'evidence/startup.json')['execution']['rank_startup'],final['rank_final'])]
    if a=='P':
        r['daemon']=read(path.with_name(path.name+'-daemon')/'preparation.json')
        assert not read(path.with_name(path.name+'-daemon')/'cleanup.json')['remaining']
        assert 'falling back to disk loading' not in log and log.count('from the weight cache daemon via zero-copy sharing')==4
    if a in 'VP':
        r['engine_records']=[l[:256] for l in log.splitlines() if re.search('GPU KV cache size|preempt|IPC cache|Mapped .* tensors from the weight cache|external weight|Weight cache|[Ff]alling back to disk|init engine .profile|Compiling a graph for compile range',l) and len(l)<450][:16]
    if (path/'stream.json').exists():
        rows=read(path/'stream.json')
        assert len(rows)==128 and all(v['usage']['prompt_tokens']==2048 and v['usage']['completion_tokens']==1024 for v in rows)
        assert all(summarized==r[k] for k,summarized in summarize(rows).items())
        r['text_hashes_sha']=hash_text(''.join(hash_text(v['text']) for v in rows))
        r['reference_mismatches']=[i for i,(p,v) in enumerate(zip(prompts,rows)) if reference[p]!=v['text']]
        assert len(r['reference_mismatches'])==128-r['reference_matches']
        r['four_matches']=sum(x['text']==y['text'] for x,y in zip(read(path/'four.json')['requests'],ref['four']['requests']))
        r['steady_accepted']=r['request_mib']<=32768 and r['reference_matches']==128 and r['four_matches']==4 and r['min_updates']>1
        r['stream_sha']=kv.digest(path/'stream.json')
        assert r['cache']['resident']==0 if r['cold'] else r['cache']['all_resident']
    return r

if __name__=='__main__':
    ref=read(PRIOR/'http.json')
    reference=read(kv.FIXTURE/'reference-outputs.json')
    prompts=[json.loads(l)['texts'][0] for l in (kv.FIXTURE/'prepared/long_c64.jsonl').read_text().splitlines()]
    records={}
    for name in sys.argv[2:]:
        r=records[name]=analyze(BASE/name,prompts,ref,reference)
        print(name, *(round(r[k],3) if r.get(k) is not None else '-' for k in ['ready','content','done','steady_tps','batch_tps','request_mib','reference_matches','read_bytes']))
    out=Path(sys.argv[1])
    out.write_text(json.dumps(records,indent=2)+'\n')
    tz=timezone(timedelta(hours=8))
    claims=[]
    for f in BASE.glob('*.release'):
        x=read(f)['lease']
        assert x['state']=='released'
        claims.append(dict(job=f.stem,id=x['id'],gpu_ids=x['gpu_ids'],state=x['state'],
            start=datetime.fromisoformat(x['start']).astimezone(tz).isoformat(),
            end=datetime.fromisoformat(x['end']).astimezone(tz).isoformat()))
    assert all(row['claim'] in {x['id'] for x in claims} for row in records.values())
    out.with_suffix('.claims.json').write_text(json.dumps(sorted(claims,key=lambda x:x['start']),indent=2)+'\n')
