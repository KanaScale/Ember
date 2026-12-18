"""Recompute per-stage service, C64, graph pointer, source and GPU lease evidence."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from experiments.service_report import ROOT, PRECISION, OUT, audit, phases, time_local
from experiments.lora_graph_report import folder
from experiments.extensions_report import rate
from experiments.feature_validation import PREV
from experiments.startup_fairness import read, write, summarize
from experiments.scored_service import compare_logs


def report(output,stages,benches):
    peers = (ROOT,PRECISION,OUT)
    base = audit(folder('p16bplain-bench'),peers=peers)
    saved = folder('p17a-save')
    archive = audit(saved,peers=peers)['archive']
    cfg = dict(base['configuration'],archive=str(ROOT/'archive-p17a'))
    assert read(saved/'save.json')['tokens']==read(PREV/'events.json')[0]['token_ids']
    proofs,results,leases = {},{},{}
    evidence,metrics = [],[]
    for f in sorted(ROOT.glob('score-p1*.lease')):
        lease = read(f)['lease']
        done = read(f.with_suffix('.release'))['lease']
        assert done['id']==lease['id'] and done['state']=='released' and not done['active_gpu_ids']
        leases[lease['id']] = dict(job=f.stem,gpus=lease['gpu_ids'],start=time_local(lease['start']),
                                   end=time_local(done['end']),released=True)
    tags = ['p17a-save']+[v+'-bench' for v in benches]
    for stage in stages:
        tags.extend((stage+'control-service',stage+'-service'))
    for tag in tags:
        d = folder(tag)
        proof = audit(d,peers=peers)
        proof['source_files'] = read(d/'before.json')['sha256']
        proofs[tag] = proof
        plain = tag.endswith('plain-bench')
        assert proof['commit']==base['commit']
        assert proof['archive']==(base['archive'] if plain else archive)
        state = read(d/'allocation.json')
        lease, = [a for a in state['my_allocations'] if a['id'] in leases and
                  set('4567')<=set(a['active_gpu_ids']) and a['state']=='active']
        proof['lease'] = lease['id']
        e = read(d/'engine.json')
        a = read(d/'summary.json')
        assert not a['preemptions'] and a['groups']==e['memory_budget']['kv_group_limit']
        stats = dict(stage=tag,**a)
        evidence.append(stats)
        for r,old in zip(e['rank_startup'],read(saved/'engine.json')['rank_startup'],strict=True):
            if plain:
                assert 'score_buffer' not in r['stages']
            else:
                buf = r['stages']['score_buffer']
                assert buf==old['stages']['score_buffer']
                stats['score_bytes'] = buf['bytes']
        start,ready = read(d/'clock.json')['start'],read(d/'marks.json')['ready']
        assert a['ready']==(ready-start)/1e9
        if tag.endswith('save'):
            continue
        phases(d)
        assert all(not r['graph_materialize']['warmup_forward_calls'] for r in e['rank_startup'])
        assert read(d/'prompts.json')==read(PREV/'prompts.json')
        if tag.endswith('bench'):
            assert proof['configuration']==(base['configuration'] if plain else cfg)
            assert proof['flags']==base['flags']
            events = read(d/'events.json')
            assert all(a[k]==v for k,v in summarize(events,start,ready,64).items())
            assert a['steady_tokens']==65536 and a['inflight']>63.9 and a['agree_bf16']==133
            assert len(events)==133 and all((x['token_ids'],x['text'])==(y['token_ids'],y['text'])
                    for x,y in zip(events,read(PREV/'events.json'),strict=True))
            samples = [json.loads(line) for line in (d/'memory.jsonl').read_text().splitlines()]
            for key,lo,hi in [('startup_mib',start,ready),('request_mib',a['begin'],a['end'])]:
                assert a[key]==max(z['used_bytes'] for s in samples if lo<=s['perf_ns']<=hi
                                    for z in s['devices'].values())/2**20
            continue
        assert proof['flags']==dict(base['flags'],EMBER_IMPORT_AUDIT='1')
        assert proof['configuration']==dict(cfg,max_inflight_requests=8,max_inflight_tokens=4096)
        doc = read(d/'service.json')
        assert doc['verified'] and doc['control']==('control' in tag)
        results[tag] = doc['result']
        count, = {r['score_replays'] for r in e['rank_final']}
        stats['score_replays'] = count
        for name,arm in doc['result'].items():
            tps,mib = rate(d,arm)
            row = dict(stage=tag,case=name,ready=a['ready'],tps=tps,mib=mib,bytes=arm['bytes'],
                       mask_bytes=arm.get('mask_bytes',0),score_replays=count,
                       output=sha256(json.dumps(arm['rows']).encode()).hexdigest())
            metrics.append(row)
    rows = {a['stage']:a for a in evidence}
    for name in stages:
        tag = name+'-service'
        ref = name+'control-service'
        assert rows[tag]['groups']==rows[ref]['groups']
        if name.startswith('p17'):
            assert rows[ref]['score_replays']==0 and rows[tag]['score_replays']>500
        if name.startswith('p18'):
            assert rows[ref]['score_replays']==rows[tag]['score_replays']>255
        for peer in (ref,name+'-bench'):
            assert proofs[tag]['source_files']==proofs[peer]['source_files'] or all(
                v==proofs[peer]['source_files'][f] for f,v in proofs[tag]['source_files'].items()
                if '/Ember/ember/' in f or f.endswith('scored_service.py'))
        for k,arm in results[tag].items():
            baseline = results[ref][k]
            assert baseline['rows']==arm['rows']
            for field in ('details','random'):
                if field in arm:
                    assert arm[field+'_error']==compare_logs(arm[field],baseline[field])
            if k=='grammar':
                assert arm['checked']==baseline['checked'] and arm['mask_bytes']>0
            if k=='spec':
                assert all(s['max_verify_batch']==8 and s['gpu_lookups'] for s in arm['stats'])
                assert any(r['proposed']>r['accepted'] for r in arm['probe'])
            print(k,round(baseline['tps'],2),round(arm['tps'],2),round(arm['tps']/baseline['tps'],4))
    for key in ('p7compat-service','p9compat-service'):
        path = folder(key)
        proof = audit(path,peers=peers)
        assert proof['archive']==base['archive']
        proof['source_files'] = read(path/'before.json')['sha256']
        assert all(v==proofs[stages[-1]+'-service']['source_files'][f] for f,v in proof['source_files'].items()
                   if '/Ember/ember/' in f)
        doc = read(path/'service.json')
        assert doc['verified']
        proofs[key] = proof
        results[key] = doc['result']
    output.mkdir()
    for name,data in [('gpu-leases',leases),('verification',results),('evidence',proofs)]:
        write(output/(name+'.json'),data)
    for name,table in [('timings',evidence),('workloads',metrics)]:
        with (output/(name+'.csv')).open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in table for k in r)))
            writer.writeheader()
            writer.writerows(table)
    print('archive',archive,'released claims',len(leases))


if __name__=='__main__':
    report(Path(sys.argv[1]),sys.argv[2].split(','),sys.argv[3:])
