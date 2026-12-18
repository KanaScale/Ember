"""Replay h20 P29/P30 correctness, allocator, clock and GPU ownership checks."""
import csv
import json
import sys
from pathlib import Path

from experiments.mla_validation import BASE
from experiments.service_report import ROOT, OUT, PRECISION, audit, time_local
from experiments.startup_fairness import read, summarize, write


def verify(output,elastic='p29b',limited='p30a',fixed='p28fixedb',native='p19aresize'):
    peers = BASE,ROOT,OUT,PRECISION
    evidence,leases,checks,metrics = {},{},{},[]
    for f in sorted(ROOT.glob('mla-p*.lease')):
        if not f.stem.startswith(('mla-p29','mla-p30')):
            continue
        a,b = read(f)['lease'],read(f.with_suffix('.release'))['lease']
        assert a['id']==b['id'] and b['state']=='released' and not b['active_gpu_ids']
        leases[a['id']] = dict(job=f.stem,begin=time_local(a['start']),end=time_local(b['end']),
                               gpus=a['gpu_ids'],released=True)

    def inspect(p):
        proof = audit(p,peers=peers)
        evidence[p.name] = proof
        stamp = read(p/'before.json')
        proof.update(sources=stamp['sha256'],git_status=stamp['status'],weights=stamp['shards'])
        proof['manifest'] = read(p/'after.json')['archive']['complete.json']
        versions = read(p/'versions.json')
        proof['versions'] = {k:versions[k] for k in ('torch','triton','flashinfer-python')}
        proof['lease'], = [a['id'] for a in read(p/'allocation.json')['my_allocations']
                           if a['id'] in leases and a['state']=='active' and set(a['active_gpu_ids'])==set('4567')]
        e = read(p/'engine.json')
        ranks = e['rank_startup']
        proof['budget'] = e['memory_budget']
        proof['kv'] = ranks[0]['kv_residency']
        proof['resident'] = [r['kv_residency'] for r in e['rank_final']]
        proof['prefill'] = [r['prefill_graphs'] for r in e['rank_final']]
        proof['capture_calls'] = [r['cuda_capture_calls'] for r in e['rank_final']]
        proof['startup_plans'] = [r['stages']['startup_plan'] for r in ranks]
        m = read(p/'summary.json')
        assert m['preemptions']==0
        if not p.name.endswith('-save'):
            assert not any(proof['capture_calls'])
            assert all(r['graph_materialize']['warmup_forward_calls']==0 and
                       r['stages']['prefill_warmup_forward_calls']==0 for r in ranks)
        if p.name.startswith('mla-'):
            assert all(r['kv_capacity']['bytes_per_block']==62*16*320*2 for r in ranks)
            if not p.name.endswith('-save'):
                assert all(r['stages']['native_bootstrap'] and r['stages']['weight_pipeline']['before_torch']
                           for r in ranks)
            if proof['kv']:
                assert proof['kv']['layout']=='plane-page-layer-token-dim'
                assert proof['kv']['group_bytes']==310*2**20
                assert all(r['peak_resident_bytes']<=proof['budget']['kv_budget_bytes'] for r in proof['resident'])
        if p.name.endswith('-bench'):
            rows = read(p/'events.json')
            start,ready = read(p/'clock.json')['start'],read(p/'marks.json')['ready']
            assert all(m[k]==v for k,v in summarize(rows,start,ready,64).items())
            assert m['inflight']>63.9 and m['steady_tokens']==65536 and m['steps']==1024
            samples = [json.loads(t) for t in (p/'memory.jsonl').read_text().splitlines()]
            assert all(len(x['compute_pids'])<=1 for t in samples for x in t['devices'].values())
            for k,a,b in (('startup_mib',start,ready),('request_mib',m['begin'],m['end'])):
                assert max(x['used_bytes'] for t in samples if a<=t['perf_ns']<=b
                           for x in t['devices'].values())==m[k]*2**20
            previous = BASE/'mla-p28c-bench' if p.name.startswith('mla-') else ROOT/'native-p19astart-bench'
            assert read(previous/'prompts.json')==read(p/'prompts.json')
            count = sum((x['text'],x['token_ids'])==(y['text'],y['token_ids'])
                        for x,y in zip(rows,read(previous/'events.json'),strict=True))
            assert count==133
            checks[p.name] = dict(reference=previous.name,identical=count)
            if p.parent==ROOT or not proof['kv']:
                assert proof['archive']==audit(previous,peers=peers)['archive']
        else:
            reference = BASE/'mla-p28c-load'
            for n in ('numeric','checks','retrieval','boundary','fused'):
                assert read(p/(n+'.json'))==read(reference/(n+'.json')),n
            mapping = read(p/'mapping.json')
            assert mapping['replay_ids']==read(p/'retrieval.json')[-1]['ids']
            counts = {k:[r['kv_residency']['resident_bytes']//2**20 for r in mapping[k]]
                      for k in ('before','trimmed','restored')}
            assert counts==dict(before=[620]*4,trimmed=[310]*4,restored=[620]*4)
            checks[p.name] = dict(retrieval=read(p/'retrieval.json'),numeric=read(p/'numeric.json'),
                                  mapped_mib=counts,decode_checks=40)
            if (p/'resize.json').exists():
                d = read(p/'resize.json')
                assert d['ceiling']==proof['budget']
                for k in ('shrunk','grown'):
                    assert all(t['kv_residency']['mapped_groups']==[0] for t in d[k])
                checks[p.name]['resize']=True
        metrics.append(dict(job=p.name,**m))
        return proof

    original = inspect(BASE/f'mla-{elastic}-save')
    for v in (elastic,limited):
        for action in ('load','bench'):
            p = inspect(BASE/f'mla-{v}-{action}')
            assert p['archive']==original['archive'] and p['weights']==original['weights']
            assert p['budget']['kv_group_limit']==(25 if v==limited else 28)
    assert checks[f'mla-{limited}-load']['resize']
    assert metrics[-1]['request_mib']<=12000
    inspect(BASE/f'mla-{fixed}-bench')
    final = inspect(BASE/'mla-p30final-bench')
    assert final['archive']==original['archive'] and final['budget']['kv_group_limit']==25
    assert metrics[-1]['request_mib']<=12000
    assert final['configuration']==evidence[f'mla-{limited}-bench']['configuration']
    inspect(ROOT/f'native-{native}-bench')
    assert len({p['commit'] for p in evidence.values()})==1
    for cohort in (metrics[:3],metrics[3:5],metrics[5:]):
        files = [{k:v for k,v in evidence[r['job']]['sources'].items() if '/Ember/ember/' in k}
                 for r in cohort]
        assert files[0] and all(x==files[0] for x in files)
    assert read(BASE/'mla-p29a-save/cleanup.json')==dict(remaining=[],errors=[])
    assert read(BASE/'mla-p28fixed-bench/cleanup.json')==dict(remaining=[],errors=[])
    output.mkdir()
    for name,data in [('verification',checks),('gpu-leases',leases),('evidence',evidence)]:
        write(output/(name+'.json'),data)
    with (output/'timings.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in metrics for k in row)))
        writer.writeheader()
        writer.writerows(metrics)
    for row in metrics:
        print(row['job'],*[round(row[k],3) for k in ('ready','first','done','steady_tps','startup_mib','request_mib') if k in row])


if __name__=='__main__':
    verify(Path(sys.argv[1]),*sys.argv[2:])
