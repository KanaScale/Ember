"""Reproduce graph identities, throughput and output comparisons from h20 run files."""
import csv
import json
from pathlib import Path
import sys

from experiments.mla_validation import BASE
from experiments.service_report import ROOT, PRECISION, OUT, audit, time_local
from experiments.startup_fairness import read, write, summarize


def verify(output,control='p23b',candidate='p24a',aot='p25a',old='p19amlafinal',*portable):
    peers = BASE,ROOT,PRECISION,OUT
    leases,proofs,metrics,checks = {},{},[],{}
    for f in sorted(ROOT.glob('mla-p*.lease')):
        a,b = read(f)['lease'],read(f.with_suffix('.release'))['lease']
        assert a['id']==b['id'] and b['state']=='released' and not b['active_gpu_ids']
        leases[a['id']] = dict(job=f.stem,gpus=a['gpu_ids'],begin=time_local(a['start']),
                               end=time_local(b['end']),released=True)

    def examine(p):
        proof = audit(p,peers=peers)
        proofs[p.name] = proof
        stamp = read(p/'before.json')
        proof.update(sources=stamp['sha256'],git_status=stamp['status'],weights=stamp['shards'])
        proof['manifest'] = read(p/'after.json')['archive']['complete.json']
        versions = read(p/'versions.json')
        proof['versions'] = {k:versions[k] for k in ('torch','triton','flashinfer-python')}
        alloc = read(p/'allocation.json')
        lease, = [a for a in alloc['my_allocations'] if a['id'] in leases and
                  set('4567')<=set(a['active_gpu_ids']) and a['state']=='active']
        proof['lease'] = lease['id']
        engine = read(p/'engine.json')
        ranks = engine['rank_startup']
        proof['stages'] = [{k:r['stages'][k] for k in ('mla','mla_prepare','mla_bundle','mla_bundle_seconds','prefill_warmup_seconds','startup_plan','imports',
                            'optimizations','prefill_warmup_forward_calls','standalone_norm','native_bootstrap',
                            'execution_image','prefill_plan_source','weight_pipeline') if k in r['stages']} for r in ranks]
        proof['capture_calls'] = [r['cuda_capture_calls'] for r in engine['rank_final']]
        if not p.name.endswith('-save'):
            assert not any(r['graph_materialize']['warmup_forward_calls'] for r in ranks)
        if p.name.startswith('mla-'):
            assert all(r['attention_profile']=='mla-serial-v1' for r in ranks)
            assert all(r['kv_capacity']['bytes_per_block']==62*16*320*2 for r in ranks)
            assert all(r['stages']['mla']['layout']['heads']==10 for r in ranks)
            assert all(r['stages']['mla']['layout']['rope_storage']==64 for r in ranks)
            proof['kv'] = ranks[0]['kv_capacity']
            if p.name.endswith('-bench'):
                proof['warmup_max'] = max(r['stages'].get('prefill_warmup_seconds',0) for r in ranks)
                proof['prefill_replays'] = [r['prefill_graphs'] for r in engine['rank_final']]
                proof['prefill_counts'] = [{k:r[k] for k in ('prefill_batch_calls','prefill_tokens')}
                                            for r in engine['rank_final']]
                proof['replays'] = [r['graph_replay_buckets'] for r in engine['rank_final']]
        start = read(p/'clock.json')['start']
        ready = read(p/'marks.json')['ready']
        if p.name=='mla-p27reverse-bench' and not (p/'summary.json').exists():
            # The old reporter looked up the run tag instead of archive-p27a.
            # Reconstruct the timed window only. Process exit time was not recorded.
            assert Path(proof['configuration']['archive']).name=='archive-p27a'
            events = read(p/'events.json')
            assert events[0]['token_ids']==read(BASE/'mla-p27a-save/first.json')['token_ids']
            m = summarize(events,start,ready,64)
            m.update(preemptions=engine['kv_preemptions'],recomputed=True)
            samples = [json.loads(t) for t in (p/'memory.jsonl').read_text().splitlines()]
            for k,lo,hi in (('startup_mib',start,ready),('request_mib',m['begin'],m['end'])):
                m[k] = max(x['used_bytes'] for t in samples if lo<=t['perf_ns']<=hi
                           for x in t['devices'].values())/2**20
        else:
            m = read(p/'summary.json')
        assert m['ready']==(ready-start)/1e9 and not m['preemptions']
        metrics.append(dict(job=p.name,**m))
        if p.name.endswith('-bench'):
            assert 'EMBER_IMPORT_AUDIT' not in proof['flags']
            rows = read(p/'events.json')
            assert all(m[k]==v for k,v in summarize(rows,start,ready,64).items())
            assert m['steady_tokens']==65536 and m['inflight']>63.9 and m['steps']==1024
            samples = [json.loads(t) for t in (p/'memory.jsonl').read_text().splitlines()]
            def peak(a,b):
                return max(x['used_bytes'] for t in samples if a<=t['perf_ns']<=b
                           for x in t['devices'].values())/2**20
            assert peak(start,ready)==m['startup_mib'] and peak(m['begin'],m['end'])==m['request_mib']
            assert all(len(x['compute_pids'])<=1 for t in samples for x in t['devices'].values())
        return proof

    def group(version):
        save,load,bench = [BASE/f'mla-{version}-{action}' for action in ('save','load','bench')]
        a,b,c = [examine(p) for p in (save,load,bench)]
        assert a['archive']==b['archive']==c['archive']
        assert a['weights']==b['weights']==c['weights']
        for k,v in a['sources'].items():
            if '/Ember/ember/' in k:
                assert b['sources'][k]==c['sources'][k]==v
        graphs = read(save/'checks.json')
        assert graphs==read(load/'checks.json') and len(graphs)==4
        assert all(len(r['graphs'])==10 and all(x['max_absolute_error']==0 for x in r['graphs']) for r in graphs)
        cases = read(load/'retrieval.json')
        assert read(save/'retrieval.json')==cases
        assert len(cases)==3 and max(v['length'] for v in cases)>7000
        assert all(v['answer'].strip()==v['code'] for v in cases)
        rows = read(bench/'events.json')
        assert rows[0]['token_ids']==read(save/'first.json')['token_ids']==read(load/'first.json')['token_ids']
        numeric = read(load/'numeric.json')
        assert numeric['cosine']>.99 and numeric['top1']==numeric['reference']
        assert numeric==read(save/'numeric.json')
        assert max(read(load/'boundary.json'))<.02
        if version==aot or version in portable:
            assert all(s['mla_bundle']==r['mla_bundle'] for s,r in zip(a['stages'],b['stages'],strict=True))
            assert all('ember.models.mla_prepare' not in r['imports']['ready']['loaded'] for r in b['stages'])
        if version in (candidate,aot,*portable):
            assert all(read(load/'fused.json').values()) and all(read(save/'fused.json').values())
            assert all(s['mla_prepare']=='shared-angles-fused-write-v1' for s in c['stages'])
        else:
            assert all('mla_prepare' not in s for s in c['stages'])
        archive = Path(c['configuration']['archive'])
        counts = []
        for i in range(4):
            graph, = (archive/f'rank_{i}').glob('graph_*_decode_64.json')
            counts.append(read(graph)['topology_key'].count('KernelNode:'))
        checks[version] = dict(retrieval=cases,numeric=numeric,graphs=40,boundary=read(load/'boundary.json'),
                               kernels_c64=counts,fused=read(load/'fused.json') if version!=control else None)
        return rows,read(bench/'prompts.json'),c

    def compare(a,b):
        return sum((x['token_ids'],x['text'])==(y['token_ids'],y['text']) for x,y in zip(a,b,strict=True))

    if portable:
        left,x,base = group(aot)
        assert len(portable)==3
        for idx,version in enumerate(portable,26):
            rows,y,test = group(version)
            assert x==y and base['weights']==test['weights'] and base['flags']==test['flags']
            assert base['configuration']|{'archive':None}==test['configuration']|{'archive':None}
            checks[version]['identical_to_p25'] = compare(left,rows)
            assert checks[version]['identical_to_p25']==133
            assert checks[version]['numeric']==checks[aot]['numeric']
            assert checks[version]['retrieval']==checks[aot]['retrieval']
            for action in ('load','bench'):
                proof = proofs[f'mla-{version}-{action}']
                for s in proof['stages']:
                    assert s['startup_plan']['artifacts']['standalone_norm']
                    assert s['standalone_norm']['width']==2560
                    if idx>=27:
                        assert s['execution_image']['format']=='split-mla-v1'
                        assert s['execution_image']['parameters']==0
                        assert s['weight_pipeline']['before_torch'] and s['native_bootstrap']
                    assert s['prefill_warmup_forward_calls']==int(idx<28)
            if idx==28:
                stats = test['prefill_replays']
                assert stats[0]['replays']>0 and all(r==stats[0] for r in stats)
                checks[version]['prefill'] = stats[0]
        for label,version,action in (('reverse','p27reverse','bench'),('plain','p28plain','load'),
                                     ('legacy','p25compat','load')):
            p = BASE/f'mla-{version}-{action}'
            proof = examine(p)
            src = dict(reverse=portable[1],plain=portable[2],legacy=aot)[label]
            peer = proofs[f'mla-{src}-{action}']
            assert peer['archive']==proof['archive'] and peer['weights']==proof['weights']
            if action=='bench':
                assert peer['flags']==proof['flags'] and peer['configuration']==proof['configuration']
                assert compare(left,read(p/'events.json'))==133
                assert all(s['native_bootstrap'] for s in proof['stages'])
            else:
                other = BASE/f'mla-{src}-load'
                assert all(not s.get('native_bootstrap') for s in proof['stages'])
                assert all(read(p/name)==read(other/name) for name in
                           ('checks.json','retrieval.json','numeric.json','boundary.json','fused.json'))
                assert read(p/'first.json')['token_ids']==left[0]['token_ids']
            checks[label] = dict(job=p.name,archive=src,passed=True)
        first_trial = BASE/'mla-p28b-bench'
        trial = examine(first_trial)
        assert compare(left,read(first_trial/'events.json'))==133
        checks['first_trial'] = dict(prefill=trial['prefill_replays'][0],identical=133)
        previous = ROOT/'native-p19amlafinal-bench'
    else:
        left,x,base = group(control)
        right,y,test = group(candidate)
        assert x==y and base['weights']==test['weights']
        assert base['configuration']|{'archive':None}==test['configuration']|{'archive':None}
        assert base['flags']==test['flags']
        checks['identical'] = compare(left,right)
        checks['same_retrieval'] = checks[control]['retrieval']==checks[candidate]['retrieval']
        checks['same_numeric'] = checks[control]['numeric']==checks[candidate]['numeric']
        compiled,z,last = group(aot)
        assert z==x and last['weights']==base['weights'] and last['flags']==test['flags']
        assert last['configuration']|{'archive':None}==test['configuration']|{'archive':None}
        checks['aot_identical'] = compare(right,compiled)
        assert base['replays']==test['replays']==last['replays']
        checks['max_warmup'] = [p['warmup_max'] for p in (base,test,last)]
        assert checks['identical']==checks['aot_identical']==133
        assert checks['same_numeric'] and checks['same_retrieval']
        assert checks[aot]['numeric']==checks[candidate]['numeric']
        assert checks[aot]['retrieval']==checks[candidate]['retrieval']
        previous = ROOT/'native-p19afinal-bench'
        intermediate = ROOT/'native-p19amla-bench'
        assert examine(intermediate)['archive']==audit(previous,peers=peers)['archive']
        assert compare(read(previous/'events.json'),read(intermediate/'events.json'))==133
    now = ROOT/f'native-{old}-bench'
    original,latest = audit(previous,peers=peers),examine(now)
    assert original['archive']==latest['archive'] and original['configuration']==latest['configuration']
    checks['qwen3'] = dict(identical=compare(read(previous/'events.json'),read(now/'events.json')),
                           previous=read(previous/'summary.json'),current=read(now/'summary.json'))
    assert checks['qwen3']['identical']==133
    failed = BASE/'mla-p23a-bench'
    assert read(failed/'cleanup.json')==dict(remaining=[],errors=[])
    assert 'key=832' in (failed/'server.log').read_text()
    checks['diagnostic'] = dict(job=failed.name,query=12,key=832,clean=True)
    checks['hashes'] = {k:(BASE/(k+'.sha256')).read_text().splitlines() for k in ('source','model')}
    assert len({p['commit'] for p in proofs.values()})==1
    if portable:
        print('identical',*[checks[v]['identical_to_p25'] for v in portable],checks[portable[-1]]['prefill'])
        print('qwen3',checks['qwen3']['identical'])
    else:
        print('identical',checks['identical'],'graphs',checks[control]['kernels_c64'],checks[candidate]['kernels_c64'])
    for row in metrics:
        if row['job'].endswith('-bench'):
            print(row['job'],*[round(row[k],3) for k in ('ready','first','done','steady_tps','request_mib')])
    output.mkdir()
    for name,data in [('verification',checks),('gpu-leases',leases),('evidence',proofs)]:
        write(output/(name+'.json'),data)
    with (output/'timings.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in metrics for k in r)))
        writer.writeheader()
        writer.writerows(metrics)


if __name__=='__main__':
    verify(Path(sys.argv[1]),*sys.argv[2:])
