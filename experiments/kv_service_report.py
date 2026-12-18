"""Validate worker identities, KV movement and steady windows on h20."""
from pathlib import Path
import csv,json,sys
from experiments.mla_validation import BASE
from experiments.service_report import ROOT,OUT,PRECISION,audit,time_local
from experiments.startup_fairness import read,write,summarize


def verify(output,*,split_only=False,pipeline=False):
    jobs = {'p31b':'service bench','p32a':'service bench','p32b':'bench',
            'p33a':'save service bench','p33base':'bench','p34b':'service bench','p35a':'service bench',
            'p31direct':'service','p32host':'service bench','p34direct':'service bench','p31final':'bench',
            'p32hostreuse':'service bench','p31check':'bench','p32hostreverse':'bench',
            'p32hostpage':'service bench','p31page':'bench'}
    if split_only:
        jobs = {'p34chunk':'service bench','p34stage':'service bench','p33basepd':'bench',
                'p34legacy':'bench','p34stageprivate':'service bench',
                'p31pd':'service','p32hostpd':'service bench'}
    pipeline_leases = {'mla-p34reverse4','mla-p34recheck4','mla-p34batch4','mla-p34pin','mla-p34assistload','mla-p34assistearly'}
    if pipeline:
        split_only = True
        jobs = {'p32hostrevpd':'bench','p31revpd':'bench','p32hostcheckpd':'bench',
                'p34unit':'bench','p34batch4':'service bench','p34assist4':'service',
                'p34assist4pin':'service bench','p34assist1pin':'service bench',
                'p34unitpin':'bench','p33basenow':'bench',
                'p34assistload':'service bench','p34singleload':'bench',
                'p34assistearly':'service bench','p32hostfinalpd':'service bench'}
    leases,proofs,checks,metrics = {},{},{},[]
    for f in sorted(ROOT.glob('mla-p3[1-5]*.lease')):
        if pipeline:
            if f.stem not in pipeline_leases:
                continue
        elif f.stem in pipeline_leases or (f.stem in ('mla-p34chunk','mla-p34stage','mla-p34stageprivate','mla-p34compat'))!=split_only:
            continue
        a,b = read(f)['lease'],read(f.with_suffix('.release'))['lease']
        assert a['id']==b['id'] and b['state']=='released' and not b['active_gpu_ids']
        leases[a['id']] = dict(job=f.stem,begin=time_local(a['start']),end=time_local(b['end']),
                               gpus=a['gpu_ids'],released=True)

    def inspect(p,groups,reference):
        proof = audit(p,peers=(BASE,ROOT,OUT,PRECISION),groups=groups)
        proofs[p.name] = proof
        stamp = read(p/'before.json')
        proof.update(sources=stamp['sha256'],git_status=stamp['status'],weights=stamp['shards'])
        proof['manifest'] = read(p/'after.json')['archive']['complete.json']
        versions = read(p/'versions.json')
        proof['versions'] = {k:versions[k] for k in ('torch','triton','flashinfer-python')}
        proof['lease'], = [a['id'] for a in read(p/'allocation.json')['my_allocations']
                           if a['id'] in leases and a['state']=='active' and set(a['active_gpu_ids'])==set('4567')]
        e = read(p/'engine.json')
        ranks = e['rank_startup']
        proof['capture_calls'] = [r['cuda_capture_calls'] for r in e['rank_final']]
        proof['startup_plans'] = [r['stages']['startup_plan'] for r in ranks]
        proof['prefill_tokens'] = [r['prefill_tokens'] for r in e['rank_final']]
        proof['graphs'] = [r['prefill_graphs'] for r in e['rank_final']]
        proof['budget'] = e['memory_budget']
        if p.parent==BASE and not p.name.endswith('-save'):
            assert proof['budget']['kv_group_limit']==25
            assert all(r['kv_residency']['peak_resident_bytes']<=proof['budget']['kv_budget_bytes']
                       for r in e['rank_final'])
        proof['host_cache'] = e.get('host_cache')
        proof['routing'] = e.get('dp',{}).get('routing')
        m = read(p/'summary.json')
        metrics.append(dict(job=p.name,**m))
        start,ready = read(p/'clock.json')['start'],read(p/'marks.json')['ready']
        assert (ready-start)/1e9==m['ready'] and not m['preemptions']
        if p.name.endswith('-save'):
            assert all(len(s['graphs'])==10 for s in read(p/'checks.json'))
            return
        assert all(not r['graph_materialize']['warmup_forward_calls'] and
                   not r['stages']['prefill_warmup_forward_calls'] for r in ranks)
        if p.parent==BASE:
            assert all(r['stages']['native_bootstrap'] and r['stages']['weight_pipeline']['before_torch']
                       for r in ranks)
        if p.name.endswith('-service'):
            checks[p.name] = read(p/'service.json')
            assert checks[p.name]['verified']
            return
        assert 'EMBER_IMPORT_AUDIT' not in proof['flags']
        rows = read(p/'events.json')
        assert all(m[k]==v for k,v in summarize(rows,start,ready,64).items())
        assert m['steady_tokens']==65536 and m['steps']==1024
        samples = [json.loads(t) for t in (p/'memory.jsonl').read_text().splitlines()]
        assert all(len(d['compute_pids'])<=1 for t in samples for d in t['devices'].values())
        for k,a,b in (('startup_mib',start,ready),('request_mib',m['begin'],m['end'])):
            assert max(x['used_bytes'] for t in samples if a<=t['perf_ns']<=b
                       for x in t['devices'].values())==m[k]*2**20
        assert read(p/'prompts.json')==read(reference/'prompts.json')
        equal = sum((a['token_ids'],a['text'])==(b['token_ids'],b['text'])
                    for a,b in zip(rows,read(reference/'events.json'),strict=True))
        checks[p.name] = dict(reference=reference.name,identical=equal)
        assert equal==133,(p,equal)
        if split_only and groups==2:
            long = rows[5:]
            start = min(r['sent'] for r in long)
            ticks = sorted(t for r in long for t in r['times'])
            latency = sorted((r['times'][0]-r['sent'])/1e9 for r in long)
            checks[p.name].update(quarter_s=[(ticks[i]-start)/1e9 for i in (32767,98303)],
                ttft_median_s=(latency[63]+latency[64])/2,ttft_max_s=latency[-1],
                wall_s=(m['end']-start)/1e9)
        if 'split' in e.get('dp',{}):
            split = checks[p.name]['split'] = e['dp']['split']
            local = split.get('local_requests',0)
            assert split['transfers']+local==133 and split['prompt_tokens']==262244-local*2048
            assert proof['prefill_tokens'][2:]==[0,0]
            if split_only:
                pf,dc = e['dp']['replicas']
                widths = dc['planned_batch_sizes']
                long = rows[5:]
                t0 = min(r['sent'] for r in long)
                times = sorted(r['times'][0] for r in long)
                local_steps = sum(int(k)*n for k,n in pf['planned_batch_sizes'].items())
                assert not dc['chunk_prefill_steps'] and local_steps==local*1023
                remote_steps = sum(int(k)*n for k,n in widths.items())
                assert remote_steps+local_steps==128*1023+5*31
                checks[p.name].update(prefill_steps=pf['chunk_prefill_steps'],
                    first_token_s=[(v-t0)/1e9 for v in times],
                    last28_interval_s=(times[-1]-times[-29])/28e9,
                    end_s=(m['end']-t0)/1e9,decode_batches=widths,
                    local_decode=local_steps,remote_decode=remote_steps,
                    mean_rows=remote_steps/sum(widths.values()))
                assert split['bytes']==20816445440-local*162529280
                print(p.name,split,checks[p.name]['prefill_steps'],checks[p.name]['mean_rows'],
                      checks[p.name]['last28_interval_s'],(times[-1]-t0)/1e9,proof['graphs'][0]['by_shape'])
        print(p.name,*(round(m[k],3) for k in ('ready','first','done','steady_tps','batch_tps','inflight','request_mib')))

    for v,actions in jobs.items():
        for action in actions.split():
            multi = v.startswith(('p33','p34','p35'))
            reference = BASE/('mla-p33base-bench' if multi else 'mla-p30final-bench')
            if split_only and multi:
                reference = BASE/('mla-p33base-bench' if v=='p33basepd' else 'mla-p33basepd-bench')
            if pipeline and multi:
                reference = BASE/('mla-p33basepd-bench' if v=='p33basenow' else 'mla-p33basenow-bench')
            inspect(BASE/f'mla-{v}-{action}',2 if multi and action!='save' else 1,reference)
    if split_only:
        for width in (2,4):
            peers = [p for p in proofs.values() if p['configuration']['world_size']==width]
            assert peers and all(len({json.dumps(p[k],sort_keys=True) for p in peers})==1
                                 for k in ('commit','configuration','archive','weights','versions'))
        if pipeline:
            for name,p in proofs.items():
                flags=p['flags'].copy()
                if name.endswith('-service'):
                    assert flags.pop('EMBER_IMPORT_AUDIT')=='1'
                width=p['configuration']['world_size']
                assert flags==proofs['mla-p34unit-bench' if width==2 else 'mla-p31revpd-bench']['flags']
                if width==4:
                    assert not p['host_cache'] or p['host_cache']['writes']==p['host_cache']['hits']==0
                if width==2 and name.endswith('-service') and checks[name]['handoff_batch']>1:
                    assert checks[name]['export_batches']<checks[name]['transfers']
            failed = BASE/'mla-p34assist4-bench'
            assert 'prefill prefix unavailable at handoff' in (failed/'server.log').read_text()
            assert read(failed/'cleanup.json')==dict(remaining=[],errors=[])
            for v in ('p34assist4pin','p34assist1pin','p34assistload'):
                assert checks[f'mla-{v}-bench']['local_decode']>0
            assert checks['mla-p34assistload-service']['local_requests']>0
            for runs in [('p34assistload','p34singleload'),('p34unit','p34batch4'),('p34assist4pin','p34assist1pin','p34unitpin','p33basenow'),
                         ('p31revpd','p32hostrevpd','p32hostcheckpd')]:
                peers=[proofs[f'mla-{v}-bench'] for v in runs]
                def inputs(p):
                    return {k:v for k,v in p['sources'].items() if '/Ember/ember/' in k or k.endswith('kv_service.py')}
                assert all(inputs(p)==inputs(peers[0]) for p in peers)
            for v in ('p31revpd','p32hostrevpd','p32hostcheckpd'):
                name=f'mla-{v}-bench'
                start=read(BASE/name/'clock.json')['start']/1e9
                stages=[r['stages'] for r in read(BASE/name/'engine.json')['rank_startup']]
                checks[name]['rank_timing']={k:[(s if k in s else s['weight_pipeline'])[k]-start for s in stages]
                    for k in ('primary_ready_monotonic','device_monotonic','communication_monotonic',
                              'materialized_monotonic','graphs_ready_monotonic')}
            assert checks['mla-p32hostfinalpd-service']['cache']['hits']==2
            assert checks['mla-p34assistearly-service']['local_requests']>0
            assert checks['mla-p34assistearly-bench']['local_decode']>0
            previous = ROOT/'native-p19asystem-bench'
            inspect(ROOT/'native-p19afinalpd-bench',1,previous)
            baseline = audit(previous,peers=(BASE,ROOT,OUT,PRECISION))
            assert proofs['native-p19afinalpd-bench']['archive']==baseline['archive']
            return save(output,checks,leases,proofs,metrics)
        assert checks['mla-p31pd-service']['hit_tokens']==509
        assert checks['mla-p32hostpd-service']['cache']['hits']==2
        assert not proofs['mla-p32hostpd-bench']['host_cache']['writes']
        for name,p in proofs.items():
            env = proofs['mla-p34stage-bench' if p['configuration']['world_size']==2
                         else 'mla-p32hostpd-bench']['flags']
            flags = p['flags'].copy()
            if name.endswith('-service'):
                assert flags.pop('EMBER_IMPORT_AUDIT')=='1'
            assert flags==env
        current = [proofs['mla-'+v+'-bench'] for v in ('p34stage','p33basepd','p34legacy')]
        assert all(p['git_status']==current[0]['git_status'] for p in current)
        def inputs(p):
            return {n:h for n,h in p['sources'].items() if '/Ember/ember/' in n or n.endswith('kv_service.py')}
        assert all(inputs(p)==inputs(current[0]) for p in current)
        assert checks['mla-p34stage-service']['reused']>=1
        assert checks['mla-p34stageprivate-service']['reused']>=1
        assert checks['mla-p34stageprivate-bench']['split']['reused']>0
        assert checks['mla-p34stage-bench']['split']['reused']>0
        assert checks['mla-p34legacy-bench']['split']['reused']==0
        return save(output,checks,leases,proofs,metrics)
    inspect(ROOT/'native-p19asystem-bench',1,ROOT/'native-p19aresize-bench')
    for prefix in (('mla-p31','mla-p32'),('mla-p33','mla-p34','mla-p35')):
        assert len({p['archive'] for name,p in proofs.items() if name.startswith(prefix)})==1
    for a,b in [('mla-p31check-bench',BASE/'mla-p30final-bench'),
                ('native-p19asystem-bench',ROOT/'native-p19aresize-bench')]:
        assert proofs[a]['archive']==audit(b,peers=(BASE,ROOT,OUT,PRECISION))['archive']
    assert len({p['commit'] for p in proofs.values()})==1
    assert checks['mla-p31direct-service']['tokens']==checks['mla-p31direct-service']['hit_tokens']==509
    cache = checks['mla-p32hostpage-service']['cache']
    assert cache['hits']==2 and cache['evictions']==1 and cache['bytes']<=cache['limit']
    host = proofs['mla-p32hostreuse-bench']['host_cache']
    assert host['bypassed'] and host['writes']<proofs['mla-p32host-bench']['host_cache']['writes']
    for name in ('mla-p31page-bench','mla-p32hostpage-bench'):
        current = proofs[name]
        assert current['configuration']==proofs['mla-p31check-bench']['configuration']
        assert current['flags']==proofs['mla-p31check-bench']['flags']
    assert proofs['mla-p32hostpage-bench']['host_cache']['writes']==0
    assert checks['mla-p33a-service']['hits']==511
    assert checks['mla-p34direct-service']['transfers']==1
    life = checks['mla-p35a-service']
    assert life['down']['ready']==[0] and life['up']['ready']==[0,1] and life['after']['repairs']==[0,1]
    assert life['victim'] not in life['replacement']
    assert read(BASE/'mla-p31a-service/cleanup.json')==dict(remaining=[],errors=[])
    save(output,checks,leases,proofs,metrics)


def save(output,checks,leases,proofs,metrics):
    output.mkdir()
    for name,data in [('verification',checks),('gpu-leases',leases),('evidence',proofs)]:
        write(output/(name+'.json'),data)
    with (output/'timings.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in metrics for k in row)))
        writer.writeheader()
        writer.writerows(metrics)


if __name__=='__main__':
    verify(Path(sys.argv[1]),split_only='--split-only' in sys.argv[2:],pipeline='--pipeline' in sys.argv[2:])
