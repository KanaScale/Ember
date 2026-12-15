"""Rebuild the startup comparison on h20 from raw request clocks and GPU samples."""
import csv
import json
import re

from experiments.startup_fairness import (
    ROOT, RUNS, OUT, TP2, TP4, read, write, digest, gpu_times, summarize,
)
from experiments.external_startup import kv, verify_log

RESULT = ROOT/'experiments/results'/OUT.name
STEM = '2026-12-14-startup-fairness'
FIG = ROOT/'docs/figures'
HIST = RUNS/'p02-20261212'
SERVICE = RUNS/'p03-20261213'


def samples(p):
    with (p/'memory.jsonl').open() as f:
        return [json.loads(s) for s in f]


def history():
    result = {}
    for k, suffix in [('E','f'),('S','a2'),('C','c2'),('N','n2'),('V','v2')]:
        p = HIST/('hot-'+suffix)
        r = read(p/'summary.json')
        assert r['first_matches'] and r['four_matches']==4 and r['reference_matches']==128
        assert read(p/'cache.json')['all_resident']
        assert read(p/'before.json')==read(p/'after.json')
        result[k] = dict(run=str(p.relative_to(RUNS)),ready=r['ready'],first=r['content'],
                         done=r['done'],steady_tps=r['steady_tps'],memory_hash=kv.digest(p/'memory.jsonl'),
                         **gpu_times(samples(p),r['start'],r['start']+int(r['ready']*1e9)))
    for k,t in [('E','F'),('S','A'),('C','C'),('V','V')]:
        p=SERVICE/t
        c=read(p/'clock.json')
        requests=read(p/'events.json')
        assert len(requests)==444 and all(x['match'] for x in requests)
        assert read(p/'before.json')==read(p/'after.json') and read(p/'cache.json')['all_resident']
        result['open-'+k]=dict(run=str(p.relative_to(RUNS)),ready=c['ready_ns']/1e9,
            first=min(x['first'] for x in requests)/1e9,done=min(x['done'] for x in requests)/1e9,
            memory_hash=kv.digest(p/'memory.jsonl'),
            **gpu_times(samples(p),c['start'],c['start']+c['ready_ns']))
    return result


def phase(p):
    # These are durations reported by one rank and can overlap other work.
    log=(p/'server.log').read_text(errors='replace')
    if p.name.startswith('V'):
        lines = [line for line in log.splitlines() if 'Worker_TP0 ' in line or 'EngineCore pid' in line]
        log0='\n'.join(lines)
        fields=dict(weights=r'Loading weights took ([0-9.]+)', graph=r'Graph capturing finished in ([0-9.]+)',
                    compile=r'torch.compile took ([0-9.]+)', engine_profile=r'warmup model\) took ([0-9.]+)')
    else:
        log0='\n'.join(line for line in log.splitlines() if ' TP0 ' in line)
        fields=dict(weights=r'Load weight end. elapsed=([0-9.]+)',distributed=r'Init parallel ends. elapsed=([0-9.]+)',
                    prefill=r'Capture target prefill CUDA graph end. elapsed=([0-9.]+)',
                    decode=r'Capture target decode CUDA graph end. .*elapsed=([0-9.]+)')
    data={k:float(m[1]) for k,pattern in fields.items() if (m:=re.search(pattern,log0))}
    data['flashinfer_warning']='precompiled kernels are missing' in log
    return data


def score(name):
    p=OUT/name
    spec=read(p/'spec.json')
    arm=spec['arm']
    small=spec['concurrency']==32
    readp=lambda f:read(p/(f+'.json'))
    old=readp('before')
    assert old==readp('after') and readp('cleanup')==dict(remaining=[],errors=[])
    assert readp('cache')['all_resident']
    c=readp('command')
    claim,=[x['id'] for x in readp('allocation')['my_allocations'] if x['state']=='active'
             and set(c['env']['CUDA_VISIBLE_DEVICES'].split(','))<=set(x['active_gpu_ids'])
             and x['start']<=readp('allocation')['now']<x['end']]
    parent=TP2 if small else TP4
    ref={a['prompt_sha256']:a for a in read(parent/'evidence/tokens.json')}
    rows=readp('events')
    prompts=readp('prompts')
    for text,x in zip(prompts,rows,strict=True):
        item=ref[digest(text)]
        assert x['token_ids']==item['token_ids'] and digest(x['text'])==item['text_sha256'],(name,x['index'])
    assert prompts==read(OUT/('E2' if small else 'E')/'prompts.json')
    s=readp('summary')
    marks=readp('marks')
    start=readp('clock')['start']
    r=summarize(rows,start,marks['ready'],spec['concurrency'])
    mem=samples(p)
    r.update(gpu_times(mem,start,marks['ready']))
    assert all(s[k]==v for k,v in r.items())
    def peak(lo,hi):
        return max(d['used_bytes'] for m in mem if lo<=m['perf_ns']<=hi
                   for d in m['devices'].values())/2**20
    assert peak(r['begin'],r['end'])==s['request_mib'] and peak(start,marks['ready'])==s['startup_mib']
    assert not s['mismatches'] and not s['text_misses']
    assert s['request_mib']<=(48 if small else 32)*1024
    result=dict(run=name,arm=arm,n=len(rows),gpu=c['env']['CUDA_VISIBLE_DEVICES'],claim=claim,
                entry_s=(marks['entry']-start)/1e9,import_s=(marks['imports']-marks['import_begin'])/1e9,
                codec_s=(marks['codec']-marks['imports'])/1e9,config_s=(marks['construct']-marks['codec'])/1e9,
                construct_s=(marks['ready']-marks['construct'])/1e9,
                pre_engine_s=(marks['construct']-start)/1e9,
                init_to_gpu_s=(marks['ready']-marks['construct'])/1e9-(r['ready']-r['first_gpu']),
                gpu_to_ready_s=r['ready']-r['first_gpu'],first_request_s=r['done']-r['ready'],
                **{k:s.get(k) for k in ('ready','first_gpu','all_gpu','first','done','inflight','steps',
                       'steady_tps','batch_tps','steady_seconds','steady_tokens','preemptions',
                       'startup_mib','request_mib','groups','max_sample_gap_ms')})
    if arm.startswith('E'):
        e=readp('engine')
        ranks=e['rank_startup']
        assert len(ranks)==(2 if small else 4)
        n = 7 if small else 10
        assert all(not a['cuda_capture_calls'] and len(a['stages']['decode_buckets'])==n for a in ranks)
        assert all(not a['cuda_capture_calls'] and not a['eager_batch_sizes'] for a in e['rank_final'])
        if arm=='E-base':
            assert all(set(a['graph_replay_buckets'])==set(map(str,b['stages']['decode_buckets']))
                       for a,b in zip(e['rank_final'],ranks,strict=True))
        else:
            assert all(len(a['graph_materialize']['bucket_restored_seconds'])==n for a in ranks)
        assert not e['kv_preemptions'] and all(a['prefill_graphs']['graphs']==22 for a in e['rank_final'])
        assert all(('study_wait_complete' in a['stages'])==(arm.endswith('serial') or arm=='E-wait') for a in ranks)
        ts=e['startup_stages']
        def last(key,part):
            return max(a[part][key] for a in ranks)-start/1e9
        stages=dict(tokenizer=ts['tokenizer_seconds'],tokenizer_class=ts['tokenizer_class'],
                    dispatch=ts['workers_dispatched_seconds'],cuda=max(a['stages']['early_cuda_init'] for a in ranks),
                    graph_ready=last('graphs_ready_monotonic','stages'),
                    worker_plan=ranks[0]['stages']['startup_plan'])
        if arm!='E-base':
            stages.update(transfer_end=max(a['stages']['weight_pipeline']['data_ready_monotonic'] for a in ranks)-start/1e9,
                          graph_submit=last('restore_submit_monotonic','graph_materialize'),
                          graph_handover=last('restore_handover_monotonic','graph_materialize'))
        if arm.endswith('serial') or arm=='E-wait':
            stages['early_wait']=last('study_wait_complete','stages')
        stages['policy']=e['scheduling_policy']
        stages['prefill_warmup_calls']=max(a['stages']['prefill_warmup_forward_calls'] for a in ranks)
        stages['warmup']=max(a['graph_materialize'].get('warmup',0) for a in ranks)
        stages['buckets']=ranks[0]['stages']['decode_buckets']
    else:
        if arm=='C':
            verify_log('C',False,p)
        stages=phase(p)
    files=['events.json','memory.jsonl','marks.json','server.log','command.json','spec.json',
           'versions.json','before.json','after.json','allocation.json','changes.patch','prompts.json','cleanup.json']
    files.extend(f for f in ('clock.json','cache.json','summary.json','engine.json','config.json') if (p/f).exists())
    receipt=dict(commit=old['commit'],dirty=len(old['status'].splitlines()),
                 archive_header=old.get('archive',{}).get('complete.json'),files={f:kv.digest(p/f) for f in files},
                 archive_digest=digest(json.dumps(old.get('archive'),sort_keys=True)) if 'archive' in old else None,
                 driver=old['sha256'][str(ROOT/'experiments/startup_fairness.py')],
                 worker=old['sha256'][str(ROOT/'ember/distributed/worker.py')])
    return result,stages,receipt


NAMES = ["E","E-wait","E-serial","E-base","S","S-lite","S-decode","N","C","V","V-lite","E2","E2-serial"]


def saves():
    result={}
    for name,p in [('E-base',OUT/'save-base'),('E',TP4.parent/'save')]:
        original=read(p/'before.json')
        final=read(p/'after.json')
        archive=final.pop('archive') if 'archive' in final else read(p/'archive.json')
        original.pop('archive',None)
        assert original==final and archive==read(OUT/name/'before.json')['archive']
        s=read(p/'summary.json')
        assert s['passed'] and len(s['graph_checks'])==4
        assert read(p/'cleanup.json')==dict(remaining=[],errors=[])
        cost=read(p/'cost.json')
        result[name]=dict(path=str(p.relative_to(RUNS)),seconds=cost['seconds'],peak_mib=cost['peak_mib'],
                          archive_bytes=cost.get('bytes',cost.get('archive_bytes')))
    return result


def audit():
    runs,stages,receipts={},{},{}
    for name in NAMES:
        r,stages[name],receipts[name]=score(name)
        runs[name]=r
    for group in [('E','E-serial','E-wait'),('E2','E2-serial')]:
        assert len({receipts[a]['archive_digest'] for a in group})==1
        assert len({runs[a]['groups'] for a in group})==1
        assert len({json.dumps(stages[a]['policy'],sort_keys=True) for a in group})==1
        for a in group:
            assert (stages[a]['dispatch']>stages[a]['tokenizer'])==a.endswith('serial')
    for key in ('worker','driver','commit'):
        assert len({s[key] for s in receipts.values()})==1
    assert stages['E']['policy']==stages['E-base']['policy']
    assert runs['E']['groups']==runs['E-base']['groups']
    assert stages['E']['buckets']==stages['E-base']['buckets']
    for a,b in [('N','C'),('S','S-lite'),('S','S-decode')]:
        left,right=[read(OUT/name/'spec.json')['args'] for name in (a,b)]
        right[right.index('--port')+1]=left[left.index('--port')+1]
        assert right==left+{'C':['--cuda-graph-persistence','load','--cuda-graph-persistence-config',
                                 str(OUT/'C/foundry.toml')],
                            'S-lite':['--skip-tokenizer-init'],
                            'S-decode':['--cuda-graph-backend-prefill','disabled']}[b]
    assert dict(read(OUT/'V'/'spec.json')['kwargs'],skip_tokenizer_init=True)==read(OUT/'V-lite'/'spec.json')['kwargs']
    releases={l['id']:l for p in OUT.glob('*-release.json') for l in [read(p)['lease']]}
    allocations={}
    for name,r in runs.items():
        claim=r['claim']
        if claim.startswith('c_'):
            a=releases[claim]
            assert a['state']=='released' and not a['active_gpu_ids']
        else:
            a,=[x for x in read(OUT/name/'allocation.json')['my_allocations'] if x['id']==claim]
        allocations[claim]={k:a[k] for k in ('start','end','gpu_ids','state','kind')}
    return dict(records=runs, stages=stages, evidence=receipts, allocations=allocations,
                saves=saves(),historical_http=history())


def plot(data):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
    ink,grey,teal,blue,gold = '#162C42','#495E71','#00796E','#3766A1','#D67D25'
    fig=plt.figure(figsize=(14.4,7.4))
    fig.text(.035,.925,'Time to a correct 32-token completion',weight='bold',size=20,color=ink)
    fig.text(.035,.873,'Qwen3-32B BF16  /  4 × H20  /  warm weights in host page cache  /  direct engine APIs, no HTTP',
             color=grey,size=11.5)
    fig.legend(handles=[Patch(color=c,label=l) for c,l in [
        (blue,'Before constructor'),(teal,'Engine construction'),(gold,'First request')]],
        loc='upper left',bbox_to_anchor=(.025,.848),ncol=3,frameon=False,labelcolor=ink,fontsize=11)
    r=data['records']
    def bars(box,groups,limit):
        ax=fig.add_axes(box)
        ax.set_xlim(0,limit)
        ax.set_ylim(len(groups)-.5,-.5)
        ax.set_yticks(range(len(groups)),[label for _,label in groups])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='y',colors=ink,length=0,pad=10,labelsize=11)
        ax.tick_params(axis='x',colors=grey,length=0,pad=6,labelsize=10)
        ax.grid(axis='x',lw=.7,color='#D7E3EB')
        ax.set_axisbelow(True)
        for i,(k,label) in enumerate(groups):
            row=r[k]
            left=0
            for key,color in [('pre_engine_s',blue),('construct_s',teal),('first_request_s',gold)]:
                ax.barh(i,row[key],height=.56,left=left,color=color)
                left+=row[key]
            ax.text(left+limit*.012,i,f"{row['done']:.2f} s",va='center',color=ink,weight='bold',size=10.7)
    fig.text(.035,.748,'A   Direct engines and lightweight controls',size=13.5,color=ink,weight='bold')
    bars([.217,.363,.75,.364],[
        ('E','Ember / LOAD'),('C','SGLang + Foundry'),('N','SGLang / matched online'),
        ('S-decode','SGLang / decode graphs'),('S','SGLang / standard'),
        ('S-lite','SGLang / caller tokenizer'),('V','vLLM / standard'),
        ('V-lite','vLLM / caller tokenizer')],55)
    fig.text(.035,.264,'B   Ember with the same graph shapes and serving capacity',size=13.5,color=ink,weight='bold')
    bars([.217,.087,.75,.156],[('E-base','Base archive / LOAD'),('E-serial','Serial waits'),
                                    ('E-wait','Early weight wait'),('E','Full overlap')],18)
    fig.text(.035,.012,'Scales differ. Last three rows share one archive. '
             'Matched online and Foundry use the same SGLang build.',color=grey,size=10)
    for fmt in ['png','svg','pdf']:
        fig.savefig(FIG/f'{STEM}.{fmt}',dpi=175)
    plt.close(fig)


if __name__=='__main__':
    data=audit()
    RESULT.mkdir(parents=True,exist_ok=True)
    write(RESULT/'analysis.json',data)
    with (FIG/f'{STEM}.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(data['records']['E']))
        writer.writeheader()
        writer.writerows(data['records'].values())
    plot(data)
