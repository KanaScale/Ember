"""Recompute the paired backlog experiments on h20 from events and receipts."""
from pathlib import Path
import csv
import json

from experiments.arrival_rate import rescale, summarize
from experiments.arrival_rate_report import metrics
from experiments.streaming_prefill import read, replay_ids, sha
from experiments.tp_turnover_report import client, tokens

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'experiments/runs'
SRC = RUNS/'backlog-20261213'
REF = RUNS/'default-prefill-20261213'
OUT = ROOT/'experiments/results'/SRC.name
FIG = ROOT/'docs/figures'
STEM = '2026-12-13-backlog'


def inspect(path,leases):
    name=path.name.split('-')
    c64=name[0]=='c64'
    active=name[1]=='new'
    base=REF/('c64-512-2000' if c64 else 'open-512-2000')
    ref=read(base/'before.json')
    stamp=read(path/'before.json')
    assert stamp==read(path/'after.json') and stamp['archive']==ref['archive']
    assert stamp['commit']==ref['commit']
    assert read(path/'cache.json')['all_resident'] and not read(path/'cleanup.json')['remaining']
    cfg=read(path/'config.json')
    assert cfg.pop('recover_backlog',False)==active and cfg==read(base/'config.json')
    cmd=read(path/'command.json')
    ids=cmd['env']['CUDA_VISIBLE_DEVICES']
    assert ids in ('0,1,2,3','4,5,6,7')
    assert cmd['cpu']==list(range(90) if ids.startswith('0') else range(90,180))
    env=cmd['env'].copy()
    if ids.startswith('0') and not c64:
        for k in ('TORCH_EXTENSIONS_DIR','TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR'):
            assert '/cache0/' in env.pop(k)
    assert env==dict(read(base/'command.json')['env'],CUDA_VISIBLE_DEVICES=ids)
    claim=cmd['argv'][cmd['argv'].index('--allocation-id')+1]
    assert leases[claim]['state']=='released' and leases[claim]['gpu_ids']==ids.split(',')
    if c64 and ids.startswith('0'):
        assert all('/cache0/' in s for s in (SRC/leases[claim]['cache']).read_text().splitlines())
    f=read(path/'evidence/final.json')['execution']
    e=read(base/'evidence/final.json')['execution']
    policy=f['scheduling_policy']
    assert policy==dict(e['scheduling_policy'],recover_backlog=active)
    assert f['memory_budget']['kv_group_limit']==449 and not f['kv_preemptions']
    assert len(f['rank_final'])==4
    assert all(not r['cuda_capture_calls'] and r['prefill_graphs']['graphs']==22 for r in f['rank_final'])
    for r,old in zip(f['rank_startup'],e['rank_startup'],strict=True):
        assert r['stages']['optimizations']==old['stages']['optimizations']
    graph=f['graph_schedule']
    rec=dict(name=path.name,active=active,gpus=ids,lease=claim,
             version=stamp['commit'],diff=sha(path/('changes.patch' if c64 else 'tracked.patch')),
             scheduler=stamp['sha256'][str(ROOT/'ember/scheduling/scheduler.py')],
             before_sha=sha(path/'before.json'),preemptions=f['kv_preemptions'],
             drain_steps=graph.get('drain_steps',0),capped_steps=graph.get('streaming_steps',0),
             relaxed_steps=graph.get('deadline_steps',0),mixed=f['rank_final'][0]['mixed_forward_batches'])
    if c64:
        v=client(path)
        r=v['summary']
        assert r['first_matches'] and r['four_matches']==4 and r['reference_matches']==128
        assert tokens(path)==tokens(base) and r['mean_concurrency']>63.9
        rec.update(ready_s=r['ready'],steady_tps=r['steady_tps'],batch_tps=r['batch_tps'],
                   window_inflight=r['mean_concurrency'],request_mib=r['request_mib'],
                   events_sha=v['stream_sha256'],segments=[x['tps'] for x in v['parts']])
    else:
        sec=int(name[0])
        rows=read(path/'events.json')
        trace=rescale(read(base/'events.json'),sec)
        cols=('id','arrival','input','text_sha256')
        assert [[r[k] for k in cols] for r in rows]==[[r[k] for k in cols] for r in trace]
        assert replay_ids(path)==replay_ids(base)
        data=summarize(rows,sec)
        result=read(path/'result.json')
        assert data['total']['valid']==444 and not result['id_mismatches']
        assert all(v==result[k] for k,v in data.items())
        rec.update(metrics(rows,data,result,graph))
        pts=data['points']
        active_rows = [p for p in pts if p['arrival']>=30*10**9]
        rec.update(after30=len(active_rows),after30_strict=sum(p['strict'] for p in active_rows),
                   after30_miss_ttft=sum(p['ttft_ms']>2000 for p in active_rows),
                   after30_miss_tpot=sum(p['tpot_ms']>30 for p in active_rows),
                   after30_miss_itl=sum(p['max_itl_ms']>100 for p in active_rows),
                   tail_tpot_ms=sum(x['tpot_ms'] for x in pts[-171:])/171,
                   tail_ttft_ms=sum(x['ttft_ms'] for x in pts[-171:])/171)
        rec.update(offered_rps=444/sec,events_sha=sha(path/'events.json'))
    assert rec['request_mib']<=32768
    return rec, stamp


def audit():
    leases={}
    for path in SRC.glob('*-release.json'):
        lease=read(path)['lease']
        cache=path.with_name(path.name.replace('-release.json','-cache.txt'))
        if cache.exists():
            lease['cache']=cache.name
        leases[lease['id']]=lease
    records,identity={},{}
    for p in sorted(SRC.iterdir()):
        if not p.is_dir():
            continue
        rec,s=inspect(p,leases)
        key=rec['scheduler']
        shared={k:v for k,v in s['sha256'].items()
                if '/Ember/ember/' in k or '/Ember/benchmarks/' in k or '/runtime-v4/' in k}
        value=(rec['diff'],s['status'],shared)
        assert identity.setdefault(key,value)==value
        records[p.name]=rec
    for k,r in records.items():
        peer=records[k.replace('-new','-base') if r['active'] else k.replace('-base','-new')]
        assert all(r[f]==peer[f] for f in ('scheduler','diff','gpus','lease'))
        if not k.startswith('c64'):
            assert read(SRC/k/'arrival.json')==read(SRC/peer['name']/'arrival.json')
    return dict(records=records,leases=leases,code={k:v[2] for k,v in identity.items()})



def plot(records):
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    ink,muted,teal = '#122d41','#50667a','#00796b'
    cmap=LinearSegmentedColormap.from_list('passes',['#eef2f5','#9bd5c8',teal])
    mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none',
                         'svg.hashsalt':STEM,'font.size':10.5,'text.color':ink})
    fig=plt.figure(figsize=(14,8.4),facecolor='white')
    fig.text(.044,.947,'EMBER     /     BACKLOG RECOVERY',color=teal,weight='bold')
    fig.text(.957,.947,'Qwen3-32B    /    4 × H20    /    TP4    /    32 GiB per GPU',ha='right',color=muted)
    fig.text(.043,.88,'When do arriving requests meet the strict SLO?',size=21,weight='bold')
    fig.text(.045,.832,'Each cell shows the pass rate for requests arriving in that time interval. The right column counts all successful requests out of 444.',color=muted,size=11)
    for panel,sec in enumerate((100,75)):
        x,y=.045,.507-panel*.344
        fig.text(x,y+.249,f'{"AB"[panel]}    {444/sec:.2f} requests/s',size=13,weight='bold')
        ax=fig.add_axes([x,y,.91,.228])
        ax.set(xlim=(-2.65,11.45),ylim=(-.1,5.08))
        ax.axis('off')
        for j in range(10):
            ax.text(j+.5,4.54,f'{j*sec/10:g}–{(j+1)*sec/10:g}',size=9.3,ha='center',color=muted)
        ax.text(-2.63,4.54,'GPU    /    Policy',size=10,color=muted)
        ax.text(10.88,4.54,'Total',ha='center',weight='bold')
        for row in range(4):
            enabled=row%2==1
            name=f"{sec}-{'new' if enabled else 'base'}-paced"+('-check' if row>=2 else '')
            r=records[name]
            pts=read(SRC/name/'result.json')['points']
            dy=3-row
            color=teal if enabled else ink
            ax.text(-2.63,dy+.5,'0–3' if r['gpus'][0]=='0' else '4–7',va='center',color=muted)
            ax.text(-2,dy+.5,'Paced' if enabled else 'Dynamic',va='center',color=color,weight='bold')
            ax.text(10.88,dy+.5,str(r['strict']),ha='center',va='center',weight='bold',color=color,size=13)
            for j in range(10):
                cohort=[p['strict'] for p in pts if j*sec*10**8<=p['arrival']<(j+1)*sec*10**8]
                q=sum(cohort)/len(cohort)
                ax.add_patch(Rectangle((j+.018,dy+.044),.964,.912,color=cmap(q),lw=0))
                ax.text(j+.5,dy+.5,f'{q:.0%}',ha='center',va='center',
                        color='white' if q>.73 else ink,size=10.3)
        ax.plot([-2.63,11.3],[2,2],color='#c2d2dc',lw=.8)
        fig.text(.533,y-.027,'Planned arrival time since launch (s)',ha='center',color=muted,size=10)
    fig.text(.045,.074,'Dynamic = current dynamic prefill. Paced = dynamic prefill with bounded decode-only steps during backlog recovery.',color=muted)
    fig.text(.045,.041,'Each pair uses the same GPUs, prompts and arrival times. Second pair reverses run order. TTFT ≤ 2 s, mean TPOT ≤ 30 ms, maximum gap ≤ 100 ms.',color=muted)
    for ext in ('png','svg','pdf'):
        fig.savefig(FIG/(STEM+'.'+ext),dpi=150)


if __name__=='__main__':
    data=audit()
    OUT.mkdir(exist_ok=True,parents=True)
    rows=list(data['records'].values())
    plot(data['records'])
    (OUT/'analysis.json').write_text(json.dumps(data,indent=2)+'\n')
    keys=list(dict.fromkeys(k for row in rows for k in row if k!='segments'))
    with (FIG/(STEM+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r['name'],r.get('strict'),r.get('steady_tps',r.get('wall_tps')),r['drain_steps'])
