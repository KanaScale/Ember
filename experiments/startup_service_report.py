"""Validate the P0-3 run directory. Export per-request points and paper figures.

python -m experiments.startup_service_report experiments/runs/p03-20261213 experiments/results/p03-20261213
python -m experiments.startup_service_report --plot analysis.json figure_directory
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

from experiments.service_curve import analyze, SECOND, LIMITS_MS, HORIZONS, WINDOW

TAGS = 'FCAVHK'
NAMES = {'F':'Ember', 'C':'SGLang + Foundry', 'A':'SGLang', 'V':'vLLM',
         'H':'Ember · delayed admission', 'K':'Ember · 800 MiB less KV'}


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def times(r, kind='basic'):
    return sorted(row['done'] for row in r['points'] if row[kind])


def lead(a, b, kind='basic'):
    # A return to equality counts only after a positive lead, including ties
    # at exactly the same timestamp. Never extrapolate past the last horizon.
    delta = Counter(times(a,kind))
    delta.subtract(times(b,kind))
    gap = largest = 0
    began = caught = None
    for ns in sorted(delta):
        if ns > HORIZONS[-1]*SECOND:
            break
        gap += delta[ns]
        if gap > largest:
            largest = gap
        if gap > 0 and began is None:
            began = ns/SECOND
        if gap <= 0 and began is not None and caught is None:
            caught = ns/SECOND
    return dict(first_lead=began, first_catchup=caught, largest=largest, final=gap)


def queue_stats(rows, gate):
    # Separate requests already impossible when the gate opens from later misses.
    intervals = sorted([(r['arrival'],1) for r in rows]+[(r['done'],-1) for r in rows])
    peak = active = 0
    cleared = None
    for ns, delta in intervals:
        active += delta
        peak = max(active, peak)
        if ns >= gate and active==0 and cleared is None:
            cleared = ns/SECOND
    return dict(peak_pending=peak, first_empty_s=cleared,
                arrived_by_gate=sum(r['arrival'] <= gate for r in rows),
                expired_at_gate=sum(r['arrival']+2*SECOND < gate for r in rows),
                initially_queued_done_s=max((r['done']/SECOND for r in rows if r['arrival']<=gate), default=None))


def evidence(root, out):
    refs, records = {}, {}
    for release in root.glob('*-release.json'):
        r = load(release)['lease']
        assert r['state']=='released'
        refs[r['id']] = {k:r[k] for k in ('state','gpu_ids','start','end')}
    schedule = None
    code = None
    artifacts = ('events.json','before.json','after.json','command.json','cache.json','versions.json',
                 'tracked.patch','server.log','allocation.json','cleanup.json','clock.json','memory.jsonl')
    for tag in TAGS:
        path = root/tag
        r = load(path/'result.json')
        rows = load(path/'events.json')
        before = load(path/'before.json')
        command = load(path/'command.json')
        v = load(path/'versions.json')
        clock = load(path/'clock.json')
        alloc = load(path/'allocation.json')
        assert load(path/'after.json') == before and load(path/'cache.json')['all_resident']
        assert load(path/'cleanup.json') == dict(remaining=[], errors=[])
        assert r['ready_ns']==clock['ready_ns'] and r['gate_ns']==clock['gate_ns']
        assert command['cpu']==list(range(90,180)) and command['env']['CUDA_VISIBLE_DEVICES']=='4,5,6,7'
        assert all(row['sent'] >= r['gate_ns'] for row in rows)
        assert r['request_mib']<=32768 and r['startup_mib']<=32768
        for k, value in analyze(rows).items():
            assert value==r[k], (tag,k)
        trace = [(x['id'],x['arrival'],x['input']) for x in rows]
        assert len(trace)==444 and [x[0] for x in trace]==list(range(444))
        if schedule is None:
            schedule = trace
        assert schedule==trace
        hashes = before['sha256']
        shared = {p:h for p,h in hashes.items() if any(s in p for s in (
            '/Ember/ember/', '/Ember/benchmarks/', '/runtime-v4/foundry/', '/comparison-v2-20261208/',
            '/experiments/service_curve.py', '/experiments/startup_service.py', '/experiments/external_startup.py',
            '/p02-20261212/shards.sha256', '/p02-20261212/Qwen3-32B/'))}
        if code is None:
            code = shared
        assert code==shared
        claim, = [l['id'] for l in alloc['my_allocations'] if l['id'] in refs
                  and l['state']=='active' and set(l['active_gpu_ids'])==set('4567')]
        log = (path/'server.log').read_text(errors='replace')
        r.update(name=NAMES[tag], claim=claim, commit=before['commit'], command=command,
                 version={k:v[k] for k in ('torch','transformers','sglang','vllm','flashinfer-python','foundry-core') if k in v},
                 files={f:sha(path/f) for f in artifacts}, **queue_stats(rows,r['gate_ns']))
        if 'archive' in before:
            r['archive_digest'] = hashlib.sha256(json.dumps(before['archive'],sort_keys=True).encode()).hexdigest()
        if tag in 'FHK':
            r['config'] = load(path/'config.json')
            assert not r['id_mismatches'] and r['captures']==[0]*4
            assert r['groups']==(424 if tag=='K' else 449)
            assert r['preemptions']==0
            e = load(path/'evidence/final.json')['execution']
            assert e['kv_preemptions']==r['preemptions'] and len(e['rank_final'])==4
            r['kv_group_bytes']=e['rank_startup'][0]['kv_residency']['group_bytes']
            r['peak_kv_mib']=max(x['kv_residency']['peak_resident_bytes'] for x in e['rank_final'])/2**20
            assert r['peak_kv_mib']<=r['groups']*r['kv_group_bytes']/2**20
        if tag=='C':
            restores = re.findall(r'TP(\d) PID\d+\].*?\[Foundry\] Loaded (\d+) SGLang graphs',log)
            assert sorted(restores)==[(str(i),'7') for i in range(4)]
        if tag in 'ACV':
            r['preemption_lines']=[s[:220] for s in log.splitlines()
                                   if re.search(r'retract|preempt',s,re.I) and 'server_args=' not in s][:6]
        if tag in 'AC':
            r['kv_capacity']=list(map(int,re.findall(r'KV Cache is allocated.*?#tokens: (\d+)',log)))
        if tag=='V':
            r['kv_capacity']=re.findall(r'GPU KV cache size: ([0-9,]+) tokens',log)
        # The first visible content and token usage refer to the same SSE update.
        assert all(a['sent']<=b['sent'] for a,b in zip(rows,rows[1:]))
        peak=active=0
        for t,step in sorted((x[k],v) for x in rows for k,v in [('sent',1),('done',-1)]):
            active+=step
            peak=max(peak,active)
        assert peak<=64
        r['peak_inflight']=peak
        assert [x['tokens_ns'][0] for x in rows]==[x['first'] for x in rows]
        if tag=='F':
            text_hashes = [x['text_sha256'] for x in rows]
        r['vs_ember_text_mismatches']=[x['id'] for x in rows if x['text_sha256']!=text_hashes[x['id']]]
        r['miss_ttft']=sum(x['ttft_ms']>LIMITS_MS['ttft'] for x in r['points'])
        r['miss_tpot']=sum(x['tpot_ms']>LIMITS_MS['tpot'] for x in r['points'])
        gaps=sorted(b-a for x in rows for a,b in zip(x['tokens_ns'],x['tokens_ns'][1:]))
        r['gap_over_100ms']=sum(g>100_000_000 for g in gaps)
        r['gap_p99_ms']=gaps[int(.99*len(gaps))]/1e6
        r['miss_gap']=sum(x['max_itl_ms']>LIMITS_MS['max_itl'] for x in r['points'])
        records[tag] = r
    assert all(not r['vs_ember_text_mismatches'] for r in records.values())
    assert len({r['files']['tracked.patch'] for r in records.values()})==1
    assert len({records[k]['archive_digest'] for k in 'FHK'})==1
    assert records['F']['config']==records['H']['config']
    assert records['K']['config']==dict(records['F']['config'],load_device_memory_budget_mib=31208)
    assert records['H']['gate_ns']==records['C']['ready_ns']
    for k in 'FHK':
        assert records[k]['optimizations']==records['F']['optimizations']
    for k in TAGS:
        print(k, records[k]['total'], records[k]['checkpoints']['150'], records[k]['late']['basic_rps'])
    leads = {kind:{k:lead(records['F'],records[k],kind) for k in TAGS[1:]} for kind in ('basic','strict')}
    data = dict(records=records, claims=refs, leads=leads, window=WINDOW, horizons=HORIZONS,
                thresholds_ms=LIMITS_MS, common_hashes=code)
    out.mkdir(exist_ok=True,parents=True)
    (out/'analysis.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
    with ZipFile(out/'events.zip','w',compression=ZIP_DEFLATED) as z:
        for tag in TAGS:
            for name in ('events.json','clock.json','command.json','cache.json','cleanup.json','before.json',
                         'after.json','versions.json','result.json','allocation.json'):
                z.write(root/tag/name,tag+'/'+name)
        for leaf in ('*-claim.json','*-release.json'):
            for p in root.glob(leaf):
                z.write(p,p.name)
    return data


def interactive(data,out):
    names = [NAMES[k] for k in 'FCAV']+['Ember 延迟放行','Ember 减少 KV']
    payload=[]
    for k,name in zip(TAGS,names):
        r=data['records'][k]
        obj={'name':name, 'gate':r['gate_ns']/SECOND,
             'ends':sorted(x['done']/SECOND for x in r['points']),
             'pass':[[t/SECOND for t in times(r,m)] for m in ('basic','strict')]}
        if k=='F':
            obj['arrival']=[x['arrival']/SECOND for x in r['points']]
        payload.append(obj)
    template = Path(__file__).with_name('startup_service.html').read_text(encoding='utf-8')
    text = template.replace('__POINTS__',json.dumps(payload,ensure_ascii=False,separators=(',',':')))
    (out/'2026-12-13-p03-service.html').write_text(text,encoding='utf-8')


def figure(data,out):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.lines import Line2D

    mpl.rcParams.update({'font.size':10.5, 'font.family':'DejaVu Sans', 'text.color':'#172834',
                         'axes.labelcolor':'#203647', 'xtick.color':'#3d5362','ytick.color':'#3d5362',
                         'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'ember-p03'})
    records=data['records']
    styles={'F':('#C6421B','-',2.35),'C':('#174C85',(0,(5,2)),2),
            'A':('#06836B',(0,(3,1.3)),1.95),'V':('#7745A1',(0,(1,1.35)),2.0)}
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.7))
    fig.subplots_adjust(left=.078,right=.98,bottom=.16,top=.722,wspace=.19)
    markers = dict(F='o',C='s',A='^',V='D')
    legend=[Line2D([],[],color=c,ls=ls,lw=lw,label=NAMES[k],marker=markers[k],markersize=5)
            for k,(c,ls,lw) in styles.items()]
    fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,.994),frameon=False,
               ncol=4,fontsize=11.5,columnspacing=2.8,handlelength=2.7,handletextpad=.65)
    for ax,metric,title,note in zip(axes,('basic','strict'),
            ('(a)  First token and generation speed','(b)  With a limit on stalls'),
            ('TTFT ≤ 2 s  ·  TPOT ≤ 30 ms','Same limits  ·  longest token gap ≤ 100 ms')):
        ax.text(0,1.155,title,ha='left',fontsize=12.2,fontweight='bold',transform=ax.transAxes)
        ax.text(0,1.055,note,ha='left',color='#405668',transform=ax.transAxes)
        limit=max(r['checkpoints']['150'][metric] for k,r in records.items() if k in styles)
        ax.set(xlim=(0,150),ylim=(0,max(5,limit*1.08)),xticks=range(0,151,30))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True,steps=[1,2,2.5,5,10]))
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#D7E0E6',linewidth=.72)
        ax.tick_params(axis='both',length=0,pad=6)
        for side in ('top','right'):
            ax.spines[side].set_visible(False)
        for side in ('left','bottom'):
            ax.spines[side].set_color('#9BAFBF')
        ax.set_xlabel('Seconds since launch',labelpad=7)
        for k in 'CAVF':
            color,ls,lw=styles[k]
            x=[t/SECOND for t in times(records[k],metric) if t<=150*SECOND]
            ax.step([0,*x,150],[*range(len(x)+1),len(x)],where='post',lw=lw,color=color,ls=ls)
            marks=[t for t in range(12+list(styles).index(k)*6,150,24) if x and t>=x[0]]
            ax.scatter(marks,[sum(t>=v for v in x) for t in marks],marker=markers[k],
                       s=25,color=color,edgecolor='white',linewidth=.45,zorder=4)
            ax.scatter(150,len(x),s=22,marker=markers[k],color=color,clip_on=False,zorder=4)
    axes[0].set_ylabel('Cumulative SLO-compliant completions',labelpad=8)
    out.mkdir(parents=True,exist_ok=True)
    interactive(data,out)
    for suffix in ('pdf','svg','png'):
        fig.savefig(out/('2026-12-13-p03-service.'+suffix),dpi=180,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--plot',action='store_true',help='Render an existing analysis.json with Matplotlib')
    args=p.parse_args()
    if args.plot:
        figure(load(args.source),args.output)
    else:
        evidence(args.source,args.output)
