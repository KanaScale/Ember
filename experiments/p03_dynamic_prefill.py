"""Rebuild the dynamic prefill comparison on h20, CPU only.

python -m experiments.p03_dynamic_prefill
"""
import csv
import json
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import mean

from experiments.service_curve import analyze, HORIZONS, LIMITS_MS, SECOND, WINDOW
from experiments.startup_service_report import queue_stats
from experiments.tp_turnover_report import client, read, sha

ROOT = Path(__file__).resolve().parents[1]
RUNS, RESULTS = (ROOT/'experiments'/s for s in ('runs', 'results'))
FIG = ROOT/'docs/figures'
STEM = '2026-12-13-p03-dynamic-prefill'
NOW, OLD, CLOSED = 'default-prefill-20261213', 'p03-20261213', 'p02-20261212'
# First five rows form the cross-system figure. Keep same-build ablations separate.
LABEL = {
    'E': ('Ember / Dynamic', 'Ember / Dynamic', '#00796b'),
    'F': ('Ember / Old', 'Ember / Old', '#68778b'),
    'C': ('SGLang + Foundry', 'SGLang + Foundry', '#c55b10'),
    'A': ('SGLang 1.0.0', 'SGLang 1.0.0', '#6652b6'),
    'V': ('vLLM 0.35.0', 'vLLM 0.35.0', '#2875b3'),
    'U': ('Ember · 同版不限额', 'Ember / uncapped', '#964777'),
    'H': ('Old · 延迟放行', 'Old / delayed', '#897010'),
    'K': ('Old · 减少 KV', 'Old / less KV', '#537d32'),
}
MAIN = 'EFCAV'
CURRENT = {'E': 'open-512-2000', 'U': 'open-0-0'}


def fingerprint(path, fields):
    files = read(path/'before.json')['sha256']
    return {name: next(h for p,h in files.items() if p.endswith('/'+name)) for name in fields}


def verify_env(path):
    command = read(path/'command.json')
    assert command['env']['CUDA_VISIBLE_DEVICES']=='4,5,6,7'
    assert command['cpu']==list(range(90,180))
    assert read(path/'before.json')==read(path/'after.json')
    assert read(path/'cache.json')['all_resident'] and not read(path/'cleanup.json')['remaining']


def replay():
    prior, current = [read(RESULTS/p/'analysis.json') for p in (OLD,NOW)]
    assert prior['thresholds_ms']==LIMITS_MS and list(WINDOW)==prior['window']
    assert prior['records']['F']['archive_digest']==current['archive_digest']
    series, ref = [], None
    for key,(name,_,color) in LABEL.items():
        run = CURRENT.get(key,key)
        folder = NOW if key in CURRENT else OLD
        path = RUNS/folder/run
        r = (current if key in CURRENT else prior)['records'][run]
        verify_env(path)
        if key in CURRENT:
            cfg = read(path/'config.json')
            assert ('streaming_prefill_tokens' not in cfg if key=='E' else cfg['streaming_prefill_tokens']==0)
            assert 'streaming_ttft_ms' not in cfg
            assert r['policy']['streaming_ttft_ms']==(2000 if key=='E' else 0)
        assert sha(path/'events.json')==r['files']['events.json']
        rows = read(path/'events.json')
        assert len(rows)==444 and [x['id'] for x in rows]==list(range(444))
        trace = [(x['id'],x['arrival'],x['input'],x['text_sha256']) for x in rows]
        common = fingerprint(path,['arrival-high.json','fixture.json','tokenizer.json','shards.sha256','service_curve.py'])
        assert common['service_curve.py']==sha(ROOT/'experiments/service_curve.py')
        if ref is None:
            ref = trace,common
        assert (trace,common)==ref and all(x['first']==x['tokens_ns'][0] for x in rows)
        data = analyze(rows)
        assert all(r[k]==v for k,v in data.items()) and data['total']['valid']==444
        assert all(data['inputs'][str(n)]['n']==111 for n in (128,512,1024,2048))
        pts = data['points']
        q = queue_stats(rows,r['gate_ns'])
        def done(field):
            return sorted(x['done'] for x in pts if x[field])
        def values(field):
            return [x[field] for x in pts]
        gaps = sorted((b-a)/1e6 for x in rows for a,b in zip(x['tokens_ns'],x['tokens_ns'][1:]))
        assert len(gaps)==444*127
        m = dict(ready_s=r['ready_ns']/SECOND, gate_s=r['gate_ns']/SECOND,
                 first_basic_s=data['first_good'], first_strict_s=done('strict')[0]/SECOND,
                 at_gate=q['arrived_by_gate'], expired_at_gate=q['expired_at_gate'],
                 peak_pending=q['peak_pending'], peak_inflight=r['peak_inflight'],
                 drain_s=data['drain_s'], startup_mib=r['startup_mib'], request_mib=r['request_mib'],
                 basic=data['total']['basic'], strict=data['total']['strict'],
                 strict_pct=100*data['total']['strict']/len(pts),
                 miss_ttft=sum(t>2000 for t in values('ttft_ms')),
                 miss_tpot=sum(t>30 for t in values('tpot_ms')),
                 affected=sum(t>100 for t in values('max_itl_ms')),
                 gaps_gt100=sum(t>100 for t in gaps), gap_max_ms=gaps[-1])
        for field,seq in [('ttft',values('ttft_ms')),('tpot',values('tpot_ms')),('gap',gaps)]:
            m[field+'_mean_ms'] = mean(seq)
            for n in (50,99):
                m[f'{field}_p{n}_ms'] = sorted(seq)[ceil(n*len(seq)/100)-1]
        if folder==OLD:
            assert m['gap_p99_ms']==r['gap_p99_ms'] and m['gaps_gt100']==r['gap_over_100ms']
        else:
            assert m['gap_p99_ms']==r['gaps']['itl_ms']['p99']
        for field in ('basic','strict','pending'):
            for t in HORIZONS:
                m[f'{field}_{t}s'] = data['checkpoints'][str(t)][field]
        for n,v in data['inputs'].items():
            for field in ('basic','strict'):
                m[f'{field}_len{n}'] = v[field]
        for field in ('n','basic','strict','strict_rps','basic_rps','output_tps','mean_inflight'):
            m['late_'+field]=data['late'][field]
        assert m['late_n']==171 and m['late_basic']==171
        series.append(dict(key=key,name=name,color=color,run=f'{folder}/{run}',metrics=m,
                           sha256=sha(path/'events.json'),basic=done('basic'),strict=done('strict'),
                           finished=done('valid')))
    return [x[1] for x in trace], series


def saturation():
    # P0-3 is open loop. The external C64 rows are separately sourced from P0-2.
    history = read(RESULTS/CLOSED/'analysis.json')
    current = read(RESULTS/NOW/'analysis.json')['records']
    ref, out = None, []
    for key in 'ECAVU':
        if key in CURRENT:
            folder = NOW
            runs = [CURRENT[key].replace('open','c64')+suffix for suffix in ('','-reverse')]
        else:
            folder, runs = CLOSED, ['hot-'+key.lower()+'2']
        samples = []
        for run in runs:
            p = RUNS/folder/run
            verify_env(p)
            receipt = current[run] if folder==NOW else history[run]
            stream = read(p/'stream.json')
            signature = (fingerprint(p,['long_c64.jsonl','reference-outputs.json','shards.sha256']),
                         [x['text'] for x in stream])
            if ref is None:
                ref = signature
            assert signature==ref
            report = client(p)
            r = report['summary']
            assert r['first_matches'] and r['four_matches']==4 and r['reference_matches']==128
            assert r['mean_concurrency']>63.9 and r['steady_tokens']==65536
            assert receipt['steady_tps']==r['steady_tps'] and receipt['batch_tps']==r['batch_tps']
            assert report['stream_sha256']==(receipt['files']['stream.json'] if folder==NOW else receipt['stream_sha'])
            fields = ('steady_tps','batch_tps','ttft_mean_ms','tpot_mean_ms','tpot_p99_ms','request_mib','mean_concurrency')
            samples.append(dict(run=f'{folder}/{run}',sha256=report['stream_sha256'],**{k:r[k] for k in fields}))
        out.append(dict(key=key,name=LABEL[key][0],color=LABEL[key][2],samples=samples,
                        metrics={k:mean(s[k] for s in samples) for k in fields}))
    return out


def export(arrivals, runs, c64):
    for ext,records in [('',[dict(system=s['name'],run=s['run'],**s['metrics'],events_sha256=s['sha256']) for s in runs]),
                        ('-c64',[dict(system=s['name'],**row) for s in c64 for row in s['samples']])]:
        with (FIG/(STEM+ext+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    data = dict(arrivals=arrivals, runs=runs, c64=c64)
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    assert template.count('__DATA__')==1
    (FIG/(STEM+'.html')).write_text(template.replace('__DATA__',json.dumps(data,separators=(',',':'))),encoding='utf-8')


def plots(runs):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    from bisect import bisect_right

    ink, sub, grid, teal = '#162c42', '#50647a', '#d7e1e9', LABEL['E'][2]
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'text.color':ink,
                         'axes.labelcolor':sub,'xtick.color':sub,'ytick.color':sub,
                         'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':STEM})
    active = {r['key']:r for r in runs if r['key'] in MAIN}
    metrics = {k:r['metrics'] for k,r in active.items()}
    def page(number,title):
        f = plt.figure(figsize=(14.4,8.55),facecolor='white')
        f.text(.048,.95,'EMBER    /    SERVICE EVALUATION                                     DYNAMIC PREFILL',
               size=10,weight='bold',color=teal)
        f.text(.96,.95,f'Qwen3-32B   /   H20 × 4   /   BF16   /   TP4       •       {number} / 2',color=sub,ha='right',size=10)
        f.text(.047,.889,title,weight='bold',size=21)
        return f

    def panel(f,box,heading,cap):
        x,y,w,h=box
        f.text(x,y+h+.064,heading,weight='bold',size=13.4)
        f.text(x,y+h+.031,cap,size=10.35,color=sub)
        ax=f.add_axes(box)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
        return ax

    def save(f,suffix,pdf):
        pdf.savefig(f)
        for ext in ('png','svg'):
            f.savefig(FIG/(STEM+suffix+'.'+ext),dpi=150)
        plt.close(f)

    with PdfPages(FIG/(STEM+'.pdf'),metadata={'Title':'Ember | Dynamic prefill vs. the previous version and external baselines'}) as pdf:
        f=page(1,'Service delivered from process launch')
        markers = dict(zip(MAIN,'osD^v'))
        styles={'E':'-','F':(0,(2,3)),'C':'-','A':(0,(5,3)),'V':(0,(2,2))}
        handles=[Line2D([0],[0],marker=markers[k],color=LABEL[k][2],lw=2.2,
                        linestyle=styles[k],label=LABEL[k][1],markersize=6) for k in MAIN]
        f.legend(handles=handles,ncol=5,loc='upper left',bbox_to_anchor=(.039,.872),
                 frameon=False,handlelength=2.6,columnspacing=2.1,fontsize=11.2)
        for j,(field,title,caption) in enumerate([
            ('basic','A    Basic SLO','TTFT ≤ 2 s and mean time per output token ≤ 30 ms'),
            ('strict','B    Strict SLO','Basic SLO and every inter-token gap ≤ 100 ms')]):
            ax=panel(f,[.070+j*.477,.453,.405,.255],title,caption)
            ax.set(xlim=(0,150),xticks=range(0,151,30),ylim=(-6,451),yticks=[0,100,200,300,400],
                   xlabel='Seconds from launch')
            ax.set_ylabel('Cumulative completions',labelpad=6)
            ax.grid(axis='y',color=grid,lw=.7)
            for i,k in enumerate('VACFE'):
                color=LABEL[k][2]
                xs=[t/SECOND for t in active[k][field] if t<=150*SECOND]
                ax.step([0,*xs,150],[0,*range(1,len(xs)+1),len(xs)],where='post',
                        color=color,lw=2.4 if k=='E' else 1.85,ls=styles[k],zorder=2+i)
                times=[t for t in range(15+5*i,150,30) if t>=xs[0]]
                ax.plot(times,[bisect_right(xs,t) for t in times],ls='',marker=markers[k],
                        ms=6.5,mec='white',mew=.8,color=color,zorder=9)
        tab=f.add_axes([.042,.071,.915,.289])
        tab.set(xlim=(0,1),ylim=(0,6.7))
        tab.axis('off')
        heads=[(.294,'Ready','s'),(.42,'First strict','s'),(.537,'Strict','by 60 s'),
               (.648,'Basic','by 150 s'),(.755,'Strict','by 150 s')]
        for x,a,b in heads:
            tab.text(x,6.04,a,ha='right',weight='bold',size=10.9)
            tab.text(x,5.53,b,ha='right',color=sub,size=9.7)
        tab.text(.012,5.66,'System',weight='bold',size=11)
        tab.text(.805,6.04,'Strict after drain',weight='bold',size=10.9)
        tab.text(.805,5.53,'Share of 444 requests',color=sub,size=9.7)
        for i,k in enumerate(MAIN):
            y=4.72-i
            _,name,color=LABEL[k]
            m=metrics[k]
            tab.add_patch(Rectangle((0,y-.49),1,.98,color='#e6f5f1' if not i else '#f3f6fa' if i%2==0 else 'white'))
            tab.scatter(.016,y,marker=markers[k],c=color,s=54)
            tab.text(.032,y,name,va='center',size=11,weight='bold' if not i else 'normal')
            values=[f"{m['ready_s']:.2f}",f"{m['first_strict_s']:.2f}",m['strict_60s'],m['basic_150s'],m['strict_150s']]
            for (x,*_),val in zip(heads,values):
                tab.text(x,y,str(val),ha='right',va='center',size=11.4,weight='bold' if not i else 'normal')
            for w,c in [(1,'#dae4eb'),(m['strict_pct']/100,color)]:
                tab.add_patch(Rectangle((.806,y-.115),w*.103,.23,color=c))
            tab.text(.986,y,f"{m['strict_pct']:.1f}%",ha='right',va='center',weight='bold',size=11.1)
        f.text(.048,.038,'Same 444 arrivals over 150 s. Dynamic enables deadline-aware prefill. Old predates this policy. All baselines are historical.',color=sub,size=10.4)
        save(f,'',pdf)

        f=page(2,'Streaming latency, backlog and resource use')
        f.text(.048,.848,'One replay per system   /   444 requests   /   128 output tokens per request   /   32 GiB per GPU',size=11,color=sub)
        panels=[
            ('A    Inter-token gap','P99 across 56,388 gaps  ·  ms','gap_p99_ms',340,1),
            ('B    Interrupted requests','Any gap over 100 ms  ·  out of 444','affected',444,0),
            ('C    Peak backlog','Arrived but unfinished  ·  requests','peak_pending',200,0),
            ('D    Strict completions','Arrivals in 90–150 s  ·  out of 171','late_strict',171,0),
            ('E    Output rate','Tokens emitted in 90–150 s  ·  tokens/s','late_output_tps',420,1),
            ('F    GPU memory','Peak during requests  ·  MiB per GPU','request_mib',32768,0)]
        for i,(title,cap,field,upper,dec) in enumerate(panels):
            col=i%3
            ax=panel(f,[.18+col*.271,.535-(i//3)*.385,.226,.193],title,cap)
            ax.set(xlim=(0,upper*1.32),ylim=(4.6,-.6),xticks=[],yticks=[])
            for row,k in enumerate(MAIN):
                _,name,color=LABEL[k]
                value=metrics[k][field]
                if not col:
                    ax.text(-.05,row,name,transform=ax.get_yaxis_transform(),va='center',ha='right',
                            weight='bold' if not row else 'normal',size=11)
                ax.barh(row,upper,color='#edf1f5',height=.48)
                ax.barh(row,value,color=color,height=.48)
                ax.text(upper*1.30,row,f'{value:,.{dec}f}',va='center',ha='right',
                        size=10.9,weight='bold' if not row else 'normal')
            if not i:
                ax.axvline(100,ls=(0,(3,2)),lw=1,color=ink)
                ax.text(100,4.63,'100 ms',ha='center',va='top',color=sub,size=9.3)
        f.text(.048,.068,'Each bar starts at zero. The dashed line marks the 100 ms strict limit. Panels D and E use different populations.',size=10.4,color=sub)
        f.text(.048,.038,'D follows the last 171 arrivals through completion. E counts all emitted tokens during the last 60 s, including earlier backlog.',size=10.4,color=sub)
        save(f,'-metrics',pdf)


if __name__=='__main__':
    arrivals,runs=replay()
    c64=saturation()
    FIG.mkdir(exist_ok=True,parents=True)
    export(arrivals,runs,c64)
    plots(runs)
