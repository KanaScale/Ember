"""Recompute the fixed-context LOAD curve from rank-local CUDA events."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

from experiments.decode_curve import BASELINE, CONTEXTS, cases


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def summarize(events):
    ranks = sorted(events['ranks'], key=lambda r:r['rank'])
    assert [r['rank'] for r in ranks] == list(range(4))
    order = cases()
    assert all(len(r['samples']) == len(order) for r in ranks)
    rows = []
    for i,(live,bucket) in enumerate(order):
        samples = [r['samples'][i] for r in ranks]
        for sample in samples:
            assert (sample['live'],sample['bucket']) == (live,bucket)
            assert sample['output'] == [events['expected']]*live
            assert len(sample['ms']) == 8 and all(math.isfinite(t) and t>0 for t in sample['ms'])
        # No clock arithmetic across GPUs. Aggregate the four local durations.
        slowest = [max(step) for step in zip(*(r['ms'] for r in samples))]
        rows.append(dict(live=live,bucket=bucket,ms=median(slowest),
                         min_ms=min(slowest),max_ms=max(slowest),order=i+1))
    return sorted(rows,key=lambda r:(r['live'],r['bucket']))


def paired(rows):
    times = {(r['live'],r['bucket']):r['ms'] for r in rows}
    pairs = []
    for live,old,new in [(20,32,20),(22,32,24),(36,64,36),(53,64,56),(53,64,53),(22,24,22)]:
        before,after = times[live,old],times[live,new]
        pairs.append(dict(live=live,old=old,new=new,before_ms=before,after_ms=after,
                          saved_ms=before-after,saved_pct=(1-after/before)*100))
    return pairs


def plot(rows, pairs, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ink,sub,grid,teal,orange = '#142D3D','#526B7C','#DDE6EA','#007B78','#BC502C'
    fig,(ax,bars) = plt.subplots(1,2,figsize=(13.6,5.5),gridspec_kw={'width_ratios':[2.35,1]})
    fig.subplots_adjust(left=.065,right=.96,bottom=.19,top=.76,wspace=.32)
    fig.text(.035,.905,'Decode time across 64 graph sizes',fontsize=21,weight='bold',color=ink)
    fig.text(.035,.843,'Qwen3-32B BF16    /    H20  TP4    /    2,560 tokens per active row    /    Foundry LOAD',fontsize=11,color=sub)
    exact = {r['live']:r['ms'] for r in rows if r['live']==r['bucket']}
    for axis in (ax,bars):
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0,labelcolor=sub,pad=7)
        axis.set_axisbelow(True)
    ax.set(xlim=(.5,65),ylim=(7,16.35),xticks=[1,8,16,24,32,40,48,56,64],yticks=range(8,17,2))
    ax.grid(axis='y',color=grid,lw=.8)
    ax.set_xlabel('Active rows = graph size',color=sub,labelpad=10)
    ax.set_title('Full graphs   /   ms per replay',loc='left',fontsize=12,color=ink,weight='bold',pad=12)
    ax.plot(list(exact),list(exact.values()),color=teal,marker='o',ms=3.6,lw=2)
    for n,dx,dy in [(16,0,-21),(39,0,-21),(41,-9,15),(48,3,-21),(49,-6,15),(64,-10,-21)]:
        ax.annotate(f'B{n}',(n,exact[n]),xytext=(dx,dy),textcoords='offset points',
                    ha='center',color=ink,fontsize=10,weight='bold')
    bars.set_title('Saved at fixed load   /   ms',loc='left',fontsize=12,color=ink,weight='bold',pad=12)
    bars.set_xlim(-.13,3.9)
    bars.set_xticks([0,1,2,3])
    bars.axvline(0,color=sub,lw=.8)
    bars.grid(axis='x',color=grid,lw=.8)
    bars.set_yticks(range(len(pairs)),[f"B{p['live']}    {p['old']} → {p['new']}" for p in pairs])
    bars.invert_yaxis()
    for i,p in enumerate(pairs):
        gain=p['saved_ms']
        bars.barh(i,gain,height=.5,color=teal if gain>0 else orange)
        bars.text(max(0,gain)+.08,i,f'{gain:+.3f}',va='center',color=ink,fontsize=10)
    bars.set_xlabel('Live rows     Old → new graph',color=sub,labelpad=10)
    fig.text(.035,.032,'CUDA events around replay only. Median of eight steps, taking the longest rank duration per step.',color=sub,fontsize=9)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def evidence(root, phases):
    out=dict(release=read(root/'release.json')['lease'])
    assert out['release']['state']=='released'
    for phase in phases:
        path=root/phase
        info=read(path/'summary.json')
        meta=read(path/'before.json')
        assert info['passed'] and meta==read(path/'after.json') and not read(path/'cleanup.json')['remaining']
        assert len(info['graph_checks'])==4 and all([g['batch'] for g in r['graphs']]==list(range(1,65))
                                                 for r in info['graph_checks'])
        out[phase]=dict(commit=meta['commit'],diff=digest(path/'changes.patch'),cost=read(path/'cost.json'),
                        archive=read(path/'archive.json')['complete.json'],
                        files={f:digest(path/f) for f in ('config.json','command.json','summary.json',
                            'before.json','after.json','memory.jsonl','allocation.json','cleanup.json')})
        if phase!='save':
            assert all(not r['capture_calls'] and not r['cuda_capture_calls'] for r in info['rank_startup'])
            assert meta['archive']==read(path/'archive.json')
            out['optimizations']=info['rank_startup'][0]['stages']['optimizations']
            out['sources']={k:v for k,v in meta['sha256'].items() if k.endswith(
                ('decode_curve.py','decode_diagnosis.py','libfoundry_ops.so','libcuda_hook.so','libember_transfer.so'))}
    return out


def export(root, out, rows, stem):
    folder=Path('experiments/results')/root.name
    folder.mkdir(exist_ok=True)
    (folder/'analysis.json').write_text(json.dumps(out,indent=2))
    with stem.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator=chr(10))
        writer.writeheader()
        writer.writerows(rows)


def report(root):
    source=root/'load/events.json'
    events=read(source)
    rows=summarize(events)
    pairs=paired(rows)
    out=evidence(root, ('save','load'))
    out.update(length=events['length'],budget=events['budget'],rows=rows,paired=pairs,
               events_sha256=digest(source))
    assert out['load']['archive']==out['save']['archive']
    stem=Path('docs/figures/2026-12-13-decode-curve')
    export(root,out,rows,stem)
    plot(rows,pairs,stem.with_suffix('.png'))
    for p in pairs:
        print(p)


def plot_contexts(curves, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,6))
    fig.subplots_adjust(left=.08,right=.965,bottom=.19,top=.81)
    ink,sub='#142D3D','#526B7C'
    fig.text(.05,.913,'Decode replay time by context length',color=ink,fontsize=20,weight='bold')
    fig.text(.05,.855,'Qwen3-32B BF16    /    H20  TP4    /    Foundry LOAD    /    ms per full graph',color=sub,fontsize=11)
    ax.set(xlim=(.5,65),ylim=(7,18.4),xticks=[1,8,16,24,32,39,41,48,56,64],yticks=range(8,19,2))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelcolor=sub,pad=7)
    ax.grid(axis='y',color='#DDE6EA',lw=.8)
    for a,b in [(39,41),(48,49)]:
        ax.axvspan(a,b,color='#EDF1F4',zorder=0)
    for (length,data),color in zip(curves.items(),['#4766B3','#008375','#AB6520','#9B4279']):
        full=[r for r in data['rows'] if r['live']==r['bucket']]
        ax.plot([r['live'] for r in full],[r['ms'] for r in full],label=f'{length:,} tokens',
                marker='o',ms=3,lw=1.8,color=color)
    ax.legend(loc='upper left',ncol=2,frameon=False,labelcolor=ink)
    ax.set_xlabel('Active rows = graph size',color=sub,labelpad=10)
    fig.text(.05,.037,'Median of eight replays per point, using the longest rank duration at each step. Shading marks B39–41 and B48–49.',color=sub,fontsize=9)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def context_report(root):
    base=root.parent/BASELINE
    old,new=base/'load',root/'contexts'
    out=evidence(root, ('contexts',))
    out['baseline']=ref=evidence(base, ('save','load'))
    assert ref['load']['archive']==ref['save']['archive']==out['contexts']['archive']
    assert ref['optimizations']==out['optimizations']
    assert read(old/'config.json')==read(new/'config.json')
    a,b=[read(p/'command.json') for p in (old,new)]
    assert a['env']==b['env'] and a['cpu']==b['cpu'] and a['argv'][:-2]==b['argv'][:-2]
    a,b=[read(p/'before.json') for p in (old,new)]
    assert a['archive']==b['archive'] and a['commit']==b['commit']
    for name,value in a['sha256'].items():
        if Path(name) not in (old/'command.json',old/'config.json',Path(__file__).with_name('decode_curve.py')):
            assert b['sha256'][name]==value,name
    history=read(new/'events-4096.json')
    out['curves']=curves={}
    combined=[]
    for length in sorted((*CONTEXTS,2560)):
        source=old/'events.json' if length==2560 else new/f'events-{length}.json'
        e=read(source)
        assert e['length']==length and e['prompt_sha256']==history['prompt_sha256']
        if length!=2560:
            assert len(e['tokens'])==length and e['tokens']==history['tokens'][:length]
            assert all(r['expected']==e['expected'] for r in e['ranks'])
        else:
            assert e['expected']==history['tokens'][length]
        rows=summarize(e)
        t={r['live']:r['ms'] for r in rows if r['live']==r['bucket']}
        jumps={n:t[n]-t[n-1] for n in (40,41,49)}
        slopes={f'{i}-{j}':(t[j]-t[i])/(j-i) for i,j in [(33,39),(41,48),(49,64),(49,62)]}
        curves[length]=dict(rows=rows,paired=paired(rows),jump_ms=jumps,ms_per_row=slopes,
                            expected=e['expected'],events_sha256=digest(source))
        combined.extend(dict(length=length,**r) for r in rows)
        print(length,jumps,slopes)
    stem=Path('docs/figures/2026-12-14-decode-context')
    export(root,out,combined,stem)
    plot_contexts(curves,stem.with_suffix('.png'))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--contexts',action='store_true')
    if parser.parse_args().contexts:
        context_report(Path('experiments/runs/decode-context-20261214').absolute())
    else:
        report(Path('experiments/runs')/BASELINE)
