"""Audit the P0-3 arrival replay and the paired C64 throughput check."""
import argparse
import json
from pathlib import Path
from statistics import mean

from experiments.streaming_prefill import audit, check_default, read, SECOND, replay_ids, sha
from experiments.service_curve import analyze


def backlog(points, ready_ns, common_ns):
    queued = [p for p in points if p['arrival']<=ready_ns]
    common = [p for p in points if p['arrival']<=common_ns]
    def timing(batch):
        first = [p['arrival'] + round(p['ttft_ms']*1e6) for p in batch]
        done = [p['done'] for p in batch]
        return dict(count=len(batch), all_first_s=max(first)/SECOND,
                    all_done_s=max(done)/SECOND, drain_s=(max(done)-ready_ns)/SECOND,
                    mean_completion_s=(mean(done)-ready_ns)/SECOND)
    times = sorted((p[k],delta) for p in points for k,delta in [('arrival',1),('done',-1)])
    pending = peak = 0
    for t, delta in times:
        pending += delta
        peak = max(pending, peak)
    post = [p for p in points if p['arrival']>=30*SECOND]
    return dict(at_ready=timing(queued),common=timing(common),peak=peak,
                first_strict_s=min((p['done']/SECOND for p in points if p['strict']),default=None),
                area15_s=sum(max(0,min(15*SECOND,p['done'])-p['arrival']) for p in points)/SECOND,
                strict_after30=sum(p['strict'] for p in post), arrivals_after30=len(post),
                late_gap_ms=max((p['max_itl_ms'] for p in post), default=None),
                late_ttft_ms=mean(p['ttft_ms'] for p in post) if post else None,
                gaps_over100=sum(p['max_itl_ms']>100 for p in points))


def verify(source, controls=None):
    result = audit(source,deadlines=True,defaults=controls is not None)
    records = result['records']
    cutoffs = {}
    for name, r in records.items():
        if name.startswith('open-'):
            bound = 'bound' in name or controls is not None
            cutoffs[bound] = min(cutoffs.get(bound, r['gate_ns']), r['gate_ns'])
    result['common_cutoff_ns'] = cutoffs[True]
    for name, r in records.items():
        if name.startswith('open-'):
            assert r['gate_ns']==r['ready_ns']
            r['backlog'] = backlog(r['points'],r['gate_ns'],cutoffs['bound' in name or controls is not None])
            print(name,r['total'],r['backlog']['common'],r['schedule'])
        else:
            print(name,r['steady_tps'],r['batch_tps'],r['schedule'])
    if controls is not None:
        assert {'open-0-0','open-512-2000','c64-0-0','c64-512-2000'} <= records.keys()
        ctrl = controlled(controls, defaults=True)
        paths = [source/k for k in records] + [controls/k for k in ctrl['records']]
        stamps = [read(path/'before.json') for path in paths]
        assert all(s['commit']==stamps[0]['commit'] and s['status']==stamps[0]['status'] for s in stamps)
        assert len({sha(p/('changes.patch' if p.name.startswith('c64') else 'tracked.patch')) for p in paths})==1
        code = {p:h for p,h in stamps[0]['sha256'].items()
                if '/Ember/ember/' in p or '/Ember/benchmarks/' in p or '/runtime-v4/' in p}
        assert any(p.endswith('/ember/execution/policy.py') for p in code)
        assert all(all(s['sha256'][p]==h for p,h in code.items()) for s in stamps)
        assert all(r['policy']['batch_token_budget']==2048 for r in [*records.values(),*ctrl['records'].values()])
        result.update(default_control=ctrl,source_sha256=code)
        return result
    for mode in ('initial','bound'):
        group=[r for name,r in records.items() if ('bound' in name)==(mode=='bound')]
        assert len({r['diff'] for r in group})==1
        assert len({r['scheduler_sha'] for r in group})==1
        ctrl = controlled(source.parent/'deadline-start-20261213','-bound' if mode=='bound' else '')
        assert all(r['scheduler_sha']==group[0]['scheduler_sha'] for r in ctrl['records'].values())
        result[mode+'_control']=ctrl
    return result


def controlled(root, suffix='', *, defaults=False):
    releases = {r['id']:r for path in root.glob('*-release.json')
                if (r:=read(path)['lease'])['state']=='released'}
    original = root.parent/'p03-20261213/F'
    trace = [p for p in read(original/'result.json')['points'] if p['arrival']<30*SECOND]
    source = dict(replay_ids(original))
    profile = root.parent/'capabilities-20261213/tp-verified'
    runs = {}
    names = ['open-0-0','open-512-0','open-512-2000']
    if defaults:
        names.extend(sorted(p.name for p in root.glob('open-*-repeat') if p.is_dir()))
    for name in names:
        path = root/(name+suffix)
        _,cap,ttft,*_ = name.split('-')
        if defaults:
            policy=check_default(path, read(profile/'config.json'), int(cap), int(ttft))
        else:
            cfg = read(path/'config.json')
            assert cfg.pop('streaming_prefill_tokens',0)==int(cap)
            assert cfg.pop('streaming_ttft_ms',0)==int(ttft) and cfg==read(profile/'config.json')
        cmd=read(path/'command.json')
        claim=cmd['argv'][cmd['argv'].index('--allocation-id')+1]
        assert claim in releases and cmd['env']==read(profile/'command.json')['env']
        assert cmd['cpu']==list(range(90,180))
        before=read(path/'before.json')
        assert before==read(path/'after.json') and before['archive']==read(original/'before.json')['archive']
        assert not read(path/'cleanup.json')['remaining'] and read(path/'cache.json')['all_resident']
        r=read(path/'result.json')
        events=read(path/'events.json')
        assert r['gate_ns']==6*SECOND and r['ready_ns']<=r['gate_ns']
        assert all(t['sent']>=r['gate_ns'] for t in events)
        assert [(t['arrival'],t['input']) for t in events]==[(t['arrival'],t['input']) for t in trace]
        check=analyze(events)
        assert all(check[k]==r[k] for k in ('total','points','first_good','last_done'))
        assert r['total']['valid']==len(events)==110 and not r['id_mismatches']
        assert len(replay_ids(path))==len(trace) and all(source[k]==ids for k,ids in replay_ids(path))
        assert r['groups']==449 and not r['preemptions'] and not any(r['captures'])
        assert r['request_mib']<=32768
        assert all(x['sent']<=x['first']<=x['done'] for x in events)
        r.update(claim=claim,backlog=backlog(r['points'],r['gate_ns'],r['gate_ns']),
                 schedule=read(path/'evidence/final.json')['execution']['graph_schedule'],
                 event_sha=sha(path/'events.json'),before_sha=sha(path/'before.json'),
                 scheduler_sha=next(h for p,h in before['sha256'].items() if p.endswith('/ember/scheduling/scheduler.py')))
        if defaults:
            r['policy']=policy
        runs[name]=r
        print('gate',name,r['total'],r['backlog']['common'],r['checkpoints']['15']['strict'])
    return dict(records=runs,releases=releases)


def plot(data, out):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'font.size':10.5,'font.family':'DejaVu Sans','text.color':'#172b3e',
        'axes.labelcolor':'#273f54','xtick.color':'#425966','ytick.color':'#425966',
        'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'ember-deadline'})
    fig, (left,right)=plt.subplots(1,2,figsize=(11.8,4.8))
    fig.subplots_adjust(left=.069,right=.955,top=.729,bottom=.155,wspace=.225)
    for ax in (left,right):
        ax.set_axisbelow(True)
        ax.tick_params(axis='both',length=0,pad=6)
        ax.grid(axis='y',color='#d8e1e6',linewidth=.72)
        for side in ('top','right'):
            ax.spines[side].set_visible(False)
        for side in ('left','bottom'):
            ax.spines[side].set_color('#93a8b8')
    left.set(xlabel='Seconds since launch',ylabel='Outstanding requests',xlim=(0,18),
             xticks=range(0,19,3),ylim=(0,52),yticks=range(0,51,10))
    right.set(xlabel='Seconds since launch',ylabel='Cumulative strict SLO completions',
              xlim=(0,30),xticks=range(0,31,5),ylim=(0,76),yticks=range(0,71,10))
    left.set_title('(a)  Startup backlog',loc='left',fontweight='bold',pad=12)
    right.set_title('(b)  Requests meeting all three limits',loc='left',fontweight='bold',pad=12)
    modes=[('open-0-0','Full batch budget','#526779',(0,(1.8,1.5)),'s'),
           ('open-512-0','512-token limit','#1B6999',(0,(4,1.5)),'^'),
           ('open-512-2000','Deadline-aware limit','#c23f16','-','o')]
    left.axvline(6,color='#8b9da6',lw=1,ls='--')
    left.text(6.18,49,'Admit at 6 s',va='top',ha='left',color='#617580',fontsize=9)
    labels=[]
    controls = data['default_control'] if 'default_control' in data else data['bound_control']
    for i,(name,label,color,style,marker) in enumerate(modes):
        row=controls['records'][name]
        timeline=sorted((r[k]/SECOND,delta) for r in row['points']
                        for k,delta in [('arrival',1),('done',-1)] if r[k]<=18*SECOND)
        x,y=[0],[0]
        for t,change in timeline:
            x.append(t)
            y.append(y[-1]+change)
        left.step([*x,18],[*y,y[-1]],where='post',color=color,lw=2,ls=style,
                  marker=marker,ms=4,markevery=(3+2*i,13),label=label,alpha=.94)
        ts=sorted(r['done']/SECOND for r in row['points'] if r['strict'] and r['done']<=30*SECOND)
        count=len(ts)
        right.step([0,*ts,30],[*range(count+1),count],where='post',color=color,lw=2.1,
                   ls=style,marker=marker,ms=5,markevery=[-1],clip_on=False)
        labels.append((count,color))
    last=-5
    for count,color in sorted(labels):
        pos=max(count,last+5)
        right.text(30.4,pos,str(count),ha='left',va='center',color=color,fontweight='bold',clip_on=False)
        last=pos
    fig.legend(loc='upper center',ncol=3,frameon=False,fontsize=11.5,bbox_to_anchor=(.5,.995),
               handlelength=2.9,columnspacing=2.2)
    out.mkdir(exist_ok=True,parents=True)
    stem = '2026-12-13-default-prefill' if 'default_control' in data else '2026-12-13-deadline-prefill'
    for ext in ('svg','pdf','png'):
        fig.savefig(out/(stem+'.'+ext),dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--plot',action='store_true')
    p.add_argument('--default-controls',type=Path,help='Audit implicit defaults using this 6 s gate replay')
    args=p.parse_args()
    if args.plot:
        plot(read(args.source),args.output)
    else:
        data=verify(args.source, args.default_controls)
        args.output.mkdir(exist_ok=True,parents=True)
        (args.output/'analysis.json').write_text(json.dumps(data,indent=2)+'\n')
