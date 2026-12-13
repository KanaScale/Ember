"""Compare underfilled mixed steps on the P0-3 arrival replay and saturated C64 LOAD."""
import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

from experiments.service_curve import analyze, SECOND
from experiments.tp_turnover_report import client, read, sha, tokens


def c64(path, claim, limit=None, ttft_ms=None, recover_backlog=False):
    from experiments import external_startup as b
    from experiments.startup_service import PROFILE
    b.run(argparse.Namespace(arm='F',claim=claim,name=path.absolute(),save=False,check=False,probe=False,
                             cold=False,ember_profile=PROFILE,streaming_prefill_tokens=limit,
                             streaming_ttft_ms=ttft_ms, recover_backlog=recover_backlog))
    assert tokens(path)==tokens(PROFILE)


def stats(values):
    if not values:
        return dict(n=0)
    s = sorted(values)
    return dict(n=len(s), mean=mean(s), p50=median(s), p99=s[ceil(.99*len(s))-1], maximum=s[-1])


def replay_ids(path):
    return sorted((r['prompt_sha256'], r['token_ids']) for r in read(path/'evidence/tokens.json'))


def gaps(path):
    events = read(path/'events.json')
    rank = read(path/'evidence/tokens.json')
    published = {x['text_sha256']:x['perf_ns'] for x in rank}
    assert len(published)==len(rank)==len(events)==444
    gaps_ms, deltas, worst, slow, server_slow = [], [], [], [], 0
    isolated = {n:[] for n in (128,512,1024,2048)}
    overlaps = Counter()
    start = read(path/'clock.json')['start']
    firsts = sorted((x['first'],x['id']) for x in events)
    for x in events:
        ticks, stamps = x['tokens_ns'], published[x['text_sha256']]
        assert len(ticks)==len(stamps)==128 and min(start+t-s for t,s in zip(ticks,stamps)) >= 0
        worst.append(max(b-a for a,b in zip(ticks,ticks[1:]))/1e6)
        for i,(a,b) in enumerate(zip(ticks,ticks[1:])):
            gap = (b-a)/1e6
            host = (stamps[i+1]-stamps[i])/1e6
            gaps_ms.append(gap)
            server_slow += host>100
            j = bisect_right(firsts, (b-3_000_000,-1))
            near = j<len(firsts) and firsts[j][0]<=b+3_000_000
            if gap>100 or near:
                # A pending first token is evidence of concurrent prompt
                # work, not an exact CUDA event boundary.
                candidates = [y for y in events if y['sent']<=b and y['first']>=a]
                if len(candidates)==1 and abs(candidates[0]['first']-b)<3_000_000:
                    isolated[candidates[0]['input']].append(gap)
                if gap>100:
                    overlaps[max((y['input'] for y in candidates),default=0)]+=1
                    deltas.append(abs(gap-host))
                    slow.append(dict(id=x['id'],index=i+1,gap_ms=gap,host_ms=host))
    return dict(itl_ms=stats(gaps_ms), worst_ms=stats(worst), over_100=len(slow),
                publish_over_100=server_slow, both_over_100=sum(x['host_ms']>100 for x in slow),
                slow_gap_delta_ms=stats(deltas), longest_concurrent_input=dict(overlaps),
                solo_prompt_ms={k:stats(v) for k,v in isolated.items()})


def replay(path):
    r = read(path/'result.json')
    rows = read(path/'events.json')
    for k,v in analyze(rows).items():
        assert r[k]==v
    assert r['total']['valid']==444 and not r['id_mismatches']
    points = r['points']
    r['gaps'] = gaps(path)
    r['ttft_ms'] = stats([x['ttft_ms'] for x in points])
    r['tpot_ms'] = stats([x['tpot_ms'] for x in points])
    r['peak_inflight'] = max(sum(x['sent']<=y['sent']<x['done'] for x in points) for y in points)
    r['miss_ttft'] = sum(x['ttft_ms']>2000 for x in points)
    r['miss_tpot'] = sum(x['tpot_ms']>30 for x in points)
    return r


def check_default(path, reference, limit, target):
    # Absence matters: the candidate must exercise the product defaults.
    cfg = read(path/'config.json')
    overrides = {} if target else {'streaming_prefill_tokens': limit}
    assert 'streaming_prefill_tokens' not in reference and 'streaming_ttft_ms' not in reference
    assert cfg == dict(reference, **overrides)
    policy = read(path/'evidence/final.json')['execution']['scheduling_policy']
    assert policy['streaming_prefill_tokens'] == limit
    assert policy['streaming_ttft_ms'] == target and policy['streaming_step_ms'] == 100
    return policy


def audit(root, *, deadlines=False, defaults=False):
    profile = root.parent/'capabilities-20261213/tp-verified'
    original = root.parent/'p03-20261213/F'
    reference = read(profile/'config.json')
    expected = read(profile/'evidence/startup.json')['execution']['rank_startup']
    archive = read(original/'before.json')['archive']
    releases = {r['id']:r for f in root.glob('*-release.json') if (r:=read(f)['lease'])['state']=='released'}
    out = {}
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        workload, limit, *suffix = path.name.split('-')
        target = int(suffix[0]) if deadlines else 0
        before = read(path/'before.json')
        assert before == read(path/'after.json') and before['archive']==archive
        if defaults:
            check_default(path, reference, int(limit), target)
        else:
            config = read(path/'config.json')
            assert config.pop('streaming_ttft_ms',0)==target
            assert config.pop('streaming_prefill_tokens',0)==int(limit) and config==reference
        assert read(path/'cache.json')['all_resident'] and not read(path/'cleanup.json')['remaining']
        cmd = read(path/'command.json')
        assert cmd['env']==read(profile/'command.json')['env'] and cmd['cpu']==list(range(90,180))
        claim = cmd['argv'][cmd['argv'].index('--allocation-id')+1]
        assert claim in releases
        final = read(path/'evidence/final.json')['execution']
        assert final['memory_budget']['kv_group_limit']==449 and not final['kv_preemptions']
        assert len(final['rank_final'])==4
        assert all(not x['cuda_capture_calls'] and x['prefill_graphs']['graphs']==22 for x in final['rank_final'])
        for s, ref in zip(final['rank_startup'],expected,strict=True):
            opt = s['stages']['optimizations']
            deadline = opt['schedule'].pop('streaming_ttft_ms', None)
            assert bool(deadline and deadline['enabled']) == bool(target)
            feature = opt['schedule'].pop('streaming_prefill_tokens')
            assert feature['enabled']==bool(int(limit)) and opt==ref['stages']['optimizations']
        if workload=='open':
            r = replay(path)
            assert replay_ids(path)==replay_ids(original)
            assert [(x['arrival'],x['input']) for x in r['points']]==[
                (x['arrival'],x['input']) for x in read(original/'result.json')['points']]
            raw = 'events.json'
            patch = 'tracked.patch'
        else:
            assert workload=='c64'
            d = client(path)
            r = dict(d['summary'],parts=d['parts'],itl_p99_ms=d['itl_p99_ms'])
            assert tokens(path)==tokens(profile) and r['mean_concurrency']>63.9 and r['first_matches']
            assert r['four_matches']==4 and r['reference_matches']==128
            raw = 'stream.json'
            patch = 'changes.patch'
        assert r['request_mib']<=32768
        rank = final['rank_final'][0]
        shapes = Counter()
        for name,(count,_,_) in rank['mixed_shapes'].items():
            shapes[int(name.split('x')[0])] += count
        r.update(claim=claim,commit=before['commit'],diff=sha(path/patch),
                 files={k:sha(path/k) for k in ['command.json','config.json','before.json',raw,'evidence/tokens.json']},
                 schedule=final['graph_schedule'], mixed_batches=rank['mixed_forward_batches'],
                 mixed_shapes=shapes,preemptions=final['kv_preemptions'])
        assert sum(shapes.values())==r['mixed_batches']
        r['scheduler_sha']=next(h for p,h in before['sha256'].items() if p.endswith('/ember/scheduling/scheduler.py'))
        assert all(x['mixed_shapes']==rank['mixed_shapes'] for x in final['rank_final'])
        if deadlines:
            policy=final['scheduling_policy']
            assert policy['streaming_ttft_ms']==target and policy['streaming_step_ms']==100
            r['policy']=policy
        out[path.name]=r
    if not deadlines:
        for suffix in ('','-guard'):
            batch=[out[t+suffix] for t in ('open-0','open-512','c64-0','c64-512')]
            assert len({r['diff'] for r in batch})==len({r['scheduler_sha'] for r in batch})==1
    return dict(config=reference, releases=releases,records=out,original_gaps=gaps(original),
                archive_digest=sha256(json.dumps(archive,sort_keys=True).encode()).hexdigest())


def figure(report,out):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'font.size':10.5,'font.family':'DejaVu Sans','text.color':'#1e3241',
        'axes.labelcolor':'#294250','xtick.color':'#425966','ytick.color':'#425966',
        'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'ember-streaming'})
    fig, (left,right) = plt.subplots(1,2,figsize=(11.5,4.55))
    fig.subplots_adjust(left=.073,right=.978,top=.737,bottom=.155,wspace=.23)
    for ax in (left,right):
        ax.set_xlim(0,150)
        ax.set_xticks(range(0,151,30))
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#d7e0e6',linewidth=.75)
        ax.tick_params(axis='both',length=0,pad=6)
        for side in ('top','right'):
            ax.spines[side].set_visible(False)
        for side in ('left','bottom'):
            ax.spines[side].set_color('#9bafbf')
    left.set(xlabel='Request arrival since launch (s)',ylabel='Longest gap per request (ms)')
    right.set(xlabel='Seconds since launch',ylabel='Cumulative strict SLO completions')
    left.set_ylim(bottom=0)
    right.set_ylim(0,440)
    left.set_title('(a)  Token stalls',loc='left',fontweight='bold',pad=14)
    right.set_title('(b)  Requests meeting all three limits',loc='left',fontweight='bold',pad=14)
    left.axhline(100,ls='--',lw=1.1,color='#324a58')
    for name,label,color,marker in [('open-0-guard','Original mixed batches','#235b88','o'),
                                    ('open-512-guard','Adaptive prefill limit (512 tokens)','#c34416','^')]:
        r=report['records'][name]
        pts=r['points']
        left.scatter([p['arrival']/SECOND for p in pts],[p['max_itl_ms'] for p in pts],
                     s=16,alpha=.72,marker=marker,c=color,lw=0,clip_on=False)
        ts=sorted(p['done']/SECOND for p in pts if p['strict'] and p['done']<=150*SECOND)
        right.step([0,*ts,150],[*range(len(ts)+1),len(ts)],color=color,where='post',
                   lw=2.25,label=label,marker=marker,markevery=[-1],ms=5,clip_on=False)
        right.annotate(str(len(ts)),(150,len(ts)),xytext=(-4,8),textcoords='offset points',
                       ha='right',color=color,fontweight='bold')
    left.set_ylim(0,max(325,left.get_ylim()[1]))
    left.text(147,111,'100 ms limit',ha='right',fontsize=9.5,color='#324a58')
    fig.legend(loc='upper center',ncol=2,frameon=False,fontsize=11.5,bbox_to_anchor=(.5,.997))
    out.mkdir(exist_ok=True,parents=True)
    for ext in ('png','pdf','svg'):
        fig.savefig(out/('2026-12-13-streaming-prefill.'+ext),dpi=166)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('target',type=Path)
    parser.add_argument('--plot',action='store_true')
    parser.add_argument('--c64-claim')
    parser.add_argument('--recover-backlog',action='store_true')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--ttft-ms',type=int)
    a=parser.parse_args()
    if a.c64_claim:
        c64(a.source/a.target,a.c64_claim,a.limit,a.ttft_ms,a.recover_backlog)
    elif a.plot:
        figure(read(a.source),a.target)
    else:
        report=audit(a.source)
        a.target.mkdir(parents=True,exist_ok=True)
        (a.target/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
        for key,r in report['records'].items():
            if 'points' in r:
                print(key,r['total'],r['late']['strict'],r['gaps']['itl_ms'],r['gaps']['over_100'],r['schedule'])
            else:
                print(key,r['steady_tps'],r['batch_tps'],r['schedule'])
