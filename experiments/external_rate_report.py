"""Compare fresh external runs with the recorded Ember sweeps on h20.

Run after releasing the GPU claim: python -m experiments.external_rate_report
"""
import csv
import json
from statistics import mean

from experiments.arrival_rate import summarize
from experiments.arrival_rate_report import FIG, ROOT, RUNS, SWEEP, metrics, percentile
from experiments.service_curve import LIMITS_MS, SECOND
from experiments.startup_service_report import queue_stats
from experiments.streaming_prefill import read, sha

NEW = RUNS/'external-rate-20261213'
HISTORY = RUNS/'backlog-20261213'
OUT = ROOT/'experiments/results'/NEW.name
STEM = '2026-12-13-external-rate'
NAMES = dict(D='Ember / Dynamic', P='Ember / Paced', A='SGLang', V='vLLM')
VERSIONS = {'A':('sglang','1.0.0'), 'V':('vllm','0.35.0')}
DURATIONS = (100,75,60)


def measurements(rows, r, duration, schedule):
    data = summarize(rows, duration)
    assert all(r[k]==v for k,v in data.items())
    assert data['total']['valid']==len(rows)==444 and data['tail']['n']==171
    pts = data['points']
    result = metrics(rows, data, dict(r, preemptions=r.get('preemptions')), schedule)
    if not schedule:
        result.pop('capped_steps')
        result.pop('relaxed_steps')
    ready = r['ready_ns']
    assert ready==r['gate_ns'] and all(p['sent']>=ready for p in pts)
    span = data['last_done']-ready/SECOND
    q = queue_stats(rows, ready)
    result.update(q)
    result.update(
        valid=data['total']['valid'], failures=data['total']['failed'],
        first_token_s=min(x['first'] for x in rows)/SECOND,
        first_completion_s=min(x['done'] for x in rows)/SECOND,
        first_basic_s=data['first_good'],
        first_strict_s=min((p['done']/SECOND for p in pts if p['strict']), default=None),
        basic_pct=100*result['basic']/len(rows), wall_basic_rps=result['basic']/result['wall_s'],
        post_ready_s=span, post_ready_tps=sum(len(x['tokens_ns']) for x in rows)/span,
        post_ready_inflight=sum(p['done']-p['sent'] for p in pts)/SECOND/span,
        startup_mib=r['startup_mib'],
        ttft_p99_ms=percentile([p['ttft_ms'] for p in pts]),
        tpot_p99_ms=percentile([p['tpot_ms'] for p in pts]),
        tpot_misses=sum(p['tpot_ms']>LIMITS_MS['tpot'] for p in pts),
        gap_max_ms=max(p['max_itl_ms'] for p in pts),
        upstream_wait_ms=mean((p['sent']-p['arrival'])/1e6 for p in pts),
        dispatched_ttft_ms=mean((x['first']-x['sent'])/1e6 for x in rows),
        tail_ttft_ms=mean(p['ttft_ms'] for p in pts[-171:]),
        tail_tpot_ms=mean(p['tpot_ms'] for p in pts[-171:]))
    assert result['expired_at_gate']<=result['expired_at_send']<=result['ttft_misses']
    return result


def source(stamp):
    names = ('arrival-high.json','fixture.json','summary.json','shards.sha256',
             'tokenizer.json','service_curve.py','arrival_rate.py')
    files = {k:v for k,v in stamp['sha256'].items() if k.endswith(names)}
    assert len(files)==len(names)
    return files


def check_external(p, arm, cmd, versions):
    package, version = VERSIONS[arm]
    assert versions[package]==version
    old = read(RUNS/'p03-20261213'/arm/'command.json')
    old['argv'][old['argv'].index('--port')+1] = cmd['argv'][cmd['argv'].index('--port')+1]
    assert old==cmd and cmd['env']['CUDA_VISIBLE_DEVICES']=='4,5,6,7'
    assert cmd['cpu']==list(range(90,180))
    log = (p/'server.log').read_text(errors='replace')
    capacity = 196608 if arm=='A' else 208896
    expected = f'max_total_num_tokens={capacity},' if arm=='A' else f'GPU KV cache size: {capacity:,} tokens'
    assert expected in log
    return {package:version, 'torch':versions['torch'], 'kv_tokens':capacity}


def series(seconds):
    yield 'D', SWEEP/f'{seconds}-dynamic', False
    for arm in VERSIONS:
        yield arm, NEW/f'{seconds}-{arm}', False
    if seconds==75:
        yield 'D', SWEEP/'75-dynamic-reverse', True
    if seconds!=60:
        for suffix in ('','-check'):
            yield 'P', HISTORY/f'{seconds}-new-paced{suffix}', bool(suffix)


def audit():
    records, evidence, versions = [], {}, {}
    dynamic = {x['run']:x for x in read(ROOT/'experiments/results'/SWEEP.name/'analysis.json')['records']}
    paced = read(ROOT/'experiments/results'/HISTORY.name/'analysis.json')['records']
    releases = {lease['id']:lease for root in (SWEEP,HISTORY,NEW)
                for p in root.glob('*-release.json') for lease in [read(p)['lease']]}
    reference = read(SWEEP/'100-dynamic/before.json')
    shared = source(reference)
    for duration in DURATIONS:
        expected = None
        for arm, p, repeat in series(duration):
            r, rows = read(p/'result.json'), read(p/'events.json')
            meta = read(p/'before.json')
            assert meta==read(p/'after.json') and source(meta)==shared
            assert meta['commit']==reference['commit'] and read(p/'cache.json')['all_resident']
            assert read(p/'cleanup.json')==dict(remaining=[],errors=[])
            assert r['ready_ns']==read(p/'clock.json')['ready_ns'] and r['request_mib']<=32768
            assert read(p/'arrival.json')==dict(base_s=150, count=444, duration_s=duration)
            cmd = read(p/'command.json')
            gpu = cmd['env']['CUDA_VISIBLE_DEVICES']
            ids = gpu.split(',')
            allocation = read(p/'allocation.json')
            claim, = [a['id'] for a in allocation['my_allocations']
                      if a['state']=='active' and a['active_gpu_ids']==ids]
            assert releases[claim]['state']=='released' and releases[claim]['gpu_ids']==ids
            run = str(p.relative_to(RUNS))
            files = ('events.json','result.json','before.json','after.json','tracked.patch','allocation.json',
                     'versions.json','command.json','cache.json','clock.json','server.log','cleanup.json','memory.jsonl')
            evidence[run] = {f:sha(p/f) for f in files}
            actual = [(x['id'],x['arrival'],x['input'],x['text_sha256']) for x in rows]
            if expected is None:
                expected = actual
            assert actual==expected and [x[0] for x in actual]==list(range(444))
            schedule = {}
            if arm in VERSIONS:
                assert r['tag']==arm
                assert sha(p/'tracked.patch')==sha(NEW/'100-A/tracked.patch')
                env = check_external(p,arm,cmd,read(p/'versions.json'))
                versions.setdefault(arm,env)
                assert versions[arm]==env
            else:
                receipt = dynamic[run] if arm=='D' else paced[p.name]
                assert receipt.get('events_sha256',receipt.get('events_sha'))==evidence[run]['events.json']
                assert receipt.get('identity_sha256',receipt.get('before_sha'))==evidence[run]['before.json']
                assert meta['archive']==reference['archive'] and r['groups']==449
                assert not r['id_mismatches'] and not any(r['captures']) and not r['preemptions']
                execution = read(p/'evidence/final.json')['execution']
                policy = execution['scheduling_policy']
                assert policy.get('recover_backlog',False)==(arm=='P')
                assert [policy[k] for k in ('streaming_prefill_tokens','streaming_ttft_ms','streaming_step_ms')]==[512,2000,100]
                schedule = execution['graph_schedule']
            stats = measurements(rows,r,duration,schedule)
            records.append(dict(system=NAMES[arm], offered_rps=444/duration, duration_s=duration,
                                repeat=repeat, run=run, claim=claim, gpus=gpu, **stats))
    leases = {r['claim']:releases[r['claim']] for r in records}
    return dict(records=records, commit=reference['commit'], versions=versions, limits_ms=LIMITS_MS,
                sources=shared, evidence=evidence, releases=leases)


def plot(records):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
    ink, muted, rule = '#142B40', '#486177', '#DAE4EA'
    palette = {'Ember / Dynamic':'#00766E', 'SGLang':'#B4570B', 'vLLM':'#4659BE'}
    fig, axes = plt.subplots(1,3,figsize=(15,6.8),sharey=True)
    fig.subplots_adjust(left=.057,right=.978,top=.74,bottom=.34,wspace=.15)
    fig.text(.057,.915,'How many requests are still waiting or running?',size=21,weight='bold',color=ink)
    fig.text(.057,.861,'Qwen3-32B   /   TP4   /   444 requests per run   /   128 output tokens each',
             size=11,color=muted)
    handles = [Line2D([],[],lw=2.7,color=c,label=k) for k,c in palette.items()]
    handles += [Line2D([],[],color=muted,ls='none',marker='o',label='Ready'),
                Line2D([],[],color=muted,ls='--',lw=1.3,label='End of arrivals')]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.985,.891),frameon=False,
               labelcolor=ink,ncol=5,fontsize=10,columnspacing=1.5)
    for ax,duration in zip(axes,DURATIONS):
        group = [r for r in records if not r['repeat'] and r['duration_s']==duration
                 and r['system'] in palette]
        assert len(group)==3
        ax.set_title(f"{444/duration:.2f} requests/s",loc='left',color=ink,size=14,weight='bold',pad=12)
        ax.set_title(f'{duration} s trace',loc='right',color=muted,size=10,pad=12)
        ax.set(xlim=(0,130),ylim=(0,460),xticks=[0,30,60,90,120],yticks=[0,100,200,300,400])
        ax.tick_params(length=0,colors=muted,pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color=rule,lw=.85)
        ax.axvline(duration,color=muted,ls='--',lw=1.1)
        ax.set_xlabel('Seconds since process launch',size=10,color=muted,labelpad=7)
        ax.set_axisbelow(True)
        for record in group:
            color = palette[record['system']]
            pts = read(RUNS/record['run']/'result.json')['points']
            events = sorted([(p['arrival'],1) for p in pts]+[(p['done'],-1) for p in pts])
            ts, pending = [0], [0]
            for ns,delta in events:
                ts.append(ns/SECOND)
                pending.append(pending[-1]+delta)
            assert max(pending)==record['peak_pending'] and pending[-1]==0
            ax.step(ts,pending,where='post',color=color,lw=1.9)
            ax.scatter(record['ready_s'],record['arrived_by_gate'],color=color,
                       s=58,ec='white',lw=1.1,zorder=5)
        cols = (0,.36,.55,.78,1)
        def table_row(y, values, color, bold):
            for i,(x,v) in enumerate(zip(cols,values)):
                ax.text(x,y,v,ha='right' if i else 'left',va='center',transform=ax.transAxes,
                        size=9.5,weight='bold' if bold or not i else 'normal',color=color)
        table_row(-.32,['System','Ready (s)','Total (s)','tok/s','Strict %'],muted,False)
        for i,r in enumerate(group):
            y = -.416-.094*i
            ax.plot([0,1],[y+.048]*2,transform=ax.transAxes,clip_on=False,color=rule,lw=.75)
            table_row(y,[r['system'].split(' / ')[0],f"{r['ready_s']:.1f}",f"{r['wall_s']:.1f}",
                         f"{r['wall_tps']:.1f}",f"{r['strict_pct']:.1f}"],palette[r['system']],i==0)
    axes[0].set_ylabel('Outstanding requests',color=muted,size=11,labelpad=10)
    fig.text(.057,.035,'Throughput includes startup and drain. Strict service requires correct output, '
             'TTFT ≤ 2 s, mean TPOT ≤ 30 ms and every token gap ≤ 100 ms.',color=muted,size=10)
    for fmt in ('png','svg','pdf'):
        fig.savefig(FIG/f'{STEM}.{fmt}',dpi=180)
    plt.close(fig)


def main():
    data = audit()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'analysis.json').write_text(json.dumps(data,indent=2)+'\n')
    with (FIG/f'{STEM}.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(data['records'][0]))
        writer.writeheader()
        writer.writerows(data['records'])
    plot(data['records'])


if __name__=='__main__':
    main()
