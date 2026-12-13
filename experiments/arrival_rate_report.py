"""Recompute the fixed-policy arrival sweep on h20 without GPUs.

python -m experiments.arrival_rate_report
"""
import csv
import json
from math import ceil
from pathlib import Path
from statistics import mean

from experiments.arrival_rate import rescale, summarize
from experiments.service_curve import SECOND, LIMITS_MS, analyze
from experiments.streaming_prefill import read, replay_ids, sha

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'experiments/runs'
BASE = RUNS/'default-prefill-20261213'
SWEEP = RUNS/'arrival-rate-20261213'
OUT = ROOT/'experiments/results'/SWEEP.name
FIG = ROOT/'docs/figures'
STEM = '2026-12-13-arrival-rate'
DURATIONS = (300, 150, 120, 100, 75, 60, 50)
MODES = {'dynamic': 'open-512-2000', 'off': 'open-0-0'}
LABELS = {'dynamic':'Ember / Dynamic', 'off':'Ember / Uncapped'}


def percentile(seq):
    return sorted(seq)[ceil(len(seq)*.99)-1]


def metrics(rows, data, r, schedule):
    duration = data['duration_s']
    pts = data['points']
    tail = [x for x in pts if x['arrival'] >= duration*SECOND*3//5]
    assert [p['id'] for p in tail] == list(range(273,444))
    gaps = [(b-a)/1e6 for x in rows for a,b in zip(x['tokens_ns'],x['tokens_ns'][1:])]
    assert len(gaps)==444*127
    basic, strict = data['total']['basic'], data['total']['strict']
    fixed, late = data['fixed'],data['tail']
    fixed_good = sum(p['strict'] and 30*SECOND<=p['done']<50*SECOND for p in pts)
    wall = data['last_done']
    tail_lo = duration*SECOND*3//5
    ticks = [t for row in rows for t in row['tokens_ns']]
    return dict(before_tail_tokens=sum(t<tail_lo for t in ticks),
                after_end_tokens=sum(t>=duration*SECOND for t in ticks),
                tail_tpot_only=sum(x['ttft_ms']<=2000 and x['tpot_ms']>30 for x in tail),
                tail_interrupted=sum(x['max_itl_ms']>100 for x in tail),
                expired_at_send=sum(x['sent']-x['arrival']>2*SECOND for x in pts),
                tail_expired_at_send=sum(x['sent']-x['arrival']>2*SECOND for x in tail),
                ready_s=r['ready_ns']/SECOND, basic=basic, strict=strict, strict_pct=100*strict/444,
                tail_n=late['n'], tail_basic=late['basic'], tail_strict=late['strict'],
                tail_strict_pct=100*late['strict']/late['n'], tail_strict_rps=late['strict_rps'],
                wall_s=wall, drain_s=data['drain_s'], pending_at_end=late['pending_at_end'],
                wall_tps=444*128/wall, wall_strict_rps=strict/wall,
                window_tps=fixed['output_tps'], window_strict_rps=fixed_good/20,
                window_inflight=fixed['mean_inflight'], tail_tps=late['output_tps'],
                tail_inflight=late['mean_inflight'], window_arrivals=fixed['n'],
                window_pending=fixed['pending_at_end'],
                ttft_ms=mean(p['ttft_ms'] for p in pts), tpot_ms=mean(p['tpot_ms'] for p in pts),
                tail_ttft_p99_ms=percentile([p['ttft_ms'] for p in tail]),
                gap_p99_ms=percentile(gaps), gap_count=sum(g>100 for g in gaps),
                affected=sum(p['max_itl_ms']>100 for p in pts),
                ttft_misses=sum(p['ttft_ms']>2000 for p in pts),
                gap_only_misses=basic-strict, tail_gap_only=late['basic']-late['strict'],
                tail_ttft_misses=sum(p['ttft_ms']>2000 for p in tail),
                capped_steps=schedule.get('streaming_steps',0),
                relaxed_steps=schedule.get('deadline_steps',0),
                preemptions=r['preemptions'], request_mib=r['request_mib'])


def validate(path, ref, scale, policy, leases):
    original = BASE/MODES[policy]
    before = read(path/'before.json')
    assert before==read(path/'after.json') and before['archive']==ref['archive']
    assert before['commit']==ref['commit'] and read(path/'cache.json')['all_resident']
    assert read(path/'cleanup.json')==dict(remaining=[],errors=[])
    assert read(path/'config.json')==read(original/'config.json')
    cmd = read(path/'command.json')
    gpu = cmd['env']['CUDA_VISIBLE_DEVICES']
    assert gpu in ('0,1,2,3','4,5,6,7')
    assert cmd['cpu']==list(range(90) if gpu[0]=='0' else range(90,180))
    env = cmd['env'].copy()
    if gpu[0]=='0':
        for k in ('TORCH_EXTENSIONS_DIR','TRITON_CACHE_DIR','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR'):
            assert '/cache0/' in env.pop(k)
    assert env==dict(read(original/'command.json')['env'],CUDA_VISIBLE_DEVICES=gpu)
    claim = cmd['argv'][cmd['argv'].index('--allocation-id')+1]
    assert leases[claim]['state']=='released' and leases[claim]['gpu_ids']==gpu.split(',')
    r = read(path/'result.json')
    assert r['ready_ns']==r['gate_ns']==read(path/'clock.json')['ready_ns']
    assert r['groups']==449 and not r['id_mismatches'] and not any(r['captures'])
    assert r['request_mib']<=32768 and r['optimizations']==read(original/'result.json')['optimizations']
    final = read(path/'evidence/final.json')['execution']
    assert final['scheduling_policy']==read(original/'evidence/final.json')['execution']['scheduling_policy']
    plan = final['scheduling_policy']
    assert [plan[k] for k in ('streaming_prefill_tokens','streaming_ttft_ms','streaming_step_ms')]==(
        [512,2000,100] if policy=='dynamic' else [0,0,100])
    events = read(path/'events.json')
    data = summarize(events,scale)
    expected = analyze(events) if scale==150 else data
    assert all(r[k]==v for k,v in expected.items()) and data['total']['valid']==444
    if scale!=150:
        assert read(path/'arrival.json')==dict(base_s=150,count=444,duration_s=scale)
    assert replay_ids(path)==replay_ids(BASE/'open-512-2000')
    cols = ['id','arrival','input','text_sha256']
    actual = [[e[k] for k in cols] for e in events]
    assert actual==[[e[k] for k in cols] for e in rescale(read(BASE/'open-512-2000/events.json'),scale)]
    if policy=='off':
        assert not final['graph_schedule'].get('streaming_steps') and not final['graph_schedule'].get('deadline_steps')
    return dict(duration_s=scale, offered_rps=444/scale, policy=policy, gpus=gpu,
                **metrics(events,data,r,final['graph_schedule']), run=str(path.relative_to(RUNS)),
                claim=claim, events_sha256=sha(path/'events.json'), identity_sha256=sha(path/'before.json'),
                tracked_diff=sha(path/'tracked.patch'))


def audit():
    releases = {l['id']:l for root in (BASE,SWEEP) for p in root.glob('*-release.json')
                for l in [read(p)['lease']]}
    ref = read(BASE/'open-512-2000/before.json')
    def shared(meta):
        return {p:h for p,h in meta['sha256'].items() if any(t in p for t in
                ('/Ember/ember/', '/Ember/benchmarks/', '/runtime-v4/', 'shards.sha256',
                 'arrival-high.json','fixture.json','tokenizer.json','reference-outputs.json'))}
    common = shared(ref)
    assert any(p.endswith('/ember/execution/policy.py') for p in common)
    records, identities = [],set()
    for scale, suffix in [(s,'') for s in DURATIONS]+[(75,'-reverse')]:
        pair=[]
        for mode in MODES:
            path = BASE/MODES[mode] if scale==150 else SWEEP/f'{scale}-{mode}{suffix}'
            row = validate(path,ref,scale,mode,releases)
            row['repeat'] = bool(suffix)
            stamp = read(path/'before.json')
            assert shared(stamp)==common
            if scale!=150:
                identities.add((stamp['status'], row['tracked_diff'],
                    *(stamp['sha256'][str(ROOT/'experiments'/s)] for s in
                      ('startup_service.py','arrival_rate.py','external_startup.py','service_curve.py'))))
            pair.append(row)
        assert pair[0]['gpus']==pair[1]['gpus']
        records.extend(pair)
    assert len(identities)==1
    return dict(records=records, limits_ms=LIMITS_MS, commit=ref['commit'],
                releases={r['claim']:releases[r['claim']] for r in records}, common_sha256=common)


def plot(rows):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    accent, base, ink, muted = '#00796b', '#aa5119', '#162c42', '#50647a'
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.4,'text.color':ink,
                         'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,
                         'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':STEM})
    f=plt.figure(figsize=(14,8.5),facecolor='white')
    f.text(.055,.951,'EMBER    /    ARRIVAL RATE SWEEP',weight='bold',color=accent)
    f.text(.952,.951,'Qwen3-32B   /   4 × H20   /   BF16   /   TP4   /   32 GiB per GPU',ha='right',color=muted)
    f.text(.054,.891,'Strict service and output rate under increasing load',size=21,weight='bold')
    styles={'dynamic':dict(color=accent,marker='o',ls='-',lw=2.5,ms=7,zorder=4),
            'off':dict(color=base,marker='s',ls=(0,(4,3)),lw=2,ms=7,zorder=3)}
    handles=[Line2D([0],[0],label=LABELS[k],**styles[k]) for k in MODES]
    f.legend(handles=handles,ncol=2,bbox_to_anchor=(.046,.875),loc='upper left',
             handlelength=2.7,frameon=False,fontsize=11)
    f.text(.952,.835,'Fixed policy    /    512 rows    /    2 s TTFT budget    /    100 ms step estimate',
           size=10.2,color=muted,ha='right')
    panels=[
        ('A    Strict pass rate','All 444 arrivals, including startup wait','strict_pct'),
        ('B    Strict pass rate for late arrivals','Same final 171 requests at every load, tracked through completion','tail_strict_pct'),
        ('C    Output from launch through drain','All 56,832 output tokens divided by elapsed wall time','wall_tps'),
        ('D    Strict goodput','Strict completions per second from launch through drain','wall_strict_rps')]
    xs=[444/d for d in DURATIONS]
    for j,(title,caption,key) in enumerate(panels):
        x=.084+.467*(j%2)
        y=.555-.405*(j//2)
        ax=f.add_axes([x,y,.394,.19])
        f.text(x,y+.236,title,weight='bold',size=13.1)
        f.text(x,y+.206,caption,color=muted,size=10.15)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#d7e1e9',lw=.75)
        ax.tick_params(length=0,pad=5)
        ax.set_xticks(xs,[f'{v:.2f}' for v in xs],fontsize=9.65)
        ax.set_xlim(min(xs)-.23,max(xs)+.23)
        ax.set_xlabel('Offered requests per second',labelpad=7)
        if j<2:
            ax.set(ylim=(-5,105),yticks=[0,25,50,75,100])
            ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        elif j==3:
            ax.set(ylim=(-.15,3.9),yticks=[0,1,2,3],ylabel='Strict requests/s')
        else:
            top=max(row[key] for row in rows)
            step=200 if top<1250 else 300
            ax.set(ylim=(0,ceil(top/step)*step+30),yticks=range(0,ceil(top/step)*step+1,step),
                   ylabel='Output tokens/s')
        for mode,style in styles.items():
            ys=[r[key] for r in rows if r['policy']==mode]
            ax.plot(xs,ys,**style,markerfacecolor='white' if mode=='dynamic' else base,markeredgewidth=1.8)
        if j in (0,3):
            best=max([r for r in rows if r['policy']=='dynamic'],key=lambda r:r[key])
            text=f"{best[key]:.1f}%" if j==0 else f"{best[key]:.2f} req/s"
            ax.annotate(text,(best['offered_rps'],best[key]),xytext=(11,-20) if j==0 else (14,9),
                        textcoords='offset points',weight='bold',color=accent)
    f.text(.055,.052,'Strict SLO   /   Correct output, TTFT ≤ 2 s, mean time per output token ≤ 30 ms and every inter-token gap ≤ 100 ms.',
           size=10.3,color=muted)
    f.text(.055,.024,'Same prompts and order. First measurements shown. Closely spaced markers indicate similar results.',
           size=10.3,color=muted)
    for ext in ('png','svg','pdf'):
        f.savefig(FIG/(STEM+'.'+ext),dpi=155)
    plt.close(f)


if __name__=='__main__':
    data=audit()
    OUT.mkdir(parents=True,exist_ok=True)
    FIG.mkdir(parents=True,exist_ok=True)
    rows=data['records']
    (OUT/'analysis.json').write_text(json.dumps(data,indent=2)+'\n')
    with (FIG/(STEM+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot([r for r in rows if not r["repeat"]])
    for r in rows:
        print(r['offered_rps'],r['policy'],r['strict'],r['tail_strict'],r['wall_tps'],r['tail_tps'])
