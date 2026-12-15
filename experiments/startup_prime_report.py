"""Recompute on h20 from the raw request clocks, NVML rows and post-drain KV probes."""
import csv
from pathlib import Path

from experiments import startup_fairness_report as audit
from experiments.startup_fairness import ROOT, RUNS, read, write
from experiments.startup_prime import RUN, ARMS

OUT = RUNS / RUN
RESULT = ROOT / 'experiments/results' / RUN
BASE = ROOT / 'docs/figures/2026-12-14-startup-prime'


def check(p):
    r, stages, receipt = audit.score(p)
    r['run'] = p.name
    cmd = read(p / 'command.json')
    env = cmd['env']
    arm = env.pop('EMBER_PRIME_ARM')
    assert env.pop('EMBER_PRIME_CHECK') == str(p)
    assert arm == p.name.split('_')[0] and arm in ARMS
    assert r['n'] == 133 and r['steady_tokens'] == 65536 and r['steps'] == 1024
    assert r['groups'] == 449 and r['inflight'] > 63.9 and not r['preemptions']
    assert cmd['cpu'] == list(range(90)) and r['gpu'] == '0,1,2,3'
    assert receipt['archive_header'].startswith('eb71a008f4e4')
    worker = stages['worker_plan']
    assert all(worker['artifacts'][k] for k in ('flashinfer_aot','prefill_aot','weight_index','prefill_init'))
    assert all(worker[k] for k in ('transfer','early_backend','overlap_comm','prime_prefill'))
    assert env['EMBER_DECODE_LIVE_KV'] == '1'
    start = read(p / 'clock.json')['start']/1e9
    engine = read(p / 'engine.json')
    details = []
    for rank, final in zip(engine['rank_startup'],engine['rank_final'],strict=True):
        i = rank['rank']
        m, s = rank['graph_materialize'], rank['stages']
        assert s['startup_plan'] == worker and m['arm'] == arm
        assert ('init_plan_restore' in m) == (arm == 'full')
        assert not m['warmup_forward_calls'] and not s['prefill_warmup_forward_calls']
        assert s['weight_pipeline']['native_descriptors'] == 707
        assert s['weight_pipeline']['indexed']
        if arm != 'full':
            assert m['after_init'] - m['before_init'] == 60 * 2**20
        assert ('prime_begin' in m) == (arm != 'lazy')
        if arm != 'lazy':
            assert bool(m['private_bytes']) == (arm in ('serial','private'))
            assert not m['prime_cursor_delta']
            if arm == 'serial':
                assert m['prime_begin'] >= max(m['restore_handover_monotonic'],m['transfer_join_monotonic'])
            else:
                assert m['restore_submit_monotonic'] <= m['prime_begin'] <= m['prime_end'] <= m['restore_handover_monotonic']
        probe = p / f'probe-{i}.json'
        checks = read(probe)
        assert len(checks) == len({x['name'] for x in checks}) == 22
        assert len({tuple(x['shape']) for x in checks}) == 11
        assert all(x['elements'] > 0 and x['equal'] and not x['changed'] for x in checks)
        receipt['files'][probe.name] = audit.kv.digest(probe)
        origin = s['graphs_ready_monotonic'] - s['graphs_ready'] - start
        details.append(dict(rank=i, split=origin+s['prefill_graphs_ready'],
            reduce_norm=s['reduce_norm'], communication_ready=origin+s['communication_ready'],
            model_created=origin+s['model_created'], transfer=s['weight_pipeline']['data_ready_monotonic']-start,
            submit=m['restore_submit_monotonic']-start, handover=m['restore_handover_monotonic']-start,
            join=m['transfer_join_monotonic']-start, build=m['graph_build'],
            prime_begin=m['prime_begin']-start if 'prime_begin' in m else None,
            prime_end=m['prime_end']-start if 'prime_end' in m else None,
            prime_host=m.get('prime_eager',0), cursor_delta=m.get('prime_cursor_delta'),
            private_bytes=m.get('private_bytes',0), reserved_delta=m.get('reserved_delta'),
            non_kv_mib=(rank['budget_snapshot']['device_used_bytes']-rank['budget_snapshot']['kv_resident_bytes'])/2**20,
            checked=len(checks), elements=sum(x['elements'] for x in checks),
            decode=final['graph_replay_buckets'],mixed=final['mixed_forward_batches'],
            prefill=final['prefill_graphs']['replays']))
    before = read(p/'before.json')
    code = {k:v for k,v in before['sha256'].items() if k.endswith(('.py','.so','.patch')) and not k.endswith('/changes.patch')}
    receipt['source'] = {k:code[str(ROOT / k)] for k in ['experiments/startup_prime.py','experiments/startup_prime.patch',
                        'ember/graphs/graph_manager.py','ember/distributed/worker.py']}
    invariant = (code,read(p/'config.json'),env,cmd['argv'][:3],worker,stages['policy'],receipt['archive_digest'],
                 receipt['commit'],*(receipt['files'][k] for k in ['versions.json','changes.patch','prompts.json']))
    first = read(p/'first.json')
    r.update(variant=arm,reduce_norm_ms=1000*max(x['reduce_norm'] for x in details),
             ttft_ms=(first['times'][0]-first['sent'])/1e6,
             split=max(x['split'] for x in details),prime_host_ms=1000*max(x['prime_host'] for x in details),
             private_bytes=max(x['private_bytes'] for x in details),kv_checks=sum(x['checked'] for x in details))
    r['tail_ms']=1000*(r['done']-r['split'])
    r['split_to_ready_ms']=1000*(r['ready']-r['split'])
    return invariant, dict(metrics=r, stages=stages, ranks=details, evidence=receipt)


def rebuild():
    common, data = None, {}
    for path in sorted(OUT.glob('*/summary.json'),key=lambda p:p.stat().st_mtime):
        invariant, item = check(path.parent)
        if common is None:
            common = invariant
        assert common == invariant, [i for i,(x,y) in enumerate(zip(common,invariant)) if x != y]
        data[path.parent.name] = item
        r = item['metrics']
        print(path.parent.name,*[round(r[k],4) for k in
              ['ready','first','done','ttft_ms','split','tail_ms','prime_host_ms','steady_tps','batch_tps','startup_mib','request_mib']])
    return data

def publish(data):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    assert {x['metrics']['variant'] for x in data.values()} == set(ARMS)
    RESULT.mkdir(parents=True,exist_ok=True)
    write(RESULT/'analysis.json',data)
    # Retain the early-stop evidence for the original PyTorch allocation.
    failed = OUT/'private'
    if (failed/'cleanup.json').exists():
        error = next(line for line in (failed/'server.log').read_text().splitlines()
                     if 'ValueError:' in line and 'prime moved' in line)
        identity = read(failed/'before.json')
        assert identity == read(failed/'after.json')
        assert read(failed/'cleanup.json') == dict(remaining=[],errors=[])
        diagnostic = dict(error=error,source=identity['sha256'][str(ROOT/'experiments/startup_prime.py')],
                          sha256={f:audit.kv.digest(failed/f) for f in
                                  ['before.json','after.json','server.log','cleanup.json']})
        write(RESULT/'private-failure.json',diagnostic)
    fields = ('run','variant','ready','first','done','ttft_ms','split','tail_ms','split_to_ready_ms',
              'prime_host_ms','reduce_norm_ms','private_bytes','steady_tps','batch_tps','startup_mib','request_mib',
              'inflight','groups','preemptions','n','kv_checks')
    with BASE.with_suffix('.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(d['metrics'] for d in data.values())
    names = ['lazy','serial','private_pool','shared','full']
    names.extend(k for k in data if k not in names)
    labels = {'lazy':'A   First use','serial':'B   Serial · private','private':'C   Parallel · private',
              'shared':'D   Parallel · shared','full':'E   Ember · InitPlan'}
    ink, muted = '#152F42', '#506576'
    cols=['#A9C2D7','#097970','#ED9D44','#69579C']
    mpl.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
    n=len(names)
    fig=plt.figure(figsize=(12.8,4.0+.42*n))
    fig.text(.04,.915,'When should the engine prepare off-graph kernels?',size=19,weight='bold',color=ink)
    fig.text(.04,.864,'Qwen3-32B BF16    /    H20 × 4    /    warm weight files    /    fresh process to first correct 32-token result',
             color=muted,size=11)
    keys=['Before the split','Split to ready','Ready to first token','First token to completion']
    fig.legend(handles=[Patch(color=c,label=t) for c,t in zip(cols,keys)],loc='upper left',
               bbox_to_anchor=(.032,.837),ncol=4,frameon=False,labelcolor=ink,fontsize=10.6)
    for zoom in (0,1):
        ax=fig.add_axes([.585 if zoom else .225,.198,.38 if zoom else .32,.505])
        xmax = max(d['metrics']['tail_ms' if zoom else 'done'] for d in data.values())
        ax.set(xlim=(0,xmax*1.21),ylim=(n-.32,-.75))
        ax.set_title('From the split  (ms)' if zoom else 'From process launch  (s)',loc='left',color=ink,
                     pad=10,size=12,weight='bold')
        ax.tick_params(colors=muted,length=0,pad=6)
        ax.spines[:].set_visible(False)
        ax.xaxis.grid(True,color='#E0EBEF',lw=.85)
        ax.set_axisbelow(True)
        ax.set_yticks([])
        if n>5:
            ax.axhline(4.5,color='#BBCBD2',lw=.9,ls='--')
        for i,name in enumerate(names):
            r=data[name]['metrics']
            if not zoom:
                label=labels[r['variant']]+('  ·  check' if name.endswith('_check') else '  ·  rerun' if i>=5 else '')
                ax.text(-.04,i,label,transform=ax.get_yaxis_transform(),ha='right',va='center',size=10.5,
                        color=ink,weight='bold' if r['variant']=='full' else 'normal')
            limits=[0,r['split'],r['ready'],r['first'],r['done']]
            if zoom:
                limits=[1000*(v-r['split']) for v in limits[1:]]
            for a,b,c in zip(limits,limits[1:],cols[zoom:]):
                ax.barh(i,b-a,height=.58,left=a,color=c)
            ax.text(limits[-1]+.022*xmax,i,format(limits[-1],'.0f' if zoom else '.3f'),
                    va='center',weight='bold',color=ink,size=10)
    fig.text(.04,.088,'Split at the last rank finishing prefill graph setup. The right panel includes outstanding weight transfers.',
             size=10,color=muted)
    fig.text(.04,.049,'A–D use a contiguous address range. E replays allocations. The C rerun includes a 2.09 s ReduceNorm initialization.',
             size=10,color=muted)
    for ext in ('.svg','.pdf','.png'):
        fig.savefig(BASE.with_suffix(ext),dpi=150)
    plt.close(fig)


if __name__=='__main__':
    publish(rebuild())
