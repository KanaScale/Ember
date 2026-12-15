"""Audit the matched LOAD controls, using the original request clocks on h20."""
import csv

from experiments import startup_fairness_report as audit
from experiments.startup_fairness import RUNS, ROOT, read, write

OUT = RUNS / 'startup-counterfactual-20261214'
RESULT = ROOT / 'experiments/results' / OUT.name
NAMES = ('warm', 'full', 'short', 'span', 'span_r', 'full_r')


def check(name):
    p = OUT / name
    r, stages, receipt = audit.score(p)
    r['run'] = name
    e = read(p / 'engine.json')
    ranks = e['rank_startup']
    before = read(p / 'before.json')
    spec = read(p / 'command.json')
    config = read(p / 'config.json')
    study = spec['env'].pop('EMBER_STUDY_INIT')
    assert name.split('_')[0] == study
    assert spec['cpu'] == list(range(90, 180))
    assert r['groups'] == 449 and r['n'] == 133 and r['steps'] == 1024
    assert r['inflight'] > 63.9 and r['steady_tokens'] == 65536
    assert not r['preemptions'] and r['gpu'] == '4,5,6,7'
    assert receipt['archive_header'].startswith('eb71a008f4e4')
    assert stages['worker_plan']['artifacts']['weight_index']
    assert stages['worker_plan']['artifacts']['flashinfer_aot']
    assert stages['worker_plan']['transfer'] and stages['worker_plan']['early_backend']
    start = read(p / 'clock.json')['start'] / 1e9
    stats = []
    for rank in ranks:
        g, s = rank['graph_materialize'], rank['stages']
        assert g['study'] == study and ('init_plan_restore' in g) == (study == 'full')
        assert rank['cuda_capture_calls'] == 0 and s['startup_plan'] == stages['worker_plan']
        assert len(g['bucket_restored_seconds']) == 10
        assert g['warmup_forward_calls'] == dict(warm=10, short=1, full=0, span=0)[study]
        assert g.get('prefill_graph_warmups', 0) == (22 if study == 'warm' else 0)
        assert s['prefill_warmup_forward_calls'] == (2 if study in ('warm', 'short') else 0)
        assert s['weight_pipeline']['native_descriptors'] == 707
        if study != 'full':
            assert g['after_init'] - g['before_init'] == 60 * 2**20
        origin = s['graphs_ready_monotonic'] - s['graphs_ready'] - start
        stats.append(dict(rank=rank['rank'], before_materialize=origin+s['before_materialize'],
                          pregraph_barrier=origin+s['pregraph_barrier_ready'],
                          prefill_graphs_ready=origin+s['prefill_graphs_ready'],
                          materialized=s['materialized_monotonic']-start, wait=g.get('weight_wait'), warmup=g.get('warmup'),
                          init=g.get('init_plan_restore'), span=g.get('span_seconds'), prime=g.get('prime_eager'),
                          transfer=s['weight_pipeline']['data_ready_monotonic']-start,
                          submit=g['restore_submit_monotonic']-start, handover=g['restore_handover_monotonic']-start,
                          graph=g['graph_build'], graph_ready=s['graphs_ready_monotonic']-start))
    for file in ('experiments/startup_counterfactual.py', 'experiments/startup_counterfactual.patch',
                 'ember/graphs/graph_manager.py', 'ember/distributed/worker.py'):
        receipt[file] = before['sha256'][str(ROOT / file)]
    code = {f:sha for f,sha in before['sha256'].items()
            if f.endswith(('.py', '.so', '.patch')) and '/changes.patch' not in f}
    invariant = (code, config, spec['env'], spec['argv'][:3], stages['worker_plan'], stages['policy'],
                 receipt['archive_digest'], receipt['commit'], receipt['files']['changes.patch'],
                 receipt['files']['versions.json'], receipt['files']['prompts.json'])
    stages['usage'] = [dict(decode=a['graph_replay_buckets'], mixed=a['mixed_forward_batches'],
                            prefill=a['prefill_graphs']['replays']) for a in e['rank_final']]
    r['study'] = study
    return invariant, dict(measurements=r, stages=stages, ranks=stats, evidence=receipt)


def run():
    results = {}
    baseline = None
    for name in NAMES:
        current, data = check(name)
        if baseline is None:
            baseline = current
        assert current == baseline, [i for i, (a,b) in enumerate(zip(baseline,current)) if a != b]
        results[name] = data
    for name, data in results.items():
        full = results['full_r' if name.endswith('_r') else 'full']['measurements']
        r = data['measurements']
        data['split'] = max(a['prefill_graphs_ready'] for a in data['ranks'])
        data['remaining'] = r['done'] - data['split']
        data['seconds_to_full'] = r['done'] - full['done']
        data['reduction_percent'] = 100 * (1 - full['done']/r['done'])
        data['steady_change_percent'] = 100 * (full['steady_tps']/r['steady_tps']-1)
        print(name, r['done'], data['reduction_percent'], r['steady_tps'])
    return results


def publish(data):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    base = ROOT / 'docs/figures/2026-12-14-startup-counterfactual'
    with base.with_suffix('.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        fields = ['ready', 'first', 'done', 'steady_tps', 'batch_tps', 'request_mib', 'inflight',
                  'groups', 'preemptions', 'n']
        writer.writerow(['run', 'last_prefill_graphs_ready_s', 'remaining_s', *fields])
        for key, item in data.items():
            row = item['measurements']
            writer.writerow([key, item['split'], item['remaining'], *[row[k] for k in fields]])

    mpl.rcParams.update({'font.family':'DejaVu Sans', 'svg.fonttype':'none', 'pdf.fonttype':42})
    ink, muted = '#162C42', '#465E73'
    colors = ['#A9C3DA', '#007A70', '#DE872F']
    fig = plt.figure(figsize=(12.5, 5.65))
    fig.text(.04,.90,'How much startup time does initialization replay save?',size=18,
             weight='bold',color=ink)
    fig.text(.04,.835,'Qwen3-32B BF16   /   4 × H20   /   same archive, AOT and weight pipeline   /   '
             'time to a correct 32-token completion', color=muted,size=10.6)
    parts = ['Before initialization control', 'Remaining startup', 'First request']
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,parts)], loc='upper left',
               bbox_to_anchor=(.03,.805), ncol=3, frameon=False, labelcolor=ink, fontsize=10.5)
    order = ['warm','short','full','span','span_r','full_r']
    labels = ['Full warmup','Reduced warmup','InitPlan','Contiguous span',
              'Contiguous span (repeat)','InitPlan (repeat)']
    ax = fig.add_axes([.25,.167,.71,.53])
    ax.set(xlim=(0,8.68),ylim=(6.15,-.5))
    y = [0,1,2,3,4.6,5.6]
    ax.set_yticks(y,labels)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='both',length=0,pad=9,colors=ink,labelsize=10.4)
    ax.grid(axis='x',color='#DCE5EB',lw=.7)
    ax.set_axisbelow(True)
    ax.axhline(3.8,color='#D1DDE6',lw=.85,ls='--')
    for i, key in zip(y,order):
        row = data[key]['measurements']
        bounds = [0, data[key]['split'], row['ready'], row['done']]
        for color,a,b in zip(colors,bounds,bounds[1:]):
            ax.barh(i,b-a,left=a,height=.60,color=color)
        ax.text(row['done']+.095,i,f"{row['done']:.3f} s",weight='bold',va='center',color=ink,size=10.4)
    fig.text(.04,.045,'Split at the last rank finishing prefill graph setup. '
             'Repeated measurements reverse the order of InitPlan and span reservation.',size=9.7,color=muted)
    for ext in ('.png','.pdf','.svg'):
        fig.savefig(base.with_suffix(ext),dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    data = run()
    RESULT.mkdir(parents=True, exist_ok=True)
    write(RESULT / 'analysis.json', data)
    publish(data)
