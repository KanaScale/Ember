"""Recompute from h20 clocks, NVML samples, reference tokens and archive receipts."""
from pathlib import Path

from experiments import startup_fairness_report as audit
from experiments.external_startup import kv
from experiments.startup_fairness import ROOT, read, write
from experiments.weight_transfer_plan import OUT, LIB

RESULT = ROOT/'experiments/results'/OUT.name


def check(name):
    p = OUT/name
    r, stages, proof = audit.score(p)
    r['run'] = name
    before = read(p/'before.json')
    env = read(p/'command.json')['env']
    settings = read(p/'config.json')
    planned = name.startswith('plan')
    assert (env.pop('EMBER_WEIGHT_TRANSFER_PLAN', '1') == '1') == planned
    assert r['n'] == 133 and r['inflight'] > 63.9 and r['steady_tokens'] == 65536
    assert r['groups'] == 449 and r['steps'] == 1024 and not r['preemptions']
    assert env['EMBER_WEIGHT_TRANSFER_LIBRARY'] == str(LIB)
    worker = stages['worker_plan']
    assert all(worker['artifacts'][k] for k in ('weight_index', 'prefill_init', 'prefill_aot', 'flashinfer_aot'))
    assert all(worker[k] for k in ('transfer', 'early_backend', 'prime_prefill', 'overlap_comm', 'read_files'))
    start = read(p/'clock.json')['start']/1e9
    engine = read(p/'engine.json')
    ranks = []
    for a, f in zip(engine['rank_startup'], engine['rank_final'], strict=True):
        g, s = a['graph_materialize'], a['stages']
        assert s['startup_plan'] == worker and g['execution_binding_source'] == 'archive'
        assert not g['warmup_forward_calls'] and f['prefill_graphs']['graphs'] == 22
        w = s['weight_pipeline'].copy()
        w.pop('resource_contract')
        if name == 'index':
            # Initial diagnostic reused the timer variable for the file offset.
            # Wall/CPU totals and CUDA/graph clocks were independent.
            w['bind_stages'].pop('descriptors')
        assert w['transfer_plan'] == planned and w['native_descriptors'] == 707
        assert w['bytes'] == 16382076928 and w['chunks'] == (245 if planned else 717)
        assert not w['host_staging_live_bytes'] and w['host_staging_bytes'] == 128 << 20
        assert all(0 <= t <= w['native_bind_seconds'] for t in w['bind_stages'].values())
        for key in ('reader_start_monotonic', 'consumer_start_monotonic', 'data_ready_monotonic'):
            w[key.removesuffix('_monotonic')] = w.pop(key) - start
        ranks.append(dict(rank=a['rank'], **w, early_gc=s.get('weight_gc'),
                          cuda_wait=s['early_cuda_wait'], model_gc=s.get('model_full_collections'),
                          flashinfer_stage=s.get('flashinfer_stage_seconds'),
                          group_seconds=s['process_group_ready'] - s['device_ready'],
                          model_seconds=s['model_created'] - s['collective_constructed'],
                          submit=g['restore_submit_monotonic']-start,
                          handover=g['restore_handover_monotonic']-start, graph_build=g['graph_build'],
                          execution_bind=g['execution_bind'], mixed=f['mixed_forward_batches']))
    r['weights_start'] = max(a['reader_start'] for a in ranks)
    r['weights_ready'] = max(a['data_ready'] for a in ranks)
    r['weights_span'] = r['weights_ready'] - r['weights_start']
    r['graph_submit'] = stages['graph_submit']
    r['graph_handover'] = stages['graph_handover']
    r['handover_after_weights'] = r['graph_handover'] - r['weights_ready']
    for k in ('native_bind_seconds', 'native_bind_cpu_seconds', 'copy_submit_seconds',
              'copy_wait_seconds', 'host_prepare_seconds', 'total_seconds', 'graph_build'):
        r[k] = max(a[k] for a in ranks)
    proof['code'] = {str(Path(k).relative_to(ROOT)):v for k,v in before['sha256'].items()
                     if k.startswith(str(ROOT)+'/ember/') or k.endswith(('transfer.cpp', 'transfer.so',
                          'libcuda_hook.so', 'libfoundry_ops.so', 'weight_transfer_plan.py'))}
    guard = (settings, env, stages['policy'], worker, proof['code'], proof['archive_digest'],
             proof['files']['changes.patch'], proof['files']['prompts.json'], read(p/'command.json')['cpu'])
    return dict(summary=r, ranks=ranks, evidence=proof), guard


def plot(runs):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    mpl.rcParams.update({'font.family':'DejaVu Sans', 'svg.fonttype':'none',
                         'svg.hashsalt':'ember-weight-transfer'})
    ink, muted, teal, blue, gold = '#172F46', '#516474', '#087F74', '#426AB1', '#CF7420'
    fig = plt.figure(figsize=(12, 5.2))
    fig.text(.035, .912, 'When do the weights and the first response arrive?',
             weight='bold', fontsize=18, color=ink)
    fig.text(.035, .85, 'Qwen3-32B BF16   /   4 × H20   /   warm page cache   /   same archive and early GC in both orders',
             color=muted, fontsize=11)
    fig.legend(handles=[Patch(color=c,label=l) for c,l in [(teal,'Weight pipeline'),
               (blue,'Graph submission to handover'),(gold,'Ready to first 32-token completion')]],
               loc='upper left', bbox_to_anchor=(.027,.815), ncol=3, frameon=False, labelcolor=ink)
    ax = fig.add_axes([.19,.19,.745,.52])
    names = ['index_gc','plan_gc','plan_gc_r','index_gc_r']
    ys = [3.6,2.6,1.25,.25]
    ax.set_yticks(ys, ['1    Index', '2    Plan', '3    Plan', '4    Index'], color=ink, fontsize=12)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#E2E9EF',linewidth=.85)
    ax.axhline(1.925, color='#B0C0CE',linewidth=.9)
    ax.set_xlim(3.3, max(runs[n]['summary']['done'] for n in names) + .34)
    ax.set_ylim(-.24,4.13)
    ax.tick_params(length=0, pad=10)
    ax.spines[:].set_visible(False)
    for y, name in zip(ys,names):
        s = runs[name]['summary']
        for lo,hi,offset,color in [('weights_start','weights_ready',.16,teal),
                                   ('graph_submit','graph_handover',-.16,blue),
                                   ('ready','done',-.16,gold)]:
            ax.barh(y+offset, s[hi]-s[lo], left=s[lo], height=.245, color=color)
        for key,offset,color in [('weights_ready',.16,teal),('done',-.16,ink)]:
            ax.text(s[key]+.025, y+offset, f'{s[key]:.3f} s', color=color, va='center', fontsize=10, weight='bold')
    fig.text(.19, .048, 'Seconds since process launch. Each endpoint uses the latest rank. Overlapping intervals do not add.',
             fontsize=10,color=muted)
    fig.savefig(ROOT/'docs/figures/2026-12-15-weight-transfer.svg',metadata={'Date': None})
    plt.close(fig)


def main():
    save = OUT/'save'
    original, after = read(save/'before.json'), read(save/'after.json')
    archive = after.pop('archive')
    original.pop('archive', None)
    assert original == after and read(save/'cleanup.json') == dict(remaining=[], errors=[])
    assert read(save/'summary.json')['passed']
    complete = read(OUT/'archive/complete.json')
    indices = [a['stages']['weight_index'] for a in sorted(complete['ranks'], key=lambda a:a['rank'])]
    hashes = complete['execution_plan']['payload']['group']['weight_transfers']
    for rank, index in enumerate(indices):
        path = f'rank_{rank}/weight-transfer.bin'
        assert archive[path] == hashes[rank] == index['transfer']['sha256'] == kv.digest(OUT/'archive'/path)
    runs = {}
    for left, right in [('index','plan'), ('plan_r','index_r'), ('index_gc','plan_gc'),
                        ('plan_gc_r','index_gc_r')]:
        runs[left], a = check(left)
        runs[right], b = check(right)
        assert a == b
        assert all(read(OUT/name/'before.json')['archive'] == archive for name in (left, right))
    assert len({runs[n]['evidence']['files']['changes.patch'] for n in runs if '_gc' in n}) == 1
    previous = {}
    for name in ('planned_r', 'generic_r'):
        p = OUT.parent/'resource-bind-20261214'/name
        if (p/'engine.json').exists():
            r, stages, receipt = audit.score(p)
            r['run'] = name
            previous[name] = dict(summary=r, stages=stages, evidence=receipt)
    RESULT.mkdir(parents=True, exist_ok=True)
    write(RESULT/'analysis.json',dict(save=read(save/'cost.json'), indices=indices,
          archive=archive['complete.json'], save_diff=kv.digest(save/'changes.patch'), runs=runs,
          prior_archive_diagnostics=previous))
    plot(runs)
    for name, run in runs.items():
        s = run['summary']
        print(name, *[round(s[k], 4) for k in ('weights_start', 'weights_ready', 'graph_submit',
              'graph_handover', 'ready', 'first', 'done', 'steady_tps', 'batch_tps')])


if __name__ == '__main__':
    main()
