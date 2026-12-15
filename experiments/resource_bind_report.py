"""Recompute TP4 controls and compare v2 plans on CPU with the current loader."""
import csv
import gc
import time
import json
from hashlib import sha256
from pathlib import Path

from experiments import startup_fairness_report as audit
from experiments.startup_fairness import ROOT, RUNS, read, write
from experiments.resource_bind_startup import OUT

RESULT = ROOT/'experiments/results'/OUT.name
STEM = ROOT/'docs/figures/2026-12-14-resource-bind'
ARCHIVES = ["default-buckets-20261214/archive","tp2-latency-20261213/archive-tc","ep-prefill-init-20261213/archive","startup-integration-20261213/archive-dp-v1","capabilities-20261213/archive-dp2"]


def archive_check(p, order):
    """Wire-format check. It does not claim device binding for these ranks."""
    from ember.bindings.binding_identity import identity
    from ember.resources.execution_resources import ExecutionResources
    from ember.resources.resource_plan import compile_plan
    from ember.resources.resource_schema import ResourceSpec, Requirement, OperationSpec, StorageSpec
    raw = p.read_bytes()
    record = json.loads(raw)
    desc = record['execution_resources']
    data = desc['plan']
    res = ExecutionResources(None)
    for row in data['resources']:
        spec = ResourceSpec(**{**row,'storage': StorageSpec(**row['storage']) if row['storage'] else None})
        res.specs.append(spec)
        if spec.storage is None:
            res.handles[spec.id] = object()
    ops = tuple(OperationSpec(o['id'],after=tuple(o['after']),
                  requires=tuple(Requirement(**r) for r in o['requires'])) for o in data['operations'])
    assert all(not o['uses'] for o in data['operations'])
    # Time only the choice made in ExecutionResources.seal. Both arms
    # already have the same in-memory live declarations and verified record.
    times, plans = {}, {}
    methods = [('archive',lambda: res._saved_plan(data,ops)),('compile',lambda: compile_plan(res.specs,ops))]
    if (order % 2):
        methods.reverse()
    collecting = gc.isenabled()
    try:
        gc.disable()
        for key,fn in methods:
            start = time.perf_counter_ns()
            plans[key] = fn()
            times[key] = (time.perf_counter_ns()-start)/1e6
    finally:
        if collecting:
            gc.enable()
    planned, generic = plans['archive'], plans['compile']
    assert planned == generic and planned.description() == data
    assert identity({**desc,'plan':planned.description()}) == record['compatibility']['execution_resources']
    return dict(path=str(p.relative_to(RUNS)),sha256=sha256(raw).hexdigest(),slots=len(planned.slots),
                resources=len(planned.resources),bindings=len(planned.bindings),
                first=methods[0][0],times_ms=times)


def check(p):
    r, stages, receipt = audit.score(p)
    r['run'] = p.name
    setup = read(p/'command.json')
    engine = read(p/'engine.json')
    before = read(p/'before.json')
    t0 = read(p/'clock.json')['start']/1e9
    arm = p.name.split('_')[0]
    expected = dict(base='legacy',generic='compiled',planned='archive',roundtrip='archive')[arm]
    env = setup['env']
    assert (env.pop('EMBER_LOAD_BINDINGS','1') == '0') == (arm=='generic')
    assert r['n']==133 and r['groups']==449 and r['steady_tokens']==65536 and r['inflight']>63.9
    assert r['steps']==1024 and not r['preemptions']
    assert r['gpu'] in ('0,1,2,3','4,5,6,7')
    first = 0 if r['gpu'].startswith('0') else 90
    assert setup['cpu'] == list(range(first,first+90))
    worker = stages['worker_plan']
    assert all(worker['artifacts'][key] for key in ('weight_index','prefill_init','prefill_aot','flashinfer_aot'))
    assert all(worker[k] for k in ('transfer','early_backend','prime_prefill','overlap_comm'))
    if arm!='roundtrip':
        assert receipt['archive_header'].startswith('eb71a008f4e4')
    ranks=[]
    for a, f in zip(engine['rank_startup'], engine['rank_final'],strict=True):
        g, s = a['graph_materialize'], a['stages']
        assert g.get('execution_binding_source','legacy') == expected
        assert len(g['bucket_restored_seconds'])==10 and g['warmup_forward_calls']==0
        assert s['startup_plan']==worker and s['weight_pipeline']['native_descriptors']==707
        assert s['weight_pipeline']['bytes']==16382076928 and not s['prefill_warmup_forward_calls']
        origin = s['graphs_ready_monotonic'] - s['graphs_ready'] - t0
        ranks.append(dict(rank=a['rank'], source=expected, binding=g['execution_bind'],
            metadata=g['metadata_read'],verify=s['runtime']['archive_runtime_check'],
            init=g['init_plan_restore']-(g['metadata_read'] if arm=='base' else 0),
            pre=origin+s['before_materialize'],graph_submit=g['restore_submit_monotonic']-t0,
            handover=g['restore_handover_monotonic']-t0, graph_build=g['graph_build'],
            weight_start=s['weight_pipeline']['reader_start_monotonic']-t0,
            weight_ready=s['weight_pipeline']['data_ready_monotonic']-t0,
            native_bind=s['weight_pipeline']['native_bind_seconds'],mixed=f['mixed_forward_batches'],
            prefill=f['prefill_graphs']['replays'],decode=f['graph_replay_buckets']))
    for key in ('pre','graph_submit','handover','weight_ready'):
        r[key] = max(a[key] for a in ranks)
    for key in ('binding','metadata','native_bind','verify','graph_build'):
        r[key+'_ms'] = 1000*max(a[key] for a in ranks)
    r['tail_ms'] = 1000*(r['done']-r['pre'])
    r['prepare_ms'] = 1000*(r['graph_submit']-r['pre'])
    r['source'] = expected
    receipt['code'] = {str(Path(k).relative_to(ROOT)):v for k,v in before['sha256'].items()
                       if str(k).startswith(str(ROOT)+'/ember/') or k==str(ROOT/'experiments/resource_bind_startup.py')}
    receipt['release'] = read(OUT/f"release-{r['claim']}.json")['lease']
    assert receipt['release']['state']=='released'
    guard=(read(p/'config.json'),env,setup['argv'][:3],stages['worker_plan'],stages['policy'],
           receipt['archive_digest'],receipt['commit'],receipt['files']['versions.json'],receipt['files']['prompts.json'])
    return guard,dict(metrics=r,ranks=ranks,stages=stages,evidence=receipt)


def main():
    RESULT.mkdir(parents=True,exist_ok=True)
    data = {}
    controls = {}
    for path in sorted(OUT.glob('*/engine.json'), key=lambda p:p.stat().st_mtime):
        run = path.parent.name
        guard, info = check(path.parent)
        if run != 'roundtrip':
            ref = controls.setdefault(info['metrics']['gpu'],guard)
            assert guard == ref, [i for i,(a,b) in enumerate(zip(guard,ref)) if a!=b]
        data[run]=info
    assert data['generic']['evidence']['code']==data['planned']['evidence']['code']
    assert all(x in data for x in ('base','generic','planned'))
    fields=('run','source','gpu','ready','first','done','binding_ms','metadata_ms','prepare_ms',
            'pre','tail_ms','native_bind_ms','weight_ready','graph_submit','handover','graph_build_ms',
            'steady_tps','batch_tps','inflight','groups','startup_mib','request_mib','preemptions','n')
    with STEM.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        for name,item in data.items():
            r=item['metrics']
            writer.writerow(r)
            print(name,*[round(r[k],3) for k in fields[3:-2]])
    write(RESULT/'analysis.json',data)
    archived=[]
    for archive in ARCHIVES:
        files=sorted((RUNS/archive).rglob('ember.json'))
        assert files
        values=[archive_check(p,i) for i,p in enumerate(files)]
        archived.extend(values)
        from statistics import median
        print(archive,'median ms',*(round(median(v['times_ms'][k] for v in values),3)
                                     for k in ('compile','archive')))
    write(RESULT/'archives.json',archived)
    print('archive records',len(archived),'total bindings',sum(a['bindings'] for a in archived))


if __name__=='__main__':
    main()
