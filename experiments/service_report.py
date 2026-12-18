"""Audit the incremental P5-P9 LOAD measurements on h20 against the P4 archive."""
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

from experiments.feature_report import audit
from experiments.feature_validation import OUT, PREV, PRECISION
from experiments.startup_fairness import RUNS, read, write, summarize

ROOT = RUNS / 'service-20261217'
Z = timezone(timedelta(hours=8))


def time_local(value):
    return datetime.fromisoformat(value).astimezone(Z).isoformat(timespec='seconds')


def phases(folder):
    start = read(folder/'clock.json')['start']/1e9
    engine = read(folder/'engine.json')
    stages = [r['stages'] for r in engine['rank_startup']]
    def last(k):
        key = k+'_monotonic'
        return max((s if key in s else s['weight_pipeline'])[key] for s in stages)-start
    times = {name:last(name) for name in ('primary_started','primary_ready','device',
             'communication','data_ready','materialized','graphs_ready')}
    assert all(s['weight_pipeline']['bytes']==16382076928 and s['native_bootstrap'] for s in stages)
    assert all(s['prefill_warmup_forward_calls']==0 for s in stages)
    assert not engine['startup_stages']['coordinator_torch_loaded']
    return times


def validate(folder, baseline):
    proof = audit(folder,peers=(OUT,PRECISION,ROOT))
    stats = read(folder/'summary.json')
    assert stats['preemptions']==0 and stats['groups']==449
    assert proof['commit']==baseline['commit']
    assert proof['archive']==baseline['archive']
    assert proof['configuration']==baseline['configuration']
    assert proof['flags']==baseline['flags']
    assert read(folder/'prompts.json')==read(PREV/'prompts.json')
    records = read(folder/'events.json')
    start = read(folder/'clock.json')['start']
    ready = read(folder/'marks.json')['ready']
    assert stats['ready']==(ready-start)/1e9
    assert all(stats[k]==v for k,v in summarize(records,start,ready,64).items())
    assert stats['steady_tokens']==65536 and stats['steps']==1024 and stats['inflight']>63.9
    assert len(records)==133
    assert all((a['token_ids'],a['text'])==(b['token_ids'],b['text'])
               for a,b in zip(records,read(PREV/'events.json'),strict=True))
    samples = [json.loads(s) for s in (folder/'memory.jsonl').read_text().splitlines()]
    def peak(a,b):
        return max(d['used_bytes'] for r in samples if a<=r['perf_ns']<=b for d in r['devices'].values())/2**20
    assert stats['startup_mib']==peak(start,ready)
    assert stats['request_mib']==peak(stats['begin'],stats['end'])
    proof['source_files'] = read(folder/'before.json')['sha256']
    proof['output'] = sha256(json.dumps([r['token_ids'] for r in records]).encode()).hexdigest()
    return proof, {k:stats[k] for k in ('ready','first','done','steady_tps','batch_tps','inflight',
                    'startup_mib','request_mib','preemptions','agree_bf16')} | phases(folder)


def report(output):
    proof, results, checks, allocations = {}, [], {}, []
    base = OUT/'native-f-bench'
    baseline = audit(base,peers=(OUT,PRECISION,ROOT))
    for lease in sorted(ROOT.glob('*.lease')):
        original = read(lease)['lease']
        released = read(lease.with_suffix('.release'))['lease']
        assert released['id']==original['id'] and not released['active_gpu_ids'] and released['state']=='released'
        allocations.append(dict(job=lease.stem,id=original['id'],gpus=original['gpu_ids'],
                                start=time_local(original['start']),released=time_local(released['end'])))
    for name in ('p4','p5','p6','p7','p8','p9','p4r','p9r'):
        folder = base if name=='p4' else ROOT/f'native-{name}-bench'
        proof[name], row = validate(folder,baseline)
        if name!='p4':
            service = ROOT/f'native-{name}-service'
            extra = audit(service,peers=(OUT,PRECISION,ROOT))
            assert extra['archive']==baseline['archive']
            doc = read(service/'service.json')
            assert doc['verified']
            checks[name] = doc
            proof[name]['check'] = extra
            counts = [x['count'] for x in doc['imports']]
            row.update(controller=counts[0],worker_max=max(counts[1:]))
            if name.startswith('p9'):
                doc['http32'] = (doc['result']['first_done']-read(service/'clock.json')['start'])/1e9
        else:
            row.update(controller=None,worker_max=None)
        results.append(dict(stage=name,**row))
    original = proof['p4']['source_files']
    assert all(proof['p4r']['source_files'][f]==v for f,v in original.items() if '/Ember/ember/' in f)
    output.mkdir()
    with (output/'timings.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    write(output/'evidence.json',proof)
    write(output/'service.json',checks)
    write(output/'gpu-leases.json',sorted(allocations,key=lambda a:a['start']))
    print('archive',baseline['archive'],'HTTP',checks['p9r']['http32'])
    for r in results:
        print(r['stage'],*(round(r[k],4) for k in ('device','graphs_ready','ready','first','done',
              'steady_tps','batch_tps','startup_mib','request_mib')),r['worker_max'])


if __name__=='__main__':
    report(Path(sys.argv[1]))
