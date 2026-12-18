"""Audit request cancellation and mixed sampling against the same P9 LOAD."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from experiments.service_report import ROOT, OUT, PRECISION, audit, time_local, validate
from experiments.startup_fairness import read, write


def report(output, stages):
    proof, results, checks, leases = {}, [], {}, []
    peers = (OUT, PRECISION, ROOT)
    base = audit(ROOT/'native-p9r-bench', peers=peers)
    for lease in sorted(ROOT.glob('p1*.lease')):
        original = read(lease)['lease']
        released = read(lease.with_suffix('.release'))['lease']
        assert original['id'] == released['id'] and released['state']=='released' and not released['active_gpu_ids']
        leases.append(dict(job=lease.stem, id=original['id'], gpus=original['gpu_ids'],
                           start=time_local(original['start']), released=time_local(released['end'])))
    previous = None
    for name in ('p9r', *stages):
        folder = ROOT/f'native-{name}-bench'
        proof[name], row = validate(folder, base)
        service = ROOT/f'native-{name}-service'
        check = audit(service, peers=peers)
        assert check['configuration']==base['configuration'] and check['archive']==base['archive']
        files = read(service/'before.json')['sha256']
        assert all(files[k]==v for k,v in proof[name]['source_files'].items() if '/Ember/ember/' in k)
        proof[name]['check'] = check
        doc = read(service/'service.json')
        counts = [x['count'] for x in doc['imports']]
        assert doc['verified'] and counts==[946,2470,2470,2470,2470]
        results.append(dict(stage=name, **row, controller=counts[0], worker_max=max(counts[1:])))
        if name=='p9r':
            continue
        checks[name] = doc
        mixed = doc['result']['mixed']
        assert mixed['tokens']==1024 and mixed['concurrency']==8 and not mixed['preemptions']
        assert mixed['tps']==1024e9/(mixed['end']-mixed['begin'])
        assert sha256(json.dumps(mixed['rows']).encode()).hexdigest()==mixed['output']
        assert len(mixed['rows'])==8 and all(len(r)==256 for r in mixed['rows'])
        if previous:
            assert mixed['rows']==previous['rows']
            assert mixed['bytes'] < previous['bytes']
        if name.startswith('p10'):
            previous = mixed
        samples = map(json.loads,(service/'memory.jsonl').read_text().splitlines())
        mixed['request_mib'] = max(d['used_bytes'] for r in samples if mixed['begin']<=r['perf_ns']<=mixed['end']
                                   for d in r['devices'].values()) / 2**20
        print(name,'mixed',mixed['tps'],mixed['bytes']/2**20,mixed['request_mib'])
    output.mkdir()
    with (output/'timings.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    write(output/'evidence.json',proof)
    write(output/'service.json',checks)
    write(output/'gpu-leases.json',sorted(leases,key=lambda a:a['start']))
    for r in results:
        print(r['stage'],*(round(r[k],4) for k in ('device','graphs_ready','ready','first','done',
              'steady_tps','batch_tps','startup_mib','request_mib')),r['worker_max'])


if __name__=='__main__':
    report(Path(sys.argv[1]),sys.argv[2:] or ('p10d','p11','p11r'))
