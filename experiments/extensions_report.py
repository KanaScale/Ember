"""Recompute P12-P14 LOAD and active service measurements from h20 run directories."""
import csv
import json
from hashlib import sha256
from pathlib import Path
import sys

from experiments.service_report import ROOT, OUT, PRECISION, audit, time_local, validate
from experiments.startup_fairness import read, write


def rate(service, arm):
    assert arm['concurrency']==8 and arm['tokens']==1024
    assert arm['tps']==1024e9/(arm['end']-arm['begin'])
    assert len(arm['rows'])==8 and all(len(r)==256 for r in arm['rows'])
    samples = map(json.loads,(service/'memory.jsonl').read_text().splitlines())
    arm['mib'] = max(d['used_bytes'] for r in samples if arm['begin']<=r['perf_ns']<=arm['end']
                     for d in r['devices'].values()) / 2**20
    return arm['tps'],arm['mib']


def report(output, stages):
    proofs, rows, checks, leases = {}, [], {}, []
    peers = (OUT, PRECISION, ROOT)
    base = audit(ROOT/'native-p11r-bench',peers=peers)
    for path in ROOT.glob('p1[234]*.lease'):
        claim = read(path)['lease']
        done = read(path.with_suffix('.release'))['lease']
        assert claim['id']==done['id'] and done['state']=='released' and not done['active_gpu_ids']
        service = ROOT/f'native-{path.stem}-service'
        assert read(service/'cleanup.json')==dict(remaining=[],errors=[])
        assert read(service/'before.json')==read(service/'after.json')
        leases.append(dict(job=path.stem,id=claim['id'],gpus=claim['gpu_ids'],
                           start=time_local(claim['start']),released=time_local(done['end'])))
    for name in ('p11r', *stages):
        folder = ROOT/f'native-{name}-bench'
        proof, row = validate(folder,base)
        service = ROOT/f'native-{name}-service'
        check = audit(service,peers=peers)
        assert check['archive']==base['archive'] and check['commit']==base['commit']
        cfg = dict(base['configuration'])
        if name.startswith(('p13','p14')):
            cfg.update(max_inflight_requests=8,max_inflight_tokens=4096)
        assert check['configuration']==cfg
        files = read(service/'before.json')['sha256']
        assert all(files[k]==v for k,v in proof['source_files'].items() if '/Ember/ember/' in k)
        proof['service'] = check
        proofs[name] = proof
        doc = read(service/'service.json')
        counts = [x['count'] for x in doc['imports']]
        assert doc['verified'] and len(counts)==5
        result = doc['result']
        mixed = result['mixed']
        assert not mixed['preemptions']
        assert mixed['output']==sha256(json.dumps(mixed['rows']).encode()).hexdigest()
        if name!='p11r':
            assert mixed['rows']==checks['p11r']['result']['mixed']['rows']
            assert mixed['bytes']==128*(7*4*8+4)
            assert len(result['top_k_p'])==24
        if 'priority' in result:
            priority = result['priority']
            assert priority['status']==429 and priority['order']==[1,3,5,6,2,7,0,4]
            assert priority['stats']['rejected']==4 and not priority['stats']['requests']
        if 'lora' in result:
            lora = result['lora']
            assert lora['joined']>=192 and len(lora['plans'])==4
            assert len(set(map(tuple,lora['single'])))==3
            for i,k in enumerate([0,0,1,1,1,2,2,2]):
                for actual, ref in ((lora['mixed_scores'][i],lora['reference'][k][i]),
                                    (lora['cold'][i],lora['cold_reference'][i])):
                    assert actual['token_ids']==ref['token_ids'] and len(actual['token_ids'])==16
                    assert actual['logprobs']==ref['logprobs'] and len(actual['logprobs'])==16
                assert lora['adapters']['rows'][i][:16]==lora['mixed_scores'][i]['token_ids']
            for arm in ('base','adapters'):
                print(name,arm,rate(service,lora[arm]))
            print('joined',lora['joined'],'base matches',lora['base_matches'],'plans',lora['plans'][0])
        tps,mib = rate(service,mixed)
        summary = read(service/'summary.json')
        assert summary['preemptions']==0
        rows.append(dict(stage=name,**row,controller=counts[0],worker_max=max(counts[1:]),
                         active_ready=summary['ready'],active_groups=summary['groups'],
                         mixed_tps=tps,mixed_mib=mib,bytes=mixed['bytes']))
        checks[name] = doc
    output.mkdir()
    with (output/'timings.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(output/'evidence.json',proofs)
    write(output/'service.json',checks)
    write(output/'gpu-leases.json',sorted(leases,key=lambda l:l['start']))
    for row in rows:
        print(row['stage'],*(round(row[k],4) for k in ('ready','first','done','steady_tps','batch_tps',
              'startup_mib','request_mib','controller','worker_max','active_ready','active_groups',
              'mixed_tps','mixed_mib','bytes')))


if __name__=='__main__':
    report(Path(sys.argv[1]),sys.argv[2:] or ('p12','p13','p14f'))
