"""Check persisted LoRA evidence against the independent P14 reference on h20."""
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

from experiments.service_report import ROOT, OUT, PRECISION, audit, time_local, validate
from experiments.startup_fairness import read, write
from experiments.extensions_report import rate


def folder(tag):
    return ROOT/('native-'+tag)


def summarize(output, stage, plain):
    peers = (OUT, PRECISION, ROOT)
    base = audit(folder('p14f-bench'),peers=peers)
    expected = read(folder('p14f-service')/'service.json')['result']['lora']
    saved = folder(stage+'-save')
    plan = read(saved/'save.json')
    assert plan['tokens']==read(folder('p14f-bench')/'events.json')[0]['token_ids']
    layers = plan['layout']['targets']
    records, rows, proofs, allocations = {}, [], {}, {}
    for tag in [stage+'-save',stage+'control-service',stage+'-service',stage+'-bench',plain+'-bench']:
        path = folder(tag)
        is_plain = tag==plain+'-bench'
        if tag.endswith('-bench'):
            ref = dict(base)
            if not is_plain:
                ref['configuration'] = dict(base['configuration'],archive=str(ROOT/('archive-'+stage)))
                ref['archive'] = proofs[stage+'-save']['archive']
            proof,_ = validate(path,ref)
        else:
            proof = audit(path,peers=peers)
            proof['source_files'] = read(path/'before.json')['sha256']
        assert proof['commit']==base['commit']
        engine = read(path/'engine.json')
        summary = read(path/'summary.json')
        assert summary['preemptions']==0
        state = read(path/'allocation.json')
        now = datetime.fromisoformat(state['now'])
        use, = [r for r in state['my_allocations'] if r['state']=='active'
                and set('4567')<=set(r['active_gpu_ids'])
                and datetime.fromisoformat(r['start'])<=now<datetime.fromisoformat(r['end'])]
        allocations[use['id']] = dict(gpus=use['gpu_ids'],start=time_local(use['start']),end=time_local(use['end']),
                                     kind=use['kind'],retained=use['kind']=='reservation')
        proofs[tag] = proof
        assert all(v==proofs[stage+'-save']['source_files'][p] for p,v in proof['source_files'].items()
                   if '/Ember/ember/' in p)
        if not is_plain:
            assert proof['archive']==proofs[stage+'-save']['archive']
            for r,prior in zip(engine['rank_startup'],read(saved/'engine.json')['rank_startup'],strict=True):
                assert r['stages']['lora_graph']==prior['stages']['lora_graph']
                assert r['stages']['lora_graph']['layout']==plan['layout']
        else:
            assert all('lora_graph' not in r['stages'] for r in engine['rank_startup'])
        row = dict(stage=tag,**summary)
        if tag.endswith('-service'):
            data = read(path/'service.json')
            assert proof['configuration']==dict(base['configuration'],archive=str(ROOT/('archive-'+stage)),
                                                max_inflight_requests=8,max_inflight_tokens=4096)
            assert summary['groups']==449
            assert data['verified'] and data['control']==('control' in tag)
            assert not engine['startup_stages']['coordinator_torch_loaded']
            assert all(r['stages']['native_bootstrap'] and not r['graph_materialize']['warmup_forward_calls']
                       and not r['stages']['prefill_warmup_forward_calls'] for r in engine['rank_startup'])
            assert proof['flags']==dict(base['flags'],EMBER_IMPORT_AUDIT='1')
            assert all(read(path/(check+'.json'))['first_difference']==[] for check in ('cold','warm','full','base','pad'))
            assert read(path/'cold.json')['rows']==[r['token_ids'] for r in expected['cold']]
            assert read(path/'warm.json')['rows']==[r['token_ids'] for r in expected['mixed_scores']]
            for arm,ref in [('active','adapters'),('base','base')]:
                assert data[arm]['rows']==expected[ref]['rows']
                row[arm+'_tps'],row[arm+'_mib'] = rate(path,data[arm])
                data[arm]['digest'] = sha256(json.dumps(data[arm]['rows']).encode()).hexdigest()
            row['cold16'] = data['cold16_seconds']
            for name in ('lora_replays','lora_rows'):
                values = {r[name] for r in engine['rank_final']}
                assert len(values)==1
                row[name] = values.pop()
                assert row[name]==0 if data['control'] else row[name]>=255
            for r in engine['rank_final']:
                assert sum(r['graph_replay_buckets'].values())==r['decode_async_submissions']==255+row['lora_replays']
            assert all('ember.weights.lora_kernel' not in r['stages']['imports']['ready']['loaded']
                       for r in engine['rank_startup'])
            records[tag] = data
        rows.append(row)
    assert records[stage+'-service']['survivors']==records[stage+'control-service']['survivors']
    assert all(len(r)==64 for r in records[stage+'-service']['survivors'])
    cfg = read(saved/'config.json')
    sizes = {}
    for r in range(cfg['world_size']):
        root = Path(cfg['archive'])/f'rank_{r}'
        desc = read(root/'ember.json')['execution_resources']['contracts']
        assert desc['lora_decode']==plan['layout']
        graph_counts = {}
        for f in root.glob('graph_*_decode_*.json'):
            kernels = [n['params']['function_name'] for n in read(f)['nodes'] if n['type']=='KernelNode']
            count = sum('_expand' in k for k in kernels)
            assert count==len(layers)
            graph_counts[f.stem.split('_')[-1]] = dict(expand=count,gemv=sum('gemv' in k.lower() for k in kernels))
        assert set(map(int,graph_counts))==set(read(saved/'engine.json')['rank_startup'][r]['stages']['decode_buckets'])
        sizes[r]=graph_counts
    output.mkdir()
    write(output/'evidence.json',proofs)
    write(output/'gpu-leases.json',allocations)
    write(output/'verification.json',dict(plan=plan,graphs=sizes,checks=records))
    with (output/'timings.csv').open('w',newline='') as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row['stage'],*(round(row.get(k,-1),4) for k in ('ready','wall','active_tps','base_tps','active_mib',
            'base_mib','lora_replays','lora_rows','cold16','done','steady_tps','request_mib')))
    print('archive',proofs[stage+'-save']['archive'],sizes[0],allocations)


if __name__=='__main__':
    summarize(Path(sys.argv[1]),*sys.argv[2:])
