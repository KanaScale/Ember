"""Verify the P3/P4 LOAD clocks, devices, outputs and SAVE evidence on h20."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from experiments.feature_validation import OUT, PREV, read
from experiments.startup_fairness import summarize


def hash_file(p):
    return sha256(p.read_bytes()).hexdigest()


def audit(folder, *, peers=None, groups=1):
    a, b = (read(folder/f'{side}.json') for side in ('before','after'))
    if folder.name.endswith('-save'):
        assert a['archive'] is None
        a['archive'] = b['archive']
    assert a == b and b['archive']
    assert read(folder/'cleanup.json') == dict(remaining=[], errors=[])
    allocation = read(folder/'allocation.json')
    monitor = allocation['monitor']
    assert monitor['fresh'] and not monitor['error']
    # The scheduler samples asynchronously. Account for every stale process by
    # matching the last completed job on that card, then check live NVML samples.
    stale = {k: {p['pid'] for p in rows} for k, rows in monitor['processes'].items()}
    if any(stale.values()):
        prior = max((read(p)['start'],p.parent) for root in (peers or (folder.parent,))
                    for p in root.glob('*/clock.json')
                    if read(p)['start'] < read(folder/'clock.json')['start'])[1]
        assert read(prior/'cleanup.json') == dict(remaining=[], errors=[])
        prev = list(map(json.loads,(prior/'memory.jsonl').read_text().splitlines()))
        assert prev[-1]['perf_ns'] < read(folder/'clock.json')['start']
        for k, ids in stale.items():
            assert ids <= {p for t in prev for p in t['devices'][k]['compute_pids']}
    now = list(map(json.loads,(folder/'memory.jsonl').read_text().splitlines()))
    for k, ids in stale.items():
        assert not now[0]['devices'][k]['compute_pids']
        assert all(len(t['devices'][k]['compute_pids'])<=1 for t in now)
        assert not ids.intersection(p for t in now for p in t['devices'][k]['compute_pids'])
    cmd = read(folder/'command.json')
    assert cmd['cpu'] == list(range(90,180)) and cmd['env']['CUDA_VISIBLE_DEVICES'] == '4,5,6,7'
    assert read(folder/'cache.json')['all_resident']
    cfg = read(folder/'config.json')
    report = read(folder/'engine.json')
    width = cfg.get('world_size',4)
    assert sorted(r['rank'] for r in report['rank_startup']) == sorted(list(range(width))*groups)
    if groups>1:
        assert report['dp']['dp_size']==groups and len(report['dp']['replicas'])==groups
        assert all(sorted(r['rank'] for r in s['rank_startup'])==list(range(width))
                   for s in report['dp']['replicas'])
    if cfg['mode']=='load':
        assert not any(v['cuda_capture_calls'] for v in report['rank_final'])
    paths = ('ember/models/weight_only_kernel.py','ember/models/weight_only.py',
             'ember/models/visual_tokens.py','ember/vision.py','experiments/feature_validation.py',
             'foundry/libcuda_hook.so', 'libember_transfer-v2.so')
    return dict(commit=a['commit'], archive=sha256(json.dumps(a['archive'],sort_keys=True).encode()).hexdigest(),
                inputs={k:v for k,v in a['sha256'].items() if k.endswith(paths)},
                evidence={p.name:hash_file(p) for p in sorted(folder.iterdir()) if p.is_file()},
                configuration=cfg, flags=cmd['env'], startup=(report['startup_stages'] if groups==1 else
                    [s['startup_stages'] for s in report['dp']['replicas']]))


def main(output):
    root = Path(output)
    rows, evidence = [], {}
    base = read(PREV/'events.json')
    prompts = read(PREV/'prompts.json')
    names = ['dense-b','q4-b','q4v-b','q4-c','q4v-c','native-c','native-e','lora-e']
    for name in names:
        folder = OUT/(name+'-bench')
        proof = evidence[name] = audit(folder)
        cfg = proof['configuration'].copy()
        assert cfg['load_device_memory_budget_mib']==32008
        cfg.pop('model')
        cfg.pop('archive')
        if not rows:
            common = cfg
        assert cfg == common and read(folder/'prompts.json') == prompts
        assert 'EMBER_IMPORT_AUDIT' not in proof['flags']
        records = read(folder/'events.json')
        s = read(folder/'summary.json')
        start = read(folder/'clock.json')['start']
        ready = read(folder/'marks.json')['ready']
        assert all(s[k]==v for k,v in summarize(records,start,ready,64).items())
        assert s['steady_tokens']==65536 and s['steps']==1024 and s['inflight']>63.9
        assert s['preemptions']==0 and s['request_mib']<=32768
        memory = list(map(json.loads, (folder/'memory.jsonl').read_text().splitlines()))
        def peak(lo,hi):
            return max(d['used_bytes'] for t in memory if lo<=t['perf_ns']<=hi
                       for d in t['devices'].values())/2**20
        assert peak(start,ready)==s['startup_mib'] and peak(s['begin'],s['end'])==s['request_mib']
        assert all(len(d['compute_pids']) <= 1 for r in memory for d in r['devices'].values())
        ref = sum((r['token_ids'],r['text'])==(b['token_ids'],b['text'])
                  for r,b in zip(records,base,strict=True))
        assert s['agree_bf16']==ref
        if name.startswith(('native','dense')):
            assert ref==133
        if name.startswith('q4v'):
            other = read(OUT/(name.replace('q4v','q4')+'-bench/events.json'))
            assert all((a['token_ids'],a['text'])==(b['token_ids'],b['text'])
                       for a,b in zip(records,other,strict=True))
        proof['output'] = sha256(json.dumps([(r['token_ids'],r['text']) for r in records]).encode()).hexdigest()
        engine = read(folder/'engine.json')
        stages = [r['stages'] for r in engine['rank_startup']]
        proof['milestones'] = {k:max(v.get(k,0) for v in stages) for k in (
            'model_created','communication_ready','before_materialize','graphs_ready')}
        timing = records[0]['times']
        row = dict(name=name, **{k:s[k] for k in ('ready','first','done','steady_tps','batch_tps',
                    'startup_mib','request_mib','inflight','groups','preemptions','agree_bf16')},
                   first_tpot_ms=(timing[-1]-timing[0])/31e6)
        rows.append(row)
        print(name,*[round(v,3) for v in list(row.values())[1:]])
        if name.startswith(('native','lora')):
            continue
        source = OUT/(name+'-save')
        load = OUT/(name+'-load')
        proof.update(save=audit(source), load=audit(load))
        assert proof['archive']==proof['save']['archive']==proof['load']['archive']
        assert read(source/'checks.json')==read(load/'checks.json')
        checks=read(load/'checks.json')
        assert len(checks)==4 and all(len(v['graphs'])==10 and
            all(g['max_absolute_error']==0 for g in v['graphs']) for v in checks)
        assert read(load/'first.json')['token_ids']==read(source/'first.json')['token_ids']==records[0]['token_ids']
        st = [r['stages'] for r in read(load/'engine.json')['rank_startup']]
        proof['import_snapshots'] = [r['imports'] for r in st]
        proof['transfers'] = [r['weight_pipeline']['bytes'] for r in st]
        if name.startswith('q4v'):
            vis = read(load/'vision.json')
            assert [r['tokens'] for r in vis]==[r['tokens'] for r in read(source/'vision.json')]
            assert vis[0]['tokens']==vis[2]['tokens']!=vis[1]['tokens']
            proof['image_check'] = vis
    d = OUT/'native-extra-d'
    a=read(d/'adapter.json')
    t=read(d/'tokens.json')
    assert a['base']==a['restored']!=a['active'] and t[0]==t[2]!=t[1]
    assert read(OUT/'lora-e-bench/first.json')['token_ids']==t[1]
    extra = dict(proof=audit(d),adapter=a,kernels=read(d/'kernels.json'),vision=read(OUT/'vision-cpu.json'))
    root.mkdir(parents=True,exist_ok=False)
    with (root/'timings.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (root/'analysis.json').write_text(json.dumps(dict(groups=evidence,extra=extra),indent=2)+'\n')


if __name__=='__main__':
    import sys
    main(sys.argv[1])
