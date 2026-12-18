"""Recheck full-depth LoRA on h20 from the measured inputs, outputs and clocks."""
import csv
from datetime import datetime
import json
from pathlib import Path
import sys

from experiments.extensions_report import rate
from experiments.feature_validation import PREV
from experiments.lora_graph_report import folder
from experiments.service_report import ROOT, OUT, PRECISION, audit, phases, time_local
from experiments.startup_fairness import read, write, summarize


def report(output, stage):
    peers = (OUT, PRECISION, ROOT)
    base = audit(folder('p14f-bench'),peers=peers)
    save = folder(stage+'-save')
    layout = read(save/'save.json')['layout']
    assert read(save/'save.json')['tokens']==read(PREV/'events.json')[0]['token_ids']
    assert len(layout['targets'])==192 and layout['rank']==16 and layout['slots']==2
    cfg = dict(base['configuration'],archive=str(ROOT/('archive-'+stage)))
    proofs, checks, graphs, leases, rows = {}, {}, {}, {}, []
    for tag in (stage+'-save',stage+'control-service',stage+'-service',stage+'plain-bench',stage+'-bench',
                stage+'r-bench',stage+'rplain-bench'):
        path = folder(tag)
        plain = tag.endswith('plain-bench')
        current = audit(path,peers=peers)
        current['source_files'] = read(path/'before.json')['sha256']
        proofs[tag] = current
        original = proofs[stage+'-save']
        assert current['commit']==base['commit']
        assert current['archive']==(base if plain else original)['archive']
        assert all(v==original['source_files'][p] for p,v in current['source_files'].items()
                   if '/Ember/ember/' in p or '/p16-' in p)
        a = read(path/'allocation.json')
        use, = [r for r in a['my_allocations'] if r['state']=='active' and
                set('4567')<=set(r['active_gpu_ids']) and
                datetime.fromisoformat(r['start'])<=datetime.fromisoformat(a['now'])<datetime.fromisoformat(r['end'])]
        leases[use['id']] = dict(gpus=use['gpu_ids'],start=time_local(use['start']),end=time_local(use['end']),
                                 kind=use['kind'],retained=use['kind']=='reservation')
        engine = read(path/'engine.json')
        stats = read(path/'summary.json')
        rows.append(dict(stage=tag,**stats))
        row = rows[-1]
        assert stats['preemptions']==engine['kv_preemptions']==0
        assert stats['groups']==engine['memory_budget']['kv_group_limit']
        for r,prior in zip(engine['rank_startup'],read(save/'engine.json')['rank_startup'],strict=True):
            if plain:
                assert 'lora_graph' not in r['stages']
            else:
                g = r['stages']['lora_graph']
                assert g==prior['stages']['lora_graph'] and g['layout']==layout
                row['bank_bytes'] = g['bytes']
        start = read(path/'clock.json')['start']
        ready = read(path/'marks.json')['ready']
        assert stats['ready']==(ready-start)/1e9
        if tag.endswith('save'):
            continue
        phases(path)
        assert read(path/'prompts.json')==read(PREV/'prompts.json')
        assert all(not r['graph_materialize']['warmup_forward_calls'] for r in engine['rank_startup'])
        if tag.endswith('bench'):
            assert current['configuration']==(base['configuration'] if plain else cfg)
            assert current['flags']==base['flags']
            events = read(path/'events.json')
            assert all(stats[k]==v for k,v in summarize(events,start,ready,64).items())
            assert stats['steady_tokens']==65536 and stats['inflight']>63.9 and stats['agree_bf16']==133
            assert len(events)==133 and all((x['token_ids'],x['text'])==(y['token_ids'],y['text'])
                    for x,y in zip(events,read(PREV/'events.json'),strict=True))
            samples = [json.loads(line) for line in (path/'memory.jsonl').read_text().splitlines()]
            for key,lo,hi in [('startup_mib',start,ready),('request_mib',stats['begin'],stats['end'])]:
                assert stats[key]==max(d['used_bytes'] for s in samples if lo<=s['perf_ns']<=hi
                                       for d in s['devices'].values())/2**20
            continue
        assert current['configuration']==dict(cfg,max_inflight_requests=8,max_inflight_tokens=4096)
        assert current['flags']==dict(base['flags'],EMBER_IMPORT_AUDIT='1')
        data = read(path/'service.json')
        assert data['verified'] and data['control']==('control' in tag)
        assert data['slots']=={'right':1} and data['left']!=data['right'] and len(data['survivor'])==96
        assert all('ember.weights.lora_kernel' not in r['stages']['imports']['ready']['loaded']
                   for r in engine['rank_startup'])
        checks[tag] = data
        for k in ('active','base'):
            row[k+'_tps'],row[k+'_mib'] = rate(path,data[k])
        row['cold16'] = data['cold16']
        row['swap'] = data['update_seconds']
        for key in ('lora_replays','lora_rows'):
            value, = {r[key] for r in engine['rank_final']}
            row[key] = value
        for r in engine['rank_final']:
            assert r['graph_replay_buckets']['8']==(255 if data['control'] else 555)
            assert sum(r['graph_replay_buckets'].values())==r['decode_async_submissions']==255+row['lora_replays']
    a,b = checks.values()
    for field in ('cold','warm','pad','isolated','left','right','survivor'):
        assert a[field]==b[field]
    for field in ('active','base'):
        assert a[field]['rows']==b[field]['rows']
    assert a['active']['rows'][:2]==a['base']['rows'][:2]
    assert len(set(map(tuple,a['active']['rows'])))==3
    for rank in range(cfg['world_size']):
        root = Path(cfg['archive'])/f'rank_{rank}'
        assert read(root/'ember.json')['execution_resources']['contracts']['lora_decode']==layout
        groups = {}
        for kind in ('decode','adapter'):
            counts = {}
            for p in root.glob(f'graph_*_{kind}_*.json'):
                count = sum('_routed_up' in n['params']['function_name'] for n in read(p)['nodes']
                            if n['type']=='KernelNode')
                assert count==(192 if kind=='adapter' else 0)
                counts[int(p.stem.split('_')[-1])] = count
            groups[kind] = counts
        assert set(groups['decode'])==set(read(save/'engine.json')['rank_startup'][rank]['stages']['decode_buckets'])
        assert set(groups['adapter'])=={k for k in groups['decode'] if k<=layout['max_group_rows']}
        graphs[rank] = groups
    compat = folder('p15ccompat-service')
    older = audit(compat,peers=peers)
    assert older['archive']==audit(folder('p15c-save'),peers=peers)['archive']
    assert read(compat/'service.json')['verified']
    assert read(compat/'service.json')['active']['rows']==read(folder('p15c-service')/'service.json')['active']['rows']
    older['source_files'] = read(compat/'before.json')['sha256']
    assert all(v==original['source_files'][p] for p,v in older['source_files'].items() if '/Ember/ember/' in p)
    proofs['p15ccompat-service'] = older
    output.mkdir()
    write(output/'evidence.json',proofs)
    write(output/'gpu-leases.json',leases)
    write(output/'verification.json',dict(layout=layout,graphs=graphs,checks=checks))
    with (output/'timings.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    print('archive',proofs[stage+'-save']['archive'],'speedup',b['active']['tps']/a['active']['tps'])


if __name__=='__main__':
    report(Path(sys.argv[1]),sys.argv[2])
