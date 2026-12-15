"""Recompute prepared-image activation from TP2 h20 raw events and device samples."""
import hashlib
import json
from pathlib import Path

from experiments.prepared_image import check_generation, verify_prepared
from experiments.startup_fairness import ROOT, RUNS, TP2, read, summarize, digest

OUT = RUNS/'prepared-image-20261215/tp2-operators'
RESULT = ROOT/'experiments/results/prepared-image-20261215/analysis.json'
MIB = 2**20


def checksum(data):
    return digest(json.dumps(data, sort_keys=True))


def identity(d, archive):
    before, after = read(d/'before.json'), read(d/'after.json')
    if d.name == 'SAVE':
        before['archive'] = archive
    assert before == after and after['archive'] == archive
    cleanup = read(d/'cleanup.json')
    assert not cleanup['remaining'] and not cleanup.get('errors')
    sources = {k:v for k,v in after['sha256'].items()
               if k.startswith(str(ROOT/'ember') + '/') or k.endswith('.so')}
    meta = dict(commit=before['commit'], status=checksum(before['status']), sources=checksum(sources),
                patch=hashlib.sha256((d/'changes.patch').read_bytes()).hexdigest(),
                command=checksum(read(d/'command.json')), at=read(d/'allocation.json')['now'])
    return meta, sources


def compare(rows, prompts, refs):
    for row, prompt in zip(rows, prompts, strict=True):
        ref = refs[digest(prompt)]
        assert row['token_ids'] == ref['token_ids'] and digest(row['text']) == ref['text_sha256']


def probe(d, saved, refs):
    prepared = read(d/'prepared.json')
    assert prepared['shard_opens'] == 0
    verify_prepared(prepared['ranks'])
    out = []
    for gen in (1, 2):
        checks = read(d/f'checks{gen}.json')
        engine = read(d/f'engine{gen}.json')
        check_generation(prepared['ranks'], engine, checks['parked'], gen)
        compare(checks['replies'], read(d/'prompts.json')[:5], refs)
        assert checks['graphs'] == saved and checks['shard_opens'] > 0
        assert all(len(rank)==len(r['prefill']) and all(test['equal'] for test in rank)
                   for rank, r in zip(checks['kv'], prepared['ranks'], strict=True))
        out.append(dict(generation=gen, ready=engine['startup_seconds'], opens=checks['shard_opens'],
                        kv_groups=engine['memory_budget']['kv_group_limit'], replies=len(checks['replies']),
                        decode=sum(len(x['graphs']) for x in saved), kv=sum(map(len,checks['kv']))))
    return dict(prepare_opens=prepared['shard_opens'], generations=out)


def measure(d, refs, cfg, command):
    assert read(d/'config.json') == cfg
    cmd = read(d/'command.json')
    assert cmd['env'] == command['env'] and cmd['cpu'] == command['cpu']
    assert read(d/'prompts.json') == read(OUT/'warm/prompts.json')
    rows, marks, engine = [read(d/f'{name}.json') for name in ('events', 'marks', 'engine')]
    compare(rows, read(d/'prompts.json'), refs)
    warm, park, idle = [read(d/f'{name}.json') for name in ('warm', 'park', 'idle')]
    image = d.name.startswith('image')
    mode = 'activate' if image else 'warm'
    assert engine['startup_stages']['resident'] == mode
    samples = [json.loads(s) for s in (d/'memory.jsonl').read_bytes().splitlines()]

    def peak(left, right):
        return max(device['used_bytes'] for row in samples if left <= row['perf_ns'] <= right
                   for device in row['devices'].values())/MIB

    start = marks['entry']
    r = summarize(rows, start, marks['ready'], read(d/'spec.json')['concurrency'])
    r.update(warm_seconds=(warm['end']-warm['start'])/1e9, mode=mode,
             warm_prepare_activation=(rows[0]['done']-warm['start'])/1e9-(warm['idle_end']-warm['end'])/1e9,
             matches=len(rows), groups=engine['memory_budget']['kv_group_limit'],
             preemptions=engine['kv_preemptions'], startup_mib=peak(start, marks['ready']),
             request_mib=peak(r.pop('begin'), r.pop('end')), park_mib=peak(park['end'], idle['end']),
             warm_mib=peak(warm['end'], warm['idle_end']), park_ms=(park['end']-park['begin'])/1e6,
             idle_baseline_mib=max(x['used_bytes'] for x in samples[0]['devices'].values())/MIB,
             hot=read(d/'cache.json'))
    assert not r['preemptions'] and r['request_mib'] <= 48*1024
    if image:
        prep = read(d/'prepared.json')
        ranks = prep['ranks']
        verify_prepared(ranks)
        check_generation(ranks, engine, park['ranks'], 1)
        r['warm_prepare_activation'] -= (prep['idle_end']-prep['end'])/1e9
        r.update(prepare=(prep['end']-prep['start'])/1e9, prepare_peak_mib=peak(prep['start'],prep['end']),
                 prepared_mib=peak(prep['end'],prep['idle_end']),
                 prepared_device_mib=max(x['used_bytes'] for x in ranks)/MIB,
                 scratch_prepare_mib=max(x['preparation']['before_scratch_unmap']-
                                         x['preparation']['after_scratch_unmap'] for x in ranks)/MIB,
                 private_blas_mib=max(x['preparation'].get('private_blas_bytes',0) for x in ranks)/MIB)
        assert all(not x['weight']['generation'] for x in ranks)
        assert all(x['pid']==y['pid'] for x,y in zip(ranks,warm['ranks'],strict=True))
    t0 = start/1e9
    stages = [x['stages'] for x in engine['rank_startup']]
    pipes = [s['weight_pipeline'] for s in stages]
    r.update(first_h2d=min(w['first_h2d_monotonic'] for w in pipes)-t0,
             weight_ready=max(w['data_ready_monotonic'] for w in pipes)-t0,
             transfer=max(w['total_seconds'] for w in pipes), weight_bytes=pipes[0]['bytes'],
             h2d=pipes[0]['chunks'], optimizations=checksum(stages[0]['optimizations']))
    slots = engine['rank_startup'][0]['resident']
    r.update(scratch_mib=slots['scratch']['resident_bytes']/MIB,
             parked_increment_mib=r['park_mib']-r['idle_baseline_mib'])
    keys = ('graph_replay_buckets', 'mixed_forward_batches', 'mixed_forward_decode_rows', 'prefill_tokens')
    r['work'] = {k:engine['rank_final'][0][k] for k in keys}
    for a,f,p in zip(engine['rank_startup'],engine['rank_final'],park['ranks'],strict=True):
        assert not a['cuda_capture_calls'] and not f['cuda_capture_calls'] and not f['eager_batch_sizes']
        assert not p['weight']['resident_bytes'] and not p['kv_bytes'] and not p['scratch']['resident_bytes']
        assert all(f[k] == r['work'][k] for k in keys)
        w = a['stages']['weight_pipeline']
        assert w['transfer_plan'] and w['bytes']==r['weight_bytes'] and w['chunks']==r['h2d']
    return r


def report():
    refs = {v['prompt_sha256']:v for v in read(TP2/'evidence/tokens.json')}
    archive = read(OUT/'SAVE/after.json')['archive']
    saved = read(OUT/'SAVE/summary.json')['graph_checks']
    cfg, cmd = read(OUT/'warm2/config.json'), read(OUT/'warm2/command.json')
    runs = ['SAVE', 'probe', 'warm', 'image', 'probe2', 'image2', 'warm2']
    stamps, sources = {}, {}
    for n in runs:
        stamps[n], sources[n] = identity(OUT/n, archive)
    for n in ('', '2'):
        assert sources['probe'+n] == sources['warm'+n] == sources['image'+n]
    for path, h in sources['warm2'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == h, path
    tests = {n:probe(OUT/n, saved, refs) for n in runs if n.startswith('probe')}
    measures = {n:measure(OUT/n, refs, cfg, cmd) for n in runs if n.startswith(('image','warm'))}
    deltas = {}
    for suffix in ('','2'):
        a, b = measures['warm'+suffix], measures['image'+suffix]
        for k in ('work','groups','weight_bytes','h2d','optimizations'):
            assert a[k] == b[k], k
        deltas['image'+suffix] = dict(first_gain=a['first']-b['first'], done_gain=a['done']-b['done'],
                                     done_pct=100*(1-b['done']/a['done']),
                                     steady_pct=100*(b['steady_tps']/a['steady_tps']-1))
    data = dict(stamps=stamps, config=cfg, cpu=cmd['cpu'], archive_digest=checksum(archive),
                save=read(OUT/'SAVE/cost.json'), complete=archive['complete.json'],
                flags={k:v for k,v in cmd['env'].items() if k.startswith('EMBER_') or k=='CUDA_VISIBLE_DEVICES'},
                active=read(OUT/'image2/engine.json')['rank_startup'][0]['stages']['optimizations'],
                binaries={k:v for k,v in sources['warm2'].items() if k.endswith('.so')},
                probes=tests, measurements=measures, comparisons=deltas)
    RESULT.parent.mkdir(exist_ok=True, parents=True)
    RESULT.write_text(json.dumps(data, indent=2)+'\n')
    for n, r in measures.items():
        print(n, ' '.join(f'{k}={v:.4f}' for k,v in r.items() if isinstance(v,(int,float))))
    print(deltas, checksum(archive)[:12], stamps['warm2']['patch'][:12])
    print(RESULT, hashlib.sha256(RESULT.read_bytes()).hexdigest())


if __name__ == '__main__':
    report()
