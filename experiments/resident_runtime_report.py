"""Recheck the same-archive LOAD comparison using h20 raw events and rank receipts."""
from hashlib import sha256
import json
from pathlib import Path

from experiments.resident_runtime import OUT, check_cycle
from experiments.startup_fairness import ROOT, TP4, digest, read, summarize

RESULT = ROOT/'experiments/results'/OUT.name/'analysis.json'


def checksum(data):
    return digest(json.dumps(data, sort_keys=True))


def verify_run(folder, archive):
    before, after = (read(folder/f'{stage}.json') for stage in ('before', 'after'))
    if folder.name == 'S3':
        before['archive'] = after['archive']
    assert before == after and after['archive'] == archive
    cleanup = read(folder/'cleanup.json')
    assert not cleanup['remaining'] and not cleanup.get('errors')
    hashes = before['sha256']
    sources = {k: v for k, v in hashes.items() if k.startswith(str(ROOT/'ember') + '/') or k.endswith('.so')}
    assert any(k.endswith('resident_worker.py') for k in sources)
    summary = dict(commit=before['commit'], status=checksum(before['status']), sources=checksum(sources),
                   diff=sha256((folder/'changes.patch').read_bytes()).hexdigest(),
                   command=checksum(read(folder/'command.json')), at=read(folder/'allocation.json')['now'])
    if (folder/'cache.json').exists():
        summary['cache'] = read(folder/'cache.json')
    return summary, sources


def match(replies, prompts, refs):
    for row, prompt in zip(replies, prompts, strict=True):
        truth = refs[digest(prompt)]
        assert row['token_ids'] == truth['token_ids'] and digest(row['text']) == truth['text_sha256']


def measure(folder, samples, prompts, refs):
    rows, marks, e = [read(folder/f'{k}.json') for k in ('events', 'marks', 'engine')]
    assert prompts == read(folder/'prompts.json')
    match(rows, prompts, refs)
    cold = 'resident' not in e['startup_stages']
    start = read(folder/'clock.json')['start'] if cold else marks['entry']
    r = summarize(rows, start, marks['ready'], 64)
    def peak(left, right):
        return max(d['used_bytes'] for sample in samples if left <= sample['perf_ns'] <= right
                   for d in sample['devices'].values()) / 2**20
    r['startup_mib'] = peak(start, marks['ready'])
    r['request_mib'] = peak(r.pop('begin'), r.pop('end'))
    assert r['request_mib'] <= 32768
    ticks = sorted(t for row in rows[5:] for t in row['times'])
    edges = ticks[32767:98304:8192]
    r['steady_segment_ms'] = [(b-a)/1e6 for a,b in zip(edges, edges[1:])]
    assert len(edges) == 9 and len(e['rank_final']) == 4
    parent = folder.parent if folder.name == 'resume' else folder
    if parent.name.endswith('_fix_r'):
        r['nvml'] = telemetry(parent.with_suffix('.nvml'), edges)
    r.update(groups=e['memory_budget']['kv_group_limit'], preemptions=e['kv_preemptions'],
             outputs_matched=len(rows), engine_seconds=e['startup_seconds'])
    assert r['preemptions'] == 0
    stages = [x['stages'] for x in e['rank_startup']]
    pipes = [x['weight_pipeline'] for x in stages]
    assert all(w['transfer_plan'] and w['bytes'] == 16382076928 and w['chunks'] == 245 for w in pipes)
    r['slowest_transfer'] = max(w['total_seconds'] for w in pipes)
    r['active_optimizations'] = checksum(stages[0]['optimizations'])
    r.update(first_h2d=min(w['first_h2d_monotonic'] for w in pipes)-start/1e9,
             weight_ready=max(w['data_ready_monotonic'] for w in pipes)-start/1e9,
             graph_ready=max(x['graphs_ready_monotonic'] for x in stages)-start/1e9)
    if e['startup_stages'].get('resident') != 'resume':
        r['handover'] = max(x['graph_materialize']['restore_handover_monotonic']
                            for x in e['rank_startup']) - start/1e9
    keys = ('graph_replay_buckets', 'mixed_forward_batches', 'mixed_forward_decode_rows', 'prefill_tokens')
    r['work'] = {k:e['rank_final'][0][k] for k in keys}
    for f in e['rank_final']:
        assert not f['cuda_capture_calls'] and not f['capture_calls'] and not f['eager_batch_sizes']
        assert all(f[k] == r['work'][k] for k in keys)
    if not cold:
        park, idle = read(folder/'park.json'), read(folder/'idle.json')
        r['park_ms'] = (park['end']-park['begin'])/1e6
        r['park_mib'] = peak(park['end'], idle['end'])
        r['park_device_mib'] = max(x['used_bytes'] for x in park['ranks'])/2**20
        r['pids'] = [x['pid'] for x in park['ranks']]
        r['weight'] = e['rank_startup'][0]['resident']['weight']
        if folder.name != 'resume':
            warm = read(folder/'warm.json')
            origin = read(folder/'clock.json')['start']
            r.update(prepare=(warm['end']-warm['start'])/1e9,
                     unprepared_done=(rows[0]['done']-origin)/1e9,
                     idle_sample_wait=(warm['idle_end']-warm['end'])/1e9,
                     empty_mib=peak(warm['end'], warm['idle_end']),
                     empty_device_mib=max(x['used_bytes'] for x in warm['ranks'])/2**20)
    return r


def telemetry(path, ticks):
    # h20 monotonic sampling at 250 ms. Keep per-device results for the same
    # eight slices as the token timing, including the long turnover interval.
    samples = [json.loads(line) for line in path.read_bytes().splitlines()]
    def segment(left, right):
        points = [rows for t, rows in samples if left <= t < right]
        assert points and all(len(rows) == 4 for rows in points)
        avg = lambda seq: round(sum(seq)/len(seq), 2)
        return dict(samples=len(points),
                    sm_mhz=[avg([q[i][0] for q in points]) for i in range(4)],
                    temperature_c=[avg([q[i][1] for q in points]) for i in range(4)],
                    power_w=[avg([q[i][2]/1000 for q in points]) for i in range(4)])
    return dict(steady=segment(ticks[0], ticks[-1]),
                slices=[segment(a,b) for a,b in zip(ticks, ticks[1:])])


def report():
    archive = read(OUT/'S3/after.json')['archive']
    first = ['I_cold', 'I_cycle', 'I_cycle_r', 'I_cold_r']
    final = ['I_cold_fix', 'I_cycle_fix', 'I_cycle_fix_r', 'I_cold_fix_r']
    runs = ['S3', 'I_probe2', *first, 'I_probe3', *final]
    identity, fingerprints = {}, {}
    for name in runs:
        identity[name], fingerprints[name] = verify_run(OUT/name, archive)
    sources = fingerprints['I_cold_fix']
    assert all(fingerprints[n] == fingerprints['I_probe2'] for n in first)
    assert all(fingerprints[n] == fingerprints['I_probe3'] for n in final)
    for path, h in sources.items():
        assert sha256(Path(path).read_bytes()).hexdigest() == h, path
    config, prompts, spec, cmd = [read(OUT/'I_cold'/f'{key}.json')
                                  for key in ('config', 'prompts', 'spec', 'command')]
    refs = {x['prompt_sha256']:x for x in read(TP4/'evidence/tokens.json')}
    saved_graphs = read(OUT/'S3/summary.json')['graph_checks']
    assert len(saved_graphs) == 4 and all(len(rank['graphs']) == 10 for rank in saved_graphs)
    for probe in (OUT/'I_probe2', OUT/'I_probe3'):
        check_cycle(probe, probe=True)
        for i in (1, 2):
            checks = read(probe/f'checks{i}.json')
            assert checks['graphs'] == saved_graphs
            assert len(checks['kv']) == 4 and all(len(rank)==22 and all(x['equal'] for x in rank)
                                                   for rank in checks['kv'])
            match(checks['replies'], prompts[:5], refs)
    measurements = {}
    for name in first + final:
        folder = OUT/name
        assert read(folder/'config.json') == config and read(folder/'spec.json') == spec
        command = read(folder/'command.json')
        assert command['env'] == cmd['env'] and command['cpu'] == cmd['cpu']
        samples = [json.loads(line) for line in (folder/'memory.jsonl').read_bytes().splitlines()]
        measurements[name] = measure(folder, samples, prompts, refs)
        if 'cycle' in name:
            measurements[name]['idle_baseline_mib'] = max(
                d['used_bytes'] for d in samples[0]['devices'].values()) / 2**20
            check_cycle(folder)
            assert read(folder/'resume/config.json') == config and read(folder/'resume/spec.json') == spec
            measurements[name+'/resume'] = measure(folder/'resume', samples, prompts, refs)
    for name, r in measurements.items():
        assert r['work'] == measurements['I_cold']['work']
        print(name, ' '.join(f'{k}={v:.4f}' for k,v in r.items() if isinstance(v,(int,float)))
              if '_fix' in name else 'verified')
    pairs = {}
    for suffix in ('', '_r', '_fix', '_fix_r'):
        baseline = measurements['I_cold'+suffix]
        for path in ('I_cycle'+suffix, 'I_cycle'+suffix+'/resume'):
            r = measurements[path]
            pairs[path] = dict(done_gain=baseline['done']-r['done'], speedup=baseline['done']/r['done'],
                               steady_change_pct=100*(r['steady_tps']/baseline['steady_tps']-1),
                               segment_delta_ms=[a-b for a,b in zip(r['steady_segment_ms'],baseline['steady_segment_ms'])])
    readers = {}
    for name in ('I_cycle_fix', 'I_cycle_fix_r'):
        corrected = read(OUT/name/'resume/engine.json')
        readers[name] = [r['stages']['weight_pipeline']['reader_threads'] for r in corrected['rank_startup']]
        assert readers[name] == [int(cmd['env']['EMBER_WEIGHT_CPU_THREADS'])] * 4
    assert all(r['active_optimizations'] == measurements['I_cold_fix']['active_optimizations']
               for r in measurements.values())
    optimizations = read(OUT/'I_cold_fix/engine.json')['rank_startup'][0]['stages']['optimizations']
    data = dict(identity=identity, archive_digest=checksum(archive), complete=archive['complete.json'],
                active_optimizations=optimizations,
                save=read(OUT/'S3/cost.json'), config=config, cpu=cmd['cpu'],
                flags={k:v for k,v in cmd['env'].items() if k.startswith('EMBER_') or k=='CUDA_VISIBLE_DEVICES'},
                binaries={k:v for k,v in sources.items() if k.endswith('.so')},
                probe=dict(generations=2, kv_per_generation=88, replies_per_generation=5,
                           same_pids_and_graphs=True, parked_weight_and_kv_bytes=0),
                final_reader_threads=readers, matches=sum(r['outputs_matched'] for r in measurements.values()),
                final_matches=sum(r['outputs_matched'] for n,r in measurements.items() if '_fix' in n),
                loads=measurements, comparisons=pairs)
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(data, indent=2)+'\n')
    print(RESULT, sha256(RESULT.read_bytes()).hexdigest())


if __name__ == '__main__':
    report()
