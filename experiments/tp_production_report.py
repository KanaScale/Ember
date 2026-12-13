"""Audit the TP4 production crossover from h20's raw stream and LOAD evidence."""
import json
from pathlib import Path
import sys

from experiments.external_startup import BASE, PRIOR, kv, read
from experiments.external_startup_report import analyze
from experiments.tp_turnover_report import client, sha, tokens


def check_ember(path, ref_ids, archive):
    config = read(path/'config.json')
    enabled = not path.name.endswith('-X')
    assert config.pop('optimize_turnover', True) == enabled
    assert config == read(BASE/'hot-f/config.json')
    assert read(path/'before.json')['archive'] == archive
    assert tokens(path) == ref_ids
    e = read(path/'evidence/final.json')['execution']
    assert e['memory_budget']['kv_group_limit'] == 449 and not e['kv_preemptions']
    assert len(e['rank_final']) == 4
    overrides = [r['worker_preparation']['mixed_fa2_overrides'] for r in e['rank_final']]
    assert len(set(overrides)) == 1 and (overrides[0] > 0) == enabled
    schedule = e['graph_schedule']
    assert (schedule and schedule['policy'] == 'pack' and schedule['expanded_chunks'] > 0
            if enabled else schedule is None)
    return dict(optimized=enabled, matched_ids=len(ref_ids), groups_reclaimed=e['reclaimed_kv_groups'],
                fa2_overrides=overrides, pack=schedule, config_sha=sha(path/'config.json'),
                tokens_sha=sha(path/'evidence/tokens.json'))


def audit(root):
    ref_ids = tokens(BASE/'hot-f')
    assert sum(len(ids) for _, ids in ref_ids) == 131232
    archive = read(BASE/'hot-f/before.json')['archive']
    ref = read(PRIOR/'http.json')
    expected = read(kv.FIXTURE/'reference-outputs.json')
    prompts = [json.loads(l)['texts'][0] for l in (kv.FIXTURE/'prepared/long_c64.jsonl').read_text().splitlines()]
    releases = {}
    for f in root.glob('*-release.json'):
        release = json.loads(read(f))['lease']
        assert release['state'] == 'released'
        releases[release['id']] = {k: release[k] for k in ('gpu_ids', 'start', 'end', 'state')}
    records = {}
    paths = sorted(root.glob('*-*-????-?/summary.json'))
    for f in paths:
        path = f.parent
        label = path.name.split('-')[-1]
        r = analyze(path, prompts, ref, expected)
        assert r['steady_accepted'] and r['min_updates'] == 1024 and r['first_matches']
        assert r['arm'] == ('F' if label == 'X' else label)
        group = r['env']['CUDA_VISIBLE_DEVICES'].split(',')
        assert releases[r['claim']]['gpu_ids'] == group
        assert ''.join(group) == path.name.split('-')[-2]
        detail = client(path)
        r.update({k: detail[k] for k in ('parts', 'itl_p99_ms', 'itl_max_ms', 'steady')})
        if r['arm'] == 'F':
            assert 'EMBER_MIXED_PROFILE' not in r['env'] and 'benchmarks.ember_server' in r['args']
            assert all(x['decode'] == 7 and x['prefill'] == 22 and x['captures'] == 0
                       for x in r['graph_records'])
            r['turnover'] = check_ember(path, ref_ids, archive)
        records[path.name] = r
    assert len({r['changes_sha'] for r in records.values()}) == 1
    assert len({r['driver_sha'] for r in records.values()}) == 1
    assert len({r['commit'] for r in records.values()}) == 1
    assert len({r['text_hashes_sha'] for r in records.values()}) == 1
    # Compare each external run against its synchronized peer, or the
    # same-group Ember in the same forward/reverse serial pass.
    pairs = []
    for name, r in records.items():
        phase, wave, group, label = name.split('-')
        if label == 'F':
            continue
        candidates = [k for k in records if k.startswith(phase+'-') and k.endswith('-F')]
        parallel = [k for k in candidates if k.split('-')[1] == wave]
        other, = parallel or [k for k in candidates if k.endswith('-'+group+'-F')]
        ember = records[other]
        gap = (ember['batch_start_ns'] - r['batch_start_ns']) / 1e6
        if parallel:
            assert abs(gap) < 100
        gains = {k: (ember[k]/r[k]-1)*100 for k in ('steady_tps', 'batch_tps', 'ttft_mean_ms', 'tpot_mean_ms')}
        pairs.append(dict(ember=other, control=name, parallel=bool(parallel),
                          start_delta_ms=gap, change_pct=gains))
    return dict(releases=releases, pairs=pairs, records=records)


if __name__ == '__main__':
    data = audit(Path(sys.argv[1]))
    for name, r in data['records'].items():
        print(name, *(round(r[k], 3) for k in ('ready', 'done', 'steady_tps', 'batch_tps', 'ttft_mean_ms',
                                               'tpot_mean_ms', 'tpot_p99_ms', 'request_mib')))
    for pair in data['pairs']:
        print(pair['ember'], pair['control'], {k: round(v, 3) for k, v in pair['change_pct'].items()})
    Path(sys.argv[2]).write_text(json.dumps(data, indent=2)+'\n')
