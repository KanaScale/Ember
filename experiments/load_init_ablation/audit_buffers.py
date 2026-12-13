"""Recompute the TP4 buffer and planner experiments from h20 or the evidence ZIP."""
import argparse
import json
from pathlib import Path

from audit_aot import analyze, read


def audit(runs):
    def folder(name):
        return runs / ('first-use-20261212-next-' + name)

    old = runs / 'first-use-20261212-prefill/save-aot'
    new = folder('paired') / 'save-aot'
    for save in (old, new):
        assert read(save/'summary.json')['passed'] and not read(save/'cleanup.json')['remaining']
        assert read(save/'start-identity.json') == read(save/'end-identity.json')
    reference = read(runs/'runtime-fixed-startup-default-20261210/load/summary.json')
    expected = [reference['first']['text']] + [r['text'] for r in reference['four']['requests']]
    before, after = [read(folder('paired') / f'cpu-{phase}.json') for phase in ('before', 'after')]
    assert before['digest'] == after['digest']
    assert read(folder('probe')/'start.json') == read(folder('probe')/'end.json')
    for rank in range(4):
        probe = read(folder('probe') / f'rank-{rank}.json')
        assert probe['sum'] and probe['gather']
    results, versions = {}, {}
    for name in ('base', 'paired', 'plan', 'control', 'fast'):
        packed = name != 'base'
        saved = read((new if packed else old) / 'archive-after.json')
        root = folder(name)
        shared = {}
        result = analyze(root, 'early', shared, saved)
        stamp, config, flags, texts = shared['shared']
        assert texts == expected
        versions[name] = stamp
        assert config.pop('pack_tp_buffers', False) == packed
        assert config.pop('archive').endswith('/' + (new if packed else old).parent.name + '/archive-aot')
        assert flags.pop('EMBER_EARLY_ACTIVATION_PLAN', '0') == str(int(name == 'plan'))
        fixture = read(root/'fixture.json')
        if name == 'base':
            baseline = (config, flags, fixture)
        assert (config, flags, fixture) == baseline
        http = read(root/'early/http.json')
        start = http['first']['sent'] * 1e9
        end = max(req['done_ns'] for req in http['four']['requests'])
        samples = (json.loads(line) for line in (root/'early/memory.jsonl').read_text().splitlines())
        result['request_peak_mib'] = max(gpu['used_bytes'] for row in samples
                                         if start <= row['perf_ns'] <= end
                                         for gpu in row['devices'].values()) / 2**20
        ranks = read(root/'early/evidence/startup.json')['execution']['rank_startup']
        for r, timeline in zip(ranks, result['ranks']):
            s, p = r['stages'], r['pointers']
            assert r['rank'] == timeline['rank']
            assert ('early_activation_plan' in s) == (name == 'plan')
            for field in ('multicast', 'peer_table', 'signal_table'):
                assert (p['tp:'+field] == p['tp:gather_'+field]) == packed
            if packed:
                assert p['tp:gather'] - p['tp:buffer'] == 2048 * 5120 * 2
            groups = {g['owner']: g for g in r['resource_memory']['execution']['groups']}
            for owner, count in [('tp-collective', 3), ('prefill-collective', 2)]:
                assert groups[owner]['storages'] == count - int(packed)
                assert groups[owner]['views'] == count
            timeline.update(cuda=s['early_cuda_init'], early_plan=s.get('early_activation_plan'),
                            model_to_kv=s['model_storage_and_kv_ready']-s['model_created'],
                            communication=s['communication_ready']-s['model_storage_and_kv_ready'],
                            prefill=s['prefill_graphs_ready']-s['pregraph_barrier_ready'])
        result.update(commit=stamp['commit'], diff=stamp['diff_digest'])
        results[name] = result
    assert versions['base'] == versions['paired'] == read(new/'start-identity.json')
    assert versions['control'] == versions['plan']
    assert len({v['commit'] for v in versions.values()}) == 1
    original = versions['paired']['sha256']
    modified = versions['fast']['sha256']
    assert original.keys() == modified.keys()
    planner = '/home/kanascale/Ember/ember/resources/resource_plan.py'
    assert [k for k in original if original[k] != modified[k]] == [planner]
    assert (before['source'], after['source']) == (original[planner], modified[planner])
    return dict(loads=results, cpu=[before, after], save=read(new/'save-time.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.runs), indent=2))
