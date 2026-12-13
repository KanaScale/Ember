"""Recompute the native weight transfer comparison from h20 or the evidence ZIP."""
import argparse
import json
from pathlib import Path

from audit_aot import analyze, read


def audit(runs):
    saved = read(runs/'first-use-20261212-next-paired/save-aot/archive-after.json')
    reference = read(runs/'runtime-fixed-startup-default-20261210/load/summary.json')
    texts = [reference['first']['text']] + [r['text'] for r in reference['four']['requests']]
    probe = runs/'native-weight-20261212/probe'
    stamp = read(probe/'start-identity.json')
    assert stamp == read(probe/'end-identity.json')
    assert (probe/'probe.log').read_text().startswith('PASS')
    results, common = {}, {}
    for name in ('native', 'python', 'reverse-python', 'reverse-native',
                 'stock', 'dsl', 'passive', 'yield', 'dtypes'):
        root = runs/('first-use-20261212-next-' + name)
        path = root/'early'
        shared = {}
        result = analyze(root, 'early', shared, saved)
        identity, config, flags, outputs = shared['shared']
        assert config['pack_tp_buffers'] and outputs == texts
        native = name in ('native', 'reverse-native', 'dtypes')
        lib = flags.pop('EMBER_WEIGHT_TRANSFER_LIBRARY', None)
        assert bool(lib) == native
        if native:
            assert identity['sha256'][lib] == stamp['sha256'][lib]
        for arm, key, value in [('dsl','EMBER_EARLY_CUTLASS','1'), ('passive','OMP_WAIT_POLICY','PASSIVE'),
                                ('yield','EMBER_WEIGHT_YIELD','1'), ('dtypes','EMBER_EARLY_ML_DTYPES','1')]:
            if name == arm:
                assert flags.pop(key) == value
        if name in ('native','python','reverse-native','reverse-python'):
            assert identity == stamp
        inputs = (config, flags, read(root/'fixture.json'))
        assert inputs == common.setdefault('inputs', inputs)
        http = read(path/'http.json')
        first = http['first']['sent'] * 1e9
        end = max(r['done_ns'] for r in http['four']['requests'])
        samples = (json.loads(line) for line in (path/'memory.jsonl').read_text().splitlines())
        result['request_peak_mib'] = max(g['used_bytes'] for s in samples if first <= s['perf_ns'] <= end
                                         for g in s['devices'].values()) / 2**20
        startup = read(path/'evidence/startup.json')['execution']['rank_startup']
        for r, timeline in zip(startup, result['ranks']):
            s = r['stages']
            w = s['weight_pipeline']
            assert w['host_staging_bytes'] == 128 * 2**20 and not w['host_staging_live_bytes']
            assert w.get('native_descriptors') == (707 if native else None)
            assert timeline['rank'] == r['rank'] and timeline['reader'] < timeline['dma'] < result['ready']
            timeline.update(cuda=s['early_cuda_init'], norm=s['model_build_breakdown']['prepared_norm'],
                            communication=s['communication_ready']-s['model_storage_and_kv_ready'],
                            pipeline=w['total_seconds'], host=w['host_prepare_seconds'],
                            copy_submit=w['copy_submit_seconds'], copy_wait=w['copy_wait_seconds'])
        result.update(commit=identity['commit'], diff=identity['diff_digest'])
        results[name] = result
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    print(json.dumps(audit(parser.parse_args().runs), indent=2))
