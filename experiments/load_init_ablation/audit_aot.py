"""Verify same-archive LOAD measurements. Use --save for a separate SAVE run."""
import argparse
import json
from pathlib import Path

from audit import read


def analyze(root, arm, reference, saved):
    path = root / arm
    def get(name):
        return read(path / name)

    stamp = get('start-identity.json')
    archive = get('archive-before.json')
    assert stamp == get('end-identity.json')
    assert archive == get('archive-after.json') == saved
    assert get('cache.json')['all_resident'] and not get('cleanup.json')['remaining']
    flags = get('command.json')['env']
    assert flags.pop('EMBER_PREFILL_AOT') == str(int(arm != 'plain'))
    assert flags.pop('EMBER_FLASHINFER_AOT') == str(int(arm in ('full','early')))
    assert flags.pop('EMBER_WEIGHT_ON_STORAGE','0') == str(int(arm == 'early'))
    for name in ('NONFUSED_INIT_PLAN','PREFILL_INIT_PLAN','TOKENIZER_OVERLAP','WEIGHT_TRANSFER_OVERLAP',
                 'MODEL_META_PREWARM','EXACT_CUTE_NORM','EARLY_CUDA_INIT'):
        assert flags['EMBER_'+name] == '1'
    h = get('http.json')
    first, start, ready = h['first'], h['popen'], h['ready']
    texts = [first['text']] + [r['text'] for r in h['four']['requests']]
    assert len(texts) == 5 and all(texts)
    assert all(r['tokens'] == 32 for r in h['four']['requests'])
    assert start < ready <= first['sent'] < first['first_content'] <= first['done']
    shared = (stamp, get('config.json'), flags, texts)
    assert shared == reference.setdefault('shared', shared)
    e = get('evidence/startup.json')['execution']
    f = get('evidence/final.json')['execution']
    assert len(e['rank_startup']) == len(f['rank_final']) == 4
    assert e['memory_budget']['kv_group_limit'] == 449 and not f['kv_preemptions']
    assert all(not r['cuda_capture_calls'] and r['prefill_graphs']['graphs'] == 22
               for r in f['rank_final'])
    ranks = []
    for r in e['rank_startup']:
        s, g = r['stages'], r['graph_materialize']
        w = s['weight_pipeline']
        assert not (r['capture_calls'] or r['cuda_capture_calls'] or
                    s['prefill_warmup_forward_calls'] or g['warmup_forward_calls'])
        assert len(g['bucket_restored_seconds']) == 7
        assert w['chunks'] == 717 and w['bytes'] == 16382076928
        assert ('prefill_aot' in s) == ('triton_key' in s) == (arm != 'plain')
        assert s.get('weight_on_storage',False) == (arm == 'early')
        if arm in ('full','early'):
            libraries = s['flashinfer_aot']
            assert len(libraries) == 3
            for name, sha in libraries.items():
                assert archive[f"rank_{r['rank']}/flashinfer-aot/{name}/{name}.so"] == sha
        ranks.append(dict(rank=r['rank'], reader=w['reader_start_monotonic']-start,
                          dma=w['data_ready_monotonic']-start,
                          submit=g['restore_submit_monotonic']-start,
                          handover=g['restore_handover_monotonic']-start,
                          bind=s.get('prefill_aot'), triton=s.get('triton_key'),
                          wait=s.get('triton_key_wait')))
    rows = [json.loads(line) for line in (path/'memory.jsonl').read_text().splitlines()]
    nearest = min(rows, key=lambda row: abs(row['perf_ns']*1e-9-ready))
    def peak(samples):
        return max(gpu['used_bytes'] for row in samples for gpu in row['devices'].values()) / 2**20

    return dict(ready=ready-start, content=first['first_content']-start,
                done=first['done']-start, ttft=first['first_content']-first['sent'],
                request=first['done']-first['sent'], c4=h['four']['tokens_per_second'],
                ready_mib=peak([nearest]),
                first_peak_mib=peak(r for r in rows if first['sent'] <= r['perf_ns']*1e-9 <= first['done']),
                peak_mib=peak(r for r in rows if first['sent'] <= r['perf_ns']*1e-9),
                archive=archive['complete.json'], ranks=ranks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    root = args.directory
    source = (args.save or root)/'save-aot'
    assert read(source/'summary.json')['passed'] and not read(source/'cleanup.json')['remaining']
    assert read(source/'start-identity.json') == read(source/'end-identity.json')
    saved = read(source/'archive-after.json')
    reference = {}
    arms = ['plain','full']
    if (root/'aot').exists():
        arms.insert(1,'aot')
    if (root/'early').exists():
        arms.append('early')
    results = {arm: analyze(root, arm, reference, saved) for arm in arms}
    (root/'analysis.json').write_text(json.dumps(results, indent=2)+'\n')
    for name, result in results.items():
        print(name, {k:round(v, 5) for k,v in result.items() if isinstance(v, float)})
