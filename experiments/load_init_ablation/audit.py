"""Audit startup measurements from h20. No CUDA, model files or live services needed."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rank_timing(rank, arm, start):
    stages = rank['stages']
    weights = stages['weight_pipeline']
    graph = rank['graph_materialize']
    base = stages['worker_start_monotonic'] - start
    assert stages['load_arm'] == arm
    assert not (rank['capture_calls'] or rank['cuda_capture_calls'])
    assert graph['restored_decode'] == 7 and graph['restored_prefill'] == 22
    assert graph['warmup_forward_calls'] == (7 if arm == 'A' else 0)
    assert stages['prefill_warmup_forward_calls'] == (2 if arm == 'A' else 0)
    assert ('init_plan_restore' in graph) == (arm != 'A')
    assert weights['chunks'] == 717 and weights['bytes'] == 16382076928
    r = dict(rank=rank['rank'], reader=weights['reader_start_monotonic'] - start,
             copy=weights['first_copy_submitted'] - start,
             dma=weights['last_dma_observed'] - start,
             join_point=base + stages['pregraph_barrier_ready'],
             prepare=base + stages['after_pregraph_wait'],
             prefill_resources=base + stages['prefill_graphs_ready'],
             materialize=base + stages['before_materialize'],
             submit=graph['restore_submit_monotonic'] - start,
             handover=graph['restore_handover_monotonic'] - start,
             materialized=base + stages['after_materialize'],
             prefill_ready=base + stages['prefill_ready'],
             graphs_ready=base + stages['graphs_ready'],
             warmup_s=graph.get('warmup', 0),
             extra_prefill_s=stages.get('prefill_startup_warmup_seconds', 0),
             init_restore_s=graph.get('init_plan_restore', 0))
    assert r['reader'] <= r['copy'] < r['join_point'] <= r['prepare'] <= r['materialize']
    assert r['materialize'] <= r['submit'] <= r['handover'] <= r['materialized']
    assert r['copy'] <= r['dma'] <= r['materialized'] <= r['prefill_ready'] <= r['graphs_ready']
    if arm != 'C':
        assert r['dma'] <= r['prepare']
    r['wait_s'] = r['prepare'] - r['join_point']
    # Host windows only. The last DMA timestamp is observed after event synchronization.
    r['prep_overlap_s'] = max(0, min(r['dma'], r['submit']) - r['prepare'])
    r['restore_overlap_s'] = max(0, min(r['dma'], r['handover']) - r['submit'])
    return r


def analyze(folder, arm, reference):
    def get(name):
        return read(folder / name)

    assert not get('cleanup.json')['remaining'] and get('cache.json')['all_resident']
    stamp = get('start-identity.json')
    archive = get('archive-before.json')
    assert stamp == get('end-identity.json') and archive == get('archive-after.json')
    cfg = get('config.json')
    cfg.pop('archive')
    flags = get('command.json')['env']
    assert flags.pop('EMBER_LOAD_INIT_ARM') == arm
    for key in ('EMBER_NONFUSED_INIT_PLAN', 'EMBER_PREFILL_INIT_PLAN'):
        assert flags.pop(key) == str(int(arm != 'A'))
    for key in ('EMBER_WEIGHT_TRANSFER_OVERLAP', 'EMBER_TOKENIZER_OVERLAP', 'EMBER_EARLY_CUDA_INIT',
                'EMBER_MODEL_META_PREWARM', 'EMBER_EXACT_CUTE_NORM'):
        assert flags[key] == '1'
    h = get('http.json')
    start, ready, first = h['popen'], h['ready'], h['first']
    assert start < ready <= first['sent'] < first['first_content'] <= first['done']
    texts = [first['text']] + [r['text'] for r in h['four']['requests']]
    assert len(texts) == 5 and all(texts)
    shared = (stamp, cfg, flags, texts)
    assert shared == reference.setdefault('shared', shared)
    if arm != 'A':
        assert archive == reference.setdefault('plan', archive)
    else:
        assert archive == read(folder.parent / 'save/archive-after.json')
    info = get('evidence/startup.json')
    e = info['execution']
    final = get('evidence/final.json')['execution']
    assert len(e['rank_startup']) == len(final['rank_final']) == 4
    assert not final['kv_preemptions']
    assert all(not r['cuda_capture_calls'] and r['prefill_graphs']['graphs'] == 22
               for r in final['rank_final'])
    assert e['memory_budget']['kv_group_limit'] == 449
    ranks = [rank_timing(r, arm, start) for r in e['rank_startup']]
    assert sorted(r['rank'] for r in ranks) == list(range(4))
    rows = [json.loads(s) for s in (folder / 'memory.jsonl').read_text().splitlines()]
    for i in range(4, 8):
        assert len({pid for row in rows for pid in row['devices'][str(i)]['compute_pids']}) == 1

    def peak(samples):
        return max(gpu['used_bytes'] for row in samples for gpu in row['devices'].values()) / 2**20

    nearest = min(rows, key=lambda x: abs(x['perf_ns'] * 1e-9 - ready))
    last = {k: max(r[k] for r in ranks) for k in (
        'reader', 'copy', 'join_point', 'prepare', 'prefill_resources', 'materialize',
        'submit', 'handover', 'dma', 'prefill_ready', 'graphs_ready')}
    return dict(ready=ready-start, first=first['first_content']-start, done=first['done']-start,
                first_request=first['done']-first['sent'], ttft=first['first_content']-first['sent'],
                c4_tps=h['four']['tokens_per_second'], ready_mib=peak([nearest]), peak_mib=peak(rows),
                first_peak_mib=peak(row for row in rows if first['sent'] <= row['perf_ns']*1e-9 <= first['done']),
                last=last, after_barrier=ready-start-last['join_point'],
                archive=archive['complete.json'], ranks=ranks)


def difference(a, b):
    keys = ['ready', 'first', 'done', 'first_request', 'ttft', 'after_barrier']
    result = {k: a[k]-b[k] for k in keys}
    result['before_barrier'] = a['last']['join_point'] - b['last']['join_point']
    assert abs(result['before_barrier']+result['after_barrier']-result['ready']) < 1e-8
    result.update({k+'_pct': 100*result[k]/a[k] for k in ('ready', 'first', 'done')})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('primary', type=Path)
    parser.add_argument('--reverse', type=Path)
    args = parser.parse_args()
    reference = {}
    runs = {arm: analyze(args.primary/arm, arm, reference) for arm in 'ABC'}
    changes = {a+b: difference(runs[a], runs[b]) for a, b in ('AB', 'BC', 'AC')}
    if args.reverse:
        for arm in 'CB':
            runs[arm+'2'] = analyze(args.reverse/arm, arm, reference)
        changes['BC2'] = difference(runs['B2'], runs['C2'])
    out = dict(runs=runs, saved=changes)
    (args.primary/'analysis.json').write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')
    for name, data in runs.items():
        print(name, {k: round(v, 4) for k, v in data.items() if isinstance(v, float)})
    for name, data in changes.items():
        print(name, {k: round(v, 4) for k, v in data.items()})


if __name__ == '__main__':
    main()
