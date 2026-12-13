"""Same-host C64 LOAD check. The middle half includes a full wave of replacements."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def measure(path, url, lease, revision, cmd, flags):
    from experiments import kv_fixed_ablation as kv
    client = path/'client'
    plan = kv.plan(kv.FIXTURE/'prepared', 'ember', 'long_c64', client, kv.AIPERF)
    assert plan['expected_requests'] == plan['dataset']['rows'] == 128
    assert plan['load']['concurrency'] == 64 and plan['dataset']['output_tokens'] == 1024
    assert [s['name'] for s in plan['stages']] == ['measure']
    command = plan['stages'][0]['command']
    command[command.index('--url') + 1] = url
    plan.update(gpus=kv.GPUS, url=url, cache='five_short_requests_before_measurement')
    plan['load']['cache'] = plan['cache']
    kv.write(path/'server.json', dict(framework='ember', revision=revision, mode='load',
             model=plan['model'], url=url, args=cmd, env=flags, gpus=kv.GPUS,
             fresh_process=True, dedicated=True))
    print('C64 128 x 2048 in / 1024 out', flush=True)
    kv.execute(plan, client, allocation_id=lease, server_manifest=path/'server.json')


def window(records, requests, length):
    """Use actual published tokens, including tokens that emit no SSE text."""
    assert len(records) == len(requests) > 0
    times = []
    seen = set()
    for r in records:
        key = r['prompt_sha256']
        assert key not in seen and key in requests
        seen.add(key)
        q = requests[key]
        assert q['text_sha256'] == r['text_sha256']
        ts = r['perf_ns']
        assert len(ts) == len(r['token_ids']) == length and ts == sorted(ts)
        assert q['start'] <= ts[0] <= ts[-1] <= q['end']
        times.extend(ts)
    times.sort()
    n = len(times)
    assert n % 4 == 0
    start, end = times[n//4-1], times[3*n//4-1]
    seconds = (end-start)/1e9
    assert seconds > 0
    active = sum(max(0, min(q['end'], end)-max(q['start'], start)) for q in requests.values())
    return dict(tokens=n, steady_tokens=n//2, steady_seconds=seconds, steady_tps=(n//2)/seconds,
                steady_start_ns=start, steady_end_ns=end, mean_concurrency=active/(end-start),
                completions_in_window=sum(start < q['end'] <= end for q in requests.values()))


def summarize(path):
    from experiments import kv_fixed_ablation as kv
    client = path/'client'
    normalized = read(client/'normalized.json')
    assert normalized['validated'] and read(client/'run.json')['passed']
    reference = read(kv.FIXTURE/'reference-outputs.json')
    requests = {}
    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()
    raw = client/'measure/profile_export_raw.jsonl'
    with raw.open() as f:
        for line in f:
            row = json.loads(line)
            result = kv.audit_stream(row, 1024)
            assert not result['errors'] and result['usage']['prompt_tokens'] == 2048
            prompt = row['payload']['prompt']
            requests[digest(prompt)] = dict(start=row['start_perf_ns'], end=row['responses'][-1]['perf_ns'],
                text_sha256=digest(result['text']), reference_sha256=digest(reference[prompt]))
    assert len(requests) == len(reference) == 128
    kv.write(path/'requests.json', requests)
    records = read(path/'evidence/tokens.json')
    assert [len(r['token_ids']) for r in records[:5]] == [32]*5
    summary = window(records[5:], requests, 1024)
    start = min(q['start'] for q in requests.values())
    end = max(q['end'] for q in requests.values())
    summary.update(batch_tps=summary['tokens']*1e9/(end-start), batch_seconds=(end-start)/1e9,
                   raw_sha256=kv.digest(raw),
                   historical_mismatches=sum(q['reference_sha256'] != q['text_sha256']
                                             for q in requests.values()))
    assert abs(summary['batch_tps']-normalized['usage_output_tokens_per_second']) < 1e-6
    memory = (json.loads(line) for line in (path/'memory.jsonl').read_text().splitlines())
    summary['peak_mib'] = max(g['used_bytes'] for row in memory if start <= row['perf_ns'] <= end
                              for g in row['devices'].values()) / 2**20
    final = read(path/'evidence/final.json')['execution']
    hist = final['planned_batch_sizes']
    assert sum(int(size)*steps for size, steps in hist.items()) == 128*1023+5*31
    summary.update(groups=final['memory_budget']['kv_group_limit'], preemptions=final['kv_preemptions'],
                   main_batch=int(max(hist, key=hist.get)), prefix_tokens=final['prefix_hit_tokens'],
                   metrics=normalized['metrics'])
    return summary


def compare(base, candidate):
    """Recheck attribution and recompute both windows from the compact evidence."""
    common = {}
    results = {}
    meta_pair = read(candidate/'early/command.json')['env'].get('EMBER_EARLY_MODEL_META') == '1'
    for name, folder in [('base', base), ('candidate', candidate)]:
        path = folder/'early'
        def get(filename):
            return read(path/filename)
        stamp = get('start-identity.json')
        archive = get('archive-before.json')
        assert stamp == get('end-identity.json') and archive == get('archive-after.json')
        assert not get('cleanup.json')['remaining'] and get('cache.json')['all_resident']
        flags = get('command.json')['env']
        if meta_pair:
            assert flags.pop('EMBER_EARLY_MODEL_META', '0') == str(int(name == 'candidate'))
            lib = flags['EMBER_WEIGHT_TRANSFER_LIBRARY']
            assert lib
        else:
            lib = flags.pop('EMBER_WEIGHT_TRANSFER_LIBRARY', None)
            assert bool(lib) == (name == 'candidate')
        if lib:
            assert stamp['sha256'][lib]
        cfg = get('config.json')
        assert cfg['mode'] == 'load' and cfg['pack_tp_buffers']
        plan = get('client/plan.json')
        keys = (stamp, archive, flags, cfg, plan['dataset'], plan['load'], get('client/client.json'))
        assert common.setdefault('inputs', keys) == keys
        assert get('client/run.json')['passed'] and get('client/normalized.json')['validated']
        ranks = get('evidence/startup.json')['execution']['rank_startup']
        final = get('evidence/final.json')['execution']
        assert len(ranks) == len(final['rank_final']) == 4 and not final['kv_preemptions']
        for rank in ranks:
            assert ('early_model_meta' in rank['stages']) == (meta_pair and name == 'candidate')
            weights = rank['stages']['weight_pipeline']
            assert weights.get('native_descriptors') == (707 if lib else None)
            assert weights['chunks'] == 717 and not weights['host_staging_live_bytes']
            assert not rank['cuda_capture_calls'] and len(rank['graph_materialize']['bucket_restored_seconds']) == 7
        assert all(not r['cuda_capture_calls'] and r['prefill_graphs']['graphs'] == 22
                   for r in final['rank_final'])
        tokens = get('evidence/tokens.json')
        req = get('requests.json')
        result = get('steady.json')
        assert len(req) == 128 and result['groups'] == 449
        assert all(result[k] == v for k, v in window(tokens[5:], req, 1024).items())
        outputs = {r['prompt_sha256']:r['token_ids'] for r in tokens}
        assert len(outputs) == 133
        if name == 'base':
            baseline = outputs
        assert outputs.keys() == baseline.keys()
        result['paired_token_sequence_mismatches'] = sum(outputs[k] != baseline[k] for k in outputs)
        results[name] = result
    return dict(results=results, change_pct={k:100*(results['candidate'][k]/results['base'][k]-1)
                                            for k in ('steady_tps','batch_tps')})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('candidate', type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate), indent=2))
