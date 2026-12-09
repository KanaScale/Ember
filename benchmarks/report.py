"""Normalize AIPerf exports without conflating request averages with chunk gaps."""
from pathlib import Path
import json
import math
from .core import read, write
from .stream_audit import audit_stream

METRICS = {
    'output_tokens_per_second': ('output_token_throughput', 'tokens/sec'),
    'requests_per_second': ('request_throughput', 'requests/sec'),
    'ttft_ms': ('time_to_first_token', 'ms'),
    'request_latency_ms': ('request_latency', 'ms'),
    'request_mean_itl_ms': ('inter_token_latency', 'ms'),
    'content_chunk_gap_ms': ('inter_chunk_latency', 'ms'),
    'output_tokens': ('output_sequence_length', 'tokens'),
}


def normalize(path, planned=None):
    data = read(path)
    metrics = {}
    for name, (tag, unit) in METRICS.items():
        block = data.get(tag)
        if block is None:
            metrics[name] = None
            continue
        if block.get('unit') != unit:
            raise ValueError(f'Unexpected {tag} unit: {block.get("unit")!r}, expected {unit}')
        metrics[name] = {k: block[k] for k in ('unit', 'avg', 'min', 'max', 'p50', 'p95', 'p99') if k in block}
    result = {'aiperf_schema': data.get('schema_version'), 'metrics': metrics,
            'goodput_requests_per_second': None,
            'goodput_status': 'requires per-request SLO evaluation; never inferred from aggregate percentiles',
            'measurement_scope': 'same-host HTTP client; ITL is a request average, ICL is a content-chunk gap'}
    if planned is None:
        return result
    records = [json.loads(line) for line in Path(path).with_name('profile_export.jsonl').read_text().splitlines()]
    raw = [json.loads(line) for line in Path(path).with_name('profile_export_raw.jsonl').read_text().splitlines()]
    expected = planned['expected_requests']
    problems = []
    if data.get('was_cancelled') or not data.get('is_complete') or data.get('error_summary') or data.get('runtime_submission_invalid_reasons'):
        problems.append('AIPerf run incomplete, cancelled or errored')
    if len(records) != expected or len(raw) != expected:
        problems.append('Exported request count differs from plan')
    ids = [r['metadata']['x_request_id'] for r in records]
    if len(set(ids)) != len(ids) or set(ids) != {r['metadata']['x_request_id'] for r in raw}:
        problems.append('Missing or duplicate request IDs')
    good, completed_tokens = 0, 0
    raw_audits = {r['metadata']['x_request_id']: audit_stream(r, planned['dataset']['output_tokens']) for r in raw}
    slo = planned.get('slo_ms', {})
    for r in records:
        def value(tag, unit):
            item = r.get('metrics', {}).get(tag, {})
            v = item.get('value')
            return v if item.get('unit') == unit and isinstance(v, (int, float)) and math.isfinite(v) else None
        tokens = value('usage_completion_tokens', 'tokens')
        ttft, itl = value('time_to_first_token', 'ms'), value('inter_token_latency', 'ms')
        audit = raw_audits.get(r['metadata']['x_request_id'])
        if audit is None or audit['errors']:
            problems.extend(audit['errors'] if audit else ['Missing raw stream'])
            continue
        if ttft is None or abs(ttft - audit['ttft_ms']) > .001:
            problems.append('AIPerf TTFT differs from first raw content timestamp')
            continue
        failed = r.get('error') or r['metadata'].get('was_cancelled') or r['metadata'].get('context_overflow_skip')
        if failed or tokens != planned['dataset']['output_tokens'] or ttft is None or (tokens > 1 and itl is None):
            problems.append('Request failed or lacks expected usage/latency')
            continue
        completed_tokens += tokens
        good += bool(slo) and ttft <= slo.get('ttft', math.inf) and (tokens == 1 or itl <= slo.get('request_mean_itl', math.inf))
    if raw and all(r.get('responses') for r in raw):
        seconds = (max(r['responses'][-1]['perf_ns'] for r in raw) - min(r['start_perf_ns'] for r in raw)) / 1e9
    else:
        seconds = 0
    if seconds <= 0 or any(r.get('status') != 200 for r in raw):
        problems.append('Invalid HTTP status or measurement interval')
    result.update(validation_errors=sorted(set(problems)), validated=not problems,
                  expected_requests=expected, recorded_requests=len(records),
                  slo_ms=slo, good_requests=good if slo else None,
                  interval_seconds=seconds, interval_scope='first request start to last received SSE packet (perf_ns)',
                  usage_output_tokens_per_second=completed_tokens / seconds if seconds > 0 else None,
                  goodput_requests_per_second=good / seconds if seconds > 0 and slo else None,
                  goodput_status='per-request TTFT and mean ITL SLO' if slo else 'SLO not configured')
    result['stream_audit'] = {'requests': len(raw_audits),
                              'all_done': all(a['done'] for a in raw_audits.values()),
                              'content_chunks': sum(a['content_chunks'] for a in raw_audits.values())}
    return result


def summarize(paths, output):
    rows = []
    for path in paths:
        path = Path(path)
        record = read(path / 'run.json')
        planned = read(path / 'plan.json')
        server = read(path/'server.json') if (path/'server.json').exists() else {}
        row = {'target': planned['target'], 'framework': planned['framework'],
               'scenario': planned['scenario'], 'passed': record['passed'],
               'suite_sha256': planned['suite_sha256'], 'dataset_sha256': planned['dataset']['sha256'],
               'client_version': planned['client_version'], 'model': planned['model'],
               'cpu_mock': record.get('cpu_mock', False), 'purpose': server.get('purpose', 'serving-benchmark'),
               'source': str(path.resolve())}
        export = path / 'measure/profile_export_aiperf.json'
        if export.exists():
            row.update(normalize(export, planned))
            row['passed'] = row['passed'] and row['validated']
        rows.append(row)
    # A comparison is a cohort, not a pool of different workloads or CPU mocks.
    groups = {}
    for row in rows:
        key = (row['scenario'], row['suite_sha256'], row['dataset_sha256'], row['client_version'], row['model'], row['cpu_mock'], row['purpose'])
        groups.setdefault(key, []).append(row)
    comparisons = []
    for group in groups.values():
        if len({r['target'] for r in group}) != len(group):
            raise ValueError('Duplicate target in one cohort; preserve repetitions separately')
        comparisons.append({'scenario': group[0]['scenario'], 'cpu_mock': group[0]['cpu_mock'], 'rows': group})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'summary.json', {'schema_version': 1, 'comparisons': comparisons})
    lines = ['# Serving benchmark', '', '| Scenario | Target | Status | Usage token/s | Goodput req/s | TTFT P99 ms | Request-mean ITL P99 ms | Chunk-gap P99 ms |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        def value(name, stat):
            v = (row.get('metrics', {}).get(name) or {}).get(stat)
            return '—' if v is None else f'{v:.3f}'
        label = ('CPU MOCK / ' if row['cpu_mock'] else '') + ('pass' if row['passed'] else 'failed')
        def scalar(name):
            v = row.get(name)
            return '—' if v is None else f'{v:.3f}'
        lines.append('| ' + ' | '.join([row['scenario'], row['target'], label,
                     scalar('usage_output_tokens_per_second'), scalar('goodput_requests_per_second'), value('ttft_ms', 'p99'),
                     value('request_mean_itl_ms', 'p99'), value('content_chunk_gap_ms', 'p99')]) + ' |')
    lines += ['', 'Missing values stay missing. Failed runs and CPU mocks are not performance wins.',
              'Request-mean ITL percentiles are not percentiles of individual GPU token intervals.']
    if any(row['purpose']=='protocol-smoke-only' for row in rows):
        lines.insert(2, '**Protocol smoke only: these runs validate interoperability, not performance rankings.**\n')
    (output / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return rows
