"""Five independent LOADs per engine: all rounds retained, sample deviation."""
import json
from pathlib import Path
import statistics
import sys

root = Path(sys.argv[1])
commands = {x['name']: x for x in json.loads((root/'comparison-commands.json').read_text())}
assert len(commands) == 11 and all(c['exit_code'] == 0 for c in commands.values())
reference = json.loads((root/'sglang-save/summary.json').read_text())
assert reference['passed']
rows = []
for i in range(1, 6):
    for kind in ('sglang', 'ember'):
        name = f'round-{i:02d}-{kind}'
        d = json.loads((root/name/'summary.json').read_text())
        assert d['passed'] and d['input_ids'] == reference['input_ids']
        assert d['workload'] == reference['workload']
        assert d['tokens'] == reference['tokens'] and d['warmup_tokens'] == reference['warmup_tokens']
        assert d['timing_scope'] == reference['timing_scope']
        row = {'engine': kind, 'round': i, 'startup_seconds': commands[name]['startup_seconds']}
        for key in ('api_startup_seconds', 'generation_seconds', 'tokens_per_second',
                    'ready_memory_mib', 'idle_memory_mib', 'after_memory_mib', 'trimmed_memory_mib'):
            row[key] = d[key]
        if kind == 'ember':
            assert all(r['capture_calls'] == r['cuda_capture_calls'] == 0 for r in d['rank_startup'])
            row['kv_after_mib'] = [r['kv_residency']['resident_bytes']/2**20 for r in d['after_kv']]
            row['execution'] = d['execution']
            assert d['configuration']['weight_packing'] and d['configuration']['shared_blas_workspace']
            assert d['configuration']['operator_resources']
            assert all(r['kv_residency']['mapped_groups'] == [0] for r in d['final_clear'])
            if i > 1:
                old = json.loads((root/'round-01-ember/summary.json').read_text())
                assert d['graph_checks'] == old['graph_checks']
                assert [r['host_cpu'] for r in d['rank_startup']] == [r['host_cpu'] for r in old['rank_startup']]
        else:
            assert '/stock-load-20261204/sglang-original/python/' in d['sglang_path']
            assert '/stock-load-20261204/stock-runtime/' in d['foundry_path']
            assert (root/(name+'.log')).read_text().count('Loaded 7 SGLang graphs') == 4
            row['cached_tokens'] = sum(r['meta_info'].get('cached_tokens', 0) for r in d['responses'])
        rows.append(row)


def stats(v):
    return {'n': len(v), 'mean': statistics.mean(v), 'stddev': statistics.stdev(v),
            'min': min(v), 'max': max(v)}


summary = {}
for kind in ('sglang', 'ember'):
    group = [r for r in rows if r['engine'] == kind]
    summary[kind] = {k: stats([r[k] for r in group]) for k in
        ('tokens_per_second', 'generation_seconds', 'startup_seconds', 'api_startup_seconds')}
    for key in ('ready_memory_mib', 'idle_memory_mib', 'after_memory_mib', 'trimmed_memory_mib'):
        summary[kind][key] = {g: stats([r[key][g] for r in group]) for g in ('4','5','6','7')}
    summary[kind]['pooled_tokens_per_second'] = 5*2048/sum(r['generation_seconds'] for r in group)
s, e = summary['sglang'], summary['ember']
differences = {'throughput_percent': 100*(e['tokens_per_second']['mean']/s['tokens_per_second']['mean']-1),
    'startup_reduction_percent': 100*(1-e['startup_seconds']['mean']/s['startup_seconds']['mean']),
    'memory_saved_mib': {g: s['after_memory_mib'][g]['mean']-e['after_memory_mib'][g]['mean']
                       for g in ('4','5','6','7')}}
assert json.loads((root/'preflight.json').read_text()) == json.loads((root/'postcheck.json').read_text())
assert json.loads((root/'comparison-cleanup.json').read_text())['release']['lease']['state'] == 'released'
result = {'passed': True, 'rounds_per_engine': 5, 'all_inputs_and_outputs_exact': True,
    'workload': reference['workload'], 'rows': rows, 'summary': summary, 'differences': differences,
    'stddev_definition': 'sample standard deviation, ddof=1',
    'logical_capacity_equal': True, 'physical_kv_policy': 'Ember elastic capped at 240 groups; stock SGLang static'}
(root/'aggregate.json').write_text(json.dumps(result, indent=2))
print(json.dumps({'summary': summary, 'differences': differences}, indent=2))
