"""Summarize the matched LOADs and verify their workload and archive evidence."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    root = args.root
    results = {}
    commands = {r['case']:r for r in json.loads((root/'commands.json').read_text())}
    for name in ('baseline','borrow'):
        data = json.loads((root/name/'summary.json').read_text())
        assert data['passed']
        assert all(x['capture_calls']==x['cuda_capture_calls']==0 for x in data['rank_startup'])
        m = data['measurement']
        calls = sorted(row['seconds']*1000 for row in m['rpc_calls'] if row['op']=='prefill_batch')
        results[name] = {key:m[key] for key in ('seconds','output_tokens_per_second',
            'prefill_seconds','decode_seconds','other_seconds','memory_mib','execution','rpc_counts')}
        results[name].update(process_startup_seconds=commands[name]['process_startup_seconds'],
            prefill_max_ms=max(calls),prefill_over_50ms=sum(t>50 for t in calls),
            host_cpus=[r['host_cpu'] for r in data['rank_startup']])
    saved = json.loads((root/'model/save/summary.json').read_text())
    loaded = json.loads((root/'borrow/summary.json').read_text())
    assert saved['passed'] and saved['graph_checks']==loaded['graph_checks']
    comparison = json.loads((root/'comparison.json').read_text())
    assert comparison['outputs_and_workload_equal']
    result = {'passed':True,'cases':results,'comparison':comparison,
              'save_load_graph_outputs_exact':True,
              'observed_throughput_non_regressing':results['borrow']['output_tokens_per_second']>=results['baseline']['output_tokens_per_second']}
    (root/'analysis.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
