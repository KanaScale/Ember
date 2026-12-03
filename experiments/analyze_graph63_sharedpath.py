"""Summarize the fixed same-entry Graph 63 experiment from raw server files."""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys


def median(values):
    return statistics.median(values)


def arm(root, directory, mode):
    summary = json.loads((root / directory / 'summary.json').read_text())
    bench = summary['serving_benchmark']
    assert bench['all_passed'] and bench['all_outputs_match_reference']
    runs = bench['runs']
    assert len(runs) == 4
    rates = [run['output_tokens_per_second'] for run in runs[:3]]
    ttft = [run['requests'][0]['ttft_seconds'] * 1000 for run in runs[:3]]
    intervals = [median(run['requests'][0]['token_intervals_seconds']) * 1000
                 for run in runs[:3]]
    profiles = [json.loads((root / directory / f'profile-rank-{rank}.json').read_text())
                for rank in range(4)]
    assert all(p['mode'] == mode and p['rank'] == i and
               len(p['gpu_replay_ms']) == 140 and
               len(p['cpu_load_ns']) == 140 and
               len(p['cpu_replay_enqueue_ns']) == 140
               for i, p in enumerate(profiles))
    timings = {}
    for key, scale in [('cpu_load_ns', 1e-6),
                       ('cpu_replay_enqueue_ns', 1e-6),
                       ('gpu_replay_ms', 1)]:
        per_rank = [median(p[key][31:124]) * scale for p in profiles]
        timings[key] = {'per_rank_ms': per_rank,
                        'critical_rank_ms': max(per_rank),
                        'median_rank_ms': median(per_rank)}
    return {'status': summary['status'],
            'source': summary['sources'],
            'rate_first_three': rates,
            'median_rate_first_three': median(rates),
            'ttft_ms_first_three': ttft,
            'median_ttft_ms_first_three': median(ttft),
            'median_token_interval_ms_first_three': intervals,
            'timings': timings}


if __name__ == '__main__':
    root = Path(sys.argv[1])
    capture_directory = sys.argv[2] if len(sys.argv) > 2 else 'capture-fixed2'
    current = arm(root, 'current', 'current')
    capture = arm(root, capture_directory, 'capture')
    assert (current['source']['foundry_ops'] ==
            capture['source']['ops.cpython-312-x86_64-linux-gnu.so'])
    assert (current['source']['runner'] ==
            capture['source']['python/sglang/srt/model_executor/model_runner.py'])
    assert (current['source']['sharedpath_bridge'] ==
            capture['source']['sharedpath_bridge'])
    out = {'current': current, 'capture': capture,
           'service_rate_ratio': (current['median_rate_first_three'] /
                                  capture['median_rate_first_three'])}
    (root / 'controlled-comparison.json').write_text(json.dumps(out, indent=2) + '\n')
    for mode, value in [('current', current), ('capture', capture)]:
        print(mode, value['median_rate_first_three'],
              value['median_ttft_ms_first_three'],
              value['median_token_interval_ms_first_three'],
              {k: v['critical_rank_ms'] for k, v in value['timings'].items()})
    print('ratio', out['service_rate_ratio'])
