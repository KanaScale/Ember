"""Summarize the bounded capture-backed TP4 model experiment without GPU use."""
import argparse
import json
from pathlib import Path
from statistics import median

from experiments.analyze_rank_template_costs import analyze as graph_costs


def analyze(root):
    report = json.loads((root / 'model-summary.json').read_text())
    if not report['all_passed'] or not report['diagnostic_removed_before_timing']:
        raise ValueError('complete correctness and uninstrumented measurements required')
    startup = [r for r in report['arms'] if r['phase'] == 'startup']
    performance = [r for r in report['arms'] if r['phase'] == 'performance']
    controlled = [r for r in report['arms'] if r['phase'] == 'controlled']
    for rows in (startup, performance):
        if [r['mode'] for r in rows] != ['baseline', 'template', 'template', 'baseline']:
            raise ValueError('expected ABBA order')
    if len(controlled) != 2 or any(not r['correctness']['native_outputs_equal']
                                  or not r['correctness']['baseline_shapes_equal'] for r in controlled):
        raise ValueError('controlled output/shape verification missing')
    reference = startup[0]['model']['first_request']['token_ids']
    if any(r['model']['first_request']['token_ids'] != reference for r in startup):
        raise ValueError('first-request tokens differ')
    starts = {}
    for mode in ('baseline', 'template'):
        rows = [r for r in startup if r['mode'] == mode]
        starts[mode] = dict(
            materialize_seconds=median(r['materialize_seconds'] for r in rows),
            process_to_first_completion_seconds=median(r['model']['process_to_first_completion_seconds'] for r in rows),
            stage_plus_process_seconds=median(r['stage_plus_process_to_first_completion_seconds'] for r in rows))
    throughputs = []
    references = []
    for row in performance:
        measurement = json.loads((root / row['key'] / 'arm0-load/measure/summary.json').read_text())
        if not measurement['all_passed'] or measurement['runs_requested'] != 3:
            raise ValueError('incomplete throughput samples')
        references.append(measurement['token_reference_by_concurrency'])
        throughputs.append(dict(key=row['key'], mode=row['mode'],
            medians=measurement['medians_by_concurrency'],
            all_sequences_equal_within_concurrency=measurement['all_outputs_match_reference']))
    medians, pairs = {}, {}
    for concurrency in ('1', '32', '64'):
        values = [r['medians'][concurrency]['output_tokens_per_second'] for r in throughputs]
        medians[concurrency] = dict(baseline=median((values[0], values[3])),
                                   template=median((values[1], values[2])))
        medians[concurrency]['template_change_percent'] = 100 * (
            medians[concurrency]['template'] / medians[concurrency]['baseline'] - 1)
        pairs[concurrency] = [100 * (values[1] / values[0] - 1),
                              100 * (values[2] / values[3] - 1)]
    evidence = {r['key']: graph_costs(root / r['key'] / 'arm0-load/server.log')
                for r in startup}
    return dict(all_completed=True, capture_backed=True, semantic_binding_ready=False,
        correctness=[r['correctness'] for r in controlled],
        startup_medians=starts, startup_records=startup,
        throughput_medians=medians, throughput_pair_changes_percent=pairs,
        throughput_records=throughputs,
        performance_reference_sequences_equal=all(v == references[0] for v in references),
        graph_stage_evidence=evidence,
        measurement_scope='h20 loopback, warm filesystem cache, two processes per mode; '
          'stage-plus-process sums archive materialization and server launch to first completion, '
          'excluding experiment source/lease/preflight checks; not cold deployment or download latency',
        causal_scope='Byte-identical rank archives and unchanged GPU execution. '
          'Throughput differences are a no-regression check, not a new kernel optimization.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('report must be new')
    result = analyze(args.root)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('startup_medians', 'throughput_medians',
                       'throughput_pair_changes_percent', 'performance_reference_sequences_equal')}))


if __name__ == '__main__':
    main()
