"""Read actual-model direct-template measurements; never infer capture removal."""
import argparse
import json
from pathlib import Path
import statistics

from experiments.analyze_rank_template_costs import analyze as graph_costs
from experiments.run_direct_template_model import direct_view_count


def analyze(root):
    summary=json.loads((root/'model-summary.json').read_text())
    qualification=json.loads((root/'correctness-qualification.json').read_text())
    if not summary['all_passed'] or not qualification['all_passed'] or not summary['diagnostic_removed_before_timing']:
        raise ValueError('complete controlled qualification and uninstrumented measurements required')
    groups={phase:[r for r in summary['arms'] if r['phase']==phase] for phase in ('startup','performance')}
    for rows in groups.values():
        if [r['mode'] for r in rows]!=['baseline','direct','direct','baseline']:
            raise ValueError('requires complete ABBA measurements')
    first=[r['model']['first_request']['token_ids'] for r in groups['startup']]
    if any(ids!=first[0] for ids in first):
        raise ValueError('first-request tokens differ')
    startup={mode:{key:statistics.median(r['model'][key] for r in groups['startup'] if r['mode']==mode)
        for key in ('ready_seconds','process_to_first_token_seconds','process_to_first_completion_seconds')}
        for mode in ('baseline','direct')}
    times=[r['model']['process_to_first_completion_seconds'] for r in groups['startup']]
    startup_pairs=[dict(saved_seconds=times[0]-times[1],speedup=times[0]/times[1]),
                   dict(saved_seconds=times[3]-times[2],speedup=times[3]/times[2])]
    performance=[]
    for row in groups['performance']:
        result=json.loads((root/row['key']/'arm0-load/measure/summary.json').read_text())
        if not result['all_passed'] or result['runs_requested']!=3:
            raise ValueError('incomplete throughput measurement')
        performance.append(dict(key=row['key'],mode=row['mode'],
            medians=result['medians_by_concurrency'],
            repeated_outputs_equal=result['all_outputs_match_reference'],
            token_reference=result['token_reference_by_concurrency']))
    medians, pairs={},{}
    for concurrency in ('1','32','64'):
        values=[r['medians'][concurrency]['output_tokens_per_second'] for r in performance]
        baseline=statistics.median((values[0],values[3]))
        direct=statistics.median((values[1],values[2]))
        medians[concurrency]=dict(baseline=baseline,direct=direct,change_percent=100*(direct/baseline-1))
        pairs[concurrency]=[100*(values[1]/values[0]-1),100*(values[2]/values[3]-1)]
    guards={}
    for row in summary['arms']:
        log=(root/row['key']/'arm0-load/server.log').read_text(encoding='utf-8')
        if row['mode']=='direct':
            direct_view_count(log)
        records=[json.loads(line.split('[Ember TP4 LOAD guard] ',1)[1]) for line in log.splitlines() if '[Ember TP4 LOAD guard] ' in line]
        if sorted(r['rank'] for r in records)!=[0,1,2,3] or not all(
            r['registered_rows']==3354 and r['local_inputs_match'] and r['peer_entries_nonzero'] and r['archive']['all_matched'] for r in records):
            raise ValueError('missing or failed communication guard')
        guards[row['key']]=records
    return dict(all_completed=True,capture_backed=True,semantic_binding_ready=False,
        whole_graph_materialization=False,correctness=qualification,
        startup_medians=startup,startup_pairs=startup_pairs,throughput_medians=medians,
        throughput_pair_changes_percent=pairs,throughput_records=performance,
        graph_stages={r['key']:graph_costs(root/r['key']/'arm0-load/server.log') for r in groups['startup']},
        communication_guards=guards,
        scope='same rebuilt-source baseline, same GPUs and binary communication audit; '
              'server-local warm-cache starts; no package expansion; two independent processes per mode')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        p.error('output must be new')
    result=analyze(args.root)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('startup_medians','startup_pairs','throughput_medians','throughput_pair_changes_percent')}))
