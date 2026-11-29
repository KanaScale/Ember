"""Compare paired real-model preparation measurements without inferring capture removal."""
import argparse
import json
from pathlib import Path
import re
import statistics

from experiments.run_direct_template_model import direct_view_count


def analyze(root):
    phases = {p: json.loads((root/f'{p}-summary.json').read_text())
              for p in ('controlled', 'startup', 'performance')}
    if not all(p['all_passed'] for p in phases.values()):
        raise ValueError('incomplete model experiment')
    for p in ('startup', 'performance'):
        if [a['mode'] for a in phases[p]['arms']] != ['observe','bind','bind','observe']:
            raise ValueError('requires complete ABBA')
    first = [a['model']['first_request']['token_ids'] for a in phases['startup']['arms']]
    if any(x != first[0] for x in first):
        raise ValueError('first request outputs differ')
    records = []
    for phase in phases.values():
        for arm in phase['arms']:
            path = root/arm['key']
            log = (path/'arm0-load/server.log').read_text(encoding='utf-8')
            direct_view_count(log)
            guards = [json.loads(line.split('[Ember TP4 LOAD guard] ')[1])
                      for line in log.splitlines() if '[Ember TP4 LOAD guard] ' in line]
            if (sorted(g['rank'] for g in guards) != [0,1,2,3]
                    or not all(g['registered_rows']==3354 and g['local_inputs_match']
                               and g['peer_entries_nonzero'] and g['archive']['all_matched'] for g in guards)):
                raise ValueError('communication guard missing or failed')
            bindings = [json.loads((path/f'resources/rank-{r}.json').read_text()) for r in range(4)]
            expected = 64 if arm['mode']=='observe' else 0
            if any(b['initial_plan_calls']!=expected or len(b['bindings'])!=64 for b in bindings):
                raise ValueError('incomplete semantic preparation')
            prep = [float(x) for x in re.findall(r'per-shape prep ([\d.]+)s', log)]
            if len(prep)!=4:
                raise ValueError('missing per-rank preparation timers')
            records.append(dict(key=arm['key'],mode=arm['mode'],phase=phase['phase'],
                                prep_seconds=prep, initial_plan_calls=[b['initial_plan_calls'] for b in bindings],
                                initialize_seconds=[b['initialize_seconds'] for b in bindings]))
    startup = phases['startup']['arms']
    values = [a['model']['process_to_first_completion_seconds'] for a in startup]
    baseline, bound = statistics.median((values[0],values[3])), statistics.median((values[1],values[2]))
    startup_stages = [r for r in records if r['phase']=='startup']
    stage_max = [max(r['prep_seconds']) for r in startup_stages]
    prep_baseline, prep_bound = statistics.median((stage_max[0],stage_max[3])), statistics.median((stage_max[1],stage_max[2]))
    throughput, repeat_equal = {}, []
    measures = [json.loads((root/a['key']/'arm0-load/measure/summary.json').read_text())
                for a in phases['performance']['arms']]
    if not all(m['all_passed'] and m['runs_requested']==3 for m in measures):
        raise ValueError('incomplete throughput rounds')
    for c in ('1','32','64'):
        v=[m['medians_by_concurrency'][c]['output_tokens_per_second'] for m in measures]
        a,b=statistics.median((v[0],v[3])),statistics.median((v[1],v[2]))
        throughput[c]=dict(baseline=a,bound=b,change_percent=100*(b/a-1),
                           pair_changes_percent=[100*(v[1]/v[0]-1),100*(v[2]/v[3]-1)])
    return dict(all_passed=True,scope='FlashInfer decode preparation only; full-rank graph parameters remain capture-backed',
        full_model_capture_eliminated=False,full_graph_materialization=False,
        startup=dict(baseline=baseline,bound=bound,saved_seconds=baseline-bound,
                     individual_seconds=values,pair_saved_seconds=[values[0]-values[1],values[3]-values[2]]),
        preparation=dict(baseline_max_rank_median=prep_baseline,bound_max_rank_median=prep_bound,
                         change_percent=100*(prep_bound/prep_baseline-1),
                         individual_max_rank_seconds=stage_max,
                         caveat='max rank duration is a stage proxy, not an independently measured all-rank Ready interval'),
        throughput=throughput,performance_repeated_outputs_equal=[m['all_outputs_match_reference'] for m in measures],
        records=records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        p.error('output must be new')
    result=analyze(a.root)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('startup','preparation','throughput')}))
