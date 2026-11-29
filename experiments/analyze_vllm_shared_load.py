"""Validate LOAD same-graph branch diagnostic against corresponding native outputs.

The historical native timings are deliberately not used for speedup ratios.
Different compile branches may produce different tokens: each branch must match
its own native reference, with identical scheduled shapes. This is a synchronous
forward diagnostic, not an input-identical operator ablation or serving result.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics


def execution_shape(record):
    return [(s['phase'], s['kind'], s['cudagraph_mode'],
             [(q['scheduled'], q['computed'], q['prompt'], q['kind']) for q in s['requests']])
            for s in record['steps']]


def analyze(current, reference):
    sequence = ['compiled', 'uncompiled', 'uncompiled', 'compiled']
    for r in (current, reference):
        if not r['passed'] or r['arm'] != 'shared-graphs' or r['sequence'] != sequence:
            raise ValueError('requires successful shared-graph ABBA diagnostic')
        if len(r['steps']) != 80 or len(r['requests']) != 8:
            raise ValueError('incomplete workload')
        for i, branch in enumerate(sequence):
            for request in ('short', 'long'):
                output = r['requests'][f'round-{i}-{branch}-{request}']
                if len(output['tokens']) != 16 or output['finish_reason'] != 'length':
                    raise ValueError('incomplete request')
    if current.get('foundry_active_mode') != 'load':
        raise ValueError('not an actual Foundry LOAD')
    if current['requests'] != reference['requests']:
        raise ValueError('tokens differ from corresponding native branch')
    if execution_shape(current) != execution_shape(reference):
        raise ValueError('actual execution shapes differ')
    before = current['graph_inventory_before']
    after = current['graph_inventory_after_rounds']
    if not before['entries'] or len(after) != 4 or any(s != before for s in after):
        raise ValueError('graph identities or capture count changed')
    phases = []
    for i, branch in enumerate(sequence):
        rows = [s for s in current['steps'] if s['phase'] == f'round-{i}-{branch}']
        if Counter(s['kind'] for s in rows) != {'prefill': 1, 'mixed': 3, 'decode': 16}:
            raise ValueError('unexpected phase execution composition')
        for s in rows:
            flags = [flag for _, flag in s['compile_flags']]
            if not flags or any(flag != (branch == 'uncompiled') for flag in flags):
                raise ValueError('compile branch not active')
            value = s['synchronized_forward_ms']
            if not math.isfinite(value) or value <= 0:
                raise ValueError('invalid diagnostic timing')
        phases.append(dict(phase=f'round-{i}-{branch}', branch=branch,
                           median_forward_ms={kind: statistics.median(
                               s['synchronized_forward_ms'] for s in rows if s['kind'] == kind)
                               for kind in ('prefill', 'mixed', 'decode')}))
    ratios = []
    for compiled_index, uncompiled_index in ((0, 1), (3, 2)):
        ratios.append(dict(compiled_phase=compiled_index, uncompiled_phase=uncompiled_index,
                           uncompiled_over_compiled_mixed=
                           phases[uncompiled_index]['median_forward_ms']['mixed'] /
                           phases[compiled_index]['median_forward_ms']['mixed']))
    return dict(all_passed=True, same_graphs=True, matches_corresponding_native_tokens=True,
                matches_native_execution_shapes=True, requests=8, tokens=128, steps=80,
                scope='one-process synchronous LOAD diagnostic; no serving or startup speedup claim',
                phases=phases, adjacent_mixed_ratios=ratios)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('result', type=Path)
    p.add_argument('--native-reference', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('output must be new')
    report = analyze(json.loads(a.result.read_text()), json.loads(a.native_reference.read_text()))
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
