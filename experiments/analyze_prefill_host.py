"""Summarize actual RPC tails and experiment-only CPU placement samples."""
import argparse
import json
from pathlib import Path
import sqlite3
import statistics
from collections import Counter, defaultdict


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    def quantile(q):
        position = (len(values)-1)*q
        lo = int(position)
        return values[lo] + (values[min(lo+1,len(values)-1)]-values[lo])*(position-lo)
    return {'count':len(values),'mean':statistics.mean(values),
            'p50':quantile(.5),'p95':quantile(.95),'p99':quantile(.99),'max':values[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    result = {'rpc_unit':'milliseconds','cases':{}}
    for label in ('unbound','bound','baseline','affinity','prepared','prepared-probe'):
        path = args.root/label/'summary.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        m = data['measurement']
        prefill = [r for r in m['rpc_calls'] if r['op']=='prefill_batch']
        fixed = [r for r in prefill if r['tokens']==192 and r['samples']==0]
        case = {k:m[k] for k in ('seconds','output_tokens_per_second','prefill_seconds','decode_seconds','other_seconds','memory_mib')}
        case.update(prefill_rpc_ms=distribution([r['seconds']*1000 for r in prefill]),
                    fixed_192_no_sample_ms=distribution([r['seconds']*1000 for r in fixed]),
                    prefill_over_50ms=sum(r['seconds']>.05 for r in prefill),
                    host_cpus=[r.get('host_cpu') for r in data['rank_startup']])
        shapes = defaultdict(list)
        for row in prefill:
            shapes[f"tokens={row['tokens']},chunks={row['chunks']},samples={row['samples']}"].append(row['seconds']*1000)
        case['shapes_ms'] = {shape:distribution(values) for shape,values in shapes.items()}
        profiles = data.get('worker_profile')
        if profiles:
            batches = list(zip(*(p['prefill'] for p in profiles)))
            collision = [len({r['cpu_start']//2 for r in rows})<len(rows) for rows in batches]
            case['cpu_probe'] = {
                'physical_core_mapping':'h20 lscpu: adjacent logical CPUs are SMT siblings',
                'start_smt_collision_batches':sum(collision),
                'collision_rpc_ms':distribution([r['seconds']*1000 for r,c in zip(prefill,collision) if c]),
                'other_rpc_ms':distribution([r['seconds']*1000 for r,c in zip(prefill,collision) if not c]),
                'max_rank_thread_ms':distribution([max(r['thread_seconds'] for r in rows)*1000 for rows in batches]),
                'max_rank_cuda_span_ms':distribution([max(r['cuda_span_ms'] for r in rows) for rows in batches]),
                'rank_cpu_pairs':[sorted({(r['cpu_start'],r['cpu_end']) for r in p['prefill']}) for p in profiles],
                'rank_gc_seconds':[sum(r['end']-r['start'] for r in p['gc']) for p in profiles],
                'slow_calls':[{'rpc':rpc,'ranks':rows} for rpc,rows in zip(prefill,batches) if rpc['seconds']>.05],
            }
        result['cases'][label] = case
    trace = args.root/'trace.sqlite'
    if trace.exists():
        db = sqlite3.connect(trace)
        names = dict(db.execute('SELECT id,value FROM StringIds'))
        traces = []
        for start,end,tid in db.execute("SELECT start,end,globalTid FROM NVTX_EVENTS WHERE text='prefill_29' ORDER BY globalTid"):
            api = db.execute('SELECT start,end,nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=? AND start>=? AND end<=? ORDER BY start',(tid,start,end)).fetchall()
            stages = defaultdict(float)
            for a,b,name in db.execute('SELECT start,end,text FROM NVTX_EVENTS WHERE globalTid=? AND start>=? AND end<=?',(tid,start,end)):
                if name and name!='prefill_29':stages[name]+=(b-a)/1e6
            traces.append({'tid':tid,'wall_ms':(end-start)/1e6,
                'cuda_api_counts':dict(Counter(names[n] for a,b,n in api)),
                'cuda_api_max_ms':max((b-a)/1e6 for a,b,n in api),
                'cuda_api_largest_gap_ms':max((nxt[0]-prev[1])/1e6 for prev,nxt in zip(api,api[1:])),
                'nested_stage_ms':dict(stages)})
        result['nsight_prefill_29'] = traces
        db.close()
    (args.root/'tail-analysis.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({name:{k:v for k,v in case.items() if k not in ('cpu_probe','memory_mib','shapes_ms')}
                      for name,case in result['cases'].items()},indent=2))


if __name__=='__main__':
    main()
