"""Normal LOAD throughput, server-local SSE latency and peak device memory."""
import json
import math
from pathlib import Path
import statistics as st
import sys


def dist(xs):
    xs=sorted(xs)
    return dict(n=len(xs),mean=st.mean(xs),p95=xs[math.ceil(.95*len(xs))-1],p99=xs[math.ceil(.99*len(xs))-1],maximum=max(xs))


root=Path(sys.argv[1]);result={}
for case in ('short_decode','shared_prefix_c16_warm'):
    result[case]={}
    for version in ('baseline','candidate','candidate-packet','sglang'):
        directory=root/(case+'-'+version) if version!='sglang' else root/'sglang'/(case+'-baseline')
        summary=json.loads((directory/'summary.json').read_text());assert summary['passed']
        m=summary['measurement'] if version=='sglang' else summary['results'][0]['measurement'];qs=m['requests']
        intervals=[(b-a)*1000 for q in qs for a,b in zip(q['arrivals_seconds'],q['arrivals_seconds'][1:])]
        steady=[(b-a)*1000 for q in qs for a,b in zip(q['arrivals_seconds'][9:-9],q['arrivals_seconds'][10:-8])]
        result[case][version]=dict(throughput=m['output_tokens_per_second'],makespan_seconds=m['makespan_seconds'],
            startup_seconds=summary['startup_seconds'],ttft_ms=dist([q['ttft_seconds']*1000 for q in qs]),
            tpot_ms=dist([q['tpot_seconds']*1000 for q in qs]),interval_ms=dist(intervals),steady_interval_ms=dist(steady),
            peak_memory_mib=m['peak_memory_mib'],zero_load_capture=None if version=='sglang' else all(r['capture_calls']==r['cuda_capture_calls']==0 for r in summary['stats']['rank_startup']))
    b=result[case]['baseline'];v=result[case]['candidate-packet']
    result[case]['gain']=dict(throughput_pct=100*(v['throughput']/b['throughput']-1),
        steady_interval_reduction_pct=100*(1-v['steady_interval_ms']['mean']/b['steady_interval_ms']['mean']),
        steady_decode_rate_gain_pct=100*(b['steady_interval_ms']['mean']/v['steady_interval_ms']['mean']-1))
(root/'analysis.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
