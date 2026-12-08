"""Align native SGLang graph events with the existing Ember stable-step selection."""
import json
from pathlib import Path
import statistics as st
import sys


root=Path(sys.argv[1]);result={}
for name,prompt,count,bs in [('short_decode',128,128,1),('shared_prefix_c16_warm',2048,64,16)]:
    row={'ranks':[]}
    for mode in ('baseline','diagnostic'):
        s=json.loads((root/(name+'-'+mode)/'summary.json').read_text())
        m=s['measurement'];qs=m['requests']
        intervals=[(b-a)*1000 for q in qs for a,b in zip(q['arrivals_seconds'][9:-9],q['arrivals_seconds'][10:-8])]
        row[mode]=dict(throughput=m['output_tokens_per_second'],steady_interval_ms=st.mean(intervals),
                       ttft_ms=st.mean(q['ttft_seconds']*1000 for q in qs),
                       tpot_ms=st.mean(q['tpot_seconds']*1000 for q in qs))
    for rank in range(4):
        xs=json.loads((root/(name+'-diagnostic')/f'graph-rank-{rank}.json').read_text())
        selected=[x for x in xs if x['batch']==bs and x['lengths'] and min(x['lengths'])-1>=prompt+8 and max(x['lengths'])-1<=prompt+count-10]
        row['ranks'].append(dict(rank=rank,n=len(selected),**{k:st.mean(x[k] for x in selected) for k in ('graph_ms','cycle_ms','gap_after_ms')}))
    result[name]=row
(root/'event-analysis.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
