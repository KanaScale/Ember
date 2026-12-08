"""Kernel composition inside steady decode graph launches; profiler-only data."""
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import statistics as st
import sys


def category(name):
    lower=name.lower()
    if name.startswith('nvjet_') or any(s in lower for s in ('splitkreduce','gemv','gemm')):return 'gemm'
    if 'all_reduce' in lower or 'allgather' in lower:return 'tp_collective'
    if 'decode' in lower or 'mergestates' in lower:return 'attention'
    if 'norm' in lower:return 'norm'
    if 'rotary' in lower:return 'rope'
    return 'other'


root=Path(sys.argv[1]);results={}
for case in ('short_decode','shared_prefix_c16_warm'):
    db=sqlite3.connect(root/(case+'-nsys')/'trace.sqlite')
    devices=[]
    for (device,) in db.execute('select distinct deviceId from CUPTI_ACTIVITY_KIND_KERNEL order by deviceId'):
        launches=list(db.execute('select correlationId,count(*),min(start),max(end) from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? group by correlationId having count(*)>100 order by min(start)',(device,)))
        selected=launches[2:-1]  # Exclude collector start/stop boundaries, keep every interior launch.
        names=defaultdict(lambda:[0,0.0]);categories=defaultdict(float);spans=[];unions=[]
        for corr,count,start,end in selected:
            kernels=list(db.execute('select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.deviceId=? and k.correlationId=? order by k.start',(device,corr)))
            last=start;busy=0
            for a,b,name in kernels:
                names[name][0]+=1;names[name][1]+=(b-a)/1e6;categories[category(name)]+=(b-a)/1e6
                busy+=max(0,b-max(a,last));last=max(last,b)
            spans.append((end-start)/1e6);unions.append(busy/1e6)
        n=len(selected)
        devices.append({'device':device,'captured_graphs':len(launches),'analyzed_graphs':n,
                        'graph_kernel_span_ms':st.mean(spans),'kernel_union_ms':st.mean(unions),
                        'within_graph_gap_ms':st.mean(a-b for a,b in zip(spans,unions)),
                        'category_ms_per_graph':{k:v/n for k,v in categories.items()},
                        'top_kernels':[{'name':name,'count_per_graph':v[0]/n,'ms_per_graph':v[1]/n} for name,v in sorted(names.items(),key=lambda item:-item[1][1])]})
    results[case]=devices
    print(case,json.dumps([{k:v for k,v in d.items() if k!='top_kernels'} for d in devices],indent=2))
(root/'kernel-analysis.json').write_text(json.dumps(results,indent=2))
