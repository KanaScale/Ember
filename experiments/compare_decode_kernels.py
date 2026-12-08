"""Apply one kernel taxonomy and one interior-graph rule to both trace sets."""
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import statistics as st
import sys


def category(name):
    n=name.lower()
    if n.startswith('nvjet_') or any(x in n for x in ('gemm','gemv','splitkreduce')):return 'gemm'
    if any(x in n for x in ('all_reduce','all_gather','allgather')):return 'tp_collective'
    if any(x in n for x in ('batchdecode','batchprefill','mergestates')):return 'attention'
    if 'qknorm' in n or ('rmsnormkernel' in n and 'oi641281281' in n):return 'qk_norm'
    if 'norm' in n:return 'residual_final_norm'
    if 'rope' in n or 'rotary' in n:return 'rope'
    if 'store_kvcache' in n or n=='index_elementwise_kernel':return 'kv_write'
    if 'act_and_mul' in n:return 'activation'
    return 'other'


def analyze(path):
    db=sqlite3.connect(path);result=[]
    for (device,) in db.execute('select distinct deviceId from CUPTI_ACTIVITY_KIND_KERNEL order by deviceId'):
        launches=list(db.execute('select correlationId,count(*),min(start),max(end) from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? group by correlationId having count(*)>100 order by min(start)',(device,)))
        selected=launches[2:-1]
        names=defaultdict(lambda:[0,0.0]);cats=defaultdict(float);spans=[];unions=[];device_unions=[];outside=defaultdict(lambda:[0,0.0])
        for corr,count,start,end in selected:
            last=start;busy=0
            for a,b,name in db.execute('select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.deviceId=? and k.correlationId=? order by k.start',(device,corr)):
                names[name][0]+=1;names[name][1]+=(b-a)/1e6;cats[category(name)]+=(b-a)/1e6
                busy+=max(0,b-max(a,last));last=max(last,b)
            spans.append((end-start)/1e6);unions.append(busy/1e6)
            intervals=list(db.execute('select start,end from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? and correlationId=? union all select start,end from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=? and correlationId=? order by start',(device,corr,device,corr)))
            last=start;busy=0
            for a,b in intervals:
                busy+=max(0,b-max(a,last));last=max(last,b)
            device_unions.append(busy/1e6)
        for (corr,_,start,end),(_,_,next_start,_) in zip(selected,selected[1:]):
            for a,b,name in db.execute('select k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where k.deviceId=? and k.correlationId!=? and k.start>=? and k.end<=? order by k.start',(device,corr,start,next_start)):
                outside[name][0]+=1;outside[name][1]+=(b-a)/1e6
        n=len(selected)
        copies=[db.execute('select count(*),coalesce(sum(end-start),0),coalesce(sum(bytes),0) from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=? and correlationId=?',(device,launch[0])).fetchone() for launch in selected]
        listing=lambda xs,div:[dict(name=k,count_per_graph=v[0]/div,ms_per_graph=v[1]/div) for k,v in sorted(xs.items(),key=lambda x:-x[1][1])]
        result.append(dict(device=device,captured_graphs=len(launches),analyzed_graphs=n,kernels_per_graph=sum(v[0] for v in names.values())/n,
                           graph_kernel_span_ms=st.mean(spans),kernel_union_ms=st.mean(unions),non_kernel_span_ms=st.mean(spans)-st.mean(unions),
                           kernel_memcpy_union_ms=st.mean(device_unions),uncovered_span_ms=st.mean(spans)-st.mean(device_unions),
                           category_ms={k:v/n for k,v in cats.items()},kernels=listing(names,n),
                           graph_memcpy=dict(count_per_graph=sum(c[0] for c in copies)/n,ms_per_graph=sum(c[1] for c in copies)/n/1e6,bytes_per_graph=sum(c[2] for c in copies)/n),
                           outside_graph_kernels=listing(outside,n-1)))
    return result


root=Path(sys.argv[1]);ember=root.parent/'decode-timeline-20261208';output={}
for case in ('short_decode','shared_prefix_c16_warm'):
    output[case]={name:analyze(folder/(case+'-nsys')/'trace.sqlite') for name,folder in [('ember',ember),('sglang',root)]}
    for name,ranks in output[case].items():
        print(case,name,json.dumps([{k:v for k,v in r.items() if k not in ('kernels','outside_graph_kernels')} for r in ranks]))
(root/'kernel-comparison.json').write_text(json.dumps(output,indent=2))
