"""Aggregate only the marked C64 request interval in an Nsight SQLite export."""
import json
from pathlib import Path
import sqlite3
import sys


root=Path(sys.argv[1])
db=sqlite3.connect(root/'trace.sqlite')
start,end=db.execute("select start,end from NVTX_EVENTS where text='EMBER_C64'").fetchone()
rows=db.execute('select k.deviceId,s.value,count(*),sum(k.end-k.start)/1e9 '
    'from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName '
    'where k.start>=? and k.end<=? group by k.deviceId,k.shortName '
    'order by k.deviceId,4 desc',(start,end)).fetchall()
devices=[]
for device in sorted({r[0] for r in rows}):
    totals={}
    for _,name,count,seconds in (r for r in rows if r[0]==device):
        if name.startswith('nvjet_') or name=='splitKreduce_kernel':category='gemm'
        elif 'Prefill' in name:category='prefill_attention'
        elif 'Decode' in name or 'MergeStates' in name:category='decode_and_merge'
        elif 'all_reduce' in name:category='all_reduce'
        elif name=='_prepare':category='qkv_prepare'
        else:category='other'
        totals[category]=totals.get(category,0)+seconds
    busy,last=0,start
    for a,b in db.execute('select start,end from CUPTI_ACTIVITY_KIND_KERNEL '
                          'where deviceId=? and start>=? and end<=? order by start',
                          (device,start,end)):
        busy+=max(0,b-max(a,last));last=max(last,b)
    devices.append({'device':device,'kernel_seconds_by_category':totals,
                    'kernel_union_seconds':busy/1e9,'wall_minus_kernel_union_seconds':(end-start-busy)/1e9})
result={'nvtx_range':[start,end],'wall_seconds':(end-start)/1e9,
        'devices':devices,'kernel_names':rows,
        'scope':'diagnostic run; sums are not critical-path savings; gaps may include copies'}
(root/'analysis.json').write_text(json.dumps(result,indent=2))
print(json.dumps({'wall_seconds':result['wall_seconds'],'devices':devices},indent=2))
