"""Decompose inter-replay gaps in an existing node-level Nsight SQLite."""
import collections,json,sqlite3,statistics,sys
from pathlib import Path
db=sqlite3.connect(sys.argv[1])
rows=db.execute('SELECT k.start,k.end,k.deviceId,k.correlationId,k.graphNodeId,s.value,k.globalPid FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id ORDER BY k.start').fetchall()
groups=collections.defaultdict(list)
for v in rows:
 if v[4] is not None:groups[v[2],v[3]].append(v)
nodes=collections.Counter(len(g) for (d,c),g in groups.items() if d==0 and sum('multimem_all_reduce' in v[5] for v in g)==48).most_common(1)[0][0]
graphs={d:sorted([g for (dev,c),g in groups.items() if dev==d and len(g)==nodes],key=lambda g:g[0][0]) for d in range(4)}
last=max(v[1] for v in rows if v[4] is None and 'GatherGroupedGemm' in v[5])
valid=[i for i in range(min(map(len,graphs.values()))) if all(graphs[d][i][0][0]>last for d in range(4))][2:-2]
records=[]
for i in valid:
 for d in range(4):
  g=graphs[d][i];p=graphs[d][i-1];pid=g[0][6]
  apis=db.execute('select r.start,r.end,s.value from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id where r.start>? and r.start<? and (r.globalTid >> 24)=(? >> 24)',(p[-1][1],g[0][0],pid)).fetchall()
  launches=[x for x in apis if x[2].startswith('cudaGraphLaunch')]
  assert len(launches)==1
  a,b,_=launches[0]
  records.append(dict(rank=d,gap_us=(g[0][0]-p[-1][1])/1000,prelaunch_us=(a-p[-1][1])/1000,launch_api_us=(b-a)/1000,stream_sync_count=sum(x[2].startswith('cudaStreamSynchronize') for x in apis),memcpy_count=sum(x[2].startswith('cudaMemcpyAsync') for x in apis)))
out={'replays':len(valid),'nodes':nodes,'means':{k:statistics.mean(x[k] for x in records) for k in records[0] if k!='rank'},'scope':'Node-profiled trace; launch API duration includes instrumentation; per-rank gap differs from group gap and is not an unprofiled speedup bound','records':records}
Path(sys.argv[2]).write_text(json.dumps(out,indent=2))
print(json.dumps(out['means']))
