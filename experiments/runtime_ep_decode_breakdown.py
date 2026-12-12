import collections,json,sqlite3,statistics as st,sys
from pathlib import Path

path=Path(sys.argv[1]);output=Path(sys.argv[2])
db=sqlite3.connect(path)
rows=db.execute('SELECT k.start,k.end,k.deviceId,k.correlationId,k.graphNodeId,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id ORDER BY k.start').fetchall()
groups=collections.defaultdict(list)
for r in rows:
 if r[4] is not None:groups[r[2],r[3]].append(r)
count=collections.Counter(len(g) for (d,c),g in groups.items() if d==0 and sum('multimem_all_reduce' in r[5] for r in g)==48).most_common(1)[0][0]
graphs={d:sorted([g for (dev,c),g in groups.items() if dev==d and len(g)==count],key=lambda g:g[0][0]) for d in range(4)}
last=max(r[1] for r in rows if r[4] is None and 'GatherGroupedGemm' in r[5])
valid=[i for i in range(min(map(len,graphs.values()))) if all(graphs[d][i][0][0]>last for d in range(4))][2:-2]
categories=collections.defaultdict(list);records=[];spans=[];gaps=[]
for i in valid:
 gs=[graphs[d][i] for d in range(4)]
 assert max(g[0][0] for g in gs)<min(g[-1][1] for g in gs)
 spans.append((max(g[-1][1] for g in gs)-min(g[0][0] for g in gs))/1e6)
 gaps.append((min(g[0][0] for g in gs)-max(graphs[d][i-1][-1][1] for d in range(4)))/1e6)
 ars=[[r for r in g if 'multimem_all_reduce' in r[5]] for g in gs]
 assert all(len(a)==48 for a in ars)
 for layer in range(48):
  a=[ar[layer] for ar in ars]
  gemms=[[r for r in g if r[0]<ar[0] and ('GatherGroupedGemm' in r[5] or 'GroupedGemmFinalize' in r[5] or r[5] in ('_up','_down'))][-2:] for g,ar in zip(gs,a)]
  assert all(len(g)==2 for g in gemms)
  compute=[sum(r[1]-r[0] for r in gg)/1000 for gg in gemms]
  starts=[r[0]/1000 for r in a]
  records.append(dict(arrival_spread_us=max(starts)-min(starts),after_last_us=max(r[1]/1000 for r in a)-max(starts),gemm_start_spread_us=(max(g[0][0] for g in gemms)-min(g[0][0] for g in gemms))/1000,gemm_spread_us=max(compute)-min(compute),slowest_gemm_us=max(compute)))
 for g in gs:
  for a,b,d,c,n,name in g:categories[name].append((b-a)/1000)
total=sum(sum(v) for v in categories.values())
result={'nodes':count,'stable_replays':len(valid),'layers':len(records),'span_ms':st.mean(spans),'gap_ms':st.mean(gaps),'means':{key:st.mean(r[key] for r in records) for key in records[0]},'correlation':st.correlation([r['arrival_spread_us'] for r in records],[r['gemm_spread_us'] for r in records]),'kernels':[dict(name=k,calls=len(v),mean_us=st.mean(v),share=sum(v)/total) for k,v in sorted(categories.items(),key=lambda kv:sum(kv[1]),reverse=True)],'scope':'profiled complete stable replay subset, not unprofiled timing; overlapping kernel durations are not additive speedups'}
output.write_text(json.dumps(result,indent=2))
print(json.dumps({**result,'kernels':result['kernels'][:12]},indent=2))
