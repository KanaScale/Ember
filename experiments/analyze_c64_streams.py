"""Offline review of the nine frozen C64 SSE waves; no GPU execution."""
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import sys

root=Path(sys.argv[1]);output=Path(sys.argv[2]);output.mkdir(parents=True,exist_ok=True)
result={}
for arm in ('sglang_plain','sglang_foundry','ember'):
    rows=[]
    for rd in (1,2,3):
        directory=root/f'round-{rd:02d}-long_prefill_c64-{arm}'
        path=directory/'summary.json';summary=json.loads(path.read_text(encoding='utf-8'))
        assert summary['passed']
        qs=summary['measurement']['requests'];assert len(qs)==64
        origin=min(q['start'] for q in qs);gaps=[];increments=[];tails=[]
        for request,q in enumerate(qs):
            assert len(q['tokens'])==32
            last=0
            for e in q['events']:
                increments.append(e['token_count']-last);last=e['token_count']
            tails.append(q['arrivals_seconds'][-1]-q['arrivals_seconds'][1])
            for j,(a,b) in enumerate(zip(q['arrivals_seconds'],q['arrivals_seconds'][1:])):
                gaps.append(dict(request=request,after_token=j+1,seconds=b-a,
                    start=q['start']+a-origin,end=q['start']+b-origin))
        ordered=sorted(x['seconds'] for x in gaps);long=[x for x in gaps if x['seconds']>.1]
        lines=(directory/'server.log').read_text(encoding='utf-8',errors='replace').splitlines()
        pre=[i+1 for i,line in enumerate(lines) if 'Prefill batch' in line]
        dec=[i+1 for i,line in enumerate(lines) if 'Decode batch' in line]
        rows.append(dict(round=rd,source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            mean_ttft=st.mean(q['ttft_seconds'] for q in qs),
            mean_first_to_last=st.mean(q['arrivals_seconds'][-1]-q['arrivals_seconds'][0] for q in qs),
            mean_second_to_last=st.mean(tails),event_increment_counts=dict(collections.Counter(increments)),
            gap_quantiles_seconds={str(p):ordered[math.ceil(p*len(ordered))-1] for p in (.5,.95,.99,1)},
            long_gap_count=len(long),long_gap_requests=len({x['request'] for x in long}),
            long_gap_after_token_counts=dict(collections.Counter(x['after_token'] for x in long)),
            long_gap_fraction_of_summed_wait=sum(x['seconds'] for x in long)/sum(ordered),
            long_gap_end_span_ms=1000*(max(x['end'] for x in long)-min(x['end'] for x in long)) if long else 0,
            long_gaps=long,prefill_log_count=len(pre),decode_log_lines=dec,last_prefill_log_line=max(pre,default=None)))
    result[arm]=dict(rounds=rows,means={k:st.mean(x[k] for x in rows) for k in
        ('mean_ttft','mean_first_to_last','mean_second_to_last','long_gap_fraction_of_summed_wait')})
(output/'analysis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({k:v['means'] for k,v in result.items()},indent=2))
