"""Export or analyze the three 32 GiB/C64 completion timelines; CPU only."""
import argparse,json,statistics
from pathlib import Path

ARMS=('ember','vllm','sglang')

def read_arm(path):
    rows=[]
    with path.open(encoding='utf-8') as f:
        for line in f:
            raw=json.loads(line)
            content=[]
            for event in raw['responses']:
                for packet in event['packets']:
                    if packet.get('name')!='data' or packet['value'].strip()=='[DONE]':
                        continue
                    body=json.loads(packet['value'])
                    if body.get('error'):
                        raise ValueError('stream error')
                    if any(c.get('text') for c in body.get('choices',[])):
                        content.append(event['perf_ns'])
            r=[raw['start_perf_ns'],content[0],content[-1],raw['responses'][-1]['perf_ns']]
            if raw['status']!=200 or r!=sorted(r):
                raise ValueError('invalid HTTP status or timestamps')
            rows.append(r)
    if len(rows)!=128:
        raise ValueError(f'{path}: expected 128 streams, got {len(rows)}')
    zero=min(r[0] for r in rows)
    return sorted([[x-zero for x in r] for r in rows])

def analyze(r):
    if len(r)!=128 or any(len(row)!=4 or row!=sorted(row) for row in r):
        raise ValueError('expected 128 ordered four-timestamp rows')
    r=sorted(r)
    init_end=sorted(row[3] for row in r[:64])
    last=max(r,key=lambda row:row[3])
    sec=lambda x:round(x/1e9,6)
    def cohort(rows):
        return {name:sec(statistics.mean(row[j]-row[i] for row in rows))
                for name,i,j in [('ttft_mean_s',0,1),('content_mean_s',1,2),
                                 ('last_content_to_final_sse_mean_s',2,3),('request_mean_s',0,3)]}
    final_end=max(row[3] for row in r)
    mean_inflight=sum(row[3]-row[0] for row in r)/(final_end-r[0][0])
    return dict(makespan_s=sec(final_end),start_65_s=sec(r[64][0]),start_128_s=sec(r[-1][0]),
        after_last_start_s=sec(final_end-r[-1][0]),first_cohort_first_end_s=sec(init_end[0]),
        first_cohort_last_end_s=sec(init_end[-1]),
        first_refill_relative_to_first_cohort_first_end_s=sec(r[64][0]-init_end[0]),
        last_finisher=dict(start_s=sec(last[0]),duration_s=sec(last[3]-last[0]),ttft_s=sec(last[1]-last[0]),
                           content_s=sec(last[2]-last[1]),end_sse_tail_s=sec(last[3]-last[2])),
        first_64=cohort(r[:64]),later_64=cohort(r[64:]),mean_http_inflight=round(mean_inflight,3))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--run',type=Path,help='fixed-memory-matrix-20261209 directory (contains b32)')
    g.add_argument('--trace',type=Path,help='previously exported timestamp-only JSON')
    p.add_argument('--export',type=Path,help='write timestamp data without text, IDs, or absolute clocks')
    a=p.parse_args()
    if a.run:
        traces={arm:read_arm(a.run/'b32'/'long_c64'/arm/'client'/'measure'/'profile_export_raw.jsonl')
                for arm in ARMS}
    else:
        traces=json.loads(a.trace.read_text(encoding='utf-8'))
    if a.export:
        with a.export.open('x',encoding='utf-8') as f:
            json.dump(traces,f,separators=(',',':'))
    print(json.dumps({arm:analyze(traces[arm]) for arm in ARMS},indent=2))

if __name__=='__main__':
    main()

