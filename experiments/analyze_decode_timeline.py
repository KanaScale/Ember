"""Separate overlapping host waits from the decode-stream critical path."""
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import sys


def distribution(values):
    values=sorted(values)
    if not values:return None
    return {'n':len(values),'mean':st.mean(values),'p50':values[math.ceil(.5*len(values))-1],
            'p95':values[math.ceil(.95*len(values))-1],'max':values[-1]}


def analyze(root, fixture):
    output={}
    for case in (c for c in fixture['cases'] if c['name'] in ('short_decode','shared_prefix_c16_warm')):
        name=case['name'];base=json.loads((root/(name+'-baseline')/'summary.json').read_text())
        directory=root/(name+'-diagnostic');trace=json.loads((directory/'summary.json').read_text())
        h=json.loads((directory/'timeline-host.json').read_text())['records']
        bs=1 if name=='short_decode' else 16
        prompt_length=len(case['prompts'][0]['input_ids']);low=prompt_length+8;high=prompt_length+case['output_tokens']-10
        result={'throughput':{k:s['measurement']['output_tokens_per_second'] for k,s in [('baseline',base),('diagnostic',trace)]},
                'steady_selection':{'batch':bs,'input_positions':[low,high]},'ranks':[]}
        for k,s in [('baseline',base),('diagnostic',trace)]:
            qs=s['measurement']['requests']
            result[k+'_tpot_ms']=distribution([q['tpot_seconds']*1000 for q in qs])
            result[k+'_steady_intervals_ms']=distribution([(b-a)*1000 for q in qs for a,b in zip(q['arrivals_seconds'][9:-9],q['arrivals_seconds'][10:-8])])
        result['throughput']['instrumentation_change_pct']=100*(result['throughput']['diagnostic']/result['throughput']['baseline']-1)
        selected_by_rank=[]
        for rank in range(4):
            data=json.loads((directory/f'timeline-rank-{rank}.json').read_text());steps=data['gpu_steps'];records=data['records']
            selected=[s for s in steps if s['batch']==bs and min(s['positions'])>=low and max(s['positions'])<=high]
            seqs={s['seq'] for s in selected};selected_by_rank.append(selected)
            pairs=[(a,b) for a,b in zip(steps,steps[1:]) if a['seq'] in seqs and b['seq'] in seqs]
            summary={'rank':rank,'selected':len(selected),'all_steps':len(steps),'gpu':{k:distribution([s[k] for s in selected]) for k in ('fill_ms','graph_ms','output_ms','total_ms')},
                     'stream_cycle_ms':distribution([b['gpu_ms'][0]-a['gpu_ms'][0] for a,b in pairs]),
                     'stream_gap_ms':distribution([b['gpu_ms'][0]-a['gpu_ms'][3] for a,b in pairs]),
                     'host':{n:distribution([(r['end']-r['start'])*1000 for r in records if r['name']==n and r['seq'] in seqs]) for n in sorted({r['name'] for r in records})}}
            result['ranks'].append(summary)
        seqs={s['seq'] for s in selected_by_rank[0]}
        result['coordinator_ms']={n:distribution([(r['end']-r['start'])*1000 for r in h if r['name']==n and r['seq'] in seqs]) for n in sorted({r['name'] for r in h}) if n not in ('http_request','sink_get','http_write','publish_token')}
        step_by_seq=[{s['seq']:s for s in selected} for selected in selected_by_rank]
        common=set.intersection(*(set(d) for d in step_by_seq))
        result['max_rank_graph_ms']=distribution([max(d[seq]['graph_ms'] for d in step_by_seq) for seq in common])
        requests={r['sink']:r['prompt_sha256'] for r in h if r['name']=='http_request'}
        qs={hashlib.sha256(p['text'].encode()).hexdigest():q for p,q in zip(case['prompts'],trace['measurement']['requests'])}
        publish={(r['sink'],r['count']):r for r in h if r['name']=='publish_token'}
        got={(r['sink'],r['count']):r for r in h if r['name']=='sink_get'}
        writes={(r['sink'],r['count']):r for r in h if r['name']=='http_write'}
        deltas={k:[] for k in ('publish_to_sink_ms','json_socket_ms','socket_end_to_client_ms','sink_to_client_ms','publish_to_client_ms')}
        for key,pub in publish.items():
            sink,count=key
            if not 10<=count<=case['output_tokens']-8:continue
            q=qs[requests[sink]];arrival=q['start']+q['arrivals_seconds'][count-1];write=writes[key]
            deltas['publish_to_sink_ms'].append((got[key]['start']-pub['start'])*1000)
            deltas['json_socket_ms'].append((write['end']-write['start'])*1000)
            deltas['socket_end_to_client_ms'].append((arrival-write['end'])*1000)
            deltas['sink_to_client_ms'].append((arrival-got[key]['start'])*1000)
            deltas['publish_to_client_ms'].append((arrival-pub['start'])*1000)
        result['http']={k:distribution(v) for k,v in deltas.items()}
        output[name]=result
    return output


if __name__=='__main__':
    root=Path(sys.argv[1]);fixture=json.loads(Path(sys.argv[2]).read_text())
    result=analyze(root,fixture)
    (root/'analysis.json').write_text(json.dumps(result,indent=2))
    for case,r in result.items():
        print(case,'throughput',r['throughput'],'base/diag steady',r['baseline_steady_intervals_ms'],r['diagnostic_steady_intervals_ms'])
        for rank in r['ranks']:
            print('rank',rank['rank'],'n',rank['selected'],'gpu',{k:v['mean'] if v else None for k,v in rank['gpu'].items()},'cycle',rank['stream_cycle_ms'],'gap',rank['stream_gap_ms'])
        print('coordinator',{k:v['mean'] if v else None for k,v in r['coordinator_ms'].items()})
        print('worker0',{k:v['mean'] if v else None for k,v in r['ranks'][0]['host'].items()})
        print('http',r['http'])
