"""Account for mixed-forward time without adding overlapping CPU and device intervals."""
from collections import defaultdict
import json
from pathlib import Path
import sys

def read(path):
    return json.loads(path.read_text())

def group(r):
    if r['kind']=='decode':
        return 'decode'
    if r['kind']=='prompt':
        return 'prompt'
    return 'mixed-'+r['backend']

def add(rows,k):
    return sum(x.get(k,0) for x in rows)

def partition(rows,key):
    groups=defaultdict(list)
    for r in rows:groups[key(r)].append(r)
    return groups

def lane(rows):
    segments={}
    for key,rs in partition(rows,group).items():
        a={k:add(rs,k) for k in ('rows','samples','decode','total','gap','dispatch','front','body','tail','upload')}
        if key!='decode':
            assert abs(a['total']-sum(a[k] for k in ('dispatch','front','body','tail')))<.05
        segments[key]=dict(a,steps=len(rs),replays=sum(bool(x.get('cap')) for x in rs),
                   extra=sum(x['cap']-x['rows'] for x in rs if x.get('cap')),
                   waits=sum(x['wait_us']>100 for x in rs),
                   prep=add(rs,'prep_us')/1000,bind=add(rs,'bind_us')/1000,
                   body_issue=add(rs,'body_issue_us')/1000,issue=add(rs,'issue_us')/1000)
    return segments

def arm(folder):
    ranks=[read(folder/f'rank-{n}.json') for n in range(4)]
    def shape(r):
        return tuple(r.get(k) for k in ('kind','backend','rows','requests','samples','cap','context'))
    assert all(list(map(shape,rs))==list(map(shape,ranks[0])) for rs in ranks[1:])
    result=read(folder/'result.json')
    elapsed=result['seconds']*1000
    timings=[add(rows,'total')+add(rows,'gap') for rows in ranks]
    segments=lane(ranks[0])
    ms=sum(x['total'] for x in segments.values())
    assert abs(elapsed-timings[0])<1000
    return dict(ms=elapsed,tps=result['tps'],all_ranks=timings,segments=segments,gaps=timings[0]-ms,
                residual=elapsed-timings[0],mixed=sum(v['total'] for k,v in segments.items() if k.startswith('mixed')),
                mismatch=result['historical_mismatches'])

def shadow(rs):
    graph=add(rs,'body')
    eager=add(rs,'alternative')
    return dict(count=len(rs),eager=eager,graph=graph,saved=eager-graph,mean=(eager-graph)/len(rs),
                extra=sum(x['cap']-x['rows'] for x in rs),slower=sum(x['body']>x['alternative'] for x in rs),
                diffs=add(rs,'mismatches'))

def bins(r):
    if r['backend']=='fa3':return 'fa3'
    return 'small' if r['rows']<=192 else 'medium'

def paired(folder):
    ranks=[[x for x in read(folder/f'rank-{n}.json') if 'alternative' in x] for n in range(4)]
    rs=ranks[0]
    def summary(key):
        return {str(k):shadow(v) for k,v in sorted(partition(rs,key).items())}
    return dict(ranks=[shadow(a) for a in ranks],by_range=summary(bins),
                by_order=summary(lambda x:x['graph_first']),by_cap=summary(lambda x:x['cap']),
                by_pad=summary(lambda x:(bins(x),'exact' if x['cap']==x['rows'] else 'padded')))

def transfer(folder, target):
    # Reweight by real graph capacities. The old trace has counts and total
    # padding but no per-command times. Interpolate missing caps only within FA2.
    paired_rows=[r for r in read(folder/'rank-0.json') if 'alternative' in r]
    costs=partition(paired_rows,lambda x:x['cap'])
    q=read(target/'shapes.json')['prefill_graphs']['buckets']
    out={}
    for key,(count,pad,_) in q.items():
        cap=int(key.split(':')[0])
        if not count:continue
        src=cap if cap in costs else min((x for x in costs if x<2048),key=lambda n:abs(n-cap))
        m=shadow(costs[src])
        out[key]=dict(count=count,extra=pad,source=src,source_n=m['count'],
                      saving=m['mean']*count,source_pad=m['extra']/m['count'])
    return dict(saving=sum(x['saving'] for x in out.values()),
                extrapolated=sum(x['count'] for k,x in out.items() if int(k.split(':')[0])!=x['source']),
                buckets=out)

def controlled(folder):
    trace=[r for r in read(folder/'rank-0.json') if r['kind']=='mixed']
    r=read(folder/'result.json')
    assert len(trace)==len(r['steps'])==26
    for t,s in zip(trace,r['steps']):
        assert (t['rows'],t['requests'],t['samples'])==(s['rows'],s['batch'],s['sample'])
        t['rpc']=s['ms']
        t['outside']=s['ms']-t['total']
    return {k:dict(count=len(rows),**{j:add(rows,j) for j in
               ('body','body_issue_us','total','rpc','outside','front','tail','dispatch','samples')})
            for k,rows in {**partition(trace,bins),'all':trace}.items()}


def match(root):
    """Same shape only, not identical contexts. Weight by the observed candidate mix."""
    def key(r):
        return (r['backend'],r['rows'],r['requests'])
    first=partition([x for x in read(root/'base'/'rank-0.json') if x['kind']=='mixed'],key)
    selected=[x for x in read(root/'candidate'/'rank-0.json')
              if x.get('cap') and not x['exact'] and key(x) in first]
    result={}
    for tag,rows in partition(selected,bins).items():
        result[tag]=dict(count=len(rows),shapes=len(set(map(key,rows))))
        for k in ('body','total','body_issue_us','prep_us','gap','tail'):
            result[tag][k]=sum(add(first[key(x)],k)/len(first[key(x)])-x[k] for x in rows)
    return result


def comparison(root):
    original=root.parent/'mixed-buckets-c64-20261212-v5'
    previous=read(original/'comparison.json')
    a,b=previous['base'],previous['candidate']
    result=dict(original_saved_ms=(a['seconds']-b['seconds'])*1000,
                original_gain=b['tps']/a['tps']-1,matched=match(root))
    for k in ('control-first','control-buckets'):
        if k=='control-first':
            assert read(root/k/'result.json')['tokens']==read(root/'control-buckets/result.json')['tokens']
        result[k]=controlled(root/k)
    pairs=[]
    for n in range(4):
        trace=read(root/'pair'/f'rank-{n}.json')
        pairs.append([(i,x['rows'],x['requests'],x['decode'],x['cap']) for i,x in enumerate(trace)
                      if x.get('mismatches')])
    assert all(t==pairs[0] for t in pairs[1:])
    result['hidden_difference_steps']=[list(x) for x in pairs[0]]
    rows=[x for x in read(root/'pair'/'rank-0.json') if 'alternative' in x]
    result['matching_hidden_only']=shadow([x for x in rows if not x['mismatches']])
    return result


def analyze(root):
    orig=root.parent/'mixed-buckets-c64-20261212-v5'
    a,b=[arm(root/k) for k in ('base','candidate')]
    diff={k:v['total']-b['segments'][k]['total'] for k,v in a['segments'].items()}
    diff.update(gaps=a['gaps']-b['gaps'],residual=a['residual']-b['residual'])
    assert abs(sum(diff.values())-(a['ms']-b['ms']))<.01
    result=dict(base=a,candidate=b,saved_ms=diff)
    if (root/'pair'/'result.json').is_file():
        result.update(pair=paired(root/'pair'),estimated_profile=transfer(root/'pair',root/'candidate'),
                      estimated_original=transfer(root/'pair',orig/'candidate'))
    if (root/'control-buckets'/'result.json').is_file():
        result['diagnostics']=comparison(root)
    return result

if __name__=='__main__':
    data=analyze(Path(sys.argv[1]))
    print(json.dumps(data,indent=2))
