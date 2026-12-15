"""Decompose annotated Qwen3-32B TP4 LOAD replays in an Nsight Systems export."""
from collections import Counter, defaultdict
from itertools import groupby
from math import ceil
import json
from pathlib import Path
import sqlite3
from statistics import mean, median

from experiments.decode_curve import TRACE_LENGTHS, TRACE_PAIRS
from experiments.decode_curve_report import digest, evidence, read


# One dense layer from tp_fastpath.ResidualBackbone and dense_tp.PackedAttention/MLP.
# The two split-K reductions are charged to their respective GEMMs.
LAYER = (
    ('qkv','nvjet_'), ('qkv','splitKreduce'), ('prepare','_prepare'),
    ('attention','BatchPrefillWithPagedKVCacheKernel'), ('merge','PersistentVariableLengthMerge'),
    ('out','nvjet_'), ('reduce','twoshotAllreduce'), ('norm','rmsNormLamport'),
    ('gate_up','nvjet_'), ('activation','act_and_mul'), ('down','nvjet_'),
    ('down','splitKreduce'), ('reduce','twoshotAllreduce'), ('norm','rmsNormLamport'))


def breakdown(nodes, shapes):
    assert len(nodes)==9+64*len(LAYER)+4
    assert nodes[8][2].startswith('kernel_cutlass_kernel_flashinfernorm')
    assert nodes[-4][2].startswith('nvjet_') and nodes[-1][2]=='_select_candidates'
    totals=Counter()
    last=0
    for i,(start,end,name,*launch) in enumerate(nodes):
        assert end>start
        # CUPTI node intervals can overlap slightly even on one stream.
        # Keep raw kernel durations and subtract overlap to recover their union.
        totals['overlap']-=max(0,min(last,end)-start)/1e6
        last=max(last,end)
        if i<9 or i>=len(nodes)-4:
            key='edge'
        else:
            key,prefix=LAYER[(i-9)%len(LAYER)]
            assert name.startswith(prefix),(i,name,prefix)
        totals[key]+=(end-start)/1e6
        if 9<=i<9+len(LAYER):
            shapes[key].add((name,*launch))
    return totals


def intervals(db):
    windows=defaultdict(list)
    for name,pid,start,end in db.execute(
            "SELECT text,globalTid>>24,start,end FROM NVTX_EVENTS WHERE text LIKE 'curve/%' ORDER BY start"):
        rank,length,live,bucket=map(int,name.split('/')[1:])
        windows[rank].append((start,end,pid,(length,live,bucket)))
    assert set(windows)==set(range(4))
    steps={}
    signatures=defaultdict(lambda:defaultdict(set))
    for rank,ranges in windows.items():
        assert [x[-1] for x in ranges]==[(n,l,b) for n in TRACE_LENGTHS for l,b in TRACE_PAIRS]
        records=db.execute('''SELECT k.start,k.end,s.value,k.gridX,k.gridY,k.gridZ,
                      k.blockX,k.blockY,k.blockZ,k.globalPid>>24,k.correlationId
                      FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                      WHERE k.deviceId=? AND k.graphNodeId!=0 ORDER BY k.start''',(rank,))
        groups=iter(groupby(records,key=lambda r:r[-1]))
        for start,end,pid,key in ranges:
            # Each fill launches two unmarked warmups before the measured range.
            for _ in range(2):
                _,group=next(groups)
                warm=list(group)
                assert len(warm)==909 and warm[-1][1]<=start
            samples=[]
            for _ in range(8):
                _,group=next(groups)
                rows=list(group)
                assert start<=rows[0][0] and rows[-1][1]<=end and all(r[-2]==pid for r in rows)
                samples.append(breakdown([r[:-2] for r in rows],signatures[key[-1]]))
            steps[rank,key]=samples
        assert next(groups,None) is None
    return steps,{b:{k:sorted(v) for k,v in s.items()} for b,s in signatures.items()}


def analyze(root):
    root=root.absolute()
    path=root/'trace'
    prev=root.parent/'decode-context-20261214'/'contexts'
    result=evidence(root,('trace',))
    assert read(path/'config.json')==read(prev/'config.json')
    assert read(path/'archive.json')==read(prev/'archive.json')
    assert read(path/'command.json')['env']==read(prev/'command.json')['env']
    assert result['optimizations']==read(prev/'summary.json')['rank_startup'][0]['stages']['optimizations']
    meta=read(path/'before.json')
    previous=read(prev/'before.json')
    assert meta['commit']==previous['commit']
    for name,value in previous['sha256'].items():
        if Path(name) not in (prev/'command.json',prev/'config.json',Path(__file__).with_name('decode_curve.py')):
            assert meta['sha256'][name]==value,name
    result['scheduler_sha256']=next(v for k,v in meta['sha256'].items() if k.endswith('/scheduler.cuh'))
    result['report_sha256']=digest(path/'nodes.nsys-rep')
    db=sqlite3.connect(f'file:{path}/nodes.sqlite?mode=ro',uri=True)
    steps,result['kernels']=intervals(db)
    db.close()
    result['cases']=cases=[]
    for length in TRACE_LENGTHS:
        source=path/f'events-{length}.json'
        e,old=read(source),read(prev/source.name)
        result['trace']['files'][source.name]=digest(source)
        assert e['tokens']==old['tokens'] and e['expected']==old['expected']
        ranks=sorted(e['ranks'],key=lambda r:r['rank'])
        assert [r['rank'] for r in ranks]==list(range(4))
        assert all((r['sm'],r['kv_heads'],r['expected'])==(78,2,e['expected']) for r in ranks)
        for i,(live,bucket) in enumerate(TRACE_PAIRS):
            key=length,live,bucket
            parts=[r['samples'][i] for r in ranks]
            plan=parts[0]['plan']
            # One query tile per row. Padding has one page, real rows have equal lengths.
            budget=2*ranks[0]['sm']//ranks[0]['kv_heads']
            split_limit=(budget-(bucket-live))//live
            pages=length//16
            chunk=max(8,ceil(pages/split_limit))
            assert plan['layout'][0]==budget and plan['chunk_tokens']==16*chunk
            assert plan['splits']==[ceil(pages/chunk)]*live+[1]*(bucket-live)
            for p in parts:
                assert (p['live'],p['bucket'])==(live,bucket) and p['plan']==plan
                assert p['output']==[e['expected']]*live and len(p['ms'])==8
            # Same two middle steps as the median of the max-rank GPU events.
            times=[max(x) for x in zip(*(p['ms'] for p in parts))]
            middle=sorted(range(8),key=times.__getitem__)[3:5]
            layers=[steps[r,key][j] for j in middle for r in range(4)]
            ms={k:mean(x[k] for x in layers) for k in layers[0]}
            ms['residual']=median(times)-sum(ms.values())
            ms['total']=median(times)
            if live==bucket:
                ref=next(j for j,x in enumerate(old['ranks'][0]['samples'])
                         if x['live']==x['bucket']==bucket)
                ms['untraced']=median(map(max,zip(*(r['samples'][ref]['ms'] for r in old['ranks']))))
            cases.append(dict(length=length,live=live,bucket=bucket,plan=plan,ms=ms))
    result['deltas']=[]
    for length in TRACE_LENGTHS:
        t={(x['live'],x['bucket']):x['ms'] for x in cases if x['length']==length}
        for live,lo,hi in [(39,39,40),(40,40,41),(48,48,49),(36,39,40)]:
            for right in ([live,hi] if live==lo else [live]):
                a,b=t[live,lo],t[right,hi]
                delta={k:b[k]-a[k] for k in a if k in b}
                result['deltas'].append(dict(length=length,before=[live,lo],after=[right,hi],ms=delta))
    dest=Path('experiments/results')/root.name
    dest.mkdir(exist_ok=True)
    (dest/'analysis.json').write_text(json.dumps(result,indent=2))
    return cases


if __name__=='__main__':
    for row in analyze(Path('experiments/runs/decode-nodes-20261214')):
        print(row['length'],row['live'],row['bucket'],round(row['ms']['total'],4))
