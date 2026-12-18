"""Recompute disjoint import spans from the h20 traces. Worker times are never summed."""
from pathlib import Path
import json
import hashlib
import re
from collections import Counter

root=Path('experiments/runs/import-attribution-20261218')


def read(f):
    return json.loads(f.read_bytes())


def intervals(p,t0,lo=-1,hi=float("inf"),thread=None):
    if thread is None: thread=p['main']
    return sorted([(max(lo,(a-t0)*1e-9),min(hi,(b-t0)*1e-9),n)
      for a,b,tid,n in p['events'] if tid==thread and (a-t0)*1e-9<hi and (b-t0)*1e-9>lo],key=lambda e:(e[0],-e[1]))

def rootspans(items):
    end=float("-inf")
    for a,b,n in items:
        if a>=end and b>a:
            yield a,b,n
            end=b

def union(items):
    # Merging two processes can produce crossing spans as well as nested ones.
    end = float('-inf')
    total = 0.
    for a,b,*_ in items:
        total += max(0., b-max(a,end))
        end = max(end,b)
    return total

def groups(items):
    # A parent call's inclusive wall time less immediate children on the same thread.
    stack=[]
    exclusive=Counter()
    for a,b,n in items:
        while stack and stack[-1][0]<=a:stack.pop()
        if stack:
            assert b<=stack[-1][0]+1e-7
            exclusive[stack[-1][1]]-=b-a
        exclusive[n]+=b-a
        stack.append((b,n))
    pkg=Counter()
    for n,t in exclusive.items():
        pkg[n.partition('.')[0]]+=t
    assert abs(union(items)-sum(pkg.values()))<1e-6
    return dict(outer_s=union(items),unique_names=len(exclusive),packages=dict(pkg.most_common(14)),
                self_top=exclusive.most_common(10),top_roots=sorted([(b-a,n) for a,b,n in rootspans(items)],reverse=True)[:10])


def study(name,details=False):
    d=root/name
    t0=read(d/'clock.json')['start']
    m={k:(v-t0)*1e-9 for k,v in read(d/'marks.json').items()}
    reports=[read(f) for f in d.glob('imports-*.json')]
    byrank={v[2]:p for p in reports for v in p['marks'] if v[1]=='receipt'}
    main=max((p for p in reports if not any(v[1] in ('child','receipt') for v in p['marks'])),key=lambda p:len(p['events']))
    if details:print('main',main['pid'],len(main['events']),[x[1:4] for x in main['marks'][:6]],m)
    parent=groups(intervals(main,t0,m['import_begin'],m['imports']))
    if details:print('parent',round(parent['outer_s'],3),[(k,round(v,3)) for k,v in list(parent['packages'].items())[:7]])
    rows=[]
    parent_front=intervals(main,t0,m['import_begin'],m['imports'])
    def names(items):return set(x[2] for x in items)
    for rank,p in sorted(byrank.items()):
        send,= [(ts-t0)*1e-9 for ts,k,*_ in p['marks'] if k=='receipt']
        child=next(((ts-t0)*1e-9 for ts,k,*_ in p['marks'] if k=='child'),None)
        birth=(p['start']-t0)*1e-9
        launch=next(((x[4]-t0)*1e-9 for x in main['marks'] if x[1]=='spawn' and x[2]==p['pid']),None)
        s=dict(rank=rank,receipt=send,child=child,site=birth,launch=launch)
        if name.startswith('original'):
            gate=child
        elif name.startswith('ember'):
            z=read(d/'engine.json')['rank_startup'][rank]['stages']
            marks={k.removesuffix('_monotonic'):v-t0*1e-9 for k,v in z.items() if k.endswith('_monotonic') and type(v)==float}
            s.update(marks)
            gate=marks['device']
        else:
            marks={v['event']:v['at']-t0*1e-9 for v in map(json.loads,(d/f'rank{rank}.jsonl').read_text().splitlines())}
            s.update(marks)
            gate=marks['dispatch']
        pre=intervals(p,t0,birth,gate)
        post=intervals(p,t0,gate,send)
        s.update(gate=gate,pre=groups(pre),post=groups(post))
        s["registry_s"]=sum(b-a for a,b,n in intervals(p,t0) if n=='sglang.srt.models.registry')
        s["model_window_imports"]=union(intervals(p,t0,gate,s.get("bind",send)))
        if details:print(rank,*(round(v,3) if v is not None else None for v in [launch,birth,child,gate,send,union(pre),union(post)]))
        gpu_start=s.get('primary_started',s.get('spawn',0))
        gpu_ready=s.get('primary_ready',s.get('context',0))
        overlap=union(intervals(p,t0,gpu_start,gpu_ready)) if gpu_ready>0 else 0
        host_intersection=union(pre)+union(parent_front)-union(sorted(pre+parent_front))
        all_names=names(pre+post)
        # Inclusive chains are examples of first-use dependencies, not additive costs.
        calls=intervals(p,t0,birth,send)
        s['chains']={}
        for a,b,k in calls:
            if k in ('torchvision','flashinfer.gemm','flashinfer.fused_moe','sglang.srt.lora.lora_overlap_loader') and k not in s['chains']:
                s['chains'][k]=dict(start=a,elapsed=b-a,
                    parents=[n for x,y,n in calls if x<a and b<y])
        s.update(cuda_overlap=overlap,main_overlap=host_intersection,
                 pre_both_union=union(pre)+union(parent_front)-host_intersection,
                 touched=len(all_names),registry_names=sum(n.startswith('sglang.srt.models.') for n in all_names),
                 active={k:k in all_names for k in ['flashinfer.fused_moe','flashinfer.gemm',
                 'sglang.srt.layers.quantization','sglang.srt.managers.scheduler','sglang.srt.models.qwen3',
                 'torch','transformers','torchvision','sglang.srt.lora.lora_manager','sglang.srt.entrypoints.openai.protocol']})
        rows.append(s)
    assert len(rows)==4
    last=max(rows,key=lambda r:r['gate'])
    spans=[]
    for a,b,_ in rootspans(intervals(byrank[last['rank']], t0, 0, last['receipt'])):
        if spans and a-spans[-1][1]<.001:
            spans[-1][1]=b
        else:
            spans.append([a,b])
    last['plot_spans']=spans
    result=read(d/'summary.json')
    assert not result['mismatches'] and not result['text_misses']
    assert read(d/'before.json')==read(d/'after.json')
    assert read(d/'cleanup.json')=={'remaining':[],'errors':[]}
    assert read(d/'cache.json')['all_resident']
    lease=read(root/(name+'.release.json'))['lease']
    assert lease['state']=='released' and not lease['active_gpu_ids']
    assert abs(m['ready']-result['ready'])<.00001
    info=read(d/'before.json')
    keys=('ready','first','done','steady_tps','request_mib','inflight','steady_tokens','steps')
    stats={k:result[k] for k in keys}
    stats.update(gate=last['gate'],last_rank=last['rank'],tail=m['ready']-last['gate'],
                 host_overlap=last['main_overlap'],pre_both=last['pre_both_union'],
                 engine_import=m['imports']-m['import_begin'],post_import=last['post']['outer_s'])
    for k in ('launch','context','imports','bind','graphs','restored','device','primary_ready','receipt'):
        vals=[r[k] for r in rows if r.get(k) is not None]
        if vals:stats[k]=max(vals)
    log=(d/'server.log').read_text(errors='replace')
    stats["dist_s"]=dict(re.findall(r'TP(\d).*?Init parallel ends. elapsed=([\d.]+)',log))
    if name!='ember':
        assert sorted(re.findall(r'TP(\d) PID\d+\].*?\[Foundry\] Loaded (\d+) SGLang graphs',log)) == [(str(i),'7') for i in range(4)]
    else:
        eng=read(d/'engine.json')
        assert eng['kv_preemptions']==0 and all(not x['cuda_capture_calls'] for x in eng['rank_final'])
    if 'context' in stats:
        stats['gate_minus_context']=stats['gate']-stats['context']
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(main=m,parent=parent,ranks=rows,summary=stats,lease=lease,
                commit=info['commit'],sources=sha(d/'before.json'),patch=sha(d/'changes.patch'),
                archive=hashlib.sha256(json.dumps(info['archive'],sort_keys=True).encode()).hexdigest(),
                hashes={p.name:sha(p) for p in d.glob('*.json*') if p.name not in ('allocation.json','before.json','after.json')})



def chart(result):
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="532" viewBox="0 0 1080 532">',
         '<rect width="1080" height="532" rx="12" fill="#f6f9fb"/>',
         '<g font-family="Inter, Microsoft YaHei, Noto Sans CJK SC, sans-serif" font-size="15" fill="#16334c">']
    def text(x,y,s,extra=''):
        out.append(f'<text x="{x}" y="{y}" {extra}>{s}</text>')
    text(32,44,'主进程和 Worker 的导入何时重叠？','font-size="25" font-weight="bold"')
    text(32,77,'Qwen3-32B BF16　·　H20 TP4　·　新进程 LOAD　·　横轴为进程启动后的秒数')
    colors=['#335c94','#c06318','#087e75']
    for x,c,label in zip([32,252,589],colors,['主进程 Engine 导入','Worker 主线程导入（见文中选取口径）','引擎 Ready']):
        out.append(f'<rect x="{x}" y="102" width="15" height="12" rx="2" fill="{c}"/>')
        text(x+23,114,label)
    def pos(t):
        return 204+24*t
    for sec in range(0,34,5):
        x=pos(sec)
        out.append(f'<path d="M{x} 150v327" stroke="#dae2ea"/>')
        text(x-5,144,sec)
    for i,(name,label) in enumerate([('original','SGLang + Foundry'),('parallel','并行拉起'),('device','完整移植'),('p0','移植 + P0'),('p2','移植 + P0 + P2'),('ember','Ember')]):
        g=result[name]
        y=178+i*54
        text(32,y+4,label,'font-weight="bold"')
        m=g['main']
        w=g['ranks'][g['summary']['last_rank']]
        def bar(lo,hi,y,c):
            out.append(f'<rect x="{pos(lo):.2f}" y="{y}" width="{max(.65,(hi-lo)*24):.2f}" height="12" fill="{c}"/>')
        bar(m['import_begin'],m['imports'],y-14,colors[0])
        spans=w['plot_spans']
        for a,b in spans:
            bar(a,b,y+1,colors[1])
        x=pos(m['ready'])
        out.append(f'<path d="M{pos(0)} {y+17} H{x}" stroke="#9bb9b5"/><path d="M{x} {y-16} v33" stroke="{colors[2]}" stroke-width="3"/>')
        text(x+9,y+5,format(m['ready'],'.3f')+' s','font-weight="bold"')
    text(32,510,'每组只画一个 Worker。橙色合并小于 1 ms 的间隔，包含模块初始化与等待。两行时间不能直接相加。')
    out.append('</g></svg>')
    Path('docs/figures/2026-12-18-import-attribution.svg').write_text('\n'.join(out)+'\n',encoding='utf8')


def main():
    stages=['original','parallel','device','p0','p2','ember']
    result={stage:study(stage) for stage in stages}
    assert len({x['hashes']['prompts.json'] for x in result.values()})==1
    assert len({result[x]['archive'] for x in stages[:-1]})==1
    for stage,v in result.items():
        print(stage,' '.join(f'{x}={y:.4f}' for x,y in v['summary'].items() if type(y)==float))
    # Keep the historical five-way comparison separate from the instrumented trials.
    for key,folder in [('C','cross-engine-20261218/C-run'),
                       ('E','service-20261217/native-p19aextcross-bench')]:
        d=root.parent/folder
        assert read(d/'before.json')==read(d/'after.json')
        start=read(d/'clock.json')['start']
        result['previous_'+key]={k:(v-start)/1e9 for k,v in read(d/'marks.json').items()}
    chart(result)
    out=Path('experiments/results')/root.name
    out.mkdir(exist_ok=True,parents=True)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
