"""CPU page trace with recorded prompt and output tokens, never a GPU benchmark."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from ember.cache.kv_cache import CacheGeometry
from ember.cache.kv_residency import KVResidencyTracker
from ember.cache.window_plan import WindowPlan,WindowTracker
from ember.cache.window_schedule import WindowScheduler
from ember.scheduling.scheduler import Scheduler,Request
from ember.execution.policy import SchedulePlan


def replay(config,policy,geometry,group_limit,plan,rows,reclaim):
    cls = WindowScheduler if reclaim else Scheduler
    s = cls(max_batch=config['max_batch'],max_context=config['max_context'],
            block_size=geometry.block_size,num_blocks=geometry.blocks,paged_context=True)
    tracker = WindowTracker(s,plan.description()) if reclaim else KVResidencyTracker(plan.pages)
    s.configure_budget(tracker,group_limit)
    s.configure_graph_schedule(policy.graph_policy,())
    s.prefix.leaf_candidates = policy.kv_leaf_candidates
    opts = policy.iteration_options(s.max_batch)
    # Offline arrivals have no real deadline. Use the same static streaming
    # cap on both sides and refill an available slot at the next iteration.
    s.configure_prefill_deadline(0,policy.streaming_step_ms)
    peak = steps = chunks = completed = decode = checked = 0
    digest = sha256()
    mapped,cold = {0},set()
    peak_by_group = [0]*len(plan.spans)
    def boundary():
        nonlocal peak
        delta = tracker.take()
        if not delta:
            return
        for group in delta['release']:
            mapped.remove(group)
            cold.difference_update([(i,group) for i in range(len(plan.spans))])
        mapped.update(delta['commit'])
        # Count temporary overlap before expired slabs are retired.
        def observe():
            nonlocal peak
            assert mapped==tracker.mapped and 0 in mapped and len(mapped)<=group_limit
            physical = []
            for i,(_,size) in enumerate(plan.ranges(0)):
                count = sum(b==i for b,_ in cold)
                n = (len(mapped)-count+int(count>0))*size
                peak_by_group[i] = max(peak_by_group[i],n)
                physical.append(n)
            peak = max(peak,sum(physical))
        observe()
        for key in delta.get('restore_windows',()):
            cold.remove(key)
        cold.update(delta.get('retire_windows',()))
        assert not reclaim or cold==tracker.cold
        observe()

    def check(blocks,start,end):
        nonlocal checked
        stop = (end+geometry.block_size-1)//geometry.block_size
        assert len(blocks)>=stop
        for i,w in enumerate(plan.spans):
            begin = max(0,start-w)//geometry.block_size if w else 0
            needed = blocks[begin:stop]
            if w and reclaim:
                assert tracker.invalid[i].isdisjoint(needed)
            assert all(p//plan.pages in mapped and (i,p//plan.pages) not in cold for p in needed)
            checked += len(needed)

    for begin,end in ((0,1),(1,5),(5,len(rows))):
        idx=begin
        while idx<end or s.has_work:
            while idx<end and len(s._all)<s.max_batch:
                tokens,output=rows[idx]
                s.submit(Request(idx,tokens,len(output)))
                idx+=1
            step=s.plan_iteration(**opts)
            assert step.prefills or step.decode.tasks
            boundary()
            for copy in step.copies:
                check((copy.source,),0,copy.tokens)
                check((copy.destination,),0,copy.tokens)
            s.complete_copies(step.copies)
            samples={}
            for task in step.decode.tasks:
                r=s.get(task.request_id)
                check(r.blocks,r.processed,r.processed+1)
                samples[r.request_id]=rows[r.request_id][1][len(r.generated)]
                digest.update(f'd{r.request_id}:{r.processed},'.encode())
            done=s.complete(step.decode,samples)
            for c in step.prefills:
                r=s.get(c.request_id)
                check(r.blocks,c.start,c.start+len(c.token_ids))
                digest.update(f'p{r.request_id}:{c.start}+{len(c.token_ids)},'.encode())
                token=rows[c.request_id][1][0] if c.sample else None
                done.extend(s.complete_chunk(c,token))
            completed+=len(done)
            decode+=len(step.decode.tasks)
            chunks+=len(step.prefills)
            steps+=1
            boundary()
    assert completed==len(rows) and s.preemptions==0
    stats=dict(requests=completed,iterations=steps,chunks=chunks,decode=decode,preemptions=s.preemptions,
               prefix_hit_tokens=s.prefix.hit_tokens,page_checks=checked,trace=digest.hexdigest(),peak_mapping_mib=peak/2**20,
               group_peaks_mib=[n/2**20 for n in peak_by_group],peak_is_simulated=True,
               retired=getattr(tracker,'retired',0),restored=getattr(tracker,'reactivated',0))
    s.prefix.clear()
    boundary()
    assert mapped=={0} and not cold and not tracker.counts.get(0)
    return stats


def main(folder):
    from tokenizers import Tokenizer
    def read(name):
        return json.loads((folder/(name+'.json')).read_text())
    config,engine=read('config'),read('engine')
    src=engine['rank_startup'][0]['kv_residency']
    g=CacheGeometry(**engine['rank_startup'][0]['compatibility']['kv_geometry'])
    plan=WindowPlan.build(g,tuple([0,1024]*(g.layers//2)),1,src['granularity'])
    assert plan.block_bytes==src['block_bytes'] and plan.pages==src['blocks_per_group']
    policy=SchedulePlan(**engine['scheduling_policy'])
    tok=Tokenizer.from_file(str(Path(config['model'])/'tokenizer.json'))
    rows=[(tuple(tok.encode(p,add_special_tokens=True).ids),r['token_ids'])
          for p,r in zip(read('prompts'),read('events'),strict=True)]
    assert len(rows)==133 and all(len(k)==2048 and len(v)==1024 for k,v in rows[5:])
    limit=engine['memory_budget']['kv_group_limit']
    a,b=[replay(config,policy,g,limit,plan,rows,on) for on in (False,True)]
    assert a['trace']==b['trace'] and b['retired']>0,(a,b)
    print(json.dumps(dict(source=folder.name,plan=plan.description(),baseline=a,reclaim=b),indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
