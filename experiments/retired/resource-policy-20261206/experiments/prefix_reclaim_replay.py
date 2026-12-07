"""Replay one recorded Qwen workload on CPU and compare identical cache snapshots."""
import argparse
import copy
import json
from pathlib import Path
import sys
import tarfile
import time
import types

from ember.prefix_cache import PrefixCache
from ember.scheduler import Request
from ember.kv_residency import KVResidencyTracker


def previous_classes(archive):
    classes=[]
    with tarfile.open(archive) as source:
        for name,cls in [('prefix_cache','PrefixCache'),('scheduler','Scheduler')]:
            module=types.ModuleType('ember._previous_'+name)
            module.__package__='ember';sys.modules[module.__name__]=module
            exec(compile(source.extractfile('ember/'+name+'.py').read(),name+'.py','exec'),module.__dict__)
            classes.append(getattr(module,cls))
    return classes


def replay(scheduler, inputs, outputs):
    scheduler._chunk_last=None  # Engine batches use fresh request IDs.
    for i,prompt in enumerate(inputs):scheduler.submit(Request(str(i),tuple(prompt),32))
    prefill=0
    while scheduler.has_work:
        plan=scheduler.plan_iteration(token_budget=192,chunk_size=128)
        assert plan.token_count
        scheduler.complete_copies(plan.copies)
        samples={t.request_id:outputs[int(t.request_id)][len(scheduler.get(t.request_id).generated)]
                 for t in plan.decode.tasks if t.sample}
        scheduler.complete(plan.decode,samples)
        for c in plan.prefills:
            prefill+=len(c.token_ids)
            sample=outputs[int(c.request_id)][len(scheduler.get(c.request_id).generated)] if c.sample else None
            scheduler.complete_chunk(c,sample)
    return prefill


def compare_cache(cache, inputs, old_class, target_groups=32):
    result={}
    for policy in ('previous','lru','current'):
        candidate=copy.deepcopy(cache)
        candidate.__class__=PrefixCache if policy=='current' else old_class
        if policy=='current':
            stack=[candidate.root];sequence=0
            while stack:
                node=stack.pop();node.sequence=sequence;sequence+=1
                stack.extend(reversed(tuple(node.children.values())))
        before=candidate.evictions
        start=time.perf_counter()
        if policy=='lru':
            while candidate.allocator._free.live_groups>target_groups and candidate.evict_one():pass
        else:candidate.reclaim_to_groups(target_groups)
        seconds=time.perf_counter()-start
        hits=[candidate.match(x,record=False)[0] for x in inputs]
        result[policy]={'seconds':seconds,'evicted_nodes':candidate.evictions-before,
            'remaining_nodes':sum(map(len,candidate.groups.values())),
            'remaining_groups':candidate.allocator._free.live_groups,
            'matched_tokens':sum(hits),'hits':hits}
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--previous-archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();sys.setrecursionlimit(10000)
    old_cache,old_scheduler=previous_classes(args.previous_archive)
    result={}
    for mode in ('save','load'):
        d=json.loads((args.reference/'candidate'/f'ember-{mode}'/'summary.json').read_text())
        s=old_scheduler(max_batch=64,max_context=4096,block_size=16,num_blocks=16385)
        s.configure_budget(KVResidencyTracker(32),d['memory_budget']['kv_group_limit'])
        s.prefix.__class__=old_cache
        replay(s,d['input_ids'][:1],d['cold']['tokens'][:1]);s.prefix.clear()
        counts={phase:replay(s,d['input_ids'],d[phase]['tokens']) for phase in ('cold','revisit')}
        assert all(counts[phase]==d[phase]['counters']['prefill_tokens'] for phase in counts),(mode,counts)
        result[mode]=compare_cache(s.prefix,d['input_ids'],old_cache)
        print(mode,json.dumps({k:{a:b for a,b in v.items() if a!='hits'} for k,v in result[mode].items()}),flush=True)
    args.output.write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
