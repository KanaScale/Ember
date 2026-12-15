"""Estimate the LOAD binding snapshot from a completed SAVE, before starting LOAD."""
import hashlib
import json
import time

from ember.cache.capacity_plan import physical_kv_budget
from ember.cache.kv_residency import KVResidencyPlan
from ember.distributed.config import ParallelConfig
from experiments.decode_forecast import schedule
from experiments.gemm_probe import select


def account(rank, init, graphs, bytes_per_node):
    snap = rank['budget_snapshot']
    memory = rank['resource_memory']
    groups = memory['execution']['groups']
    declared = sum(g['storage_bytes'] for g in groups
                   if g['memory']=='device' and g['owner']!='kv-cache')
    declared += memory['attention_workspace_planned_bytes']
    if declared + snap['kv_resident_bytes'] != memory['declared_device_bytes']:
        raise ValueError('SAVE device storage and physical KV disagree')

    # Shared pool allocations appear only on growth. Replayed segments change
    # allocator ownership at LOAD and are already in the SAVE device snapshot.
    def segments(record):
        if any(e['type']!='alloc' for e in record['events']):
            raise ValueError('expected append-only Foundry allocation records')
        return sum(e['size'] for e in record['events'])

    startup = segments(init)
    nodes = pool = count = 0
    for graph in graphs:
        count += 1
        pool += segments(graph['allocator_events'])
        nodes += len(graph['nodes'])
    if count!=rank['capture_calls'] or not nodes:
        raise ValueError('incomplete graph archive')
    saved = snap['device_used_bytes']-snap['kv_resident_bytes']
    reserved = memory['torch_reserved_bytes']
    remaining = reserved-startup-pool
    if remaining<0 or bytes_per_node<0:
        raise ValueError('invalid replay accounting or node allowance')
    return dict(rank=rank['rank'],declared_non_kv_bytes=declared,
                reserve_minus_declared_bytes=reserved-declared,
                outside_reserve_bytes=saved-reserved,save_non_kv_bytes=saved,
                init_bytes=startup,pool_bytes=pool,estimated_torch_reserved_bytes=remaining,
                graphs=count,nodes=nodes,restore_delta_bytes=nodes*bytes_per_node,
                predicted_non_kv_bytes=saved+nodes*bytes_per_node)


def predict(archive, budget, *, bytes_per_node):
    raw = (archive/'complete.json').read_bytes()
    ranks = json.loads(raw)['ranks']
    plans = [r['kv_residency'] for r in ranks]
    if not plans or not plans[0] or any(p!=plans[0] for p in plans):
        raise ValueError('expected matching elastic KV geometry')
    reports, snapshots = [], []
    for i,rank in enumerate(ranks):
        folder = archive/f'rank_{i}'
        metadata = json.loads((folder/'ember.json').read_bytes())
        policy = metadata['execution_resources']['contracts']['graph_memory']
        if rank['rank']!=i or policy['allocation']!='shared-capture-pool':
            raise ValueError('expected ordered ranks with shared capture pools')
        init = metadata['restore_init_plan']['memory']['events']
        graphs = (json.loads(f.read_bytes()) for kind in ('decode','prefill')
                  for f in folder.glob(f'graph_*_{kind}_*.json'))
        row = account(rank,init,graphs,bytes_per_node)
        reports.append(row)
        snap = rank['budget_snapshot']
        snapshots.append(dict(snap,device_used_bytes=snap['device_used_bytes']+row['restore_delta_bytes']))
    binding = physical_kv_budget(plans,snapshots,budget)
    slack = min(min(s['total_bytes'],budget)-r['predicted_non_kv_bytes']
                for s,r in zip(snapshots,reports))-binding['kv_budget_bytes']
    return dict(archive_sha256=hashlib.sha256(raw).hexdigest(),bytes_per_node=bytes_per_node,
                ranks=reports,binding=binding,headroom_bytes=slack,geometry=plans[0])


def refine(root, cfg, *, bytes_per_node):
    from pathlib import Path
    started = time.perf_counter()
    probe = root/'probe'
    initial = json.loads((probe/'selection.json').read_bytes())
    old = initial['profile']
    result = predict(Path(cfg['archive']),old['load_budget_bytes'],bytes_per_node=bytes_per_node)
    geo = result['geometry']
    plan = KVResidencyPlan(**{k:geo[k] for k in ('layers','blocks','block_bytes','granularity')})
    config = ParallelConfig(**cfg)
    if len(result['ranks'])!=config.world_size or plan.group_bytes!=old['group_bytes']:
        raise ValueError('probe and SAVE geometry disagree')
    groups = result['binding']['kv_group_limit']
    hist,mixed = schedule(config,plan,groups,old['workload'])
    # The captured extra buckets are already funded in the measured footprint.
    profile = dict(source='save-schema',world_size=config.world_size,max_batch=config.max_batch,
                   kv_groups=groups,histogram=dict(hist),mixed_decode_rows=mixed,
                   replay_steps=sum(hist.values()),workload=old['workload'],
                   available_bytes=result['headroom_bytes']+initial['estimated_extra_bytes'])
    samples = json.loads((probe/'samples.json').read_bytes())
    ranks = [{int(k):v for k,v in r.items()} for r in samples['ranks']]
    revised = select(profile,hist,ranks,cost_mib=initial['cost_mib'],
                     min_share=initial['min_share'],tolerance=initial['tolerance'])
    return dict(result,selection=revised,layout_matches=revised['decode_buckets']==cfg['decode_buckets'],
                seconds=time.perf_counter()-started)
