"""Diagnose mixed attention and prefix eviction on the P0-2 C64 LOAD path (h20)."""
import argparse
import json
from pathlib import Path
import signal
import sys
import time


def mixed_attention_probe(preparation):
    """Test the backend decision only on graph-external mixed calls."""
    def choose(auto):
        def select(qo, *args, **kwargs):
            backend = auto(qo, *args, **kwargs)
            if backend == 'fa3':
                lengths = (qo[1:] - qo[:-1]).tolist()
                if lengths.count(1) > len(lengths) // 2:
                    return 'fa2'
            return backend
        return select

    for attention in preparation.attentions:
        wrapper = attention.wrapper
        assert not wrapper.is_cuda_graph_enabled and wrapper._requested_backend == 'auto'
        wrapper._determine_auto_backend = choose(wrapper._determine_auto_backend)


def operator_timer(stream):
    """Measure the eager prefill backbone on its stream between existing drains."""
    from collections import Counter
    import torch
    from ember.execution.prefill_attention import PagedChunkAttention
    from ember.distributed.collective import Collective

    # Per Qwen3-32B layer: four projections, attention, two reductions.
    pool = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(64 * 7 + 4)]
    for start, end in pool:
        start.record(stream)
        end.record(stream)
    stream.synchronize()
    calls = []
    enabled = False

    def instrument(owner, method, label):
        original = getattr(owner, method)

        def timed(*args, **kwargs):
            if not enabled:
                return original(*args, **kwargs)
            start, end = pool[len(calls)]
            calls.append(label)
            start.record(stream)
            out = original(*args, **kwargs)
            end.record(stream)
            return out

        setattr(owner, method, timed)

    instrument(torch, 'mm', 'gemm')
    instrument(torch.nn.functional, 'linear', 'gemm')
    instrument(PagedChunkAttention, 'run', 'attention')
    instrument(Collective, '_finish_reduce', 'reduce')

    def body(fn, *args, **kwargs):
        nonlocal enabled
        enabled = True
        try:
            return fn(*args, **kwargs)
        finally:
            enabled = False

    def finish(row):
        totals = Counter()
        for label, (start, end) in zip(calls, pool):
            totals[label] += start.elapsed_time(end)
        row['operator_ms'] = dict(totals)
        row['operator_calls'] = dict(Counter(calls))
        calls.clear()

    return body, finish


def filter_groups():
    """Restrict the group search only. Reuse the real pin checks, scoring and eviction."""
    from ember.cache.prefix_cache import PrefixCache

    class LeafCandidates(dict):
        # The only .items() consumer is evict_physical_group. Every nonempty
        # child-closed group contains a global leaf, and each live page needs
        # at least one node. The production score includes the group ID.
        def items(self):
            tracker = self.cache.allocator.residency
            width = tracker.blocks_per_group
            for group in {leaf.block // width for leaf in self.cache.leaves}:
                nodes = self[group]
                if len(nodes) >= tracker.counts[group]:
                    yield group, nodes

    def bind(cache):
        cache.groups = LeafCandidates()
        cache.groups.cache = cache

    PrefixCache.enable_group_reclamation = bind


def trace_plans(policy, steps):
    from ember.scheduling.scheduler import Scheduler

    if policy in ('leaf', 'pack-short-leaf'):
        filter_groups()

    plan = Scheduler.plan_iteration

    def traced(scheduler, **kwargs):
        if policy in ('pack', 'pack-short', 'pack-short-leaf') and scheduler.graph_stats is None:
            # Only the existing prefix expansion. No alternate graph routes.
            scheduler.configure_graph_schedule('pack', ())
        prefix = scheduler.prefix
        free = scheduler.blocks.free_count
        evictions = prefix.evictions
        groups = prefix.reclaimed_groups
        start = time.perf_counter_ns()
        result = plan(scheduler, **kwargs)
        end = time.perf_counter_ns()
        steps.append(dict(start=start, plan_ns=end-start, free=free,
                          left=scheduler.blocks.free_count, dropped=prefix.evictions-evictions,
                          groups=prefix.reclaimed_groups-groups, decode=len(result.decode.tasks),
                          chunks=[len(c.token_ids) for c in result.prefills],
                          samples=sum(c.sample for c in result.prefills)))
        return result

    Scheduler.plan_iteration = traced


def serve(policy):
    from benchmarks.ember_server import main
    trace = Path(sys.argv[sys.argv.index('--config')+1]).with_name('steps.json')
    steps = []
    trace_plans(policy, steps)
    try:
        main()
    finally:
        trace.write_text(json.dumps(steps)+'\n')


def run(args):
    from experiments import external_startup as p

    setup = p.setup

    def setup_probe(a, path, port):
        cmd, env, archive, ext = setup(a, path, port)
        assert p.read(path/'config.json') == p.read(p.BASE/'hot-f/config.json')
        # This historical probe installs its own policies, including its control.
        p.write(path/'config.json', dict(p.read(path/'config.json'), optimize_turnover=False))
        command = p.read(path/'command.json')
        assert command['env'] == p.read(p.BASE/'hot-f/command.json')['env']
        assert command['cpu'] == list(range(90, 180))
        if args.policy in ('device', 'short', 'pack-short', 'pack-short-leaf'):
            flags = dict(EMBER_MIXED_PROFILE=str(path),
                         EMBER_TURNOVER_EVENTS='device' if args.policy == 'device' else 'short')
            env.update(flags)
            command['env'].update(flags)
            ext.append(p.ROOT/'experiments/mixed_profile.py')
        index = cmd.index('benchmarks.ember_server')
        cmd[index:index+1] = ['experiments.tp_turnover', 'serve', args.policy]
        p.write(path/'command.json', dict(command, argv=cmd))
        return cmd, env, archive, [*ext, Path(__file__).resolve()]

    p.setup = setup_probe
    dest = p.BASE.parent / args.directory / args.policy
    p.run(argparse.Namespace(arm='F', name=dest, claim=args.claim, save=False,
                             cold=False, probe=False, check=False))
    summary = p.read(dest/'summary.json')
    assert summary['reference_matches'] == 128 and summary['four_matches'] == 4
    assert summary['request_mib'] <= 32768
    final = p.read(dest/'evidence/final.json')['execution']
    assert final['memory_budget']['kv_group_limit'] == 449
    assert not final['kv_preemptions']
    steps = p.read(dest/'steps.json')
    issued = sum(bool(s['chunks'] or s['decode']) for s in steps)
    assert all(issued == rank['worker_preparation']['commands'] for rank in final['rank_final'])


if __name__ == '__main__':
    if sys.argv[1:2] == ['serve']:
        del sys.argv[1]
        serve(sys.argv.pop(1))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('claim')
        parser.add_argument('directory')
        parser.add_argument('policy', choices=['base', 'pack', 'leaf', 'device', 'short', 'pack-short',
                                                 'pack-short-leaf'])

        def stop(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGALRM, stop)
        signal.alarm(300)
        run(parser.parse_args())
