"""Offline effect selection for a short, ordered initialization trace. No CUDA calls."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Step:
    name: str
    needs: tuple = ()   # (fact, value) observed before the step
    writes: tuple = ()  # A value of None kills a previously established fact.
    optional: bool = False
    nbytes: int = 0


def solve(steps):
    """Minimize explicit bytes, then optional operations. Keep observation order."""
    # Identical visible states have identical legal continuations. Keep the cheaper path.
    paths = {frozenset(): (0, ())}
    for op in steps:
        following = paths.copy() if op.optional else {}
        for key, (cost, kept) in paths.items():
            state = dict(key)
            if any(k not in state or state[k] != v for k, v in op.needs):
                continue
            for k, v in op.writes:
                if v is None:
                    state.pop(k, None)
                else:
                    state[k] = v
            new = frozenset(state.items())
            alt = (cost + op.nbytes, kept + ((op.name,) if op.optional else ()))
            if new not in following or score(alt) < score(following[new]):
                following[new] = alt
        if not following:
            raise ValueError(f"unsatisfied consumer {op.name}: {op.needs}")
        paths = following
    cost, kept = min(paths.values(), key=score)
    return dict(kept=list(kept), omitted=[s.name for s in steps if s.optional and s.name not in kept],
                omitted_bytes=sum(s.nbytes for s in steps) - cost)


def score(path):
    return path[0], len(path[1]), path[1]


def segments(views):
    """Split overlapping byte views into disjoint intervals of their actual storage."""
    ends = {}
    for root, start, length in views.values():
        if start < 0 or length <= 0:
            raise ValueError('invalid storage extent')
        ends.setdefault(root, set()).update((start, start + length))
    result = {}
    for name, (root, start, length) in views.items():
        offsets = sorted(n for n in ends[root] if start <= n <= start + length)
        result[name] = tuple(f'{root}[{lo}:{hi}]' for lo, hi in zip(offsets, offsets[1:]))
    return result


def build(meta, *, before=(), between=(), minimal_plan=True, fresh_backend=False):
    """Manual effect declarations for the audited cold LOAD, not a launch schedule.

    before/between are additional possible writes to resources, for counterfactuals.
    Fence and Lamport effects are indivisible. No ordering operation may be removed.
    """
    views = meta['views']
    parts = segments(views)

    def facts(names, value):
        return tuple((atom, value) for name in names for atom in parts[name])

    def clear(stage, name):
        return Step(stage + '.' + name, writes=facts((name,), 'zero'),
                    optional=True, nbytes=views[name][2])

    def reset(stage):
        return [Step(stage + '.drain+peer_barrier'),
                clear(stage, 'tp:buffer'), clear(stage, 'tp:gather'),
                Step(stage + '.lamport+flags+sync', writes=(('protocol', 'ready'),)),
                Step(stage + '.stream_sync+peer_barrier', writes=((stage, 'fenced'),))]

    # Establishing storage and current-process handles is outside the search.
    # For LOAD the constructor clears the packed root, including the gather tail.
    trace = [Step('commit.zero', writes=facts(('kv:padding',), 'zero')),
             Step('rendezvous.zero', writes=facts(('storage:tp:buffer',), 'zero')),
             Step('local.bind', writes=(('peers', 'current'), ('address', 'fixed'))),
             Step('init.replay', writes=(('cursor', meta['cursor']),)),
             Step('before_reset', writes=facts(before, None)),
             clear('pre', 'kv:padding'), *reset('pre')]
    # Retain the original clean-state contract at both observable boundaries.
    data = facts(('tp:buffer', 'tp:gather'), 'zero')
    ready = (('peers', 'current'), ('protocol', 'ready'))
    trace += [Step('graph.bind', (('address', 'fixed'), ('cursor', meta['first_graph']),
                                  ('pre', 'fenced')) + ready + data + facts(('kv:padding',), 'zero')),
              Step('handover_and_prime', writes=facts(between, None)),
              *reset('post'),
              Step('post.boundary', (('post', 'fenced'),) + ready + data)]
    if fresh_backend:
        trace.append(Step('backend.prebound', writes=(('wrapper', 'qualified'),)))
    if minimal_plan:
        trace.append(Step('plan.bind', writes=(('wrapper', 'qualified'),), optional=True))
    if meta['worker_prepare']:
        trace.append(Step('WorkerPreparation', (('wrapper', 'qualified'),)))
    return trace


def timing(rows):
    # Frozen-endpoint sensitivity. The measured first reset includes peer waiting.
    # No individual cost for the post reset or memory writes is available.
    end = max(max(r['handover'], r['data_ready']) for r in rows)
    shifted = max(max(r['handover'] - r['reset'], r['data_ready']) for r in rows)
    return dict(max_reset_ms=round(1000 * max(r['reset'] for r in rows), 3),
                join_shift_ms=round(1000 * (end - shifted), 3),
                graph_minus_data_ms=round(1000 * (max(r['handover'] for r in rows)
                                                 - max(r['data_ready'] for r in rows)), 3))


def evaluate(sample):
    meta = sample['meta']
    outcomes = {}
    for label, options in [
        ('observed_path_model', {}),
        ('gather_dirty_before', dict(before=('tp:gather',))),
        ('buffer_dirty_between', dict(between=('tp:buffer',))),
        ('dirty_all', dict(before=('storage:tp:buffer', 'kv:padding'),
                           between=('storage:tp:buffer',))),
        ('backend_already_bound', dict(fresh_backend=True)),
    ]:
        outcomes[label] = solve(build(meta, **options))
    try:
        solve(build(meta, minimal_plan=False))
    except ValueError as exc:
        outcomes['without_plan'] = str(exc)
    sensitivity = {}
    for name, run in sample['runs'].items():
        rows = run['ranks']
        sensitivity[name] = dict(timing(rows),
            max_prime_ms=round(1000 * max(r['prime'] for r in rows), 3),
            min_local_gap_ms=round(1000 * min(r['handover'] - r['prime_done'] for r in rows), 3),
            max_norm_ms=round(1000 * max(r['post_norm'] for r in rows), 3))
    return dict(plans=outcomes, sensitivity=sensitivity)


if __name__ == '__main__':
    sample = json.loads(Path(__file__).with_name('sample.json').read_text())
    print(json.dumps(evaluate(sample), indent=2))
