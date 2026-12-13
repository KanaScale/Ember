"""Opt-in coordinator measurements; graph eligibility is not a GPU timing."""
from collections import Counter

from ember.execution.prefill_shapes import graph_key, graph_shapes


class SchedulingProfile:
    def __init__(self, config):
        self.shapes = graph_shapes(config) if config.prefill_graphs and config.mode != 'eager' else ()
        self.iterations = 0
        self.planning_ns = 0
        self.max_planning_ns = 0
        self.decode_rows = 0
        self.prefill_rows = 0
        self.eligible_rows = 0
        self.batches = Counter()

    def record(self, iteration, elapsed_ns):
        self.iterations += 1
        self.planning_ns += elapsed_ns
        self.max_planning_ns = max(self.max_planning_ns, elapsed_ns)
        decode = len(iteration.decode.tasks)
        chunks = iteration.prefills
        self.decode_rows += decode
        if not chunks:
            self.batches[f'decode={decode};prefill=0'] += 1
            return
        rows = sum(len(c.token_ids) for c in chunks)
        self.prefill_rows += rows
        key = graph_key(chunks, self.shapes)
        if key is not None:
            reason = 'graph_eligible'
            self.eligible_rows += rows
        elif any(c.sample for c in chunks):
            reason = 'sampling'
        elif not self.shapes:
            reason = 'graphs_disabled'
        elif (rows, len(chunks)) not in self.shapes:
            reason = 'shape_miss'
        else:
            reason = 'backend_mismatch'
        self.batches[f'decode={decode};prefill={rows}x{len(chunks)};{reason}'] += 1

    def report(self):
        return dict(iterations=self.iterations, planning_seconds=self.planning_ns / 1e9,
                    max_planning_seconds=self.max_planning_ns / 1e9,
                    decode_rows=self.decode_rows, prefill_rows=self.prefill_rows,
                    graph_eligible_prefill_rows=self.eligible_rows,
                    batches=dict(self.batches),
                    timing_scope='coordinator plan_iteration wall time; excludes RPC and GPU execution',
                    graph_scope='shape eligibility only; confirm actual replay counts in rank_final')
