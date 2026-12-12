"""Read an existing node-level Nsight export; no CUDA use or source mutation."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics as st


def summary(values):
    values = sorted(values)
    return dict(n=len(values), mean=st.mean(values), median=st.median(values),
                p95=values[int(.95 * (len(values) - 1))], max=max(values))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('database', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    db = sqlite3.connect(f'file:{args.database}?mode=ro', uri=True)
    rows = db.execute('SELECT k.start,k.end,k.deviceId,k.correlationId,'
                      'k.graphNodeId,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k '
                      'JOIN StringIds s ON k.shortName=s.id ORDER BY k.start').fetchall()
    groups = collections.defaultdict(list)
    for row in rows:
        if row[4] is not None:
            groups[row[2], row[3]].append(row)
    # The restored batch1 graph has 48 MoE layers and 1348 kernel nodes.
    graphs = {d: sorted([g for (dev, _), g in groups.items()
                         if dev == d and len(g) == 1348], key=lambda g: g[0][0])
              for d in range(4)}
    assert len({len(gs) for gs in graphs.values()}) == 1
    last_eager = max(r[1] for r in rows if r[4] is None and 'GatherGroupedGemm' in r[5])
    valid = [i for i in range(len(graphs[0]))
             if all(graphs[d][i][0][0] > last_eager for d in range(4))][2:-2]
    records, graph_records = [], []
    categories = collections.Counter()
    for i in valid:
        gs = [graphs[d][i] for d in range(4)]
        # Overlapping replay windows and identical node order guard ordinal matching.
        assert max(g[0][0] for g in gs) < min(g[-1][1] for g in gs)
        assert all([r[4] for r in g] == [r[4] for r in gs[0]] for g in gs)
        ars = [[r for r in g if 'multimem_all_reduce' in r[5]] for g in gs]
        assert all(len(a) == 48 for a in ars)
        graph_records.append(dict(iteration=i,
            span_ms=(max(g[-1][1] for g in gs)-min(g[0][0] for g in gs))/1e6,
            host_gap_ms=(min(g[0][0] for g in gs)-max(graphs[d][i-1][-1][1] for d in range(4)))/1e6))
        for layer in range(48):
            rr = [a[layer] for a in ars]
            gemms = [[r for r in g if r[0] < ar[0] and
                       ('GatherGroupedGemm' in r[5] or 'GroupedGemmFinalize' in r[5])][-2:]
                     for g, ar in zip(gs, rr)]
            starts = [r[0] for r in rr]
            compute = [sum(r[1]-r[0] for r in gg)/1000 for gg in gemms]
            records.append(dict(iteration=i, layer=layer,
                arrival_spread_us=(max(starts)-min(starts))/1000,
                after_last_arrival_us=(max(r[1] for r in rr)-max(starts))/1000,
                gemm_start_spread_us=(max(g[0][0] for g in gemms)-min(g[0][0] for g in gemms))/1000,
                gemm_spread_us=max(compute)-min(compute), gemm_us=compute,
                ar_us=[(r[1]-r[0])/1000 for r in rr],
                late_rank=starts.index(max(starts)), slow_gemm_rank=compute.index(max(compute))))
        for g in gs:
            for a, e, _, _, _, n in g:
                categories[n] += e-a
    total = sum(categories.values())
    result = dict(database=str(args.database), database_sha256=hashlib.sha256(args.database.read_bytes()).hexdigest(),
        selection=dict(full_graphs_per_rank=len(graphs[0]), last_eager_end_s=last_eager/1e9,
                       first_iteration=valid[0], last_iteration=valid[-1], count=len(valid)),
        statistics={key: summary([r[key] for r in records]) for key in
                    ['arrival_spread_us', 'after_last_arrival_us', 'gemm_start_spread_us', 'gemm_spread_us']},
        allreduce_us=summary([v for r in records for v in r['ar_us']]),
        arrival_gemm_spread_correlation=st.correlation([r['arrival_spread_us'] for r in records],
                                                       [r['gemm_spread_us'] for r in records]),
        late_rank_matches_slow_gemm_fraction=st.mean(r['late_rank']==r['slow_gemm_rank'] for r in records),
        latest_rank_counts=dict(collections.Counter(r['late_rank'] for r in records)),
        graph_span_ms=summary([r['span_ms'] for r in graph_records]),
        graph_gap_ms=summary([r['host_gap_ms'] for r in graph_records]),
        kernel_share=[dict(name=k,total_ms=v/1e6,percent=100*v/total) for k,v in categories.most_common()],
        worst_layers=sorted(records,key=lambda r:r['arrival_spread_us'],reverse=True)[:8],
        per_layer=records, per_graph=graph_records,
        scope='Profiled pre-relay fused attention-DP replay; GPU sums are not wall-time speedup estimates.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_layer','per_graph','kernel_share','worst_layers')},indent=2))


if __name__ == '__main__':
    main()
