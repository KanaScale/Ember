"""Summarize complete graph replays and kernel time in one EP16 Nsight trace."""
from collections import Counter, defaultdict
import json
import sqlite3
import statistics as st
import sys

db = sqlite3.connect(sys.argv[1])
rows = db.execute('''SELECT k.start,k.end,k.deviceId,k.correlationId,k.graphNodeId,s.value
                     FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
                     ORDER BY k.start''').fetchall()
groups = defaultdict(list)
for row in rows:
    if row[4] is not None:
        groups[row[2], row[3]].append(row)
summary = {}
for device in range(4):
    kinds = defaultdict(list)
    for (gpu, _), events in groups.items():
        if gpu == device and len(events) > 100:
            kinds[len(events)].append(events)
    summary[str(device)] = {}
    for nodes, graphs in sorted(kinds.items(), key=lambda item: len(item[1]), reverse=True):
        if len(graphs) < 10:
            continue
        graphs.sort(key=lambda events: events[0][0])
        spans = [(events[-1][1] - events[0][0]) / 1e6 for events in graphs]
        gaps = [(b[0][0] - a[-1][1]) / 1e6 for a, b in zip(graphs, graphs[1:])]
        kernel = defaultdict(list)
        for events in graphs:
            for start, end, _, _, _, name in events:
                kernel[name].append((end - start) / 1000)
        top = sorted(kernel.items(), key=lambda item: sum(item[1]), reverse=True)[:18]
        summary[str(device)][str(nodes)] = {
            'replays': len(graphs), 'mean_span_ms': st.mean(spans),
            'mean_gap_ms': st.mean(gaps) if gaps else None,
            'top_kernels': [{'name': name, 'calls': len(times),
                             'mean_us': st.mean(times), 'total_ms': sum(times) / 1000}
                            for name, times in top],
        }
print(json.dumps(summary, indent=2))
if len(sys.argv) > 2:
    with open(sys.argv[2], 'w') as file:
        json.dump(summary, file, indent=2)
