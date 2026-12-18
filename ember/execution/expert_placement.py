"""SAVE-only load balancing. Return logical expert -> rank-major physical slot."""
from pathlib import Path
import json


def plan(counts,width):
    n = len(counts)
    if width<1 or not n or n%width or any(type(x) is not int or x<0 for x in counts):
        raise ValueError('invalid expert histogram or group width')
    limit = n//width
    bins = [[] for _ in range(width)]
    loads = [0]*width
    for expert in sorted(range(n),key=lambda i:-counts[i]):
        rank = min((r for r in range(width) if len(bins[r])<limit),
                   key=lambda r:(loads[r],len(bins[r]),r))
        bins[rank].append(expert)
        loads[rank] += counts[expert]
    original = max(sum(counts[i:i+limit]) for i in range(0,n,limit))
    if max(loads)>=original:
        return tuple(range(n))
    slots = [0]*n
    for rank,group in enumerate(bins):
        for j,i in enumerate(sorted(group)):
            slots[i] = rank*limit+j
    return tuple(slots)


def prepare(path,model,width):
    profile = json.loads(Path(path).read_text())
    if (width<2 or not model.get('ember_experts') or profile['model']!=model or
            len(profile['counts'])!=model['num_hidden_layers'] or
            any(len(c)!=model['num_experts'] for c in profile['counts'])):
        raise ValueError('expert profile does not match the INT8 model or EP group')
    return tuple(plan(counts,width) for counts in profile['counts'])


def validate(slots,model):
    if (not model.get('ember_experts') or len(slots)!=model['num_hidden_layers'] or
            any(sorted(row)!=list(range(model['num_experts'])) for row in slots)):
        raise ValueError('invalid expert placement')
    return tuple(map(tuple,slots))
