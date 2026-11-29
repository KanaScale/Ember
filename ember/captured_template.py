"""Lossless captured-record factoring; these bindings still require capture.

Kept separate from graph_template semantic resource binding.
"""
import copy
import json


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def factor(records):
    """Factor equal-shape JSON values without interpreting varying leaves.

    Each varying leaf becomes a slot; even rank 0 supplies its own slot value.
    Equal observed values are empirical constants, not semantic invariants.
    """
    if len(records) < 2:
        raise ValueError('requires at least two ranks')
    slots, bindings = [], [[] for _ in records]

    def visit(values, path):
        first = values[0]
        if any(type(v) is not type(first) for v in values):
            raise ValueError(f'incompatible field types at {path}')
        if isinstance(first, dict):
            if any(set(v) != set(first) for v in values):
                raise ValueError(f'incompatible object fields at {path}')
            return {key: visit([v[key] for v in values], path + [key]) for key in sorted(first)}
        if isinstance(first, list):
            if any(len(v) != len(first) for v in values):
                raise ValueError(f'incompatible array lengths at {path}')
            return [visit([v[i] for v in values], path + [i]) for i in range(len(first))]
        if all(v == first for v in values):
            return first
        slots.append(dict(path=path, value_type=type(first).__name__))
        for target, value in zip(bindings, values):
            target.append(value)
        return None

    skeleton = visit(records, [])
    return dict(skeleton=skeleton, slots=slots), bindings


def bind(template, values):
    if len(values) != len(template['slots']):
        raise ValueError('binding count mismatch')
    record = copy.deepcopy(template['skeleton'])
    for slot, value in zip(template['slots'], values):
        if type(value).__name__ != slot['value_type']:
            raise ValueError('binding type mismatch')
        if not slot['path']:
            record = value
            continue
        target = record
        for key in slot['path'][:-1]:
            target = target[key]
        target[slot['path'][-1]] = value
    return record
