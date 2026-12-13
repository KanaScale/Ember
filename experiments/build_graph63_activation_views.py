"""Validate live graph-63 norm/attention activation views against shared VMM.

Only representative observations define offsets. Target ranks must separately
materialize the common layout and validate their current owners before using
these offsets; no absolute address from this file is a binding value.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct

from ember.research.graph63_activation_layout import (
    FINAL_OFFSET, LAYOUT_SHA256, REGION_BASE, START_OFFSET,
)


WIDTH = {'torch.bfloat16': 2, 'torch.float32': 4,
         'torch.int32': 4, 'torch.int64': 8}


def _pointer(slot):
    value = bytes.fromhex(slot['value_hex'])
    if len(value) != slot['size'] or len(value) < 8:
        raise ValueError('bad live kernel parameter bytes')
    return int.from_bytes(value[:8], 'little')


def _mapped(offset, span, ranges):
    cursor = offset
    for start, size in ranges:
        if start > cursor:
            break
        cursor = max(cursor, start + size)
        if cursor >= offset + span:
            return True
    return False


def _view(meta, ranges):
    if (not isinstance(meta, dict) or set(meta) !=
            {'shape', 'stride', 'dtype', 'device', 'address_observation_only'} or
            meta['dtype'] not in WIDTH or meta['device'] != 'cuda:0'):
        raise ValueError('unsupported live activation observation')
    shape, stride = meta['shape'], meta['stride']
    if (not isinstance(shape, list) or not isinstance(stride, list) or
            not 1 <= len(shape) <= 4 or len(shape) != len(stride) or
            any(type(x) is not int or x <= 0 for x in shape + stride)):
        raise ValueError('invalid live activation shape/stride')
    width = WIDTH[meta['dtype']]
    span = width * (1 + sum((n - 1) * s for n, s in zip(shape, stride)))
    address = meta['address_observation_only']
    offset = address - REGION_BASE
    if (type(address) is not int or not START_OFFSET <= offset or
            offset + span > FINAL_OFFSET or offset % width or
            not _mapped(offset, span, ranges)):
        raise ValueError('live activation is outside the shared mapped tail')
    return {'offset': offset, 'span_bytes': span, 'shape': shape,
            'stride': stride, 'dtype': meta['dtype'].removeprefix('torch.')}


def build(graph, trace, recipes, weights, layout):
    if (trace['graph_nodes'] != len(graph['nodes']) or len(graph['nodes']) != 1095 or
            recipes['status'] != 'representative_semantic_recipes' or
            len(recipes['calls']) != 390):
        raise ValueError('not the validated live graph-63 recipe set')
    if (layout['start_offset'] != START_OFFSET or
            layout['final_alloc_offset'] != FINAL_OFFSET or
            layout['capture_loop_version'] != 2):
        raise ValueError('shared activation layout changed')
    ranges = [tuple(pair) for pair in layout['live_ranges']]
    by_call = defaultdict(dict)
    for recipe in recipes['calls']:
        if recipe['family'] in ('rmsnorm', 'fused_rmsnorm', 'attention', 'merge'):
            by_call[recipe['call_id']][recipe['family']] = recipe['node_id']
    weight_by_address = {entry['address']: name for name, entry in weights.items()}
    if len(weight_by_address) != len(weights):
        raise ValueError('model weight addresses are not unique')
    result = []
    for call_id, call in enumerate(trace['calls']):
        if call['scope'] not in ('norm', 'attention'):
            continue
        nodes = by_call[call_id]
        views = {}
        if call['scope'] == 'norm':
            if len(nodes) != 1 or not set(nodes) <= {'rmsnorm', 'fused_rmsnorm'}:
                raise ValueError('norm call/node ownership changed')
            family, node_id = next(iter(nodes.items()))
            slots = graph['nodes'][node_id]['params']['kernelParams']
            inputs, outputs = call['inputs'], call['outputs']
            if family == 'rmsnorm':
                if (len(inputs) != 1 or not isinstance(outputs, dict) or
                        [_pointer(slots[i]) for i in (0, 1, 2)] !=
                        [inputs[0]['address_observation_only'],
                         call['metadata']['weight']['address_observation_only'],
                         outputs['address_observation_only']]):
                    raise ValueError('live RMSNorm ABI disagrees with call tensors')
                views = {'input': _view(inputs[0], ranges),
                         'output': _view(outputs, ranges)}
            else:
                if (len(inputs) not in (2, 3) or
                        (len(inputs) == 3 and inputs[2] is not None) or
                        not isinstance(outputs, list) or len(outputs) != 2 or
                        [_pointer(slots[i]) for i in (0, 1, 2)] !=
                        [inputs[0]['address_observation_only'],
                         inputs[1]['address_observation_only'],
                         call['metadata']['weight']['address_observation_only']] or
                        [x['address_observation_only'] for x in outputs] !=
                        [x['address_observation_only'] for x in inputs[:2]]):
                    raise ValueError(f'live fused RMSNorm ABI/alias disagrees with call {call_id}')
                views = {'input': _view(inputs[0], ranges),
                         'residual': _view(inputs[1], ranges)}
            weight_addr = call['metadata']['weight']['address_observation_only']
            weight_name = weight_by_address.get(weight_addr)
            if (weight_name is None or not (weight_name.endswith('layernorm.weight')
                    or weight_name == 'model.norm.weight') or
                    slots[3]['size'] != 8 or
                    int.from_bytes(bytes.fromhex(slots[3]['value_hex']), 'little') != 1 or
                    slots[4]['size'] != 4 or
                    bytes.fromhex(slots[4]['value_hex']) !=
                    struct.pack('<f', call['metadata']['epsilon'])):
                raise ValueError('live norm weight, row count or epsilon changed')
            result.append({'call_id': call_id, 'node_id': node_id,
                           'family': family, 'weight': weight_name, 'views': views})
        else:
            if set(nodes) != {'attention', 'merge'} or len(call['inputs']) != 5:
                raise ValueError('attention/merge call ownership changed')
            attention = graph['nodes'][nodes['attention']]['params']['kernelParams']
            merge = graph['nodes'][nodes['merge']]['params']['kernelParams']
            if (len(attention) != 1 or attention[0]['size'] != 384 or
                    _pointer(attention[0]) != call['inputs'][0]['address_observation_only'] or
                    _pointer(merge[3]) != call['outputs']['address_observation_only']):
                raise ValueError('live attention query or merge output differs from call')
            views = {'query': _view(call['inputs'][0], ranges),
                     'new_key': _view(call['inputs'][1], ranges),
                     'new_value': _view(call['inputs'][2], ranges),
                     'output': _view(call['outputs'], ranges)}
            result.append({'call_id': call_id, 'node_id': nodes['attention'],
                           'merge_node_id': nodes['merge'], 'family': 'attention',
                           'layer_id': call['metadata']['layer_id'], 'views': views})
    counts = Counter(row['family'] for row in result)
    if counts != Counter({'rmsnorm': 1, 'fused_rmsnorm': 128, 'attention': 64}):
        raise ValueError(f'incomplete activation source coverage: {counts}')
    return {'version': 1, 'status': 'representative_offsets_only',
            'target_rank_materialized': False, 'layout_sha256': LAYOUT_SHA256,
            'calls': result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph', 'trace', 'recipes', 'weights', 'layout', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    paths = [getattr(args, name) for name in
             ('graph', 'trace', 'recipes', 'weights', 'layout')]
    raw = [path.read_bytes() for path in paths]
    if hashlib.sha256(raw[4]).hexdigest() != LAYOUT_SHA256:
        raise ValueError('unqualified shared activation layout bytes')
    documents = [json.loads(data) for data in raw]
    result = build(*documents)
    result['source_sha256'] = {name: hashlib.sha256(data).hexdigest()
                               for name, data in zip(
                                   ('graph', 'trace', 'recipes', 'weights', 'layout'), raw)}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f"validated {len(result['calls'])} norm/attention activation calls")


if __name__ == '__main__':
    main()
