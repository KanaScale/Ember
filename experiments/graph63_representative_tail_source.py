"""Extract semantic offsets for graph 63's remaining non-norm kernels.

Representative bytes identify activation roles only. Target ranks must supply
their own function, module, buffers, symmetric memory and CUDA event.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

from ember.research.graph63_activation_layout import REGION_BASE, LAYOUT_SHA256
from ember.research.graph63_missing_calls import ABI_SIZES
from ember.research.representative_graph_source import read_representative_graph
from experiments.graph63_representative_norm_source import (
    REPRESENTATIVE_SHA256, _arguments,
)


def _offset(blob: bytes, ranges: list, span: int) -> int:
    if len(blob) < 8:
        raise ValueError('representative pointer slot too short')
    pointer = int.from_bytes(blob[:8], 'little')
    offset = pointer - REGION_BASE
    if (span <= 0 or offset < 0 or not any(
            start <= offset and offset + span <= start + size
            for start, size in ranges)):
        raise ValueError('representative activation is outside shared mapped VMM')
    return offset


def extract_tail_offsets(graph: Path, recipe_bytes: bytes,
                         layout_bytes: bytes) -> dict:
    raw = Path(graph).read_bytes()
    if (hashlib.sha256(raw).hexdigest() != REPRESENTATIVE_SHA256
            or hashlib.sha256(layout_bytes).hexdigest() != LAYOUT_SHA256):
        raise ValueError('unqualified representative graph/layout')
    structure = read_representative_graph(graph, representative_rank=0)
    if len(structure.nodes) != 1095 or len(structure.edges) != 1094:
        raise ValueError('graph 63 representative structure changed')
    recipe = json.loads(recipe_bytes)
    if (recipe.get('version') != 1 or recipe.get('graph_index') != 63
            or recipe.get('status') != 'representative_semantic_recipes'):
        raise ValueError('unqualified representative call recipe')
    ranges = json.loads(layout_bytes)['live_ranges']
    selected = [row for row in recipe['calls'] if row['family'] in
                ('embedding', 'push', 'all_gather', 'softcap')]
    if Counter(row['family'] for row in selected) != Counter(
            {'embedding': 1, 'push': 129, 'all_gather': 1, 'softcap': 1}):
        raise ValueError('tail family coverage changed')
    args = _arguments(raw, {row['node_id'] for row in selected})
    output = []
    for row in selected:
        family, node_id = row['family'], row['node_id']
        params = args[node_id]
        if (tuple(map(len, params)) != ABI_SIZES[family]
                or structure.nodes[node_id].kind != 0):
            raise ValueError(f'representative {family} ABI changed at {node_id}')
        result = {'node_id': node_id, 'family': family,
                  'call_id': row['call_id'],
                  'family_ordinal': row['family_ordinal']}
        if family == 'push':
            packed = params[0]
            nvec, rank = struct.unpack_from('<II', packed, 16)
            if nvec != 640 or rank != 0:
                raise ValueError('representative push shape/rank changed')
            result['input_offset'] = _offset(packed[:8], ranges, 10240)
            result['output_offset'] = _offset(packed[8:16], ranges, 10240)
            if result['input_offset'] == result['output_offset']:
                raise ValueError('push input/output alias')
        elif family == 'embedding':
            # Input IDs and weight are current Framework tensors, not VMM.
            result['output_offset'] = _offset(params[2], ranges, 10240)
            meta = row['call_metadata']
            if (meta['weight']['shape'] != [37984, 5120]
                    or meta['weight']['dtype'] != 'torch.bfloat16'):
                raise ValueError('embedding semantic weight shape changed')
        elif family == 'all_gather':
            # Multicast and signals come from the rank's current symm owner.
            result['input_offset'] = _offset(params[0], ranges, 75968)
        else:
            # Fixed Qwen3 path consumes the current all-gather symmetric
            # buffer, which is not part of Foundry's VMM activation arena.
            result['input_role'] = 'current_all_gather_output'
            result['output_offset'] = _offset(params[3], ranges, 607744)
            if tuple(struct.unpack('<I', params[i])[0] for i in (1, 2, 4)) != (151936,) * 3:
                raise ValueError('softcap/cast dimensions changed')
        output.append(result)
    output.sort(key=lambda row: row['node_id'])
    if len(output) != 132 or len({row['node_id'] for row in output}) != 132:
        raise ValueError('tail node coverage changed')
    return {'version': 1, 'graph_index': 63,
            'status': 'representative_pointer_offsets_only',
            'representative_sha256': REPRESENTATIVE_SHA256,
            'recipe_sha256': hashlib.sha256(recipe_bytes).hexdigest(),
            'layout_sha256': LAYOUT_SHA256, 'calls': output}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph', 'recipe', 'layout', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = extract_tail_offsets(args.graph, args.recipe.read_bytes(),
                                  args.layout.read_bytes())
    if args.output.exists():
        raise ValueError('refuse to overwrite tail source')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(Counter(row['family'] for row in result['calls']))
