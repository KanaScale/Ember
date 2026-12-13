"""Batch-8 split-K memset bindings from current cuBLAS calls.

The live path consumes current local capture addresses. The older VMM-offset
adapter remains an offline layout fixture; it does not describe the workspace
chosen by current cuBLAS calls captured outside the Foundry allocation region.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

from ember.bindings.binding_identity import BindingScope
from .current_v2_sections import CurrentMemsetNode
from .graph63_activation_layout import LAYOUT_SHA256
from .representative_graph_source import RepresentativeGraphStructure
from ember.resources.resource_manifest import StorageSpec


GRAPH8_MEMSET_SOURCE_SHA256 = '28966e69f95de7fef87e01e83262b37ca4edfa8efd2f2a297c4d65ea22ccca9f'


def prepare_graph8_capture_memsets(source_bytes, *, structure, scope, capture):
    """Use the current cuBLAS workspace counter, retained by the local capture.

    This is for disposable startup before requests; the capture and the
    Framework cuBLAS workspace must remain alive until native replay drains.
    Representative data supplies only node correspondence and geometry.
    """
    if hashlib.sha256(source_bytes).hexdigest() != GRAPH8_MEMSET_SOURCE_SHA256:
        raise ValueError('unqualified graph-8 memset source')
    capture.require_live(scope)
    source = json.loads(source_bytes)
    expected = {row['node_id']: row for row in source['rows']}
    records = capture.memset_records
    if (source['structural_sha256'] != structure.structural_sha256
            or len(records) != 64
            or {r['node_id'] for r in records} != set(expected)
            or set(expected) != {n.id for n in structure.nodes if n.kind == 1}):
        raise ValueError('current split-K memset coverage changed')
    addresses = set()
    for record in records:
        p = record['params']
        row = expected[record['node_id']]
        if (record['type'] != 'MemsetNode'
                or (p['elementSize'], p['width'], p['height'], p['pitch'], p['value'])
                != (row['element_size'], row['width'], row['height'], row['pitch'], row['value'])
                or type(p['dst']) is not int or p['dst'] <= 0 or p['dst'] % 4):
            raise ValueError('current split-K memset geometry changed')
        addresses.add(p['dst'])
    if len(addresses) != 1:
        raise ValueError('current split-K counter is not shared')
    name = 'graph8.current_splitk_counter'
    storage = StorageSpec(name, 4, 'uint8', alignment=4)
    nodes = tuple(CurrentMemsetNode(r['node_id'], name, 0, 1, 4, 1, 0, 0,
                                   scope, capture) for r in records)
    return CurrentGraph8Memsets(storage, addresses.pop(), nodes, capture)


@dataclass(frozen=True)
class CurrentGraph8Memsets:
    storage: StorageSpec
    address: int
    nodes: tuple[CurrentMemsetNode, ...]
    owner: object


def prepare_graph8_memsets(source_bytes: bytes, *, structure: RepresentativeGraphStructure,
                           scope: BindingScope, arena, owner,
                           resource: str = 'graph8.splitk_counter') -> CurrentGraph8Memsets:
    if (type(source_bytes) is not bytes
            or hashlib.sha256(source_bytes).hexdigest() != GRAPH8_MEMSET_SOURCE_SHA256):
        raise ValueError('unqualified graph-8 memset source')
    if (not isinstance(structure, RepresentativeGraphStructure)
            or not isinstance(scope, BindingScope)):
        raise ValueError('current graph-8 structure and scope required')
    scope.validate()
    scope.require_same(getattr(arena, 'scope', None))
    scope.require_same(getattr(owner, 'scope', None))
    if not callable(getattr(owner, 'require_live', None)) or owner.require_live(scope) is not None:
        raise ValueError('current graph-8 memset owner missing')
    source = json.loads(source_bytes)
    rows = source.get('rows')
    if (source.get('status') != 'representative_capture_offsets_only'
            or source.get('current_rank_parameters') is not False
            or source.get('rank_count') != 4
            or source.get('layout_sha256') != LAYOUT_SHA256
            or source.get('structural_sha256') != structure.structural_sha256
            or not isinstance(rows, list) or len(rows) != 64):
        raise ValueError('graph-8 memset layout or structure changed')
    expected = {node.id for node in structure.nodes if node.kind == 1}
    if len(expected) != 64 or {row.get('node_id') for row in rows} != expected:
        raise ValueError('graph-8 memset node coverage changed')
    offsets = {row.get('offset') for row in rows}
    if len(offsets) != 1:
        raise ValueError('graph-8 split-K counter is not shared')
    offset = offsets.pop()
    if any(set(row) != {'node_id', 'offset', 'element_size', 'width',
                        'height', 'pitch', 'value'}
           or (row['element_size'], row['width'], row['height'],
               row['pitch'], row['value']) != (1, 4, 1, 0, 0)
           for row in rows):
        raise ValueError('graph-8 memset ABI changed')
    address = arena.resolve(offset, 4)
    storage = StorageSpec(resource, 4, 'uint8', alignment=4)
    storage.validate()
    nodes = tuple(CurrentMemsetNode(row['node_id'], resource, 0,
                  1, 4, 1, 0, 0, scope, owner) for row in rows)
    return CurrentGraph8Memsets(storage, address, nodes, owner)
