"""Current-rank graph-63 norm lowering from model weights and shared offsets."""
from __future__ import annotations
from ember.bindings.owner_validation import shared_owner_check

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

from ember.bindings.foundry_binary_identity import identify_current_binary
from ember.research.representative_graph_source import RepresentativeGraphStructure
from experiments.graph63_representative_norm_source import REPRESENTATIVE_SHA256

NORM_OFFSETS_SHA256 = 'a47cea4fe23263123af1330d54947df9aa1348f01d94048a521bcc81328acd05'
NORM_OFFSETS_SHA62 = '0840cafd330108b67883ee3069da5b04468aff52238bcb75b808fc17344fe561'
GRAPH62_SHA256 = '4b9ada287475f0e3d7ff0963a2443615c2989f4d5abb1f2a64f3fb8e60985e0c'
NORM_OFFSETS_SHA56 = 'f86c67b0a91b63e3f602b4359075dcf0d18597c66f6a76bebdce6271faef6844'
GRAPH56_SHA256 = 'da14b525e9ea6fe416d7ce4546f5461b6a86cf455ac1c0cd457767527405eed5'


@dataclass
class CurrentNormCapture:
    scope: object
    arena: object
    graph: object
    stream: object
    borrowed: tuple
    model: object
    weight_snapshots: tuple
    records: tuple[dict, ...]
    seconds: float
    graph_handle: int
    current_launch: bool = False

    @shared_owner_check
    def require_live(self, scope=None):
        if scope is not None:
            self.scope.require_same(scope)
        self.arena.lease.require_live(self.scope)
        if int(self.graph.raw_cuda_graph()) != self.graph_handle:
            raise ValueError('current norm capture graph changed')
        if len(self.records) != 129 or len({r['node_id'] for r in self.records}) != 129:
            raise ValueError('current norm coverage changed')
        for name, tensor, address, storage_token in self.weight_snapshots:
            current = self.model.get_parameter(name)
            if (current is not tensor or current.data_ptr() != address
                    or current.untyped_storage()._cdata != storage_token):
                raise ValueError('current norm weight owner changed')


def lower_graph63_norms(model, *, source_path: Path, arena, adapter, ops,
                        structure: RepresentativeGraphStructure,
                        graph_index: int = 63) -> CurrentNormCapture:
    import torch
    import sgl_kernel
    from foundry.integration.sglang import runtime

    from experiments.current_graph_sources import read_source
    source_bytes = read_source(graph_index, source_path)
    from experiments.current_graph_sources import qualification, verify_source
    q = qualification(graph_index)
    if q: verify_source(graph_index, source_path)
    expected_offsets = {63: NORM_OFFSETS_SHA256, 62: NORM_OFFSETS_SHA62,
                        56: NORM_OFFSETS_SHA56, 25: '59ef77b63dd380973e2855705f55ddf9d6f45a4d4ea2a6eb261871ac1654f254', 0: '2fd0baa9f66d028046117d1b1bb4eee51127caeef883665b848189bf4e9c224b'}.get(graph_index)
    if q: expected_offsets = q['files'][Path(source_path).name]
    if expected_offsets is None or hashlib.sha256(source_bytes).hexdigest() != expected_offsets:
        raise ValueError('current norm offset source changed')
    source = json.loads(source_bytes)
    expected_graph_sha = q['graph_sha256'] if q else {63: REPRESENTATIVE_SHA256,
                          62: GRAPH62_SHA256, 56: GRAPH56_SHA256, 25: '53df967d0a832dafbb8eb60da659cbf33c17fa435229806c03eb6299f6b1d694', 0: '49dcfe56a4d2ff5b80007bf87219ce929a9bb19cfe884ff8f67b80f1c36feafd'}[graph_index]
    if (source.get('version') != 1 or source.get('graph_index') != graph_index
            or source.get('status') != 'representative_pointer_offsets_only'
            or source.get('representative_sha256') != expected_graph_sha
            or len(source.get('calls', ())) != 129
            or not isinstance(structure, RepresentativeGraphStructure)
            or structure.source_sha256 != expected_graph_sha):
        raise ValueError('unqualified current norm semantic source')
    import os
    if os.environ.get('EMBER_CUTE_NORM_DESCRIPTOR') == '1':
        from experiments.current_cute_norm_descriptors import lower_cute_norm_descriptors
        return lower_cute_norm_descriptors(model, source, arena, adapter, ops, structure, 64-graph_index)
    module_path = os.environ.get('EMBER_NORM_DESCRIPTOR_MODULE')
    if module_path:
        from experiments.current_norm_descriptors import install_backend
        install_backend(module_path)
    if os.environ.get('EMBER_EXPLICIT_NORM') == '1':
        from experiments.current_norm_descriptors import lower_norm_descriptors
        return lower_norm_descriptors(model, source, arena, adapter, ops, structure, 64-graph_index)
    by_node = {node.id: node for node in structure.nodes}
    borrowed, calls, snapshots = [], [], []
    for row in source['calls']:
        family, node_id = row['family'], row['node_id']
        if family not in ('rmsnorm', 'fused_rmsnorm') or by_node[node_id].kind != 0:
            raise ValueError('invalid current norm node')
        weight = model.get_parameter(row['weight_name'])
        if (weight.dtype != torch.bfloat16 or tuple(weight.shape) != (5120,)
                or tuple(weight.stride()) != (1,)
                or row['epsilon'] != 1e-6):
            raise ValueError('current norm weight/epsilon changed')
        snapshots.append((row['weight_name'], weight, weight.data_ptr(),
                          weight.untyped_storage()._cdata))
        batch_size = 64 - graph_index
        x = adapter.borrow_tensor(arena.resolve(row['input_offset'], 10240 * batch_size),
                                  [batch_size, 5120], [5120, 1],
                                  torch.cuda.current_device(), 'bfloat16')
        role = 'output_offset' if family == 'rmsnorm' else 'residual_offset'
        y = adapter.borrow_tensor(arena.resolve(row[role], 10240 * batch_size),
                                  [batch_size, 5120], [5120, 1],
                                  torch.cuda.current_device(), 'bfloat16')
        borrowed.append((x, y))
        calls.append((family, node_id, x, y, weight, row['epsilon']))
    # Compile both fixed norm variants outside CUDA graph capture.
    temp_x = torch.zeros((batch_size, 5120), device='cuda', dtype=torch.bfloat16)
    temp_y = torch.empty_like(temp_x)
    sgl_kernel.rmsnorm(temp_x, calls[0][4], 1e-6, out=temp_y)
    sgl_kernel.fused_add_rmsnorm(temp_x, temp_y, calls[1][4], 1e-6)
    torch.cuda.synchronize()
    with runtime.allocation_region_suspended():
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.cuda.graph(graph, stream=stream):
            for family, _, x, y, weight, epsilon in calls:
                if family == 'rmsnorm':
                    sgl_kernel.rmsnorm(x, weight, epsilon, out=y)
                else:
                    sgl_kernel.fused_add_rmsnorm(x, y, weight, epsilon)
        torch.cuda.synchronize()
    ordered = adapter.ordered_nodes(graph.raw_cuda_graph())
    if len(ordered) != 129:
        raise ValueError(f'current norms emitted {len(ordered)} nodes, expected 129')
    binaries, records = {}, []
    for (family, node_id, *_), handle in zip(calls, ordered):
        record = dict(adapter.kernel_record(int(handle)))
        original = by_node[node_id]
        if not module_path and (tuple(record.get('geometry', ())) != original.launch
                or tuple(record.get('function_attributes', ()))
                != original.function_attributes):
            raise ValueError(f'current norm launch/attributes differ at node {node_id}')
        key = (record['binary_handle'], record['library_kernel'])
        if key not in binaries:
            from ember.bindings.current_binary_catalog import copy_current_binary
            crc64, binary = copy_current_binary(ops, *key, scope=arena.scope, capture=graph)
            binaries[key] = (identify_current_binary(
                binary, expected_foundry_crc64=crc64), binary)
        identity, binary = binaries[key]
        record.update(node_id=node_id, native_node_handle=int(handle),
                      family=family, binary_hash=identity.foundry_crc64,
                      binary_sha256=identity.sha256, binary_bytes=binary)
        records.append(record)
    result = CurrentNormCapture(arena.scope, arena, graph, stream, tuple(borrowed),
                                model, tuple(snapshots), tuple(records),
                                time.monotonic() - started,
                                int(graph.raw_cuda_graph()), bool(module_path))
    result.require_live()
    return result


def summary(capture: CurrentNormCapture) -> dict:
    capture.require_live()
    return dict(nodes=len(capture.records), seconds=capture.seconds,
                producer=getattr(capture, 'producer', 'local-capture'),
                local_capture_calls=getattr(capture, 'local_capture_calls', 1),
                rmsnorm=1, fused_rmsnorm=128,
                binary_sha256=sorted({r['binary_sha256'] for r in capture.records}),
                node_ids_sha256=hashlib.sha256(json.dumps(
                    [r['node_id'] for r in capture.records]).encode()).hexdigest())
