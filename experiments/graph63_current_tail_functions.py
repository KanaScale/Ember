"""Resolve remaining graph-63 functions from this rank's loaded modules.

The representative graph contributes launch geometry and expected ABI shape;
the current process supplies the native function and binary image.
"""
from __future__ import annotations

from dataclasses import dataclass

from ember.bindings.binding_identity import BindingScope
from ember.bindings.collective_binding import PUSH_SYMBOL
from ember.bindings.foundry_binary_identity import identify_current_binary
from ember.research.graph63_missing_calls import ABI_SIZES
from ember.research.representative_graph_source import RepresentativeGraphStructure
from ember.bindings.owner_validation import shared_owner_check


SYMBOLS = {
    'embedding': '_vocab_parallel_embedding_kernel',
    'push': PUSH_SYMBOL,
    'all_gather': '_all_gather_kernel_inner',
    'softcap': 'softcap_inplace_logits_kernel',
}


@dataclass
class CurrentTailFunction:
    scope: BindingScope
    family: str
    symbol: str
    function_handle: int
    binary_handle: int
    library_kernel: bool
    binary: bytes
    binary_sha256: str
    binary_hash: int
    parameter_spans: tuple[tuple[int, int], ...]
    function_attributes: tuple[int, ...]
    ops: object
    adapter: object

    def require_live(self, scope):
        self.scope.require_same(scope)
        found = self.ops.find_current_functions(self.symbol)
        if not any(row['function_handle'] == self.function_handle
                   and row['binary_handle'] == self.binary_handle
                   and row['library_kernel'] == self.library_kernel
                   and row['binary_hash'] == self.binary_hash for row in found):
            raise ValueError('current tail CUDA function unloaded or replaced')
        record = self.adapter.current_function_record(
            self.function_handle, self.library_kernel)
        if (record['function_name'] != self.symbol
                or record['binary_handle'] != self.binary_handle
                or tuple(map(tuple, record['parameter_spans'])) != self.parameter_spans
                or tuple(record['function_attributes']) != self.function_attributes):
            raise ValueError('current tail function ABI/attributes changed')


@dataclass
class CapturedPushFunction(CurrentTailFunction):
    graph: object = None
    stream: object = None
    tensors: tuple = ()
    comm: object = None
    workspace: object = None
    graph_handle: int = 0

    @shared_owner_check
    def require_live(self, scope=None):
        self.scope.require_same(self.scope if scope is None else scope)
        if (self.comm.disabled or self.comm._lease._workspace is not self.workspace
                or int(self.graph.raw_cuda_graph()) != self.graph_handle):
            raise ValueError('captured push function owner changed')
        record = self.adapter.current_function_record(self.function_handle, self.library_kernel)
        if (record['function_name'] != self.symbol
                or record['binary_handle'] != self.binary_handle
                or tuple(map(tuple, record['parameter_spans'])) != self.parameter_spans
                or tuple(record['function_attributes']) != self.function_attributes):
            raise ValueError('captured push function ABI/attributes changed')


def prepare_current_push_function(scope, *, comm, structure, tail_source,
                                  adapter, ops, graph_index):
    """Obtain the exact function from a live call, retaining its capture owner.

    One call per rank initialization; no global hook-table candidate traversal.
    Parameters for every production node still come from its current push gate.
    """
    import torch
    from foundry.integration.sglang import runtime
    if graph_index not in range(26, 64) or tail_source.get('graph_index') != graph_index:
        raise ValueError('captured push requires a qualified push graph')
    rows = [r for r in tail_source['calls'] if r['family'] == 'push']
    attrs = {structure.nodes[r['node_id']].function_attributes for r in rows}
    if len(rows) != 129 or len(attrs) != 1:
        raise ValueError('captured push source coverage/attributes changed')
    function = getattr(comm, '_ember_current_push_function', None)
    if function is None:
        row_start = comm._num_registered_rows
        with runtime.allocation_region_suspended():
            tensor = torch.zeros((1, 5120), device='cuda', dtype=torch.bfloat16)
            warmup = comm.custom_all_reduce(tensor)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            stream = torch.cuda.Stream()
            with comm.capture():
                with torch.cuda.graph(graph, stream=stream):
                    output = comm.custom_all_reduce(tensor)
            torch.cuda.synchronize()
        handles = adapter.ordered_nodes(graph.raw_cuda_graph())
        if (len(handles) != 1 or comm._num_registered_rows != row_start
                or comm._pending_graph_inputs):
            raise ValueError('captured push unexpectedly changed graph registration')
        record = dict(adapter.kernel_record(int(handles[0])))
        spans = tuple((arg['offset'], arg['size']) for arg in record['arguments'])
        if (record['function_name'] != PUSH_SYMBOL
                or tuple(size for _, size in spans) != ABI_SIZES['push']):
            raise ValueError('current push call emitted a different function/ABI')
        crc, binary = ops.copy_current_binary_for_handle(record['binary_handle'], record['library_kernel'])
        identity = identify_current_binary(binary, expected_foundry_crc64=crc)
        function = CapturedPushFunction(scope, 'push', PUSH_SYMBOL,
            record['function_handle'], record['binary_handle'], record['library_kernel'],
            binary, identity.sha256, crc, spans, tuple(record['function_attributes']),
            ops, adapter, graph, stream, (tensor, warmup, output), comm,
            comm._lease._workspace, int(graph.raw_cuda_graph()))
        function.require_live(scope)
        comm._ember_current_push_function = function
    if function.function_attributes not in attrs:
        raise ValueError('current push attributes differ from target graph')
    function.require_live(scope)
    return {'push': function}


def resolve_current_tail_functions(scope: BindingScope, *, structure,
                                   tail_source: dict, ops, adapter,
                                   graph_index: int = 63, families=None):
    scope.validate()
    if (graph_index not in range(26, 64)
            or not isinstance(structure, RepresentativeGraphStructure)
            or tail_source.get('version') != 1
            or tail_source.get('graph_index') != graph_index
            or tail_source.get('status') != 'representative_pointer_offsets_only'
            or len(tail_source.get('calls', ())) != 132):
        raise ValueError('unqualified graph-63 tail source')
    nodes = {node.id: node for node in structure.nodes}
    by_family = {}
    for row in tail_source['calls']:
        if row['family'] not in SYMBOLS or nodes[row['node_id']].kind != 0:
            raise ValueError('invalid graph-63 tail node family')
        by_family.setdefault(row['family'], []).append(nodes[row['node_id']])
    if {family: len(values) for family, values in by_family.items()} != {
            'embedding': 1, 'push': 129, 'all_gather': 1, 'softcap': 1}:
        raise ValueError('incomplete graph-63 tail function coverage')
    result = {}
    for family, symbol in SYMBOLS.items():
        if families is not None and family not in families: continue
        attrs = {node.function_attributes for node in by_family[family]}
        if len(attrs) != 1:
            raise ValueError('tail family has inconsistent representative attrs')
        candidates = []
        for row in ops.find_current_functions(symbol):
            record = adapter.current_function_record(
                row['function_handle'], row['library_kernel'])
            spans = tuple(map(tuple, record['parameter_spans']))
            abi = (ABI_SIZES[family] if graph_index == 63 or family != 'all_gather'
                   else (8, 8, 8, 4, 4, 8, 8))
            if (record['function_name'] != symbol
                    or record['binary_handle'] != row['binary_handle']
                    or tuple(size for _, size in spans) != abi
                    or tuple(record['function_attributes']) not in attrs):
                continue
            crc64, binary = ops.copy_current_binary_for_handle(
                row['binary_handle'], row['library_kernel'])
            identity = identify_current_binary(binary, expected_foundry_crc64=crc64)
            if crc64 != row['binary_hash']:
                raise ValueError('current tail module/hash registry disagrees')
            candidates.append(CurrentTailFunction(
                scope, family, symbol, row['function_handle'],
                row['binary_handle'], row['library_kernel'], binary,
                identity.sha256, crc64, spans,
                tuple(record['function_attributes']), ops, adapter))
        if len(candidates) != 1:
            raise ValueError(f'current {family} function is ambiguous or missing: {len(candidates)}')
        candidates[0].require_live(scope)
        result[family] = candidates[0]
    return result
