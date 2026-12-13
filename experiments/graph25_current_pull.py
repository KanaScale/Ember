"""Current batch-39 pull calls and peer registration, without model capture."""
from dataclasses import dataclass
import hashlib
import json
import time
import struct

from ember.bindings.foundry_binary_identity import identify_current_binary
from ember.bindings.owner_validation import shared_owner_check
from experiments.graph63_current_operator_lowering import CurrentOperatorCapture


def build_pull_source(graph_bytes, recipe_bytes, trace_bytes, layout_bytes, graph_index=25):
    from experiments.graph63_representative_norm_source import _arguments
    from experiments.graph63_representative_tail_source import _offset
    recipe, trace, layout = map(json.loads, (recipe_bytes, trace_bytes, layout_bytes))
    rows = sorted((r for r in recipe['calls'] if r['family'] == 'pull'),
                  key=lambda r: r['family_ordinal'])
    if recipe['graph_index'] != graph_index or len(rows) != 129:
        raise ValueError('batch39 representative pull calls incomplete')
    arguments = _arguments(graph_bytes, {r['node_id'] for r in rows})
    calls = []
    for row in rows:
        observed = trace['calls'][row['call_id']]
        params = arguments[row['node_id']]
        if len(params) != 1 or len(params[0]) != 104:
            raise ValueError('representative pull ABI changed')
        ptr, nvec, rank = struct.unpack_from('<QII', params[0])
        if ((nvec, rank) != (640 * (64 - graph_index), 0)
                or observed['inputs'][0]['address_observation_only'] != ptr
                or observed['outputs']['address_observation_only'] != ptr):
            raise ValueError('representative pull input/output ownership changed')
        calls.append(dict(node_id=row['node_id'], offset=_offset(
            params[0][:8], layout['live_ranges'], 10240 * (64 - graph_index))))
    return dict(graph_index=graph_index, graph_sha256=hashlib.sha256(graph_bytes).hexdigest(),
                sources_sha256=[hashlib.sha256(x).hexdigest() for x in
                                (recipe_bytes, trace_bytes, layout_bytes)], calls=calls)


@dataclass
class CurrentPullCapture(CurrentOperatorCapture):
    comm: object = None
    workspace: object = None
    table: object = None
    table_address: int = 0
    registered_rows: int = 0
    template_identity: str = ''
    batch_size: int = 39
    row_start: int = 0

    @shared_owner_check
    def require_live(self, scope=None):
        super().require_live(scope)
        if (self.comm.disabled or self.comm._lease._workspace is not self.workspace
                or self.comm._peer_ptr_table is not self.table
                or self.table.data_ptr() != self.table_address
                or self.comm._num_registered_rows < self.row_start + self.registered_rows
                or self.comm._pending_graph_inputs):
            raise ValueError('current pull registration owner changed')

    def require_registered_pull(self, scope, template_identity, node_id, blob):
        self.require_live(scope)
        if template_identity != self.template_identity:
            raise ValueError('pull registration belongs to another template')
        matches = [(i, r) for i, r in enumerate(self.records) if r['node_id'] == node_id]
        if len(matches) != 1:
            raise ValueError('pull registration node missing')
        index, record = matches[0]
        if record['arguments'][0]['bytes'] != blob:
            raise ValueError('pull packet differs from current registered call')
        address, nvec, rank, row_ptr = struct.unpack_from('<QIIQ', blob)
        if (address, nvec, rank, row_ptr) != (
                self.borrowed[index].data_ptr(), 640 * self.batch_size, scope.rank,
                self.table_address + (self.row_start + index) * 32):
            raise ValueError('pull packet does not match current registration')


def lower_current_pull(runner, *, source_path, scope, arena, adapter, ops, structure, comm, graph_index=25):
    batch_size = 64 - graph_index
    import torch
    from foundry.integration.sglang import runtime

    from experiments.current_graph_sources import read_source
    source_bytes = read_source(graph_index, source_path)
    source = json.loads(source_bytes)
    if (source['graph_index'] != graph_index or source['graph_sha256'] != structure.source_sha256
            or len(source['calls']) != 129
            or comm._pending_graph_inputs or comm.disabled):
        raise ValueError('batch39 pull requires fresh current communicator and source')
    row_start = comm._num_registered_rows
    tensors = tuple(adapter.borrow_tensor(arena.resolve(r['offset'], 10240 * batch_size),
                    [batch_size, 5120], [5120, 1], torch.cuda.current_device(), 'bfloat16')
                    for r in source['calls'])
    started = time.monotonic()
    with runtime.allocation_region_suspended():
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        with comm.capture():
            with torch.cuda.graph(graph, stream=stream):
                outputs = tuple(comm.custom_all_reduce(t) for t in tensors)
        torch.cuda.synchronize()
    if comm._num_registered_rows != row_start + 129 or comm._pending_graph_inputs:
        raise ValueError('current pull registration incomplete')
    table = comm._peer_ptr_table
    peer_rows = table[row_start:row_start + 129].cpu().tolist()
    if any(row[scope.rank] != t.data_ptr() for row, t in zip(peer_rows, tensors)):
        raise ValueError('pull peer table does not reference current local inputs')
    ordered = adapter.ordered_nodes(graph.raw_cuda_graph())
    if len(ordered) != 129:
        raise ValueError(f'current pull emitted {len(ordered)} nodes')
    records, binaries = [], {}
    import struct
    for row, tensor, output, handle in zip(source['calls'], tensors, outputs, ordered):
        if output.data_ptr() != tensor.data_ptr():
            raise ValueError('current two-shot pull is not in-place')
        record = dict(adapter.kernel_record(int(handle)))
        node = structure.nodes[row['node_id']]
        if (tuple(record['geometry']) != node.launch
                or tuple(record['function_attributes']) != node.function_attributes
                or 'all_reduce_2shot_pull_kernel' not in record['function_name']
                or len(record['arguments']) != 1 or record['arguments'][0]['size'] != 104):
            raise ValueError('current pull function/launch/ABI differs from template')
        blob = record['arguments'][0]['bytes']
        output_ptr, nvec, rank, row_ptr = struct.unpack_from('<QIIQ', blob)
        if (output_ptr, nvec, rank, row_ptr) != (tensor.data_ptr(), 640 * batch_size,
                scope.rank, table.data_ptr() + (row_start + len(records)) * 32):
            raise ValueError('current pull packet has wrong output/rank/table row')
        key = record['binary_handle'], record['library_kernel']
        if key not in binaries:
            from ember.bindings.current_binary_catalog import copy_current_binary
            crc, binary = copy_current_binary(ops, *key, scope=scope, capture=graph)
            binaries[key] = identify_current_binary(binary, expected_foundry_crc64=crc), binary
        identity, binary = binaries[key]
        record.update(node_id=row['node_id'], native_node_handle=int(handle),
                      binary_hash=identity.foundry_crc64, binary_sha256=identity.sha256,
                      binary_bytes=binary)
        records.append(record)
    result = CurrentPullCapture(scope, arena, graph, stream, tensors + outputs,
        runner.model, tuple(records), time.monotonic() - started,
        int(graph.raw_cuda_graph()), 129, (), comm, comm._lease._workspace,
        table, table.data_ptr(), 129, structure.structural_sha256, batch_size, row_start)
    result.require_live()
    return result, dict(nodes=129, registered_rows=129, row_start=row_start, local_rows_match=True,
        parameter_bytes=104, source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        full_model_capture_calls=runner.graph63_decode_capture_calls)
