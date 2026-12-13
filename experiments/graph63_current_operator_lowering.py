"""Capture only declared graph-63 operator calls from current rank resources.

This produces live kernel records for the 705 trace-owned nodes. It never reads
the target rank's graph/node archive or performs a full model forward/capture.
The returned capture and borrowed tensors must outlive any graph built from its
records; callers must recheck the current Framework owner before use.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

from ember.bindings.foundry_binary_identity import identify_current_binary
from ember.bindings.owner_validation import shared_owner_check
from ember.research.gemm_binding import parse_call, require_mapped
from ember.bindings.gemm_calls import OperatorCall
from ember.research.current_v2_sections import (
    CurrentCapturedKernelNode, CurrentRegisteredPullNode, current_capture_abi_identity,
)
from ember.research.graph_template import KernelVariant
from ember.research.kernel_registry import CurrentKernel, KernelRegistry, KernelRequirement
from ember.research.representative_graph_source import RepresentativeGraphStructure


@dataclass
class CurrentOperatorCapture:
    scope: object
    arena: object
    graph: object
    stream: object
    borrowed: tuple
    model: object
    records: tuple[dict, ...]
    seconds: float
    graph_handle: int
    expected_nodes: int = 705
    memset_records: tuple = ()

    @shared_owner_check
    def require_live(self, scope=None):
        if scope is not None:
            self.scope.require_same(scope)
        self.arena.lease.require_live(self.scope)
        if int(self.graph.raw_cuda_graph()) != self.graph_handle:
            raise ValueError('current operator capture graph changed')
        if (len(self.records) != self.expected_nodes
                or len({r['node_id'] for r in self.records}) != self.expected_nodes):
            raise ValueError('current operator record coverage changed')
        descriptor_state = getattr(self, 'descriptor_state', None)
        if (descriptor_state is not None and
                (getattr(self.model, '_ember_explicit_qknorm', None) is not descriptor_state
                 or descriptor_state['scope'] != self.scope)):
            raise ValueError('current QKNorm descriptor owner changed')


@dataclass(frozen=True)
class CurrentOperatorRecordOwner:
    scope: object
    capture: object
    record_index: int
    record: dict
    signature: tuple
    library_kernel: bool

    def require_live(self, scope):
        self.scope.require_same(scope)
        self.capture.require_live(scope)
        if (self.capture.records[self.record_index] is not self.record
                or _record_signature(self.record) != self.signature):
            raise ValueError('current operator node/function parameters changed')


def _record_signature(record: dict) -> tuple:
    return (record['node_id'], record['native_node_handle'], record['function_name'],
            record['function_handle'], record['binary_handle'],
            record['library_kernel'], record['binary_sha256'],
            tuple(record['geometry']), tuple(record['function_attributes']),
            tuple((arg['offset'], arg['size'], arg.get('bytes'))
                  for arg in record['arguments']), record['extra'])


def register_current_capture_records(capture, registry: KernelRegistry, *,
                                     expected_nodes: int, source: str,
                                     graph_index: int = 63):
    """Register current functions and owned CUDA parameter records.

    Every parameter comes from a live operator-level capture in this rank.
    The current CUfunction/CUkernel, module image and ABI shape are registered
    together; no representative argument bytes or target-rank archive is read.
    """
    capture.require_live()
    registry.require_live(capture.scope)
    if (type(graph_index) is not int or graph_index not in range(64)
            or len(capture.records) != expected_nodes
            or source not in ('operator', 'attention', 'norm', 'tail', 'copy', 'pull', 'attention_setup')
            or len({r['node_id'] for r in capture.records}) != expected_nodes):
        raise ValueError('incomplete current capture registration source')
    pending = []
    if __import__('os').environ.get('EMBER_CURRENT_BATCH_BINDING') == '1':
        from ember.research.batch_current_binding import CurrentCaptureBatch
        return CurrentCaptureBatch(capture, source, graph_index)
    identities = {}
    for index, record in enumerate(capture.records):
        if (type(record.get('function_handle')) is not int
                or record['function_handle'] <= 0
                or type(record.get('library_kernel')) is not bool
                or type(record.get('binary_bytes')) is not bytes
                or not isinstance(record.get('arguments'), list)
                or type(record.get('extra')) is not bytes):
            raise ValueError('incomplete current operator function/argument record')
        binary = record['binary_bytes']
        key = id(binary)
        if key not in identities:
            identities[key] = (binary, identify_current_binary(binary))
        retained, identity = identities[key]
        if (retained is not binary or identity.sha256 != record['binary_sha256']
                or identity.foundry_crc64 != record['binary_hash']):
            raise ValueError('current captured binary identity changed')
        args, extra = record['arguments'], record['extra']
        if extra:
            spans = tuple((arg['offset'], arg['size']) for arg in args)
            params, mode, layout = (), 'extra', spans
            if any(arg.get('bytes') is not None for arg in args):
                raise ValueError('mixed current operator CUDA argument modes')
        else:
            params = tuple(arg.get('bytes') for arg in args)
            spans, mode, layout = (), 'params', tuple(map(len, params)) if all(
                type(p) is bytes for p in params) else ()
        abi = current_capture_abi_identity(mode, layout)
        variant = KernelVariant(record['binary_sha256'],
                                record['function_name'], abi)
        requirement = KernelRequirement(
            f'graph{graph_index}.current.{source}.node.{record["node_id"]}',
            (variant,) * capture.scope.world_size, (),
            f'current-{source}-lowering-v1')
        owner = CurrentOperatorRecordOwner(
            capture.scope, capture, index, record,
            _record_signature(record), record['library_kernel'])
        node = CurrentCapturedKernelNode(
            record['node_id'], requirement, record['binary_bytes'],
            params, extra, spans, owner,
            tuple(record['geometry']), tuple(record['function_attributes']))
        if source == 'pull':
            node = CurrentRegisteredPullNode(
                record['node_id'], requirement, record['binary_bytes'],
                params, extra, spans, owner, tuple(record['geometry']),
                tuple(record['function_attributes']), capture, capture.template_identity)
            capture.require_registered_pull(capture.scope, capture.template_identity,
                                            node.node_id, params[0])
        pending.append((node, CurrentKernel(
            requirement.key, capture.scope, variant,
            record['function_handle'], owner, (),
            requirement.compiler_identity)))
    for node, function in pending:
        registry.register(function)
        node.capture_owner.require_live(capture.scope)
    return tuple(node for node, _ in pending)


def register_current_operator_capture(capture: CurrentOperatorCapture,
                                      registry: KernelRegistry, *,
                                      graph_index: int = 63):
    return register_current_capture_records(capture, registry,
                                            expected_nodes=capture.expected_nodes,
                                            source='operator', graph_index=graph_index)


def prepare_current_source_coverage(operator_bytes: bytes,
                                     missing_bytes: bytes, *,
                                     graph_index: int,
                                     graph_nodes: int,
                                     operator_nodes: int,
                                     qualified_operator_sha256=None):
    """Check representative call ownership covers every node exactly once."""
    operator_sha = hashlib.sha256(operator_bytes).hexdigest()
    if qualified_operator_sha256 is not None and operator_sha != qualified_operator_sha256:
        raise ValueError('qualified operator artifact identity changed')
    operator = json.loads(operator_bytes)
    missing = json.loads(missing_bytes)
    if (operator.get('version') != 1 or operator.get('capture_index') != graph_index
            or operator.get('graph_nodes') != graph_nodes
            or operator.get('gemm_nodes') != operator_nodes
            or missing.get('version') != 1 or missing.get('graph_index') != graph_index
            or missing.get('status') != 'representative_semantic_recipes'):
        raise ValueError('representative source identity changed')
    calls = operator.get('calls')
    supplemental = missing.get('calls')
    if not isinstance(calls, list) or not isinstance(supplemental, list):
        raise ValueError('incomplete graph-63 source collections')
    operator_nodes = []
    parsed = []
    for row in calls:
        parsed.append(parse_call(row, verify_identity=qualified_operator_sha256 is None))
        nodes = row.get('nodes')
        if not isinstance(nodes, list) or not nodes:
            raise ValueError('operator call has no node ownership')
        operator_nodes.extend(nodes)
    missing_nodes = [row.get('node_id') for row in supplemental]
    if (len(operator_nodes) != operator.get('gemm_nodes')
            or len(missing_nodes) != graph_nodes - len(operator_nodes)
            or any(type(node) is not int or not 0 <= node < graph_nodes
                   for node in operator_nodes + missing_nodes)
            or len(set(operator_nodes + missing_nodes)) != graph_nodes
            or set(operator_nodes + missing_nodes) != set(range(graph_nodes))
            or any(row.get('status') != 'semantic_source_recipe_only'
                   for row in supplemental)):
        raise ValueError('representative node ownership has a gap or overlap')
    receipt = dict(operator_calls=len(calls), operator_nodes=len(operator_nodes),
                supplemental_nodes=len(missing_nodes),
                supplemental_families=dict(Counter(row['family'] for row in supplemental)),
                operator_sha256=operator_sha,
                supplemental_sha256=hashlib.sha256(missing_bytes).hexdigest())
    return receipt, operator, tuple(parsed)


def validate_current_source_coverage(operator_bytes: bytes, missing_bytes: bytes, *,
                                     graph_index: int, graph_nodes: int,
                                     operator_nodes: int) -> dict:
    return prepare_current_source_coverage(operator_bytes, missing_bytes,
        graph_index=graph_index, graph_nodes=graph_nodes,
        operator_nodes=operator_nodes)[0]


def validate_graph63_source_coverage(operator_bytes: bytes,
                                     missing_bytes: bytes) -> dict:
    return validate_current_source_coverage(
        operator_bytes, missing_bytes,
        graph_index=63, graph_nodes=1095, operator_nodes=705)


def lower_graph63_operators(model, *, recipe_path: Path,
                            missing_recipe_path: Path, layout_bytes: bytes,
                            arena, scope, adapter, ops,
                            structure: RepresentativeGraphStructure,
                            graph_index: int = 63,
                            expected_nodes: int = 705) -> CurrentOperatorCapture:
    """Generate current ABI bytes via the installed operator implementations.

    The representative call trace supplies operator identity, tensor *offsets*
    and node ownership. It never supplies current parameter bytes or functions.
    A CUDA subgraph is captured per complete call sequence, not a model forward.
    """
    import torch
    from foundry.integration.sglang import runtime

    from experiments.current_graph_sources import read_source, prepared_operator_source
    recipe_bytes = read_source(graph_index, recipe_path)
    from experiments.current_graph_sources import qualification, verify_source
    q = qualification(graph_index)
    if q:
        verify_source(graph_index, recipe_path)
        verify_source(graph_index, missing_recipe_path)
        if structure.source_sha256 != q['graph_sha256'] or structure.structural_sha256 != q['structural_sha256']:
            raise ValueError('all64 operator template mismatch')
    source_nodes = expected_nodes + (q['counts'].get('memset', 0) if q else (64 if graph_index == 56 else 0))
    prepared = prepared_operator_source(graph_index)
    if prepared is None:
        prepared = prepare_current_source_coverage(
            recipe_bytes, read_source(graph_index, missing_recipe_path),
            graph_index=graph_index, graph_nodes=len(structure.nodes),
            operator_nodes=source_nodes,
            qualified_operator_sha256=q['files'][Path(recipe_path).name] if q else None)
    _, recipe, parsed_calls = prepared
    layout = json.loads(layout_bytes)
    from ember.resources.mapped_ranges import MappedRangeIndex
    mapped_ranges = MappedRangeIndex(layout['live_ranges'])
    if (not isinstance(structure, RepresentativeGraphStructure)
            or (not q and graph_index not in (63, 62, 56, 25, 0))
            or len(structure.nodes) != (q['nodes'] if q else {63: 1095, 62: 1159, 56: 1223, 25: 1095, 0: 1098}[graph_index])
            or expected_nodes != (q['counts']['operator'] if q else (705 if graph_index in (63, 25, 0) else 769))
            or recipe.get('version') != 1 or recipe.get('capture_index') != graph_index
            or recipe.get('graph_nodes') != len(structure.nodes)
            or recipe.get('gemm_nodes') != source_nodes
            or not isinstance(recipe.get('calls'), list)
            or layout.get('capture_loop_version') != 2
            or arena.scope != scope):
        raise ValueError('unqualified graph-63 operator recipe or current arena')
    arena.lease.require_live(scope)
    generation = scope.generation
    resources = {'graph-arena': dict(address=arena.lease.region_base,
                                     nbytes=arena.lease.region_nbytes,
                                     rank=scope.rank, generation=generation)}
    for name, tensor in model.named_parameters():
        if tensor.dtype != torch.bfloat16:
            raise ValueError('operator lowering requires current BF16 weights')
        resources['weight:' + name] = dict(
            address=tensor.untyped_storage().data_ptr(),
            nbytes=tensor.untyped_storage().nbytes(),
            rank=scope.rank, generation=generation)
    source_node = {node.id: node for node in structure.nodes}
    if graph_index == 56:
        memset_nodes = [node for row in recipe['calls'] for node in row['nodes']
                        if source_node[node].kind == 1]
        if (len(memset_nodes) != 64 or
                any(row['call']['operator'] != 'aten.mm'
                    for row in recipe['calls'] if any(
                        source_node[node].kind == 1 for node in row['nodes']))):
            raise ValueError('batch-8 split-K memset call ownership changed')
        selected_calls = recipe['calls']
    else:
        selected_calls = recipe['calls']
    all_nodes = [node for row in selected_calls for node in row['nodes']]
    if (len(all_nodes) != source_nodes or len(set(all_nodes)) != source_nodes
            or any(type(node) is not int or not 0 <= node < len(structure.nodes)
                   for node in all_nodes)):
        raise ValueError('operator node ownership is incomplete')
    from experiments.current_operand_prefetch import current_prepared_operands
    prepared_operands = current_prepared_operands(graph_index, model, scope, arena, structure)
    if prepared_operands is not None:
        calls, borrowed, interfaces = (prepared_operands.calls, prepared_operands.borrowed,
                                        prepared_operands.interfaces)
        invocations = prepared_operands.invocations
    else:
        calls, borrowed, interfaces = [], [], []
        for row, call in zip(selected_calls, parsed_calls):
            for view in call.views:
                if view.resource == 'graph-arena':
                    require_mapped(view, mapped_ranges)
            addresses = call.resolve(resources, scope.rank, generation)
            operands = tuple(adapter.borrow_tensor(
                address, list(view.shape), list(view.stride),
                torch.cuda.current_device(), view.dtype)
                for address, view in zip(addresses, call.views))
            borrowed.append(operands)
            calls.append((row, call))
            if isinstance(call, OperatorCall):
                _, name, overload = call.operator.split('.')
                function = getattr(getattr(torch.ops.sglang, name), overload)
                if str(function._schema) != call.schema:
                    raise ValueError('current SGLang operator ABI differs from recipe')
                interfaces.append(function)
            else:
                interfaces.append(None)
        invocations = tuple(None for _ in calls)
    use_qknorm_descriptors = os.environ.get('EMBER_QKNORM_EXPLICIT_ABI') == '1'
    qknorm_indexes = {index for index, row in enumerate(selected_calls)
                      if use_qknorm_descriptors and
                      row['call']['operator'] == 'sglang.fused_inplace_qknorm.default'}
    if any(len(selected_calls[index]['nodes']) != 1 for index in qknorm_indexes):
        raise ValueError('explicit QKNorm requires one kernel node per call')
    captured_nodes = [node for index, row in enumerate(selected_calls)
                      if index not in qknorm_indexes for node in row['nodes']]
    captured_call_index = [index for index, row in enumerate(selected_calls)
                           if index not in qknorm_indexes for _ in row['nodes']]
    with runtime.allocation_region_suspended():
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        started = time.monotonic()
        with torch.cuda.graph(graph, stream=stream):
            for index, ((row, call), operands, function, invocation) in enumerate(
                    zip(calls, borrowed, interfaces, invocations)):
                if index in qknorm_indexes:
                    continue
                if function is not None:
                    args, kwargs = invocation if invocation is not None else call.invocation(operands)
                    function(*args, **kwargs)
                elif row['call']['operator'] == 'aten.mm':
                    torch.mm(operands[0], operands[1], out=operands[2])
                else:
                    operands[1].copy_(operands[0])
        torch.cuda.synchronize()
    ordered = adapter.ordered_nodes(graph.raw_cuda_graph())
    if len(ordered) != len(captured_nodes):
        raise ValueError('current operator lowering emitted a different node count')
    current_binaries = {}
    records = []
    memset_records = []
    for node_id, handle, index in zip(captured_nodes, ordered, captured_call_index):
        original = source_node[node_id]
        if original.kind == 1:
            memset_records.append(dict(node_id=node_id,
                                       **dict(adapter.kernel_record(int(handle)))))
            continue
        if os.environ.get('EMBER_OFFLINE_ABI_DIRECT') == '1':
            from ember.research.offline_abi_program import load_native
            native = load_native(os.environ['EMBER_OFFLINE_ABI_PROGRAM'])
            record = dict(native.metadata(int(handle)))
            if os.environ.get('EMBER_OFFLINE_ABI_VERIFY') == '1':
                # Oracle is active only in correctness runs, never timed runs.
                oracle = dict(adapter.kernel_record(int(handle)))
                record['arguments'], record['extra'] = oracle['arguments'], oracle['extra']
        else:
            record = dict(adapter.kernel_record(int(handle)))
        if (original.kind != 0
                or tuple(record.get('geometry', ())) != original.launch
                or tuple(record.get('function_attributes', ()))
                != original.function_attributes):
            raise ValueError(
                f'current operator launch/attributes differ at node {node_id}: '
                f'symbol={record.get("function_name")}, '
                f'current_launch={record.get("geometry")}, '
                f'representative_launch={original.launch}, '
                f'current_attrs={record.get("function_attributes")}, '
                f'representative_attrs={original.function_attributes}')
        module_key = (record['binary_handle'], record['library_kernel'])
        if module_key not in current_binaries:
            from ember.bindings.current_binary_catalog import copy_current_binary
            crc64, binary = copy_current_binary(ops, *module_key, scope=scope, capture=graph)
            identity = identify_current_binary(binary,
                                               expected_foundry_crc64=crc64)
            current_binaries[module_key] = (identity, binary)
        identity, binary = current_binaries[module_key]
        record.update(node_id=node_id, native_node_handle=int(handle), call_index=index,
                      operator=selected_calls[index]['call']['operator'],
                      operand_resources=tuple(view.resource for view in calls[index][1].views),
                      binary_hash=identity.foundry_crc64,
                      binary_sha256=identity.sha256, binary_bytes=binary)
        records.append(record)
    descriptor_state = None
    if qknorm_indexes:
        from ember.bindings.launch_descriptor import StructuredLaunchDescriptor
        from sglang.kernels.ops.layernorm.norm import _jit_qknorm_module
        state = getattr(model, '_ember_explicit_qknorm', None)
        if state is None or state['scope'] != scope:
            state = dict(scope=scope, descriptions={}, functions={}, images={}, modules={})
            model._ember_explicit_qknorm = state
        descriptor_state = state
        for index in sorted(qknorm_indexes):
            row, call = calls[index]
            operands = borrowed[index]
            invocation = invocations[index]
            args, kwargs = invocation if invocation is not None else call.invocation(operands)
            if (len(args) not in (4, 5) or
                    any(a is not b for a, b in zip(args[:4], operands))
                    or set(kwargs) - {'head_dim', 'eps'}):
                raise ValueError('QKNorm Framework invocation changed')
            head_dim = int(kwargs.get('head_dim') or operands[0].shape[-1])
            epsilon = float(args[4] if len(args) == 5 else kwargs.get('eps', 1e-6))
            module = _jit_qknorm_module(head_dim, operands[0].dtype)
            state['modules'][(head_dim, operands[0].dtype)] = module
            addresses = {i: tensor.data_ptr() for i, tensor in enumerate(operands)}
            key = (head_dim, str(operands[0].dtype),
                   tuple((tuple(t.shape), tuple(t.stride()), t.data_ptr() % 16)
                         for t in operands), epsilon)
            if key not in state['descriptions']:
                desc = StructuredLaunchDescriptor.from_backend(
                    module.ember_describe_qknorm(*operands, epsilon))
                state['descriptions'][key] = desc
            desc = state['descriptions'][key]
            if desc.function not in state['functions']:
                metadata = dict(adapter.current_function_record(desc.function, True))
                desc.check_abi(metadata['parameter_spans'])
                module_key = (metadata['binary_handle'], metadata['library_kernel'])
                if module_key not in state['images']:
                    crc64, binary = ops.copy_current_binary_for_handle(*module_key)
                    identity = identify_current_binary(binary, expected_foundry_crc64=crc64)
                    state['images'][module_key] = (identity, binary)
                identity, binary = state['images'][module_key]
                metadata.update(binary_hash=identity.foundry_crc64,
                                binary_sha256=identity.sha256, binary_bytes=binary)
                state['functions'][desc.function] = metadata
            metadata = state['functions'][desc.function]
            node_id = row['nodes'][0]
            original = source_node[node_id]
            if (original.kind != 0 or desc.geometry != original.launch or
                    tuple(metadata['function_attributes']) != original.function_attributes):
                raise ValueError(f'explicit QKNorm differs from template at {node_id}')
            record = dict(metadata, node_id=node_id, native_node_handle=0,
                          call_index=index, operator=row['call']['operator'],
                          operand_resources=tuple(view.resource for view in call.views),
                          geometry=desc.geometry,
                          arguments=[dict(offset=offset, size=size, bytes=raw)
                                     for (offset, size), raw in zip(
                                         metadata['parameter_spans'], desc.bind(addresses), strict=True)],
                          extra=b'', producer='framework-explicit-qknorm-abi')
            records.append(record)
    records.sort(key=lambda record: record['node_id'])
    seconds = time.monotonic() - started
    result = CurrentOperatorCapture(scope, arena, graph, stream,
                                    tuple(borrowed), model, tuple(records), seconds,
                                    int(graph.raw_cuda_graph()), expected_nodes,
                                    tuple(memset_records))
    result.descriptor_state = descriptor_state
    result.require_live()
    return result


def summary(capture: CurrentOperatorCapture) -> dict:
    capture.require_live()
    by_symbol = Counter(r['function_name'] for r in capture.records)
    abi = Counter((r['function_name'],
                   tuple(arg['size'] for arg in r.get('arguments', ())),
                   len(r.get('extra', b''))) for r in capture.records)
    return dict(nodes=len(capture.records),
                native_parameter_nodes=sum('native_parameter_node' in r for r in capture.records),
                seconds=capture.seconds,
                unique_binaries=len({r['binary_sha256'] for r in capture.records}),
                unique_symbols=len({(r['binary_sha256'], r['function_name'])
                                    for r in capture.records}),
                node_ids_sha256=hashlib.sha256(json.dumps(
                    [r['node_id'] for r in capture.records]).encode()).hexdigest(),
                binary_sha256=sorted({r['binary_sha256'] for r in capture.records}),
                symbols=dict(by_symbol),
                abi_shapes=[dict(symbol=symbol, params=list(params),
                                 extra_bytes=extra, count=count)
                            for (symbol, params, extra), count in sorted(abi.items())])
