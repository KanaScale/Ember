"""Assemble one graph-63 v2 image from current rank owners only.

This diagnostic bridge runs inside a disposable TP4 worker before requests.
It uses a cross-process push preflight and does not claim a serving owner pin.
"""
from __future__ import annotations

from dataclasses import dataclass

from ember.bindings.binding_identity import BindingScope
from ember.research.binding_pipeline import collective_abi_identity
from ember.bindings.collective_binding import CollectiveBinding, CollectiveRecipe, PUSH_SYMBOL
from ember.research.current_v2_sections import (
    CURRENT_OWNER_DEDUPED_SO_SHA256, CURRENT_MEMSET_SO_SHA256, CurrentAllocator, CurrentEventNode,
    CurrentOutput, CurrentPushNode, CurrentV2SingleGraph, PushCallNodeSpec,
)
from ember.bindings.gemm_calls import TensorView
from ember.research.graph63_activation_layout import REGION_BASE, REGION_BYTES
from ember.research.graph8_current_memsets import prepare_graph8_capture_memsets
from ember.research.graph63_distributed_push import DistributedPushReady
from ember.research.graph63_push_resources import current_graph63_push_resources
from ember.research.graph_template import KernelVariant
from ember.research.kernel_registry import CurrentKernel, KernelRequirement
from ember.resources.resource_manifest import Allocation, ResourceCatalog, StorageSpec


@dataclass
class ProbeOwner:
    scope: BindingScope
    arena: object
    output: object
    output_address: int
    event: object
    batch_size: int = 1

    def require_live(self, scope):
        self.scope.require_same(scope)
        self.arena.lease.require_live(scope)
        if (self.output.dtype != __import__('torch').float32
                or tuple(self.output.shape) != (self.batch_size, 151936)
                or self.output.data_ptr() != self.output_address):
            raise ValueError('current graph-63 output owner changed')


class _AddressProvider:
    def __init__(self, scope, sources):
        self.scope = scope
        self.sources = sources

    def allocate(self, spec, scope):
        self.scope.require_same(scope)
        address, size, owner = self.sources[spec.name]
        owner.require_live(scope)
        return Allocation(address, size, owner, scope)

    def initialize(self, spec, allocation, scope):
        self.scope.require_same(scope)
        allocation.owner.require_live(scope)

    def release(self, allocation):
        # The Framework owns these current tensors and VMM mappings.
        return None


def produce_graph63_current_rank(*, scope, runner, structure, arena, registry,
                                 current_nodes, norm_nodes, attention_nodes,
                                 tail_nodes, tail_functions, tail_source, ops,
                                 ca_comm, graph_index: int = 63,
                                 memset_source_bytes: bytes | None = None,
                                 operator_capture=None):
    import torch
    from sglang.srt.distributed.parallel_state import get_tp_group
    def stage(name):
        print(f'[Ember graph63 rank {scope.rank}] full graph: {name}', flush=True)

    from experiments.current_graph_sources import qualification
    q = qualification(graph_index)
    if ((not q and graph_index not in (63, 62, 56))
            or len(structure.nodes) != (q['nodes'] if q else {63: 1095, 62: 1159, 56: 1223}[graph_index])
            or len(current_nodes) != (q['counts']['operator'] if q else (705 if graph_index == 63 else 769))
            or len(norm_nodes) != 129
            or len(attention_nodes) != 128 or len(tail_nodes) != 3
            or 'push' not in tail_functions):
        raise ValueError('incomplete current graph-63 compute kernel source')
    batch_size = 64 - graph_index
    hidden_bytes = 10240 * batch_size
    output = runner.graph63_static_decode_runner.buffers.next_token_logits_buffer[:batch_size]
    event = torch.cuda.Event(enable_timing=False)
    owner = ProbeOwner(scope, arena, output, output.data_ptr(), event, batch_size)
    if (tuple(output.shape) != (batch_size, 151936)
            or tuple(output.stride()) != (151936, 1)
            or output.dtype != torch.float32):
        raise ValueError('current graph-63 output schema changed')
    push_rows = sorted(
        (row for row in tail_source['calls'] if row['family'] == 'push'),
        key=lambda row: row['family_ordinal'])
    if (len(push_rows) != 129
            or [row['family_ordinal'] for row in push_rows] != list(range(129))):
        raise ValueError('incomplete graph-63 push sequence')
    offsets = {row[key] for row in push_rows
               for key in ('input_offset', 'output_offset')}
    sources = {}
    specs = []
    for offset in sorted(offsets):
        name = f'push.{offset}'
        sources[name] = (arena.resolve(offset, hidden_bytes), hidden_bytes, owner)
        specs.append(StorageSpec(name, hidden_bytes, 'bfloat16', alignment=16))
    sources['output.logits'] = (output.data_ptr(), 607744 * batch_size, owner)
    specs.append(StorageSpec('output.logits', 607744 * batch_size, 'float32', alignment=16))
    memsets = ()
    if graph_index == 56:
        if type(memset_source_bytes) is not bytes:
            raise ValueError('batch-8 current memset source missing')
        prepared = prepare_graph8_capture_memsets(
            memset_source_bytes, structure=structure, scope=scope,
            capture=operator_capture)
        sources[prepared.storage.name] = (prepared.address, 4, prepared.owner)
        specs.append(prepared.storage)
        memsets = prepared.nodes
    catalog = ResourceCatalog(scope).materialize(
        tuple(specs), _AddressProvider(scope, sources))
    stage('catalog')
    recipes = tuple(CollectiveRecipe(
        f"push.{row['call_id']}", row['family_ordinal'], 'push',
        TensorView(f"push.{row['input_offset']}", 0,
                   (batch_size, 5120), (5120, 1), 'bfloat16'),
        TensorView(f"push.{row['output_offset']}", 0,
                   (batch_size, 5120), (5120, 1), 'bfloat16'),
        hidden_bytes) for row in push_rows)
    comm, workspace = current_graph63_push_resources(
        scope, ca_comm, no_active_work=lambda: None, allow_registered_pull=q is not None)
    stage('communicator')
    binding = CollectiveBinding(recipes, catalog, comm).prepare()
    stage('push binding')
    gate = DistributedPushReady(
        scope, binding, workspace,
        template_identity=structure.structural_sha256,
        process_group=get_tp_group().cpu_group,
        call_nbytes=hidden_bytes).preflight()
    stage('distributed push ready')
    push_function = tail_functions['push']
    if push_function.symbol != PUSH_SYMBOL:
        raise ValueError('current push symbol changed')
    from ember.research.batch_current_binding import CurrentCaptureBatch, produce_batch_current
    if isinstance(current_nodes, CurrentCaptureBatch):
        output_view = TensorView('output.logits', 0, (batch_size, 151936), (151936, 1), 'float32')
        cursor = REGION_BASE + ops.get_current_alloc_offset()
        event_ids = [node.id for node in structure.nodes if node.kind in (3, 4)]
        if len(event_ids) != 1: raise ValueError('batch binding requires one output event')
        sections = produce_batch_current(structure=structure, scope=scope,
            batches=(current_nodes, norm_nodes, attention_nodes, tail_nodes), catalog=catalog,
            output=CurrentOutput(output_view, 6, 1, False, 151936*batch_size, 4, scope, owner),
            allocator=CurrentAllocator(REGION_BASE, REGION_BYTES, cursor, cursor, (), scope, owner),
            events=(CurrentEventNode(event_ids[0], 0, 2, scope, owner),), topology_key=f'graph_{graph_index}',
            push=tuple((r['node_id'], push_function, gate, r['family_ordinal'], f"push.{r['call_id']}") for r in push_rows),
            memsets=memsets,
            skip_repeated_checks=__import__('os').environ.get('EMBER_GRAPH63_SKIP_SECTION_LIVE_CHECKS') == '1')
        return sections, (catalog, binding, gate, owner, push_function)
    push_nodes = []
    push_specs = []
    for row in push_rows:
        node_id = row['node_id']
        original = structure.nodes[node_id]
        variant = KernelVariant(
            push_function.binary_sha256, PUSH_SYMBOL,
            collective_abi_identity('push'))
        requirement = KernelRequirement(
            f'graph{graph_index}.current.push.node.{node_id}',
            (variant,) * 4, (), 'current-push-v1')
        registry.register(CurrentKernel(
            requirement.key, scope, variant,
            push_function.function_handle, push_function, (),
            requirement.compiler_identity))
        push_nodes.append(CurrentPushNode(
            node_id, requirement, push_function.binary,
            gate, row['family_ordinal'], f"push.{row['call_id']}", scope,
            original.launch, original.function_attributes))
        push_specs.append(PushCallNodeSpec(
            node_id, row['family_ordinal'], f"push.{row['call_id']}"))
    event_ids = [node.id for node in structure.nodes if node.kind in (3, 4)]
    if len(event_ids) != 1:
        raise ValueError('graph-63 event structure changed')
    output_view = TensorView(
        'output.logits', 0, (batch_size, 151936), (151936, 1), 'float32')
    cursor = REGION_BASE + ops.get_current_alloc_offset()
    graph = CurrentV2SingleGraph(
        structure, structure.structural_sha256, scope,
        catalog, registry,
        tuple(current_nodes + norm_nodes + attention_nodes +
              tail_nodes + tuple(push_nodes)),
        (CurrentEventNode(event_ids[0], 0, 2, scope, owner),),
        CurrentOutput(output_view, 6, 1, False, 151936 * batch_size, 4, scope, owner),
        (), CurrentAllocator(REGION_BASE, REGION_BYTES, cursor,
                             cursor, (), scope, owner),
        f'graph_{graph_index}', output_view,
        required_push_nodes=tuple(push_specs),
        memsets=memsets,
        so_sha256=(CURRENT_MEMSET_SO_SHA256 if graph_index == 56 or q
                   else CURRENT_OWNER_DEDUPED_SO_SHA256),
        expected_generator_count=0)
    stage('producer entered')
    sections = graph.produce()
    stage('sections produced')
    if len(sections.current_functions) != sum(node.kind == 0 for node in structure.nodes):
        raise ValueError('current graph-63 kernel function coverage changed')
    return sections, (catalog, binding, gate, owner, push_nodes)
