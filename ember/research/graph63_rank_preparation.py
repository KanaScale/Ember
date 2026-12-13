"""Explicit Framework-to-Runtime preparation for one rank's graph 63.

Framework supplies live model owners, a mutation-blocking pin, and current
kernel/communication/metadata providers. Runtime emits only a fully checked
in-memory v2 graph; missing providers fail before publication. No rank archive
or capture path is accepted here.
"""
from __future__ import annotations

from dataclasses import dataclass

from ember.bindings.binding_identity import BindingScope
from .current_v2_sections import (
    CurrentOutput, CurrentV2SingleGraph, ValidatedCurrentV2Sections,
    QUALIFIED_V2_SO_SHA256,
)
from ember.bindings.gemm_calls import TensorView
from .graph63_framework_resources import (
    Graph63FrameworkResources, build_graph63_framework_resources,
)
from .kernel_registry import KernelRegistry
from .representative_graph_source import RepresentativeGraphStructure


@dataclass(frozen=True)
class PreparedGraph63Rank:
    """Keep current Framework tensors alive beside Runtime's checked sections.

    The caller must keep this object and all external owners alive until native
    graph use has drained. ``close`` only releases host tensor catalog leases;
    it does not synchronize CUDA or close external kernel/communicator owners.
    """

    scope: BindingScope
    resources: Graph63FrameworkResources
    sections: ValidatedCurrentV2Sections

    def require_live(self) -> None:
        self.resources.require_live(self.scope)
        self.sections.require_live()

    def close(self) -> None:
        self.resources.close()


def prepare_graph63_rank(scope: BindingScope, *, runner, decode_owner, pin,
                         weight_names, structure: RepresentativeGraphStructure,
                         registry: KernelRegistry, kernels: tuple,
                         events: tuple, generators: tuple, allocator,
                         required_output_view: TensorView,
                         required_push_nodes: tuple = (),
                         topology_key: str = 'graph_63',
                         device: str | None = None,
                         native_so_sha256: str = QUALIFIED_V2_SO_SHA256) -> PreparedGraph63Rank:
    """Prepare this rank from current owners; require a complete current graph.

    The public representative structure contains no rank-local captured bytes.
    ``kernels`` and metadata must come from current Framework/Runtime providers.
    All graph-63 nodes and fields are required by ``CurrentV2SingleGraph``.
    """
    if not isinstance(structure, RepresentativeGraphStructure):
        raise ValueError('representative structure required')
    if not isinstance(registry, KernelRegistry):
        raise ValueError('current kernel registry required')
    if not isinstance(required_output_view, TensorView):
        raise ValueError('independent graph output schema required')
    resources = build_graph63_framework_resources(
        scope, runner=runner, decode_owner=decode_owner, pin=pin,
        weight_names=weight_names, device=device,
    )
    try:
        resources.require_live(scope)
        current_output = CurrentOutput(
            resources.output_view(scope), 6, 1, False, 151936, 4,
            scope, resources,
        )
        graph = CurrentV2SingleGraph(
            structure, structure.structural_sha256, scope,
            resources.catalog, registry, kernels, events, current_output,
            generators, allocator, topology_key, required_output_view,
            required_push_nodes=required_push_nodes,
            so_sha256=native_so_sha256,
        )
        sections = graph.produce()
        result = PreparedGraph63Rank(scope, resources, sections)
        result.require_live()
        return result
    except BaseException:
        resources.close()
        raise
