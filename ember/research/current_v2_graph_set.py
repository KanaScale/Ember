"""One rank's current v2 graphs produced from one prepared resource context.

Every graph still supplies its own current node, output, plan and communication
bindings. This class only shares the already materialized catalog and function
registry; it never infers a graph's parameters from another graph or an archive.
"""
from __future__ import annotations

from dataclasses import dataclass

from ember.bindings.binding_identity import BindingScope
from .current_v2_sections import CurrentV2SingleGraph, ValidatedCurrentV2Sections
from .kernel_registry import KernelRegistry
from ember.resources.resource_manifest import ResourceCatalog


@dataclass(frozen=True)
class CurrentBucketGraph:
    batch_size: int
    graph: CurrentV2SingleGraph


@dataclass(frozen=True)
class ValidatedCurrentV2GraphSet:
    scope: BindingScope
    buckets: tuple[tuple[int, ValidatedCurrentV2Sections], ...]
    plans: tuple[CurrentBucketGraph, ...]  # retain per-graph owners until drain

    def require_live(self) -> None:
        self.scope.validate()
        for batch_size, sections in self.buckets:
            if type(batch_size) is not int or batch_size <= 0:
                raise ValueError('invalid current batch size')
            self.scope.require_same(sections.scope)
            sections.require_live()

    def for_batch(self, batch_size: int) -> ValidatedCurrentV2Sections:
        for size, sections in self.buckets:
            if size == batch_size:
                return sections
        raise ValueError(f'unprepared current batch {batch_size}')


@dataclass(frozen=True)
class CurrentV2GraphSet:
    scope: BindingScope
    catalog: ResourceCatalog
    registry: KernelRegistry
    buckets: tuple[CurrentBucketGraph, ...]
    expected_batches: tuple[int, ...]

    def produce(self) -> ValidatedCurrentV2GraphSet:
        """Produce all requested images before publishing a graph-set owner."""
        self.scope.validate()
        self.catalog.require_live(self.scope)
        self.registry.require_live(self.scope)
        if (not isinstance(self.buckets, tuple) or not self.buckets
                or not isinstance(self.expected_batches, tuple)
                or not self.expected_batches
                or any(type(size) is not int or size <= 0
                       for size in self.expected_batches)
                or len(set(self.expected_batches)) != len(self.expected_batches)):
            raise ValueError('invalid expected current graph set')
        observed = set()
        keys = set()
        for bucket in self.buckets:
            if not isinstance(bucket, CurrentBucketGraph):
                raise ValueError('invalid current bucket graph')
            graph = bucket.graph
            if (type(bucket.batch_size) is not int or bucket.batch_size <= 0
                    or bucket.batch_size in observed
                    or not isinstance(graph, CurrentV2SingleGraph)
                    or graph.scope != self.scope
                    or graph.catalog is not self.catalog
                    or graph.registry is not self.registry
                    or graph.topology_key in keys):
                raise ValueError('duplicate or foreign current bucket graph')
            observed.add(bucket.batch_size)
            keys.add(graph.topology_key)
        if observed != set(self.expected_batches):
            raise ValueError('missing or extra current bucket graph')
        produced = tuple((bucket.batch_size, bucket.graph.produce())
                         for bucket in self.buckets)
        result = ValidatedCurrentV2GraphSet(self.scope, produced, self.buckets)
        result.require_live()
        return result
