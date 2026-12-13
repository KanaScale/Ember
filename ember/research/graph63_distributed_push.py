"""Distributed push preflight for one disposable TP4 graph-63 build.

Each rank keeps its own communicator and packed parameters. The CPU process
group exchanges only recipe and epoch attestations before graph construction;
the local owner is rechecked whenever its bytes are consumed. This is scoped
to the isolated no-request experiment, not a serving mutation lock.
"""
from __future__ import annotations

import hashlib
import json

from ember.bindings.binding_identity import BindingScope, require_hash
from ember.bindings.collective_binding import CollectiveBinding


class DistributedPushReady:
    def __init__(self, scope: BindingScope, binding: CollectiveBinding,
                 workspace, *, template_identity: str, process_group,
                 call_nbytes: int = 10240):
        require_hash(template_identity, 'shared graph template')
        scope.validate()
        if (scope.world_size != 4 or not binding.ready
                or binding.comm.scope != scope
                or len(binding.recipes) != 129
                or workspace.scope != scope
                or workspace.owner is not binding.comm.owner):
            raise ValueError('incomplete local graph-63 push preparation')
        self.scope = scope
        self.binding = binding
        self.workspace = workspace
        self.template_identity = template_identity
        self.process_group = process_group
        self._recipes = tuple((row.sequence, row.call_id, row.algorithm,
                               row.nbytes) for row in binding.recipes)
        if call_nbytes not in range(10240, 389121, 10240) or self._recipes != tuple((i, row[1], 'push', call_nbytes)
                                   for i, row in enumerate(self._recipes)):
            raise ValueError('graph-63 push recipe sequence changed')
        self._phase = workspace.phase
        self._packed = tuple(binding.pack(row.call_id)
                             for row in binding.recipes)
        self._identity = hashlib.sha256(json.dumps(
            (template_identity, scope.group, scope.generation,
             scope.compatibility, self._recipes, self._phase),
            separators=(',', ':')).encode()).hexdigest()
        self._ready = False

    def preflight(self):
        import torch.distributed as dist

        self.require_local(full=True)
        peers = [None] * 4
        dist.all_gather_object(
            peers, (self.scope.rank, self._identity),
            group=self.process_group)
        if (set(rank for rank, _ in peers) != set(range(4))
                or any(identity != self._identity for _, identity in peers)):
            raise ValueError('TP4 push recipe/phase attestations disagree')
        self._ready = True
        return self

    def require_local(self, *, full=False):
        self.scope.require_same(self.binding.comm.scope)
        self.binding.catalog.require_live(self.scope)
        self.binding.comm.require_live()
        self.workspace.owner.require_live(self.scope)
        if (not self.binding.ready or self.workspace.phase != self._phase
                or len(self.binding.recipes) != 129
                or tuple((row.sequence, row.call_id, row.algorithm, row.nbytes)
                         for row in self.binding.recipes) != self._recipes):
            raise ValueError('current local push owner or sequence changed')
        if full:
            for row, packed in zip(self.binding.recipes, self._packed):
                if self.binding.pack(row.call_id) != packed:
                    raise ValueError('current local push parameters changed')

    def current_scope(self, rank: int):
        if not self._ready or rank != self.scope.rank:
            raise ValueError('distributed push gate not ready for this rank')
        self.require_local()
        return self.scope

    def current_packed(self, rank: int, sequence: int, call_id: str):
        self.current_scope(rank)
        if (type(sequence) is not int or not 0 <= sequence < 129
                or self._recipes[sequence][1] != call_id):
            raise ValueError('distributed push call mapping changed')
        current = self.binding.pack(call_id)
        if current != self._packed[sequence]:
            raise ValueError('current local push parameters changed')
        return current

    def current_batch(self, rank: int, calls):
        """Consume the complete immutable packet snapshot under one owner check."""
        self.current_scope(rank)
        if tuple(calls) != tuple((row[0], row[1]) for row in self._recipes):
            raise ValueError('distributed push batch mapping changed')
        self.require_local(full=True)
        return self._packed
