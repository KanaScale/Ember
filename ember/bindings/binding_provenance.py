"""Declared source lineage checks; independent I/O observation is still needed.

This validator does not authenticate a provider's claims. It rejects incomplete
or explicitly capture-backed inputs instead of treating a file suffix as proof.
"""
from dataclasses import dataclass

from .binding_identity import require_hash, require_text


@dataclass(frozen=True)
class SourceRecord:
    key: str
    kind: str
    sha256: str
    parents: tuple[str, ...] = ()
    rank: int | None = None


def validate_sources(records, roots, *, representative_rank, world_size):
    if (type(world_size) is not int or world_size < 1 or type(representative_rank) is not int
            or not 0 <= representative_rank < world_size):
        raise ValueError('invalid source group')
    allowed = {'representative_capture', 'public_recipe', 'model_weights',
               'current_resource', 'current_compilation', 'generated_binding'}
    entries = {}
    for item in records:
        if not isinstance(item, SourceRecord):
            raise ValueError('invalid source record')
        require_text(item.key, 'source key')
        require_hash(item.sha256, 'source hash')
        if item.key in entries or item.kind not in allowed:
            raise ValueError('duplicate, unknown or legacy capture source')
        if item.rank is not None and (type(item.rank) is not int or not 0 <= item.rank < world_size):
            raise ValueError('invalid source rank')
        if item.kind == 'representative_capture' and item.rank != representative_rank:
            raise ValueError('non-representative capture source')
        if item.kind in ('current_resource', 'current_compilation') and item.rank is None:
            raise ValueError('current resource/compilation requires rank')
        if not isinstance(item.parents, tuple) or len(set(item.parents)) != len(item.parents):
            raise ValueError('invalid source parents')
        for parent in item.parents:
            require_text(parent, 'parent source')
        entries[item.key] = item
    roots = tuple(roots)
    if not roots or len(set(roots)) != len(roots):
        raise ValueError('missing or duplicate source roots')
    visited, active = set(), set()

    def visit(key):
        if key in active:
            raise ValueError('cyclic source lineage')
        if key in visited:
            return
        if key not in entries:
            raise ValueError('missing source lineage')
        active.add(key)
        for parent in entries[key].parents:
            visit(parent)
        active.remove(key)
        visited.add(key)

    for root in roots:
        visit(root)
    if visited != set(entries):
        raise ValueError('unused source declarations conceal input ownership')
    return tuple(entries[key] for key in sorted(visited))
