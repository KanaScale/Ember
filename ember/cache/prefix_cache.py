"""Page-edge prefix tree; cached pages participate in the allocator refcounts.

Full-page edges can have children. A partial edge is terminal and may supply
part of the next request's tail page, which must be copied before any write.
Only completed GPU work is published. Nothing here is persisted across LOAD.
"""
from collections import OrderedDict, Counter
from dataclasses import dataclass, field


@dataclass(eq=False)
class PrefixNode:
    tokens: tuple = ()
    block: int = 0
    parent: object = None
    children: dict = field(default_factory=dict)


class PrefixCache:
    def __init__(self, allocator, page_size):
        self.allocator, self.page_size = allocator, page_size
        self.root = PrefixNode()
        self.leaves = OrderedDict()
        self.hits = self.hit_tokens = self.evictions = 0
        self.generation = 0
        self.groups = None
        self.leaf_candidates = False
        self.group_touched = {}
        self.clock = self.reclaimed_groups = 0

    def enable_group_reclamation(self):
        self.groups = {}

    def _group(self, block):
        return block // self.allocator.residency.blocks_per_group

    def match(self, tokens, *, after=0, record=True):
        # Leave one token to run: KV alone does not contain next-token logits.
        limit = len(tokens) - 1
        node, blocks, matched = self.root, [], 0
        if record and self.groups is not None:
            self.clock += 1
        while matched < limit:
            part = tuple(tokens[matched:matched + self.page_size])
            child = node.children.get(part)
            count = min(len(part), limit - matched) if child else 0
            if child is None:
                for candidate in node.children.values():
                    common = 0
                    for a, b in zip(part, candidate.tokens):
                        if a != b or common == limit - matched:
                            break
                        common += 1
                    if common > count:
                        child, count = candidate, common
            if not count:
                break
            blocks.append(child.block)
            matched += count
            if record and self.groups is not None:
                self.group_touched[self._group(child.block)] = self.clock
            if record and child in self.leaves:
                self.leaves.move_to_end(child)
            if count != self.page_size:
                break
            node = child
        if record and matched > after:
            self.hits += 1
            self.hit_tokens += matched - after
        return matched, tuple(blocks)

    def publish(self, tokens, blocks):
        node = self.root
        if self.groups is not None:
            self.clock += 1
        for start in range(0, len(tokens), self.page_size):
            part = tuple(tokens[start:start + self.page_size])
            child = node.children.get(part)
            if child is None:
                self.generation += 1
                child = PrefixNode(part, blocks[start // self.page_size], node)
                self.allocator.retain(child.block)
                node.children[part] = child
                self.leaves.pop(node, None)
                self.leaves[child] = None
                if self.groups is not None:
                    self.groups.setdefault(self._group(child.block),set()).add(child)
            elif child in self.leaves:
                self.leaves.move_to_end(child)
            node = child
            if self.groups is not None:
                self.group_touched[self._group(child.block)] = self.clock

    def evict_one(self):
        if not self.leaves:
            return False
        self._evict_leaf(next(iter(self.leaves)))
        return True

    def _evict_leaf(self, node):
        self.leaves.pop(node)
        del node.parent.children[node.tokens]
        self.allocator.drop(node.block)
        if node.parent is not self.root and not node.parent.children:
            self.leaves[node.parent] = None
        self.evictions += 1
        if self.groups is not None:
            group = self._group(node.block)
            self.groups[group].remove(node)
            if not self.groups[group]:
                del self.groups[group]
                del self.group_touched[group]

    def _candidate_groups(self):
        if not self.leaf_candidates:
            return self.groups.items()
        # A nonempty child-closed group contains a global leaf. Each live
        # page also needs at least one cache node before it can be released.
        tracker = self.allocator.residency
        groups = {n.block // tracker.blocks_per_group for n in self.leaves}
        return ((g, self.groups[g]) for g in groups if len(self.groups[g]) >= tracker.counts[g])

    def evict_physical_group(self):
        """Free a whole cold slab, preserving every request and copy-source pin."""
        best = None
        for group,nodes in self._candidate_groups():
            if not group or any(child not in nodes for n in nodes for child in n.children.values()):
                continue
            refs = Counter(n.block for n in nodes)
            if len(refs) != self.allocator.residency.counts[group]:
                continue  # Unpublished request pages also keep this slab resident.
            if any(self.allocator.references[b] != count for b,count in refs.items()):
                continue
            # Every candidate yields one slab. Prefer fewer lost pages and older content.
            score = (len(refs)/(self.clock-self.group_touched[group]+1),group)
            if best is None or score < best[0]:
                best = score,group
        if best is None:
            return False
        group = best[1]
        pending = [n for n in self.leaves if self._group(n.block)==group]
        while pending:
            node = pending.pop()
            parent = node.parent
            self._evict_leaf(node)
            if parent is not self.root and not parent.children and self._group(parent.block)==group:
                pending.append(parent)
        self.reclaimed_groups += 1
        return True

    def reclaim_to_groups(self, target):
        while self.allocator._free.live_groups > max(1,target):
            if not self.evict_physical_group() and not self.evict_one():
                break

    def discard_adapter(self, alias):
        """Retire this namespace bottom-up, using the normal group and pin accounting."""
        stack = [n for n in self.root.children.values()
                 if isinstance(n.tokens[0],tuple) and n.tokens[0][0]==alias]
        while stack:
            node = stack[-1]
            if node.children:
                stack.append(next(iter(node.children.values())))
            else:
                self._evict_leaf(stack.pop())

    def clear(self):
        while self.evict_one():
            pass
