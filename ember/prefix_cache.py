"""Page-edge prefix tree; cached pages participate in the allocator refcounts.

Full-page edges can have children. A partial edge is terminal and may supply
part of the next request's tail page, which must be copied before any write.
Only completed GPU work is published. Nothing here is persisted across LOAD.
"""
from collections import OrderedDict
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

    def match(self, tokens):
        # Leave one token to run: KV alone does not contain next-token logits.
        limit = len(tokens) - 1
        node, blocks, matched = self.root, [], 0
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
            if child in self.leaves:
                self.leaves.move_to_end(child)
            if count != self.page_size:
                break
            node = child
        if matched:
            self.hits += 1
            self.hit_tokens += matched
        return matched, tuple(blocks)

    def publish(self, tokens, blocks):
        node = self.root
        for start in range(0, len(tokens), self.page_size):
            part = tuple(tokens[start:start + self.page_size])
            child = node.children.get(part)
            if child is None:
                child = PrefixNode(part, blocks[start // self.page_size], node)
                self.allocator.retain(child.block)
                node.children[part] = child
                self.leaves.pop(node, None)
                self.leaves[child] = None
            elif child in self.leaves:
                self.leaves.move_to_end(child)
            node = child

    def evict_one(self):
        if not self.leaves:
            return False
        node, _ = self.leaves.popitem(last=False)
        del node.parent.children[node.tokens]
        self.allocator.drop(node.block)
        if node.parent is not self.root and not node.parent.children:
            self.leaves[node.parent] = None
        self.evictions += 1
        return True

    def clear(self):
        while self.evict_one():
            pass
