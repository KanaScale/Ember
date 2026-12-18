"""Read-only estimates. The selected scheduler always revalidates prefix hits."""


def cached_tokens(scheduler,tokens,alias=None):
    if not tokens:
        return 0
    page = scheduler.block_size
    node = scheduler.prefix.root
    end = 0
    # Never walk a mutating child collection. Edges are immutable; a stale
    # local reference can change a routing estimate, never page ownership.
    while end+page<len(tokens):
        part = tuple(tokens[end:end+page])
        if not end and alias is not None:
            part = ((alias,part[0]),)+part[1:]
        node = node.children.get(part)
        if node is None:
            break
        end += page
    saved = getattr(scheduler.prefix,'saved',None)
    if saved is not None:
        # Only a prefix with a matching recurrent checkpoint can be resumed.
        return max((len(k) for k in tuple(saved) if len(k)<=end and tuple(tokens[:len(k)])==k),default=0)
    return end


class CacheRouter:
    def __init__(self,width):
        self.chosen = [0]*width
        self.hits = [0]*width
        self.work = [0]*width

    def select(self,pool,available,tokens,output,alias):
        def cost(i):
            s = pool.replicas[i].scheduler
            hit = cached_tokens(s,tokens,alias)
            remaining = len(tokens)-hit
            pages = (remaining+output+s.block_size-1)//s.block_size
            pressure = max(0,pages-s.blocks.free_count)*s.block_size
            # Charge uncached rows and outstanding generation. A sufficiently
            # long queue can outweigh affinity even with an exact prefix.
            return (self.work[i]+remaining+pressure,pool._pending[i],
                    (i-pool._next)%pool.dp_size),hit
        (_,hit),index = min((cost(i),i) for i in available)
        charge = len(tokens)-hit+output
        self.chosen[index] += 1
        self.hits[index] += hit
        self.work[index] += charge
        return index,charge

    def report(self):
        return dict(requests=list(self.chosen),estimated_cached_tokens=list(self.hits),
                    outstanding_tokens=list(self.work))
