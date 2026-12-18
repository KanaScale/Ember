"""A bounded host prefix tier for a single scheduler. All mutation is serialized."""
from collections import OrderedDict
from .transfer import export,install,locate


class HostPrefix:
    external = None
    spilling = False

    def __init__(self,engine,mib):
        self.engine = engine
        self.layout = engine.kv_layout()
        self.limit = mib*1024**2
        if type(mib) is not int or self.limit<2*self.layout.page_bytes*self.layout.ranks:
            raise ValueError('host budget cannot hold two pages across all ranks')
        self.entries = OrderedDict()
        self.waiting = OrderedDict()
        self.pending = None
        self.used = self.writes = self.evictions = self.hits = self.hit_tokens = 0
        self.bypassed = 0

    def admit(self,request):
        # Reuse evidence comes from the live prefix tree, not a second
        # unbounded history. A hit on a conversation can admit just its stem.
        tokens = request.cache_prompt
        page = self.layout.page
        # A single page cannot amortize registration and the rank fence.
        if len(tokens)<2*page:
            return
        node = self.engine.scheduler.prefix.root
        n = 0
        while n+page<=len(tokens):
            node = node.children.get(tuple(tokens[n:n+page]))
            if node is None:
                break
            n += page
        if n>=2*page:
            request.host_rows = n
        if self.pending or self.entries:
            self.restore(tokens)

    def remember(self,request):
        if request.adapter is not None:
            return
        tokens = request.cache_prompt
        n = getattr(request,'host_rows',0)
        if not n:
            self.bypassed += 1
            return
        size = self.layout.nbytes(n)*self.layout.ranks
        if size<=self.limit or (self.external and size<=self.external.limit):
            key = tokens[:n]
            if key in self.entries:
                self.entries.move_to_end(key)
            elif self.pending is None or key!=self.pending.tokens:
                self.waiting[key] = None

    def finish(self):
        if self.pending is not None:
            self.engine._rpc('kv_finish')
            item,self.pending = self.pending,None
            item.ready = True
            if self.spilling:
                self.spilling = False
                self.external.write(item)
            else:
                self.entries[item.tokens] = item
                self.writes += 1

    def advance(self,*,flush=False):
        # D2H starts after a private device snapshot. Its copy stream can
        # run during unrelated computation. Never reuse an unfinished slot.
        self.finish()
        while self.waiting:
            key,_ = self.waiting.popitem(last=False)
            if key in self.entries or not locate(self.engine.scheduler,key):
                continue
            size = self.layout.nbytes(len(key))*self.layout.ranks
            if size>self.limit:
                if self.external.reserve(size):
                    self.pending = export(self.engine,key,defer=True)
                    self.spilling = True
                    if not flush:
                        break
                    self.finish()
                continue
            while self.used+size>self.limit:
                _,victim = self.entries.popitem(last=False)
                self.used -= victim.size*self.layout.ranks
                if self.external and self.external.reserve(victim.size*self.layout.ranks):
                    self.external.write(victim)
                else:
                    victim.close()
                self.evictions += 1
            self.pending = export(self.engine,key,defer=True)
            self.used += size
            if not flush:
                break
            self.finish()

    def restore(self,tokens):
        self.finish()
        key = max((k for k in self.entries if len(k)<=len(tokens)
                   and k==tokens[:len(k)]),key=len,default=None)
        if not key or locate(self.engine.scheduler,key):
            return 0
        self.entries.move_to_end(key)
        count = install(self.engine,self.entries[key])
        if count:
            self.hits += 1
            self.hit_tokens += count
        return count or 0

    def stats(self):
        return dict(external=self.external.report() if self.external else None,
                    bytes=self.used,limit=self.limit,entries=len(self.entries),writes=self.writes,
                    hits=self.hits,hit_tokens=self.hit_tokens,evictions=self.evictions,bypassed=self.bypassed)

    def close(self):
        if self.external:
            self.external.io.shutdown(wait=True)
        for ticket in self.entries.values():
            ticket.close()
        if self.pending:
            self.pending.close()
        self.entries.clear()
        self.waiting.clear()
        self.pending = None
        self.used = 0
