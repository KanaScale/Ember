"""Trusted, process-local tickets for same-host, rank-preserving KV exchange.

No worker or tensor imports on the coordinator. Workers never receive
physical addresses from another process.
"""
from dataclasses import dataclass
from pathlib import Path
import tempfile


@dataclass(frozen=True)
class KVLayout:
    version: int
    identity: str
    ranks: int
    page: int
    page_bytes: int
    planes: tuple
    dtype: str

    @classmethod
    def of(cls,engine):
        c = engine.config
        if c.reclaim_windows:
            raise ValueError('full-history KV tickets cannot describe reclaimed window pages')
        if (engine._vision or engine._lora or engine._adapters or c.lora_graph or
                c.ep_attention_dp or engine.layout.private_rows or c.attention!='flashinfer'):
            raise ValueError('KV exchange requires a stable text model with shared page ownership')
        r = engine.rank_startup[0]
        g = r['compatibility']['kv_geometry']
        mla = r['stages'].get('mla')
        if mla:
            p = mla['layout']
            dims = (p['rank'],p.get('rope_storage') or p['rope_dim'])
        else:
            dims = (g['kv_heads']*g['head_dim'],)*2
        from hashlib import sha256
        import json
        root = Path(c.model).resolve()
        files = []
        for f in sorted(root.glob('*.safetensors')):
            stat = f.stat()
            files.append((f.name,stat.st_ino,stat.st_size,stat.st_mtime_ns))
        key = json.dumps((str(root),files,engine.identity,mla),sort_keys=True)
        return cls(1,sha256(key.encode()).hexdigest(),c.world_size,c.block_size,
                   r['kv_capacity']['bytes_per_block'],(g['layers'],*dims),c.kv_dtype or c.dtype)

    def nbytes(self,n):
        return ((n+self.page-1)//self.page)*self.page_bytes


class Staging:
    """Bounded directory reuse. A busy slot never stalls request admission."""
    def __init__(self,width=1):
        from queue import LifoQueue
        self.free = LifoQueue()
        for i in range(2*width):
            self.free.put((i,None,0))
        self.reuses = 0

    def take(self,size):
        from queue import Empty
        try:
            i,directory,old = self.free.get_nowait()
        except Empty:
            return None,None
        if directory is not None:
            if old==size:
                self.reuses += 1
            else:
                directory.cleanup()
                directory = None
        return i,directory

    def close(self):
        while not self.free.empty():
            _,directory,_ = self.free.get_nowait()
            if directory is not None:
                directory.cleanup()


class KVTicket:
    """The producer owns the allocation until the last synchronous import."""
    def __init__(self,layout,tokens,pool=None):
        self.layout,self.tokens = layout,tuple(tokens)
        self.size = layout.nbytes(len(tokens))
        self.pool = pool
        self.slot,directory = pool.take(self.size) if pool else (None,None)
        self.directory = directory or tempfile.TemporaryDirectory(prefix='ember-kv-',dir='/dev/shm')
        self.ready = False

    def check(self,layout):
        if not self.ready or self.layout!=layout:
            raise ValueError('incompatible or closed KV ticket')
        for i in range(layout.ranks):
            if (Path(self.directory.name)/str(i)).stat().st_size!=self.size:
                raise ValueError('incomplete KV ticket')

    def close(self):
        if self.directory is None:
            return
        if self.slot is not None and self.ready:
            self.pool.free.put((self.slot,self.directory,self.size))
        else:
            self.directory.cleanup()
            if self.slot is not None:
                self.pool.free.put((self.slot,None,0))
        self.directory = None
        self.ready = False

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()


def locate(scheduler,tokens):
    # A sentinel lets the tree return even the last computed token.
    n,blocks = scheduler.prefix.match(tuple(tokens)+(None,),record=False)
    return blocks if n==len(tokens) else ()


def _command(ticket,blocks,upload,defer):
    return dict(directory=ticket.directory.name,blocks=blocks,size=ticket.size,
                tokens=len(ticket.tokens),upload=upload,defer=defer,slot=ticket.slot)


def dispatch(engine,ticket,blocks,upload,*,defer=False):
    return engine._rpc('kv_move',**_command(ticket,blocks,upload,defer))


def dispatch_many(engine,rows,upload):
    if len(rows)==1:
        dispatch(engine,*rows[0],upload)
    else:
        engine._rpc('kv_move',batch=[_command(t,p,upload,False) for t,p in rows])


def ship(engine,keys,pool,release):
    # This runs on the scheduler thread. Release every source request even
    # if the client stopped after the first token or packing failed.
    layout = engine.kv_layout()
    rows = []
    try:
        for owner,tokens in keys:
            pages = engine.scheduler.blocks.blocks_for(owner)
            rows.append((KVTicket(layout,tokens,pool),pages))
        if rows:
            dispatch_many(engine,rows,False)
        for ticket,_ in rows:
            ticket.ready = True
        return [t for t,_ in rows]
    except BaseException:
        for ticket,_ in rows:
            ticket.close()
        raise
    finally:
        for owner in release:
            engine.scheduler.blocks.release(owner)


def export(engine,tokens,*,defer=False,pool=None):
    blocks = locate(engine.scheduler,tokens)
    if not blocks:
        return None
    ticket = KVTicket(engine.kv_layout(),tokens,pool)
    try:
        dispatch(engine,ticket,blocks,False,defer=defer)
        ticket.ready = not defer
        return ticket
    except BaseException:
        ticket.close()
        raise


def install(engine,ticket):
    ticket.check(engine.kv_layout())
    s = engine.scheduler
    if locate(s,ticket.tokens):
        return 0
    count = ticket.size//ticket.layout.page_bytes
    owner = object()
    while count>s.blocks.free_count:
        if not s._evict_prefix():
            return None
    blocks = s.blocks.reserve(owner,count)
    try:
        dispatch(engine,ticket,blocks,True)
        # No prefix becomes visible until every TP rank has finished its H2D.
        s.prefix.publish(ticket.tokens,blocks)
        return len(ticket.tokens)
    finally:
        s.blocks.release(owner)


def control(engine,op,args):
    if op=='kv_export':
        return export(engine,args['tokens'],pool=args.get('pool'))
    if op=='kv_install':
        return install(engine,args['ticket'])
    raise ValueError('unknown KV control operation')
