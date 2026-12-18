"""A versioned, local, whole-page KV store. Only loaded by explicit cache users."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import os
import tempfile
import threading
from time import monotonic
from .transfer import KVTicket


def keys(layout, version, tokens):
    # Digest every complete page boundary in one pass, with no raw prompt on disk.
    seed = json.dumps([asdict(layout),version],sort_keys=True,separators=(',',':')).encode()
    h = sha256(seed)
    for end in range(layout.page,len(tokens)+1,layout.page):
        h.update(json.dumps(tokens[end-layout.page:end],separators=(',',':')).encode())
        yield end,h.hexdigest()


class FileStore:
    """publish(ticket,version) and read(layout,version,tokens,limit) form the backend interface."""
    def __init__(self,root,*,capacity_bytes=None):
        if capacity_bytes is not None and (type(capacity_bytes) is not int or capacity_bytes<=0):
            raise ValueError('expected a positive disk capacity')
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.capacity=capacity_bytes
        self.evictions=self.rejected=0
        if self.capacity:
            self._commit(None,None)

    def _commit(self,tmp,target):
        # Serialize writers only. Existing readers keep their open inode.
        import fcntl
        with (self.root/'.ember.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            entries=[]
            for path in self.root.glob('*.kv'):
                if path==target or len(path.stem)!=64 or path.is_symlink():
                    continue
                try:
                    with path.open('rb') as f:
                        if f.read(32).hex()!=path.stem:
                            continue
                        st=os.fstat(f.fileno())
                except (FileNotFoundError,IsADirectoryError):
                    continue
                entries.append((st.st_mtime_ns,path,st.st_size))
            used=sum(s for _,_,s in entries)+(os.stat(tmp).st_size if tmp else 0)
            for _,path,size in sorted(entries):
                if used<=self.capacity:
                    break
                path.unlink()
                used-=size
                self.evictions+=1
            if tmp:
                os.replace(tmp,target)

    def candidate(self,layout,version,tokens,limit):
        for n,key in reversed(list(keys(layout,version,tokens))):
            if layout.nbytes(n)*layout.ranks<=limit and (self.root/(key+'.kv')).is_file():
                return n
        return 0

    def publish(self,ticket,version):
        layout=ticket.layout
        ticket.check(layout)
        if not ticket.tokens or len(ticket.tokens)%layout.page:
            raise ValueError('only complete KV pages can be persisted')
        n,key=list(keys(layout,version,ticket.tokens))[-1]
        if self.capacity and 32+(ticket.size+32)*layout.ranks>self.capacity:
            self.rejected+=1
            return 0
        # A single inode holds every rank followed by the checksums. Readers
        # see either the previous complete inode or the newly published one.
        tmp=tempfile.NamedTemporaryFile(dir=self.root,delete=False)
        try:
            with tmp:
                tmp.write(bytes.fromhex(key))
                for i in range(layout.ranks):
                    digest=sha256()
                    with (Path(ticket.directory.name)/str(i)).open('rb') as f:
                        while data:=f.read(1<<20):
                            digest.update(data)
                            tmp.write(data)
                    tmp.write(digest.digest())
                tmp.flush()
                os.fsync(tmp.fileno())
            target=self.root/(key+'.kv')
            if self.capacity:
                self._commit(tmp.name,target)
            else:
                os.replace(tmp.name,target)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        return n

    def read(self,layout,version,tokens,limit):
        for n,key in reversed(list(keys(layout,version,tokens))):
            size=layout.nbytes(n)
            if size*layout.ranks>limit:
                continue
            try:
                f=(self.root/(key+'.kv')).open('rb')
            except FileNotFoundError:
                continue
            with f:
                if (os.fstat(f.fileno()).st_size!=32+(size+32)*layout.ranks or
                        f.read(32)!=bytes.fromhex(key)):
                    return None
                ticket=KVTicket(layout,tokens[:n])
                try:
                    for i in range(layout.ranks):
                        digest=sha256()
                        remaining=size
                        with (Path(ticket.directory.name)/str(i)).open('xb') as dst:
                            while remaining:
                                data=f.read(min(1<<20,remaining))
                                if not data:
                                    return None
                                remaining-=len(data)
                                digest.update(data)
                                dst.write(data)
                        if f.read(32)!=digest.digest():
                            return None
                    if self.capacity:
                        os.utime(f.fileno(),None)
                    ticket.ready=True
                    return ticket
                finally:
                    if not ticket.ready:
                        ticket.close()
        return None


class ExternalPrefix:
    """One bounded, separately accounted D2H or IO ticket per replica."""
    def __init__(self,engine,store,version,mib):
        if type(mib) is not int or mib<1 or not isinstance(version,str) or not version:
            raise ValueError('expected a positive staging limit and release ID')
        self.engine,self.store,self.version=engine,store,version
        self.layout=engine.kv_layout()
        self.limit=mib*1024**2
        self.busy=threading.Lock()
        self.io=ThreadPoolExecutor(1,thread_name_prefix='ember-prefix')
        self.costs={}
        self.decisions={'read':0,'recompute':0,'unknown':0}
        self.writes=self.hits=self.misses=self.errors=self.skips=self.peak=0

    def reserve(self,size):
        if size>self.limit or not self.busy.acquire(False):
            self.skips+=1
            return False
        self.peak=max(self.peak,size)
        return True

    def write(self,ticket):
        def work():
            try:
                if self.store.publish(ticket,self.version)!=0:
                    self.writes+=1
            except Exception:
                self.errors+=1
            finally:
                ticket.close()
                self.busy.release()
        self.io.submit(work)

    def prefer_read(self,n,total,recompute_ms,lead_ms):
        estimate=self.costs.get(n)
        if estimate is None:
            self.decisions['unknown']+=1
            return False
        # Charge only the part of recompute that a shorter hit can avoid.
        read=max(0.,estimate-lead_ms)<recompute_ms*n/total
        self.decisions['read' if read else 'recompute']+=1
        return read

    def prefetch(self,tokens,future,*,recompute_ms=None,lead_ms=0):
        if not self.busy.acquire(False):
            self.skips+=1
            future.set_result(0)
            return
        def work():
            ticket=None
            started=monotonic()
            try:
                if recompute_ms is not None:
                    n=self.store.candidate(self.layout,self.version,tokens,self.limit)
                    if not n or not self.prefer_read(n,len(tokens),recompute_ms,lead_ms):
                        self.busy.release()
                        future.set_result(0)
                        return
                    tokens_to_read=tokens[:n]
                else:
                    tokens_to_read=tokens
                ticket=self.store.read(self.layout,self.version,tokens_to_read,self.limit)
                if ticket is not None:
                    ticket.check(self.layout)
                    size=ticket.size*self.layout.ranks
                    if recompute_ms is not None and len(ticket.tokens)!=n:
                        raise ValueError('external candidate changed during prefetch')
                    n=len(ticket.tokens)
                    if (not n or n%self.layout.page or ticket.tokens!=tokens[:n] or size>self.limit):
                        raise ValueError('bad external ticket')
                    self.peak=max(self.peak,size)
                    # Hand back to the scheduler. IO threads never allocate device
                    # pages, touch rank pipes, or wait on an idle engine.
                    queued=self.engine._control_async('kv_external',source=self,ticket=ticket)
                    def complete(ack):
                        ticket.close()
                        try:
                            count=ack.result()
                        except Exception as exc:
                            self.busy.release()
                            future.set_exception(exc)
                        else:
                            if count:
                                ms=(monotonic()-started)*1000
                                self.costs[n]=.75*self.costs.get(n,ms)+.25*ms
                                self.hits+=1
                            self.busy.release()
                            future.set_result(count)
                    queued.add_done_callback(complete)
                    return
            except Exception:
                self.errors+=1
                if ticket is not None:
                    ticket.close()
            self.misses+=1
            self.busy.release()
            future.set_result(0)
        self.io.submit(work)

    def report(self):
        return dict(version=self.version,restore_ms=self.costs.copy(),decisions=self.decisions.copy(),
                    evictions=getattr(self.store,'evictions',0),rejected=getattr(self.store,'rejected',0),
                    capacity=getattr(self.store,'capacity',None),writes=self.writes,hits=self.hits,misses=self.misses,
                    errors=self.errors,skips=self.skips,peak_bytes=self.peak,limit=self.limit)
