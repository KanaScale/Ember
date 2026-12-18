"""Rank-local shared memory DMA. Imported only on a transfer RPC."""
import os
from pathlib import Path
import torch


def planes(cache):
    if hasattr(cache,'latent'):
        data = cache.latent,cache.rope
    else:
        data = cache.key,cache.value
    g = cache.geometry
    for t in data:
        # Never flatten a non-contiguous layer span: it can contain unmapped VA.
        pages = t if hasattr(cache,'latent') and t.ndim==4 else t.unflatten(1,(g.blocks,g.block_size))
        yield pages.view(torch.uint8)


def pack(cache,ids,valid):
    output = []
    for t in planes(cache):
        part = t.index_select(1,ids)
        if valid:
            part[:,-1,valid:].zero_()
        output.append(part)
    return output


class Port:
    """One outgoing DMA per rank. The independent snapshot owns its data."""
    def __init__(self):
        from cuda.bindings import driver
        self.driver = driver
        self.stream = torch.cuda.Stream()
        self.pending = None
        self.slots = {}

    def close(self):
        self.finish()
        for _,host in self.slots.values():
            self._unpin(host)
        self.slots.clear()

    def finish(self):
        if self.pending is not None:
            event,host = self.pending
            try:
                event.synchronize()
            finally:
                self.pending = None
                self._unpin(host)

    def _unpin(self,host):
        status, = self.driver.cuMemHostUnregister(host.data_ptr())
        if int(status):
            raise RuntimeError(f'KV host unregistration failed: {status}')

    def move(self,cache,rank,command,stream):
        self.finish()
        path = Path(command['directory'])/str(rank)
        size = command['size']
        upload = command['upload']
        slot = command.get('slot')
        if slot is not None:
            previous = self.slots.get(slot)
            if previous and previous[0]==path:
                return self._staged_copy(cache,command,stream,previous[1],size,upload)
            if previous:
                self._unpin(self.slots.pop(slot)[1])
        if not upload:
            with path.open('xb') as f:
                os.posix_fallocate(f.fileno(),0,size)
        host = torch.from_file(str(path),shared=True,size=size,dtype=torch.uint8)
        status, = self.driver.cuMemHostRegister(host.data_ptr(),size,0)
        if int(status):
            raise RuntimeError(f'KV host registration failed: {status}')
        if slot is not None:
            self.slots[slot] = path,host
            return self._staged_copy(cache,command,stream,host,size,upload)
        try:
            self._copy(cache,command,stream,host,size,upload)
        except BaseException:
            self.stream.synchronize()
            self._unpin(host)
            raise
        self.pending = self.stream.record_event(),host
        if command['defer']:
            # Source pages can be recycled after the independent snapshot.
            stream.synchronize()
        else:
            self.finish()
        return size

    def _staged_copy(self,cache,command,stream,host,size,upload):
        try:
            self._copy(cache,command,stream,host,size,upload)
        finally:
            self.stream.synchronize()
        return size

    def _copy(self,cache,command,stream,host,size,upload):
        blocks = command['blocks']
        with torch.inference_mode(),torch.cuda.stream(stream):
            ids = torch.tensor(blocks,device=cache.key.device,dtype=torch.long)
            if not upload:
                parts = pack(cache,ids,command['tokens']%cache.geometry.block_size)
            self.stream.wait_stream(stream)
            ids.record_stream(self.stream)
        offset = 0
        with torch.inference_mode(),torch.cuda.stream(self.stream):
            for t in (planes(cache) if upload else parts):
                n = t.numel()//t.shape[1]*len(blocks)
                view = host[offset:offset+n]
                if upload:
                    shape = (t.shape[0],len(blocks),*t.shape[2:])
                    t.index_copy_(1,ids,view.view(shape).to(t.device,non_blocking=True))
                else:
                    view.view_as(t).copy_(t,non_blocking=True)
                    t.record_stream(self.stream)
                offset += n
            assert offset==size
