"""Hybrid tensor parallel execution. One scheduler owns all rank slot transitions."""
from dataclasses import replace
from pathlib import Path
import os
import tempfile
import traceback
from time import perf_counter

from ember.cache.recurrent import RecurrentState, RecurrentPlan
from ember.distributed.engine import _WorkerGroup
from ember.scheduling.recurrent import RecurrentScheduler


class SlotOwner(RecurrentState):
    def __init__(self, plan):
        self._init_slots(plan)
        self.ops = []

    def _copy(self,dest,src):
        self.ops.append((dest,src))

    def _zero(self,slot):
        self.ops.append((slot,None))


class HybridGroup(_WorkerGroup):
    mtp = draws = None
    def __init__(self,c,codec,marks,*,devices=None):
        self._temporary = tempfile.TemporaryDirectory(prefix='ember-hybrid-')
        self.log_dir = Path(self._temporary.name)
        self.devices = tuple(devices) if devices is not None else tuple(os.environ.get('CUDA_VISIBLE_DEVICES',','.join(map(str,range(c.tp_size)))).split(','))[:c.tp_size]
        if len(self.devices)!=c.tp_size or not all(self.devices) or len(set(self.devices))!=c.tp_size:
            raise ValueError('insufficient hybrid TP devices')
        self._logs,self._processes,self._connections = [],[],[]
        self.copies = ()
        self.state = SlotOwner(RecurrentPlan.from_config(codec.cfg,c.max_batch,c.checkpoints,
                                                        tp=c.tp_size,dtype=c.dtype))
        self.scheduler = RecurrentScheduler(self.state,max_batch=c.max_batch,max_context=c.max_context,
                                            block_size=c.block_size,num_blocks=c.num_blocks)
        try:
            marks['spawn'] = perf_counter()
            address = self._spawn_workers(c.mode,c.tp_size,180,module='ember.distributed.hybrid_group')
            self._send_all((c,codec.cfg,address))
            marks['sent'] = perf_counter()
            if codec.deferred:
                codec.materialize(Path(c.model))
            marks['codec'] = perf_counter()
            self.ranks = self._receive_all(240)
            marks['ready'] = perf_counter()
            self.counters = {}
            if c.mtp:
                from .draft_group import DraftGroup
                self.mtp = DraftGroup(self,c.max_batch)
        except BaseException:
            for log in self.log_dir.glob('*.log'):
                print(log.read_text(errors='replace')[-1200:],flush=True)
            self.shutdown(False)
            raise

    def call(self,op,payload,*,peers=None):
        s = self.state
        if peers is None:
            self._send_all((op,payload,s.ops,self.copies,s.live,s.position,self.draws))
        else:
            for rank,conn in enumerate(self._connections):
                conn.send((op,peers if rank else payload,s.ops,self.copies,s.live,s.position,self.draws))
        s.ops.clear()
        self.copies = ()
        replies = self._receive_all(90)
        if op=='probe':
            return replies[0]['result']
        if op=='images':
            return [r['result'] for r in replies]
        if (self.draws is None or op in ('advance','drop','visual')) and any(r['result']!=replies[0]['result'] for r in replies[1:]):
            raise RuntimeError('hybrid rank outputs disagree')
        self.counters = replies[0]['buckets']
        return replies[0]['result']

    def decode_batch(self,tasks,offsets):
        if not tasks:
            return {}
        result = self.call('decode',(tasks,offsets))
        for t in tasks:
            self.state.position[t.request_id] += 1
        return result

    def visual_chunk(self,chunk,image):
        token,position=self.call('visual',(chunk,id(image)))
        self.state.position[chunk.request_id]+=len(chunk.token_ids)
        if self.state.position[chunk.request_id]!=position:
            raise RuntimeError('image position mismatch')
        return token

    def prefill(self,chunk):
        result = self.call('prefill',chunk)
        self.state.position[chunk.request_id] += len(chunk.token_ids)
        return result

    def shutdown(self,graceful):
        try:
            if graceful:
                self._send_all(None)
                self._receive_all(30)
                for p in self._processes:
                    p.wait(timeout=15)
        finally:
            self._stop_workers()
            self._temporary.cleanup()


def probe(e,ids):
    """Idle, before the first request. Use the same weights and local attention heads."""
    import torch
    m = e.model
    s = RecurrentState(m.plan,m.embed.device)
    s.acquire(0)
    tokens = torch.tensor(ids,device=m.embed.device)
    slots = torch.arange(len(ids),device=tokens.device)+e.cache.geometry.block_size
    # Match the bounded communication workspace used by the prefill buckets.
    for start in range(0,len(ids),e.layout['max_chunk']):
        end = start+e.layout['max_chunk']
        logits = m.forward_chunk(0,tokens[start:end],slots[start:end],slots[:start],e.cache,s)
    return logits.float().cpu().numpy()


def serve(conn,rank):
    from types import SimpleNamespace
    from datetime import timedelta
    from .text_worker import _start
    c,cfg,address = conn.recv()
    marks = dict(received=perf_counter())
    import torch
    import torch.distributed as dist
    marks["imported"] = perf_counter()
    torch.cuda.set_device(rank)
    marks["device"] = perf_counter()
    dist.init_process_group('gloo',init_method=address,world_size=c.tp_size,rank=rank,
                            timeout=timedelta(seconds=120))
    if c.archive:
        c = replace(c,archive=str(Path(c.archive)/f'rank_{rank}'))
    marks['gloo'] = perf_counter()
    e,_ = _start(c,SimpleNamespace(cfg=cfg),rank,marks)
    if c.vision_cache_mib is not None:
        from .visual_group import RankVision
        vision=RankVision(c,e,rank)
    marks['restored'] = perf_counter()
    dist.barrier()
    marks['barrier'] = perf_counter()
    conn.send(dict(marks=marks,ready=True,rank=rank,captures=e.graphs.capture_calls,keys=sorted(e.graphs.entries),
                   weights=sum(t.nbytes for t in e.model.weights.values()),
                   history=e.state.history.nbytes,matrix=e.state.matrix.nbytes,
                   kv=e.cache.key.nbytes+e.cache.value.nbytes))
    if e.mtp:
        from .draft_group import RankDraft
        draft=RankDraft(e.mtp)
    with torch.inference_mode():
        while (cmd:=conn.recv()) is not None:
            op,payload,ops,copies,e.state.live,e.state.position,e.draws = cmd
            for dest,src in ops:
                if src is None:
                    e.state._zero(dest)
                else:
                    e.state._copy(dest,src)
            e.cache.copy_pages(copies)
            if op=='advance':
                result = draft.advance(payload)
            elif op=='drop':
                result = draft.release(payload)
            elif op=='decode':
                result = e.decode_batch(*payload)
            elif op=='images':
                result=vision.bind(payload)
            elif op=='release_image':
                result=vision.release(payload)
            elif op=='visual':
                result=vision.chunk(*payload)
            elif op=='prefill':
                result = e.prefill(payload)
            else:
                result = probe(e,payload)
            conn.send(dict(result=result,buckets=e.graphs.graph_replay_buckets))
    torch.cuda.synchronize()
    e.graphs.close()
    e.model.collective.close()
    dist.destroy_process_group()
    conn.send(dict(closed=True))


if __name__=='__main__':
    import sys
    import ctypes
    from multiprocessing.connection import Connection
    if ctypes.CDLL(None).prctl(1,15,0,0,0) or os.getppid()!=int(os.environ['EMBER_TP_PARENT']):
        raise RuntimeError('cannot supervise hybrid worker')
    with Connection(int(sys.argv[4])) as conn:
        conn.send(dict(pid=os.getpid()))
        try:
            serve(conn,int(sys.argv[2]))
        except BaseException:
            conn.send(dict(error=traceback.format_exc()))
            raise
