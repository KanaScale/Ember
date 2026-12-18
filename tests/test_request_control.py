from concurrent.futures import CancelledError, Future
from queue import SimpleQueue, Queue
import threading
import time
from types import SimpleNamespace

import pytest

from ember.distributed.engine import DistributedEngine, GenerationFuture
from ember.scheduling.generation import TokenStream
from ember.scheduling.scheduler import Request, Scheduler


def engine():
    e = object.__new__(DistributedEngine)
    e.scheduler = Scheduler(max_batch=2, max_context=32, block_size=2, num_blocks=34)
    e._slots = e._kv_residency = e._pending_decode = None
    e._queue, e._lock = Queue(), threading.Lock()
    e._futures, e._sinks, e._requests = {}, {}, {}
    e.profile, e._failure, e._closing, e.state = False, None, False, 'ready'
    e.stop_tokens = SimpleNamespace(resolve=lambda _: ())
    e.tokenizer = SimpleNamespace(eos_token_id=None, decode=lambda ids, **_: 'a')
    e.identity = {'model': {'vocab_size': 8}}
    e.config = SimpleNamespace(ep_attention_dp=False, timeout=2,
                               schedule=SimpleNamespace(owner_relay=False))
    return e


def test_abort_before_admission_and_before_first_stream_read():
    e = engine()
    f = e.submit_generation([1], 4)
    stream = TokenStream(f, SimpleQueue())
    stream.close()
    stream.close()
    e._admit(e._queue.get_nowait())
    assert f.cancelled() and not e.scheduler.has_work and not e._futures


def test_pending_abort_and_deadline_keep_fifo_and_release_image_slots():
    from ember.vision import ImageSlots
    e = engine()
    a,b,c,d = e.submit_token_ids([[1]]*4,4)
    e._admit(e._queue.get_nowait())
    e.scheduler.plan()
    rows = ImageSlots(1)
    assert rows.reserve(1,c) == 0
    c.abort()
    e._admit(e._queue.get_nowait())
    with pytest.raises(CancelledError):
        c.result()
    assert rows.reserve(1,Future()) == 0
    assert [r.request_id for r in e.scheduler._pending] == [d.request_id]
    assert tuple(e.scheduler._active) == (a.request_id,b.request_id)
    assert not e.scheduler.preemptions


def test_relay_flush_then_abort_preserves_other_rows_and_shared_prefix():
    e = engine()
    a,b = e.submit_token_ids([[1,2],[1,3]],4)
    e._admit(e._queue.get_nowait())
    s = e.scheduler
    s.complete(s.plan(),{})
    plan = s.plan()
    e._pending_decode = s.submit_decode(plan,0)
    with pytest.raises(RuntimeError):
        s.abort(a.request_id)
    ops = []
    e._send_all = ops.append
    e._receive_all = lambda _: [dict(completed={a.request_id:4,b.request_id:5})]
    e._slots = SimpleNamespace(owners={a.request_id:0,b.request_id:1})
    a.abort()
    a.abort()
    while not e._queue.empty():
        e._admit(e._queue.get_nowait())
    assert ops == [{'op':'flush'}]
    assert e._slots.owners == {b.request_id:1}
    assert isinstance(a.exception(),CancelledError) and e._pending_decode is None
    assert s.get(b.request_id).generated == [5]
    assert s.prefix.match((1,2,4))[0] == 2
    for _ in range(3):
        p = s.plan()
        req = s.get(b.request_id)
        e._publish({b.request_id:req},s.complete(p,{b.request_id:6}))
    assert b.result()['token_ids'] == [5,6,6,6]
    s.prefix.clear()
    assert s.blocks.free_count == s.blocks.capacity and not e._slots.owners


def test_shared_page_keeps_live_owner():
    s = engine().scheduler
    s.submit(Request('a',(1,2,3),4))
    s.plan()
    s.full_prefill_slots('a')
    s.complete_full_prefill('a',5)
    s.submit(Request('b',(1,2,4),4))
    s._admit()
    page = s.get('b').blocks[0]
    assert page == s.get('a').blocks[0]
    s.abort('a')
    s.prefix.clear()
    assert s.blocks.references[page] == 1
    s.abort('b')
    assert s.blocks.free_count == s.blocks.capacity


def test_deadlines_and_abort_clean_sampling_sink_and_profile(monkeypatch):
    e = engine()
    e.profile = True
    clock = [10**9]
    monkeypatch.setattr(time,'perf_counter_ns',lambda:clock[0])
    for value in (True, 0, -1, 1.2):
        with pytest.raises(ValueError):
            e.submit_generation([1],2,timeout_ms=value)
    a = e.submit_generation([1],4,timeout_ms=5,sink=SimpleQueue(),temperature=.2)
    b = e.submit_generation([2],4,timeout_ms=2)
    e._admit(e._queue.get_nowait())
    clock[0] += 3_000_000
    e._admit(e._queue.get_nowait())
    assert isinstance(b.exception(),TimeoutError)
    assert e.scheduler.plan().tasks
    e._expire()
    assert not a.done()
    clock[0] += 2_000_000
    ops = []
    e._rpc = ops.append
    e._expire()
    assert isinstance(a.exception(),TimeoutError) and ops == ['flush']
    assert not (e._sinks or e._sampling or e._requests or e._deadlines or e._futures)
    assert not e.scheduler.has_work and e.scheduler.blocks.free_count == e.scheduler.blocks.capacity


@pytest.mark.parametrize('path, stream', [('/v1/completions',True),('/v1/completions',False),
                                          ('/generate_stream',True),('/generate',False)])
def test_http_disconnect_without_output_and_timeout(path,stream):
    from http.client import HTTPConnection
    from http.server import ThreadingHTTPServer
    import json
    from ember.cli import _make_handler
    e = engine()
    e.config.model, e.config.max_context = 'tiny',64
    e.tokenizer.encode = lambda *a, **k: [1]
    server = ThreadingHTTPServer(('127.0.0.1',0),_make_handler(e))
    thread = threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        conn = HTTPConnection(*server.server_address,timeout=3)
        conn.request('POST',path,json.dumps(dict(prompt='test',stream=stream)))
        batch = e._queue.get(timeout=3)
        e._admit(batch)
        if stream:
            response = conn.getresponse()
            assert response.status == 200
            response.close()
        conn.close()
        e._admit(e._queue.get(timeout=3))
        assert isinstance(batch[0][1].exception(),CancelledError)
        assert not e.scheduler.has_work
        if stream:
            return
        conn = HTTPConnection(*server.server_address,timeout=3)
        conn.request('POST',path,json.dumps(dict(prompt='test',timeout_ms=1)))
        batch = e._queue.get(timeout=3)
        assert batch[0][1].deadline
        batch[0][1].deadline = 1
        e._admit(batch)
        response = conn.getresponse()
        assert response.status == 504
        assert b'deadline' in response.read()
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize('world,vocab', [(1,7),(2,9),(4,5),(4,70003)])
def test_mixed_scores_exact_with_padding(world,vocab):
    import torch
    from ember.execution.score_rows import pack_scores
    from ember.models.tp_fastpath import vocab_partition_width
    from ember.scheduling.sampling import Sampler, select
    width = vocab_partition_width(vocab,world)
    values = torch.randn(6,world*width,generator=torch.Generator().manual_seed(42)).bfloat16()
    values[:,vocab:] = float('nan')
    values[1,0] = values[1,vocab-1] = 20
    values[3,vocab-1] = 20
    values[4,:vocab] = -float('inf')
    greedy = (1,3,4)
    full, compact = [], []
    for rank in range(world):
        local = values[:,rank*width:(rank+1)*width]
        full.append(dict(scores=pack_scores(local,(),rank*width,vocab)))
        buf = pack_scores(local,greedy,rank*width,vocab)
        compact.append(dict(scores=buf))
        assert len(buf)==4*(3*width+6)

    def run(replies, short):
        e = engine()
        e.identity['model']['vocab_size'] = vocab
        reqs = [Request(str(i),(1,),3) for i in range(len(values))]
        e._sampling = {r.request_id:Sampler(e.tokenizer,vocab,[1],[],temperature=.7,
                        seed=42,logprobs=2) for i,r in enumerate(reqs) if i not in greedy}
        tokens = select(e,replies,reqs,short)
        return tokens,[s.records for s in e._sampling.values()]

    expected = run(full,())
    assert run(compact,greedy) == expected
    assert [expected[0][str(i)] for i in greedy] == [0,vocab-1,0]


def test_only_projected_rows_enter_mixed_packet():
    from ember.scheduling.sampling import score_batch
    import numpy as np
    e = engine()
    a = e.submit_generation([1],4)
    b = e.submit_generation([2],4,logit_bias={5:20})
    e._admit(e._queue.get_nowait())
    e._admit(e._queue.get_nowait())
    ra,rb = [SimpleNamespace(request_id=r.request_id,sample=True) for r in (a,b)]
    intermediate = SimpleNamespace(request_id='partial',sample=False)
    ops = []
    def rpc(op,**kwargs):
        ops.append(op)
        if op=='prefill_batch':
            return [dict(samples={a.request_id:3})]
        assert kwargs['greedy_rows']==(1,)
        return [dict(scores=np.array([0]*8+[10,3],dtype=np.float32).tobytes())]
    e._rpc = rpc
    e._execute_step = ops.append
    assert score_batch(e,[intermediate,rb,ra],chunks=()) == {b.request_id:5,a.request_id:3}
    assert score_batch(e,[ra],plan='existing-graph') is None
    assert score_batch(e,[intermediate,ra],chunks=()) == {a.request_id:3}
    assert ops==['sample_batch','existing-graph','prefill_batch']


def test_coincident_deadlines_share_one_fence(monkeypatch):
    e = engine()
    now = [10**9]
    monkeypatch.setattr(time, 'perf_counter_ns', lambda: now[0])
    futures = e.submit_token_ids([[1],[2],[3]], 4, timeout_ms=10)
    e._admit(e._queue.get_nowait())
    e._pending_decode = e.scheduler.submit_decode(e.scheduler.plan(),0)
    ops = []
    e._send_all = ops.append
    e._receive_all = lambda _: [dict(completed={f.request_id:5 for f in futures[:2]})]
    now[0] += 10_000_000
    e._expire()
    assert ops == [{'op':'flush'}] and not e._pending_decode
    assert all(isinstance(f.exception(),TimeoutError) for f in futures)
    assert not (e._deadlines or e.scheduler.has_work or e._futures)
    e.scheduler.prefix.clear()
    assert e.scheduler.blocks.free_count == e.scheduler.blocks.capacity


def test_long_deadline_does_not_overflow_admission_window():
    e = engine()
    e.config.admission_window_ms, e.config.max_batch, e.config.coalesce_prefill = 10,2,False
    first = e.submit_generation([1],2,timeout_ms=10**400)
    second = e.submit_generation([2],2)
    e._admit_idle(e._queue.get_nowait())
    assert set(e._futures)=={first.request_id, second.request_id}


def test_abort_returns_only_the_owning_replica_slot():
    from ember.distributed.dp_engine import DataParallelEngine
    dp = object.__new__(DataParallelEngine)
    a,b = dp.replicas = [engine(),engine()]
    dp._lock, dp._pending, dp.dp_size, dp._next = threading.Lock(),[0,0],2,0
    dp._closing, dp._state = False,'ready'
    left,right = [dp.submit_generation([i],3,timeout_ms=2000) for i in (1,2)]
    for replica in dp.replicas:
        replica._admit(replica._queue.get_nowait())
    left.abort()
    a._admit(a._queue.get_nowait())
    assert dp._pending == [0,1] and b._queue.empty() and not right.done()
    right.abort()
    b._admit(b._queue.get_nowait())
    assert dp._pending == [0,0]
