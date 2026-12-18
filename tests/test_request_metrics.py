"""CPU checks for terminal HTTP accounting and namespaced KV."""
from concurrent.futures import Future
from types import SimpleNamespace
import io
import json

import pytest
from ember.cli import _make_handler
from ember.scheduling.scheduler import Request,Scheduler,cache_tokens


def dispatch(handler,path,body=None,disconnect=False):
    class Writer(io.BytesIO):
        def write(self,value):
            if disconnect:
                raise BrokenPipeError()
            return super().write(value)
    h=object.__new__(handler)
    h.path=path
    data=json.dumps(body).encode()
    h.headers={'Content-Length':len(data)}
    h.rfile=io.BytesIO(data)
    h.wfile=Writer()
    h.connection=SimpleNamespace(settimeout=lambda *_:None,setsockopt=lambda *_:None)
    h.send_response=lambda code:setattr(h,'code',code)
    h.send_header=lambda *_:None
    h.end_headers=lambda:None
    (h.do_GET if body is None else h.do_POST)()
    return getattr(h,'code',None),h.wfile.getvalue().decode()


def metrics(h):
    return dict(line.rsplit(' ',1) for line in dispatch(h,'/metrics')[1].splitlines())


@pytest.mark.parametrize('task,endpoint',[('embed','/v1/embeddings'),('rerank','/v1/rerank')])
def test_task_terminals(task,endpoint):
    class Pool:
        release_id='candidate@7'
        def submit_task(self,body):
            status=body['status']
            f=Future()
            if status=='fail':
                raise BlockingIOError()
            if status=='late':
                f.set_exception(TimeoutError())
            elif status=='cancel':
                f.cancel()
            else:
                f.set_result(dict(usage=dict(prompt_tokens=9)))
            return f
    Pool.endpoint=endpoint
    h=_make_handler(Pool())
    for k,code in [('ok',200),('fail',429),('late',504),('cancel',500)]:
        assert dispatch(h,endpoint,dict(status=k))[0]==code
    dispatch(h,endpoint,dict(status='ok'),True)
    m=metrics(h)
    assert m['ember_v1_requests_total']=='5' and m['ember_v1_in_flight']=='0'
    assert m['ember_v1_errors_total']=='4' and m['ember_http_last_release_number']=='7'
    for kind in ('cancelled','rejected','timeouts','disconnects'):
        assert m['ember_v1_'+kind+'_total']=='1'
    for outcome in ('ok','rejected','timeout','cancelled','disconnect'):
        assert m[f'ember_http_completed_total{{task="{task}",outcome="{outcome}"}}']=='1'


@pytest.mark.parametrize('path',['/generate_stream','/v1/completions'])
def test_stream_token_then_deadline(path):
    class Engine:
        config=SimpleNamespace(model='stub',max_context=128)
        tokenizer=SimpleNamespace(encode=lambda *a,**kw:[1],decode=lambda *a,**kw:'word')
        identity={'model':{'vocab_size':8}}
        def submit_generation(self,tokens,count,*,sink,**kwargs):
            f=Future()
            sink.put([3])
            f.set_exception(TimeoutError('generation deadline exceeded'))
            return f
    h=_make_handler(Engine())
    code,data=dispatch(h,path,dict(prompt='abc',stream=True))
    assert code==200 and 'deadline' in data
    m=metrics(h)
    for key in ('requests_total','errors_total','timeouts_total','first_token_seconds_count','output_tokens_total'):
        assert m['ember_v1_'+key]=='1'
    assert m['ember_v1_in_flight']==m['ember_v1_pending_updates']=='0'


def test_vision_controls_and_generation():
    class Engine:
        release_id='test@42'
        def submit_images(self,prompt,images,count,*,sink,**kw):
            assert images==[b'x'] and kw==dict(priority=5,timeout_ms=100,cache_salt='private')
            sink.admitted()
            sink.put([4])
            f=Future()
            f.set_result(dict(token_ids=[4]))
            return f
    h=_make_handler(Engine())
    for endpoint in ('/generate','/generate_stream'):
        code,data=dispatch(h,endpoint,dict(prompt='img',images=['eA=='],priority=5,timeout_ms=100,cache_salt='private'))
        assert code==200 and '4' in data
    m=metrics(h)
    assert m['ember_http_completed_total{task="vision",outcome="ok"}']=='2'
    assert m['ember_v1_queue_seconds_count']==m['ember_v1_output_tokens_total']=='2'
    assert 'private' not in str(m)


def test_prefix_routing_and_external_isolation(tmp_path):
    from ember.cache.transfer import KVLayout,KVTicket
    from ember.cache.external_prefix import FileStore
    from ember.distributed.routing import cached_tokens
    from pathlib import Path
    tokens=(1,2,3,4,5)
    s=Scheduler(max_batch=2,max_context=16,num_blocks=12,block_size=2)
    def req(salt):
        return Request(salt,tokens,1,cache_salt=salt)
    a,b=req('alpha'),req('beta')
    s.submit(a)
    s.submit(b)
    chunks=s.plan_iteration(token_budget=4,chunk_size=2).prefills
    assert len(chunks)==2 and chunks[0].token_ids==chunks[1].token_ids==(1,2)
    s.complete_chunk(chunks[0],None)
    assert cached_tokens(s,a.cache_prompt)==2
    assert cached_tokens(s,b.cache_prompt)==cached_tokens(s,tokens)==0
    assert cached_tokens(s,cache_tokens(tokens,'adapter','alpha'))==0
    assert cache_tokens(tokens,'alpha')!=a.cache_prompt
    for bad in ('',0,[]):
        with pytest.raises(ValueError):req(bad)
    layout=KVLayout(1,'model',1,2,16,(1,4,4),'bfloat16')
    store=FileStore(tmp_path)
    with KVTicket(layout,a.cache_prompt[:4]) as ticket:
        (Path(ticket.directory.name)/'0').write_bytes(bytes(ticket.size))
        ticket.ready=True
        store.publish(ticket,'release')
    assert store.read(layout,'release',b.cache_prompt,64) is None
    assert store.read(layout,'release',tokens,64) is None
    with store.read(layout,'release',a.cache_prompt,64) as loaded:
        assert loaded.tokens==a.cache_prompt[:4]


def test_wait_cache_and_replica_metadata():
    from ember.stream_output import Observation,Metrics,RequestRecord
    from ember.distributed.dp_engine import DataParallelEngine
    import time
    m=Metrics()
    s=Scheduler(max_batch=1,max_context=12,num_blocks=8,block_size=2)
    records=[]
    for key in ('a','b'):
        r=Request(key,(1,2,3),1,cache_salt='one')
        rec=RequestRecord(m,'/generate')
        sink=Observation(m,time.monotonic(),None,rec)
        DataParallelEngine._record_route(SimpleNamespace(_generations=[2,9]),sink,1)
        r.watch(sink)
        s.submit(r)
        records.append(rec)
    for _ in range(2):
        c=s.plan_iteration(token_budget=4,chunk_size=4).prefills[0]
        s.complete_chunk(c,5)
    for record in records:m.finish(record)
    assert records[1].reason=='batch_capacity' and records[1].cache==2
    assert m.series['last_replica_generation{replica="1"}']==9
    assert m.series['prefix_total{task="generate",result="hit"}']==1
    assert m.values['queue_seconds_count']==2
