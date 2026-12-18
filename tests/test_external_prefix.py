from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import pytest
from ember.cache.external_prefix import ExternalPrefix, FileStore
from ember.cache.transfer import KVLayout,KVTicket


def sample(layout,store):
    with KVTicket(layout,tuple(range(8))) as t:
        for i in range(2):
            (Path(t.directory.name)/str(i)).write_bytes(bytes([i])*t.size)
        t.ready=True
        assert store.publish(t,'g1')==8


def test_atomic_cross_generation(tmp_path):
    layout=KVLayout(1,'model',2,4,128,(2,8,8),'bfloat16')
    tokens=tuple(range(11))
    store=FileStore(tmp_path)
    sample(layout,store)
    with FileStore(tmp_path).read(layout,'g1',tokens,512) as t:
        assert len(t.tokens)==8 and (Path(t.directory.name)/'1').read_bytes()==bytes([1])*256
    assert store.read(layout,'g2',tokens,512) is None
    assert store.read(replace(layout,identity='other'),'g1',tokens,512) is None
    assert store.read(layout,'g1',tokens,511) is None
    assert store.read(layout,'g1',tokens[1:],512) is None
    path=next(tmp_path.glob('*.kv'))
    with path.open('r+b') as f:
        f.seek(-33,2)
        f.write(b'Z')
    assert store.read(layout,'g1',tokens,512) is None
    path.write_bytes(b'broken')
    assert store.read(layout,'g1',tokens,512) is None
    with KVTicket(layout,tokens) as partial:
        partial.ready=True
        for i in range(2):
            (Path(partial.directory.name)/str(i)).write_bytes(bytes(partial.size))
        with pytest.raises(ValueError):
            store.publish(partial,'g1')


def test_wait_for_scheduler_ack_and_bound_staging(tmp_path):
    layout=KVLayout(1,'model',2,4,128,(2,8,8),'bfloat16')
    store=FileStore(tmp_path)
    sample(layout,store)
    ack,notice=Future(),Event()
    def install(op,**args):
        assert op=='kv_external' and args['ticket'].ready
        notice.set()
        return ack
    e=SimpleNamespace(kv_layout=lambda:layout,_control_async=install)
    io=ExternalPrefix(e,store,'g1',1)
    try:
        a,b=Future(),Future()
        io.prefetch(tuple(range(9)),a)
        assert notice.wait(3) and not a.done()
        io.prefetch(tuple(range(9)),b)
        assert b.result()==0
        ack.set_result(8)
        assert a.result(3)==8 and not io.busy.locked()
    finally:
        io.io.shutdown()
