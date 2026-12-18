import os
from pathlib import Path
from types import SimpleNamespace
import pytest
from ember.cache.external_prefix import ExternalPrefix,FileStore
from ember.cache.transfer import KVLayout,KVTicket


def put(store,layout,version,n=8):
    with KVTicket(layout,tuple(range(n))) as t:
        for i in range(layout.ranks):
            (Path(t.directory.name)/str(i)).write_bytes(bytes([i])*t.size)
        t.ready=True
        return store.publish(t,version)


@pytest.mark.skipif(os.name!='posix',reason='requires POSIX file locking')
def test_quota_and_recency(tmp_path):
    layout=KVLayout(1,'model',2,4,128,(2,8,8),'bfloat16')
    tokens=tuple(range(10))
    store=FileStore(tmp_path,capacity_bytes=2*608)
    other=tmp_path/('a'*64+'.kv')
    other.write_bytes(b'other')
    for version in ['a','b']:
        assert put(store,layout,version)==8
    for p in tmp_path.glob('*.kv'):
        os.utime(p,(1,1))
    with store.read(layout,'a',tokens,512) as t:
        assert t.ready
    assert put(store,layout,'c')==8
    assert [store.candidate(layout,v,tokens,512) for v in 'abc']==[8,0,8]
    assert store.evictions==1 and other.read_bytes()==b'other'
    assert put(store,layout,'c',20)==0 and store.rejected==1
    assert put(store,layout,'c')==8 and store.evictions==1


def test_cost_policy(tmp_path):
    ext=ExternalPrefix(SimpleNamespace(kv_layout=lambda:None),FileStore(tmp_path),'v',1)
    try:
        assert not ext.prefer_read(8,8,90,0)
        ext.costs[8]=160
        assert not ext.prefer_read(8,8,90,0)
        assert ext.prefer_read(8,8,90,100)
        assert not ext.prefer_read(8,16,90,100)
        assert ext.decisions==dict(read=1,recompute=2,unknown=1)
    finally:
        ext.io.shutdown()
