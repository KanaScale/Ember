from concurrent.futures import Future
from types import SimpleNamespace
import pytest

from ember.distributed.replica_pool import ReplicaPool
from ember.execution.text_protocol import TextConfig


def test_hybrid_membership(monkeypatch):
    class Worker:
        state = 'ready'
        _vision = None
        def __init__(self, config, devices):
            self.devices = devices
            self._group = SimpleNamespace(_processes=[])
            self.tokenizer = SimpleNamespace(eos_token_id=1)
        def close(self):
            self.state = 'closed'
        def submit_generation(self, prompt, n, **opts):
            f = Future()
            if n==1:
                f.set_result({})
            return f
    monkeypatch.setattr('ember.distributed.text_worker.TextWorker', Worker)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','4,5,6,7')
    c=TextConfig('model','hybrid',mode='load',archive='a',tp_size=2)
    pool=ReplicaPool(c,2,cache_aware=False)
    try:
        assert [w.devices for w in pool.replicas]==[('4','5'),('6','7')]
        jobs=pool.submit_many(['a','b'])
        assert pool.membership()['pending']==[1,1]
        for f in jobs:
            f.cancel()
        assert pool.resize(1)['ready']==[0]
        assert pool.resize(2)['generations']==[0,1]
    finally:
        pool.close()
    with pytest.raises(ValueError):
        ReplicaPool(TextConfig('m','hybrid',mode='load',archive='a'),2)
