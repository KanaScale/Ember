from concurrent.futures import Future
from threading import Thread,Event
import pytest
from ember.distributed.releases import ReleasePool


class Replica:
    state='ready'
    def __init__(self):
        self.closed=Event()
        self.calls=0

    def submit_generation(self,*args):
        self.calls+=1
        return Future()

    def build(self):
        return self,self.closed.set


def test_pin_and_fallback():
    pool=ReleasePool()
    a,b,c=Replica(),Replica(),Replica()
    try:
        with pool.request_engine(optional=True) as absent:
            assert absent is None
        pool.stage('a',[0],a.build,lambda e:True)
        pool.publish('a')
        live=pool.submit_generation('a')
        with pytest.raises(ValueError):
            pool.stage('b',[0],b.build,lambda e:True)
        with pytest.raises(ValueError):
            pool.stage('c',[1],c.build,lambda e:False)
        assert c.closed.is_set()
        pool.stage('b',[1],b.build,lambda e:True)
        pool.publish('b')
        failed=pool.submit_generation('b')
        failed.set_exception(RuntimeError('dropped'))
        b.state='failed'
        resumed=pool.submit_generation('a')
        assert resumed.release_number==live.release_number and a.calls==2 and b.calls==1
        resumed.cancel()
        b.state='ready'
        pool.publish('b')
        t=Thread(target=pool.retire,args=('a',))
        t.start()
        assert not a.closed.wait(.05)
        live.set_result(2)
        t.join(2)
        assert a.closed.is_set()
        with pytest.raises(RuntimeError):
            pool.rollback()
    finally:
        pool.close()


def test_request_holds_model_until_final_chunk():
    pool=ReleasePool()
    a,b=Replica(),Replica()
    try:
        pool.stage('a',[0],a.build,lambda e:True)
        pool.stage('b',[1],b.build,lambda e:True)
        pool.publish('a')
        with pool.request_engine() as old:
            pool.publish('b')
            assert old is a and pool.execution_stats()['generations']['a']['pending']==1
            assert pool.rollback()=='a'
        pool.quarantine('a','probe')
        with pool.request_engine() as active:
            assert active is b
        assert pool.execution_stats()['fallbacks']==1
    finally:
        pool.close()
