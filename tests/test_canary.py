import pytest
from ember.distributed.releases import ReleasePool
from tests.test_release_pool import Replica


def test_canary_and_repair():
    p=ReleasePool()
    a,b,c,d=Replica(),Replica(),Replica(),Replica()
    generations=iter([b,c,d])
    try:
        p.stage('stable',[0],a.build,lambda e:True)
        p.publish('stable')
        n=p.stage('candidate',[1],lambda:next(generations).build(),lambda e:e is not c)
        p.canary('candidate',17)
        def request(key=None):
            with p.request_engine(route_key=key) as e:
                return e
        assert sum(request() is b for _ in range(100))==17
        assert all(request(i) is request(i) for i in range(100))
        p.publish('candidate')
        live=p.submit_generation('hello')
        b.state='failed'
        live.set_exception(RuntimeError('partial'))
        assert request() is a
        with pytest.raises(ValueError):
            p.repair('candidate')
        assert b.closed.is_set() and c.closed.is_set()
        with pytest.raises(RuntimeError):
            p.publish('candidate')
        assert p.repair('candidate')>n
        assert request() is a
        p.canary('candidate',100)
        assert request() is d and d.release_id!=b.release_id
        p.retire('candidate')
        assert request() is a
    finally:
        p.close()
