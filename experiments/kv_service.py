"""On-host checks of real prompt KV, routing, handoff and worker lifecycle."""
import sys
from pathlib import Path
from experiments.startup_fairness import read,write,clock
from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine


def transfer(e,ids):
    result = e.submit_token_ids([ids],16)[0].result()
    key = ids[:-3]
    started = clock()
    with e.export_kv(key) as ticket:
        saved = clock()
        e.trim_kv_cache()
        assert e.export_kv(key) is None
        restore = clock()
        assert e.import_kv(ticket)==len(key)
        copied = clock()
        before = e.scheduler.prefix.hit_tokens
        other = e.submit_token_ids([ids],16)[0].result()
        hits = e.scheduler.prefix.hit_tokens-before
        assert hits==len(key) and other['token_ids']==result['token_ids']
        return dict(tokens=len(key),hit_tokens=hits,bytes_per_rank=ticket.size,
                    export_ms=(saved-started)/1e6,import_ms=(copied-restore)/1e6,
                    output=other['token_ids'])


def host_cache(e,ids):
    e.enable_host_cache(96)
    def generate(tokens):
        return e.submit_token_ids([tokens],16)[0].result()['token_ids']
    expected = generate(ids)
    assert generate(ids)==expected
    e.trim_kv_cache()
    start = clock()
    assert e.prefetch_kv(ids).result()==len(ids)
    ms = (clock()-start)/1e6
    assert generate(ids)==expected
    e.trim_kv_cache()
    assert generate(ids)==expected
    other = ids[1:]+ids[:1]
    generate(other)
    generate(other)
    e.trim_kv_cache()
    assert e.prefetch_kv(ids).result()==0
    stats = e.execution_stats()['host_cache']
    assert stats['hits']==2 and stats['evictions']==1 and stats['bytes']<=stats['limit']
    e.enable_host_cache(0)
    return dict(cache=stats,prefetch_ms=ms,output=expected)


def probe(folder,version):
    cfg = ParallelConfig(**read(folder/'config.json'))
    e = DistributedEngine(cfg,log_dir=folder/'workers')
    try:
        write(folder/'marks.json',dict(ready=clock()))
        ids = tuple(e.tokenizer.encode(read(folder/'prompts.json')[5]))[:512]
        stats = host_cache(e,ids) if version.startswith('p32') else transfer(e,ids)
        write(folder/'service.json',dict(verified=True,**stats))
        print(version,stats,flush=True)
    finally:
        e.close()
        write(folder/'engine.json',e.execution_stats())


class Replicas:
    def __init__(self,folder,version):
        self.folder,self.version = folder,version

    def load(self,cfg):
        from ember.distributed.dp_engine import DataParallelEngine
        if self.version.startswith('p35'):
            from ember.distributed.replica_pool import ReplicaPool
            e = ReplicaPool(cfg,2,log_dir=self.folder/'workers')
        else:
            e = DataParallelEngine(cfg,2,shared_archive=True,cache_aware=not self.version.startswith('p33base'),
                                   log_dir=self.folder/'workers')
        self.pool = e
        for r in e.replicas:
            r.tokenizer.eos_token_id = None
        self.tokenizer,self.stop_tokens = e.replicas[0].tokenizer,e.replicas[0].stop_tokens
        self.split = None
        if self.version.startswith('p34'):
            from ember.distributed.disaggregated import SplitServing
            legacy = self.version.startswith('p34legacy')
            width = 4 if self.version.startswith(('p34batch','p34assist4')) else 1
            if self.version.startswith('p34assistearly'):
                class Early(SplitServing):
                    def _assist(self,count):
                        return self.remote*4>=self.config.max_batch and self.local+count<=self.remote
                SplitServing = Early
            self.split = SplitServing(*e.replicas,reuse_staging=not legacy,
                                      handoff_batch=width,assist=self.version.startswith('p34assist'))
            if legacy:
                e.replicas[0].scheduler.graph_stats = None
            if legacy or self.version=='p34stage':
                e.replicas[1].scheduler.shared_decode_kv = True
        self.submit_many = (self.split or e).submit_many
        return self

    def unload(self):
        if self.split:
            self.split.close()
        self.pool.close()

    def profile_report(self):
        stats = self.pool.execution_stats()
        if self.split:
            stats['split'] = self.split.report()
        replicas = stats['replicas']
        return dict(execution=dict(dp=stats,rank_startup=[r for s in replicas for r in s['rank_startup']],
            rank_final=[r for s in replicas for r in s['rank_final']],
            memory_budget=replicas[0]['memory_budget'],kv_preemptions=sum(s['kv_preemptions'] for s in replicas)))


def route(pool,ids):
    a = pool.submit_token_ids([ids],16)[0].result()
    b = pool.submit_token_ids([ids],16)[0].result()
    assert a['token_ids']==b['token_ids']
    stats = pool.execution_stats()
    assert stats['routing']['requests']==[2,0],stats['routing']
    assert stats['replicas'][0]['prefix_hit_tokens']>=len(ids)-1
    return dict(router=stats['routing'],hits=stats['replicas'][0]['prefix_hit_tokens'],output=a['token_ids'])


def lifecycle(pool,ids):
    import time
    def generate():
        return pool.submit_token_ids([ids],16)[0].result(timeout=60)['token_ids']
    # Exercise the drain under outstanding work on the retiring group.
    reference = generate()
    future = pool.submit_token_ids([ids[::-1]],32)[0]
    down = pool.resize(1)
    assert down['ready']==[0] and len(future.result()['token_ids'])==32
    assert all(p.poll() is not None for p in pool.replicas[1]._processes)
    assert generate()==reference
    start = clock()
    up = pool.resize(2)
    growth = (clock()-start)/1e9
    assert up['ready']==[0,1]
    old = pool.replicas[1]
    victim = old._processes[0]
    start = clock()
    victim.terminate()
    victim.wait(timeout=15)
    deadline = time.monotonic()+60
    def until(predicate):
        while not predicate():
            if time.monotonic()>=deadline or pool.membership()['errors']:
                raise RuntimeError(pool.membership())
            time.sleep(.025)
    until(lambda:old.state=='failed')
    assert generate()==reference
    until(lambda:pool.membership()['repairs'][1]==1)
    repair = (clock()-start)/1e9
    new = pool.replicas[1]
    assert new is not old and all(p.poll() is not None for p in old._processes)
    assert new.submit_token_ids([ids],16)[0].result()['token_ids']==reference
    return dict(down=down,up=up,after=pool.membership(),growth_s=growth,repair_s=repair,
                victim=victim.pid,replacement=[p.pid for p in new._processes],output=reference)


def replicas(folder,version,action):
    import asyncio
    from experiments.startup_fairness import child
    cfg = ParallelConfig(**read(folder/'config.json'))
    if version.startswith('p32host'):
        class Host:
            def load(self,cfg):
                self.e = DistributedEngine(cfg,log_dir=folder/'workers')
                self.e.enable_host_cache(384)
                return self.e
            def unload(self):
                self.e.close()
        asyncio.run(child(folder,runtime=Host()))
        return
    if action=='save':
        e = DistributedEngine(cfg,log_dir=folder/'workers',devices=('4','5'))
        try:
            write(folder/'marks.json',dict(ready=clock()))
            checks = e.validate_graphs()
            assert len(checks)==2 and all(len(r['graphs'])==10 for r in checks)
            write(folder/'checks.json',checks)
            e.tokenizer.eos_token_id = None
            write(folder/'first.json',e.generate(read(folder/'prompts.json')[0],32))
        finally:
            e.close()
            write(folder/'engine.json',e.execution_stats())
        return
    runtime = Replicas(folder,version)
    if action=='bench':
        asyncio.run(child(folder,runtime=runtime))
        return
    runtime.load(cfg)
    try:
        write(folder/'marks.json',dict(ready=clock()))
        ids = tuple(runtime.tokenizer.encode(read(folder/'prompts.json')[5]))[:512]
        if version.startswith('p35'):
            stats = lifecycle(runtime.pool,ids)
        elif runtime.split:
            a,b = runtime.pool.replicas
            ids = ids[:-3]
            expected = a.submit_token_ids([ids],16)[0].result()['token_ids']
            a.trim_kv_cache()
            seen = []
            class Sink:
                def put(self,value):
                    seen.append(tuple(value))
            actual = runtime.split.submit_token_ids([ids],16,stream_sinks=[Sink()])[0].result()['token_ids']
            assert actual==expected and seen==[tuple(expected[:i]) for i in range(1,17)]
            assert b.execution_stats()['chunk_prefill_steps']==0
            assert runtime.split.submit_token_ids([ids],1)[0].result()['token_ids']==expected[:1]
            if version.startswith(('p34assistload','p34assistearly')):
                # Exercise real local continuations without forcing a route.
                prompt = ids[:65]
                rows = runtime.split.submit_token_ids([prompt]*(cfg.max_batch//2+3),256)
                values = [f.result(timeout=60)['token_ids'] for f in rows]
                assert all(v==values[0] and len(v)==256 for v in values)
                stats = dict(output=expected,**runtime.split.report())
                assert 0<stats['local_requests']<len(rows)
                assert stats['local_requests']+stats['transfers']==len(rows)+1
            elif version.startswith(('p34batch','p34assist4')):
                prompts = [ids,ids[1:],ids[:257],ids[::-1],ids[:19],ids,ids[7:],ids[:256]]
                expected_rows = [a.submit_token_ids([p],16)[0].result()['token_ids'] for p in prompts]
                a.trim_kv_cache()
                result = runtime.split.submit_token_ids(prompts,16)
                assert [f.result(timeout=60)['token_ids'] for f in result]==expected_rows
                assert not b.execution_stats()['chunk_prefill_steps']
                stats = dict(output=expected,**runtime.split.report())
                assert stats['transfers']==9 and stats['export_batches']<9 and stats['import_batches']<9
            elif version.startswith('p34stage'):
                # Same allocation, different content and valid tail, then grow.
                for other in (ids[1:],ids[:257],ids[::-1]):
                    ref = a.submit_token_ids([other],16)[0].result()['token_ids']
                    actual = runtime.split.submit_token_ids([other],16)[0].result()['token_ids']
                    assert actual==ref
                stats = dict(output=expected,**runtime.split.report())
                assert stats['transfers']==4 and stats['reused']>=1
            else:
                stats = dict(output=actual,**runtime.split.report())
                assert stats['transfers']==1 and stats['prompt_tokens']==509
        else:
            stats = route(runtime.pool,ids)
        write(folder/'service.json',dict(verified=True,**stats))
        print(version,stats,flush=True)
    finally:
        runtime.unload()
        write(folder/'engine.json',runtime.profile_report()['execution'])


if __name__=='__main__':
    if len(sys.argv)==3:
        probe(Path(sys.argv[1]),sys.argv[2])
    else:
        replicas(Path(sys.argv[1]),*sys.argv[2:])
