"""Two independently archived bases. Stop only an owned child at a stream boundary."""
from pathlib import Path
from threading import Event
from time import monotonic as clock
import os,sys,json
from experiments.extension_fair import Sink


def main(out,phase,start):
    from ember.distributed.engine import DistributedEngine,ParallelConfig
    from ember.distributed.releases import ReleasePool
    root=out.parents[1]
    mla=root/'mla-20261217/mla-p35a-bench'
    ep=root/'extensions-20261218'
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(devices)==4
    configs=[ParallelConfig(**json.loads((mla/'config.json').read_text())),
             ParallelConfig(model=str(ep/'moe-int8'),world_size=2,mode='load',archive=str(ep/'p50plain/archive'),
                  max_batch=4,max_context=160,num_blocks=48,block_size=16,attention='flashinfer',
                  prefill_chunk_size=32,decode_fastpath=True,optimized=True,overlap_weight_loading=True)]
    p=ReleasePool()
    live={}
    references={}
    prompt='The capital of France is'
    stages=[]
    def stage(i):
        name=('stable','candidate')[i]
        group=devices[2*i:2*i+2]
        def build():
            e=DistributedEngine(configs[i],devices=group,log_dir=out/(name+str(len(stages))))
            live[name]=e
            return e,e.close
        def probe(e):
            e.tokenizer.eos_token_id=None
            ids=e.generate(prompt,32)['token_ids']
            assert not any(r['cuda_capture_calls'] for r in e.rank_startup)
            stages.append(dict(name=name,tag=e.release_id,model=e.config.model,devices=group,
                               ids=ids,pids=[w.pid for w in e._processes],seconds=clock()-begin))
            print(stages[-1],flush=True)
            return references.setdefault(name,ids)==ids and len(ids)==32
        return p.stage(name,group,build,probe)

    def wave(keys,direct=False):
        streams=[Sink() for _ in keys]
        t=clock()
        if direct:
            jobs=[live[k].submit_generation(prompt,32,sink=s) for k,s in zip(keys,streams)]
            routes=[1 if k=='stable' else 2 for k in keys]
        else:
            jobs=[p.submit_generation(prompt,32,route_key=k,sink=s) for k,s in zip(keys,streams)]
            routes=[job.release_number for job in jobs]
        for job,number in zip(jobs,routes):
            assert job.result(30)['token_ids']==references['stable' if number==1 else 'candidate']
        end=clock()
        ticks=sorted(t for s in streams for t in s.times)
        assert max(s.times[0] for s in streams)<ticks[31]<ticks[95]<min(s.times[-1] for s in streams)
        return ticks[95]-ticks[31],end-t,routes

    def bench(keys,direct=False):
        wave(keys,direct)
        runs=[wave(keys,direct) for _ in range(3)]
        return dict(steady=192/sum(v[0] for v in runs),overall=384/sum(v[1] for v in runs),routes=runs[0][2])

    try:
        begin=start
        stage(0)
        p.publish('stable')
        ready=clock()-start
        (out/(phase+'.ready')).touch()
        begin=clock()
        stage(1)
        assert references['stable']!=references['candidate']
        assert live['stable'].scheduler.prefix is not live['candidate'].scheduler.prefix
        regular=bench([None]*4)
        p.canary('candidate',50)
        keys={}
        for k in range(100):
            with p.request_engine(route_key=k) as e:
                keys[e.release_id]=k
            if len(keys)==2:
                break
        direct=bench([k.split('@')[0] for k in keys]*2,True)
        split=bench(list(keys.values())*2)
        if phase=='routing':
            assert split['routes']==direct['routes']
            result=dict(ready=ready,stages=stages,split=split,direct=direct,
                        preemptions=[e.execution_stats()['kv_preemptions'] for e in live.values()])
            print('fixed split',direct,split,flush=True)
            (out/'routing.json').write_text(json.dumps(result,indent=2))
            return
        assert sorted(split['routes'])==[1,1,2,2]
        print(regular,split,flush=True)
        p.publish('candidate')
        notice,resume=Event(),Event()
        snapshots=[]
        class Gate:
            def put(self,ids):
                snapshots.append(list(ids))
                notice.set()
                assert resume.wait(10)
        stream=p.submit_generation(prompt,96,sink=Gate())
        assert notice.wait(10)
        worker=live['candidate']._processes[0]
        assert worker.poll() is None and worker.pid==stages[-1]['pids'][0]
        t=clock()
        try:
            worker.terminate()
            worker.wait(5)
        finally:
            resume.set()
        failure=stream.exception(25)
        assert failure and len(snapshots)==1 and snapshots[0]==references['candidate'][:1]
        sink=Sink()
        job=p.submit_generation(prompt,32,sink=sink)
        assert job.result(20)['token_ids']==references['stable'] and job.release_number==1
        recovered=sink.times[0]-t
        print('recovered',recovered,type(failure).__name__,flush=True)
        begin=clock()
        number=p.repair('candidate')
        repair=clock()-begin
        assert number==3 and p.execution_stats()['active']=='stable'
        p.publish('candidate')
        after=bench([None]*4)
        assert after['routes']==[3]*4
        state=p.execution_stats()
        stats=[e.execution_stats()['kv_preemptions'] for e in live.values()]
        assert not any(stats) and state['fallbacks']==1 and state['repairs']==1
        result=dict(ready=ready,regular=regular,split=split,after=after,recovered=recovered,
                    repair=repair,preemptions=stats,state=state,stages=stages,
                    streamed=snapshots,failure=type(failure).__name__)
        (out/'load.json').write_text(json.dumps(result,indent=2))
        print('repair',repair,after,flush=True)
    finally:
        p.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
