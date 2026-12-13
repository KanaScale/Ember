"""Build the single mixed archive and compare both replay slots with eager mixed LOAD."""
from datetime import datetime
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from benchmarks.core import read, write, digest
from experiments import kv_fixed_ablation as kv


def time_step(engine,folder):
    # Build real KV through the model. Prefix lengths reproduce the 30 long
    # decode contexts plus the two page tails seen in the C64 plan trace.
    prefixes=[[500+i]*n for i,n in enumerate([1984]*30+[2032,1600])]
    def submit(prompts,count):
        return [f.result()['token_ids'] for f in engine.submit_token_ids(prompts,count)]
    submit([p+[42] for p in prefixes],1)
    submit([[999]*16],1)
    rpc=engine._rpc
    sample={}
    def fenced(op,**args):
        # A command's queued response is early. Flush on the next scheduler
        # turn, once the pending decode ticket is installed on the coordinator.
        if 'start_ns' in sample and 'end_ns' not in sample:
            rpc('flush',kv_residency=None)
            sample['end_ns']=time.perf_counter_ns()
        if args.get('mixed_decode') is not None:
            chunks=args['chunks']
            assert not sample and len(chunks)==32 and sum(len(c.token_ids) for c in chunks)==62
            sample['chunks']=[(c.start,len(c.token_ids),c.sample) for c in chunks]
            rpc('flush',kv_residency=None)
            sample['start_ns']=time.perf_counter_ns()
        return rpc(op,**args)
    engine._rpc=fenced
    try:
        tokens=submit([p+[900+i]*n for i,(p,n) in enumerate(zip(prefixes,[76]+[68]*29+[16,16]))],4)
    finally:
        engine._rpc=rpc
    sample['ms']=(sample['end_ns']-sample['start_ns'])/1e6
    write(folder/'step.json',sample)
    return tokens


def check(folder):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine

    cfg=ParallelConfig(**read(folder/'config.json'))
    start=time.perf_counter()
    engine=DistributedEngine(cfg)
    ready=time.perf_counter()-start
    tokens=[]
    try:
        engine.tokenizer.eos_token_id=None
        if folder.name.startswith('step-'):
            tokens=time_step(engine,folder)
        else:
            tokens=control(engine)
    finally:
        engine.close()
    stats=engine.execution_stats()
    write(folder/'result.json',dict(ready_s=ready,tokens=tokens,execution=stats))
    assert len(stats['rank_final'])==4
    if folder.name.startswith('step-'):
        assert list(map(len,tokens))==[4]*32 and stats['memory_budget']['kv_group_limit']==193
        for rank in stats['rank_final']:
            assert rank['capture_calls']==rank['cuda_capture_calls']==0
            assert rank['prefill_graphs']['mixed_replays']==int(bool(cfg.mixed_backbone))
        return
    assert list(map(len,tokens))==[4]*64+[8]*64
    for rank in stats['rank_final']:
        assert rank['mixed_shapes']['62x32:fa2']==[4,120,128],rank['mixed_shapes']
        if cfg.mode=='load':
            assert rank['capture_calls']==rank['cuda_capture_calls']==0
        if cfg.mixed_backbone:
            assert rank['prefill_graphs']['mixed_by_slot']==[1,1]


def control(engine):
    tokens=[]
    # Short contexts exercise the layout miss. Four full 2048-row steps
    # then create the observed split-KV plan, once per alternating slot.
    short=[76]+[68]*29
    long=[256]*8+[255]*8+[254]*8+[336]*5+[344]
    for offset,lengths in ((100,short+[16,16]),(200,short+[1,31]),
                           (300,long+[16,16]),(400,long+[14,18])):
        prompts=[[offset+i]*n for i,n in enumerate(lengths)]
        tokens.extend(f.result()['token_ids'] for f in engine.submit_token_ids(prompts,4 if offset<300 else 8))
    return tokens


def run(out,lease,stage):
    state=kv.verify_lease(lease,kv.GPUS)
    allocation=next(a for a in state['my_allocations'] if a['id']==lease)
    remaining=(datetime.fromisoformat(allocation['end'])-datetime.fromisoformat(state['now'])).total_seconds()
    assert remaining>300 and not kv.gpu_processes(kv.GPUS)
    base=out/'base'
    cfg=read(base/'config.json')
    if stage not in ('reference','step-base'):
        shape=read(base/'shapes.json')['top']
        assert shape=='62x32:fa2'
        cfg.update(archive=str(out/'archive-v2'),mixed_backbone=shape)
    if stage=='save':
        cfg.update(mode='save',load_device_memory_budget_mib=0)
        assert not (out/'archive-v2').exists()
    if stage in ('restore','step-graph'):
        kv.ARCHIVE=out/'archive-v2'
    folder=out/(stage+'-v2')
    record=launch(folder,cfg,state,lease,read(base/'server.json')['env'],__file__)
    if stage.startswith('step-'):
        step=read(folder/'step.json')
        print('STEP',stage,step['ms'],flush=True)
        if stage=='step-graph':
            assert record['tokens']==read(out/'step-base-v2/result.json')['tokens']
            assert step['chunks']==read(out/'step-base-v2/step.json')['chunks']
    elif stage!='reference':
        assert record['tokens']==read(out/'reference-v2/result.json')['tokens']
    stats=record['execution']
    print('PASS',stage,record['ready_s'],stats['rank_final'][0]['mixed_shapes'],
          stats['rank_final'][0]['prefill_graphs'].get('mixed_by_slot'),stats['memory_budget'],flush=True)


def launch(folder,cfg,state,lease,flags,driver):
    driver=Path(driver)
    folder.mkdir()
    write(folder/'allocation.json',state)
    write(folder/'config.json',cfg)
    env={k:v for k,v in os.environ.items() if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
         and k not in ('LD_PRELOAD','PYTHONPATH','LD_LIBRARY_PATH')}
    env.update(flags)
    assert flags['CUDA_VISIBLE_DEVICES']=='4,5,6,7'
    write(folder/'env.json',flags)
    before=kv.identity(Path(cfg['model']))
    write(folder/'identity.json',before)
    (folder/'source.patch').write_text(kv.git('diff','HEAD','--binary'))
    (folder/'driver.txt').write_bytes(driver.read_bytes())
    command=[kv.PYTHON,'-B','-m','experiments.'+driver.stem,'--child',str(folder)]
    print('START',folder.name,time.strftime('%FT%T%z'),flush=True)
    try:
        with (folder/'server.log').open('w') as log:
            proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                if proc.wait(timeout=240):
                    raise RuntimeError((folder/'server.log').read_text()[-2400:])
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    proc.wait(timeout=30)
    finally:
        pids=kv.gpu_processes(kv.GPUS)
        write(folder/'cleanup.json',dict(gpu_processes=pids,reserve_retained=lease))
        assert not pids
        after=kv.identity(Path(cfg['model']))
        write(folder/'identity-after.json',after)
        assert before==after and digest(driver)==digest(folder/'driver.txt')
    return read(folder/'result.json')


if __name__=='__main__':
    if sys.argv[1:2]==['--child']:
        check(Path(sys.argv[2]))
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--output',type=Path,required=True)
        parser.add_argument('--allocation-id',required=True)
        parser.add_argument('stages',nargs='+',choices=('reference','save','restore','step-base','step-graph'))
        args=parser.parse_args()
        out=args.output.absolute()
        assert out.parent==kv.RUNS and kv.ROOT==Path('/home/kanascale/Ember')
        os.environ.update(kv.FLAGS)
        for stage in args.stages:
            run(out,args.allocation_id,stage)
