"""Server-local hybrid TP1/TP2 graph restore and fixed C4 stream window."""
from pathlib import Path
import json,os,sys,time
from experiments.extension_fair import Sink


def main(out,mode,started):
    if mode=='cli':
        # Test parser, inherited control FDs and rank shutdown on an existing TP2 archive.
        import subprocess
        run=Path(os.environ['EMBER_HYBRID_RUN'])
        cmd=[sys.executable,'-B','-m','ember.cli','--model',os.environ['M']+'/Qwen3.5-0.8B',
             '--task','hybrid','--tp-size','2','--mode','load','--archive',str(run/'archive'),
             '--max-context','128','--max-batch','4','--block-size','4','--num-blocks','129',
             '--prefill-chunk-size','16','--prompt','Count the numbers from one to one hundred: 1, 2, 3, 4,',
             '--max-new-tokens','8']
        result=json.loads(subprocess.check_output(cmd,text=True).strip().splitlines()[-1])
        assert result['token_ids']==json.loads((run/'control.json').read_text())['ids'][0][:8]
        (out/'cli.json').write_text(json.dumps(dict(command=cmd,result=result)))
        print(result)
        return
    from ember.distributed.text_worker import TextWorker
    from ember.execution.text_protocol import TextConfig
    compare = mode in ('serial','overlap')
    if compare:
        os.environ['EMBER_TOKENIZER_OVERLAP'] = str(int(mode=='overlap'))
    fixture = Path(os.environ['EMBER_HYBRID_RUN']) if compare else out
    tp = 1 if mode=='control' else 2
    archive = out.parents[1]/'text-tasks-20261217/batch2/hybrid/archive' if tp==1 else fixture/'archive'
    c = TextConfig(os.environ['M']+'/Qwen3.5-0.8B','hybrid',128,4,'load' if tp==1 or compare else mode,
                   str(archive),block_size=4,num_blocks=129,chunk_size=16,tp_size=tp)
    e = TextWorker(c)
    try:
        ready = time.monotonic()-started
        (out/(mode+'.ready')).touch()
        print('ready',ready,flush=True)
        from ember.distributed.hybrid_group import probe
        import numpy as np
        prompt='Count the numbers from one to one hundred: 1, 2, 3, 4,'
        ids=e.tokenizer.ids(prompt)
        scores=e._group.call('probe',ids) if tp>1 else probe(e.execution,ids)
        if tp==1:
            np.save(out/'scores.npy',scores)
        ref=np.load(fixture/'scores.npy')
        rel=float(np.linalg.norm(ref-scores)/np.linalg.norm(ref))
        print('logits',rel,scores.argmax(),ref.argmax(),flush=True)
        assert np.isfinite(scores).all() and rel<.05 and scores.argmax()==ref.argmax()
        first=e.generate(prompt,12)
        before=e.execution_stats()['hits']
        assert e.generate(prompt,12)==first and e.execution_stats()['hits']>before
        sink=Sink()
        job=e.submit_generation(prompt,85,sink=sink)
        assert sink.first.wait(20) and job.cancel()
        assert e.generate(prompt,12)==first
        prompts=[prompt,'Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday, '*2,
                 'Repeat: red blue green '*3,'Count from 1 to 100: 1, 2, 3,']
        def wave():
            sinks=[Sink() for _ in prompts]
            t=time.monotonic()
            jobs=[e.submit_generation(p,64,sink=s) for p,s in zip(prompts,sinks)]
            rows=[j.result(60)['token_ids'] for j in jobs]
            elapsed=time.monotonic()-t
            ticks=sorted(x for s in sinks for x in s.times)
            assert len(ticks)==256 and max(s.times[0] for s in sinks)<ticks[63]<ticks[191]<min(s.times[-1] for s in sinks)
            return rows,elapsed,ticks[191]-ticks[63],sum(s.times[0]-t for s in sinks)/4
        warm=wave()[0]
        runs=[wave() for _ in range(3)]
        assert all(r[0]==warm for r in runs)
        stats=e.execution_stats()
        assert stats['dropped'] and not stats['preemptions'] and not e.scheduler.has_work
        assert bool(stats['captures'])==(mode=='save')
        assert not e.execution.state.live
        result=dict(ready=ready,rel=rel,ids=warm,stats=stats,tps=384/sum(r[2] for r in runs),
                    overall=768/sum(r[1] for r in runs),ttft=sum(r[3] for r in runs)/3)
        if tp==2:
            base=json.loads((fixture/'control.json').read_text())['ids']
            result['matches']=[sum(i==j for i,j in zip(a,b)) for a,b in zip(base,warm)]
        if mode=='load' or compare:
            assert warm==json.loads((fixture/'save.json').read_text())['ids']
        (out/(mode+'.json')).write_text(json.dumps(result,indent=2))
        print(result['tps'],result['overall'],result.get('matches'),stats['hits'],flush=True)
    finally:
        e.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
