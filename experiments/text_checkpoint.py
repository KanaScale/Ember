"""Server-local SAVE/LOAD check. Run through experiments.text_allocation on h20."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from ember.distributed.text_worker import TextWorker
from ember.execution.text_protocol import TextConfig

NAMES = {'embed': 'Qwen3-Embedding-0.6B', 'rerank':'Qwen3-Reranker-0.6B', 'hybrid':'Qwen3.5-0.8B'}
QUERY = 'What is the capital of France?'
DOCS = ['Water freezes at zero degrees Celsius.', 'Paris is the capital of France.',
        'Beijing is the capital of China.', 'France is in Europe.']


def run(root, task, mode, started):
    if task == 'vision':
        from experiments.dynamic_checkpoint import run_visual
        return run_visual(root, mode, started)
    path = root/task
    c = TextConfig(str(Path(os.environ['M'])/NAMES[task]), task, max_context=128, max_batch=4,
                   mode=mode, archive=str(path/'archive'), block_size=4, num_blocks=129, chunk_size=16)
    e = TextWorker(c)
    import torch
    try:
        torch.cuda.synchronize()
        ready = time.monotonic()-started
        (path/(mode+'.ready')).touch()
        if task=='hybrid':
            first = e.generate('The capital of France is', 1)
            first_answer = time.monotonic()-started
            futures = [e.submit_generation('The capital of France is'+s,4) for s in (' Paris',' a city')]
            answers = [first['token_ids']]+[f.result()['token_ids'] for f in futures]
            assert answers == [[11751],[13,198,760,6511],[303,279,57109,273]] and e.scheduler.prefix.hit_tokens >= 10, answers
            prompts = [f'Question {i}: Count from one to ten in English. Answer:' for i in range(4)]
            def submit(i):
                return e.submit_generation(prompts[i], 32)
        else:
            assert e.execution.cache is None and e.execution.state is None
            if task=='embed':
                texts = ['Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: '+QUERY,*DOCS]
                values = e.submit_task(dict(input=texts)).result()
                first_answer = time.monotonic()-started
                vectors = torch.tensor([x['embedding'] for x in values['data']])
                torch.testing.assert_close(vectors.norm(dim=1), torch.ones(5))
                answers = (vectors[1:]@vectors[0]).tolist()
                assert max(range(4),key=answers.__getitem__)==1, answers
                def submit(i):
                    return e.submit_task(dict(input=DOCS[i]))
            else:
                values = e.submit_task(dict(query=QUERY, documents=DOCS+['Weather '*200])).result()
                first_answer = time.monotonic()-started
                assert values['results'][0]['index']==1, values
                answers = [r['relevance_score'] for r in sorted(values['results'], key=lambda r:r['index'])]
                def submit(i):
                    return e.submit_task(dict(query=QUERY, documents=[DOCS[i]]))
        first_valid = time.monotonic()-started
        result = dict(task=task,mode=mode,config=vars(c),ready=ready,first_answer=first_answer,first_valid=first_valid,answers=answers)
        if task!='hybrid':
            result['payload_sha256'] = hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()
        if mode=='save' and task=='hybrid':
            batch = [f.result() for f in [submit(i) for i in range(4)]]
            result['steady_sha256'] = hashlib.sha256(json.dumps(batch,sort_keys=True).encode()).hexdigest()
        if mode=='load':
            save = json.loads((path/'save.json').read_text())
            assert save['answers']==answers and save.get('payload_sha256')==result.get('payload_sha256'), (save['answers'],answers)
            assert not e.execution.graphs.capture_calls
            assert e.execution.graphs.materialize_seconds['warmup_forward_calls']==0
            intervals = []
            def wave():
                futures = []
                for i in range(4):
                    a = time.monotonic()
                    f = submit(i)
                    f.add_done_callback(lambda _, start=a: intervals.append(time.monotonic()-start))
                    futures.append(f)
                return [f.result() for f in futures]
            control = wave()
            torch.cuda.synchronize()
            intervals.clear()
            before = time.monotonic()
            rounds = 4 if task=='hybrid' else 32
            replies = [wave() for _ in range(rounds)]
            torch.cuda.synchronize()
            elapsed = time.monotonic()-before
            assert all(batch==control for batch in replies)
            result['steady_sha256'] = hashlib.sha256(json.dumps(control, sort_keys=True).encode()).hexdigest()
            if 'steady_sha256' in save:
                assert result['steady_sha256'] == save['steady_sha256']
            if task=='hybrid':
                tokens = sum(len(r['token_ids']) for r in control)*rounds
                result.update(output_tokens=tokens, output_tps=tokens/elapsed)
            else:
                inputs = sum(r['usage']['prompt_tokens'] for r in control)*rounds
                result.update(input_tps=inputs/elapsed, rows_per_second=4*rounds/elapsed)
            assert len(intervals)==4*rounds
            latencies = sorted(intervals)
            result.update(seconds=elapsed, waves=rounds, submitted_per_wave=4,
                          effective_concurrency=sum(intervals)/elapsed,
                          p50_ms=1000*latencies[len(latencies)//2],
                          p99_ms=1000*latencies[(99*len(latencies)-1)//100])
        result.update(stats=e.execution_stats(), allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20)
        assert result['stats']['replays']
        if task == 'hybrid' and e.execution.layout:
            assert result['stats']['calls']['prefill'] and result['stats']['calls']['decode']
            assert 4 in result['stats']['buckets'] and any(i>4 for i in result['stats']['buckets'])
        else:
            assert result['stats']['graphs']==1
        (path/(mode+'.json')).write_text(json.dumps(result,indent=2))
        print({k:v for k,v in result.items() if k not in ('stats','config')},flush=True)
    finally:
        e.close()
        if e._failure:
            raise e._failure


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],float(sys.argv[4]))
