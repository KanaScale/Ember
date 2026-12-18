"""P41 image fixtures, real chat and native endpoints sharing a token budget."""
import base64,json,os,sys,time
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import Request,urlopen
from experiments.extension_fair import Sink


def main(out,phase,started):
    from ember.cli import _make_handler
    from ember.distributed.text_worker import TextWorker
    from ember.execution.text_protocol import TextConfig
    archive=out.parents[1]/'text-tasks-20261217/vision2/vision/archive'
    c=TextConfig(os.environ['M']+'/Qwen3.5-0.8B','hybrid',256,4,'load',str(archive),
        block_size=4,num_blocks=257,chunk_size=32,vision_cache_mib=1,vision_token_budget=164,max_inflight_requests=4,max_inflight_tokens=1024)
    e=TextWorker(c)
    ready=time.monotonic()-started
    (out/'load.ready').touch()
    from experiments.dynamic_reference import examples,question
    a,b=examples()
    server=ThreadingHTTPServer(('127.0.0.1',0),_make_handler(e))
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    def ask(images):
        parts=[dict(type='image_url',image_url=dict(url='data:image/png;base64,'+
                base64.b64encode(x).decode())) for x in images]
        parts.append(dict(type='text',text='What is the main color of the first image? Answer in one word.'))
        body=dict(max_tokens=4,messages=[dict(role='user',content=parts)])
        now=time.monotonic()
        with urlopen(Request(f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
                             data=json.dumps(body).encode()),timeout=30) as r:
            answer=json.load(r)
        return answer['choices'][0]['message']['content'],time.monotonic()-now,answer['usage']
    try:
        first=ask([a,b])
        again=ask([a,b])
        swap=ask([b,a])
        native=e.submit_images(question(2),[a,b],4).result()
        print(first,again,swap,native,flush=True)
        assert first[0]==again[0]==native['text'] and swap[0]!=native['text']
        assert first[2]['prompt_tokens']==len(e._vision.plan(question(2),[a,b],4).ids)
        assert e._vision.misses==2
        # Keep the stress request alive beyond the normal short color reply.
        from types import SimpleNamespace
        stops=e.stop_tokens
        e.stop_tokens=SimpleNamespace(ids=())
        sink=Sink()
        long=e.submit_images(question(2),[a,b],48,sink=sink)
        assert sink.first.wait(10)
        e.stop_tokens=stops
        waiting=e.submit_images(question(2),[b,a],4)
        t=time.monotonic()
        plain=e.submit_generation('The capital of France is',1,priority=5,timeout_ms=2000).result()
        delay=time.monotonic()-t
        assert not waiting.done() and e._vision.deferrals and long.cancel()
        assert waiting.result(30)['text']==swap[0] and plain['token_ids']==[11751]
        from threading import Event
        entered,release=Event(),Event()
        class Gate:
            def put(self,ids):
                entered.set()
                assert release.wait(10)
        held=e.submit_generation('A B C',16,sink=Gate(),timeout_ms=15)
        assert entered.wait(5)
        try:
            doomed=e.submit_images(question(2),[a,b],4,timeout_ms=1)
            jobs=[e.submit_generation('The capital of France is',1,priority=i) for i in (0,8)]
            time.sleep(.025)
            try:
                e.submit_generation('Paris',1)
                raise AssertionError('overload')
            except BlockingIOError:
                pass
        finally:
            release.set()
        for f in (held,doomed):
            assert isinstance(f.exception(5),TimeoutError)
        assert all(j.result(5)['token_ids']==[11751] for j in jobs)
        stats=e.execution_stats()
        assert not stats['admission']['tokens'] and stats['admission']['rejected']==1
        assert stats['dropped']==2 and not stats['captures'] and not e._vision.active and e._vision.peak==164
        result=dict(ready=ready,cold=first,hot=again,swap=swap,plain=delay,vision=stats['vision'],
                    drops=stats['dropped'],admission=stats['admission'],captures=stats['captures'],replays=stats['replays'])
        (out/'load.json').write_text(json.dumps(result,indent=2))
        print(result)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
        e.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
