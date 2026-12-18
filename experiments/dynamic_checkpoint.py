"""GPU graph and visual-state exercise on one Qwen3.5 worker."""
import base64
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import os
from threading import Thread
import time
from urllib.request import Request, urlopen

from ember.cli import _make_handler
from ember.distributed.text_worker import TextWorker
from ember.execution.text_protocol import TextConfig


def run_visual(root, mode, started):
    path = root/'vision'
    config = TextConfig(str(Path(os.environ['M'])/'Qwen3.5-0.8B'), 'hybrid', max_context=256, max_batch=4,
                        mode=mode, archive=str(path/'archive'), block_size=4, num_blocks=257, chunk_size=32,
                        vision_cache_mib=1)
    engine = TextWorker(config)
    import torch
    torch.cuda.synchronize()
    ready = time.monotonic()-started
    (path/(mode+'.ready')).touch()
    from experiments.dynamic_reference import examples, question
    red, blue = examples()
    try:
        q = question(2)
        first = engine.submit_images(q,[red,blue],4).result()
        first_time = time.monotonic()-started
        readings = engine._vision.report()
        assert readings['misses']==2 and readings['hits']==0
        fs = [engine.submit_images(q,imgs,4) for imgs in ([red,blue],[blue,red])]
        fs.append(engine.submit_generation('The capital of France is',1))
        repeat, swap, plain = (f.result() for f in fs)
        assert first==repeat and first['token_ids'] != swap['token_ids'] and plain['token_ids']==[11751]
        assert engine._vision.report()['hits']==4
        # Cancel after one token, then admit another job behind it.
        from queue import Queue
        events = Queue()
        pending = engine.submit_images(question(1),[red],48,sink=events)
        events.get(timeout=30)
        pending.abort()
        assert pending.cancelled()
        server = ThreadingHTTPServer(('127.0.0.1',0),_make_handler(engine))
        thread = Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            body = dict(prompt=q, images=[base64.b64encode(raw).decode() for raw in (red,blue)],max_new_tokens=4)
            req = Request(f'http://127.0.0.1:{server.server_port}/generate',data=json.dumps(body).encode(),
                          headers={'Content-Type':'application/json'})
            with urlopen(req,timeout=30) as res:
                http = json.load(res)
            assert http==first
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
        assert not engine.execution.state.live and not engine.scheduler.has_work
        stats = engine.execution_stats()
        assert stats['dropped']>=1 and stats['replays']>0
        answers = dict(first=first,swap=swap,plain=plain,http=http)
        if mode=='load':
            assert answers==json.loads((path/'save.json').read_text())['answers']
            assert stats['captures']==0 and stats['init']['warmup_forward_calls']==0
        result = dict(config=vars(config),ready=ready,first_time=first_time,answers=answers,
                      stats=stats,initial_cache=readings)
        (path/(mode+'.json')).write_text(json.dumps(result,indent=2))
        print(mode,ready,first_time,answers,stats['vision'],flush=True)
    finally:
        engine.close()
