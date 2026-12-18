"""Server-local mixed SSE, slow reader and abort against restored Qwen3.5."""
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
import http.client
import json
import os
from pathlib import Path
import socket
import sys
from threading import Thread
import time
from urllib.request import urlopen

from ember.cli import _make_handler
from ember.distributed.text_worker import TextWorker
from ember.execution.text_protocol import TextConfig


def main(out, phase, started):
    archive = out.parents[1]/'text-tasks-20261217/batch2/hybrid/archive'
    c = TextConfig(os.environ['M']+'/Qwen3.5-0.8B','hybrid',128,4,'load',str(archive),
                   block_size=4,num_blocks=129,chunk_size=16)
    e = TextWorker(c)
    ready = time.monotonic()-started
    (out/(phase+'.ready')).touch()
    server = ThreadingHTTPServer(('127.0.0.1',0),_make_handler(e))
    t = Thread(target=server.serve_forever,daemon=True)
    t.start()
    def request(i):
        conn = http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=20)
        conn.connect()
        if i==2:
            conn.sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024)
        start = time.monotonic()
        limit = [5,32,100,96][i]
        prompt = ['The capital of France is','Describe a warm morning. '*7,
                  'Write a numbered list from one to a hundred.', 'Count from 1 to 500.'][i]
        conn.request('POST','/v1/completions',json.dumps(dict(prompt=prompt,max_tokens=limit,stream=True)))
        res = conn.getresponse()
        assert res.status==200,(res.status,res.read())
        text, first = '',None
        for line in res:
            if not line.startswith(b'data: '):
                continue
            if b'[DONE]' in line:
                break
            data = json.loads(line[6:])
            part = data['choices'][0]['text']
            if part:
                text += part
                if first is None:
                    first = time.monotonic()-start
                    if i==3:
                        res.close()
                        conn.close()
                        return dict(disconnected=True)
            if i==2:
                time.sleep(.012)
        conn.close()
        assert text and first is not None
        return dict(first=first,total=time.monotonic()-start,text=text)
    try:
        with ThreadPoolExecutor(4) as pool:
            rows=list(pool.map(request,range(4)))
        assert 'Paris' in rows[0]['text']
        for _ in range(100):
            if not e.scheduler.has_work and not e.execution.state.live:
                break
            time.sleep(.02)
        with urlopen(f'http://127.0.0.1:{server.server_port}/metrics') as r:
            metrics=r.read().decode()
        (out/'metrics.txt').write_text(metrics)
        assert not e.scheduler.has_work and not e.execution.state.live
        assert 'ember_v1_pending_updates 0' in metrics and 'ember_v1_disconnects_total 1' in metrics
        result=dict(ready=ready,rows=rows,stats=e.execution_stats(),config=vars(c))
        (out/'load.json').write_text(json.dumps(result,indent=2))
        print(ready,[(r.get('first'),r.get('total')) for r in rows],metrics[:530])
    finally:
        server.shutdown()
        t.join()
        server.server_close()
        e.close()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
