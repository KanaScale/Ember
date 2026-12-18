"""Exercise actual CLI parsing + HTTP and Python with the same restored archive."""
import json
import os
from pathlib import Path
import sys
import time
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import Request, urlopen


def main(out, phase, start):
    from ember import cli
    from ember.execution.text_protocol import TextConfig
    from ember.distributed.text_worker import TextWorker
    model = os.environ['M']+'/Qwen3.5-0.8B'
    archive = str(out.parent/os.getenv('EMBER_MTP_TEST_ARCHIVE','mtp2')/'archive')
    prompt = 'Count from 1 to 100: 1, 2, 3,'
    def check(engine, *_):
        ready = time.monotonic()-start
        (out/(phase+'.ready')).touch()
        server = ThreadingHTTPServer(('127.0.0.1',0),cli._make_handler(engine))
        t = Thread(target=server.serve_forever,daemon=True)
        t.start()
        def request(path,body=None):
            req = Request('http://127.0.0.1:'+str(server.server_port)+path,
                          json.dumps(body).encode() if body else None)
            with urlopen(req,timeout=30) as r:
                return json.load(r)
        try:
            rows = []
            for opt in ({},{'speculative_tokens':1}):
                body = dict(prompt=prompt,model=engine.tokenizer.name,max_tokens=16,**opt)
                rows.append(request('/v1/completions',body)['choices'][0]['text'])
            stats = request('/stats')
            assert rows[0]==rows[1] and rows[0] and stats['mtp_requests']==1
            assert stats['capabilities']['mtp_depth']==1 and stats['captures']==0
            result = dict(ready=ready,text=rows[0],keys=stats['graph_keys'],caps=stats['capabilities'],
                          replays=stats['replays'])
            if phase=='cli':
                ref=json.loads((out/'python.json').read_text())
                assert all(result[k]==ref[k] for k in ('text','keys','caps','replays'))
            print(result)
            (out/(phase+'.json')).write_text(json.dumps(result,indent=2))
        finally:
            server.shutdown()
            t.join()
            server.server_close()
            engine.close()
    if phase=='cli':
        cli._serve = check
        cli.main(['--task','hybrid','--mtp','--model',model,'--mode','load','--archive',archive,
                  '--max-context','128','--block-size','4','--num-blocks','129','--prefill-chunk-size','16'])
    else:
        check(TextWorker(TextConfig(model,'hybrid',128,4,'load',archive,block_size=4,
                                    num_blocks=129,chunk_size=16,mtp=True)))


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],float(sys.argv[3]))
