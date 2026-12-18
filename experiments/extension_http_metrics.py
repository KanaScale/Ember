"""Local TP HTTP checks. Time only on h20, after cumulative LOAD."""
from pathlib import Path
import sys
from experiments.startup_fairness import clock,read,write


def check(engine):
    from ember.cli import _make_handler
    from http.client import HTTPConnection
    from http.server import ThreadingHTTPServer
    from threading import Thread
    import json
    import time
    server=ThreadingHTTPServer(('127.0.0.1',0),_make_handler(engine))
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    def rpc(path,body=None):
        con=HTTPConnection(*server.server_address,timeout=30)
        try:
            con.request('GET' if body is None else 'POST',path,None if body is None else json.dumps(body))
            r=con.getresponse()
            return r.status,r.read().decode()
        finally:
            con.close()
    try:
        text='Repeat exactly: '+'red blue green '*10+'red'
        n=len(engine.tokenizer.encode(text,add_special_tokens=True))
        replies=[]
        for path,salt in [('/generate','tenant-A'),('/generate_stream','tenant-B'),('/generate','tenant-A')]:
            status,body=rpc(path,dict(prompt=text,max_new_tokens=8,cache_salt=salt,timeout_ms=15000,priority=1))
            assert status==200,body
            if path=='/generate_stream':
                events=[s[6:] for s in body.splitlines() if s.startswith('data: ')]
                assert events[-1]=='[DONE]',events
                replies.append(json.loads(events[-2])['output_ids'])
            else:
                replies.append(json.loads(body)['token_ids'])
        assert len(replies[0])==8 and replies[0]==replies[1]==replies[2],replies
        status,body=rpc('/v1/completions',dict(prompt=text,max_tokens=8,cache_salt='tenant-B'))
        assert status==200 and json.loads(body)['usage']['completion_tokens']==8
        status,body=rpc('/generate',dict(prompt=text,max_new_tokens=4096))
        assert status==429,(status,body)
        for _ in range(100):
            output=rpc('/metrics')[1]
            stats=dict(row.rsplit(' ',1) for row in output.splitlines())
            if stats['ember_v1_in_flight']=='0':
                break
            time.sleep(.005)
        expect={'ember_v1_requests_total':5,'ember_v1_in_flight':0,'ember_v1_rejected_total':1,
                'ember_v1_errors_total':1,'ember_v1_output_tokens_total':32,
                'ember_v1_queue_seconds_count':4,'ember_v1_first_token_seconds_count':4,
                'ember_http_completed_total{task="generate",outcome="ok"}':4,
                'ember_http_waits_total{task="generate",reason="token_budget"}':1,
                'ember_http_prefix_total{task="generate",result="miss"}':2,
                'ember_http_prefix_total{task="generate",result="hit"}':2,
                'ember_http_cached_tokens_total{task="generate"}':2*(n-1)}
        assert 'tenant-' not in output
        actual={k:int(stats.get(k,-1)) for k in expect}
        assert expect==actual,(expect,actual)
        return dict(verified=True,matching_ids=replies,metrics=actual)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__=='__main__':
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    folder=Path(sys.argv[1])
    engine=DistributedEngine(ParallelConfig(**read(folder/'config.json')))
    try:
        write(folder/'marks.json',dict(ready=clock()))
        engine.tokenizer.eos_token_id=None
        write(folder/'service.json',check(engine))
    finally:
        engine.close()
        write(folder/'engine.json',engine.execution_stats())
