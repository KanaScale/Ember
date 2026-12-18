from types import SimpleNamespace

import numpy as np
import pytest

from ember.scheduling.sampling import Sampler, select
from ember.scheduling.scheduler import Request


def test_speculation():
    from ember.scheduling.speculation import lookup, accepted
    assert lookup((1,2,3,4,1,2),2)==(3,4)
    assert lookup((1,2,3),3)==()
    assert accepted((1,2,3),[1,2,3,4])==[1,2,3,4]
    assert accepted((1,2,3),[1,4,3,4])==[1,4]
    assert accepted((1,2,3),[5,4,3,4])==[5]


def test_registration_and_backend(tmp_path,monkeypatch):
    from dataclasses import asdict
    import json, sys
    from ember.distributed.config import ParallelConfig
    from ember.models import adapter
    from ember.distributed.engine import _model_identity
    from ember.execution.planning import select_attention
    from ember.distributed import config as cfg_module
    monkeypatch.setattr(cfg_module,'MODEL_REGISTRY',{})
    adapter.register_model('example', 'my_test_decoder:Adapter',revision='v3')
    with pytest.raises(ValueError):
        adapter.register_model('example','my_test_decoder:Adapter',revision='v3')
    path=tmp_path/'config.json'
    path.write_text(json.dumps(dict(model_type='example',num_attention_heads=8,hidden_size=256)))
    cfg=ParallelConfig(model=str(tmp_path),attention='auto')
    assert cfg.attention=='torch' and cfg.adapter_spec['revision']=='v3'
    assert _model_identity(cfg)['configuration']['adapter_spec']==cfg.adapter_spec
    assert 'my_test_decoder' not in sys.modules
    monkeypatch.setattr(cfg_module,'MODEL_REGISTRY',{})
    child=ParallelConfig(**asdict(cfg))
    assert child.compatibility()==cfg.compatibility()
    plugin=SimpleNamespace(Adapter=type('Adapter',(adapter.DenseTPAdapter,),
        {'__init__': lambda self,config,plan:setattr(self,'plan',plan)}))
    monkeypatch.setitem(sys.modules,'my_test_decoder',plugin)
    assert adapter.model_adapter(child,dict(model_type='example'),42).plan==42
    (tmp_path/'complete.json').write_text(json.dumps(dict(identity=dict(configuration=dict(attention='flashinfer')))))
    assert select_attention(tmp_path,'bfloat16',2,'load',tmp_path)=='flashinfer'
    assert 'adapter_spec' not in ParallelConfig(model='unset').compatibility()


def test_chat_options_and_template():
    from ember.serving import options, make_input, probabilities
    assert options(dict(temperature=0,max_tokens=3),True)=={}
    assert options(dict(response_format={'type':'json_schema','json_schema':{'schema':{'type':'string'}}}),
                   True)==dict(json_schema={'type':'string'})
    assert options(dict(logprobs=True,top_logprobs=2),True)==dict(logprobs=2)
    with pytest.raises(ValueError):
        options(dict(n=3),False)
    with pytest.raises(ValueError):
        options(dict(unrecognized=True),False)
    codec=Codec()
    codec.apply_chat_template=lambda messages,**opts: (messages,opts)
    messages, opts = make_input(codec,dict(messages=[dict(role='user',content=[dict(type='text',text='hi')])]),True)
    assert messages[0]['content']=='hi' and not opts['enable_thinking']
    data = [dict(token_id=0,logprob=-1.,top_logprobs=[dict(token_id=1,logprob=-.2)])]
    assert probabilities(codec,data,False)['tokens']==['a']
    assert probabilities(codec,data,True)['content'][0]['top_logprobs'][0]['token']=='b'


def test_endpoints():
    import json
    from concurrent.futures import Future
    from http.server import ThreadingHTTPServer
    from threading import Thread
    from http.client import HTTPConnection
    from ember.cli import _make_handler
    class Engine:
        config=SimpleNamespace(model='tiny',max_context=64)
        identity={'model':{'vocab_size':5}}
        stop_tokens=SimpleNamespace(resolve=lambda x:())
        tokenizer=Codec()
        tokenizer.eos_token_id=1
        tokenizer.encode=lambda s,**kwargs:[0]
        tokenizer.apply_chat_template=lambda x,**kwargs:[0]
        def submit_generation(self,ids,limit,sink,**kwargs):
            f=Future()
            sink.put([0])
            sink.put([0,1])
            f.set_result({'token_ids':[0,1],'text':'a' if 'stop' in kwargs else 'ab'})
            return f
    server=ThreadingHTTPServer(('127.0.0.1',0),_make_handler(Engine()))
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    def post(payload):
        c=HTTPConnection(*server.server_address,timeout=3)
        try:
            c.request('POST','/v1/chat/completions',json.dumps(payload))
            resp=c.getresponse()
            return resp.status,resp.read().decode()
        finally:
            c.close()
    try:
        req=dict(messages=[dict(role='user',content='x')],max_tokens=2)
        assert post(dict(req,model='unknown'))[0]==404
        assert post(dict(req,max_tokens=-1))[0]==400
        assert json.loads(post(req)[1])['choices'][0]['message']['content']=='ab'
        status, body = post(dict(req,stop='b',stream=True))
        assert status==200 and body.endswith('data: [DONE]\n\n')
        parts=[json.loads(t[6:]) for t in body.splitlines() if t.startswith('data: {')]
        assert ''.join(p['choices'][0]['delta'].get('content','') for p in parts)=='a'
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_tool_schema():
    from ember.scheduling.constraints import tool_schema
    tool = dict(type='function',function=dict(name='add',parameters={'type':'object'}))
    assert tool_schema([tool],'required')['properties']['name']==dict(const='add')
    assert len(tool_schema([tool],'auto')['anyOf'])==2
    with pytest.raises(ValueError):
        tool_schema([tool],'other')


class Codec:
    def decode(self, tokens, **kwargs):
        return ''.join('abcde'[i] for i in tokens)


def test_sampling():
    for args in [dict(top_k=-1),dict(top_p=0),dict(stop=['']),dict(temperature=float('nan')),
                 dict(seed=-1),dict(stop_token_ids=[5]),dict(logprobs=21)]:
        with pytest.raises(ValueError):
            Sampler(Codec(),5,[],[],**args)
    r = Request('q',(1,),3)
    s = Sampler(Codec(),5,[],[4],stop='ab',logprobs=3,min_tokens=1)
    r.generated.append(s.choose([3,2,1,0,4],r))
    assert r.generated==[0] and s.reason=='length'
    assert s.choose([0,4,2,1,3],r)==1 and s.text=='' and r.eos_token_ids==(1,)
    assert s.records[0]['logprob']==pytest.approx(-np.log(np.exp([0,-1,-2,-3]).sum()))
    t = Sampler(Codec(),5,[],[],top_p=.2,temperature=.8,seed=1,frequency_penalty=4)
    assert t.choose([3,2,1,0,0],r)==0 and t.choose([3,2,1,0,0],r)==1


def test_shard_selection_with_padding():
    a,b = Request('a',(1,),3),Request('b',(2,),3)
    engine = SimpleNamespace(identity={'model':{'vocab_size':5}},
        _sampling={'a':Sampler(Codec(),5,[],[],logit_bias={3:10})})
    chunks = [np.array([[0,2,3],[1,2,0]],np.float32),np.array([[1,0,20],[1,4,8]],np.float32)]
    assert select(engine,[{'scores':x.tobytes()} for x in chunks],[a,b])=={'a':3,'b':4}
