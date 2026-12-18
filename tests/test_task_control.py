from queue import Queue
from threading import Lock
from types import SimpleNamespace
import pytest
from ember.execution.text_protocol import TextConfig
from ember.distributed.text_worker import TextWorker
from ember.scheduling.admission import Admission


def worker():
    e=TextWorker.__new__(TextWorker)
    e.state='ready'
    e.lock=Lock()
    e.queue=Queue()
    e._admission=Admission(2,6)
    e.config=TextConfig('x','hybrid')
    e.tokenizer=SimpleNamespace(ids=lambda p:p,prepare=lambda b:b['input'])
    return e


def test_options_and_accounting():
    e=worker()
    a=e._generate([1,2],3,priority=8,timeout_ms=10)
    b=e.submit_task(dict(input=[[1],[2]],priority=1))
    assert e._admission.tokens==6
    with pytest.raises(BlockingIOError):
        e._generate([3],1)
    item=e.queue.get()
    assert item.priority==8 and item.deadline
    item.deadline=1
    assert item.expired() and isinstance(a.exception(),TimeoutError)
    assert b.cancel() and not e._admission.tokens
    for kw in (dict(priority=-1),dict(priority=True),dict(timeout_ms=0)):
        with pytest.raises(ValueError):
            e._generate([1],1,**kw)


def test_deferred_codec(tmp_path,monkeypatch):
    import json
    from ember.execution.text_protocol import TextCodec
    cfg=dict(model_type='qwen3_5_text',max_position_embeddings=256,num_attention_heads=4,
             num_key_value_heads=2,linear_num_key_heads=2,linear_num_value_heads=4,intermediate_size=8)
    (tmp_path/'config.json').write_text(json.dumps(dict(text_config=cfg)))
    monkeypatch.setenv('EMBER_TOKENIZER_OVERLAP','1')
    codec=TextCodec(TextConfig(str(tmp_path),'hybrid',mode='load',archive='a',tp_size=2))
    assert codec.deferred and not hasattr(codec,'tokenizer')
