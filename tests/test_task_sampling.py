from types import SimpleNamespace
import math
import torch
import pytest
from ember.execution.text_execution import TaskExecution
from ember.execution.text_protocol import TextConfig
from ember.scheduling.sampling import Sampler


def test_score_contract():
    saved=dict(task='hybrid',batch=4,context=256,dtype='bfloat16',result='scores-v1')
    TextConfig('x','hybrid',task_sampling=True).check_archive(saved)
    with pytest.raises(ValueError):
        TextConfig('x','hybrid').check_archive(saved)


def test_mixed_greedy_sampled_and_scores():
    e=TaskExecution.__new__(TaskExecution)
    e.description={}
    logits=torch.tensor([[0.,1.,-3.],[1.,0.,-2.],[1.,4.,0.]])
    def run():
        sampler=Sampler(None,3,[],(),temperature=.7,seed=41,top_k=2,top_p=.9,logprobs=2)
        e.draws={2:sampler.device_draw(SimpleNamespace(generated=[]))}
        return e._select(logits,[1,2,3])
    values=run()
    assert values==run() and values[0]==1 and values[2]==1
    token,info=values[1]
    assert [v['token_id'] for v in info['top_logprobs']]==[0,1]
    assert math.isclose(info['logprob'],float((logits[1].double()/.7).log_softmax(0)[token]),rel_tol=1e-6)
    e.description={'hybrid_tp':dict(rank=1)}
    assert e._select(logits,[1,2,3])==[None]*3
