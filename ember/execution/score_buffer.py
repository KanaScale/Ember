"""One local vocabulary partition, written directly by the existing graph GEMM."""
from contextlib import contextmanager
from functools import partial


class ScoreBuffer:
    def __init__(self, model, rows):
        head = model.lm_head
        if not getattr(model,'greedy_output',False) or not hasattr(head,'greedy'):
            raise ValueError('score graph requires a vocabulary-parallel greedy head')
        self.local = head.weight.new_empty((rows,head.out_features))

    def register_resources(self, resources):
        resources.contract('decode_scores',dict(version=1,layout='local-vocabulary',
                           lifetime='until-next-serial-decode'))
        resources.tensor('decode.scores',self.local,owner='decode-scores')

    @contextmanager
    def capture(self, head):
        original = vars(head).get('greedy')
        head.greedy = partial(head.greedy,scores=self.local)
        try:
            yield
        finally:
            if original is None:
                del head.greedy
            else:
                head.greedy = original

    def report(self):
        return dict(bytes=self.local.nbytes,address=self.local.data_ptr(),shape=list(self.local.shape))
