"""Synchronous hybrid scheduling. Only resume a prefix backed by both stores."""
from ember.cache.prefix_cache import PrefixCache
from .scheduler import Scheduler


class _JointPrefix(PrefixCache):
    def match(self, tokens, *, after=0, record=True):
        n, blocks = super().match(tokens, record=False)
        # The bounded snapshot table usually has far fewer entries than tokens.
        length = max((len(p) for p in self.saved if after < len(p) <= n and tokens[:len(p)] == p),
                     default=0)
        if not length:
            return 0, ()
        if record:
            self.hits += 1
            self.hit_tokens += length - after
        return length, blocks[:(length+self.page_size-1)//self.page_size]


class RecurrentScheduler(Scheduler):
    def __init__(self, state, **options):
        super().__init__(**options)
        if self.max_batch > state.plan.slots:
            raise ValueError('each active request needs a state slot')
        self.state = state
        self.prefix = _JointPrefix(self.blocks, self.block_size)
        self.prefix.saved = state.saved

    def _bind(self):
        for key, r in self._active.items():
            if self.state.position.get(key) == r.processed:
                continue
            prefix = (r.cache_prompt + tuple(r.generated))[:r.processed]
            if key in self.state.live:
                self.state.resume(key, prefix)
            else:
                self.state.acquire(key, prefix)

    def _admit(self):
        super()._admit()
        self._bind()

    def _refresh_prefill_prefixes(self):
        super()._refresh_prefill_prefixes()
        self._bind()

    def _publish_prefix(self, request):
        prefix = (request.cache_prompt + tuple(request.generated))[:request.processed]
        self.state.checkpoint(request.request_id, prefix)
        self.prefix.publish(prefix, request.blocks)

    def _enqueue(self, request):
        if request.request_id in self.state.live:
            self.state.release(request.request_id)
        super()._enqueue(request)

    def abort(self, request_id):
        super().abort(request_id)
        if request_id in self.state.live:
            self.state.release(request_id)

    def _retire(self, request):
        super()._retire(request)
        self.state.release(request.request_id)

    def submit_decode(self, *args, **kwargs):
        raise NotImplementedError('recurrent state requires synchronous completion')

    submit_prefill = submit_decode
