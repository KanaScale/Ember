"""Per-replica admission. Only constructed for a bounded deployment."""
from threading import Lock


class Admission:
    def __init__(self, requests, tokens):
        self.max_requests, self.max_tokens = requests, tokens
        self.requests = self.tokens = self.rejected = 0
        self.lock = Lock()

    def reserve(self, items):
        count = len(items)
        total = sum(req.capacity_tokens for req, *_ in items)
        with self.lock:
            if ((self.max_requests and self.requests + count > self.max_requests) or
                    (self.max_tokens and self.tokens + total > self.max_tokens)):
                self.rejected += count
                exc = BlockingIOError('replica request or token budget exhausted')
                exc.budget = 'request_budget' if self.max_requests and self.requests+count>self.max_requests else 'token_budget'
                raise exc
            self.requests += count
            self.tokens += total
        for req, future, *_ in items:
            future.add_done_callback(lambda _, n=req.capacity_tokens: self.release(n))

    def release(self, tokens):
        with self.lock:
            self.requests -= 1
            self.tokens -= tokens

    def stats(self):
        with self.lock:
            return dict(requests=self.requests, tokens=self.tokens, rejected=self.rejected,
                        max_requests=self.max_requests, max_tokens=self.max_tokens)
