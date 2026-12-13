"""Process-local decode outputs, bridged to fixed graph inputs outside replay.

Two slots per batch permit the current graph to overwrite its shared output
while a successor consumes the preceding token values. No relay pointer is
captured or persisted. The worker completion fence protects host and device reuse.
"""
from .scheduler import DeviceToken


def token_segments(plan):
    """Coalesce contiguous device references into D2D copies (normally one)."""
    segments = []
    for row, task in enumerate(plan.tasks):
        token = task.token_id
        if isinstance(token, DeviceToken):
            if segments and row == segments[-1][0] + segments[-1][2] and token.slot == segments[-1][1] + segments[-1][2]:
                start, source, count = segments[-1]
                segments[-1] = start, source, count + 1
            else:
                segments.append((row, token.slot, 1))
    return segments


class TokenRelay:
    def __init__(self, capacity, rank, *, device='cuda', local_slot=None):
        import torch
        self.capacity, self.rank = capacity, rank
        self.local_slot = local_slot
        self.values = torch.empty(2 * capacity, dtype=torch.int64, device=device)
        self.host = (torch.empty(capacity, dtype=torch.int64, pin_memory=device == 'cuda')
                     if rank == 0 or local_slot is not None else None)
        self.pending = ()
        self.copied_tokens = 0
        self.copy_segments = 0

    def resolve_inputs(self, entry, plan):
        self.resolve_token_ids(entry.token_ids, plan)

    def resolve_token_ids(self, token_ids, plan):
        for row, source, count in token_segments(plan):
            token_ids.narrow(0, row, count).copy_(self.values.narrow(0, source, count))
            self.copied_tokens += count
            self.copy_segments += 1

    def capture(self, output, plan, ticket):
        self.capture_rows(output, tuple(t.request_id for t in plan.tasks), ticket,
                          offset=self.local_slot or 0)

    def capture_rows(self, output, request_ids, ticket, *, offset=0):
        count = len(request_ids)
        target = self.values.narrow(0, (ticket % 2) * self.capacity + offset, count)
        target.copy_(output[:count])
        if self.host is not None:
            self.host[offset:offset+count].copy_(target, non_blocking=True)
            self.pending = self.pending[:offset] + request_ids

    def collect(self):
        # Called only after the worker's CUDA completion event has completed.
        if not self.pending:
            return {}
        offset = self.local_slot or 0
        result = dict(zip(self.pending, self.host[offset:offset+len(self.pending)].tolist()))
        self.pending = ()
        return result
