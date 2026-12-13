"""Decode rows lead one paged prefill forward; relay resolution stays on device."""
from ember.scheduling.scheduler import ChunkPlan, host_token


def mixed_chunks(decode, prefills):
    # Host packets carry placeholders for device futures. Their leading rows
    # are patched by TokenRelay after H2D, before the embedding is consumed.
    return tuple(ChunkPlan(t.request_id, t.position, (host_token(t.token_id),),
                           (t.write_slot,), (), True) for t in decode.tasks) + tuple(prefills)
