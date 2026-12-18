import pytest
from queue import Empty
from ember.stream_output import StreamBuffer, Metrics, IncrementalText, Observation


def test_coalesced_snapshots_preserve_terminal_ids():
    m = Metrics()
    queue = StreamBuffer(m,2)
    for k in range(10):
        queue.put(tuple(range(k+1)))
    queue.put(None)
    assert queue.get()==tuple(range(9))
    assert queue.get()==tuple(range(10))
    assert queue.get() is None and m.values['pending_updates']==0
    assert m.values['coalesced_updates_total']==8
    other = StreamBuffer(m)
    with pytest.raises(Empty):
        other.get(timeout=.001)
    other.put((1,))
    other.discard()
    other.put((1,2))
    assert other.get() is None and not m.values['pending_updates']


def test_incremental_skip_and_partial_utf8():
    from types import SimpleNamespace
    from tokenizers import Tokenizer, decoders, models
    t = Tokenizer(models.WordLevel({'<0xE4>':0,'<0xB8>':1,'<0xAD>':2,'!':3}))
    t.decoder = decoders.ByteFallback()
    m = Metrics()
    decoder = IncrementalText(SimpleNamespace(tokenizer=t),m)
    assert decoder.update([0])==''
    assert decoder.update([0,1,2,3])=='中!'
    assert decoder.update([0,1,2,3])=='中!'
    assert m.values['incremental_tokens_total']==4


def test_queue_first_and_tpot(monkeypatch):
    times = iter([1.,1.1,1.2,1.6])
    monkeypatch.setattr('ember.stream_output.time.monotonic',lambda:next(times))
    m = Metrics()
    obs = Observation(m,.95,None)
    obs.admitted()
    obs.put([1])
    obs.put([1,2,3])
    obs.done(None)
    assert m.values['tpot_seconds_sum']==pytest.approx(.2)
    assert m.values['first_token_seconds_sum']==pytest.approx(.25)
    assert m.values['queue_seconds_sum']==pytest.approx(.1)
    assert b'ember_v1_tpot_seconds_bucket{le="+Inf"} 1' in m.render()
