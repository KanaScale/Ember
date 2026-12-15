"""Bootstrap ownership, rebinding and no-torch host preparation."""
import ctypes as ct
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

from ember.weights import native_load as native
from ember.weights.weight_vmm import BACKING, WEIGHT_BASE


def test_bootstrap_does_not_import_torch():
    code = ('from ember.distributed import bootstrap,worker; '
            'from ember.weights import native_load,weight_layout; '
            'from ember.execution import image; import sys; assert "torch" not in sys.modules')
    subprocess.run([sys.executable, '-B', '-c', code], env=dict(os.environ, CUDA_VISIBLE_DEVICES=''),
                   check=True)


def case(monkeypatch, *, fresh=True, error=0):
    events = []
    monkeypatch.setattr(native, '_api', lambda lib: None)
    class Reader:
        def __init__(self, *args):
            self.timings = {}
        def prepare_host(self, size, views):
            self.host_plan = (b'bytes', 1, 1, [1], size, views)
        def close(self):
            events.append('files')

    class Library:
        def ember_load_start(self, primary, base, size, reserve, *args):
            assert base == WEIGHT_BASE and reserve == fresh and size == 1024
            events.append('submit')
            return 42
        def ember_load_admit(self, job):
            events.append('admit')
        def ember_load_adopt(self, job, span, granule, stamp):
            span._obj.value = 4096
            granule._obj.value = 4096
            stamp._obj.value = 1.5
            events.append('adopt')
            return 0
        def ember_load_finish(self, job, stats):
            rec = ct.cast(stats, ct.POINTER(native.LoadStats)).contents
            rec.io.bytes, rec.io.chunks, rec.finish = 1024, 1, 3.
            events.append('finish')
            return error
        def ember_load_close(self, job):
            events.append('drain')
    monkeypatch.setattr(native, 'IndexedWeights', Reader)
    mapping = NS(base=0 if fresh else WEIGHT_BASE, size=4096, mapped=False, generation=0 if fresh else 1)
    layout = NS(backing=BACKING, expected_base=WEIGHT_BASE, plan=NS(slots=[NS(nbytes=1024)]),
                mapping=None if fresh else mapping, views={})
    args = NS(handle=1, lib=Library()), None, NS(model='x',world_size=1), NS(
        weight_indices=['i'], weight_transfers=['t']), 0, layout
    return args, mapping, events


@pytest.mark.parametrize('fresh', [True,False])
def test_mapping_and_content_fences(monkeypatch, fresh):
    args, mapping, events = case(monkeypatch, fresh=fresh)
    job = native.NativeLoad(*args)
    assert job.adopt(mapping,1024) == 1.5
    assert mapping.generation == (1 if fresh else 2) and mapping.base == WEIGHT_BASE
    assert mapping.mapped and 'data_ready_monotonic' not in job.metrics
    job.consume()
    job.close()
    assert job.metrics['bytes'] == 1024 and not job.metrics['host_staging_live_bytes']
    assert events == ['submit','admit','adopt','finish','drain','files']


def test_failed_and_cancelled_native_transfer(monkeypatch):
    args, mapping, events = case(monkeypatch, error=-2)
    job = native.NativeLoad(*args)
    job.adopt(mapping,1024)
    with pytest.raises(RuntimeError,match='transfer failed'):
        job.finish_transfer()
    assert events[-2:] == ['drain','files']
    assert 'data_ready_monotonic' not in job.metrics
    args, mapping, events = case(monkeypatch)
    job = native.NativeLoad(*args, hold=True)
    with pytest.raises(ValueError):
        job.adopt(mapping,2048)
    job.close()
    assert events == ['submit','drain','files'] and not mapping.mapped


def test_reject_fallback_and_live_mapping(monkeypatch):
    args, _, events = case(monkeypatch, fresh=False)
    args[-1].mapping.mapped = True
    with pytest.raises(ValueError,match='parked'):
        native.NativeLoad(*args)
    args[-1].backing = None
    with pytest.raises(ValueError,match='VMM'):
        native.NativeLoad(*args)
    assert not events
