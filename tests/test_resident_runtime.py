"""CPU contracts for the resident control plane and its fixed-address lease."""
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ember.distributed import resident
from ember.distributed.config import Lifecycle
from ember.weights.weight_layout import WeightLayout
from ember.weights.weight_vmm import BACKING, WEIGHT_BASE, WeightVMM
from tests.test_native_load import pair
from tests.test_resource_schema import scope
from tests.test_weight_layout import AlignedCPUProvider


def test_weight_address_is_part_of_the_archive():
    owner = WeightLayout(pair(), scope(), 'cpu', provider=AlignedCPUProvider('cpu'))
    saved = dict(owner.description(), backing=BACKING)
    addresses = {'weight:left.weight': WEIGHT_BASE}
    assert WeightLayout.restore(saved, addresses).backing == BACKING
    with pytest.raises(ValueError, match='mapping'):
        WeightLayout.restore(saved, {'weight:left.weight': WEIGHT_BASE + 4096})
    with pytest.raises(ValueError, match='mapping'):
        WeightLayout.restore(dict(saved, backing=dict(BACKING, version=2)), addresses)
    owner.close()


def test_weight_mapping_survives_two_generations():
    v = object.__new__(WeightVMM)
    v.base, v.size, v.generation = WEIGHT_BASE, 4096, 0
    v.mapped, v.prop, v.access = False, object(), object()
    v.cuda = driver = Mock()
    driver.cuMemCreate.side_effect = [(0, 117), (0, 118)]
    for f in (driver.cuMemRelease, driver.cuMemMap, driver.cuMemSetAccess,
              driver.cuMemUnmap, driver.cuMemAddressFree):
        f.return_value = (0,)
    for gen in (1, 2):
        v.commit()
        assert v.report()['generation'] == gen
        assert v.report()['resident_bytes'] == 4096
        driver.cuMemMap.assert_called_with(WEIGHT_BASE, 4096, 0, 116 + gen, 0)
        driver.cuMemRelease.assert_called_with(116 + gen)
        with pytest.raises(RuntimeError):
            v.commit()
        v.park()
        assert v.report()['resident_bytes'] == 0
        assert v.base == WEIGHT_BASE
        with pytest.raises(RuntimeError):
            v.park()
    assert driver.cuMemUnmap.call_count == 2
    driver.cuMemAddressFree.assert_not_called()
    v.release(None)
    driver.cuMemAddressFree.assert_called_once_with(WEIGHT_BASE, 4096)


def test_reactivation_requires_a_full_drain():
    cycle = Lifecycle()
    for state in ('resources_ready', 'communication_ready', 'graphs_ready', 'ready'):
        cycle.advance(state)
        with pytest.raises(RuntimeError, match='drained'):
            cycle.reactivate()
    cycle.advance('drained')
    cycle.reactivate()
    cycle.advance('ready')
    assert cycle.history == ['parked', 'reloaded', 'graphs_ready', 'ready']


@dataclass
class Config:
    model: str
    mode: str = 'load'
    world_size: int = 2
    elastic_kv: bool = True
    prefill_graphs: bool = True
    prefill_decode_overlap: bool = True
    uses_init_plan: bool = True
    timeout: int = 30


def test_validate_device_placement_before_prepare(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1,2,6,7')
    with pytest.raises(ValueError, match='visible'):
        resident.ResidentRuntime([0, 1])
    with pytest.raises(ValueError, match='distinct'):
        resident.ResidentRuntime([1, 1])
    assert resident.ResidentRuntime([7, 6]).devices == ('7', '6')


@pytest.fixture
def fake_workers(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1')
    slots = []
    plan = Config('archive-v1')
    plan.images = ('rank-0', 'rank-1')
    monkeypatch.setattr(resident, '_model_identity', lambda cfg: cfg.model)
    monkeypatch.setattr(resident, '_load_plan', lambda cfg, identity: (plan, None))

    class Slot:
        def __init__(self, devices, timeout, log_dir):
            self.log_dir, self.rendezvous, self.prepare_seconds = log_dir, 'file', 1
            self._connections, self._logs = [], []
            self._processes = [SimpleNamespace(pid=len(slots))]
            self.receipts = [dict(state='warm')]
            self.stop = Mock()
            slots.append(self)

        def _send_all(self, command):
            self.command = command

        def _receive_all(self, timeout):
            if self.command['op'] == 'prepare_image':
                return [dict(rank=i, state='prepared', kv_bytes=0, scratch=dict(resident_bytes=0),
                             weight=dict(generation=0, resident_bytes=int(self.command['identity']=='leak')))
                        for i in range(2)]
            assert self.command == dict(op='memory')
            return [dict(used_bytes=2**20), dict(used_bytes=2**21)]

    class Engine:
        def __init__(self, config, *, _resident, **kwargs):
            self.config, self.identity, self.group_plan = config, config.model, plan
            self.saved_attention, self.startup_stages = None, {}
            _resident._acquire(self)
            if config.model == 'bad':
                raise ValueError('failed bind')

        def close(self):
            self.parked = [dict(state='parked')] if self._park_on_close else None

    monkeypatch.setattr(resident, '_preload_tokenizer', lambda: None)
    monkeypatch.setattr(resident, '_Slot', Slot)
    monkeypatch.setattr(resident, 'DistributedEngine', Engine)
    return slots, plan


def test_warm_reuse_identity_and_standby(fake_workers):
    slots, plan = fake_workers
    with resident.ResidentRuntime([0, 1]) as runtime:
        runtime.prepare()
        assert len(slots) == 1
        a = runtime.load(Config('a'))
        assert a.startup_stages['resident'] == 'warm'
        with pytest.raises(ValueError):
            runtime.load(Config('b', mode='save'))
        assert runtime.engine is a
        runtime.prepare()
        assert len(slots) == 2
        assert runtime.unload() == [dict(state='parked')]
        assert a._processes == []
        b = runtime.load(Config('a'))
        assert b.startup_stages['resident'] == 'resume'
        assert b.startup_stages['worker_pids'] == [0]
        plan.model = 'archive-v2'
        c = runtime.load(Config('a'))
        assert c.startup_stages['resident'] == 'warm'
        assert c.startup_stages['worker_pids'] == [1]
        slots[0].stop.assert_called_once()
    slots[1].stop.assert_called_once()
    with pytest.raises(RuntimeError, match='closed'):
        runtime.prepare()


def test_lru_and_failed_bind_cleanup(fake_workers):
    slots, _ = fake_workers
    with resident.ResidentRuntime([0, 1], max_images=2) as runtime:
        for name in ('a', 'b', 'a', 'c'):
            runtime.load(Config(name))
        slots[1].stop.assert_called_once()
        slots[0].stop.assert_not_called()
        runtime.unload(retain=False)
        slots[2].stop.assert_called_once()
        with pytest.raises(ValueError, match='failed bind'):
            runtime.load(Config('bad'))
        slots[3].stop.assert_called_once_with(graceful=False)
        assert runtime.load(Config('a')).startup_stages['resident'] == 'resume'
    slots[0].stop.assert_called_once()


def test_idle_budget_uses_fullest_device(fake_workers):
    slots, _ = fake_workers
    with resident.ResidentRuntime([0, 1], idle_budget_mib=1) as runtime:
        runtime.load(Config('a'))
        runtime.unload()
        slots[0].stop.assert_called_once()
        assert runtime.load(Config('a')).startup_stages['resident'] == 'warm'


def test_prepare_without_engine_then_activate_and_resume(fake_workers):
    slots, _ = fake_workers
    with resident.ResidentRuntime() as runtime:
        cfg = Config('a')
        assert runtime.prepare_image(cfg) == runtime.prepare_image(cfg)
        assert runtime.engine is None and len(slots) == 1
        assert runtime.load(cfg).startup_stages['resident'] == 'activate'
        with pytest.raises(RuntimeError, match='already active'):
            runtime.prepare_image(cfg)
        with pytest.raises(RuntimeError, match='no room'):
            runtime.prepare_image(Config('b'))
        runtime.unload()
        assert runtime.load(cfg).startup_stages['resident'] == 'resume'
    slots[0].stop.assert_called_once()


def test_prepare_failure_does_not_publish_image(fake_workers):
    slots, _ = fake_workers
    with resident.ResidentRuntime() as runtime:
        with pytest.raises(ValueError):
            runtime.prepare_image(Config('a', elastic_kv=False))
        with pytest.raises(RuntimeError, match='incomplete'):
            runtime.prepare_image(Config('leak'))
        slots[0].stop.assert_called_once_with(graceful=False)
        assert not runtime._parked and not runtime.engine
        runtime.prepare_image(Config('a'))
    slots[1].stop.assert_called_once()


def test_prepared_can_be_evicted_before_first_transfer(fake_workers):
    slots, _ = fake_workers
    with resident.ResidentRuntime(idle_budget_mib=1) as runtime:
        with pytest.raises(RuntimeError, match='idle budget'):
            runtime.prepare_image(Config('a'))
        assert not runtime._parked
        slots[0].stop.assert_called_once()


def test_prepared_is_not_ready():
    cycle = Lifecycle()
    for state in ('resources_ready', 'communication_ready', 'graphs_ready'):
        cycle.advance(state)
    cycle.prepare_image()
    with pytest.raises(RuntimeError):
        cycle.advance('ready')
    cycle.reactivate()
    cycle.advance('ready')
    assert cycle.history == ['prepared', 'activated', 'graphs_ready', 'ready']


def test_scratch_layout_and_prime_window():
    from ember.resources.resident_scratch import scratch_plan, prime_window
    from ember.resources.resource_manifest import StorageSpec
    from ember.resources.blas_workspace import BLAS_BYTES
    a = SimpleNamespace(slots=(StorageSpec('x', 8192, 'bfloat16'),))
    slot = StorageSpec('shared', 128 << 20, 'uint8', initialization='zero')
    w = SimpleNamespace(slots=(slot,), bindings=[('prefill.float', 'shared', 0)])
    plan = scratch_plan(a, w)
    assert plan['slots']['prefill/x'][0] >= 8192
    assert prime_window(plan, w, 1024) == (16384, 1024)
    w.bindings.append(('blas.float', 'shared', 0))
    assert prime_window(plan, w, 1024) == (16384, BLAS_BYTES+1024)
    with pytest.raises(ValueError):
        prime_window(plan, w, slot.nbytes)


def test_mapping_window_can_be_replaced_by_full_range():
    from ember.resources.fixed_vmm import FixedVMM
    v = object.__new__(FixedVMM)
    v.base, v.size, v.granule, v.generation = WEIGHT_BASE, 65536, 4096, 0
    v.mapped, v.prop, v.access = False, object(), object()
    v.cuda = c = Mock()
    c.cuMemCreate.return_value = (0, 1)
    for fn in (c.cuMemRelease, c.cuMemMap, c.cuMemSetAccess, c.cuMemUnmap):
        fn.return_value = (0,)
    with pytest.raises(ValueError):
        v.commit(65000, 1024)
    v.commit(8193, 4096)
    c.cuMemMap.assert_called_with(v.base+8192, 8192, 0, 1, 0)
    assert v.report()['resident_bytes'] == 8192
    v.park()
    c.cuMemUnmap.assert_called_once_with(v.base+8192, 8192)
    v.commit()
    assert v.report()['resident_bytes'] == v.size
    v.park()
