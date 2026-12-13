"""The controller stays CPU-only and starts the same worker for TP and EP."""
import subprocess
import sys
from types import SimpleNamespace

import pytest


def test_legacy_imports_share_implementations():
    from ember.distributed import worker
    from ember.distributed.collective import Collective
    from ember.distributed.config import ParallelConfig
    from ember.distributed.dp_engine import DataParallelEngine
    from ember.distributed.engine import DistributedEngine
    from ember import dp_engine, tp_collective, tp_contract, tp_engine, tp_worker

    assert tp_engine.TensorParallelEngine is DistributedEngine
    assert tp_contract.TPConfig is ParallelConfig
    assert tp_collective.TPCollective is Collective
    assert tp_worker.main is worker.main
    assert tp_worker.run is worker.run
    assert dp_engine.DataParallelEngine is DataParallelEngine


def test_controller_import_does_not_load_gpu_stack():
    subprocess.run([sys.executable, "-c", """
import sys
import ember.cli
import ember.distributed.engine
import ember.distributed.dp_engine
import ember.distributed.worker
assert 'torch' not in sys.modules
assert not any(name.startswith('ember.research.') for name in sys.modules)
"""], check=True)


@pytest.mark.skipif(sys.platform != "linux", reason="Worker supervision uses Linux prctl")
def test_ep_worker_entrypoint_and_handshake(tmp_path, monkeypatch):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine

    # Stop after the real PID handshake, before sending any model or GPU work.
    monkeypatch.setenv("EMBER_EARLY_CUDA_INIT", "0")
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    engine = DistributedEngine.__new__(DistributedEngine)
    engine.config = ParallelConfig("unused", world_size=4, attention_tp_size=1, timeout=15)
    engine.devices = ()
    engine.log_dir = tmp_path
    engine._temporary = SimpleNamespace(name=str(tmp_path))
    engine._processes, engine._connections, engine._logs = [], [], []
    from ember.execution.planning import GroupPlan
    engine.identity = {'model': {'model_type': 'qwen3_moe'}}
    engine.group_plan = GroupPlan.resolve(engine.config, 'qwen3_moe')
    engine.saved_attention = None
    commands = []
    engine._send_all = commands.append
    try:
        engine._start_workers()
        assert commands[0]["config"]["attention_tp_size"] == 1
        assert commands[0]["group_plan"].layout.expert_parallel == 4
        assert len(engine._processes) == 4
        for rank, worker in enumerate(engine._processes):
            assert worker.args[1:5] == ["-m", "ember.distributed.worker", "--rank", str(rank)]
            assert worker.poll() is None
    finally:
        engine._stop_workers()
