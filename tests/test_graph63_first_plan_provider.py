"""CPU contract tests for the isolated graph-63 first-plan probe.

The real SGLang/FlashInfer CUDA path is deliberately not imported here.
"""

import __future__
import ast
import contextlib
from pathlib import Path
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / (
    "experiments/results/h20-2026-11-30-s1-first-plan-cpu-provider/source/"
    "python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py"
)
FLASHINFER_SOURCE = SOURCE.parents[2] / "layers/attention/flashinfer_backend.py"
CURRENT_FORK_SOURCE = ROOT / (
    "tests/fixtures/sglang-static-preparation/python/sglang/srt/"
    "model_executor/runner/decode_cuda_graph_runner.py"
)


def load_probe(namespace, source=SOURCE):
    tree = ast.parse(source.read_text(encoding="utf-8"))
    helper = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_graph63_plan_tensor_token"
    )
    runner = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DecodeCudaGraphRunner"
    )
    methods = [
        node for node in runner.body
        if isinstance(node, ast.FunctionDef)
        and node.name in (
            "probe_graph63_first_decode_plan",
            "_probe_graph63_first_decode_plan_locked",
        )
    ]
    assert len(methods) == 2
    module = ast.fix_missing_locations(
        ast.Module(
            body=[
                helper,
                ast.ClassDef(
                    name="ProbeHost", bases=[], keywords=[], body=methods,
                    decorator_list=[],
                ),
            ],
            type_ignores=[],
        )
    )
    exec(compile(module, str(source), "exec"), namespace)
    return namespace["ProbeHost"]


def load_flashinfer_begin_forward(namespace):
    tree = ast.parse(FLASHINFER_SOURCE.read_text(encoding="utf-8"))
    updater = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "FlashInferIndicesUpdaterDecode"
    )
    method = next(
        node for node in updater.body
        if isinstance(node, ast.FunctionDef) and node.name == "call_begin_forward"
    )
    module = ast.fix_missing_locations(
        ast.Module(
            body=[ast.ClassDef(
                name="Updater", bases=[], keywords=[], body=[method],
                decorator_list=[],
            )],
            type_ignores=[],
        )
    )
    exec(
        compile(
            module, str(FLASHINFER_SOURCE), "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    return namespace["Updater"]


class FakeScalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class FakeStorage:
    def __init__(self, ptr):
        self.ptr = ptr
        self._cdata = ptr + 1

    def data_ptr(self):
        return self.ptr

    def nbytes(self):
        return 256


class FakeTensor:
    next_ptr = 1000

    def __init__(self, value=0, *, log=None, name="tensor"):
        self.values = [value]
        self.log = log
        self.name = name
        self.ptr = FakeTensor.next_ptr
        FakeTensor.next_ptr += 256
        self.storage = FakeStorage(self.ptr)
        self.shape = (1,)
        self.dtype = "torch.int32"
        self.device = "cuda:0"

    def fill_(self, value):
        if self.log is not None:
            self.log.append("fill:" + self.name)
        self.values[:] = [value]
        return self

    def __getitem__(self, key):
        return FakeScalar(self.values[0])

    def data_ptr(self):
        return self.ptr

    def untyped_storage(self):
        return self.storage

    def stride(self):
        return (1,)

    def storage_offset(self):
        return 0


class FakeEvent:
    def __init__(self, log):
        self.log = log

    def record(self, stream):
        self.log.append("event.record")

    def synchronize(self):
        self.log.append("event.synchronize")

    def query(self):
        return True


class FlashInferAttnBackend:
    def __init__(self, log):
        self.log = log
        self.num_wrappers = 1
        self.decode_cuda_graph_metadata = {}
        self.workspace_buffer = FakeTensor(name="workspace")
        self.kv_last_page_len = FakeTensor(name="last_page")
        self.kv_indptr = [FakeTensor(name="indptr")]
        self.cuda_graph_kv_indices = [FakeTensor(name="indices")]
        self.fail_plan = False
        self.replace_storage = False
        self.change_stream = None
        self.on_replan = None

    def init_forward_metadata_out_graph(self, batch, in_capture=False):
        if in_capture:
            self.log.append("first.plan")
            if self.fail_plan:
                self.host_override.global_override_indptr_cpu = object()
                raise RuntimeError("plan failed")
            workspace = self.workspace_buffer
            self.decode_cuda_graph_metadata[1] = [
                SimpleNamespace(
                    _cached_module=object(), _plan_info=object(),
                    _float_workspace_buffer=workspace,
                    _int_workspace_buffer=FakeTensor(),
                    _pin_memory_int_workspace_buffer=FakeTensor(),
                    _paged_kv_indptr_buf=self.kv_indptr[0],
                    _paged_kv_indices_buf=self.cuda_graph_kv_indices[0],
                    _paged_kv_last_page_len_buf=self.kv_last_page_len,
                )
            ]
            if self.replace_storage:
                self.cuda_graph_kv_indices = [FakeTensor(name="new_indices")]
        else:
            self.log.append("fast.replan")
            if self.on_replan is not None:
                self.on_replan()
            if self.change_stream is not None:
                self.change_stream()


class FakeManager:
    def __init__(self, log):
        self.log = log
        self.current_epoch = 7
        self.fail_exit = False

    def _check(self, lease, receipt, runner):
        self.log.append("owner.check")
        if (
            lease.scope != "rank0-generation7"
            or lease.epoch != self.current_epoch
            or receipt is not runner.model_runner.workspace_init_receipt
        ):
            raise RuntimeError("owner or workspace receipt changed")

    @contextlib.contextmanager
    def exclusive_first_plan(self, lease, receipt, runner):
        # Deliberately lazy: checking only the factory call must not pass.
        self._check(lease, receipt, runner)
        self.log.append("exclusive.enter")
        try:
            yield
        finally:
            self.log.append("exclusive.exit")
        if self.fail_exit:
            raise RuntimeError("lease exit failed")

    def assert_first_plan_current(self, lease, receipt, runner):
        # Separate synchronous check is required while exclusion is held.
        self._check(lease, receipt, runner)


class FirstPlanProbeTests(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.capture_flag = False
        self.active_stream = None
        self.stream = object()
        log = self.log

        @contextlib.contextmanager
        def graph_capture(*, stream):
            log.append("outer.enter")
            self.active_stream = stream
            try:
                yield SimpleNamespace(stream=stream)
            finally:
                self.active_stream = None
                log.append("outer.exit")
                if self.inject_pending_on_exit:
                    self.ca_comm._pending_graph_inputs.append((1, 2))

        @contextlib.contextmanager
        def cuda_stream(stream):
            old = self.active_stream
            self.active_stream = stream
            log.append("final_stream.enter")
            try:
                yield
            finally:
                self.active_stream = old
                log.append("final_stream.exit")

        @contextlib.contextmanager
        def forward_context(context, *, forward_batch):
            log.append("forward_context.enter")
            try:
                yield
            finally:
                log.append("forward_context.exit")

        cuda = SimpleNamespace(
            is_current_stream_capturing=lambda: self.capture_flag,
            current_stream=lambda: self.active_stream,
            Event=lambda: FakeEvent(log),
            stream=cuda_stream,
            synchronize=lambda device: log.append("device.synchronize"),
        )
        self.ca_comm = SimpleNamespace(_pending_graph_inputs=[], _num_registered_rows=0)
        self.inject_pending_on_exit = False
        namespace = {
            "torch": SimpleNamespace(cuda=cuda),
            "graph_capture": graph_capture,
            "get_or_create_global_graph_capture_stream": lambda: self.stream,
            "forward_context": forward_context,
            "ForwardContext": lambda **kw: kw,
            "ForwardMode": SimpleNamespace(DECODE="DECODE"),
            "get_parallel": lambda: SimpleNamespace(
                tp_group=SimpleNamespace(ca_comm=self.ca_comm)
            ),
            "flashinfer_backend_module": SimpleNamespace(
                global_override_indptr_cpu=None,
                global_override_window_indptr_cpu=None,
            ),
        }
        self.namespace = namespace
        self.host_override = namespace["flashinfer_backend_module"]
        Host = load_probe(namespace)
        self.runner = Host()
        self.runner.graph63_static_prepared = True
        self.runner.device = "cuda:0"
        self.runner.graph63_capture_complete = False
        self.runner.graph63_static_bucket = (
            "DECODE", 1, tuple(range(1, 65)), 64, 64, 1
        )
        self.runner.seq_len_fill_value = 1
        self.runner.attn_backend = FlashInferAttnBackend(log)
        self.runner.attn_backend.host_override = self.host_override
        self.runner.buffers = SimpleNamespace(
            seq_lens=FakeTensor(log=log, name="seq_lens"),
            seq_lens_cpu=FakeTensor(log=log, name="seq_lens_cpu"),
            req_pool_indices=FakeTensor(log=log, name="req_index"),
            reset_index_buffers=lambda: log.append("reset.indices"),
        )
        self.runner.backend = SimpleNamespace(
            capture_session=lambda stream: self._capture_session(stream)
        )
        self.runner.tbo_plugin = SimpleNamespace(
            capture_one_batch_size=lambda batch, num_tokens: log.append("tbo.noop")
        )
        self.runner.model_context = lambda: self._model_context()
        self.runner.capture_prepare = self._capture_prepare
        self.runner.model_runner = SimpleNamespace(
            graph63_static_decode_runner=self.runner,
            decode_cuda_graph_runner=None,
            graph63_decode_capture_calls=0,
            graph63_owner_manager=None,
            workspace_init_receipt=object(),
            req_to_token_pool=SimpleNamespace(
                req_to_token=FakeTensor(name="req_map")
            ),
        )
        self.lease = SimpleNamespace(scope="rank0-generation7", epoch=7)

    @contextlib.contextmanager
    def _model_context(self):
        self.log.append("model_context.enter")
        try:
            yield
        finally:
            self.log.append("model_context.exit")

    @contextlib.contextmanager
    def _capture_session(self, stream):
        self.log.append("capture_session.enter")
        try:
            yield
        finally:
            self.log.append("capture_session.exit")

    def _capture_prepare(self, bs, *, num_tokens):
        self.log.append("capture_prepare")
        self.assertEqual((bs, num_tokens), (1, 1))
        batch = SimpleNamespace(
            forward_mode="DECODE", batch_size=1,
            seq_lens=self.runner.buffers.seq_lens,
            seq_lens_cpu=self.runner.buffers.seq_lens_cpu,
            req_pool_indices=self.runner.buffers.req_pool_indices,
        )
        return batch, self.runner.attn_backend, None

    def connect_fake_manager(self):
        self.runner.model_runner.graph63_owner_manager = FakeManager(self.log)

    def probe(self):
        return self.runner.probe_graph63_first_decode_plan(
            owner_lease=self.lease,
            workspace_receipt=self.runner.model_runner.workspace_init_receipt,
        )

    def test_current_fork_requires_its_zeroed_workspace_receipt(self):
        self.runner.__class__ = load_probe(self.namespace, CURRENT_FORK_SOURCE)
        self.connect_fake_manager()
        with self.assertRaisesRegex(RuntimeError, "own zeroed workspace"):
            self.probe()
        self.assertEqual(self.log, [])

        workspace = self.runner.attn_backend.workspace_buffer
        storage = workspace.untyped_storage()
        receipt = dict(tensor=workspace, storage_token=storage._cdata,
                       data_ptr=workspace.data_ptr(), nbytes=storage.nbytes(),
                       device=str(workspace.device),
                       completion_event=FakeEvent(self.log))
        self.runner.attn_backend.graph63_workspace_zero_receipt = receipt
        self.runner.model_runner.workspace_init_receipt = receipt
        self.assertFalse(self.probe()["graph_ready"])

    def test_unconnected_manager_fails_before_mutation(self):
        with self.assertRaisesRegex(RuntimeError, "not connected"):
            self.probe()
        self.assertEqual(self.log, [])

    def test_order_and_non_ready_receipt(self):
        self.connect_fake_manager()
        receipt = self.probe()
        self.assertFalse(receipt["graph_ready"])
        self.assertEqual(receipt["first_plan_count"], 1)
        self.assertEqual(receipt["fast_replan_count"], 1)
        ordered = [
            "owner.check", "model_context.enter", "fill:seq_lens",
            "fill:seq_lens_cpu", "reset.indices", "outer.enter",
            "capture_session.enter", "capture_prepare", "forward_context.enter",
            "tbo.noop", "first.plan", "fast.replan", "forward_context.exit",
            "owner.check", "outer.exit", "device.synchronize",
            "final_stream.enter", "event.record", "event.synchronize",
            "owner.check",
        ]
        pos = -1
        for item in ordered:
            pos = self.log.index(item, pos + 1)
        self.assertNotIn("model.forward", self.log)
        self.assertNotIn("torch.cuda.graph", self.log)

    def test_capture_and_fixed_bucket_fail_closed(self):
        self.connect_fake_manager()
        self.capture_flag = True
        with self.assertRaisesRegex(RuntimeError, "CUDA capture"):
            self.probe()
        self.capture_flag = False
        self.runner.graph63_static_bucket = ("DECODE", 1, (1, 2), 2, 2, 1)
        with self.assertRaisesRegex(RuntimeError, "fresh static owner"):
            self.probe()
        self.assertEqual(self.log, [])

    def test_workspace_receipt_and_epoch_fail_before_seeding(self):
        self.connect_fake_manager()
        with self.assertRaisesRegex(RuntimeError, "receipt changed"):
            self.runner.probe_graph63_first_decode_plan(
                owner_lease=self.lease, workspace_receipt=object()
            )
        self.assertNotIn("fill:seq_lens", self.log)
        self.runner.model_runner.graph63_owner_manager.current_epoch = 8
        with self.assertRaisesRegex(RuntimeError, "receipt changed"):
            self.probe()

    def test_manager_must_return_exclusive_context(self):
        self.runner.model_runner.graph63_owner_manager = SimpleNamespace(
            exclusive_first_plan=lambda *args: None,
            assert_first_plan_current=lambda *args: None,
        )
        with self.assertRaisesRegex(RuntimeError, "no exclusive lease"):
            self.probe()
        self.assertNotIn("fill:seq_lens", self.log)

    def test_epoch_change_during_replan_rejected(self):
        self.connect_fake_manager()
        manager = self.runner.model_runner.graph63_owner_manager
        self.runner.attn_backend.on_replan = lambda: setattr(
            manager, "current_epoch", 8
        )
        with self.assertRaisesRegex(RuntimeError, "receipt changed"):
            self.probe()
        self.assertTrue(self.runner.model_runner.graph63_first_plan_poisoned)
        self.assertNotIn("event.record", self.log)

    def test_lazy_context_exit_failure_poisons_worker(self):
        self.connect_fake_manager()
        self.runner.model_runner.graph63_owner_manager.fail_exit = True
        with self.assertRaisesRegex(RuntimeError, "lease exit failed"):
            self.probe()
        self.assertIn("first.plan", self.log)
        self.assertIn("fast.replan", self.log)
        self.assertTrue(self.runner.graph63_first_plan_failed)
        self.assertTrue(self.runner.model_runner.graph63_first_plan_poisoned)

    def test_lazy_assert_context_is_rejected_before_seeding(self):
        self.connect_fake_manager()
        manager = self.runner.model_runner.graph63_owner_manager

        @contextlib.contextmanager
        def lazy_assert(*args):
            raise AssertionError("should never be entered")
            yield

        manager.assert_first_plan_current = lazy_assert
        with self.assertRaisesRegex(RuntimeError, "must be synchronous"):
            self.probe()
        self.assertNotIn("fill:seq_lens", self.log)

    def test_plan_exception_never_publishes_and_cannot_retry(self):
        self.connect_fake_manager()
        self.runner.attn_backend.fail_plan = True
        with self.assertRaisesRegex(RuntimeError, "plan failed"):
            self.probe()
        self.assertTrue(self.runner.graph63_first_plan_failed)
        self.assertTrue(self.runner.model_runner.graph63_first_plan_poisoned)
        self.assertIsNone(self.host_override.global_override_indptr_cpu)
        with self.assertRaisesRegex(RuntimeError, "fresh static owner"):
            self.probe()

    def test_storage_and_stream_changes_fail_closed(self):
        self.connect_fake_manager()
        self.runner.attn_backend.replace_storage = True
        with self.assertRaisesRegex(RuntimeError, "replaced backend storage"):
            self.probe()
        self.assertTrue(self.runner.graph63_first_plan_failed)

        self.setUp()
        self.connect_fake_manager()
        self.runner.attn_backend.change_stream = lambda: setattr(
            self, "active_stream", object()
        )
        with self.assertRaisesRegex(RuntimeError, "stream changed"):
            self.probe()

    def test_outer_context_pending_registration_rejected(self):
        self.connect_fake_manager()
        self.inject_pending_on_exit = True
        with self.assertRaisesRegex(RuntimeError, "registered graph inputs"):
            self.probe()
        self.assertNotIn("event.record", self.log)
        self.assertTrue(self.runner.model_runner.graph63_first_plan_poisoned)

    def test_default_startup_does_not_call_probe(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "probe_graph63_first_decode_plan"
        ]
        self.assertEqual(calls, [])


class SmallArray:
    def __init__(self, values):
        self.values = list(values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, key):
        value = self.values[key]
        return SmallArray(value) if isinstance(key, slice) else value

    def __setitem__(self, key, value):
        self.values[key] = value.values if isinstance(value, SmallArray) else value


class FlashInferOverrideTests(unittest.TestCase):
    def test_failed_first_plan_restores_cpu_override(self):
        namespace = {
            "global_override_indptr_cpu": None,
            "global_override_window_indptr_cpu": None,
            "IdSpaceKind": SimpleNamespace(FULL="full", SLIDING_WINDOW="window"),
            "fast_decode_plan": object(),
            "torch": SimpleNamespace(
                cumsum=lambda arr, dim: SmallArray(
                    [sum(arr.values[:i + 1]) for i in range(len(arr))]
                ),
                empty_like=lambda arr, device: SmallArray([0] * len(arr)),
            ),
        }
        Updater = load_flashinfer_begin_forward(namespace)
        updater = Updater()
        updater.attn_backend = SimpleNamespace(
            runner_ids=SimpleNamespace(
                reads_are_translated=False,
                pack_read_stream=lambda *args, **kwargs: None,
            )
        )
        updater.kv_last_page_len = SmallArray([1])
        updater.num_qo_heads = 32
        updater.num_kv_heads = 8
        updater.head_dim = 128
        updater.data_type = "bf16"
        updater.q_data_type = "bf16"
        seen = []

        def failed_plan(*args, **kwargs):
            seen.append(namespace["global_override_indptr_cpu"])
            raise RuntimeError("injected first plan failure")

        wrapper = SimpleNamespace(
            begin_forward=failed_plan,
            is_cuda_graph_enabled=True,
            _paged_kv_indices_buf=SmallArray([0]),
        )
        args = (
            wrapper, SmallArray([1]), 1, SmallArray([0, 0]),
            SmallArray([0]), None, SmallArray([1]),
        )
        kwargs = {"plan": object(), "req_pool_indices": SmallArray([0])}
        with self.assertRaisesRegex(RuntimeError, "injected"):
            updater.call_begin_forward(*args, **kwargs)
        self.assertIsNotNone(seen[0])
        self.assertIsNone(namespace["global_override_indptr_cpu"])

        wrapper.begin_forward = lambda *args, **kwargs: seen.append(
            namespace["global_override_indptr_cpu"]
        )
        updater.call_begin_forward(*args, **kwargs)
        self.assertIsNotNone(seen[1])
        self.assertIsNot(seen[0], seen[1])
        self.assertIsNone(namespace["global_override_indptr_cpu"])


if __name__ == "__main__":
    unittest.main()
