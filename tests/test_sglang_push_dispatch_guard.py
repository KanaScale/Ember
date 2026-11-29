from types import SimpleNamespace
import unittest

from experiments.foundry_custom_ar_probe import guard_push_dispatch, validate_topology


class FakeTensor:
    dtype = "bf16"

    def numel(self):
        return 5120

    def element_size(self):
        return 2


class FakeComm:
    push = True
    eligible = True
    launched = 0

    def uses_one_shot_push(self, nbytes):
        return self.push and nbytes <= 327680

    def should_custom_ar(self, tensor):
        return self.eligible

    def custom_all_reduce(self, tensor):
        self.launched += 1
        return tensor


class PushDispatchGuardTest(unittest.TestCase):
    def test_eager_warmup_retains_original_dispatch(self):
        comm = FakeComm()
        comm.push = False
        with guard_push_dispatch(comm, "bf16", capturing=lambda: False) as sizes:
            self.assertTrue(comm.should_custom_ar(FakeTensor()))
            comm.custom_all_reduce(FakeTensor())
        self.assertEqual(comm.launched, 1)
        self.assertFalse(sizes)

    def test_supported_dispatch_restores_methods(self):
        comm = FakeComm()
        tensor = FakeTensor()
        with guard_push_dispatch(comm, "bf16") as sizes:
            self.assertTrue(comm.should_custom_ar(tensor))
            self.assertIs(comm.custom_all_reduce(tensor), tensor)
        self.assertEqual(sizes, {10240})
        self.assertEqual(comm.launched, 1)
        self.assertNotIn("custom_all_reduce", comm.__dict__)
        self.assertNotIn("should_custom_ar", comm.__dict__)

    def test_rejects_before_launch_and_restores_after_failure(self):
        for field, value in (("push", False), ("eligible", False)):
            with self.subTest(field=field):
                comm = FakeComm()
                setattr(comm, field, value)
                with self.assertRaises(RuntimeError), guard_push_dispatch(comm, "bf16"):
                    if comm.should_custom_ar(FakeTensor()):
                        comm.custom_all_reduce(FakeTensor())
                self.assertEqual(comm.launched, 0)
                self.assertNotIn("custom_all_reduce", comm.__dict__)

    def test_direct_reduce_rejects_unsupported_dtype(self):
        comm = FakeComm()
        tensor = FakeTensor()
        tensor.dtype = "fp32"
        with self.assertRaises(RuntimeError), guard_push_dispatch(comm, "bf16"):
            comm.custom_all_reduce(tensor)
        self.assertEqual(comm.launched, 0)

    def test_rejects_unvalidated_topology(self):
        values = dict(tp_size=2, pp_size=1, dp_size=1, attn_dp_size=1,
                      attn_cp_size=1, dcp_size=1, nnodes=1, moe_ep_size=1)
        validate_topology(SimpleNamespace(**values), (9, 0))
        for key in values:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                validate_topology(SimpleNamespace(**{**values, key: 4}), (9, 0))
        with self.assertRaises(RuntimeError):
            validate_topology(SimpleNamespace(**values), (10, 0))


if __name__ == "__main__":
    unittest.main()
