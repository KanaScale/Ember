import json
from pathlib import Path
import tempfile
import unittest

from ember.tp_contract import TPConfig, Lifecycle, commit_archive, model_identity, validate_archive


class TPContractTests(unittest.TestCase):
    def test_init_plan_is_automatic_only_for_qualified_persistent_execution(self):
        base = dict(world_size=4, mode='load', archive='/archive', decode_fastpath=True, decode_fusion=True)
        load = TPConfig('model', **base)
        self.assertTrue(load.uses_init_plan)
        self.assertEqual(load.compatibility()['restore_protocol'], 'backend-init-plan-v3-batch-prefill')
        self.assertEqual(load.compatibility(), TPConfig('model', **{**base, 'mode': 'save'}).compatibility())
        for override in ({'world_size': 2}, {'mode': 'native'}, {'decode_fusion': False}, {'attention': 'torch'}):
            config = TPConfig('model', **{**base, **override})
            self.assertFalse(config.uses_init_plan)
            self.assertNotIn('restore_protocol', config.compatibility())

    def test_retired_restore_options_are_not_silently_accepted(self):
        for option in ('restore_pipeline', 'restore_pipeline_prewarm', 'restore_prepared',
                       'restore_retained', 'restore_source_graph', 'restore_before_weights',
                       'restore_warmup_first'):
            with self.subTest(option=option), self.assertRaises(TypeError):
                TPConfig('model', **{option: True})

    def test_rejects_unsupported_and_incomplete_configuration(self):
        for kwargs in ({"world_size": 3}, {"mode": "load"}, {"max_batch": 0}, {"num_blocks": 1},
                       {"dtype": "float32"}, {"dtype": "float16"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TPConfig("model", **kwargs)

    def test_no_execution_before_group_ready_and_no_reactivation(self):
        state = Lifecycle()
        with self.assertRaises(RuntimeError):
            state.advance("ready")
        for target in ("resources_ready", "communication_ready", "graphs_ready", "ready", "drained", "closed"):
            state.advance(target)
        with self.assertRaises(RuntimeError):
            state.advance("ready")

    def test_archive_is_transactional_and_checks_configuration(self):
        identity = {"configuration": {"world_size": 2}, "model": {"weight": "sha"}}
        ranks = [{"rank": 0}, {"rank": 1}]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for rank in range(2):
                path = root / f"rank_{rank}"
                path.mkdir()
                (path / "ember.json").write_text("{}")
                (path / "graph.cugraph").write_bytes(b"graph")
            with self.assertRaises(FileNotFoundError):
                validate_archive(root, identity)
            with self.assertRaises(ValueError):
                commit_archive(root, identity, ranks[:1])
            commit_archive(root, identity, ranks)
            self.assertEqual(validate_archive(root, identity)["identity"], identity)
            with self.assertRaises(ValueError):
                validate_archive(root, {**identity, "model": {"weight": "other"}})

    def test_archive_checks_rank_set_without_scanning_files(self):
        identity = {"configuration": {"world_size": 2}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for rank in range(2):
                path = root / f"rank_{rank}"
                path.mkdir()
                (path / "ember.json").write_text("{}")
            commit_archive(root, identity, [{"rank": 0}, {"rank": 1}])
            (root / "rank_0/unknown").touch()
            self.assertEqual(validate_archive(root, identity)["identity"], identity)
            record = json.loads((root / "complete.json").read_text())
            record["ranks"].pop()
            (root / "complete.json").write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                validate_archive(root, identity)

    def test_model_identity_is_configuration_not_weight_contents(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {"hidden_size": 8, "num_hidden_layers": 2}
            (root / "config.json").write_text(json.dumps(config))
            self.assertEqual(model_identity(root), config)
            (root / "weights.safetensors").write_bytes(b"not read by identity")
            self.assertEqual(model_identity(root), config)


if __name__ == "__main__":
    unittest.main()
