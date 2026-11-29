import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from experiments.foundry_tp4_pull_probe import observe_registration, probe_scope


class Communicator:
    def __init__(self, fail=False):
        self._num_registered_rows = 0
        self._pending_graph_inputs = [(1234, 4096)]
        self.fail = fail

    def _register_graph_inputs(self):
        if self.fail:
            raise RuntimeError('mapping failed')
        self._num_registered_rows += len(self._pending_graph_inputs)
        self._pending_graph_inputs.clear()


class ObserverTest(unittest.TestCase):
    def test_load_is_rejected_before_importing_cuda(self):
        config = SimpleNamespace(get_graph_extension_mode=lambda: SimpleNamespace(value='load'),
                                 get_config=lambda: None)
        with patch.dict('sys.modules', {'foundry.integration.sglang.config': config}), patch.dict(
                'os.environ', EMBER_FOUNDRY_CUSTOM_AR_PROBE='1', EMBER_FOUNDRY_TP4_PULL_OBSERVE='1'):
            with self.assertRaisesRegex(RuntimeError, 'forbids LOAD'):
                with probe_scope('decode', 'target_decode'):
                    self.fail('LOAD must not reach the capture loop')

    def test_keeps_pre_registration_inputs_without_altering_registration(self):
        comm = Communicator()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'observation.json'
            with observe_registration(comm, path, {'rank': 0}):
                comm._register_graph_inputs()
            record = json.loads(path.read_text())['calls'][0]
            self.assertEqual(record['inputs'], [[1234, 4096]])
            self.assertTrue(record['completed'])
            self.assertEqual(comm._num_registered_rows, 1)
            self.assertNotIn('_register_graph_inputs', comm.__dict__)

    def test_retains_failure_evidence_and_restores_method(self):
        comm = Communicator(fail=True)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'observation.json'
            with self.assertRaisesRegex(RuntimeError, 'mapping failed'):
                with observe_registration(comm, path, {'rank': 0}):
                    comm._register_graph_inputs()
            self.assertFalse(json.loads(path.read_text())['calls'][0]['completed'])
            self.assertEqual(comm._pending_graph_inputs, [(1234, 4096)])
            self.assertNotIn('_register_graph_inputs', comm.__dict__)
