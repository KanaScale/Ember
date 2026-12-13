"""A later graph may append rows without invalidating earlier registrations."""
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ember.bindings.binding_identity import BindingScope
from experiments.graph25_current_pull import CurrentPullCapture
from experiments.graph63_current_operator_lowering import CurrentOperatorCapture


class CurrentPullRangesTest(unittest.TestCase):
    def test_append_preserves_prior_graph_but_replacement_or_shrink_rejects(self):
        scope = BindingScope(1, 4, 'tp4', 'current', 1, 'ctx', 'qualified')
        table = SimpleNamespace(data_ptr=lambda: 4096)
        workspace = object()
        comm = SimpleNamespace(disabled=False, _lease=SimpleNamespace(_workspace=workspace),
            _peer_ptr_table=table, _num_registered_rows=258, _pending_graph_inputs=[])
        tensor = SimpleNamespace(data_ptr=lambda: 8192)
        blob = struct.pack('<QIIQ', 8192, 640*39, 1, 4096+129*32) + bytes(80)
        capture = CurrentPullCapture(scope, None, None, None, (tensor,), None,
            ({'node_id': 2, 'arguments': [{'bytes': blob}]},), 0, 1, 1, (),
            comm, workspace, table, 4096, 129, 'template', 39, 129)
        with patch.object(CurrentOperatorCapture, 'require_live', return_value=None):
            capture.require_registered_pull(scope, 'template', 2, blob)
            comm._num_registered_rows = 387
            capture.require_registered_pull(scope, 'template', 2, blob)
            comm._num_registered_rows = 129
            with self.assertRaisesRegex(ValueError, 'registration owner changed'):
                capture.require_registered_pull(scope, 'template', 2, blob)
            comm._num_registered_rows = 387
            comm._peer_ptr_table = SimpleNamespace(data_ptr=lambda: 4096)
            with self.assertRaisesRegex(ValueError, 'registration owner changed'):
                capture.require_registered_pull(scope, 'template', 2, blob)


if __name__ == '__main__': unittest.main()
