"""Only in an opt-in SAVE worker, add the representative graph-63 trace scope.

Loaded via an experiment-only PYTHONPATH prefix.  The original TP4 probe and
SGLang checkout remain byte-for-byte intact outside their existing diagnostic
patch lifecycle.
"""

import os

if os.environ.get('EMBER_TRACE_GRAPH63_MISSING') == '1':
    from contextlib import contextmanager
    from experiments import foundry_tp4_pull_probe as _probe
    from experiments.trace_graph63_missing_calls import trace_scope as _missing_scope

    _original_scope = _probe.probe_scope

    @contextmanager
    def _trace_probe_scope(*args, **kwargs):
        # The original probe installs the GEMM trace inside this scope.  It
        # must see the real runner closure before our capture wrapper runs.
        with _missing_scope(), _original_scope(*args, **kwargs):
            yield

    _probe.probe_scope = _trace_probe_scope
