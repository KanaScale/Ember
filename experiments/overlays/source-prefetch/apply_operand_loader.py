"""Opt-in operand preparation between stable allocation and weight population."""
import argparse
import hashlib
import json
from pathlib import Path

BASE_SHA = 'f5dd973d6d0d0d4d89f28cd933b72ee64f2df4c6adf7819a86a29fac8e008324'
ANCHOR = b'            self.load_weights_and_postprocess(\n                model, self._get_all_weights(model_config, model), target_device\n            )'
HOOK = b'''            # Ember: host-only current operands overlap weight population.
            if __import__('os').environ.get('EMBER_CURRENT_OPERAND_PREFETCH') == '1':
                from experiments.current_operand_prefetch import start_current_operand_preparation
                start_current_operand_preparation(model)

'''


def patch(source, output, manifest):
    raw = Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA or raw.count(ANCHOR) != 1:
        raise ValueError('loader differs from the fixed qualification')
    made = raw.replace(ANCHOR, HOOK + ANCHOR)
    compile(made, str(output), 'exec')
    Path(output).write_bytes(made)
    Path(manifest).write_text(json.dumps(dict(kind='ember-current-operand-loader-v1',
        base_sha256=BASE_SHA, loader_sha256=hashlib.sha256(made).hexdigest()), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    a = p.parse_args(); patch(a.source, a.output, a.manifest)
