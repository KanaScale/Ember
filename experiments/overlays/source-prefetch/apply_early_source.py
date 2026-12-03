"""Add a CPU-only source producer before the fixed ModelRunner loads weights.

Apply to an isolated copy, never the frozen baseline. The generated manifest
records both input/output identities for the experiment runner.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

BASE_SHAS = {
    'd8d9a04b7d809e9395727ce4d330afe4af8041da21d53bf4040babcb723b0fd2',
    'bcfa5d068eca382c512b5509c5d80aa812029e4814f4675005f4abfe07f1c449',
}


def patch(source, output, manifest):
    raw = Path(source).read_bytes()
    before = hashlib.sha256(raw).hexdigest()
    if before not in BASE_SHAS:
        raise ValueError('ModelRunner differs from the fixed qualification')
    text = raw.decode('utf-8')
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelRunner')
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    first = init.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        first = init.body[1]
    lines = text.splitlines(keepends=True)
    newline = '\r\n' if b'\r\n' in raw else '\n'
    insertion = newline.join([
        '        # Ember: source-only preparation overlaps model weight loading.',
        "        if __import__('os').environ.get('EMBER_CURRENT_SOURCE_PREPARATION') == 'early':",
        '            from experiments.current_source_prefetch import start_early_source_preparation',
        '            start_early_source_preparation()', '',
    ])
    lines.insert(first.lineno - 1, insertion)
    made = ''.join(lines).encode('utf-8')
    ast.parse(made)
    Path(output).write_bytes(made)
    Path(manifest).write_text(json.dumps(dict(
        kind='ember-early-source-framework-v1', base_sha256=before,
        model_runner_sha256=hashlib.sha256(made).hexdigest()), indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    a = p.parse_args()
    patch(a.source, a.output, a.manifest)
