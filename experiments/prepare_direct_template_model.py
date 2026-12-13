"""CPU-only setup of isolated baseline/direct loaders and a section-view archive."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

from ember.research.direct_template import create
from experiments.inspect_sglang_tp4_archive import inspect_rank
from experiments.prepare_foundry_direct_template import replace_once


def prepare(source, output, build, baseline, direct):
    if output.exists() or direct.exists():
        raise ValueError('output and direct overlay must be new')
    output.mkdir()
    shutil.copytree(baseline, direct)
    shutil.copy2(build / 'python/foundry/ops.cpython-312-x86_64-linux-gnu.so', direct / 'foundry')
    ops = direct / 'foundry/integration/sglang/graph_ops.py'
    text = ops.read_text()
    text = replace_once(text, '    for filename in os.listdir(workspace_dir):\n        match = _GRAPH_FILENAME_RE.match(filename)',
        '    for filename in os.listdir(workspace_dir):\n        if filename.endswith(".ert"):\n            filename = filename[:-4] + ".json"\n        match = _GRAPH_FILENAME_RE.match(filename)')
    ops.write_text(text)
    check = direct / 'foundry/integration/sglang/archive_check.py'
    text = replace_once(check.read_text(), 'def _load(path: str):\n',
        'def _load(path: str):\n    if path.endswith(".ert"):\n        from ember.research.direct_template import read_view\n        return read_view(path)\n')
    text = replace_once(text, 'sorted(glob.glob(os.path.join(rank_dir, "graph_*.cugraph")))',
        'sorted(glob.glob(os.path.join(rank_dir, "graph_*.cugraph")) + glob.glob(os.path.join(rank_dir, "graph_*.ert")))')
    check.write_text(text)
    started = time.perf_counter()
    result = create(source, output / 'archive')
    result['prepare_seconds'] = time.perf_counter() - started
    audits = []
    for rank in range(4):
        old = inspect_rank(source / f'rank_{rank}')
        binary = inspect_rank(source / f'rank_{rank}', binary=True)
        template = inspect_rank(output / 'archive' / f'rank_{rank}')
        if old != binary or binary != template:
            raise ValueError('JSON, ordinary binary and template communication audits differ')
        audits.append(template)
    result['communication_audits'] = audits
    (output / 'cpu-preparation.json').write_text(json.dumps(result, indent=2) + '\n')
    selected = ['graph.py', 'integration/sglang/hooks.py', 'integration/sglang/pins.py',
        'integration/sglang/graph_ops.py', 'integration/sglang/archive_check.py',
        'libcuda_hook.so', 'ops.cpython-312-x86_64-linux-gnu.so']
    for name, overlay in [('baseline', baseline), ('direct', direct)]:
        record = dict(kind='ember-direct-template-candidate-v1',
            foundry_files={n: hashlib.sha256((overlay/'foundry'/n).read_bytes()).hexdigest() for n in selected})
        (output / f'{name}-source.json').write_text(json.dumps(record, indent=2) + '\n')
        archive = source if name == 'baseline' else output / 'archive'
        (output / f'{name}.toml').write_text('base_addr = 0x600000000000\nregion_size = "256GB"\n'
                                           f'workspace_root = "{archive}"\n')
    print(json.dumps(result))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'output', 'build', 'baseline', 'direct'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    prepare(*(getattr(args, n).resolve() for n in ('source', 'output', 'build', 'baseline', 'direct')))
