"""Create a new symlink overlay with one guarded LOAD compile switch (Linux)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from experiments.vllm_execution_probe import DECORATORS_SHA

OLD = '            or get_graph_extension_mode() == CUDAGraphExtensionMode.LOAD\n'
NEW = ('            or (get_graph_extension_mode() == CUDAGraphExtensionMode.LOAD\n'
       '                and os.environ.get("EMBER_VLLM_LOAD_COMPILE") != "1")\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--overlay', type=Path, required=True)
    a = p.parse_args()
    source = a.source.resolve()
    overlay = a.overlay.absolute()
    original = source / 'vllm/compilation/decorators.py'
    data = original.read_bytes()
    if os.name != 'posix' or hashlib.sha256(data).hexdigest() != DECORATORS_SHA:
        p.error('requires Linux and the qualified clean vLLM decorators source')
    if overlay.exists():
        p.error('overlay must be new; existing files are never replaced')
    text = data.decode()
    if text.count(OLD) != 1:
        p.error('compile guard is ambiguous')
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != 'eed7819a258033030a03e0f56d8fc7543434e1dc':
        p.error('unqualified source commit')
    for parent, dirs, files in os.walk(source / 'vllm', followlinks=False):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        dst = overlay / Path(parent).relative_to(source)
        dst.mkdir(parents=True, exist_ok=True)
        for name in list(dirs):
            src = Path(parent) / name
            if src.is_symlink():
                (dst / name).symlink_to(src.resolve(), target_is_directory=True)
                dirs.remove(name)
        for name in files:
            src = Path(parent) / name
            if src == original:
                (dst / name).write_text(text.replace(OLD, NEW))
            else:
                (dst / name).symlink_to(src.resolve())
    patched = overlay / 'vllm/compilation/decorators.py'
    record = dict(source=str(source), source_commit=commit, overlay=str(overlay),
                  original_sha256=DECORATORS_SHA,
                  patched_sha256=hashlib.sha256(patched.read_bytes()).hexdigest())
    (overlay / 'ember-probe.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record))


if __name__ == '__main__':
    main()
