"""Move the opt-in graph-63 probe after the static startup marker.

This keeps the old marker's no-graph invariant and lets the probe publish a
current native batch-1 runner only after that marker has been recorded.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil


PATH = Path('/home/kanascale/Ember/experiments/runs/sglang-graph63-current-20261130/'
            'python/sglang/srt/model_executor/model_runner.py')
OLD = '8de5153f52eccc2dd3cb0cb73c42b2fa5b6a901b5b28245fae438e4c7585954b'
BACKUP = PATH.with_name(PATH.name + '.before-graph63-serving-order')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    data = PATH.read_bytes()
    if sha(data) != OLD or BACKUP.exists():
        raise ValueError('fixed SGLang source or backup changed')
    begin = data.index(b'            if os.environ.get("EMBER_GRAPH63_LIVE_OWNER_PROBE") == "1":')
    middle = data.index(b'            if graph63_smoke_marker_requested and (', begin)
    end = data.index(b'        except BaseException:', middle)
    probe, marker = data[begin:middle], data[middle:end]
    if (probe.count(b'run(self, get_parallel())') != 1
            or marker.count(b'_graph63_startup_marker(') != 1
            or marker.count(b'logger.info(') != 1):
        raise ValueError('unexpected fixed startup block')
    updated = data[:begin] + marker + probe + data[end:]
    temp = PATH.with_name(PATH.name + '.stage-graph63-serving-order')
    if temp.exists():
        raise ValueError('startup staging path exists')
    shutil.copy2(PATH, BACKUP)
    temp.write_bytes(updated)
    os.replace(temp, PATH)
    result = {'path': str(PATH), 'backup': str(BACKUP),
              'old_sha256': OLD, 'new_sha256': sha(updated)}
    print(json.dumps(result))


if __name__ == '__main__':
    main()
