import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

repo=Path('/home/kanascale/Ember')
root=repo/'experiments/runs/tp4-semantic-decode-2026-11-29a'
for phase in ('controlled','startup','performance'):
    assert json.loads((root/f'{phase}-summary.json').read_text())['all_passed']
status=json.loads(subprocess.check_output(['scheduler','status','--gpus','0','1','2','3'],text=True))
assert status['monitor']['fresh'] and all(not rows for rows in status['monitor']['processes'].values())
assert not any(x['state']=='active' for x in status['my_allocations'])
(root/'final-scheduler-status.json').write_text(json.dumps(status,indent=2)+'\n')
worker=Path('/home/kanascale/ember-baselines/sglang-foundry-dep-b8eab/python/sglang/srt/managers/tp_worker.py')
assert hashlib.sha256(worker.read_bytes()).hexdigest()=='1b10ff72b6f24d0abc3055e9ebd16cad5b605f472af274b57dc70bb84714e76b'
files=['ember/decode_resources.py','experiments/semantic_decode_preparation.py',
       'experiments/foundry_tp4_pull_probe.py','experiments/run_semantic_decode_model.py',
       'experiments/run_sglang_foundry_tp2.py','experiments/analyze_semantic_decode_model.py']
(root/'implementation-provenance.json').write_text(json.dumps(dict(worker_restored=True,
    sha256={name:hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in files}),indent=2)+'\n')
manifest={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
          for p in sorted(root.rglob('*')) if p.is_file()}
(root/'export-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
destination=Path('/tmp/ember-semantic-decode-evidence-20261129a.zip')
with zipfile.ZipFile(destination,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(root.rglob('*')):
        if p.is_file():
            z.write(p,str(p.relative_to(root)))
print(json.dumps(dict(path=str(destination),bytes=destination.stat().st_size,files=len(manifest)+1)))
