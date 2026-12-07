"""Qwen3 C64: shared graph storage, fixed 240 KV groups, one run per case."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
runs = root.parent
original = runs / 'kv-initialization-20261206'
runtime = runs / 'restore-native-pipeline-20261204/runtime-v4'
claim = (root / 'claim.txt').read_text().strip()


def write(name, value):
    (root / name).write_text(json.dumps(value, indent=2))


def allocation():
    state = json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', '4', '5', '6', '7']))
    now = datetime.now(timezone.utc)
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert any(a['id'] == claim and a['state'] == 'active'
               and set(a['active_gpu_ids']) >= {'4', '5', '6', '7'}
               and datetime.fromisoformat(a['start']) <= now
               and (datetime.fromisoformat(a['end'])-now).total_seconds() > 240
               for a in state['my_allocations'])
    assert all(not state['monitor']['processes'][g] for g in ('4', '5', '6', '7'))
    return state


groups, records = [], []
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
try:
    write('scheduler-before.json', allocation())
    write('identity.json', {'runtime': {str(p.relative_to(runtime)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in runtime.rglob('*') if p.is_file() and p.suffix in ('.py', '.so')},
        'source_sha256': hashlib.sha256((root / 'source-v1.tar.gz').read_bytes()).hexdigest()})
    hook = root / 'hooks'; hook.mkdir()
    (hook / 'sitecustomize.py').write_bytes((root / 'source/experiments/kv_initialization_instrument.py').read_bytes())
    for label, mode, source, poison in [
        ('baseline', 'load', original / 'source', False),
        ('candidate', 'save', root / 'source', False),
        ('candidate', 'load', root / 'source', False)]:
        # Monitor can lag after a process exits; driver only starts once it clears.
        for attempt in range(8):
            try:
                allocation(); break
            except AssertionError:
                if attempt == 7: raise
                time.sleep(5)
        case = root / label / 'candidate'; case.mkdir(parents=True, exist_ok=True)
        if label == 'baseline':
            (case / 'ember-archive').symlink_to(original / 'candidate/candidate/ember-archive', target_is_directory=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
               and k not in ('PYTHONPATH', 'LD_PRELOAD')}
        env.update(CUDA_VISIBLE_DEVICES='4,5,6,7', OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1',
            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', NVIDIA_TF32_OVERRIDE='0',
            PYTHONPATH=f'{hook}:{source}:{runtime}', FOUNDRY_KERNEL_ATTR_COPY='1',
            FOUNDRY_KERNEL_ATTR_VERIFY='0', FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0',
            KV_INIT_POISON='1' if poison else '0', KV_INIT_AUDIT=str(root / f'{label}-{mode}-audit'),
            LD_LIBRARY_PATH='/home/kanascale/envs/foundry-native-deps/lib:'+env.get('LD_LIBRARY_PATH', ''))
        command = [sys.executable, str(root / 'source/experiments/memory_budget_model_check.py'),
            '--mode', mode, '--root', str(case), '--reference',
            str(original / 'candidate/candidate/ember-load/summary.json'), '--physical-group-limit', '240', '--validate-graphs']
        start = time.monotonic()
        with (root / f'{label}-{mode}.log').open('w') as log:
            p = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            groups.append(p.pid); p.wait(timeout=300)
        row = {'case': label, 'mode': mode, 'poison': poison, 'command': command,
               'exit_code': p.returncode, 'seconds': time.monotonic()-start}
        ready = case / f'ember-{mode}/ready.json'
        if ready.exists(): row['process_startup_seconds'] = json.loads(ready.read_text())['ready_monotonic']-start
        records.append(row); write('commands.json', records); print(json.dumps(row), flush=True)
        assert p.returncode == 0
finally:
    for group in groups:
        try: os.killpg(group, signal.SIGKILL)
        except ProcessLookupError: pass
    write('claim-release.json', json.loads(subprocess.check_output(['scheduler', 'claim', 'release', claim])))
    write('scheduler-after.json', json.loads(subprocess.check_output(['scheduler', 'status', '--gpus', '4', '5', '6', '7'])))
