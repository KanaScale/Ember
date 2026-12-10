"""Resolve stable upstream versions before acquiring serving resources."""
import datetime
import json
import os
import subprocess
import urllib.request


def native_environment():
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_', 'VLLM_'))
           and k not in ('PYTHONPATH', 'LD_PRELOAD', 'LD_LIBRARY_PATH')}
    env.update(CUDA_VISIBLE_DEVICES='4,5,6,7', OMP_NUM_THREADS='1',
               HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    return env


def verify_latest(config, arms):
    evidence = {'checked_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'frameworks': {}}
    for name in arms:
        if name == 'ember':
            continue
        spec = config[name]
        url = f'https://pypi.org/pypi/{name}/json'
        with urllib.request.urlopen(url, timeout=60) as response:
            metadata = json.load(response)
        latest = metadata['info']['version']
        installed = subprocess.check_output([spec['python'], '-c',
            f'import importlib.metadata as m; print(m.version({name!r}))'], text=True).strip()
        if installed != spec['version'] or installed != latest:
            raise ValueError(f'{name}: installed={installed}, configured={spec["version"]}, latest={latest}; prepare the latest stable environment first')
        releases = metadata['releases'][latest]
        if not releases or all(r.get('yanked', False) for r in releases):
            raise ValueError(f'{name} {latest} has no non-yanked release files')
        evidence['frameworks'][name] = {'version': latest, 'source': url, 'python': spec['python']}
    return evidence
