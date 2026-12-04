"""Full 64-graph, boundary-switch and controlled-serving validation on H20."""
from pathlib import Path
import sys
import json
import os
import subprocess
import time

ROOT = Path('/home/kanascale/Ember')
RUN = ROOT / 'experiments/runs/explicit-jit-abi-20261203'
BASE = ROOT / 'experiments/runs/batch-qualified-recipe-20261202'
ASSETS = RUN / 'assets'
PYTHON = '/home/kanascale/ember-baselines/envs/sglang-foundry-push-probe/bin/python'
OUTPUT = RUN / 'results' / (sys.argv[1] if len(sys.argv) > 1 else 'qknorm-full-validate-1')
if OUTPUT.exists():
    raise ValueError('validation output already exists')
env = os.environ.copy()
env['PYTHONPATH'] = f'{RUN}:{RUN / "experiments"}:{ROOT}:{ROOT / "experiments"}'
env.update(EMBER_GRAPH_INDEX='0', EMBER_GRAPH25_FULL_GRAPH='1',
           EMBER_GRAPH25_CURRENT_PULL='1', EMBER_GRAPH62_SHAPE2_PLAN='1',
           EMBER_MULTI_CURRENT_GRAPHS='1', EMBER_MULTI_CURRENT_SERVING='1',
           EMBER_CURRENT_PREP_BATCH='1', EMBER_CURRENT_PREP_ALL_GRAPHS='1',
           EMBER_CURRENT_CAPTURED_PUSH_FUNCTION='1', EMBER_CURRENT_BATCH_BINDING='1',
           EMBER_CURRENT_BINARY_CATALOG='1', EMBER_GRAPH63_SKIP_SECTION_LIVE_CHECKS='1',
           EMBER_QKNORM_EXPLICIT_ABI='1',
           EMBER_CURRENT_GRAPH_INDICES=','.join(map(str, range(64))),
           EMBER_CURRENT_SWITCH_BATCHES='64,39,38,8,2,1',
           EMBER_GRAPH62_ASSETS=str(ASSETS),
           EMBER_GRAPH25_PULL_SOURCE=str(ASSETS / 'pull-offsets-0.json'),
           EMBER_CURRENT_SOURCE_MANIFEST=str(ASSETS / 'current-source-manifest.json'),
           EMBER_CURRENT_SOURCE_PREPARATION='early', EMBER_CURRENT_SOURCE_PROCESS='1')
command = [PYTHON, str(RUN / 'run_graph62_operator_probe.py'),
    '--reservation-id', 'r_0c70802fe4674a34937157a188438088',
    '--gpus', '0', '1', '2', '3', '--repo', str(ROOT),
    '--foundry', str(ROOT / 'experiments/runs/graph56-memset-native-20261202/overlay'),
    '--isolated', str(RUN),
    '--layout', str(ROOT / 'experiments/runs/all-graph-call-trace-20261201-2028/save/archive/rank_0/region_layout.json'),
    '--adapter-dir', str(ROOT / 'experiments/runs/graph63-current-native-20261201/adapter-build-v2order'),
    '--model', '/home/kanascale/models/Qwen3-32B', '--output', str(OUTPUT),
    '--port', '31919', '--worktree', str(RUN / 'validation-sglang'),
    '--graph', str(ASSETS / 'graph_0_FULL_t64_r64_UX_pcN.cugraph'),
    '--recipe', str(ASSETS / 'ember-gemm-calls-0.json'),
    '--missing-recipe', str(ASSETS / 'semantic-recipe-0.json'),
    '--controlled-reference', str(BASE / 'results/run-20261202-1939-qualified-all64'),
    '--controlled-timeout', '300', '--startup-timeout', '180', '--keep-reservation']
receipt = RUN / 'results' / f'{OUTPUT.name}-invocation.json'
receipt.write_text(json.dumps(dict(command=command, ember_environment={k:v for k,v in env.items()
    if k.startswith('EMBER_')}, started=time.time()), indent=2))
subprocess.run(command, cwd=ROOT, env=env, check=True)
summary = json.loads((OUTPUT / 'summary.json').read_text())
print(json.dumps(dict(status=summary.get('status'), output=str(OUTPUT))))
