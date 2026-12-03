"""CPU-only isolated build adding typed rank-local node bindings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def build(source,target):
    if target.exists(): raise ValueError('operator runtime build directory must be new')
    shutil.copytree(source,target,ignore=shutil.ignore_patterns('build','*.so','*.log','__pycache__'))
    include=Path(__file__).with_name('direct_template_reader.inc')
    parent=(target/'csrc/EmberDirectTemplate.inc').read_bytes()
    (target/'csrc/EmberDirectTemplate.inc').write_bytes(include.read_bytes())
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='',CUDA_HOME='/usr/local/cuda-13.0',MAX_JOBS='2',
        FOUNDRY_BOOST_INCLUDE_DIR='/home/kanascale/envs/foundry-native-deps/include',
        PATH='/home/kanascale/ember-baselines/builds/tools/cmake/data/bin:'+env['PATH'])
    with (target/'build.log').open('w') as log:
        subprocess.run([sys.executable,'setup.py','build_ext','--inplace'],cwd=target,env=env,
            stdout=log,stderr=subprocess.STDOUT,check=True)
    binary=target/'python/foundry/ops.cpython-312-x86_64-linux-gnu.so'
    result=dict(node_binding_format=2,parent_reader_sha256=hashlib.sha256(parent).hexdigest(),
        reader_sha256=hashlib.sha256(include.read_bytes()).hexdigest(),
        binary=str(binary),binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    (target/'operator-provenance.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('target',type=Path)
    a=p.parse_args();build(a.source.resolve(),a.target.resolve())
