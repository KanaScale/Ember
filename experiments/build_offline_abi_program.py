"""CPU-only build and offline compilation; no CUDA context or model execution."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sysconfig


def main(assets, output):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('offline compilation requires CUDA_VISIBLE_DEVICES empty')
    if output.exists(): raise ValueError('offline output already exists')
    output.mkdir(parents=True)
    torch_root=Path(importlib.util.find_spec('torch').origin).parent
    source=Path(__file__).with_name('offline_abi_program.cpp')
    library=output/('ember_abi_program_native'+sysconfig.get_config_var('EXT_SUFFIX'))
    command=['c++','-O3','-shared','-std=c++17','-fPIC',
        '-I'+str(torch_root/'include'),'-I'+sysconfig.get_paths()['include'],
        '-I/usr/local/cuda/include',str(source),'-L/usr/local/cuda/lib64/stubs','-lcuda','-o',str(library)]
    subprocess.run(command,check=True)
    from ember.offline_abi_program import compile_program,layouts_from_representative
    from ember.representative_graph_source import read_representative_graph
    rows={}
    for index in range(64):
        batch=64-index
        path=assets/f'graph_{index}_FULL_t{batch}_r{batch}_UX_pcN.cugraph'
        raw=path.read_bytes()
        structure=read_representative_graph(path,representative_rank=0,source_bytes=raw)
        program=compile_program(structure,layouts_from_representative(raw,structure))
        name=f'graph_{index}.abi'
        (output/name).write_bytes(program)
        rows[f'graph_{index}']=dict(file=name,sha256=hashlib.sha256(program).hexdigest(),
            structural_sha256=structure.structural_sha256,source_sha256=structure.source_sha256,
            nodes=len(structure.nodes),bytes=len(program))
    manifest=dict(kind='ember-offline-abi-layout-v1',graphs=rows,
        compiler_command=command,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        native_file=library.name,native_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        semantic_parameter_providers='current Framework; opaque backends still use local capture')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(graphs=len(rows),bytes=sum(r['bytes'] for r in rows.values()),library=str(library))))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('assets',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();main(args.assets,args.output)
