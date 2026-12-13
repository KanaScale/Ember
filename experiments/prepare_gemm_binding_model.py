"""Prepare a separate direct archive and LOAD overlay for operator binding."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zlib

from ember.research.direct_template import create
from ember.research.gemm_binding import erase_arguments
from experiments.prepare_foundry_direct_template import replace_once


def operator_hooks(text):
    text = replace_once(text,'        start_exec_pool_prewarm()\n',
        '        # Parameters are regenerated after current model resources exist.\n'
        '        # Defer all instantiation until those bindings are complete.\n'
        '        pass\n')
    return replace_once(text,'        _preallocate_once()\n        start_decode_graph_restore(kind)\n',
        '        _preallocate_once()\n'
        '        from experiments.bind_model_gemm_calls import prepare as bind_gemm_calls\n'
        '        bind_gemm_calls(model)\n'
        '        start_decode_graph_restore(kind)\n')


def prepare(source, output, base_overlay, overlay, base_manifest, runtime_build=None):
    if output.exists() or overlay.exists():
        raise ValueError('candidate destinations must be new')
    output.mkdir(parents=True)
    result = create(source,output/'archive')
    recipes = output/'archive/gemm-calls'
    recipes.mkdir()
    for path in sorted((source/'rank_0').glob('ember-gemm-calls-*.json')):
        trace = json.loads(path.read_text())
        # Cross-rank equality is evidence for the scoped recipe, never opaque bytes.
        for rank in range(1,4):
            other = json.loads((source/f'rank_{rank}'/path.name).read_text())
            if [(c['identity'],c['nodes']) for c in other['calls']] != [(c['identity'],c['nodes']) for c in trace['calls']]:
                raise ValueError('matrix call semantics/node mapping differ across ranks')
        index = trace['capture_index']
        graph_path, = (source/'rank_0').glob(f'graph_{index}_*.json')
        graph = json.loads(graph_path.read_text())
        for call in trace['calls']:
            call.pop('actual_addresses')
            call.pop('torch_operator')
            call['kernels'] = []
            for node in call['nodes']:
                entry=graph['nodes'][node]
                p = entry['params']
                if entry['type']=='MemsetNode':
                    call['kernels'].append(dict(type='MemsetNode',params=p))
                    continue
                call['kernels'].append(dict(function_name=p['function_name'],
                    geometry=[p[k] for k in ('gridDimX','gridDimY','gridDimZ','blockDimX','blockDimY','blockDimZ','sharedMemBytes')],
                    cluster=[p['kernel_node_attrs'].get('clusterDim'+d,0) for d in 'XYZ']))
        trace['descriptor'] = graph_path.with_suffix('.ert').name
        (recipes/path.name).write_text(json.dumps(trace,indent=2)+'\n')
        # No process can fall back to captured arguments of the lowered operators.
        for rank in range(4):
            descriptor_path=output/'archive'/f'rank_{rank}'/trace['descriptor']
            descriptor=json.loads(descriptor_path.read_text())
            directory=descriptor_path.parent
            binding=directory/descriptor['binding']
            cleared=erase_arguments((directory/descriptor['common']).read_bytes(),binding.read_bytes(),
                [n for call in trace['calls'] for n in call['nodes']])
            binding.write_bytes(cleared)
            descriptor['binding_sha256']=hashlib.sha256(cleared).hexdigest()
            descriptor['binding_crc32']=zlib.crc32(cleared)
            descriptor['operator_arguments_erased']=True
            descriptor_path.write_text(json.dumps(descriptor)+'\n')
    shutil.copytree(base_overlay,overlay)
    hooks=overlay/'foundry/integration/sglang/hooks.py'
    hooks.write_text(operator_hooks(hooks.read_text()))
    base=json.loads(base_manifest.read_text())
    if base['kind']!='ember-direct-template-candidate-v1':
        raise ValueError('unsupported parent loader')
    selected=base['foundry_files']
    for name,digest in selected.items():
        if hashlib.sha256((base_overlay/'foundry'/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('base overlay differs from qualified provenance')
    manifest=dict(kind='ember-gemm-binding-candidate-v1',base_overlay=str(base_overlay),
        base_foundry_files=selected,foundry_files={n:hashlib.sha256((overlay/'foundry'/n).read_bytes()).hexdigest() for n in selected})
    if runtime_build:
        provenance=json.loads((runtime_build/'operator-provenance.json').read_text())
        binary=runtime_build/'python/foundry/ops.cpython-312-x86_64-linux-gnu.so'
        if hashlib.sha256(binary.read_bytes()).hexdigest()!=provenance['binary_sha256'] or provenance['node_binding_format']!=2:
            raise ValueError('operator runtime binary provenance mismatch')
        shutil.copy2(binary,overlay/'foundry'/binary.name)
        manifest.update(kind='ember-operator-binding-runtime-v1',runtime_provenance=provenance)
        manifest['foundry_files'][binary.name]=provenance['binary_sha256']
    (output/'source.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (output/'candidate.toml').write_text('base_addr = 0x600000000000\nregion_size = "256GB"\n'
        f'workspace_root = "{output}/archive"\n')
    result.update(operator_arguments_erased=True,operator_graphs=len(list(recipes.glob('*.json'))))
    (output/'preparation.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','output','base_overlay','overlay','base_manifest'):
        p.add_argument(name,type=Path)
    p.add_argument('--runtime-build',type=Path)
    a=p.parse_args()
    prepare(*(getattr(a,n).resolve() for n in ('source','output','base_overlay','overlay','base_manifest')),
            runtime_build=a.runtime_build.resolve() if a.runtime_build else None)
