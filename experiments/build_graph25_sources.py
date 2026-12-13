"""Extract batch39 attention and tail roles from the qualified representative."""
import hashlib
import json
from pathlib import Path
import sys
from experiments.graph63_representative_norm_source import _arguments
from experiments.graph63_representative_tail_source import _offset
from ember.research.graph63_activation_layout import LAYOUT_SHA256


def build(root, layout_path, index=25):
    batch = 64 - index
    graph_sha = {25: "53df967d0a832dafbb8eb60da659cbf33c17fa435229806c03eb6299f6b1d694", 0: "49dcfe56a4d2ff5b80007bf87219ce929a9bb19cfe884ff8f67b80f1c36feafd"}[index]
    recipe_sha = {25: "f56d5b397e6804a8aabb676b066847cb7d6a1c9dbb8422d468b5a939a481106f", 0: "9910b53f5aa16f46dc71e3de3c3d44bd2bf18c8d22f2f855d4f52d4874d2c7c0"}[index]
    graph = (root / f'rank_0/graph_{index}_FULL_t{batch}_r{batch}_UX_pcN.cugraph').read_bytes()
    recipe_bytes = (root / f'semantic-recipe-{index}.json').read_bytes()
    if (hashlib.sha256(graph).hexdigest() != graph_sha
            or hashlib.sha256(recipe_bytes).hexdigest() != recipe_sha
            or hashlib.sha256(layout_path.read_bytes()).hexdigest() != LAYOUT_SHA256):
        raise ValueError('unqualified batch39 source')
    recipe = json.loads(recipe_bytes)
    graph_json = json.loads((root/f'rank_0/graph_{index}_FULL_t{batch}_r{batch}_UX_pcN.json').read_bytes())
    trace = json.loads((root/f'rank_0/ember-missing-calls-{index}.json').read_bytes())
    ranges = json.loads(layout_path.read_bytes())['live_ranges']
    rows = [r for r in recipe['calls'] if r['family'] in ('attention','merge','embedding','all_gather','softcap')]
    params = _arguments(graph,{r['node_id'] for r in rows})
    attention, tail = [], []
    for row in rows:
        p=params[row['node_id']]; family=row['family']
        if family=='merge': continue
        out=dict(node_id=row['node_id'],family=family)
        if family=='attention':
            call=trace['calls'][row['call_id']]
            q=call['inputs'][0]; o=call['outputs']
            if (q['shape']!=[batch,2048] or q['stride']!=[2560,1]
                    or o['shape']!=[batch,2048] or o['stride']!=[2048,1]
                    or len(p)!=1 or len(p[0])!=384):
                raise ValueError('batch39 attention strided Q role changed')
            packed_q=int.from_bytes(p[0][:8],'little')
            copy_id = row['node_id'] - (4 if index == 0 and row['call_metadata']['layer_id'] == 0 else 1)
            copy=graph_json['nodes'][copy_id]['params']
            if ('direct_copy_kernel_cuda' not in copy['function_name']
                    or any(address.to_bytes(8,'little').hex() not in copy['kernelParams'][1]['value_hex']
                           for address in (packed_q,q['address_observation_only']))):
                raise ValueError('batch39 current attention Q copy role changed')
            merge=next(r for r in rows if r['family']=='merge' and r['call_id']==row['call_id'])
            if int.from_bytes(params[merge['node_id']][3],'little')!=o['address_observation_only']:
                raise ValueError('batch39 attention output role changed')
            out.update(layer_id=row['call_metadata']['layer_id'],query_stride=2048,
                       query_offset=_offset(p[0][:8],ranges,batch*4096),
                       output_offset=_offset(params[merge['node_id']][3],ranges,batch*4096))
            attention.append(out)
        else:
            if family=='embedding': out['output_offset']=_offset(p[2],ranges,10240*batch)
            elif family=='all_gather': out['input_offset']=_offset(p[0],ranges,75968*batch)
            else: out['output_offset']=_offset(p[3],ranges,607744*batch)
            tail.append(out)
    if len(attention)!=64 or len(tail)!=3: raise ValueError('incomplete batch39 source')
    base=dict(version=1,graph_index=index,status='representative_pointer_offsets_only',
              target_rank_materialized=False,representative_sha256=hashlib.sha256(graph).hexdigest(),
              layout_sha256=LAYOUT_SHA256)
    return dict(base,calls=sorted(attention,key=lambda x:x['layer_id'])),dict(base,calls=tail)


if __name__=='__main__':
    root,layout=map(Path,sys.argv[1:])
    for name,data in zip(('attention','tail'),build(root,layout)):
        path=root/f'{name}-offsets-25.json'
        if path.exists(): raise ValueError('source already exists')
        path.write_text(json.dumps(data,indent=2)+'\n')
        print(name,hashlib.sha256(path.read_bytes()).hexdigest())
