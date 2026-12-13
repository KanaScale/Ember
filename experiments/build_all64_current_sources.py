"""Derive address-free providers from one fully mapped representative SAVE."""
import hashlib
import json
from pathlib import Path
import struct
import sys

from ember.research.graph63_activation_layout import LAYOUT_SHA256
from ember.research.graph63_missing_calls import ABI_SIZES
from experiments.build_selected_semantic_recipes import build as build_recipe
from experiments.graph63_representative_norm_source import _arguments, _weight_name
from experiments.graph63_representative_tail_source import _offset


def build(root):
    rank = root / 'rank_0'
    layout = (rank / 'region_layout.json').read_bytes()
    if hashlib.sha256(layout).hexdigest() != LAYOUT_SHA256:
        raise ValueError('unqualified shared VMM layout')
    ranges = json.loads(layout)['live_ranges']
    manifest = {}
    for index in range(64):
        bs = 64-index
        stem = f'graph_{index}_FULL_t{bs}_r{bs}_UX_pcN'
        raw = (rank / f'{stem}.cugraph').read_bytes()
        graph = json.loads((rank / f'{stem}.json').read_bytes())
        trace = json.loads((rank / f'ember-missing-calls-{index}.json').read_bytes())
        mapping = json.loads((root / f'node-map-{index}.json').read_bytes())
        if hashlib.sha256(raw).hexdigest() != mapping['representative_v2_sha256']:
            raise ValueError('node map belongs to another representative')
        recipe = build_recipe(graph, trace, mapping, index=index)
        args = _arguments(raw, {r['node_id'] for r in recipe['calls'] if r['family'] != 'event'})
        base = dict(version=1, graph_index=index,
            status='representative_pointer_offsets_only', target_rank_materialized=False,
            representative_sha256=hashlib.sha256(raw).hexdigest(), layout_sha256=LAYOUT_SHA256)
        norm, attention, tail, pull = [], [], [], []
        for row in recipe['calls']:
            family, node = row['family'], row['node_id']
            if family == 'event' or family == 'merge' or family.startswith('attention_setup_'):
                continue
            p = args[node]
            out = dict(node_id=node, family=family, call_id=row['call_id'], family_ordinal=row['family_ordinal'])
            if family in ('rmsnorm','fused_rmsnorm'):
                if tuple(map(len,p)) != ABI_SIZES[family] or struct.unpack('<f',p[-1])[0] != struct.unpack('<f',struct.pack('<f',1e-6))[0]:
                    raise ValueError('norm ABI mismatch')
                out.update(weight_name=_weight_name(family,row['family_ordinal']),epsilon=1e-6,
                           input_offset=_offset(p[0],ranges,10240*bs))
                out['output_offset' if family=='rmsnorm' else 'residual_offset'] = _offset(p[2 if family=='rmsnorm' else 1],ranges,10240*bs)
                norm.append(out)
            elif family == 'attention':
                call=trace['calls'][row['call_id']]
                q,o=call['inputs'][0],call['outputs']
                if q['shape'] != [bs,2048] or q['stride'] != [2560,1] or o['shape'] != [bs,2048] or len(p)!=1 or len(p[0])!=384:
                    raise ValueError('attention shape/ABI changed')
                merge=next(r for r in recipe['calls'] if r['family']=='merge' and r['call_id']==row['call_id'])
                if int.from_bytes(args[merge['node_id']][3],'little') != o['address_observation_only']:
                    raise ValueError('merge output role changed')
                query=int.from_bytes(p[0][:8],'little')
                if index == 63:
                    if query != q['address_observation_only']: raise ValueError('batch1 query role')
                else:
                    copy_id=node-(4 if index==0 and row['call_metadata']['layer_id']==0 else 1)
                    cp=graph['nodes'][copy_id]['params']
                    if ('direct_copy_kernel_cuda' not in cp['function_name'] or any(
                        a.to_bytes(8,'little').hex() not in cp['kernelParams'][1]['value_hex']
                        for a in (query,q['address_observation_only']))):
                        raise ValueError('query copy source mismatch')
                attention.append(dict(node_id=node,family=family,layer_id=row['call_metadata']['layer_id'],
                    query_offset=_offset(p[0][:8],ranges,4096*bs),
                    output_offset=_offset(args[merge['node_id']][3],ranges,4096*bs)))
            elif family == 'pull':
                if len(p)!=1 or len(p[0])!=104 or struct.unpack_from('<II',p[0],8)!=(640*bs,0):
                    raise ValueError('pull ABI/shape mismatch')
                pull.append(dict(node_id=node,offset=_offset(p[0][:8],ranges,10240*bs)))
            elif family == 'push':
                if len(p)!=1 or len(p[0])!=80 or struct.unpack_from('<II',p[0],16)!=(640*bs,0):
                    raise ValueError('push ABI/shape mismatch')
                out.update(input_offset=_offset(p[0][:8],ranges,10240*bs),
                           output_offset=_offset(p[0][8:16],ranges,10240*bs));tail.append(out)
            elif family == 'embedding':
                out['output_offset']=_offset(p[2],ranges,10240*bs);tail.append(out)
            elif family == 'all_gather':
                out['input_offset']=_offset(p[0],ranges,75968*bs);tail.append(out)
            elif family == 'softcap':
                out['output_offset']=_offset(p[3],ranges,607744*bs);tail.append(out)
            else: raise ValueError(f'unhandled family {family}')
        if len(norm)!=129 or len(attention)!=64 or len(tail)!=(3 if index<=25 else 132):
            raise ValueError('incomplete sources')
        documents = {f'semantic-recipe-{index}.json':recipe,
            f'norm-offsets-{index}.json':dict(base,calls=norm),
            f'attention-offsets-{index}.json':dict(base,calls=attention),
            f'tail-offsets-{index}.json':dict(base,calls=tail)}
        if pull: documents[f'pull-offsets-{index}.json']=dict(graph_index=index,graph_sha256=base['representative_sha256'],calls=pull)
        hashes={}
        for name,value in documents.items():
            path=root/name
            if path.exists(): raise ValueError(f'refuse to replace {path}')
            path.write_text(json.dumps(value,indent=2)+'\n')
            hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[f'{stem}.cugraph']=hashlib.sha256(raw).hexdigest()
        hashes[f'ember-gemm-calls-{index}.json']=hashlib.sha256((rank/f'ember-gemm-calls-{index}.json').read_bytes()).hexdigest()
        manifest[str(index)]=dict(graph_sha256=base['representative_sha256'],
            structural_sha256=mapping['structural_sha256'], counts=mapping['counts'],
            nodes=len(mapping['calls']), files=hashes)
    path=root/'current-source-manifest.json'
    path.write_text(json.dumps(dict(version=1,graphs=manifest),indent=2)+'\n')
    print('qualified source manifest',hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__': build(Path(sys.argv[1]))
