"""Audit fixed-fork TP4 push/pull arguments against SAVE registration records."""
import argparse
import json
from pathlib import Path
import struct


# Exact ABI whitelist from the pinned b8eab fork's real BF16 TP4 archive.
# In particular, graph-table pull (kUseGraph=true) must never be confused with
# eager pull, which has the same parameter size but different pointer semantics.
PUSH_SYMBOL = ('_ZN6sglang28all_reduce_1shot_push_kernelI13__nv_bfloat16Lj4ELb1EEE'
               'vNS_19AllReducePushParamsIXT0_EEE')
PULL_SYMBOL = ('_ZN6sglang28all_reduce_2shot_pull_kernelINS_13LoadStoreImplINS_6device'
               '13AlignedVectorI14__nv_bfloat162Lm4EEELj4ELb1EEE13__nv_bfloat16Lj4ELb1EEE'
               'vNS_19AllReducePullParamsIXT1_EEE')


def argument_blob(params):
    args = params.get('kernelParams', [])
    raw = args[0].get('value_hex') if len(args) == 1 else None
    raw = raw or params.get('extra_argBuffer_hex')
    if not raw:
        raise ValueError('missing collective arguments')
    return bytes.fromhex(raw)


def inspect_rank(rank_dir, binary=False):
    record = json.loads((rank_dir / 'ember-tp4-pull-observation.json').read_text())
    obs = record['observation']
    if obs['schema_version'] != 1 or obs['world_size'] != 4 or obs['table_shape'][1] != 4:
        raise ValueError('unsupported observation schema/topology')
    inputs = []
    for call in record['calls']:
        if (not call['completed'] or call['start_row'] != len(inputs)
                or call['pending_after'] or call['end_row'] != len(inputs) + len(call['inputs'])):
            raise ValueError('incomplete or noncontiguous registration history')
        inputs.extend(call['inputs'])
    if not inputs or len(inputs) > obs['table_shape'][0]:
        raise ValueError('invalid registered graph input count')
    direct = sorted(rank_dir.glob('graph_[0-9]*.ert'))
    graphs = direct or sorted(rank_dir.glob('graph_[0-9]*.' + ('cugraph' if binary else 'json')))
    seen = set()
    push_count = pull_count = 0
    samples = []
    for graph in graphs:
        if direct or binary:
            from ember.research.direct_template import kernel_records
            nodes = kernel_records(graph)
        else:
            nodes = json.loads(graph.read_text())['nodes']
        for node in nodes:
            params = node.get('params', {})
            name = params.get('function_name', '')
            if 'all_reduce' not in name.lower() and 'allreduce' not in name.lower():
                continue
            if name not in (PUSH_SYMBOL, PULL_SYMBOL):
                raise ValueError(f'unverified captured collective: {name}')
            raw = argument_blob(params)
            if name == PUSH_SYMBOL:
                if len(raw) != 80:
                    raise ValueError(f'unexpected TP4 push parameter size: {len(raw)}')
                inp, out, nvec, rank, *ws = struct.unpack('<QQII6QI4x', raw)
                if (rank != obs['rank'] or ws[:4] != obs['push_slots']
                        or ws[4] != obs['epoch'] or ws[6] != obs['slot_bytes']):
                    raise ValueError('push workspace differs from observed SAVE')
                push_count += 1
            elif name == PULL_SYMBOL:
                if len(raw) != 104:
                    raise ValueError(f'unexpected TP4 pull parameter size: {len(raw)}')
                out, nvec, rank, table, *ws = struct.unpack('<QIIQ10Q', raw)
                offset = table - obs['table']
                if offset < 0 or offset % 32 or offset // 32 >= len(inputs):
                    raise ValueError('pull references an unregistered table row')
                row = offset // 32
                if (row in seen or rank != obs['rank'] or inputs[row] != [out, nvec * 16]
                        or ws[:4] != obs['semaphores'] or ws[4:8] != obs['pull_buffers']):
                    raise ValueError('pull input/rank/workspace differs from registration')
                seen.add(row)
                pull_count += 1
                if len(samples) < 2:
                    samples.append(dict(graph=graph.with_suffix('.json').name, node=node['id'], function=name,
                                        row=row, input=out, nbytes=nvec * 16, table_row=table))
            else:
                raise ValueError(f'unverified captured collective: {name}')
    if seen != set(range(len(inputs))) or not push_count:
        raise ValueError('archive does not cover every registered row and both algorithms')
    return dict(rank=obs['rank'], graph_count=len(graphs), registered_rows=len(inputs),
                push_node_count=push_count, pull_node_count=pull_count, samples=samples,
                communicator_source_sha256=obs['communicator_source_sha256'], all_matched=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    ranks = [inspect_rank(path) for path in sorted(args.archive.glob('rank_*')) if path.is_dir()]
    if sorted(r['rank'] for r in ranks) != [0, 1, 2, 3]:
        raise ValueError('expected four independent rank observations')
    result = dict(all_matched=True, ranks=ranks)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps([{k: v for k, v in r.items() if k != 'samples'} for r in ranks]))
