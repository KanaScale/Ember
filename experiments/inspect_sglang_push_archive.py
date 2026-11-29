"""Read TP2 push kernel arguments from Foundry JSON, without initializing CUDA."""
import argparse
import json
import struct
from pathlib import Path


def decode_push(params):
    name = params.get('function_name', '')
    if 'all_reduce_1shot_push_kernel' not in name or ('Lj2E' not in name and '2u' not in name):
        raise ValueError(f'not a verified TP2 push kernel: {name}')
    arguments = params.get('kernelParams', [])
    raw = (arguments[0].get('value_hex') if len(arguments) == 1 else None)
    raw = raw or params.get('extra_argBuffer_hex')
    if not raw:
        raise ValueError('missing push kernel arguments')
    blob = bytes.fromhex(raw)
    if len(blob) != 64:
        raise ValueError(f'unexpected TP2 PushParams size: {len(blob)}')
    inp, out, nvec, rank, slot0, slot1, epoch, mc, stride = struct.unpack('<QQIIQQQQI4x', blob)
    return dict(rank=rank, slots=[slot0, slot1], epoch=epoch,
                slot_bytes=stride, input=inp, output=out, num_vecs=nvec)


def validate_rank_archive(rank_dir, observation):
    """Fail before LOAD replay on unsupported collectives or stale workspace pointers.

    Deliberately scoped to the pinned fork's JSON and kernel names, not a generic
    proof that an arbitrary CUDA graph contains no hidden communication state.
    """
    paths = sorted(rank_dir.glob('graph_[0-9]*.json'))
    if not paths:
        raise ValueError('push archive contains no graph JSON')
    count = 0
    for path in paths:
        graph_count = 0
        for node in json.loads(path.read_text(encoding='utf-8')).get('nodes', []):
            params = node.get('params', {})
            name = params.get('function_name', '')
            if 'all_reduce' not in name.lower() and 'allreduce' not in name.lower():
                continue
            decoded = decode_push(params)
            if any(decoded[key] != observation[key]
                   for key in ('rank', 'slots', 'epoch', 'slot_bytes')):
                raise ValueError(f'push workspace mismatch before replay: {path.name}')
            graph_count += 1
        if not graph_count:
            raise ValueError(f'graph has no verified push nodes: {path.name}')
        count += graph_count
    return dict(graph_count=len(paths), push_node_count=count)


def inspect(archive, logs):
    observations = []
    for log in logs:
        for line in log.read_text(errors='replace').splitlines():
            if '[Ember AR probe] ' in line:
                observations.append(json.loads(line.split('[Ember AR probe] ', 1)[1]))
    nodes = []
    for path in sorted(archive.glob('rank_*/graph_*.json')):
        for node in json.loads(path.read_text()).get('nodes', []):
            params = node.get('params', {})
            name = params.get('function_name', '')
            if 'all_reduce_1shot_push_kernel' not in name:
                continue
            nodes.append(dict(file=str(path.relative_to(archive)), node=node['id'],
                              **decode_push(params)))
    checks = []
    for obs in observations:
        matching = [n for n in nodes if n['rank'] == obs['rank']]
        checks.append(dict(observation=obs, node_count=len(matching),
                           matches=bool(matching) and all(
                               n['slots'] == obs['slots'] and n['epoch'] == obs['epoch']
                               and n['slot_bytes'] == obs['slot_bytes'] for n in matching)))
    return dict(push_node_count=len(nodes), samples=nodes[:2], workspace_checks=checks)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--logs', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = inspect(args.archive, args.logs)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
