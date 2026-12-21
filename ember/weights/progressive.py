"""Compile execution-image operands to transfer milestones, off the LOAD path."""
from hashlib import sha256
import json
from math import prod

from .weight_transfer import READ


def milestones(program, views, records):
    # Monotone packed destinations. One DMA can close several operands.
    writes = []
    for i, (dst, size, width, *_, copy) in enumerate(records, 1):
        if copy or not width:
            end = dst + size
            writes.append((end - (copy or size), end, i))

    def last(name):
        v = views[name]
        if v['dtype'] != 'torch.bfloat16':
            raise ValueError('progressive transfer requires dense BF16')
        pos = v['offset']
        limit = pos + 2 * prod(v['shape'])
        for left, right, index in writes:
            if right <= pos:
                continue
            if left > pos:
                break
            if right >= limit:
                return index
            pos = right
        raise ValueError(f'incomplete transfer for {name}')

    blocks = program['blocks']
    n = len(blocks)
    edge = max(1, n // 8)
    cuts = {edge, n - edge, n}
    result = []
    high = last(program['embedding'])
    for i, block in enumerate(blocks, 1):
        high = max(high, *(last(name) for name in block['weights']))
        if i == n:
            high = max(high, last(program['final_norm']))
        if i in cuts:
            result.append((i, high))
    last(program['head'])  # Projection retains the full transfer fence.
    return result


def compile_rank(path, image_digest, transfer_digest):
    data = (path/'execution-image.json').read_bytes()
    plan = (path/'weight-transfer.bin').read_bytes()
    if sha256(data).hexdigest() != image_digest or sha256(plan).hexdigest() != transfer_digest:
        raise ValueError('progressive image or transfer checksum mismatch')
    program = json.loads(data)
    header, body = plan.split(b'\n', 1)
    if program['format'] != 'ember-dense-tp-v1' or program['transfer'] != transfer_digest:
        raise ValueError('unsupported progressive image')
    return milestones(program, json.loads(header)[4], READ.iter_unpack(body))


def compile_archive(archive, target):
    """Offline finalization also works on immutable version-3 SAVE archives."""
    envelope = json.loads((archive/'complete.json').read_bytes())['execution_plan']
    group = envelope['payload']['group']
    ranks = [compile_rank(archive/f'rank_{rank}', image, transfer)
             for rank, (image, transfer) in enumerate(zip(group['images'], group['weight_transfers'], strict=True))]
    payload = dict(version=1, images=group['images'], transfers=group['weight_transfers'], ranks=ranks)
    data = json.dumps(payload, separators=(',', ':'))
    with target.open('x') as f:
        f.write(sha256(data.encode()).hexdigest() + '\n' + data)


def bind(path, plan):
    digest, data = path.read_text().split('\n', 1)
    item = json.loads(data)
    if (digest != sha256(data.encode()).hexdigest() or item['version'] != 1
            or tuple(item['images']) != plan.images or tuple(item['transfers']) != plan.weight_transfers
            or len(item['ranks']) != plan.layout.width):
        raise ValueError('progressive plan does not match the execution archive')
    ranks = item['ranks']
    cuts = [end for end, _ in ranks[0]]
    if not cuts or cuts != sorted(set(cuts)) or cuts[0] <= 0:
        raise ValueError('invalid layer cuts')
    for rank in ranks:
        waits = [i for _, i in rank]
        if [end for end, _ in rank] != cuts or waits != sorted(waits) or waits[0] < 1:
            raise ValueError('incompatible rank milestones')
    return ranks


if __name__ == '__main__':
    from pathlib import Path
    import sys
    compile_archive(Path(sys.argv[1]), Path(sys.argv[2]))
