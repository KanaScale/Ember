"""Known-ABI, two-rank template fixture used by CPU tests and GPU proof.

Each rank reads both ranks' inputs, adds them, then applies a rank-local scale.
It is a controlled peer-sum example, not SGLang Custom AllReduce.
"""
from ember.research.graph_template import Argument, Edge, Field, GraphTemplate, KernelNode, KernelSpec, KernelVariant, digest


def program(binary_sha256, elements=256):
    pointer = lambda key, owner='self': Argument(8, (Field(0, 8, 'resource', key,
                                                         owner=owner, extent=elements * 4),))
    count = Argument(4, (Field(0, 4, 'constant', elements),))
    scale = Argument(4, (Field(0, 4, 'scalar', 'scale'),))
    definitions = [('peer_sum', (pointer('peer.0', 0), pointer('peer.1', 1), pointer('temporary'), count)),
                   ('rank_scale', (pointer('temporary'), pointer('output'), scale, count))]
    specs = []
    for name, arguments in definitions:
        empty = KernelSpec(name, arguments, ())
        variant = KernelVariant(binary_sha256, name, empty.abi_sha256)
        specs.append(KernelSpec(name, arguments, (variant, variant)))
    return GraphTemplate('peer-sum-and-local-scale', 2, digest({'abi_version': 1, 'elements': elements}),
                         tuple(specs), tuple(KernelNode(i, spec.name, ((elements + 127) // 128, 1, 1),
                                                       (128, 1, 1)) for i, spec in enumerate(specs)),
                         (Edge(0, 1),), ('peer-sum:0+1',))


if __name__ == '__main__':
    import argparse
    import hashlib
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must be new')
    template = program(hashlib.sha256(args.binary.read_bytes()).hexdigest())
    args.output.write_text(json.dumps(template.to_dict(), indent=2) + '\n')
    print(template.identity)
