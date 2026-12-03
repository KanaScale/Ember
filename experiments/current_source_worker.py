"""CPU-only source worker. Private local pipe; never receives current resources."""
import pickle
import sys


def main():
    from experiments.current_source_prefetch import _prepare
    root, indices, specs = pickle.load(sys.stdin.buffer)
    for index in indices:
        prepared = _prepare(root, index, *specs[index])
        # MappingProxyType itself is not picklable; rebuild it in the consumer.
        value = dict(index=prepared.index, root=prepared.root,
                     files=dict(prepared.files), hashes=dict(prepared.hashes),
                     structure=prepared.structure, operator_source=prepared.operator_source,
                     seconds=prepared.seconds, operand_program=prepared.operand_program)
        pickle.dump(value, sys.stdout.buffer, protocol=5)
        sys.stdout.buffer.flush()


if __name__ == '__main__':
    main()
