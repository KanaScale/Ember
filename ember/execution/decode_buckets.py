"""Fixed decode shapes, indexed by the number of live rows on one rank."""
from dataclasses import dataclass


def power_of_two_buckets(rows):
    """Required sampling shapes and the layout of field-less archives."""
    return tuple(1 << i for i in range((rows - 1).bit_length() + 1))


def default_buckets(rows):
    if rows == 64:
        return (1, 2, 4, 8, 16, 24, 32, 40, 48, 64)
    return power_of_two_buckets(rows)


@dataclass(frozen=True)
class DecodeBuckets:
    sizes: tuple[int, ...]
    lookup: tuple[int, ...]

    @classmethod
    def powers(cls, rows):
        """Start offline searches from mandatory shapes only."""
        return cls.resolve(rows, power_of_two_buckets(rows))

    @classmethod
    def resolve(cls, rows, sizes=()):
        base = power_of_two_buckets(rows)
        if sizes == 'step4':
            # Round up only the last reachable row. Keep the original maximum
            # for mixed sampling when the configured limit isn't a power of two.
            sizes = tuple(sorted(set(base).union(range(4, rows + 4, 4)))) if rows > 2 else base
        elif sizes:
            sizes = tuple(sizes)
            # Mixed sampling also uses the original power-of-two specializations.
            if (any(type(n) is not int or not 1 <= n <= base[-1] for n in sizes)
                    or sizes != tuple(sorted(set(sizes))) or not set(base).issubset(sizes)):
                raise ValueError(f'decode_buckets must be increasing, include {base} and end at {base[-1]}')
        else:
            sizes = default_buckets(rows)
        lookup = [0]
        for size in sizes:
            lookup.extend([size] * (size + 1 - len(lookup)))
        return cls(sizes, tuple(lookup))
