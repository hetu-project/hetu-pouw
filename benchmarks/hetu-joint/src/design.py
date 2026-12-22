"""Randomized Williams crossover orders for 3 to 8 arms. Standard library only."""
from __future__ import annotations

from collections import Counter
from itertools import permutations
from random import Random
from typing import Sequence


def design(names: Sequence[str], seed: int) -> list[list[str]]:
    """One complete cycle. Each row uses the same input across all arms.

    For n even return n rows, for n odd return 2*n. Every arm occupies
    every position equally often and every directed transition between
    distinct arms occurs equally often WITHIN rows. Reset between rows.
    The randomization is local. Keep the returned order for reproducibility.
    """
    if isinstance(names, (str, bytes, set, frozenset, dict)):
        raise TypeError("names must be an ordered sequence of arm labels")
    labels = list(names)
    n = len(labels)
    if not 3 <= n <= 8:
        raise ValueError("expected 3 to 8 arms")
    if any(not isinstance(x, str) or not x.strip() for x in labels):
        raise ValueError("arm labels must be nonblank strings")
    if len(set(labels)) != n:
        raise ValueError("duplicate arm label")
    if seed is None:
        raise ValueError("provide a seed for a reproducible order")
    rng = Random(seed)
    rng.shuffle(labels)
    # Differences along a row are +1, -2, +3, -4, ... modulo n.
    offsets = [0] + [(j+1)//2 if j % 2 else -(j//2) for j in range(1, n)]
    square = [[labels[(i+j) % n] for j in offsets] for i in range(n)]
    rng.shuffle(square)
    if n % 2 == 0:
        return square
    # Odd n needs the reversed square to supply the missing directions.
    # Keep each half position-balanced even if only the first n rows finish.
    reverse = [row[::-1] for row in square]
    rng.shuffle(reverse)
    return square + reverse if rng.randrange(2) else reverse + square


def audit(rows: Sequence[Sequence[str]]) -> dict[str, int]:
    """Check the realized order of one or more complete cycles."""
    if not rows:
        raise ValueError("empty schedule")
    labels = list(rows[0])
    n = len(labels)
    if not 3 <= n <= 8 or len(set(labels)) != n:
        raise ValueError("invalid first row")
    if len(rows) % (n * (1 + n % 2)):
        raise ValueError("incomplete cycle")
    expected = Counter(labels)
    if any(Counter(row) != expected for row in rows):
        raise ValueError("each row must be a permutation of the same arms")
    k = len(rows) // n
    if any(Counter(col) != Counter({x: k for x in labels}) for col in zip(*rows)):
        raise ValueError("unbalanced positions")
    counts = Counter((a, b) for row in rows for a, b in zip(row, row[1:]))
    if any(counts[pair] != k for pair in permutations(labels, 2)):
        raise ValueError("unbalanced within-row transitions")
    return dict(arms=n, blocks=len(rows), observations=n*len(rows),
                per_arm_position=k, per_directed_pair=k)


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    schedule = design(args.names, args.seed)
    audit(schedule)
    print(json.dumps(schedule, ensure_ascii=False))
