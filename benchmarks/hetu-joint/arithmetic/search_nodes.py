"""Finite search for h = 512*x = d^2 f(n/d), f(z) = a + bz + c z(z-1)/2.

Python 3.10+, standard library. The optimum applies only to the grid below,
with the fixed five channels and a symmetric bound. No files are read or written.
"""
from fractions import Fraction
from itertools import product
import json
from math import gcd, prod

N, D, R = 128, 12, 61
# Nonnegative encodings 0x7e down to 0x00. Negating a row covers -h.
H = [m if e == 0 else (8 + m) << (e - 1)
     for code in range(126, -1, -1) for e, m in [divmod(code, 8)]]


def rows(n, d, h, r, brute=False):
    C = n * (n - d) // 2
    # Coprimality and parity force d odd and gcd(C,d)=1. Reducing
    # h = d^2 a + nd b + C c modulo d fixes c modulo d.
    cs = range(-r, r + 1)
    if not brute:
        cs = range(-r + (r + h * pow(C, -1, d)) % d, r + 1, d)
    for c in cs:
        # Then (h-Cc)/d = d a + n b fixes a modulo n. Both a and c
        # are channels, so restricting them to [-r,r] loses no feasible row.
        aa = range(-r, r + 1)
        if not brute:
            u = (h - C * c) // d
            aa = range(-r + (r + u * pow(d, -1, n)) % n, r + 1, n)
        for a in aa:
            b, rem = divmod(h - d * d * a - C * c, n * d)
            if rem:
                continue
            v = (a - b + c, a, a + b, a + 2 * b + c, c)
            if max(map(abs, v)) <= r:
                yield v


def radius(n, d):
    # Each h can choose its row independently. A single miss excludes
    # the node at every radius <= R, so try the largest magnitudes first.
    worst = 0
    for h in H:
        best = min((max(map(abs, v)) for v in rows(n, d, h, R)), default=None)
        if best is None:
            # Recheck the excluding value without either congruence filter.
            assert not any(rows(n, d, h, R, brute=True))
            return None
        worst = max(worst, best)
    return worst


def certify(n, d, r):
    vals = H + [-h for h in H if h]
    table = {}
    for h in vals:
        choices = list(rows(n, d, h, r))
        assert choices and choices == list(rows(n, d, h, r, brute=True))
        table[h] = min(choices, key=lambda v: (max(map(abs, v)), sum(map(abs, v)), v))
    tight = sorted(h for h, v in table.items() if max(map(abs, v)) == r)
    assert tight
    t, nodes = Fraction(n, d), (-1, 0, 1, 2)
    w = [d**4 * prod((t - j) / (i - j) for j in nodes if j != i) for i in nodes]
    w.append(d**4 * prod(t - j for j in nodes) / 4)
    assert all(x.denominator == 1 for x in w)
    w = list(map(int, w))
    for h, k in product(vals, repeat=2):
        assert sum(s * a * b for s, a, b in zip(w, table[h], table[k])) == h * k
    return dict(radius=r, missed_h_at_one_less=tight, weights=w, ordered_pairs=len(vals)**2)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all checks")
    assert len(set(H)) == 127 and H[0] == 448 * 512 and H[-1] == 0
    grid = [(n, d) for n in range(1, N + 1) for d in range(1, D + 1)
            if gcd(n, d) == 1 and n * (n - d) % 2 == 0]
    hits = {(n, d): r for n, d in grid if (r := radius(n, d)) is not None}
    misses = [h for h in H if not any(rows(85, 1, h, R))]
    assert len(grid) == 630 and hits == {(94, 9): 61, (98, 9): 60}
    assert misses == [512 * x for x in (448, 384, 224)]
    print(json.dumps(dict(max_n=N, max_d=D, radius_cap=R, nodes_tested=len(grid),
                          best_grid_radius=min(hits.values()),
                          missed_abs_x_at_85=[h // 512 for h in misses],
                          feasible={f"{n}/{d}": certify(n, d, r)
                                    for (n, d), r in hits.items()}), indent=2))


if __name__ == "__main__":
    main()
