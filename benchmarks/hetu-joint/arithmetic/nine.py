"""Finite proof for signed nine-bit products. Run with Python 3.10+ without -O."""
from itertools import product
from math import gcd

if not __debug__:
    raise RuntimeError("Assertions must be enabled")

D, M = 511, 229376
# Scale the finite E4M3FN alphabet by 512 and merge the two zeros.
X = sorted({sign * (m if e == 0 else (8 + m) << (e - 1))
            for sign in (-1, 1) for e in range(16) for m in range(8)
            if (e, m) != (15, 7)}, key=lambda x: (-abs(x), x))
assert len(X) == 253 and X[:2] == [-M, M]
assert all(1 << j in X for j in range(18))


def encode(x):
    w = x + M
    v = (228 * w) % 457
    u, remainder = divmod(w - 455 * v, 457)
    assert remainder == 0
    if u > D:
        u, v = u - 455, v + 457
    assert 0 <= u <= D and 0 <= v <= D
    return u - 256, v - 256


def check_upper_bound():
    codes = {x: encode(x) for x in X}
    for x, (u, v) in codes.items():
        assert x == 457 * u + 455 * v + 4096
    for x, y in product(X, repeat=2):
        u, v = codes[x]
        p, q = codes[y]
        assert x*y == (457**2*u*p + 457*455*(u*q + v*p) + 455**2*v*q
                       + 4096*(x + y - 4096))
    print("Verified 253 signed encodings and 64009 ordered products.")


def offsets(a, step):
    """Enumerate t in [0,min(D,a-1)] with (t + step*x) mod a <= D for every x."""
    if a <= D + 1:
        yield from range(a)
        return
    # Bit t represents t. Rotate the allowed interval right by step*x modulo a.
    allowed = (1 << (D + 1)) - 1
    mask = allowed
    for x in X:
        r = step*x % a
        mask &= (allowed >> r) | (allowed << (a - r))
        if mask == 0:
            return
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def intercept(a, b, c, step, t):
    """Intersect the necessary intervals and the congruence for h."""
    lo, hi = c*M, D*(a+b) - c*M
    for x in X:
        v = (t + step*x) % a
        assert v <= D
        d = b*v - c*x
        lo = max(lo, d)
        hi = min(hi, d + a*D + (a*b if v+a <= D else 0))
        if lo > hi:
            return None
    h = lo + (b*t - lo) % a
    return h if h <= hi else None


def check_witness(a, b, c, step, t, h):
    for x in X:
        v = (t + step*x) % a
        u, rem = divmod(c*x + h - b*v, a)
        assert rem == 0
        if u > D:
            u, v = u - b, v + a
        assert 0 <= u <= D and 0 <= v <= D and a*u + b*v == c*x + h


def check_lower_bound():
    triples = survivors = 0
    slopes = set()
    for a in range((M + D - 1)//D, 2*D + 1):
        for c in range(1, a*D//M + 1):
            b_min = max(1, (2*M*c + D - 1)//D - a)
            for b in range(b_min, a+1):
                if gcd(a, b) != 1:
                    continue
                triples += 1
                step = c * pow(b, -1, a) % a
                for t in offsets(a, step):
                    h = intercept(a, b, c, step, t)
                    if h is not None:
                        check_witness(a, b, c, step, t, h)
                        survivors += 1
                        slopes.add((a, b, c))
    print("Primitive triples tested:", triples)
    print("Surviving (a,b,c,t):", survivors)
    print("Distinct (a,b,c):", sorted(slopes))
    assert (triples, survivors, len(slopes)) == (204916, 259, 18)
    assert all(399 <= b <= a <= 519 and c == 1 for a, b, c in slopes)
    assert (519 - 399)*519 < 399**2 and 519**2 < 2*399**2
    print("Verified the slope bounds and the strict inequalities for T >= 4.")


if __name__ == "__main__":
    check_upper_bound()
    check_lower_bound()
